from collections import deque
import numpy as np


class ServiceDevice:
    def __init__(self):
        self.service_device = False
        self.current_request = None
        self.service_end_time = 0.0


class ServiceDeviceStates:
    def __init__(self, name, time):
        self.name = name
        self.time = time


class AllSystem:
    def __init__(self, mu1, mu2, T1, T2, T3, T4, h):
        self.Device = ServiceDevice()
        self.first_flow_request_queue = deque()
        self.second_flow_request_queue = deque()
        self.processed_requests_1 = []
        self.processed_requests_2 = []
        self.arrival_times_1 = []
        self.arrival_times_2 = []
        self.queue_history_1 = []
        self.queue_history_2 = []
        self.time_points = []
        self.mu1 = mu1
        self.mu2 = mu2
        self.T1 = T1
        self.T2 = T2
        self.T3 = T3
        self.T4 = T4
        self.Gamma1 = ServiceDeviceStates("Gamma1", T1)
        self.Gamma2 = ServiceDeviceStates("Gamma2", T2)
        self.Gamma3 = ServiceDeviceStates("Gamma3", T3)
        self.Gamma4 = ServiceDeviceStates("Gamma4", T4)

        self.current_state = self.Gamma1
        self.current_time = 0.0
        self.state_start_time = 0.0
        self.h = h

        self.q1 = 0
        self.q2 = 0
        self.time_points.append(self.current_time)
        self.queue_history_1.append(self.q1)
        self.queue_history_2.append(self.q2)

    def save_state(self):
        return {
            "first_flow": deque(self.first_flow_request_queue),
            "second_flow": deque(self.second_flow_request_queue),
            "current_time": self.current_time,
            "q1": self.q1,
            "q2": self.q2,
            "current_state": self.current_state,
            "state_start_time": self.state_start_time,
            "device_state": self.Device.service_device,
            "device_end_time": self.Device.service_end_time,
        }

    def restore_state(self, state):
        self.first_flow_request_queue = deque(state["first_flow"])
        self.second_flow_request_queue = deque(state["second_flow"])
        self.current_time = state["current_time"]
        self.q1 = state["q1"]
        self.q2 = state["q2"]
        self.current_state = state["current_state"]
        self.state_start_time = state["state_start_time"]
        self.Device.service_device = state["device_state"]
        self.Device.service_end_time = state["device_end_time"]

        self.time_points = []
        self.queue_history_1 = []
        self.queue_history_2 = []
        self.arrival_times_1 = []
        self.arrival_times_2 = []
        self.processed_requests_1 = []
        self.processed_requests_2 = []

        self.time_points.append(self.current_time)
        self.queue_history_1.append(self.q1)
        self.queue_history_2.append(self.q2)

    def generate_initial_requests(self, lambda1, lambda2, max_time):
        t = 0.0
        while t < max_time:
            dt = np.random.exponential(scale=1.0 / lambda1)
            t += dt
            if t < max_time:
                self.first_flow_request_queue.append(t)

        t = 0.0
        while t < max_time:
            dt = np.random.exponential(scale=1.0 / lambda2)
            t += dt
            if t < max_time:
                self.second_flow_request_queue.append(t)

    def calculate_avg_time_in_system(self):
        if len(self.processed_requests_1) > 0:
            min_len = min(len(self.arrival_times_1), len(self.processed_requests_1))
            total_time_1 = sum(
                self.processed_requests_1[i] - self.arrival_times_1[i]
                for i in range(min_len)
            )
            avg_time_1 = total_time_1 / len(self.processed_requests_1)
        else:
            avg_time_1 = 0.0

        if len(self.processed_requests_2) > 0:
            min_len = min(len(self.arrival_times_2), len(self.processed_requests_2))
            total_time_2 = sum(
                self.processed_requests_2[i] - self.arrival_times_2[i]
                for i in range(min_len)
            )
            avg_time_2 = total_time_2 / len(self.processed_requests_2)
        else:
            avg_time_2 = 0.0

        return avg_time_1, avg_time_2

    def run_simulation(self, simulation_time, initial_state):
        if initial_state is not None:
            self.restore_state(initial_state)
        else:
            self.generate_initial_requests(
                lambda1=1.0,
                lambda2=0.5,
                max_time=simulation_time,
            )

        total_q1_area = 0
        total_q2_area = 0

        while self.current_time < simulation_time:
            self.time_points.append(self.current_time)
            self.queue_history_1.append(self.q1)
            self.queue_history_2.append(self.q2)

            next_req1 = (
                self.first_flow_request_queue[0]
                if self.first_flow_request_queue
                else float("inf")
            )
            next_req2 = (
                self.second_flow_request_queue[0]
                if self.second_flow_request_queue
                else float("inf")
            )
            next_state_end = self.state_start_time + self.current_state.time
            next_service_end = (
                self.Device.service_end_time
                if self.Device.service_device
                else float("inf")
            )

            events = {
                "req1": next_req1,
                "req2": next_req2,
                "state_end": next_state_end,
                "service_end": next_service_end,
            }

            next_event_time = min(events.values())
            next_event_type = min(events, key=events.get)
            self.current_time = next_event_time

            if next_event_type == "req1":
                req_time = self.first_flow_request_queue.popleft()
                self.arrival_times_1.append(req_time)

                if self.current_state == self.Gamma1:
                    if not self.Device.service_device:
                        self.Device.service_device = True
                        service_end = req_time + self.mu1
                        self.Device.service_end_time = service_end
                        self.processed_requests_1.append(service_end)
                    else:
                        self.q1 += 1
                else:
                    self.q1 += 1

            elif next_event_type == "req2":
                req_time = self.second_flow_request_queue.popleft()
                self.arrival_times_2.append(req_time)

                if self.current_state == self.Gamma3:
                    if not self.Device.service_device:
                        self.Device.service_device = True
                        service_end = req_time + self.mu2
                        self.Device.service_end_time = service_end
                        self.processed_requests_2.append(service_end)
                    else:
                        self.q2 += 1
                else:
                    self.q2 += 1

            elif next_event_type == "state_end":
                if self.current_state == self.Gamma1:
                    if self.q1 > self.h:
                        self.current_state = self.Gamma1
                    else:
                        self.current_state = self.Gamma2

                elif self.current_state == self.Gamma2:
                    if self.q1 >= self.h:
                        self.current_state = self.Gamma1
                        if not self.Device.service_device and self.q1 > 0:
                            self.q1 -= 1
                            self.Device.service_device = True
                            service_end = self.current_time + self.mu1
                            self.Device.service_end_time = service_end
                            self.processed_requests_1.append(service_end)
                    else:
                        self.current_state = self.Gamma3
                        if not self.Device.service_device and self.q2 > 0:
                            self.q2 -= 1
                            self.Device.service_device = True
                            service_end = self.current_time + self.mu2
                            self.Device.service_end_time = service_end
                            self.processed_requests_2.append(service_end)

                elif self.current_state == self.Gamma3:
                    self.current_state = self.Gamma4

                elif self.current_state == self.Gamma4:
                    self.current_state = self.Gamma1
                    if not self.Device.service_device and self.q1 > 0:
                        self.q1 -= 1
                        self.Device.service_device = True
                        service_end = self.current_time + self.mu1
                        self.Device.service_end_time = service_end
                        self.processed_requests_1.append(service_end)

                self.state_start_time = self.current_time

            elif next_event_type == "service_end":
                self.Device.service_device = False
                self.Device.service_end_time = float("inf")

                if self.current_state == self.Gamma1 and self.q1 > 0:
                    self.q1 -= 1
                    self.Device.service_device = True
                    service_end = self.current_time + self.mu1
                    self.Device.service_end_time = service_end
                    self.processed_requests_1.append(service_end)

                elif self.current_state == self.Gamma3 and self.q2 > 0:
                    self.q2 -= 1
                    self.Device.service_device = True
                    service_end = self.current_time + self.mu2
                    self.Device.service_end_time = service_end
                    self.processed_requests_2.append(service_end)

        for i in range(1, len(self.time_points)):
            time_interval = self.time_points[i] - self.time_points[i - 1]
            total_q1_area += self.queue_history_1[i - 1] * time_interval
            total_q2_area += self.queue_history_2[i - 1] * time_interval

        avg_q1 = total_q1_area / simulation_time if simulation_time > 0 else 0
        avg_q2 = total_q2_area / simulation_time if simulation_time > 0 else 0
        avg_time_1, avg_time_2 = self.calculate_avg_time_in_system()

        return {
            "time_points": self.time_points,
            "queue_1": self.queue_history_1,
            "queue_2": self.queue_history_2,
            "processed_1": len(self.processed_requests_1),
            "processed_2": len(self.processed_requests_2),
            "avg_queue_1": avg_q1,
            "avg_queue_2": avg_q2,
            "simulation_time": simulation_time,
            "avg_system_time_1": avg_time_1,
            "avg_system_time_2": avg_time_2,
        }

    def run_cyclic_simulation(self, simulation_time, initial_state):
        if initial_state is not None:
            self.restore_state(initial_state)
        else:
            self.generate_initial_requests(
                lambda1=1.0,
                lambda2=0.5,
                max_time=simulation_time,
            )

        total_q1_area = 0
        total_q2_area = 0
        state_sequence = [
            (self.Gamma1, self.T1),
            (self.Gamma2, self.T2),
            (self.Gamma3, self.T3),
            (self.Gamma4, self.T4),
        ]
        state_index = 0
        self.current_state, duration = state_sequence[state_index]
        next_state_time = self.current_time + duration

        while self.current_time < simulation_time:
            self.time_points.append(self.current_time)
            self.queue_history_1.append(self.q1)
            self.queue_history_2.append(self.q2)

            next_req1 = (
                self.first_flow_request_queue[0]
                if self.first_flow_request_queue
                else float("inf")
            )
            next_req2 = (
                self.second_flow_request_queue[0]
                if self.second_flow_request_queue
                else float("inf")
            )
            next_service_end = (
                self.Device.service_end_time
                if self.Device.service_device
                else float("inf")
            )

            events = {
                "req1": next_req1,
                "req2": next_req2,
                "state_end": next_state_time,
                "service_end": next_service_end,
            }

            next_event_time = min(events.values())
            next_event_type = min(events, key=events.get)
            self.current_time = next_event_time

            if next_event_type == "req1":
                req_time = self.first_flow_request_queue.popleft()
                self.arrival_times_1.append(req_time)

                if self.current_state == self.Gamma1:
                    if not self.Device.service_device:
                        self.Device.service_device = True
                        service_end = req_time + self.mu1
                        self.Device.service_end_time = service_end
                        self.processed_requests_1.append(service_end)
                    else:
                        self.q1 += 1
                else:
                    self.q1 += 1

            elif next_event_type == "req2":
                req_time = self.second_flow_request_queue.popleft()
                self.arrival_times_2.append(req_time)

                if self.current_state == self.Gamma3:
                    if not self.Device.service_device:
                        self.Device.service_device = True
                        service_end = req_time + self.mu2
                        self.Device.service_end_time = service_end
                        self.processed_requests_2.append(service_end)
                    else:
                        self.q2 += 1
                else:
                    self.q2 += 1

            elif next_event_type == "state_end":
                state_index = (state_index + 1) % len(state_sequence)
                self.current_state, duration = state_sequence[state_index]
                next_state_time = self.current_time + duration

                if (
                    self.current_state == self.Gamma1
                    and self.q1 > 0
                    and not self.Device.service_device
                ):
                    self.q1 -= 1
                    self.Device.service_device = True
                    service_end = self.current_time + self.mu1
                    self.Device.service_end_time = service_end
                    self.processed_requests_1.append(service_end)

                elif (
                    self.current_state == self.Gamma3
                    and self.q2 > 0
                    and not self.Device.service_device
                ):
                    self.q2 -= 1
                    self.Device.service_device = True
                    service_end = self.current_time + self.mu2
                    self.Device.service_end_time = service_end
                    self.processed_requests_2.append(service_end)

            elif next_event_type == "service_end":
                self.Device.service_device = False
                self.Device.service_end_time = float("inf")

                if self.current_state == self.Gamma1 and self.q1 > 0:
                    self.q1 -= 1
                    self.Device.service_device = True
                    service_end = self.current_time + self.mu1
                    self.Device.service_end_time = service_end
                    self.processed_requests_1.append(service_end)

                elif self.current_state == self.Gamma3 and self.q2 > 0:
                    self.q2 -= 1
                    self.Device.service_device = True
                    service_end = self.current_time + self.mu2
                    self.Device.service_end_time = service_end
                    self.processed_requests_2.append(service_end)

        for i in range(1, len(self.time_points)):
            time_interval = self.time_points[i] - self.time_points[i - 1]
            total_q1_area += self.queue_history_1[i - 1] * time_interval
            total_q2_area += self.queue_history_2[i - 1] * time_interval

        avg_q1 = total_q1_area / simulation_time if simulation_time > 0 else 0
        avg_q2 = total_q2_area / simulation_time if simulation_time > 0 else 0
        avg_time_1, avg_time_2 = self.calculate_avg_time_in_system()

        return {
            "time_points": self.time_points,
            "queue_1": self.queue_history_1,
            "queue_2": self.queue_history_2,
            "processed_1": len(self.processed_requests_1),
            "processed_2": len(self.processed_requests_2),
            "avg_queue_1": avg_q1,
            "avg_queue_2": avg_q2,
            "simulation_time": simulation_time,
            "avg_system_time_1": avg_time_1,
            "avg_system_time_2": avg_time_2,
        }
