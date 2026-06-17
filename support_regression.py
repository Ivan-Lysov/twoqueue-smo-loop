from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


class ServiceDevice:
    def __init__(self):
        self.service_device = False
        self.current_request = None
        self.service_end_time = 0.0


class ServiceDeviceStates:
    def __init__(self, name: str, time: float):
        self.name = name
        self.time = time


@dataclass
class SimulationStats:
    transition_counts: Dict[Tuple[str, str], int] = field(default_factory=dict)
    state_entries: Dict[str, int] = field(default_factory=lambda: {g: 0 for g in ["Gamma1", "Gamma2", "Gamma3", "Gamma4"]})
    state_durations: Dict[str, float] = field(default_factory=lambda: {g: 0.0 for g in ["Gamma1", "Gamma2", "Gamma3", "Gamma4"]})
    gamma1_bursts: List[int] = field(default_factory=list)
    current_gamma1_burst: int = 1
    full_cycles_completed: int = 0
    first_flow_services_started: int = 0
    second_flow_services_started: int = 0

    def add_transition(self, from_state: str, to_state: str):
        key = (from_state, to_state)
        self.transition_counts[key] = self.transition_counts.get(key, 0) + 1


class InstrumentedAllSystemRegression:
    def __init__(self, mu1: float, mu2: float, T1: float, T2: float, T3: float, T4: float, h: int):
        self.Device = ServiceDevice()
        self.first_flow_request_queue: Deque[float] = deque()
        self.second_flow_request_queue: Deque[float] = deque()
        self.processed_requests_1: List[float] = []
        self.processed_requests_2: List[float] = []
        self.arrival_times_1: List[float] = []
        self.arrival_times_2: List[float] = []
        self.queue_history_1: List[int] = []
        self.queue_history_2: List[int] = []
        self.time_points: List[float] = []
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
        self.stats = SimulationStats()
        self.stats.state_entries[self.current_state.name] += 1

    def save_state(self) -> Dict:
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

    def restore_state(self, state: Dict):
        self.first_flow_request_queue = deque(state["first_flow"])
        self.second_flow_request_queue = deque(state["second_flow"])
        self.current_time = state["current_time"]
        self.q1 = state["q1"]
        self.q2 = state["q2"]
        self.current_state = state["current_state"]
        self.state_start_time = state["state_start_time"]
        self.Device.service_device = state["device_state"]
        self.Device.service_end_time = state["device_end_time"]

        self.time_points = [self.current_time]
        self.queue_history_1 = [self.q1]
        self.queue_history_2 = [self.q2]
        self.arrival_times_1 = []
        self.arrival_times_2 = []
        self.processed_requests_1 = []
        self.processed_requests_2 = []
        self.stats = SimulationStats()
        self.stats.state_entries[self.current_state.name] += 1

    def generate_initial_requests(self, lambda1: float, lambda2: float, max_time: float):
        t = 0.0
        while t < max_time:
            t += np.random.exponential(scale=1.0 / lambda1)
            if t < max_time:
                self.first_flow_request_queue.append(t)

        t = 0.0
        while t < max_time:
            t += np.random.exponential(scale=1.0 / lambda2)
            if t < max_time:
                self.second_flow_request_queue.append(t)

    def calculate_avg_time_in_system(self) -> Tuple[float, float]:
        if len(self.processed_requests_1) > 0:
            min_len = min(len(self.arrival_times_1), len(self.processed_requests_1))
            total_time_1 = sum(self.processed_requests_1[i] - self.arrival_times_1[i] for i in range(min_len))
            avg_time_1 = total_time_1 / len(self.processed_requests_1)
        else:
            avg_time_1 = 0.0
        if len(self.processed_requests_2) > 0:
            min_len = min(len(self.arrival_times_2), len(self.processed_requests_2))
            total_time_2 = sum(self.processed_requests_2[i] - self.arrival_times_2[i] for i in range(min_len))
            avg_time_2 = total_time_2 / len(self.processed_requests_2)
        else:
            avg_time_2 = 0.0
        return avg_time_1, avg_time_2

    def _start_service_if_possible(self):
        if self.current_state == self.Gamma1 and self.q1 > 0 and not self.Device.service_device:
            self.q1 -= 1
            self.Device.service_device = True
            service_end = self.current_time + self.mu1
            self.Device.service_end_time = service_end
            self.processed_requests_1.append(service_end)
            self.stats.first_flow_services_started += 1
        elif self.current_state == self.Gamma3 and self.q2 > 0 and not self.Device.service_device:
            self.q2 -= 1
            self.Device.service_device = True
            service_end = self.current_time + self.mu2
            self.Device.service_end_time = service_end
            self.processed_requests_2.append(service_end)
            self.stats.second_flow_services_started += 1

    def _change_state(self, new_state: ServiceDeviceStates):
        old_name = self.current_state.name
        new_name = new_state.name
        self.stats.add_transition(old_name, new_name)
        self.stats.state_durations[old_name] += self.current_time - self.state_start_time

        if old_name == "Gamma1" and new_name == "Gamma1":
            self.stats.current_gamma1_burst += 1
        elif old_name == "Gamma1" and new_name != "Gamma1":
            self.stats.gamma1_bursts.append(self.stats.current_gamma1_burst)
            self.stats.current_gamma1_burst = 1

        if old_name == "Gamma4" and new_name == "Gamma1":
            self.stats.full_cycles_completed += 1

        self.current_state = new_state
        self.state_start_time = self.current_time
        self.stats.state_entries[new_name] += 1

    def _finalize_stats(self):
        self.stats.state_durations[self.current_state.name] += self.current_time - self.state_start_time
        if self.current_state.name == "Gamma1":
            self.stats.gamma1_bursts.append(self.stats.current_gamma1_burst)

    @staticmethod
    def _linear_regression_metrics(t: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        if len(t) < 2 or np.ptp(t) <= 0:
            return {"slope": 0.0, "intercept": float(y[0]) if len(y) else 0.0, "r2": 0.0}
        coeffs = np.polyfit(t, y, 1)
        slope = float(coeffs[0])
        intercept = float(coeffs[1])
        y_hat = slope * t + intercept
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        return {"slope": slope, "intercept": intercept, "r2": r2}

    @staticmethod
    def _sample_series(t: np.ndarray, y: np.ndarray, step: float, start_time: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        if len(t) == 0:
            return np.array([]), np.array([])
        end_time = float(t[-1])
        if end_time <= start_time:
            return np.array([]), np.array([])
        sample_times = np.arange(start_time, end_time + 1e-12, step)
        idx = np.searchsorted(t, sample_times, side="right") - 1
        idx = np.clip(idx, 0, len(y) - 1)
        sample_values = y[idx]
        return sample_times, sample_values.astype(float)

    def _compute_common_metrics(self, simulation_time: float, regression_step: float, regression_tail_fraction: float):
        total_q1_area = 0.0
        total_q2_area = 0.0
        for i in range(1, len(self.time_points)):
            dt = self.time_points[i] - self.time_points[i - 1]
            total_q1_area += self.queue_history_1[i - 1] * dt
            total_q2_area += self.queue_history_2[i - 1] * dt

        avg_q1 = total_q1_area / simulation_time if simulation_time > 0 else 0.0
        avg_q2 = total_q2_area / simulation_time if simulation_time > 0 else 0.0
        avg_time_1, avg_time_2 = self.calculate_avg_time_in_system()

        g11 = self.stats.transition_counts.get(("Gamma1", "Gamma1"), 0)
        g12 = self.stats.transition_counts.get(("Gamma1", "Gamma2"), 0)
        g21 = self.stats.transition_counts.get(("Gamma2", "Gamma1"), 0)
        g23 = self.stats.transition_counts.get(("Gamma2", "Gamma3"), 0)
        g41 = self.stats.transition_counts.get(("Gamma4", "Gamma1"), 0)

        mean_gamma1_burst = float(np.mean(self.stats.gamma1_bursts)) if self.stats.gamma1_bursts else 0.0
        loops_per_completed_cycle = g11 / g41 if g41 > 0 else float("inf") if g11 > 0 else 0.0
        returns_per_completed_cycle = g21 / g41 if g41 > 0 else float("inf") if g21 > 0 else 0.0
        gamma1_visits_per_cycle = (g11 + g12) / g41 if g41 > 0 else float("inf") if (g11 + g12) > 0 else 0.0

        q_total = np.array(self.queue_history_1, dtype=float) + np.array(self.queue_history_2, dtype=float)
        t = np.array(self.time_points, dtype=float)

        slope_tail = 0.0
        if len(t) >= 5:
            start_idx = int(0.7 * len(t))
            t_tail = t[start_idx:]
            q_tail = q_total[start_idx:]
            if len(t_tail) >= 2 and np.ptp(t_tail) > 0:
                slope_tail = float(np.polyfit(t_tail, q_tail, 1)[0])

        sample_times_full, sample_values_full = self._sample_series(t, q_total, regression_step, 0.0)
        full_reg = self._linear_regression_metrics(sample_times_full, sample_values_full) if len(sample_times_full) >= 2 else {"slope": 0.0, "intercept": 0.0, "r2": 0.0}

        tail_start = simulation_time * (1.0 - regression_tail_fraction)
        sample_times_tail, sample_values_tail = self._sample_series(t, q_total, regression_step, tail_start)
        tail_reg = self._linear_regression_metrics(sample_times_tail, sample_values_tail) if len(sample_times_tail) >= 2 else {"slope": 0.0, "intercept": 0.0, "r2": 0.0}

        state_time_fractions = {
            state: dur / simulation_time if simulation_time > 0 else 0.0
            for state, dur in self.stats.state_durations.items()
        }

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
            "transition_counts": dict(self.stats.transition_counts),
            "state_entries": dict(self.stats.state_entries),
            "state_durations": dict(self.stats.state_durations),
            "state_time_fractions": state_time_fractions,
            "gamma1_bursts": list(self.stats.gamma1_bursts),
            "mean_gamma1_burst": mean_gamma1_burst,
            "full_cycles_completed": self.stats.full_cycles_completed,
            "loops_gamma1_to_gamma1": g11,
            "forward_gamma1_to_gamma2": g12,
            "returns_gamma2_to_gamma1": g21,
            "forward_gamma2_to_gamma3": g23,
            "gamma4_to_gamma1": g41,
            "loops_per_completed_cycle": loops_per_completed_cycle,
            "returns_per_completed_cycle": returns_per_completed_cycle,
            "gamma1_visits_per_cycle": gamma1_visits_per_cycle,
            "first_flow_services_started": self.stats.first_flow_services_started,
            "second_flow_services_started": self.stats.second_flow_services_started,
            "queue_total_tail_slope": slope_tail,
            "queue_regression_step": regression_step,
            "queue_regression_tail_fraction": regression_tail_fraction,
            "queue_regression_slope_full": full_reg["slope"],
            "queue_regression_intercept_full": full_reg["intercept"],
            "queue_regression_r2_full": full_reg["r2"],
            "queue_regression_slope_tail": tail_reg["slope"],
            "queue_regression_intercept_tail": tail_reg["intercept"],
            "queue_regression_r2_tail": tail_reg["r2"],
            "queue_regression_points_full": int(len(sample_times_full)),
            "queue_regression_points_tail": int(len(sample_times_tail)),
        }

    def run_simulation(self, simulation_time: float, initial_state: Optional[Dict] = None, regression_step: float = 100.0, regression_tail_fraction: float = 0.4):
        if initial_state is not None:
            self.restore_state(initial_state)
        while self.current_time < simulation_time:
            self.time_points.append(self.current_time)
            self.queue_history_1.append(self.q1)
            self.queue_history_2.append(self.q2)

            next_req1 = self.first_flow_request_queue[0] if self.first_flow_request_queue else float("inf")
            next_req2 = self.second_flow_request_queue[0] if self.second_flow_request_queue else float("inf")
            next_state_end = self.state_start_time + self.current_state.time
            next_service_end = self.Device.service_end_time if self.Device.service_device else float("inf")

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
                if self.current_state == self.Gamma1 and not self.Device.service_device:
                    self.Device.service_device = True
                    service_end = req_time + self.mu1
                    self.Device.service_end_time = service_end
                    self.processed_requests_1.append(service_end)
                    self.stats.first_flow_services_started += 1
                else:
                    self.q1 += 1

            elif next_event_type == "req2":
                req_time = self.second_flow_request_queue.popleft()
                self.arrival_times_2.append(req_time)
                if self.current_state == self.Gamma3 and not self.Device.service_device:
                    self.Device.service_device = True
                    service_end = req_time + self.mu2
                    self.Device.service_end_time = service_end
                    self.processed_requests_2.append(service_end)
                    self.stats.second_flow_services_started += 1
                else:
                    self.q2 += 1

            elif next_event_type == "state_end":
                if self.current_state == self.Gamma1:
                    new_state = self.Gamma1 if self.q1 > self.h else self.Gamma2
                    self._change_state(new_state)
                elif self.current_state == self.Gamma2:
                    new_state = self.Gamma1 if self.q1 >= self.h else self.Gamma3
                    self._change_state(new_state)
                    self._start_service_if_possible()
                elif self.current_state == self.Gamma3:
                    self._change_state(self.Gamma4)
                elif self.current_state == self.Gamma4:
                    self._change_state(self.Gamma1)
                    self._start_service_if_possible()

            elif next_event_type == "service_end":
                self.Device.service_device = False
                self.Device.service_end_time = float("inf")
                self._start_service_if_possible()

        self._finalize_stats()
        return self._compute_common_metrics(simulation_time, regression_step, regression_tail_fraction)
