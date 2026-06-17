import matplotlib.pyplot as plt
import numpy as np
import os
import csv
from support import AllSystem


def smart_search_optimal_h(
    simulation_class,
    simulation_time,
    h_range=(1, 30),
    coarse_step=1,
    save_dir="results",
    plot_folder="plots",
    seed=42,
    **params
):
    plot_path = os.path.join(save_dir, plot_folder)
    os.makedirs(plot_path, exist_ok=True)

    mu1 = params.get("mu1", 1.0)
    mu2 = params.get("mu2", 0.5)
    T1 = params.get("T1", 9.0)
    T2 = params.get("T2", 1.0)
    T3 = params.get("T3", 5.5)
    T4 = params.get("T4", 1.0)
    lambda1 = params.get("lambda1", 0.5)
    lambda2 = params.get("lambda2", 0.5)

    def run_for_h(h):
        np.random.seed(seed)

        system = simulation_class(
            mu1=mu1,
            mu2=mu2,
            T1=T1,
            T2=T2,
            T3=T3,
            T4=T4,
            h=h,
        )

        system.generate_initial_requests(
            lambda1=lambda1,
            lambda2=lambda2,
            max_time=simulation_time,
        )

        initial_state = system.save_state()

        result = system.run_simulation(
            simulation_time=simulation_time,
            initial_state=initial_state,
        )

        return {
            "h": h,
            "avg_queue_1": result["avg_queue_1"],
            "avg_queue_2": result["avg_queue_2"],
            "avg_system_time_1": result["avg_system_time_1"],
            "avg_system_time_2": result["avg_system_time_2"],
            "processed_1": result["processed_1"],
            "processed_2": result["processed_2"],
        }

    h_min, h_max = h_range
    h_values = list(range(h_min, h_max + 1, coarse_step))

    results = [run_for_h(h) for h in h_values]

    imbalance = [
        abs(r["avg_queue_1"] - r["avg_queue_2"])
        + abs(r["avg_system_time_1"] - r["avg_system_time_2"])
        for r in results
    ]

    best_index = int(np.argmin(imbalance))
    best_h = results[best_index]["h"]

    h_vals = [r["h"] for r in results]
    q1 = [r["avg_queue_1"] for r in results]
    q2 = [r["avg_queue_2"] for r in results]
    t1 = [r["avg_system_time_1"] for r in results]
    t2 = [r["avg_system_time_2"] for r in results]

    csv_path = os.path.join(save_dir, f"h_search_t{int(simulation_time)}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    plt.figure(figsize=(12, 6))

    plt.plot(h_vals, q1, "o-", label="Average queue 1")
    plt.plot(h_vals, q2, "o-", label="Average queue 2")
    plt.plot(h_vals, t1, "--", label="Time in system 1")
    plt.plot(h_vals, t2, "--", label="Time in system 2")

    plt.axvline(
        x=best_h,
        color="red",
        linestyle=":",
        linewidth=2,
        label=f"Best h = {best_h}",
    )

    plt.scatter(
        best_h,
        q1[best_index],
        color="red",
        s=90,
        edgecolors="black",
        zorder=5,
    )

    plt.scatter(
        best_h,
        q2[best_index],
        color="red",
        s=90,
        edgecolors="black",
        zorder=5,
    )

    plt.xlabel("Threshold h")
    plt.ylabel("Metric value")
    plt.title(f"Threshold h selection, Tsim = {simulation_time}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(plot_path, f"h_vs_metrics_t{int(simulation_time)}.png"),
        dpi=300,
    )
    plt.close()

    return best_h, results


def search_optimal_h_across_times(
    simulation_class,
    times,
    h_range=(1, 30),
    coarse_step=1,
    base_save_dir="results",
    **params
):
    os.makedirs(base_save_dir, exist_ok=True)

    run_folder = os.path.join(base_save_dir, params.get("run_name", "run1"))
    plots_folder = os.path.join(run_folder, "plots")
    os.makedirs(plots_folder, exist_ok=True)

    optimal_h_results = []

    log_path = os.path.join(run_folder, "system_parameters.txt")

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("Input system parameters:\n")
        for key, value in params.items():
            log_file.write(f"{key} = {value}\n")

        log_file.write("\nSearch results for h:\n")

        for sim_time in times:
            print(f"Searching h for simulation time {sim_time}...")

            best_h, _ = smart_search_optimal_h(
                simulation_class=simulation_class,
                simulation_time=sim_time,
                h_range=h_range,
                coarse_step=coarse_step,
                save_dir=run_folder,
                plot_folder="plots",
                **params,
            )

            optimal_h_results.append((sim_time, best_h))
            log_file.write(f"Simulation time {sim_time}: h = {best_h}\n")

    times_plot = [r[0] for r in optimal_h_results]
    h_plot = [r[1] for r in optimal_h_results]

    plt.figure(figsize=(10, 6))
    plt.plot(times_plot, h_plot, "o-", linewidth=2.5, markersize=6)
    plt.xlabel("Simulation time")
    plt.ylabel("Best h")
    plt.title("Best h depending on simulation time")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(run_folder, "summary_h_vs_time.png"),
        dpi=300,
    )
    plt.close()

    return optimal_h_results


def main():
    times = [100, 300, 500, 700, 1000, 3000, 5000, 10000]

    params = {
        "mu1": 1.0,
        "mu2": 0.5,
        "T1": 10.0,
        "T2": 1.0,
        "T3": 5.0,
        "T4": 1.0,
        "lambda1": 0.5,
        "lambda2": 0.5,
        "run_name": "experiment_h_search",
    }

    results = search_optimal_h_across_times(
        simulation_class=AllSystem,
        times=times,
        h_range=(1, 30),
        coarse_step=1,
        base_save_dir="results",
        **params,
    )

    print("Search results:", results)


if __name__ == "__main__":
    main()
