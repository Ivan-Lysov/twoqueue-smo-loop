import matplotlib.pyplot as plt
import numpy as np
from support import AllSystem


def visualize_queues(results1, results2):
    plt.style.use("ggplot")

    fig1, ax1 = plt.subplots(figsize=(14, 8), num="Adaptive mode")
    fig2, ax2 = plt.subplots(figsize=(14, 8), num="Cyclic mode")

    def plot_single(ax, results, mode):
        if mode == "cyclic":
            color1, color2 = "green", "purple"
            label1 = "Queue 1 (cyclic)"
            label2 = "Queue 2 (cyclic)"
            title = "Queue dynamics - cyclic mode"
        else:
            color1, color2 = "red", "blue"
            label1 = "Queue 1 (adaptive)"
            label2 = "Queue 2 (adaptive)"
            title = "Queue dynamics - adaptive mode"

        ax.step(
            results["time_points"],
            results["queue_1"],
            where="post",
            color=color1,
            linewidth=2.5,
            alpha=0.8,
            label=label1,
        )
        ax.step(
            results["time_points"],
            results["queue_2"],
            where="post",
            color=color2,
            linewidth=2.5,
            alpha=0.8,
            label=label2,
        )

        avg1 = results["avg_queue_1"]
        avg2 = results["avg_queue_2"]

        ax.axhline(
            y=avg1,
            color=color1,
            linestyle=":",
            alpha=0.5,
            label=f"Average {label1}: {avg1:.2f}",
        )
        ax.axhline(
            y=avg2,
            color=color2,
            linestyle=":",
            alpha=0.5,
            label=f"Average {label2}: {avg2:.2f}",
        )

        ax.set_xlabel("Simulation time", fontsize=12, labelpad=10)
        ax.set_ylabel("Queue length", fontsize=12, labelpad=10)
        ax.set_title(title, fontsize=14, pad=20)
        ax.legend(
            fontsize=14,
            frameon=True,
            framealpha=0.95,
            edgecolor="black",
            borderpad=1.3,
            labelspacing=0.9,
            handlelength=2.8,
        )

        ax.grid(True, axis="y", linestyle="--", alpha=0.7)

    plot_single(ax1, results1, "default")
    plot_single(ax2, results2, "cyclic")

    fig1.savefig(
        "queues_main_mode.pdf",
        bbox_inches="tight",
    )
    fig1.savefig(
        "queues_main_mode.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig2.savefig(
        "queues_cyclic_mode.pdf",
        bbox_inches="tight",
    )
    fig2.savefig(
        "queues_cyclic_mode.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()


def print_simulation_stats(results, label):
    print(f"\n{label.center(50, '=')}")
    print(f"Simulation time: {results['simulation_time']:.2f}")
    print(f"Processed requests, flow 1: {results['processed_1']}")
    print(f"Processed requests, flow 2: {results['processed_2']}")
    print(f"Average time in system, flow 1: {results['avg_system_time_1']:.2f}")
    print(f"Average time in system, flow 2: {results['avg_system_time_2']:.2f}")
    print(f"Average queue length 1: {results['avg_queue_1']:.2f}")
    print(f"Average queue length 2: {results['avg_queue_2']:.2f}")
    print(
        f"Mean average queue length: "
        f"{(results['avg_queue_1'] + results['avg_queue_2']) / 2:.2f}"
    )


def main():
    system = AllSystem(
        mu1=1.0,
        mu2=0.5,
        T1=9.0,
        T2=1.0,
        T3=4.5,
        T4=1.0,
        h=3,
    )
    system.generate_initial_requests(
        lambda1=0.5,
        lambda2=0.5,
        max_time=1000.0,
    )
    initial_state = system.save_state()

    results = system.run_simulation(
        simulation_time=1000.0,
        initial_state=initial_state,
    )
    print_simulation_stats(results, "Adaptive algorithm")

    results_cyclic = system.run_cyclic_simulation(
        simulation_time=1000.0,
        initial_state=initial_state,
    )
    print_simulation_stats(results_cyclic, "Cyclic algorithm")

    visualize_queues(results, results_cyclic)


if __name__ == "__main__":
    main()
