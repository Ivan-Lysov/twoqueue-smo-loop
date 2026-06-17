import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from support import AllSystem


def find_minimal_queues_T1_T3_dynamic_step(
    simulation_time=10000.0,
    T1_range=(1.0, 10.0),
    T3_range=(1.0, 10.0),
    T2=1.0,
    T4=1.0,
    mu1=1.0,
    mu2=0.5,
    lambda1=0.5,
    lambda2=0.5,
    save_folder="results_min_total_dynamic",
):
    os.makedirs(save_folder, exist_ok=True)

    step_T1 = mu1
    step_T3 = mu2

    results = []

    for T1 in np.arange(T1_range[0], T1_range[1] + step_T1, step_T1):
        for T3 in np.arange(T3_range[0], T3_range[1] + step_T3, step_T3):
            T1 = round(T1, 5)
            T3 = round(T3, 5)

            system = AllSystem(
                mu1=mu1,
                mu2=mu2,
                T1=T1,
                T2=T2,
                T3=T3,
                T4=T4,
                h=5,
            )
            system.generate_initial_requests(
                lambda1=lambda1,
                lambda2=lambda2,
                max_time=simulation_time,
            )
            initial_state = system.save_state()
            result = system.run_cyclic_simulation(
                simulation_time=simulation_time,
                initial_state=initial_state,
            )

            avg_q1 = result["avg_queue_1"]
            avg_q2 = result["avg_queue_2"]
            total_avg = avg_q1 + avg_q2

            results.append(
                {
                    "T1": T1,
                    "T3": T3,
                    "avg_queue_1": avg_q1,
                    "avg_queue_2": avg_q2,
                    "total_avg_queue": total_avg,
                }
            )

    df = pd.DataFrame(results)
    df_sorted = df.sort_values(by="total_avg_queue")
    df_sorted.to_csv(
        os.path.join(save_folder, "T1_T3_min_total_avg_queue.csv"),
        index=False,
    )

    best_row = df_sorted.iloc[0]
    best_T1 = best_row["T1"]
    best_T3 = best_row["T3"]
    best_value = best_row["total_avg_queue"]

    pivot = df.pivot(index="T1", columns="T3", values="total_avg_queue")

    plt.figure(figsize=(10, 6))
    plt.title("Minimization of the total average queue length")
    plt.xlabel("T3")
    plt.ylabel("T1")

    plt.imshow(pivot, origin="lower", aspect="auto", cmap="YlGnBu")
    plt.colorbar(label="avg_queue_1 + avg_queue_2")

    plt.xticks(
        ticks=np.arange(len(pivot.columns)),
        labels=np.round(pivot.columns.astype(float), 2),
    )
    plt.yticks(
        ticks=np.arange(len(pivot.index)),
        labels=np.round(pivot.index.astype(float), 2),
    )

    x_idx = list(pivot.columns).index(best_T3)
    y_idx = list(pivot.index).index(best_T1)

    plt.scatter(
        x_idx,
        y_idx,
        color="red",
        s=120,
        edgecolors="black",
        label=f"Best pair: T1={best_T1}, T3={best_T3}",
    )

    plt.text(
        x_idx + 0.15,
        y_idx + 0.15,
        f"({best_T1}, {best_T3})",
        color="red",
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
    )

    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, "heatmap_min_total_avg_queue.png"))
    plt.show()

    print("\nBest parameter pair:")
    print(f"T1 = {best_T1}, T3 = {best_T3}, total_avg_queue = {best_value}")

    return df_sorted


def main():
    df = find_minimal_queues_T1_T3_dynamic_step(
        simulation_time=10000,
        T1_range=(1.0, 10.0),
        T3_range=(1.0, 10.0),
        mu1=1.0,
        mu2=0.5,
        lambda1=0.5,
        lambda2=0.5,
        save_folder="results_min_total_dynamic",
    )

    print("\nTop 5 T1 and T3 combinations with minimal total average queue length:")
    print(df.head())


if __name__ == "__main__":
    main()
