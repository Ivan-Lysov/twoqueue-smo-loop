from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import pandas as pd

from support_regression import InstrumentedAllSystemRegression


def build_logger(output_dir: str) -> logging.Logger:
    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger("twoqueue_dynamic_parallel")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(
        os.path.join(output_dir, "run_console.log"),
        encoding="utf-8",
    )
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def _sample_series(
    t: np.ndarray,
    y: np.ndarray,
    step: float,
    start_time: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(t) == 0:
        return np.array([]), np.array([])
    end_time = float(t[-1])
    if end_time <= start_time:
        return np.array([]), np.array([])
    sample_times = np.arange(start_time, end_time + 1e-12, step)
    idx = np.searchsorted(t, sample_times, side="right") - 1
    idx = np.clip(idx, 0, len(y) - 1)
    return sample_times, y[idx].astype(float)


def _linear_regression_metrics(t: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    if len(t) < 2 or np.ptp(t) <= 0:
        return {
            "slope": 0.0,
            "intercept": float(y[0]) if len(y) else 0.0,
            "r2": 0.0,
        }

    coeffs = np.polyfit(t, y, 1)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])
    y_hat = slope * t + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    return {
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
    }


def classify_queue(
    avg_queue: float,
    slope_tail: float,
    r2_tail: float,
    threshold: float,
    slope_threshold: float,
    r2_threshold: float,
) -> str:
    del avg_queue
    del threshold

    if slope_tail >= slope_threshold and r2_tail >= r2_threshold:
        return "unbounded"

    return "bounded"


def classify_pair(q1_status: str, q2_status: str) -> str:
    if q1_status == "bounded" and q2_status == "bounded":
        return "green"
    if q1_status == "unbounded" and q2_status == "unbounded":
        return "red"
    return "yellow"


def run_single_configuration_twoqueue(
    simulation_time: float,
    lambda1: float,
    lambda2: float,
    seed: Optional[int] = None,
    **params,
) -> Dict:
    if seed is not None:
        np.random.seed(seed)

    system = InstrumentedAllSystemRegression(
        mu1=params["mu1"],
        mu2=params["mu2"],
        T1=params["T1"],
        T2=params["T2"],
        T3=params["T3"],
        T4=params["T4"],
        h=params["h"],
    )

    system.generate_initial_requests(
        lambda1=lambda1,
        lambda2=lambda2,
        max_time=simulation_time,
    )

    result = system.run_simulation(
        simulation_time=simulation_time,
        initial_state=system.save_state(),
        regression_step=params.get("regression_step", 100.0),
        regression_tail_fraction=params.get("regression_tail_fraction", 0.4),
    )

    t = np.array(result["time_points"], dtype=float)
    q1 = np.array(result["queue_1"], dtype=float)
    q2 = np.array(result["queue_2"], dtype=float)
    step = params.get("regression_step", 100.0)
    tail_fraction = params.get("regression_tail_fraction", 0.4)
    tail_start = simulation_time * (1.0 - tail_fraction)

    t_q1_tail, y_q1_tail = _sample_series(t, q1, step, tail_start)
    t_q2_tail, y_q2_tail = _sample_series(t, q2, step, tail_start)

    reg_q1_tail = (
        _linear_regression_metrics(t_q1_tail, y_q1_tail)
        if len(t_q1_tail) >= 2
        else {"slope": 0.0, "intercept": 0.0, "r2": 0.0}
    )
    reg_q2_tail = (
        _linear_regression_metrics(t_q2_tail, y_q2_tail)
        if len(t_q2_tail) >= 2
        else {"slope": 0.0, "intercept": 0.0, "r2": 0.0}
    )

    cycle_time = params["T1"] + params["T2"] + params["T3"] + params["T4"]
    q1_threshold = (
        params.get("queue1_threshold_scale", 1.0)
        * lambda1
        * cycle_time
    )
    q2_threshold = (
        params.get("queue2_threshold_scale", 1.0)
        * lambda2
        * cycle_time
    )

    q1_status = classify_queue(
        avg_queue=result["avg_queue_1"],
        slope_tail=reg_q1_tail["slope"],
        r2_tail=reg_q1_tail["r2"],
        threshold=q1_threshold,
        slope_threshold=params.get("slope_threshold", 0.001),
        r2_threshold=params.get("r2_threshold", 0.2),
    )
    q2_status = classify_queue(
        avg_queue=result["avg_queue_2"],
        slope_tail=reg_q2_tail["slope"],
        r2_tail=reg_q2_tail["r2"],
        threshold=q2_threshold,
        slope_threshold=params.get("slope_threshold", 0.001),
        r2_threshold=params.get("r2_threshold", 0.2),
    )

    pair_regime = classify_pair(q1_status, q2_status)

    row = {
        "lambda1": lambda1,
        "lambda2": lambda2,
        "avg_queue_1": result["avg_queue_1"],
        "avg_queue_2": result["avg_queue_2"],
        "avg_total_queue": result["avg_queue_1"] + result["avg_queue_2"],
        "queue1_dynamic_threshold": q1_threshold,
        "queue2_dynamic_threshold": q2_threshold,
        "q1_slope_tail": reg_q1_tail["slope"],
        "q1_r2_tail": reg_q1_tail["r2"],
        "q2_slope_tail": reg_q2_tail["slope"],
        "q2_r2_tail": reg_q2_tail["r2"],
        "q1_status": q1_status,
        "q2_status": q2_status,
        "pair_regime": pair_regime,
        "mean_gamma1_burst": result["mean_gamma1_burst"],
        "loops_per_completed_cycle": result["loops_per_completed_cycle"],
        "returns_per_completed_cycle": result["returns_per_completed_cycle"],
        "state_time_fraction_Gamma1": result["state_time_fractions"]["Gamma1"],
        "state_time_fraction_Gamma2": result["state_time_fractions"]["Gamma2"],
        "state_time_fraction_Gamma3": result["state_time_fractions"]["Gamma3"],
        "state_time_fraction_Gamma4": result["state_time_fractions"]["Gamma4"],
    }
    return row


def _evaluate_point(
    task: Tuple[float, float, float, int, int, Dict],
) -> Tuple[Dict, List[Dict]]:
    lam1, lam2, simulation_time, repeats, base_seed, params = task
    per_run, raw_rows = [], []

    for rep in range(repeats):
        seed = base_seed + rep
        row = run_single_configuration_twoqueue(
            simulation_time=simulation_time,
            lambda1=lam1,
            lambda2=lam2,
            seed=seed,
            **params,
        )
        row["repeat"] = rep + 1
        row["seed"] = seed
        raw_rows.append(dict(row))
        per_run.append(row)

    avg_row = {"lambda1": lam1, "lambda2": lam2}
    numeric_keys = [
        k
        for k, v in per_run[0].items()
        if isinstance(v, (int, float, np.floating))
        and k not in ["lambda1", "lambda2", "repeat", "seed"]
    ]

    for key in numeric_keys:
        avg_row[key] = float(np.mean([r[key] for r in per_run]))

    avg_row["q1_status"] = classify_queue(
        avg_queue=avg_row["avg_queue_1"],
        slope_tail=avg_row["q1_slope_tail"],
        r2_tail=avg_row["q1_r2_tail"],
        threshold=avg_row["queue1_dynamic_threshold"],
        slope_threshold=params.get("slope_threshold", 0.001),
        r2_threshold=params.get("r2_threshold", 0.2),
    )

    avg_row["q2_status"] = classify_queue(
        avg_queue=avg_row["avg_queue_2"],
        slope_tail=avg_row["q2_slope_tail"],
        r2_tail=avg_row["q2_r2_tail"],
        threshold=avg_row["queue2_dynamic_threshold"],
        slope_threshold=params.get("slope_threshold", 0.001),
        r2_threshold=params.get("r2_threshold", 0.2),
    )

    avg_row["pair_regime"] = classify_pair(
        avg_row["q1_status"],
        avg_row["q2_status"],
    )

    for status_col in ["q1_status", "q2_status", "pair_regime"]:
        votes = [r[status_col] for r in per_run]
        avg_row[status_col] = max(set(votes), key=votes.count)

    return avg_row, raw_rows


def _save_heatmap(
    df: pd.DataFrame,
    value_col: str,
    output_dir: str,
    filename: str,
    title: str,
    vmax: Optional[float] = None,
    vmin: float = 0.0,
) -> None:
    pivot = (
        df.pivot(index="lambda1", columns="lambda2", values=value_col)
        .sort_index()
        .sort_index(axis=1)
    )

    plt.figure(figsize=(10, 7))
    im = plt.imshow(
        pivot.values,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    plt.title(title)
    plt.xlabel("lambda2")
    plt.ylabel("lambda1")
    plt.xticks(
        range(len(pivot.columns)),
        [f"{x:.2f}" for x in pivot.columns],
        rotation=45,
    )
    plt.yticks(
        range(len(pivot.index)),
        [f"{y:.2f}" for y in pivot.index],
    )
    cbar = plt.colorbar(im)
    cbar.set_label(title)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=160)
    plt.close()


def _save_pair_regime_map(df: pd.DataFrame, output_dir: str) -> None:
    order = {"green": 0, "yellow": 1, "red": 2}
    pivot = (
        df.assign(regime_num=df["pair_regime"].map(order))
        .pivot(index="lambda1", columns="lambda2", values="regime_num")
        .sort_index()
        .sort_index(axis=1)
    )

    cmap = ListedColormap(["#2ca02c", "#ffdd57", "#d62728"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    plt.figure(figsize=(10, 7))
    im = plt.imshow(
        pivot.values,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        norm=norm,
    )
    plt.title("Queue boundedness region map")
    plt.xlabel("lambda2")
    plt.ylabel("lambda1")
    plt.xticks(
        range(len(pivot.columns)),
        [f"{x:.2f}" for x in pivot.columns],
        rotation=45,
    )
    plt.yticks(
        range(len(pivot.index)),
        [f"{y:.2f}" for y in pivot.index],
    )
    cbar = plt.colorbar(im, ticks=[0, 1, 2])
    cbar.set_ticklabels(["both bounded", "one growing", "both growing"])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "heatmap_pair_regime_map.png"), dpi=160)
    plt.close()


def sweep_twoqueue_dynamic_parallel(
    simulation_time: float,
    lambda1_range=(0.1, 1.5),
    lambda2_range=(0.1, 1.5),
    lambda_step: float = 0.1,
    repeats: int = 3,
    output_dir: str = "results_twoqueue_dynamic_parallel",
    max_workers: Optional[int] = None,
    verbose: bool = True,
    **params,
) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    logger = build_logger(output_dir)

    lambda1_values = np.round(
        np.arange(lambda1_range[0], lambda1_range[1] + 1e-12, lambda_step),
        6,
    )
    lambda2_values = np.round(
        np.arange(lambda2_range[0], lambda2_range[1] + 1e-12, lambda_step),
        6,
    )

    base_seed = int(params.pop("seed", 12345))
    tasks = []
    case_idx = 0

    for lam1 in lambda1_values:
        for lam2 in lambda2_values:
            tasks.append(
                (
                    float(lam1),
                    float(lam2),
                    simulation_time,
                    repeats,
                    base_seed + case_idx * 1000,
                    dict(params),
                )
            )
            case_idx += 1

    if max_workers is None:
        cpu = os.cpu_count() or 2
        max_workers = max(1, cpu - 1)

    logger.info(
        "=== Starting parallel experiment: separate queue classification ==="
    )
    logger.info(
        f"simulation_time={simulation_time}, "
        f"lambda1_range={lambda1_range}, "
        f"lambda2_range={lambda2_range}, "
        f"step={lambda_step}, "
        f"repeats={repeats}, "
        f"max_workers={max_workers}"
    )
    logger.info(
        f"dynamic thresholds: "
        f"q1=lambda1*(T1+T2+T3+T4)*"
        f"{params.get('queue1_threshold_scale', 1.0)}, "
        f"q2=lambda2*(T1+T2+T3+T4)*"
        f"{params.get('queue2_threshold_scale', 1.0)}"
    )

    rows, raw_rows = [], []

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        future_map = {
            ex.submit(_evaluate_point, task): (task[0], task[1])
            for task in tasks
        }
        done = 0

        for fut in as_completed(future_map):
            lam1, lam2 = future_map[fut]
            avg_row, point_raw = fut.result()
            rows.append(avg_row)
            raw_rows.extend(point_raw)
            done += 1

            if verbose:
                logger.info(
                    f"[{done}/{len(tasks)}] "
                    f"lambda1={lam1:.2f}, "
                    f"lambda2={lam2:.2f} -> "
                    f"regime={avg_row['pair_regime']}, "
                    f"q1={avg_row['q1_status']}, "
                    f"q2={avg_row['q2_status']}, "
                    f"avg_q=({avg_row['avg_queue_1']:.2f}, "
                    f"{avg_row['avg_queue_2']:.2f})"
                )

    df = (
        pd.DataFrame(rows)
        .sort_values(["lambda1", "lambda2"])
        .reset_index(drop=True)
    )
    raw_df = pd.DataFrame(raw_rows)

    df.to_csv(
        os.path.join(output_dir, "twoqueue_dynamic_metrics.csv"),
        index=False,
    )
    raw_df.to_csv(
        os.path.join(output_dir, "twoqueue_dynamic_raw_runs.csv"),
        index=False,
    )

    with open(os.path.join(output_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "simulation_time": simulation_time,
                "lambda1_range": lambda1_range,
                "lambda2_range": lambda2_range,
                "lambda_step": lambda_step,
                "repeats": repeats,
                **params,
                "seed": base_seed,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    _save_heatmap(
        df,
        "avg_queue_1",
        output_dir,
        "heatmap_avg_queue_1.png",
        "Average queue 1",
        vmax=params.get("avg_queue_vmax", 500.0),
    )
    _save_heatmap(
        df,
        "avg_queue_2",
        output_dir,
        "heatmap_avg_queue_2.png",
        "Average queue 2",
        vmax=params.get("avg_queue_vmax", 500.0),
    )
    _save_heatmap(
        df,
        "q1_slope_tail",
        output_dir,
        "heatmap_q1_slope_tail.png",
        "Q1 regression slope (tail)",
        vmax=params.get("q1_slope_vmax", 0.25),
    )
    _save_heatmap(
        df,
        "q2_slope_tail",
        output_dir,
        "heatmap_q2_slope_tail.png",
        "Q2 regression slope (tail)",
        vmax=params.get("q2_slope_vmax", 0.5),
    )

    _save_pair_regime_map(df, output_dir)

    with open(os.path.join(output_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("Experiment summary\n")
        f.write("==================\n")
        f.write(df["pair_regime"].value_counts().to_string() + "\n\n")
        f.write("Queue 1:\n")
        f.write(df["q1_status"].value_counts().to_string() + "\n\n")
        f.write("Queue 2:\n")
        f.write(df["q2_status"].value_counts().to_string() + "\n")

    logger.info("=== Experiment finished ===")
    logger.info(df["pair_regime"].value_counts().to_string())
    logger.info(f"Files saved to: {output_dir}")

    return df


if __name__ == "__main__":
    df = sweep_twoqueue_dynamic_parallel(
        simulation_time=100000.0,
        lambda1_range=(0.2, 1.0),
        lambda2_range=(0.2, 1.0),
        lambda_step=0.017,
        repeats=3,
        output_dir="dynamic_parallel_02-1.0_l1_02-0.1.0_l2_0017s_3r_100000_NEW",
        max_workers=None,
        verbose=True,
        mu1=1.3,
        mu2=0.6,
        T1=6.0,
        T2=1.0,
        T3=5.0,
        T4=1.0,
        h=5,
        slope_threshold=0.001,
        r2_threshold=0.2,
        regression_step=100.0,
        regression_tail_fraction=0.4,
        avg_queue_vmax=500.0,
        q1_slope_vmax=0.25,
        q2_slope_vmax=0.5,
        queue1_threshold_scale=1.0,
        queue2_threshold_scale=1.0,
        seed=12345,
    )

    print(df.head())
