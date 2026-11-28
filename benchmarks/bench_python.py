"""Headless 800x500 PNG benchmark for Matplotlib and Seaborn."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Callable


def time_png_workload(
    workload_id: str,
    description: str,
    tmp_png: Path,
    render_fn: Callable[[], None],
) -> dict[str, Any]:
    # Untimed warmup call so lazy initialization/font setup is excluded.
    render_fn()
    png_bytes = tmp_png.stat().st_size if tmp_png.exists() else 0

    t0 = time.perf_counter()
    render_fn()
    probe_ms = (time.perf_counter() - t0) * 1000.0

    if probe_ms > 2500.0:
        iters = 1
    elif probe_ms > 600.0:
        iters = 3
    else:
        iters = 5

    samples: list[float] = [probe_ms]
    for _ in range(iters - 1):
        t = time.perf_counter()
        render_fn()
        samples.append((time.perf_counter() - t) * 1000.0)

    return {
        "id": workload_id,
        "description": description,
        "warm_median_ms": round(statistics.median(samples), 4),
        "warm_min_ms": round(min(samples), 4),
        "png_bytes": png_bytes,
        "iters": iters,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import gaussian_kde

    sns = None
    try:
        import seaborn as _sns  # type: ignore

        sns = _sns
    except Exception:
        pass

    out_dir = args.json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_png = out_dir / "_py_tmp.png"

    rng = np.random.default_rng(12345)

    # Pre-generate deterministic datasets outside timed regions.
    x_100k = np.arange(100_000, dtype=np.float64) * 0.001
    y_100k = np.sin(x_100k * 0.7) + 0.35 * np.cos(x_100k * 7.3)

    x_1m = np.arange(1_000_000, dtype=np.float64) * 0.0001
    y_1m = np.sin(x_1m * 0.5) + 0.4 * np.cos(x_1m * 6.1)

    sx = rng.standard_normal(100_000)
    sy = rng.standard_normal(100_000)

    hm_side = 256
    r_idx = np.arange(hm_side)[:, None] / float(hm_side)
    c_idx = np.arange(hm_side)[None, :] / float(hm_side)
    hm_256 = np.sin(r_idx * 10.0) * np.cos(c_idx * 10.0)

    cf_side = 128
    cf_axis = np.linspace(-3.0, 3.0, cf_side)
    cf_x, cf_y = np.meshgrid(cf_axis, cf_axis)
    cf_z = np.sin(cf_x * 1.4) * np.cos(cf_y * 1.2) + 0.12 * (cf_x * cf_x - cf_y * cf_y)

    hist_samples = rng.standard_normal(100_000)
    kde_grid = np.linspace(-4.2, 4.2, 256)

    s_side = 80
    s_axis = np.linspace(-3.0, 3.0, s_side)
    s_x, s_y = np.meshgrid(s_axis, s_axis)
    s_r = np.hypot(s_x, s_y)
    s_z = np.cos(s_r * 2.0) * np.exp(-0.2 * s_r)

    def mpl_line_100k() -> None:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        ax.plot(x_100k, y_100k, linewidth=1.5)
        ax.set_title("Line 100k")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.savefig(tmp_png, dpi=100)
        plt.close(fig)

    def mpl_line_1m() -> None:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        ax.plot(x_1m, y_1m, linewidth=1.5)
        ax.set_title("Line 1M")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.savefig(tmp_png, dpi=100)
        plt.close(fig)

    def mpl_scatter_100k() -> None:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        ax.scatter(sx, sy, s=4.0, alpha=0.4)
        ax.set_xlim(-4.0, 4.0)
        ax.set_ylim(-4.0, 4.0)
        ax.set_title("Scatter 100k")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.savefig(tmp_png, dpi=100)
        plt.close(fig)

    def mpl_heatmap_256() -> None:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        im = ax.imshow(hm_256, cmap="viridis", aspect="auto", origin="lower")
        fig.colorbar(im, ax=ax)
        ax.set_title("Heatmap 256x256")
        fig.savefig(tmp_png, dpi=100)
        plt.close(fig)

    def mpl_contourf_128() -> None:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        cs = ax.contourf(cf_x, cf_y, cf_z, levels=12, cmap="plasma")
        fig.colorbar(cs, ax=ax)
        ax.set_title("ContourF 128x128")
        fig.savefig(tmp_png, dpi=100)
        plt.close(fig)

    def mpl_hist_kde_100k() -> None:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        ax.hist(hist_samples, bins=40, density=True, alpha=0.6)
        kde = gaussian_kde(hist_samples)
        ax.plot(kde_grid, kde(kde_grid), linewidth=1.8)
        ax.set_title("Hist + KDE 100k")
        fig.savefig(tmp_png, dpi=100)
        plt.close(fig)

    def mpl_surface3d_80() -> None:
        fig = plt.figure(figsize=(8, 5), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(s_x, s_y, s_z, cmap="plasma", rstride=1, cstride=1, linewidth=0)
        ax.set_title("Surface 80x80")
        fig.savefig(tmp_png, dpi=100)
        plt.close(fig)

    mpl_results = [
        time_png_workload("line_100k", "Line 100k points", tmp_png, mpl_line_100k),
        time_png_workload("line_1m", "Line 1M points", tmp_png, mpl_line_1m),
        time_png_workload("scatter_100k", "Scatter 100k points", tmp_png, mpl_scatter_100k),
        time_png_workload("heatmap_256", "Heatmap 256x256", tmp_png, mpl_heatmap_256),
        time_png_workload("contourf_128", "ContourF 128x128 (12 levels)", tmp_png, mpl_contourf_128),
        time_png_workload("hist_kde_100k", "Histogram + KDE 100k", tmp_png, mpl_hist_kde_100k),
        time_png_workload("surface3d_80", "3D Surface 80x80", tmp_png, mpl_surface3d_80),
    ]

    sns_results: list[dict[str, Any]] = []
    if sns is not None:

        def sns_line_100k() -> None:
            fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
            sns.lineplot(x=x_100k, y=y_100k, ax=ax, estimator=None)
            ax.set_title("Line 100k")
            fig.savefig(tmp_png, dpi=100)
            plt.close(fig)

        def sns_line_1m() -> None:
            fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
            sns.lineplot(x=x_1m, y=y_1m, ax=ax, estimator=None)
            ax.set_title("Line 1M")
            fig.savefig(tmp_png, dpi=100)
            plt.close(fig)

        def sns_scatter_100k() -> None:
            fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
            sns.scatterplot(x=sx, y=sy, s=8, alpha=0.4, linewidth=0, ax=ax)
            ax.set_xlim(-4.0, 4.0)
            ax.set_ylim(-4.0, 4.0)
            ax.set_title("Scatter 100k")
            fig.savefig(tmp_png, dpi=100)
            plt.close(fig)

        def sns_heatmap_256() -> None:
            fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
            sns.heatmap(hm_256, cmap="viridis", xticklabels=False, yticklabels=False, ax=ax)
            ax.set_title("Heatmap 256x256")
            fig.savefig(tmp_png, dpi=100)
            plt.close(fig)

        def sns_hist_kde_100k() -> None:
            fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
            sns.histplot(hist_samples, bins=40, stat="density", kde=True, ax=ax)
            ax.set_title("Hist + KDE 100k")
            fig.savefig(tmp_png, dpi=100)
            plt.close(fig)

        sns_results = [
            time_png_workload("line_100k", "Line 100k points", tmp_png, sns_line_100k),
            time_png_workload("line_1m", "Line 1M points", tmp_png, sns_line_1m),
            time_png_workload("scatter_100k", "Scatter 100k points", tmp_png, sns_scatter_100k),
            time_png_workload("heatmap_256", "Heatmap 256x256", tmp_png, sns_heatmap_256),
            time_png_workload("hist_kde_100k", "Histogram + KDE 100k", tmp_png, sns_hist_kde_100k),
        ]

    if tmp_png.exists():
        tmp_png.unlink()

    payload = {
        "meta": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "matplotlib_version": matplotlib.__version__,
            "seaborn_version": getattr(sns, "__version__", None),
            "scipy_version": __import__("scipy").__version__,
        },
        "matplotlib": mpl_results,
        "seaborn": sns_results,
    }
    args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote Python benchmark JSON to {args.json} (pid={os.getpid()})")


if __name__ == "__main__":
    main()
