"""Headless 800x500 PNG benchmark calling the compiled release `eplot` CLI from Python."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable


def time_cli_workload(
    workload_id: str,
    description: str,
    tmp_png: Path,
    run_fn: Callable[[], None],
) -> dict[str, Any]:
    # Untimed warmup call so OS file cache and font discovery settle.
    run_fn()
    png_bytes = tmp_png.stat().st_size if tmp_png.exists() else 0

    t0 = time.perf_counter()
    run_fn()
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
        run_fn()
        samples.append((time.perf_counter() - t) * 1000.0)

    return {
        "id": workload_id,
        "description": description,
        "warm_median_ms": round(statistics.median(samples), 4),
        "warm_min_ms": round(min(samples), 4),
        "png_bytes": png_bytes,
        "iters": iters,
    }


def write_xy_csv(path: Path, header: str, x: Any, y: Any) -> None:
    import numpy as np

    arr = np.column_stack((x, y))
    np.savetxt(path, arr, delimiter=",", fmt="%.8g", header=header, comments="")


def write_1d_csv(path: Path, header: str, vals: Any) -> None:
    import numpy as np

    np.savetxt(path, vals, delimiter=",", fmt="%.8g", header=header, comments="")


def write_matrix_csv(
    path: Path,
    z: Any,
    xs: Any | None = None,
    ys: Any | None = None,
) -> None:
    import numpy as np

    if xs is not None and ys is not None:
        rows, cols = z.shape
        lines = ["yx," + ",".join(f"{v:.8g}" for v in xs)]
        for r in range(rows):
            row_vals = ",".join(f"{v:.8g}" for v in z[r])
            lines.append(f"{ys[r]:.8g},{row_vals}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        np.savetxt(path, z, delimiter=",", fmt="%.8g")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_eplot = repo_root / "target" / "release" / ("eplot.exe" if os.name == "nt" else "eplot")

    parser = argparse.ArgumentParser()
    parser.add_argument("--eplot", type=Path, default=default_eplot)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    if not args.eplot.is_file():
        raise FileNotFoundError(f"eplot binary not found: {args.eplot}")

    import numpy as np

    out_dir = args.json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_cli_py_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_png = work_dir / "_out.png"

    rng = np.random.default_rng(12345)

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

    s_side = 80
    s_axis = np.linspace(-3.0, 3.0, s_side)
    s_x, s_y = np.meshgrid(s_axis, s_axis)
    s_r = np.hypot(s_x, s_y)
    s_z = np.cos(s_r * 2.0) * np.exp(-0.2 * s_r)

    eplot = str(args.eplot)

    specs: list[tuple[str, str, Callable[[Path], None], list[str]]] = [
        (
            "line_100k",
            "800x500 PNG Line 100k via eplot CLI",
            lambda p: write_xy_csv(p, "x,y", x_100k, y_100k),
            ["line", "{in}", "-x", "x", "-y", "y", "--title", "Line 100k", "--size", "800x500", "-o", str(tmp_png)],
        ),
        (
            "line_1m",
            "800x500 PNG Line 1M via eplot CLI",
            lambda p: write_xy_csv(p, "x,y", x_1m, y_1m),
            ["line", "{in}", "-x", "x", "-y", "y", "--title", "Line 1M", "--size", "800x500", "-o", str(tmp_png)],
        ),
        (
            "scatter_100k",
            "800x500 PNG Scatter 100k via eplot CLI",
            lambda p: write_xy_csv(p, "x,y", sx, sy),
            ["scatter", "{in}", "-x", "x", "-y", "y", "--xlim", "-4:4", "--ylim", "-4:4", "--title", "Scatter 100k", "--size", "800x500", "-o", str(tmp_png)],
        ),
        (
            "heatmap_256",
            "800x500 PNG Heatmap 256x256 via eplot CLI",
            lambda p: write_matrix_csv(p, hm_256),
            ["heatmap", "{in}", "--colormap", "viridis", "--title", "Heatmap 256x256", "--size", "800x500", "-o", str(tmp_png)],
        ),
        (
            "contourf_128",
            "800x500 PNG ContourF 128x128 via eplot CLI",
            lambda p: write_matrix_csv(p, cf_z, cf_axis, cf_axis),
            ["contour", "{in}", "--levels", "12", "--colormap", "plasma", "--title", "ContourF 128x128", "--size", "800x500", "-o", str(tmp_png)],
        ),
        (
            "hist_kde_100k",
            "800x500 PNG Hist + KDE 100k via eplot CLI",
            lambda p: write_1d_csv(p, "val", hist_samples),
            ["hist", "{in}", "-y", "val", "--bins", "40", "--kde", "--title", "Hist + KDE 100k", "--size", "800x500", "-o", str(tmp_png)],
        ),
        (
            "surface3d_80",
            "800x500 PNG 3D Surface 80x80 via eplot CLI",
            lambda p: write_matrix_csv(p, s_z, s_axis, s_axis),
            ["surface", "{in}", "--colormap", "plasma", "--shading", "lit", "--title", "Surface 80x80", "--size", "800x500", "-o", str(tmp_png)],
        ),
    ]

    from_file_results: list[dict[str, Any]] = []
    from_memory_results: list[dict[str, Any]] = []

    for wid, desc, writer_fn, template_args in specs:
        pre_csv = work_dir / f"{wid}_pre.csv"
        mem_csv = work_dir / f"{wid}_mem.csv"
        writer_fn(pre_csv)

        cmd_file = [eplot] + [a.replace("{in}", str(pre_csv)) for a in template_args]
        cmd_mem = [eplot] + [a.replace("{in}", str(mem_csv)) for a in template_args]

        def run_from_file(cmd: list[str] = cmd_file) -> None:
            subprocess.run(cmd, check=True)

        def run_from_mem(
            w: Callable[[Path], None] = writer_fn,
            p: Path = mem_csv,
            cmd: list[str] = cmd_mem,
        ) -> None:
            w(p)
            subprocess.run(cmd, check=True)

        from_file_results.append(time_cli_workload(wid, desc, tmp_png, run_from_file))
        from_memory_results.append(time_cli_workload(wid, desc, tmp_png, run_from_mem))

        pre_csv.unlink(missing_ok=True)
        mem_csv.unlink(missing_ok=True)

    tmp_png.unlink(missing_ok=True)
    try:
        work_dir.rmdir()
    except OSError:
        pass

    payload = {
        "meta": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "eplot_binary_bytes": args.eplot.stat().st_size,
        },
        "from_file": from_file_results,
        "from_memory": from_memory_results,
    }
    args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Python -> Release eplot CLI (800x500 PNG, warm median ms) ===")
    print(f"{'Workload':<15} | {'from_file':>12} | {'from_memory':>12}")
    print("-" * 46)
    for ff, fm in zip(from_file_results, from_memory_results):
        print(f"{ff['id']:<15} | {ff['warm_median_ms']:9.2f} ms | {fm['warm_median_ms']:9.2f} ms")


if __name__ == "__main__":
    main()
