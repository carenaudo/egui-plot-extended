"""Orchestrator that runs Rust, Python, Julia, and GNU Octave benchmarks and summarizes results."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def find_octave_cli() -> str | None:
    env_bin = os.environ.get("OCTAVE_CLI")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("octave-cli", "octave"):
        found = shutil.which(name)
        if found:
            return found
    if os.name == "nt":
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                key = winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall")
            except OSError:
                continue
            with key:
                idx = 0
                while True:
                    try:
                        subname = winreg.EnumKey(key, idx)
                        idx += 1
                    except OSError:
                        break
                    if not subname.startswith("Octave-"):
                        continue
                    try:
                        with winreg.OpenKey(key, subname) as sub:
                            inst, _ = winreg.QueryValueEx(sub, "InstallLocation")
                    except OSError:
                        continue
                    for rel in (
                        Path("mingw64/bin/octave-cli.exe"),
                        Path("bin/octave-cli.exe"),
                        Path("usr/bin/octave-cli.exe"),
                    ):
                        cand = Path(str(inst)) / rel
                        if cand.is_file():
                            return str(cand)
    return None


def main() -> None:
    bench_dir = Path(__file__).resolve().parent
    repo_root = bench_dir.parent
    out_dir = bench_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    venv_py = bench_dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py_exe = str(venv_py if venv_py.is_file() else Path(sys.executable))

    rust_json = out_dir / "rust.json"
    py_json = out_dir / "python.json"
    jl_json = out_dir / "julia.json"
    oct_json = out_dir / "octave.json"

    print(f"OS={platform.system()} {platform.release()} Arch={platform.machine()} CPUs={os.cpu_count()}")

    print("\n[1/4] Running Rust benchmark (egui_plot vs egui_plot_ext + PNG export)...")
    subprocess.run(
        [
            "cargo",
            "run",
            "--manifest-path",
            str(repo_root / "Cargo.toml"),
            "--release",
            "--example",
            "bench_compare",
            "--features",
            "export-png",
            "--",
            "--json",
            str(rust_json),
        ],
        cwd=repo_root,
        check=True,
    )

    print("\n[2/4] Running Python benchmark (Matplotlib + Seaborn)...")
    subprocess.run(
        [py_exe, str(bench_dir / "bench_python.py"), "--json", str(py_json)],
        cwd=repo_root,
        check=True,
    )

    jl_bin = shutil.which("julia")
    if jl_bin:
        print("\n[3/4] Running Julia benchmark (Plots GR + CairoMakie)...")
        subprocess.run(
            [jl_bin, "--startup-file=no", str(bench_dir / "bench_julia.jl"), "--json", str(jl_json)],
            cwd=repo_root,
            check=True,
        )
    else:
        print("\n[3/4] Skipping Julia benchmark (`julia` not found on PATH).")

    oct_bin = find_octave_cli()
    if oct_bin:
        print("\n[4/4] Running GNU Octave benchmark...")
        subprocess.run(
            [oct_bin, "--no-gui", "--quiet", str(bench_dir / "bench_octave.m"), str(oct_json)],
            cwd=repo_root,
            check=True,
        )
    else:
        print("\n[4/4] Skipping GNU Octave benchmark (`octave-cli` not found).")

    rust_data: dict[str, Any] = json.loads(rust_json.read_text(encoding="utf-8"))
    py_data: dict[str, Any] = json.loads(py_json.read_text(encoding="utf-8"))
    jl_data: dict[str, Any] = json.loads(jl_json.read_text(encoding="utf-8")) if jl_json.exists() else {}
    oct_data: dict[str, Any] = json.loads(oct_json.read_text(encoding="utf-8")) if oct_json.exists() else {}

    def lookup(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {r["id"]: r for r in rows}

    mpl_exp = lookup(py_data.get("matplotlib", []))
    sns_exp = lookup(py_data.get("seaborn", []))
    jl_gr = lookup(jl_data.get("plots_gr", []))
    jl_mk = lookup(jl_data.get("cairo_makie", []))
    oct_rows = lookup(oct_data.get("octave", []))

    print("\n=== Cross-Language 800x500 PNG Export Summary (warm median ms) ===")
    header = (
        f"{'Workload':<15} | {'egui_plot_ext':>13} | {'Matplotlib':>10} | "
        f"{'Seaborn':>9} | {'Plots.jl':>9} | {'CairoMakie':>10} | {'Octave':>9}"
    )
    print(header)
    print("-" * len(header))

    def fmt(d: dict[str, dict[str, Any]], wid: str) -> str:
        item = d.get(wid)
        return f"{item['warm_median_ms']:8.2f}" if item else "     N/A"

    for r in rust_data.get("export_png_800x500", []):
        wid = r["id"]
        print(
            f"{wid:<15} | {r['warm_median_ms']:10.2f} ms | {fmt(mpl_exp, wid):>10} | "
            f"{fmt(sns_exp, wid):>9} | {fmt(jl_gr, wid):>9} | {fmt(jl_mk, wid):>10} | {fmt(oct_rows, wid):>9}"
        )


if __name__ == "__main__":
    main()
