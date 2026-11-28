# Benchmarks

Reproducible benchmark comparisons between `egui_plot_ext` (`0.1.0`) and:

1. **Stock `egui_plot` (`0.38`)** inside identical `1000x600` headless `egui::Context::run_ui` + `ctx.tessellate` frames (`examples/bench_compare.rs`).
2. **Python (`Matplotlib`, `Seaborn`), Julia (`Plots.jl`, `CairoMakie.jl`), and GNU Octave (`octave-cli`)** on equivalent `800x500` headless PNG file exports (`benchmarks/`).

All timings are wall-clock measurements taken sequentially on an idle machine after an untimed warmup pass. Package import time, Julia JIT compilation, and first-call backend initialization on interpreted/JIT languages are excluded.

> **Important methodological caveat:** The Python, Julia, and GNU Octave benchmark scripts use straightforward default plotting calls (creating a fresh figure per run against standard CPU backends such as `Agg`, `Cairo`, `GR`, and Octave `gnuplot` on un-decimated arrays). They do **not** implement language-specific performance best practices (such as figure reuse, blitting, Matplotlib path-simplification tuning, Datashader/HoloViews rasterization, `GLMakie` GPU rendering, or Octave's `qt` OpenGL toolkit), which can account for slower runtimes in the interpreted and JIT implementations.

---

## Test Environment

| Component | Version / Spec |
| --- | --- |
| OS / Architecture | Windows x86_64 (8 logical cores) |
| Rust toolchain | `rustc 1.99.1` (`--release`) |
| `egui` / `egui_plot` / `egui_plot_ext` | `0.37` / `0.38` / `0.1.0` |
| Python | `3.14.7` (`numpy 2.5.5`, `matplotlib 3.11.2`, `scipy 1.18.1`, `seaborn 0.13.2`) |
| Julia | `1.13.4` (`Plots 1.41.9` GR backend, `CairoMakie 0.15.17`) |
| GNU Octave | `11.3.0` (`gnuplot` offscreen toolkit) |

---

## 1. `egui_plot` (`0.38`) vs `egui_plot_ext` (`0.1.0`) — Headless UI Frames

Each pair renders the same dataset at `1000x600` (`pixels_per_point = 1.0`), timing full `egui::Context::run_ui` + `ctx.tessellate` work across:
- **Steady frames:** fixed viewport bounds after context warm-up (`PlotCache`, cached shape meshes, and GPU textures stay warm).
- **Pan/zoom frames:** viewport bounds shift/scale on every iteration, forcing re-decimation and re-layout.

| Case | `egui_plot` Steady | `egui_plot_ext` Steady | `egui_plot` Pan | `egui_plot_ext` Pan | `egui_plot` Tris | `egui_plot_ext` Tris |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `line_100k` (100k pts) | `2.280 ms` | `0.289 ms` | `2.186 ms` | `0.906 ms` | `7,388` | `16,088` |
| `line_1m` (1M pts) | `20.614 ms` | `0.310 ms` | `20.773 ms` | `5.661 ms` | `7,418` | `15,644` |
| `points_100k` (100k pts) | `15.369 ms` | `3.593 ms` | `15.685 ms` | `7.408 ms` | `201,044` | `144,230` |
| `heatmap_128` (128x128) | `14.500 ms` | `0.036 ms` | `14.924 ms` | `0.105 ms` | `147,738` | `512` |
| `heatmap_256` (256x256) | `58.573 ms` | `0.053 ms` | `60.136 ms` | `0.192 ms` | `591,446` | `808` |
| `filled_area_100k` (100k band) | `4.238 ms` | `1.375 ms` | `4.216 ms` | `1.361 ms` | `201,502` | `7,388` |
| `arrows_10k` (100x100 quiver) | `8.236 ms` | `0.921 ms` | `7.888 ms` | `0.898 ms` | `321,530` | `8,976` |
| `polygon_4k` (4,096 vertices) | `0.288 ms` | `0.311 ms` | `0.629 ms` | `0.448 ms` | `37,702` | `29,510` |
| `boxplot_8x5k` (8 groups) | `0.075 ms` | `0.416 ms` | `0.079 ms` | `0.430 ms` | `1,832` | `3,020` |
| `barchart_1k` (1,000 bars) | `0.354 ms` | `0.137 ms` | `0.395 ms` | `0.163 ms` | `5,394` | `3,394` |

### Observations (`egui_plot` vs `egui_plot_ext`)

- **Memory model difference:** `egui_plot::PlotUi` erases `PlotItem + 'static`, so data held outside a `'static` scope requires cloning (`PlotPoints::Owned`) into each frame's `Line` / `Points` / `Arrows` / `Polygon`. `egui_plot_ext` shares `Arc<[f64]>` via `SeriesBuffer` and `GridBuffer`, so per-frame submission only clones `Arc` handles.
- **Lines, points, heatmaps, filled bands, arrows, and bar charts:**
  - `LineExt` (`line_1m`: `0.310 ms` steady, `5.661 ms` pan vs `20.614 ms` / `20.773 ms`),
  - `PointsExt` (`points_100k`: `3.593 ms` steady, `7.408 ms` pan vs `15.369 ms` / `15.685 ms` via cell-scaled decimation, precomputed circle LUTs, and `Arc<Vec<Shape>>` view caching),
  - `HeatmapExt` (`heatmap_256`: `0.053 ms` textured quad / `808` tris vs `58.573 ms` / `591,446` tris),
  - `FilledAreaExt` (`1.375 ms` / `7,388` tris vs `4.238 ms` / `201,502` tris),
  - `ArrowsExt` (`0.921 ms` / `8,976` tris vs `8.236 ms` / `321,530` tris), and
  - `BarChartExt` (`0.137 ms` / `3,394` tris via zero-alloc stats + batched `Mesh` vs `0.354 ms` / `5,394` tris) are faster than stock `egui_plot` in both steady and pan frames.
- **Cases near parity or where stock `egui_plot` does less work:**
  - `polygon_4k`: `PolygonExt` detects convex rings and emits an `O(V)` fan (`0.311 ms` steady, `0.448 ms` pan, `29,510` tris vs `egui_plot::Polygon` `0.288 ms` steady, `0.629 ms` pan, `37,702` tris).
  - `boxplot_8x5k`: `egui_plot::BoxPlot` (`0.075 ms`) renders precomputed 5-number `BoxSpread` summaries; `BoxPlotExt` (`0.416 ms`) selects quartiles/fliers from 40,000 raw values via `select_nth_unstable_by` and batches fliers into one `Mesh`. Callers that cache summaries in application state can pass `BoxPlotExt::group_summary` to avoid repeating the quantile selection per frame.

---

## 2. Cross-Language Headless `800x500` PNG Export (Warm Median ms)

Each workload runs an explicit untimed warmup call (which triggers package caches, font initialization, and Julia JIT compilation), then measures steady warm executions building a fresh `800x500` figure from pre-allocated arrays, rendering via default CPU backends (`Agg`, `GR`, `Cairo`, Octave `gnuplot`), and writing the PNG to disk. These scripts use default API calls rather than per-language optimization idioms; tuned or GPU-backed setups in Python/Julia/Octave can perform differently. Lower is faster.

| Workload | `egui_plot_ext` | Matplotlib (`Agg`) | Seaborn | Plots.jl (`GR`) | CairoMakie | GNU Octave (`gnuplot`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `line_100k` | `20.24 ms` | `65.70 ms` | `109.40 ms` | `85.86 ms` | `138.27 ms` | `390.88 ms` |
| `line_1m` | `29.39 ms` | `146.82 ms` | `572.62 ms` | `278.84 ms` | `465.89 ms` | `773.43 ms` |
| `scatter_100k` | `56.42 ms` | `125.57 ms` | `157.15 ms` | `742.16 ms` | `598.04 ms` | `854.09 ms` |
| `heatmap_256` | `25.62 ms` | `116.33 ms` | `119.78 ms` | `78.98 ms` | `65.67 ms` | `512.72 ms` |
| `contourf_128` | `51.45 ms` | `88.03 ms` | — | `43.24 ms` | `92.57 ms` | `809.79 ms` |
| `hist_kde_100k` | `47.15 ms` | `402.26 ms` | `392.05 ms` | `159.70 ms` | `183.96 ms` | `729.59 ms` |
| `surface3d_80` | `30.16 ms` | `112.78 ms` | — | `53.27 ms` | `159.64 ms` | `809.26 ms` |

*Notes:*
- Seaborn has no direct `contourf` or 3D `surface` plotting function (`—`).
- On `contourf_128`, `Plots.jl` (`GR`) (`43.24 ms`) is faster than `egui_plot_ext` (`51.45 ms`).
- For `scatter_100k`, `egui_plot_ext`'s CPU PNG exporter inherits `PointsExt`'s cell-based scatter decimation (`100k` points collapsed onto visible screen cells before rasterization), whereas Matplotlib, Makie, and Octave draw all `100,000` markers.
- For `hist_kde_100k`, `egui_plot_ext` uses its built-in FFT KDE while Matplotlib uses `scipy.stats.gaussian_kde` and Julia/Octave evaluate Gaussian sums on a grid.

---

## 3. 3D Rendering: CPU (`SoftwareCanvas3D`) vs GPU (`wgpu`)

Measured with `examples/bench_compare.rs --mode plot3d` (`--features export-png,plot3d-wgpu`, `--release`) on a `Vulkan` `DiscreteGpu` adapter (`NVIDIA GeForce GTX 1660`), after an untimed warmup pass (which initializes the cached `Wgpu3DRenderer` device/pipelines and offscreen textures). Every measured iteration orbits `Camera3D::yaw`, timing:
- **RGBA frame (`800x500`):** full `Plot3D::render_rgba` (geometry submission, rasterization, GPU-to-CPU staging readback for `WgpuAuto`, and 2D tick/label extraction).
- **PNG export (`800x500`):** full `Plot3D::to_png(800.0, 500.0, 1.0, camera)` including 3D scene rasterization, label text rasterization, colorbar rendering, and PNG compression.

To benchmark high-triangle meshes beyond the default `128` grid cap, the surface workloads set `.resolution_caps(N, N)`. Warm median timings (11 iterations for `render_rgba`, 7 iterations for `to_png`; lower is faster):

| Workload | Triangles | CPU RGBA | GPU RGBA | CPU PNG | GPU PNG |
| --- | ---: | ---: | ---: | ---: | ---: |
| `surface3d_80` (`80x80` `Lit`) | `12,482` | `11.28 ms` | `3.56 ms` | `29.73 ms` | `23.71 ms` |
| `surface3d_256` (`256x256` `Lit`) | `130,050` | `33.69 ms` | `22.17 ms` | `52.80 ms` | `42.10 ms` |
| `surface3d_512` (`512x512` `Lit`) | `522,242` | `105.92 ms` | `111.42 ms` | `122.64 ms` | `133.42 ms` |
| `scatter3d_20k` (`20,000` pts) | `160,000` | `4.89 ms` | `32.22 ms` | `25.93 ms` | `52.70 ms` |

### Observations (`Cpu` vs `WgpuAuto`)

- `surface3d_80` (`3.56 ms` vs `11.28 ms`, ~3.2x faster) and `surface3d_256` (`22.17 ms` vs `33.69 ms`, ~1.5x faster) benefit from GPU fragment rasterization once the offscreen `Rgba8Unorm`/`Depth32Float` targets, staging buffer, and vertex buffers are warm.
- At `surface3d_512` (`522,242` triangles), GPU RGBA (`111.42 ms`) matches CPU RGBA (`105.92 ms`) because `WgpuAuto` rebuilds and uploads an unindexed `Vec<[f32; 10]>` vertex buffer (`~62.6 MB` serialized per frame) on each camera change rather than keeping persistent indexed GPU buffers.
- For `scatter3d_20k`, the CPU rasterizer (`4.89 ms`) is faster than `WgpuAuto` (`32.22 ms`) because CPU mode draws `2 px` filled circles directly into the software framebuffer, whereas GPU mode tessellates each marker into an 8-triangle octahedron (`160,000` triangles uploaded per frame).

---

## 4. `eplot` CLI Subprocess vs. Open Persistent `eplot serve` (`800x500` PNG)

Measured on the `--release` `eplot.exe` binary across the same 7 workloads after an untimed warmup pass:
- **Pure Rust (`bench_eplot.rs`, no Python or Julia required):**
  - `One-Shot CSV`: spawns a fresh `eplot.exe` per plot reading pre-written CSV (`9,657,344` bytes release binary).
  - `Serve CSV`: keeps one `eplot.exe serve` process open, reading pre-written CSV files over persistent `OK`/`ERR` IPC.
  - `Serve Bin IPC`: keeps one `eplot.exe serve` process open, packing arrays in-memory to little-endian `f64` bytes, streaming them over `stdin` (`load-bin`), rendering, and writing PNG.
- **Python (`3.14.7`, `benchmarks/bench_cli.py`) & Julia (`1.13.4`, `benchmarks/bench_cli.jl`):** Calling `eplot.exe` (`9,559,040` bytes pre-`serve` build) as one-shot subprocesses from pre-written CSVs (`from_file`) and in-memory CSV writes (`from_memory`).

Warm median latency in ms (lower is faster):

| Workload | In-Process Rust | Rust -> `eplot` One-Shot CSV | Rust -> `eplot serve` CSV | Rust -> `eplot serve` Bin IPC | Python -> `eplot` (`from_file` / `from_memory`) | Julia -> `eplot` (`from_file` / `from_memory`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `line_100k` | `20.24 ms` | `169.98 ms` | `100.44 ms` | `33.19 ms` | `184.47` / `359.44 ms` | `170.49` / `201.77 ms` |
| `line_1m` | `29.39 ms` | `805.67 ms` | `736.80 ms` | `76.59 ms` | `897.60` / `4425.62 ms` | `848.57` / `1208.17 ms` |
| `scatter_100k` | `56.42 ms` | `202.40 ms` | `139.26 ms` | `70.56 ms` | `231.38` / `557.12 ms` | `216.44` / `262.35 ms` |
| `heatmap_256` | `25.62 ms` | `107.75 ms` | `42.12 ms` | `34.83 ms` | `121.82` / `138.55 ms` | `108.72` / `123.74 ms` |
| `contourf_128` | `51.45 ms` | `139.28 ms` | `67.80 ms` | `62.47 ms` | `153.41` / `161.83 ms` | `138.62` / `139.93 ms` |
| `hist_kde_100k` | `47.15 ms` | `170.44 ms` | `92.03 ms` | `46.56 ms` | `172.41` / `323.61 ms` | `168.76` / `185.39 ms` |
| `surface3d_80` | `30.16 ms` | `108.03 ms` | `31.75 ms` | `30.12 ms` | `121.48` / `123.41 ms` | `106.61` / `107.90 ms` |

*Observations:*
- Keeping one persistent `eplot serve` process eliminates the ~70–85 ms Windows process spawn + font initialization overhead across every workload (`surface3d_80` drops from `108.03 ms` to `31.75 ms`, `heatmap_256` from `107.75 ms` to `42.12 ms`).
- Switching from ASCII CSV parsing to `load-bin` raw little-endian `f64` stdin streaming drops `line_1m` from `736.80 ms` (`Serve CSV`) to `76.59 ms` (`Serve Bin IPC`, ~9.6x faster — including encoding, piping 16 MB, rendering, and writing PNG) and `line_100k` from `100.44 ms` to `33.19 ms`.
- In one-shot `from_memory` runs, Python's `numpy.savetxt` takes ~3.5 s to format 1M ASCII rows, whereas Julia's `DelimitedFiles.writedlm` writes the same CSV in ~360 ms.

---

## 5. Reproducing Locally

Run just the Rust comparison (`egui_plot` vs `egui_plot_ext` + PNG exports):

```sh
cargo run --release --example bench_compare --features export-png
```

Run the 3D CPU vs GPU (`wgpu`) benchmark:

```sh
cargo run --release --example bench_compare --features export-png,plot3d-wgpu -- --mode plot3d
```

Build release `eplot` and run the pure-Rust CLI + persistent `serve` benchmark (no Python/Julia needed), or the Python / Julia CLI scripts:

```sh
cargo build --release -p egui-plot-cli
cargo run --release -p egui-plot-cli --example bench_eplot -- --json benchmarks/out/cli_rust.json
benchmarks\.venv\Scripts\python.exe benchmarks/bench_cli.py --json benchmarks/out/cli_python.json
julia --startup-file=no benchmarks/bench_cli.jl --json benchmarks/out/cli_julia.json
```

Run the full cross-language suite (requires Python, optional `uv` virtualenv, and any installed Julia/GNU Octave runtimes):

```sh
uv venv benchmarks/.venv
uv pip install --python benchmarks/.venv/Scripts/python.exe numpy matplotlib scipy seaborn
python benchmarks/run_all.py
```

Raw JSON outputs are written to `benchmarks/out/` (`rust.json`, `python.json`, `julia.json`, `octave.json`).
