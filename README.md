# `egui_plot_ext`

Statistical, scientific, engineering, layout, and 3D plotting extensions built on top of [`egui_plot`](https://crates.io/crates/egui_plot) (`0.38`) for [`egui`](https://crates.io/crates/egui) (`0.37`).

- **License:** MIT
- **Rust edition:** 2024 (`#![forbid(unsafe_code)]`)
- **Design:** Implements [`egui_plot::PlotItem`](https://docs.rs/egui_plot), [`PlotUiExt`](src/ext.rs), and [`PlotExt`](src/plot_ext.rs) so stock `egui_plot` items (`Line`, `Points`, `Polygon`) and `*Ext` items render in the same plot.
- **Rendering:** 2D items tessellate through `egui`/`epaint` (`Mesh`, `Shape`, GPU textures for `HeatmapExt`) with viewport M4/cell decimation cached in `PlotCache`. 3D scenes project through `Plot3D` via a CPU Z-buffer (`SoftwareCanvas3D`), with an opt-in, experimental `wgpu` offscreen backend (`plot3d-wgpu`, disabled by default). Headless SVG and CPU-rasterized PNG export are available without creating a window.

![egui_plot_ext multi-domain overview](docs/assets/hero_overview.png)

---

## Animated Examples

Rendered offline from [`examples/render_showcase.rs`](examples/render_showcase.rs):

| 3D Camera Orbit (`Plot3D` + `SurfaceExt`) | Time-Varying Signal (`FilledAreaExt` + `LineExt` + `StepLine`) |
| :---: | :---: |
| ![3D Orbit](docs/assets/anim_3d_orbit.gif) | ![Time-Varying Signal](docs/assets/anim_live_streaming.gif) |
| **Time-Varying `ContourF` + `ArrowsExt` Field** | **Built-in `PlotThemePreset` Variants** |
| ![Evolving Field](docs/assets/anim_wave_field.gif) | ![Built-in Themes](docs/assets/anim_themes.gif) |

For renders and short code snippets per plot category, see [`docs/SHOWCASE.md`](docs/SHOWCASE.md).

---

## Installation

Add `egui_plot_ext` alongside `egui` and `egui_plot` in `Cargo.toml`:

```toml
[dependencies]
egui = "0.37"
egui_plot = "0.38"
egui_plot_ext = "0.1"
```

Or disable default features and enable only the modules you need:

```toml
[dependencies]
egui_plot_ext = { version = "0.1", default-features = false, features = ["colormaps", "stats", "export-svg"] }
```

### Feature Flags

| Feature | Default | Scope |
| --- | :---: | --- |
| `colormaps` | Yes | `Colormap` (`Viridis`, `Plasma`, `Inferno`, `Magma`, `Cividis`, `Turbo`, `Coolwarm`, `RdBu`, `Grayscale`, `Custom`), `ColorNorm`, `Colorbar`, texture/contour LUTs |
| `stats` | Yes | `Histogram`, FFT-based `KdePlot` / `RidgelinePlot` / `Kde2D`, `BoxPlotExt`, `ViolinPlot`, `RaincloudPlot`, `BoxenPlot`, `SwarmPlot`, `Hexbin`, `Histogram2D`, `RegPlot`, `ResidualPlot`, `EcdfPlot`, `SurvivalPlot`, `QqPlot` |
| `signal` | Yes | `Spectrogram` (STFT magnitude/dB), `BodePlot`, `NyquistPlot` *(implies `stats`)* |
| `triangulation` | Yes | Earcut/Delaunay items: `PolygonExt`, `TriContourF`, `TriPlot`, `TriPColor`, `VoronoiPlot`, `Biplot`, `ParallelCoordinates`, `AndrewsPlot`, `Treemap`, `MosaicPlot`, `SankeyPlot`, `ChordPlot`, `NetworkPlot` |
| `export-svg` | Yes | SVG export via `FigureExporter`, `SubplotExporter`, `export_ui_to_svg`, and `Plot3D::to_svg` |
| `export-png` | No | CPU PNG rasterization via `FigureExporter::to_png`, `SubplotExporter::to_png`, `export_ui_to_png`, and `Plot3D::to_png` *(implies `export-svg`)* |
| `plot3d` | Yes | `Plot3D` with `Camera3D`, `Projection3D`, `SurfaceExt`, `Wireframe3D`, `Mesh3D`, `Line3D`, `Scatter3D`, `Contour3D`, `Quiver3D`, `Bar3D`, `VolumeSlice`, and `Isosurface` *(implies `colormaps`)* |
| `plot3d-wgpu` | No | Experimental offscreen `wgpu` 3D renderer (`Wgpu3DRenderer`), disabled by default until performance consistently outperforms the CPU renderer across large 3D scenes *(implies `plot3d`)* |
| `serde` | No | `serde::{Serialize, Deserialize}` derives on themes, norms, colormaps, and configuration types |

> **Experimental `wgpu` 3D backend:** `plot3d-wgpu` is **not** included in `default` features, so standard builds (`egui_plot_ext = "0.1"` or `default-features = false, features = ["plot3d"]`) compile without `wgpu` or GPU driver dependencies and render 3D plots via the CPU rasterizer (`SoftwareCanvas3D`). Enable `features = ["plot3d-wgpu"]` only when testing the experimental GPU path (currently slower than CPU for large point clouds and near parity on dense `512x512` grids due to per-frame unindexed vertex uploads and readback; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).

---

## Quick Start

Mix native `egui_plot::Line` and `egui_plot_ext::LineExt` inside `PlotExt`:

```rust,no_run
use egui::Color32;
use egui_plot::{Line, PlotPoints};
use egui_plot_ext::prelude::*;

pub fn render_plot(ui: &mut egui::Ui, buf: SeriesBuffer) {
    PlotExt::new("signal_comparison")
        .theme(PlotTheme::publication_light())
        .x_label("Time (s)")
        .y_label("Voltage (mV)")
        .show(ui, |plot_ui| {
            // Native egui_plot item
            plot_ui.line(Line::new("Reference", PlotPoints::from_iter([[0.0, 0.0], [10.0, 0.0]])));

            // Extended line item with M4 viewport decimation and NaN-gap splitting
            plot_ui.line_ext(
                LineExt::new("Channel A", buf)
                    .color(Color32::from_rgb(0, 114, 189))
                    .width(2.0),
            );
        });
}
```

---

## Runnable Examples

Run any example from the crate root:

| Command | Demonstrates |
| --- | --- |
| `cargo run --example showcase` | Interactive browser across all plot families with sidebar selection and theme preset switcher |
| `cargo run --example core_2d` | `LineExt` (with `egui_plot::Line`), `PointsExt`, `FilledAreaExt`, `StepLine`, `StackedArea`, `ConfidenceLine`, `ErrorBars`, `AbLine`, `RugPlot`, `PolygonExt`, `HeatmapExt`, `DensityScatter`, `AxisScale::Log` / `SymLog`, `SecondaryAxis` |
| `cargo run --example statistical` | `Histogram`, `KdePlot`, `RidgelinePlot`, `BoxPlotExt`, `ViolinPlot`, `RaincloudPlot`, `BoxenPlot`, `SwarmPlot`, `BarChartExt`, `Hexbin`, `Histogram2D`, `Kde2D`, `RegPlot`, `ResidualPlot`, `EcdfPlot`, `SurvivalPlot`, `QqPlot` |
| `cargo run --example grids_fields_signal` | `ContourF` + `ClabelConfig`, `PColorMesh`, `ArrowsExt` + `QuiverKey`, `Barbs`, `StreamPlot`, `Clustermap`, `Spectrogram`, `BodePlot`, `NyquistPlot` |
| `cargo run --example layouts` | `Subplots` (`GridSpec` spans), `FacetGrid`, `JointGrid`, `PairGrid` / `CornerPlot`, `StackedPlot` |
| `cargo run --example non_cartesian_and_financial` | `PolarPlot`, `RadarPlot`, `PieChart`, `TernaryPlot`, `Candlestick`, `CandlestickVolumePlot`, `WaterfallChart`, `FunnelChart` |
| `cargo run --example multivariate_and_structural` | `ParallelCoordinates`, `AndrewsPlot`, `Biplot`, `TriContourF`, `TriPlot`, `TriPColor`, `VoronoiPlot`, `Treemap`, `MosaicPlot`, `SankeyPlot`, `ChordPlot`, `NetworkPlot` |
| `cargo run --example plot_3d` | Interactive `Plot3D` (`SurfaceExt` `surfc`, `Wireframe3D`, `Isosurface`, `VolumeSlice`, `Bar3D`, `Quiver3D`, `Contour3D`, `Line3D`, `Scatter3D`) |
| `cargo run --example export_and_themes --features export-png` | Headless CLI export to SVG and 2x PNG across all 5 `PlotThemePreset`s, `SubplotExporter`, and `Plot3D::to_png` |
| `cargo run --release --example render_showcase --features export-png` | Regenerates the static PNG galleries and animated GIFs in `docs/assets/` |
| `cargo run --release --example bench_compare --features export-png` | Headless benchmarks comparing `egui_plot_ext` against `egui_plot` and `800x500` PNG export |

---

## Standalone CLI (`eplot`)

A sibling workspace crate [`crates/egui-plot-cli`](crates/egui-plot-cli/README.md) builds the standalone `eplot` executable (`--no-default-features` for headless-only builds without `eframe`) with CSV/TSV/stdin subcommands, math formula evaluation, TOML/JSON figure specs (including `Subplots`), stateful scripts/REPL, headless SVG/PNG rendering, an optional `eframe` preview window (`--show`), and an **open persistent server mode (`eplot serve [--gui]`)**:

- **Prompt-free IPC (`eplot serve`):** Reads commands line-by-line from `stdin` and writes `OK`, `OK pong` (`ping`), or `ERR <message>` to `stdout` without restarting the process between plots.
- **Binary `f64` transfers (`load-bin` / `load-bin-file`):** Accepts raw little-endian `f64` arrays (`load-bin <name> <rows> <cols>` followed by `rows * cols * 8` bytes) stored in memory as `@<name>` and reused across `plot`, `scatter`, `hist`, `heatmap`, `contour`, and `surface`.
- **Live preview updates (`eplot serve --gui`):** Keeps an interactive `eframe` window open and repaints immediately as new commands arrive over `stdin`.

```sh
cargo run -p egui-plot-cli -- expr "sin(x)" "cos(x)*exp(-0.1*x)" --xlim 0:15 -o waves.png
cargo run -p egui-plot-cli -- serve
```

---

## Benchmarks

- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Measurements comparing `egui_plot_ext` against stock `egui_plot` (`0.38`) in headless `egui`+`epaint` frames, `Plot3D` CPU (`SoftwareCanvas3D`) vs. experimental `wgpu`, `eplot` one-shot subprocess vs. persistent `eplot serve` (CSV and binary `f64` IPC), and `800x500` PNG export against `Matplotlib`, `Seaborn`, `Plots.jl` (GR), `CairoMakie`, and `GNU Octave` (noting that the cross-language scripts use straightforward default API calls rather than per-language performance tuning).

---

## Further Documentation & License

- [`docs/SHOWCASE.md`](docs/SHOWCASE.md) — Category gallery images and Rust snippets
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Benchmark methodology and results
- [`CHANGELOG.md`](CHANGELOG.md) — Release history
- [`LICENSE`](LICENSE) — MIT License
