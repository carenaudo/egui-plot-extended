//! Statistical, scientific, engineering, and 3D plotting extensions for [`egui_plot`].
//!
//! `egui_plot_ext` extends [`egui_plot`] (`0.38`) without rewriting it: every 2D item implements
//! [`egui_plot::PlotItem`], [`ext::PlotUiExt`] adds ergonomic methods onto [`egui_plot::PlotUi`],
//! [`PlotExt`] wraps [`egui_plot::Plot`] with non-linear/semantic axis scales, secondary axes,
//! docked colorbars, and [`PlotTheme`] presets, while upgraded counterparts to core primitives
//! keep the `*Ext` suffix (`LineExt`, `PointsExt`, `HeatmapExt`, `BoxPlotExt`, ...) so original
//! and extended implementations can run side by side.
//!
//! ## Cargo Feature Flags
//!
//! | Feature | Default | Scope |
//! |---|---:|---|
//! | `colormaps` | yes | `Viridis`, `Plasma`, `Inferno`, `Magma`, `Cividis`, `Turbo`, `Coolwarm`, `RdBu`, `ColorNorm`, `Colorbar` |
//! | `stats` | yes | `Histogram`, FFT `KdePlot`, `ViolinPlot`, `RaincloudPlot`, `BoxenPlot`, `SwarmPlot`, `RegPlot`, `EcdfPlot`, `QqPlot` |
//! | `signal` | yes | `Spectrogram` (STFT), `BodePlot`, `NyquistPlot` (implies `stats`) |
//! | `triangulation` | yes | `PolygonExt` earcut, `TriPlot`, `TriPColor`, `TriContour`, `VoronoiPlot` |
//! | `export-svg` | yes | `SvgExportable`, `FigureExporter`, `SubplotExporter`, `export_ui_to_svg` |
//! | `plot3d` | yes | Interactive CPU Z-buffer `Plot3D`, `SurfaceExt`, `Isosurface`, `VolumeSlice`, `Bar3D`, `Quiver3D` (implies `colormaps`) |
//! | `export-png` | no | High-DPI CPU PNG rasterization (`image`, `ab_glyph`, `epaint_default_fonts`) |
//! | `plot3d-wgpu` | no | Optional offscreen `wgpu` GPU 3D backend (`Wgpu3DRenderer`) |
//! | `serde` | no | `Serialize` / `Deserialize` derives on configuration types |
//!
//! ## Quick Example
//!
//! ```no_run
//! use egui_plot_ext::egui_plot::{Line, Plot, PlotPoints};
//! use egui_plot_ext::prelude::*;
//!
//! fn draw(ui: &mut egui::Ui, x: Vec<f64>, y: Vec<f64>) {
//!     let buffer = SeriesBuffer::from_vecs(x, y);
//!     PlotExt::new("demo")
//!         .theme(PlotTheme::publication_light())
//!         .x_label("Time (s)")
//!         .y_label("Amplitude")
//!         .show(ui, |plot_ui| {
//!             plot_ui.line(Line::new("baseline", PlotPoints::from_iter([[0.0, 0.0], [10.0, 0.0]])));
//!             plot_ui.line_ext(LineExt::new("signal", buffer).color(egui::Color32::from_rgb(0, 114, 189)));
//!         });
//! }
//! ```

#![forbid(unsafe_code)]

pub use egui_plot;

#[cfg(feature = "colormaps")]
pub mod color;
pub mod data;
#[cfg(feature = "export-svg")]
pub mod export;
pub mod ext;
pub mod items;
/// Multi-plot figure layout engines (`Subplots`, `FacetGrid`, `JointGrid`, `PairGrid`, `StackedPlot`).
pub mod layout;
/// CPU-rasterized and optional `wgpu` 3D plotting module (`plot3d` feature).
#[cfg(feature = "plot3d")]
pub mod plot3d;
/// Extended [`egui_plot::Plot`] wrapper with non-linear/semantic axis scales, secondary axes, docked colorbar, and [`theme::PlotTheme`].
pub mod plot_ext;
pub mod prelude;
pub mod scales;
#[cfg(feature = "signal")]
pub mod signal;
#[cfg(feature = "stats")]
pub mod stats;
pub mod theme;

pub use plot_ext::PlotExt;
pub use theme::{PlotTheme, PlotThemePreset};
