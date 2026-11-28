//! Unified serializable figure specification IR (TOML / JSON) shared across all CLI modes.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::data::{MatrixGrid, TableData};
use crate::expr::{eval_grid_2d, eval_range_1d};

/// Top-level figure description covering layout, theme, output geometry, and one or more panels.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FigureSpec {
    /// Optional overall figure title (shown above subplot grids).
    pub title: Option<String>,
    /// Theme preset name (`publication-light`, `classic-matlab`, `seaborn-darkgrid`, `seaborn-whitegrid`, `dark-ide`).
    pub theme: String,
    /// Canvas width in logical pixels.
    pub width: f32,
    /// Canvas height in logical pixels.
    pub height: f32,
    /// Raster DPI scale multiplier used for PNG export (`1.0`, `2.0`, etc.).
    pub dpi: f32,
    /// Optional grid arrangement when rendering multiple panels via [`egui_plot_ext::layout::Subplots`].
    pub layout: Option<LayoutSpec>,
    /// Ordered panels rendered into this figure.
    pub panels: Vec<PanelSpec>,
}

impl Default for FigureSpec {
    fn default() -> Self {
        Self {
            title: None,
            theme: "publication-light".to_owned(),
            width: 800.0,
            height: 500.0,
            dpi: 1.0,
            layout: None,
            panels: Vec::new(),
        }
    }
}

/// Multi-panel grid layout dimensions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayoutSpec {
    /// Number of subplot rows.
    pub rows: usize,
    /// Number of subplot columns.
    pub cols: usize,
}

/// Either a 2D Cartesian panel or a 3D `Plot3D` scene panel.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "dimension", rename_all = "lowercase")]
pub enum PanelSpec {
    /// Standard 2D plot panel rendered with `PlotExt`.
    #[serde(rename = "2d")]
    Panel2D(Plot2dSpec),
    /// 3D scene panel rendered with `Plot3D`.
    #[serde(rename = "3d")]
    Panel3D(Box<Plot3dSpec>),
}

/// Configuration and data series for a single 2D panel.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Plot2dSpec {
    /// Optional panel title.
    pub title: Option<String>,
    /// X axis label.
    pub xlabel: Option<String>,
    /// Y axis label.
    pub ylabel: Option<String>,
    /// Optional fixed `[min, max]` X bounds.
    pub xlim: Option<[f64; 2]>,
    /// Optional fixed `[min, max]` Y bounds.
    pub ylim: Option<[f64; 2]>,
    /// Use logarithmic scale on X axis.
    pub log_x: bool,
    /// Use logarithmic scale on Y axis.
    pub log_y: bool,
    /// Show plot legend when multiple or labeled series exist.
    pub legend: bool,
    /// Show coordinate gridlines.
    pub grid: bool,
    /// Optional colorbar title when colormapped items are present.
    pub colorbar_title: Option<String>,
    /// Data items plotted on this panel.
    pub series: Vec<SeriesSpec>,
}

impl Default for Plot2dSpec {
    fn default() -> Self {
        Self {
            title: None,
            xlabel: None,
            ylabel: None,
            xlim: None,
            ylim: None,
            log_x: false,
            log_y: false,
            legend: true,
            grid: true,
            colorbar_title: None,
            series: Vec::new(),
        }
    }
}

/// A named category observation bucket used by box, violin, and raincloud series.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CategoryGroup {
    /// Category label.
    pub name: String,
    /// Numeric sample observations for this category.
    pub values: Vec<f64>,
}

/// A named bar height vector across shared category labels.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BarSeriesData {
    /// Series legend name.
    pub name: String,
    /// Heights aligned with parent `categories`.
    pub values: Vec<f64>,
}

/// Declarative or resolved 2D plot item.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SeriesSpec {
    /// Line, step-line, or area-to-zero curve.
    Line {
        /// Legend label.
        #[serde(default)]
        label: String,
        /// Inline X coordinates.
        #[serde(default)]
        x: Vec<f64>,
        /// Inline Y coordinates.
        #[serde(default)]
        y: Vec<f64>,
        /// Optional path to tabular file (resolved by [`FigureSpec::resolve_sources`]).
        #[serde(default)]
        file: Option<String>,
        /// Optional X column selector when loading from `file`.
        #[serde(default)]
        x_col: Option<String>,
        /// Optional Y column selector when loading from `file`.
        #[serde(default)]
        y_col: Option<String>,
        /// Optional math expression `f(x)` evaluated over `[xlim]` (e.g. `"sin(x)"`).
        #[serde(default)]
        expr: Option<String>,
        /// Sample count for `expr`.
        #[serde(default)]
        samples: Option<usize>,
        /// Domain used for `expr` if panel `xlim` is unset.
        #[serde(default)]
        xlim: Option<[f64; 2]>,
        /// Stroke width in UI points.
        #[serde(default = "default_line_width")]
        width: f32,
        /// Render as step function instead of piecewise linear.
        #[serde(default)]
        step: bool,
        /// Fill area under the curve toward `y = 0`.
        #[serde(default)]
        fill_to_zero: bool,
        /// Overlay circular markers at points.
        #[serde(default)]
        markers: bool,
    },
    /// Scatter cloud with optional color/size encoding, density map, or regression fit.
    Scatter {
        /// Legend label.
        #[serde(default)]
        label: String,
        /// X coordinates.
        #[serde(default)]
        x: Vec<f64>,
        /// Y coordinates.
        #[serde(default)]
        y: Vec<f64>,
        /// Optional tabular file source.
        #[serde(default)]
        file: Option<String>,
        /// Optional X column selector.
        #[serde(default)]
        x_col: Option<String>,
        /// Optional Y column selector.
        #[serde(default)]
        y_col: Option<String>,
        /// Optional color-value column selector.
        #[serde(default)]
        c_col: Option<String>,
        /// Marker radius in UI points.
        #[serde(default = "default_radius")]
        radius: f32,
        /// Optional per-point scalar color values.
        #[serde(default)]
        color_values: Option<Vec<f64>>,
        /// Optional per-point radius multipliers.
        #[serde(default)]
        sizes: Option<Vec<f64>>,
        /// Colormap used when `color_values` or `density` is active.
        #[serde(default = "default_colormap")]
        colormap: String,
        /// Render via GPU-cached `DensityScatter` when enabled.
        #[serde(default)]
        density: bool,
        /// Optional polynomial regression degree (`1` = linear OLS, `>= 2` = polynomial).
        #[serde(default)]
        reg_degree: Option<usize>,
    },
    /// Univariate histogram with optional FFT KDE and rug ticks.
    Histogram {
        /// Legend label.
        #[serde(default)]
        label: String,
        /// Sample observations.
        #[serde(default)]
        values: Vec<f64>,
        /// Optional tabular file source.
        #[serde(default)]
        file: Option<String>,
        /// Optional column selector.
        #[serde(default)]
        col: Option<String>,
        /// Optional fixed bin count (uses Freedman-Diaconis / Auto when `None`).
        #[serde(default)]
        bins: Option<usize>,
        /// Normalization mode (`count`, `density`, `probability`, `percent`).
        #[serde(default = "default_hist_norm")]
        norm: String,
        /// Overlay Gaussian FFT KDE curve.
        #[serde(default)]
        kde: bool,
        /// Overlay marginal rug ticks along bottom edge.
        #[serde(default)]
        rug: bool,
    },
    /// Categorical box-and-whisker plot.
    BoxPlot {
        /// Series label.
        #[serde(default)]
        label: String,
        /// Sample groups.
        groups: Vec<CategoryGroup>,
    },
    /// Categorical violin distribution plot.
    Violin {
        /// Series label.
        #[serde(default)]
        label: String,
        /// Sample groups.
        groups: Vec<CategoryGroup>,
    },
    /// Categorical raincloud (half-violin + box + jittered points) plot.
    Raincloud {
        /// Series label.
        #[serde(default)]
        label: String,
        /// Sample groups.
        groups: Vec<CategoryGroup>,
    },
    /// Grouped or stacked categorical bar chart.
    Bar {
        /// Category tick labels.
        categories: Vec<String>,
        /// One or more bar height series.
        series: Vec<BarSeriesData>,
        /// Stack series vertically when `true`, dodge side-by-side when `false`.
        #[serde(default)]
        stacked: bool,
    },
    /// 2D colormapped matrix heatmap (`HeatmapExt`).
    Heatmap {
        /// Label.
        #[serde(default)]
        label: String,
        /// Optional matrix file path (resolved if `z` is empty).
        #[serde(default)]
        file: Option<String>,
        /// Optional column coordinates (defaults to `0..cols`).
        #[serde(default)]
        x: Vec<f64>,
        /// Optional row coordinates (defaults to `0..rows`).
        #[serde(default)]
        y: Vec<f64>,
        /// Row-major matrix values (`rows * cols`).
        #[serde(default)]
        z: Vec<f64>,
        /// Number of matrix columns.
        #[serde(default)]
        cols: usize,
        /// Colormap name.
        #[serde(default = "default_colormap")]
        colormap: String,
        /// Annotate cells numerically when grid is compact.
        #[serde(default)]
        annot: bool,
    },
    /// Filled (`ContourF`) or line (`Contour`) iso-level bands on a 2D grid.
    Contour {
        /// Label.
        #[serde(default)]
        label: String,
        /// Optional matrix file path.
        #[serde(default)]
        file: Option<String>,
        /// Optional 2D math expression `f(x, y)`.
        #[serde(default)]
        expr: Option<String>,
        /// Domain X `[min, max]` for `expr`.
        #[serde(default)]
        xlim: Option<[f64; 2]>,
        /// Domain Y `[min, max]` for `expr`.
        #[serde(default)]
        ylim: Option<[f64; 2]>,
        /// Per-axis grid sample count for `expr`.
        #[serde(default)]
        grid_size: Option<usize>,
        /// X grid coordinates.
        #[serde(default)]
        x: Vec<f64>,
        /// Y grid coordinates.
        #[serde(default)]
        y: Vec<f64>,
        /// Row-major grid scalar values.
        #[serde(default)]
        z: Vec<f64>,
        /// Grid column count.
        #[serde(default)]
        cols: usize,
        /// Number of contour levels.
        #[serde(default = "default_levels")]
        levels: usize,
        /// Fill bands (`true`) or draw contour lines only (`false`).
        #[serde(default = "default_true")]
        filled: bool,
        /// Draw contour labels on lines.
        #[serde(default)]
        clabel: bool,
        /// Colormap name.
        #[serde(default = "default_colormap")]
        colormap: String,
    },
}

/// Configuration and scene data for a 3D `Plot3D` panel.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Plot3dSpec {
    /// Optional 3D scene title.
    pub title: Option<String>,
    /// X axis title.
    pub xlabel: String,
    /// Y axis title.
    pub ylabel: String,
    /// Z axis title.
    pub zlabel: String,
    /// Surface/scatter colormap name.
    pub colormap: String,
    /// Surface shading (`lit`, `flat`, `wireframe`, `surfc`).
    pub shading: String,
    /// Overlay sparse wireframe lines on top of surface.
    pub wireframe_overlay: bool,
    /// Initial azimuth yaw angle in radians.
    pub yaw: f64,
    /// Initial elevation pitch angle in radians.
    pub pitch: f64,
    /// Initial zoom multiplier.
    pub zoom: f64,
    /// Use perspective projection (`false` = orthographic).
    pub perspective: bool,
    /// Request experimental `wgpu` offscreen backend when compiled with `--features wgpu`.
    pub use_wgpu: bool,
    /// Optional 3D surface grid.
    pub surface: Option<Surface3dData>,
    /// Optional 3D point cloud.
    pub scatter: Option<Scatter3dData>,
    /// Optional 3D polyline.
    pub line: Option<Line3dData>,
}

impl Default for Plot3dSpec {
    fn default() -> Self {
        Self {
            title: None,
            xlabel: "X".to_owned(),
            ylabel: "Y".to_owned(),
            zlabel: "Z".to_owned(),
            colormap: "plasma".to_owned(),
            shading: "lit".to_owned(),
            wireframe_overlay: false,
            yaw: -0.67,
            pitch: 0.50,
            zoom: 1.0,
            perspective: false,
            use_wgpu: false,
            surface: None,
            scatter: None,
            line: None,
        }
    }
}

/// 3D surface grid geometry or declarative formula/file source.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Surface3dData {
    /// Grid X coordinates.
    pub x: Vec<f64>,
    /// Grid Y coordinates.
    pub y: Vec<f64>,
    /// Row-major Z heights (`y.len() * x.len()`).
    pub z: Vec<f64>,
    /// Number of X columns.
    pub cols: usize,
    /// Optional path to matrix file.
    pub file: Option<String>,
    /// Optional `f(x, y)` expression.
    pub expr: Option<String>,
    /// Domain X `[min, max]` for `expr`.
    pub xlim: Option<[f64; 2]>,
    /// Domain Y `[min, max]` for `expr`.
    pub ylim: Option<[f64; 2]>,
    /// Per-axis resolution when sampling `expr`.
    pub grid_size: Option<usize>,
}

/// 3D scatter point cloud.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Scatter3dData {
    /// Point X coordinates.
    pub x: Vec<f64>,
    /// Point Y coordinates.
    pub y: Vec<f64>,
    /// Point Z coordinates.
    pub z: Vec<f64>,
    /// Optional per-point color scalars.
    pub color_values: Option<Vec<f64>>,
    /// Marker radius in pixels.
    #[serde(default = "default_radius")]
    pub radius: f32,
}

/// 3D polyline curve.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Line3dData {
    /// Series label.
    pub label: String,
    /// Point X coordinates.
    pub x: Vec<f64>,
    /// Point Y coordinates.
    pub y: Vec<f64>,
    /// Point Z coordinates.
    pub z: Vec<f64>,
    /// Line stroke width.
    #[serde(default = "default_line_width")]
    pub width: f32,
}

fn default_line_width() -> f32 {
    2.0
}

fn default_radius() -> f32 {
    3.0
}

fn default_colormap() -> String {
    "viridis".to_owned()
}

fn default_hist_norm() -> String {
    "count".to_owned()
}

fn default_levels() -> usize {
    12
}

fn default_true() -> bool {
    true
}

impl FigureSpec {
    /// Loads a `.toml` or `.json` figure specification file and resolves external file/expression sources.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed reading spec file {}: {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut spec: Self = match ext.as_str() {
            "json" => serde_json::from_str(&raw)
                .map_err(|e| format!("invalid JSON spec {}: {e}", path.display()))?,
            "toml" | "" => toml::from_str(&raw)
                .map_err(|e| format!("invalid TOML spec {}: {e}", path.display()))?,
            _ => toml::from_str(&raw)
                .or_else(|_| serde_json::from_str(&raw))
                .map_err(|e| format!("failed parsing spec {} as TOML/JSON: {e}", path.display()))?,
        };
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        spec.resolve_sources(base_dir)?;
        Ok(spec)
    }

    /// Resolves any inline `expr` formulas or external `file` paths inside panels against `base_dir`.
    pub fn resolve_sources(&mut self, base_dir: &Path) -> Result<(), String> {
        for panel in &mut self.panels {
            match panel {
                PanelSpec::Panel2D(p2) => resolve_2d_panel(p2, base_dir)?,
                PanelSpec::Panel3D(p3) => resolve_3d_panel(p3, base_dir)?,
            }
        }
        Ok(())
    }

    /// Serializes the figure specification as pretty TOML.
    pub fn to_toml_string(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("TOML serialization error: {e}"))
    }

    /// Serializes the figure specification as pretty JSON.
    pub fn to_json_string(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("JSON serialization error: {e}"))
    }
}

fn resolve_source_path(base_dir: &Path, raw: &str) -> String {
    let p = Path::new(raw);
    if raw == "-" || p.is_absolute() {
        raw.to_owned()
    } else {
        base_dir.join(p).to_string_lossy().into_owned()
    }
}

fn resolve_2d_panel(panel: &mut Plot2dSpec, base_dir: &Path) -> Result<(), String> {
    let panel_xlim = panel.xlim;
    let panel_ylim = panel.ylim;
    for s in &mut panel.series {
        match s {
            SeriesSpec::Line {
                label,
                x,
                y,
                file,
                x_col,
                y_col,
                expr,
                samples,
                xlim,
                ..
            } => {
                if y.is_empty() {
                    if let Some(formula) = expr.as_deref() {
                        let dom = xlim.or(panel_xlim).unwrap_or([-10.0, 10.0]);
                        let (xs, ys) = eval_range_1d(formula, dom, samples.unwrap_or(500))?;
                        *x = xs;
                        *y = ys;
                        if label.is_empty() {
                            *label = formula.to_owned();
                        }
                    } else if let Some(path) = file.as_deref() {
                        let resolved = resolve_source_path(base_dir, path);
                        let tbl = TableData::from_path_or_stdin(&resolved, None, None)?;
                        let yi = tbl.resolve_col(y_col.as_deref().unwrap_or(if tbl.ncols() > 1 { "1" } else { "0" }))?;
                        *y = tbl.numeric_col(yi)?;
                        *x = if let Some(xc) = x_col.as_deref() {
                            tbl.numeric_col(tbl.resolve_col(xc)?)?
                        } else if tbl.ncols() >= 2 && yi != 0 {
                            tbl.numeric_col(0)?
                        } else {
                            (0..y.len()).map(|i| i as f64).collect()
                        };
                        if label.is_empty() {
                            *label = tbl.headers[yi].clone();
                        }
                    }
                }
            }
            SeriesSpec::Scatter {
                label,
                x,
                y,
                file,
                x_col,
                y_col,
                c_col,
                color_values,
                ..
            } => {
                if y.is_empty()
                    && let Some(path) = file.as_deref()
                {
                    let resolved = resolve_source_path(base_dir, path);
                    let tbl = TableData::from_path_or_stdin(&resolved, None, None)?;
                    let xi = tbl.resolve_col(x_col.as_deref().unwrap_or("0"))?;
                    let yi = tbl.resolve_col(y_col.as_deref().unwrap_or("1"))?;
                    *x = tbl.numeric_col(xi)?;
                    *y = tbl.numeric_col(yi)?;
                    if let Some(cc) = c_col.as_deref() {
                        *color_values = Some(tbl.numeric_col(tbl.resolve_col(cc)?)?);
                    }
                    if label.is_empty() {
                        *label = tbl.headers[yi].clone();
                    }
                }
            }
            SeriesSpec::Histogram {
                label,
                values,
                file,
                col,
                ..
            } => {
                if values.is_empty()
                    && let Some(path) = file.as_deref()
                {
                    let resolved = resolve_source_path(base_dir, path);
                    let tbl = TableData::from_path_or_stdin(&resolved, None, None)?;
                    let ci = tbl.resolve_col(col.as_deref().unwrap_or("0"))?;
                    *values = tbl.numeric_col(ci)?;
                    if label.is_empty() {
                        *label = tbl.headers[ci].clone();
                    }
                }
            }
            SeriesSpec::Heatmap {
                file, x, y, z, cols, ..
            } => {
                if z.is_empty()
                    && let Some(path) = file.as_deref()
                {
                    let resolved = resolve_source_path(base_dir, path);
                    let grid = MatrixGrid::from_path_or_stdin(&resolved, None)?;
                    *x = grid.x;
                    *y = grid.y;
                    *z = grid.z;
                    *cols = grid.cols;
                }
            }
            SeriesSpec::Contour {
                label,
                file,
                expr,
                xlim,
                ylim,
                grid_size,
                x,
                y,
                z,
                cols,
                ..
            } => {
                if z.is_empty() {
                    if let Some(formula) = expr.as_deref() {
                        let dx = xlim.or(panel_xlim).unwrap_or([-3.0, 3.0]);
                        let dy = ylim.or(panel_ylim).unwrap_or([-3.0, 3.0]);
                        let n = grid_size.unwrap_or(64);
                        let (xs, ys, zv) = eval_grid_2d(formula, dx, dy, n, n)?;
                        *x = xs;
                        *y = ys;
                        *z = zv;
                        *cols = n.max(2);
                        if label.is_empty() {
                            *label = formula.to_owned();
                        }
                    } else if let Some(path) = file.as_deref() {
                        let resolved = resolve_source_path(base_dir, path);
                        let grid = MatrixGrid::from_path_or_stdin(&resolved, None)?;
                        *x = grid.x;
                        *y = grid.y;
                        *z = grid.z;
                        *cols = grid.cols;
                    }
                }
            }
            SeriesSpec::BoxPlot { .. }
            | SeriesSpec::Violin { .. }
            | SeriesSpec::Raincloud { .. }
            | SeriesSpec::Bar { .. } => {}
        }
    }
    Ok(())
}

fn resolve_3d_panel(panel: &mut Plot3dSpec, base_dir: &Path) -> Result<(), String> {
    if let Some(surf) = &mut panel.surface
        && surf.z.is_empty()
    {
        if let Some(formula) = surf.expr.as_deref() {
            let dx = surf.xlim.unwrap_or([-3.0, 3.0]);
            let dy = surf.ylim.unwrap_or([-3.0, 3.0]);
            let n = surf.grid_size.unwrap_or(64);
            let (xs, ys, zv) = eval_grid_2d(formula, dx, dy, n, n)?;
            surf.x = xs;
            surf.y = ys;
            surf.z = zv;
            surf.cols = n.max(2);
        } else if let Some(path) = surf.file.as_deref() {
            let resolved = resolve_source_path(base_dir, path);
            let grid = MatrixGrid::from_path_or_stdin(&resolved, None)?;
            surf.x = grid.x;
            surf.y = grid.y;
            surf.z = grid.z;
            surf.cols = grid.cols;
        }
    }
    Ok(())
}
