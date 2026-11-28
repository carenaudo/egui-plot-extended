use core::fmt;
use std::collections::HashMap;
use std::sync::Arc;

use egui::{Color32, RichText, Sense, Ui, Vec2, vec2};

use crate::data::SeriesBuffer;
use crate::items::{DEFAULT_PALETTE, PointsExt, RugPlot, RugSide};
#[cfg(feature = "stats")]
use crate::items::{HistElement, Histogram, KdePlot, RegPlot};
#[cfg(all(feature = "stats", feature = "colormaps"))]
use crate::items::{Histogram2D, Kde2D};
use crate::layout::subplots::{GridCell, ShareAxis, Subplots};

/// Default soft limit on column dimension `D` (`12`) before [`PairGridError::TooManyDims`] is returned.
pub const DEFAULT_MAX_PAIR_DIMS: usize = 12;

/// Validation error returned by [`PairGrid::build`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PairGridError {
    /// Zero numeric columns provided.
    EmptyColumns,
    /// Dimension `dims` exceeded `max_dims` (`D × D` subplot safety cap).
    TooManyDims {
        /// Number of columns supplied.
        dims: usize,
        /// Configured limit.
        limit: usize,
    },
}

impl fmt::Display for PairGridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyColumns => write!(f, "pair grid requires at least one column"),
            Self::TooManyDims { dims, limit } => {
                write!(
                    f,
                    "pair grid dimension {dims} ({0} panels) exceeds limit {limit}; call .max_dims() to override",
                    dims * dims
                )
            }
        }
    }
}

impl std::error::Error for PairGridError {}

/// Named numeric column in [`PairGrid`].
#[derive(Clone, Debug)]
pub struct PairColumn {
    /// Variable / axis label.
    pub name: String,
    /// Column samples.
    pub values: Arc<[f64]>,
}

/// Diagonal cell kind in [`PairGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum PairDiagKind {
    /// Empty diagonal cells.
    None,
    /// Marginal rug ticks when `stats` feature is disabled.
    #[cfg_attr(not(feature = "stats"), default)]
    Rug,
    /// Univariate histogram (`stats` feature).
    #[cfg(feature = "stats")]
    #[cfg_attr(feature = "stats", default)]
    Hist,
    /// Univariate 1D KDE (`stats` feature).
    #[cfg(feature = "stats")]
    Kde,
}

/// Off-diagonal triangle cell kind in [`PairGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum PairOffDiagKind {
    /// Leave triangle empty (e.g. `corner = true` hides upper triangle).
    None,
    /// Scatter plot (default).
    #[default]
    Scatter,
    /// Annotated Pearson correlation coefficient `r = ...`.
    CorrText,
    /// Linear OLS regression trend + scatter (`stats` feature).
    #[cfg(feature = "stats")]
    Reg,
    /// 2D kernel density heatmap (`stats` + `colormaps`).
    #[cfg(all(feature = "stats", feature = "colormaps"))]
    Kde2D,
    /// 2D binned histogram (`stats` + `colormaps`).
    #[cfg(all(feature = "stats", feature = "colormaps"))]
    Hist2D,
}

#[derive(Clone)]
struct PairHueIndices {
    label: String,
    color: Color32,
    sampled_indices: Vec<usize>,
}

/// $D \times D$ pairwise scatterplot & distribution matrix (`sns.PairGrid`, `sns.pairplot`, `StatsPlots.cornerplot`).
///
/// Supports lower/upper triangle separation, diagonal univariate distributions, `corner: bool`
/// (lower-triangle + diagonal only), Pearson correlation matrix readout, deterministic point
/// decimation per panel (`max_points_per_cell`, default `2_000`) and hover/crosshair suppression above
/// `hover_dim_threshold` (`6`) so even `6×6` over `50,000` rows runs smoothly at $\ge 60\text{ fps}$.
pub struct PairGrid {
    id_salt: String,
    columns: Vec<PairColumn>,
    hue: Vec<String>,
    diag_kind: PairDiagKind,
    lower_kind: PairOffDiagKind,
    upper_kind: PairOffDiagKind,
    corner: bool,
    max_dims: usize,
    max_points_per_cell: usize,
    hover_dim_threshold: usize,
    spacing: Vec2,
    title: Option<String>,
    palette: Vec<Color32>,
}

impl PairGrid {
    /// Creates a [`PairGrid`] from named numeric columns.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, columns: Vec<(impl Into<String>, Arc<[f64]>)>) -> Self {
        Self {
            id_salt: id_salt.into(),
            columns: columns
                .into_iter()
                .map(|(n, v)| PairColumn {
                    name: n.into(),
                    values: v,
                })
                .collect(),
            hue: Vec::new(),
            diag_kind: PairDiagKind::default(),
            lower_kind: PairOffDiagKind::Scatter,
            upper_kind: PairOffDiagKind::Scatter,
            corner: false,
            max_dims: DEFAULT_MAX_PAIR_DIMS,
            max_points_per_cell: 2_000,
            hover_dim_threshold: 6,
            spacing: vec2(6.0, 6.0),
            title: None,
            palette: DEFAULT_PALETTE.to_vec(),
        }
    }

    /// Assigns categorical `hue` labels per observation row.
    #[must_use]
    pub fn hue(mut self, labels: Vec<String>) -> Self {
        self.hue = labels;
        self
    }

    /// Sets the diagonal univariate plot kind.
    #[inline]
    #[must_use]
    pub const fn diag_kind(mut self, kind: PairDiagKind) -> Self {
        self.diag_kind = kind;
        self
    }

    /// Sets the lower-triangle bivariate plot kind.
    #[inline]
    #[must_use]
    pub const fn lower_kind(mut self, kind: PairOffDiagKind) -> Self {
        self.lower_kind = kind;
        self
    }

    /// Sets the upper-triangle bivariate plot kind.
    #[inline]
    #[must_use]
    pub const fn upper_kind(mut self, kind: PairOffDiagKind) -> Self {
        self.upper_kind = kind;
        self
    }

    /// Convenience setter applying `kind` to both lower and upper triangles.
    #[inline]
    #[must_use]
    pub const fn off_diag_kind(mut self, kind: PairOffDiagKind) -> Self {
        self.lower_kind = kind;
        self.upper_kind = kind;
        self
    }

    /// Enables corner-plot mode (hides upper triangle panels above diagonal).
    #[inline]
    #[must_use]
    pub const fn corner(mut self, corner: bool) -> Self {
        self.corner = corner;
        self
    }

    /// Overrides the maximum allowed column count `D` (`DEFAULT_MAX_PAIR_DIMS = 12`).
    #[inline]
    #[must_use]
    pub fn max_dims(mut self, limit: usize) -> Self {
        self.max_dims = limit.max(1);
        self
    }

    /// Sets the maximum scatter/point budget per `(row, col)` panel (default `2_000`).
    #[inline]
    #[must_use]
    pub fn max_points_per_cell(mut self, limit: usize) -> Self {
        self.max_points_per_cell = limit.max(64);
        self
    }

    /// Disables interactive hover coordinate lookups when `D >= threshold` (default `6`).
    #[inline]
    #[must_use]
    pub fn hover_dim_threshold(mut self, threshold: usize) -> Self {
        self.hover_dim_threshold = threshold.max(1);
        self
    }

    /// Sets gap `[dx, dy]` between matrix cells.
    #[inline]
    #[must_use]
    pub fn spacing(mut self, spacing: Vec2) -> Self {
        self.spacing = vec2(spacing.x.max(0.0), spacing.y.max(0.0));
        self
    }

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Overrides categorical palette colors.
    #[must_use]
    pub fn palette(mut self, palette: Vec<Color32>) -> Self {
        if !palette.is_empty() {
            self.palette = palette;
        }
        self
    }

    /// Validates dimensions, computes exact pairwise Pearson correlations, and subsamples cell indices.
    pub fn build(&self) -> Result<PreparedPairGrid, PairGridError> {
        let dims = self.columns.len();
        if dims == 0 {
            return Err(PairGridError::EmptyColumns);
        }
        if dims > self.max_dims {
            return Err(PairGridError::TooManyDims {
                dims,
                limit: self.max_dims,
            });
        }

        let n_rows = self
            .columns
            .iter()
            .map(|c| c.values.len())
            .min()
            .unwrap_or(0);

        let mut correlations = vec![1.0_f64; dims * dims];
        for r in 0..dims {
            for c in (r + 1)..dims {
                let corr = pearson_corr(&self.columns[r].values[..n_rows], &self.columns[c].values[..n_rows]);
                correlations[r * dims + c] = corr;
                correlations[c * dims + r] = corr;
            }
        }

        // Deterministic stratified/stride subsampling down to `max_points_per_cell`.
        let sampled_all: Vec<usize> = if n_rows <= self.max_points_per_cell {
            (0..n_rows).collect()
        } else {
            (0..self.max_points_per_cell)
                .map(|i| (i * n_rows) / self.max_points_per_cell)
                .collect()
        };

        let has_hue = self.hue.len() == n_rows && n_rows > 0;
        let hue_groups: Vec<PairHueIndices> = if has_hue {
            let mut order: Vec<String> = Vec::new();
            let mut map: HashMap<String, Vec<usize>> = HashMap::new();
            for &idx in &sampled_all {
                let key = &self.hue[idx];
                if !map.contains_key(key) {
                    order.push(key.clone());
                }
                map.entry(key.clone()).or_default().push(idx);
            }
            order
                .into_iter()
                .enumerate()
                .map(|(gi, label)| PairHueIndices {
                    sampled_indices: map.remove(&label).unwrap_or_default(),
                    label,
                    color: self.palette[gi % self.palette.len()],
                })
                .collect()
        } else {
            vec![PairHueIndices {
                label: "data".to_owned(),
                color: self.palette[0],
                sampled_indices: sampled_all,
            }]
        };

        let col_bounds: Vec<[f64; 2]> = self
            .columns
            .iter()
            .map(|col| {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for &v in col.values.iter().take(n_rows) {
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                if !lo.is_finite() {
                    [-1.0, 1.0]
                } else if (hi - lo).abs() <= 1e-12 {
                    [lo - 0.5, lo + 0.5]
                } else {
                    let pad = 0.05 * (hi - lo);
                    [lo - pad, hi + pad]
                }
            })
            .collect();

        // Pre-gather sampled `Arc<[f64]>` vectors per `(hue_group, dim)` once at build time for 0 alloc per frame.
        let sampled_cols: Vec<Vec<Arc<[f64]>>> = hue_groups
            .iter()
            .map(|hg| {
                self.columns
                    .iter()
                    .map(|col| {
                        let gathered: Vec<f64> =
                            hg.sampled_indices.iter().map(|&idx| col.values[idx]).collect();
                        Arc::from(gathered)
                    })
                    .collect()
            })
            .collect();

        Ok(PreparedPairGrid {
            id_salt: self.id_salt.clone(),
            columns: self.columns.clone(),
            col_bounds,
            correlations,
            hue_groups,
            sampled_cols,
            has_hue,
            diag_kind: self.diag_kind,
            lower_kind: self.lower_kind,
            upper_kind: self.upper_kind,
            corner: self.corner,
            hover_dim_threshold: self.hover_dim_threshold,
            spacing: self.spacing,
            title: self.title.clone(),
        })
    }
}

/// Prepared $D \times D$ [`PairGrid`] with cached correlations and pre-decimated hue slices.
pub struct PreparedPairGrid {
    id_salt: String,
    columns: Vec<PairColumn>,
    col_bounds: Vec<[f64; 2]>,
    correlations: Vec<f64>,
    hue_groups: Vec<PairHueIndices>,
    sampled_cols: Vec<Vec<Arc<[f64]>>>,
    has_hue: bool,
    diag_kind: PairDiagKind,
    lower_kind: PairOffDiagKind,
    upper_kind: PairOffDiagKind,
    corner: bool,
    hover_dim_threshold: usize,
    spacing: Vec2,
    title: Option<String>,
}

impl PreparedPairGrid {
    /// Column dimension `D`.
    #[inline]
    #[must_use]
    pub fn dims(&self) -> usize {
        self.columns.len()
    }

    /// Precomputed Pearson correlation between variable `row` and variable `col`.
    #[inline]
    #[must_use]
    pub fn correlation(&self, row: usize, col: usize) -> f64 {
        let d = self.dims();
        if row < d && col < d {
            self.correlations[row * d + col]
        } else {
            f64::NAN
        }
    }

    /// Total number of sampled observations rendered per bivariate cell.
    #[must_use]
    pub fn sampled_row_count(&self) -> usize {
        self.hue_groups.iter().map(|g| g.sampled_indices.len()).sum()
    }

    /// Renders the matrix of linked plots inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        let d = self.dims();
        if d == 0 {
            return;
        }
        let disable_hover = d >= self.hover_dim_threshold;

        let mut cells = Vec::with_capacity(d * d);
        for r in 0..d {
            for c in 0..d {
                if self.corner && c > r {
                    continue;
                }
                if r == c && self.diag_kind == PairDiagKind::None {
                    continue;
                }
                if r > c && self.lower_kind == PairOffDiagKind::None {
                    continue;
                }
                if r < c && self.upper_kind == PairOffDiagKind::None {
                    continue;
                }
                cells.push(GridCell::new(r, c));
            }
        }
        if cells.is_empty() {
            return;
        }

        ui.vertical(|ui| {
            if self.has_hue && !self.hue_groups.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    for hg in &self.hue_groups {
                        let (dot_rect, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 4.5, hg.color);
                        ui.label(RichText::new(&hg.label).size(11.5));
                        ui.add_space(6.0);
                    }
                });
            }

            let mut layout = Subplots::new(format!("{}_pair_subplots", self.id_salt), d, d)
                .spacing(self.spacing)
                .share_x(ShareAxis::Cols)
                .share_y(ShareAxis::None)
                .y_axis_min_thickness(38.0);
            if let Some(t) = &self.title {
                layout = layout.title(t.clone());
            }

            layout.show_cells(ui, &cells, |ui, _idx, slot, mut plot| {
                let r = slot.cell.row;
                let c = slot.cell.col;
                let is_bottom = r + 1 == d;
                let is_left = c == 0;
                let x_range = self.col_bounds[c];
                let y_range = self.col_bounds[r];

                plot = plot
                    .show_axes([is_bottom, is_left && r != c])
                    .default_x_bounds(x_range[0], x_range[1]);

                if r != c {
                    plot = plot.default_y_bounds(y_range[0], y_range[1]);
                }
                if disable_hover {
                    plot = plot
                        .show_x(false)
                        .show_y(false)
                        .show_grid([false, false])
                        .allow_boxed_zoom(false);
                }

                if is_bottom {
                    plot = plot.x_axis_label(self.columns[c].name.clone());
                }
                if is_left {
                    plot = plot.y_axis_label(self.columns[r].name.clone());
                }

                if r != c {
                    let kind = if r > c {
                        self.lower_kind
                    } else {
                        self.upper_kind
                    };
                    if kind == PairOffDiagKind::CorrText {
                        let corr = self.correlation(r, c);
                        let center = slot.rect.center();
                        ui.painter().text(
                            center,
                            egui::Align2::CENTER_CENTER,
                            format!("r = {corr:.2}"),
                            egui::FontId::proportional(13.0),
                            ui.visuals().strong_text_color(),
                        );
                        return;
                    }
                }

                plot.show(ui, |plot_ui| {
                    if r == c {
                        self.draw_diagonal(plot_ui, r);
                    } else {
                        let kind = if r > c {
                            self.lower_kind
                        } else {
                            self.upper_kind
                        };
                        self.draw_off_diag(plot_ui, r, c, kind);
                    }
                });
            });
        });
    }

    fn draw_diagonal(&self, plot_ui: &mut egui_plot::PlotUi<'_>, dim: usize) {
        if self.hue_groups.is_empty() {
            return;
        }
        match self.diag_kind {
            PairDiagKind::None => {}
            PairDiagKind::Rug => {
                for (hi, hg) in self.hue_groups.iter().enumerate() {
                    plot_ui.add(
                        RugPlot::new(&hg.label, Arc::clone(&self.sampled_cols[hi][dim]))
                            .side(RugSide::Bottom)
                            .color(hg.color)
                            .id((&self.id_salt, "pair_rug", dim, hi)),
                    );
                }
            }
            #[cfg(feature = "stats")]
            PairDiagKind::Hist => {
                let mut hist = Histogram::new(
                    &self.hue_groups[0].label,
                    Arc::clone(&self.sampled_cols[0][dim]),
                )
                .element(HistElement::Bars)
                .fill_alpha(0.55);
                for (hi, hg) in self.hue_groups.iter().enumerate().skip(1) {
                    hist = hist.series(&hg.label, Arc::clone(&self.sampled_cols[hi][dim]), hg.color);
                }
                hist.add_to(plot_ui);
            }
            #[cfg(feature = "stats")]
            PairDiagKind::Kde => {
                for (hi, hg) in self.hue_groups.iter().enumerate() {
                    KdePlot::new(&hg.label, Arc::clone(&self.sampled_cols[hi][dim]))
                        .color(hg.color)
                        .fill(true)
                        .add_to(plot_ui);
                }
            }
        }
    }

    fn draw_off_diag(
        &self,
        plot_ui: &mut egui_plot::PlotUi<'_>,
        row: usize,
        col: usize,
        kind: PairOffDiagKind,
    ) {
        match kind {
            PairOffDiagKind::None | PairOffDiagKind::CorrText => {}
            PairOffDiagKind::Scatter => {
                for (hi, hg) in self.hue_groups.iter().enumerate() {
                    let buf = SeriesBuffer::from_arcs(
                        Arc::clone(&self.sampled_cols[hi][col]),
                        Arc::clone(&self.sampled_cols[hi][row]),
                    );
                    plot_ui.add(
                        PointsExt::new(&hg.label, buf)
                            .color(hg.color)
                            .radius(2.2)
                            .id((&self.id_salt, "pair_pts", row, col, hi)),
                    );
                }
            }
            #[cfg(feature = "stats")]
            PairOffDiagKind::Reg => {
                for (hi, hg) in self.hue_groups.iter().enumerate() {
                    RegPlot::new(
                        &hg.label,
                        Arc::clone(&self.sampled_cols[hi][col]),
                        Arc::clone(&self.sampled_cols[hi][row]),
                    )
                    .color(hg.color)
                    .add_to(plot_ui);
                }
            }
            #[cfg(all(feature = "stats", feature = "colormaps"))]
            PairOffDiagKind::Kde2D => {
                if let Some(cols) = self.sampled_cols.first() {
                    Kde2D::new(
                        format!("kde_{row}_{col}"),
                        Arc::clone(&cols[col]),
                        Arc::clone(&cols[row]),
                    )
                    .grid_size((48, 48))
                    .add_to(plot_ui);
                }
            }
            #[cfg(all(feature = "stats", feature = "colormaps"))]
            PairOffDiagKind::Hist2D => {
                if let Some(cols) = self.sampled_cols.first() {
                    Histogram2D::new(
                        format!("h2d_{row}_{col}"),
                        Arc::clone(&cols[col]),
                        Arc::clone(&cols[row]),
                    )
                    .bins((24, 24))
                    .add_to(plot_ui);
                }
            }
        }
    }
}

/// Alias matching `StatsPlots.cornerplot` nomenclature.
pub type CornerPlot = PairGrid;

fn pearson_corr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut count = 0usize;
    for i in 0..n {
        if x[i].is_finite() && y[i].is_finite() {
            sx += x[i];
            sy += y[i];
            count += 1;
        }
    }
    if count < 2 {
        return f64::NAN;
    }
    let mx = sx / count as f64;
    let my = sy / count as f64;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in 0..n {
        if x[i].is_finite() && y[i].is_finite() {
            let dx = x[i] - mx;
            let dy = y[i] - my;
            cov += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
    }
    let denom = (vx * vy).sqrt();
    if denom <= 1e-15 {
        0.0
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    }
}
