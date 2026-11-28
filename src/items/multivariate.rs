use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

use egui::{
    Align2, Color32, FontId, Id, Rect, Sense, Shape, Stroke, Ui, pos2, vec2,
};
use egui_plot::{PlotUi, Text};

use crate::data::SeriesBuffer;
use crate::items::{ArrowsExt, DEFAULT_PALETTE, LineExt, PointsExt, PolygonExt};

/// Axis normalization strategy for [`ParallelCoordinates`].
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ParCoordsScale {
    /// Normalize each column linearly to `[0.0, 1.0]` by its finite `[min, max]` range.
    #[default]
    MinMax,
    /// Normalize each column by mean ± 3 standard deviations mapped to `[0.0, 1.0]`.
    ZScore,
    /// Explicit `(min, max)` bounds per column.
    Manual(Vec<(f64, f64)>),
}

#[derive(Clone, Default)]
struct CachedBrushes {
    ranges: Vec<Option<(f64, f64)>>,
}

/// Interactive multi-axis Parallel Coordinates plot (`plotly.Parcoords`, `pandas.parallel_coordinates`).
///
/// Supports per-axis `MinMax` / `ZScore` / `Manual` scaling, `hue` categorical coloring,
/// stratified capping (`max_curves`), programmatic brushing, and interactive pointer vertical-range
/// brushing persisted in `egui` memory (`Id::unique`).
pub struct ParallelCoordinates {
    id_salt: String,
    columns: Vec<(String, Arc<[f64]>)>,
    n_rows: usize,
    hue: Vec<String>,
    scale_mode: ParCoordsScale,
    alpha: f32,
    enable_brushing: bool,
    max_curves: usize,
    palette: Vec<Color32>,
    initial_brushes: Vec<Option<(f64, f64)>>,
    title: Option<String>,
}

impl ParallelCoordinates {
    /// Creates a [`ParallelCoordinates`] widget from named numeric columns.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, columns: Vec<(impl Into<String>, Arc<[f64]>)>) -> Self {
        let cols: Vec<(String, Arc<[f64]>)> = columns
            .into_iter()
            .map(|(n, v)| (n.into(), v))
            .collect();
        let n_rows = cols.iter().map(|(_, v)| v.len()).min().unwrap_or(0);
        let n_axes = cols.len();
        Self {
            id_salt: id_salt.into(),
            columns: cols,
            n_rows,
            hue: Vec::new(),
            scale_mode: ParCoordsScale::MinMax,
            alpha: 0.45,
            enable_brushing: true,
            max_curves: 4_000,
            palette: DEFAULT_PALETTE.to_vec(),
            initial_brushes: vec![None; n_axes],
            title: None,
        }
    }

    /// Assigns categorical `hue` labels matching the column row count.
    #[must_use]
    pub fn hue(mut self, labels: Vec<String>) -> Self {
        self.hue = labels;
        self
    }

    /// Sets [`ParCoordsScale`].
    #[must_use]
    pub fn scale_mode(mut self, mode: ParCoordsScale) -> Self {
        self.scale_mode = mode;
        self
    }

    /// Sets active foreground polyline opacity in `[0.05, 1.0]` (default `0.45`).
    #[inline]
    #[must_use]
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha.clamp(0.05, 1.0);
        self
    }

    /// Enables or disables interactive drag brushing on vertical axes (default `true`).
    #[inline]
    #[must_use]
    pub const fn enable_brushing(mut self, enable: bool) -> Self {
        self.enable_brushing = enable;
        self
    }

    /// Caps rendered polylines via stratified index striding (default `4_000`).
    #[inline]
    #[must_use]
    pub fn max_curves(mut self, max_curves: usize) -> Self {
        self.max_curves = max_curves.max(64);
        self
    }

    /// Sets an explicit initial normalized brush `[lo, hi]` in `[0.0, 1.0]` on axis `axis_idx`.
    #[must_use]
    pub fn brush(mut self, axis_idx: usize, range: Option<(f64, f64)>) -> Self {
        if axis_idx < self.initial_brushes.len() {
            self.initial_brushes[axis_idx] = range.map(|(a, b)| (a.min(b).clamp(0.0, 1.0), a.max(b).clamp(0.0, 1.0)));
        }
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

    /// Sets centered figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Returns how many rows match the currently active brushes in `ctx` (or `initial_brushes`).
    #[must_use]
    pub fn brushed_count(&self, ctx: &egui::Context) -> usize {
        let state_id = Id::unique((&self.id_salt, "parcoords_brushes"));
        let ranges = ctx
            .data(|d| d.get_temp::<CachedBrushes>(state_id).map(|b| b.ranges))
            .unwrap_or_else(|| self.initial_brushes.clone());
        let bounds = self.axis_bounds();
        let mut count = 0usize;
        for row in 0..self.n_rows {
            if self.row_passes_brushes(row, &bounds, &ranges) {
                count += 1;
            }
        }
        count
    }

    fn axis_bounds(&self) -> Vec<(f64, f64)> {
        self.columns
            .iter()
            .enumerate()
            .map(|(ai, (_, col))| {
                if let ParCoordsScale::Manual(bounds) = &self.scale_mode
                    && let Some(&(lo, hi)) = bounds.get(ai)
                    && lo.is_finite()
                    && hi.is_finite()
                    && hi > lo
                {
                    return (lo, hi);
                }
                let slice = &col[..self.n_rows];
                match self.scale_mode {
                    ParCoordsScale::ZScore => {
                        let mut sum = 0.0;
                        let mut cnt = 0usize;
                        for &v in slice {
                            if v.is_finite() {
                                sum += v;
                                cnt += 1;
                            }
                        }
                        if cnt < 2 {
                            return (0.0, 1.0);
                        }
                        let mean = sum / cnt as f64;
                        let var = slice
                            .iter()
                            .filter(|v| v.is_finite())
                            .map(|&v| (v - mean) * (v - mean))
                            .sum::<f64>()
                            / cnt as f64;
                        let sd = var.sqrt().max(1e-9);
                        (mean - 3.0 * sd, mean + 3.0 * sd)
                    }
                    ParCoordsScale::MinMax | ParCoordsScale::Manual(_) => {
                        let mut lo = f64::INFINITY;
                        let mut hi = f64::NEG_INFINITY;
                        for &v in slice {
                            if v.is_finite() {
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                        }
                        if !lo.is_finite() {
                            (0.0, 1.0)
                        } else if (hi - lo).abs() <= 1e-12 {
                            (lo - 0.5, lo + 0.5)
                        } else {
                            (lo, hi)
                        }
                    }
                }
            })
            .collect()
    }

    fn row_passes_brushes(
        &self,
        row: usize,
        bounds: &[(f64, f64)],
        brushes: &[Option<(f64, f64)>],
    ) -> bool {
        for (ai, (_, col)) in self.columns.iter().enumerate() {
            let v = col[row];
            if !v.is_finite() {
                return false;
            }
            if let Some(Some((b0, b1))) = brushes.get(ai) {
                let (lo, hi) = bounds[ai];
                let norm = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
                if norm < *b0 || norm > *b1 {
                    return false;
                }
            }
        }
        true
    }

    /// Renders interactive parallel coordinate axes and brushed polylines inside `ui`.
    pub fn show(&self, ui: &mut Ui) {
        let n_axes = self.columns.len();
        if n_axes < 2 || self.n_rows == 0 {
            return;
        }
        let bounds = self.axis_bounds();
        let state_id = Id::unique((&self.id_salt, "parcoords_brushes"));
        let drag_anchor_id = Id::unique((&self.id_salt, "parcoords_drag_anchor"));

        let mut brushes = ui
            .ctx()
            .data_mut(|d| d.get_temp::<CachedBrushes>(state_id).map(|b| b.ranges))
            .unwrap_or_else(|| self.initial_brushes.clone());
        if brushes.len() != n_axes {
            brushes.resize(n_axes, None);
        }

        // Hue palette lookup
        let mut hue_map: HashMap<&str, Color32> = HashMap::new();
        if self.hue.len() == self.n_rows {
            let mut next_idx = 0usize;
            for h in &self.hue {
                if !hue_map.contains_key(h.as_str()) {
                    hue_map.insert(h.as_str(), self.palette[next_idx % self.palette.len()]);
                    next_idx += 1;
                }
            }
        }

        ui.vertical(|ui| {
            if let Some(t) = &self.title {
                ui.vertical_centered(|ui| ui.heading(t));
            }
            let avail_w = ui.available_width().max(200.0);
            let avail_h = ui.available_height().clamp(180.0, 560.0);
            let (rect, response) = ui.allocate_exact_size(vec2(avail_w, avail_h), Sense::click_and_drag());
            let plot_rect = rect.shrink2(vec2(38.0, 30.0));
            if plot_rect.width() <= 10.0 || plot_rect.height() <= 10.0 {
                return;
            }

            let axis_x = |ai: usize| -> f32 {
                plot_rect.left() + (ai as f32 / (n_axes - 1) as f32) * plot_rect.width()
            };
            let norm_from_y = |py: f32| -> f64 {
                ((plot_rect.bottom() - py) / plot_rect.height()).clamp(0.0, 1.0) as f64
            };
            let y_from_norm = |t: f64| -> f32 {
                plot_rect.bottom() - (t.clamp(0.0, 1.0) as f32) * plot_rect.height()
            };

            if self.enable_brushing {
                if response.drag_started()
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let mut best_ai = None;
                    let mut best_dx = 18.0_f32;
                    for ai in 0..n_axes {
                        let dx = (pos.x - axis_x(ai)).abs();
                        if dx < best_dx {
                            best_dx = dx;
                            best_ai = Some(ai);
                        }
                    }
                    if let Some(ai) = best_ai {
                        let t0 = norm_from_y(pos.y);
                        ui.ctx().data_mut(|d| d.insert_temp(drag_anchor_id, Some((ai, t0))));
                    }
                }
                if response.dragged()
                    && let Some(pos) = response.interact_pointer_pos()
                    && let Some((ai, t0)) = ui
                        .ctx()
                        .data_mut(|d| d.get_temp::<Option<(usize, f64)>>(drag_anchor_id).flatten())
                {
                    let t1 = norm_from_y(pos.y);
                    brushes[ai] = Some((t0.min(t1), t0.max(t1)));
                }
                if response.drag_stopped() {
                    ui.ctx().data_mut(|d| d.insert_temp(drag_anchor_id, Option::<(usize, f64)>::None));
                }
                if response.double_clicked()
                    && let Some(pos) = response.hover_pos()
                {
                    for (ai, br) in brushes.iter_mut().enumerate() {
                        if (pos.x - axis_x(ai)).abs() < 18.0 {
                            *br = None;
                        }
                    }
                }
            }

            ui.ctx()
                .data_mut(|d| d.insert_temp(state_id, CachedBrushes { ranges: brushes.clone() }));

            let painter = ui.painter_at(rect);
            let n_draw = self.n_rows.min(self.max_curves);
            let mut dim_lines = Vec::new();
            let mut active_lines = Vec::new();

            for k in 0..n_draw {
                let row = (k * self.n_rows) / n_draw;
                let mut pts = Vec::with_capacity(n_axes);
                let mut valid = true;
                for (ai, (_, col)) in self.columns.iter().enumerate() {
                    let v = col[row];
                    if !v.is_finite() {
                        valid = false;
                        break;
                    }
                    let (lo, hi) = bounds[ai];
                    let norm = (v - lo) / (hi - lo);
                    pts.push(pos2(axis_x(ai), y_from_norm(norm)));
                }
                if !valid {
                    continue;
                }
                let base_col = if self.hue.len() == self.n_rows {
                    hue_map[self.hue[row].as_str()]
                } else {
                    self.palette[0]
                };
                if self.row_passes_brushes(row, &bounds, &brushes) {
                    active_lines.push((pts, base_col.linear_multiply(self.alpha)));
                } else {
                    dim_lines.push((pts, base_col.linear_multiply(0.08)));
                }
            }

            for (pts, col) in dim_lines {
                painter.add(Shape::line(pts, Stroke::new(1.0, col)));
            }
            for (pts, col) in active_lines {
                painter.add(Shape::line(pts, Stroke::new(1.25, col)));
            }

            // Draw axes, bounds labels, and brush bars
            let axis_col = ui.visuals().strong_text_color();
            let font = FontId::proportional(11.0);
            for (ai, (name, _)) in self.columns.iter().enumerate() {
                let x = axis_x(ai);
                painter.line_segment(
                    [pos2(x, plot_rect.top()), pos2(x, plot_rect.bottom())],
                    Stroke::new(1.5, axis_col),
                );
                let (lo, hi) = bounds[ai];
                painter.text(
                    pos2(x, plot_rect.top() - 8.0),
                    Align2::CENTER_BOTTOM,
                    name,
                    font.clone(),
                    axis_col,
                );
                painter.text(
                    pos2(x, plot_rect.top() + 2.0),
                    Align2::CENTER_TOP,
                    format!("{hi:.2}"),
                    FontId::monospace(9.5),
                    axis_col.linear_multiply(0.75),
                );
                painter.text(
                    pos2(x, plot_rect.bottom() + 4.0),
                    Align2::CENTER_TOP,
                    format!("{lo:.2}"),
                    FontId::monospace(9.5),
                    axis_col.linear_multiply(0.75),
                );

                if let Some((b0, b1)) = brushes[ai] {
                    let y_top = y_from_norm(b1);
                    let y_bot = y_from_norm(b0);
                    let br_rect = Rect::from_min_max(pos2(x - 5.0, y_top), pos2(x + 5.0, y_bot));
                    painter.rect_filled(br_rect, 2.0, Color32::from_rgba_unmultiplied(255, 165, 0, 110));
                    painter.rect_stroke(
                        br_rect,
                        2.0,
                        Stroke::new(1.5, Color32::from_rgb(230, 120, 0)),
                        egui::StrokeKind::Outside,
                    );
                }
            }
        });
    }
}

/// Evaluates the Andrews Fourier curve $f(t)$ for observation vector `row` at angles `t_eval` in $[-\pi, \pi]$.
#[must_use]
pub fn andrews_curve(row: &[f64], t_eval: &[f64]) -> Vec<f64> {
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
    t_eval
        .iter()
        .map(|&t| {
            let mut sum = if let Some(&x0) = row.first() {
                x0 * inv_sqrt2
            } else {
                0.0
            };
            for (j, &xj) in row.iter().enumerate().skip(1) {
                let k = j.div_ceil(2) as f64;
                if j % 2 == 1 {
                    sum += xj * (k * t).sin();
                } else {
                    sum += xj * (k * t).cos();
                }
            }
            sum
        })
        .collect()
}

/// Fourier projection Andrews Curves visualization (`pandas.andrews_curves`, `StatsPlots.andrewsplot`).
pub struct AndrewsPlot {
    id_salt: String,
    columns: Vec<Arc<[f64]>>,
    hue: Vec<String>,
    n_points: usize,
    max_curves: usize,
    alpha: f32,
    palette: Vec<Color32>,
}

impl AndrewsPlot {
    /// Creates an [`AndrewsPlot`] from numeric feature columns.
    #[must_use]
    pub fn new(id_salt: impl Into<String>, columns: Vec<Arc<[f64]>>) -> Self {
        Self {
            id_salt: id_salt.into(),
            columns,
            hue: Vec::new(),
            n_points: 160,
            max_curves: 600,
            alpha: 0.45,
            palette: DEFAULT_PALETTE.to_vec(),
        }
    }

    /// Assigns categorical `hue` labels per observation row.
    #[must_use]
    pub fn hue(mut self, labels: Vec<String>) -> Self {
        self.hue = labels;
        self
    }

    /// Sets curve sample count over $[-\pi, \pi]$ (default `160`).
    #[inline]
    #[must_use]
    pub fn n_points(mut self, count: usize) -> Self {
        self.n_points = count.clamp(32, 1024);
        self
    }

    /// Caps rendered observation curves via even striding (default `600`).
    #[inline]
    #[must_use]
    pub fn max_curves(mut self, limit: usize) -> Self {
        self.max_curves = limit.max(16);
        self
    }

    /// Sets curve opacity in `[0.05, 1.0]`.
    #[inline]
    #[must_use]
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha.clamp(0.05, 1.0);
        self
    }

    /// Computes standardized Andrews curves and adds them onto `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let n_dims = self.columns.len();
        let n_rows = self.columns.iter().map(|c| c.len()).min().unwrap_or(0);
        if n_dims == 0 || n_rows == 0 {
            return;
        }

        // Standardize each feature to zero mean, unit variance
        let mut means = vec![0.0_f64; n_dims];
        let mut sds = vec![1.0_f64; n_dims];
        for (d, col) in self.columns.iter().enumerate() {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for &v in col.iter().take(n_rows) {
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let m = sum / cnt as f64;
                means[d] = m;
                let var = col
                    .iter()
                    .take(n_rows)
                    .filter(|v| v.is_finite())
                    .map(|&v| (v - m) * (v - m))
                    .sum::<f64>()
                    / cnt as f64;
                sds[d] = var.sqrt().max(1e-9);
            }
        }

        let t_eval: Arc<[f64]> = Arc::from(
            (0..self.n_points)
                .map(|i| -PI + (2.0 * PI) * (i as f64 / (self.n_points - 1) as f64))
                .collect::<Vec<_>>(),
        );

        let mut hue_map: HashMap<&str, (usize, bool)> = HashMap::new();
        let mut next_h = 0usize;
        let has_hue = self.hue.len() == n_rows;

        let n_draw = n_rows.min(self.max_curves);
        let mut feat_buf = vec![0.0_f64; n_dims];
        for k in 0..n_draw {
            let r = (k * n_rows) / n_draw;
            let mut valid = true;
            for d in 0..n_dims {
                let v = self.columns[d][r];
                if !v.is_finite() {
                    valid = false;
                    break;
                }
                feat_buf[d] = (v - means[d]) / sds[d];
            }
            if !valid {
                continue;
            }
            let ys = andrews_curve(&feat_buf, &t_eval);
            let (label, color) = if has_hue {
                let h = self.hue[r].as_str();
                let entry = hue_map.entry(h).or_insert_with(|| {
                    let idx = next_h;
                    next_h += 1;
                    (idx, false)
                });
                let col = self.palette[entry.0 % self.palette.len()].linear_multiply(self.alpha);
                let name = if !entry.1 {
                    entry.1 = true;
                    h.to_owned()
                } else {
                    String::new()
                };
                (name, col)
            } else {
                let col = self.palette[0].linear_multiply(self.alpha);
                (if k == 0 { self.id_salt.clone() } else { String::new() }, col)
            };

            let mut line = LineExt::new(label, SeriesBuffer::from_arcs(Arc::clone(&t_eval), Arc::from(ys)))
                .color(color)
                .width(1.25)
                .id((&self.id_salt, "andrews", k));
            if k > 0 && !has_hue {
                line = line.id((&self.id_salt, "andrews_extra", k));
            }
            plot_ui.add(line);
        }
    }
}

/// Top-2 Principal Component Analysis decomposition result for [`Biplot`].
#[derive(Clone, Debug, PartialEq)]
pub struct Pca2DResult {
    /// Projected observation scores `(PC1, PC2)` of length `N`.
    pub scores: Vec<[f64; 2]>,
    /// Variable loadings `(PC1, PC2)` of length `D`.
    pub loadings: Vec<[f64; 2]>,
    /// Fraction of total variance explained by `(PC1, PC2)`.
    pub explained_variance: [f64; 2],
}

/// Pure-Rust 2D PCA via symmetric Jacobi eigendecomposition of the feature covariance/correlation matrix.
#[must_use]
pub fn compute_pca_2d(rows: &[&[f64]], standardize: bool) -> Option<Pca2DResult> {
    let n = rows.len();
    let d = rows.first().map_or(0, |r| r.len());
    if n < 2 || d < 2 {
        return None;
    }

    let mut clean: Vec<Vec<f64>> = Vec::with_capacity(n);
    for row in rows {
        if row.len() >= d && row[..d].iter().all(|v| v.is_finite()) {
            clean.push(row[..d].to_vec());
        }
    }
    let m = clean.len();
    if m < 2 {
        return None;
    }

    let mut means = vec![0.0_f64; d];
    for r in &clean {
        for j in 0..d {
            means[j] += r[j];
        }
    }
    for mj in &mut means {
        *mj /= m as f64;
    }
    for r in &mut clean {
        for j in 0..d {
            r[j] -= means[j];
        }
    }
    if standardize {
        for j in 0..d {
            let var = clean.iter().map(|r| r[j] * r[j]).sum::<f64>() / (m - 1) as f64;
            let sd = var.sqrt().max(1e-12);
            for r in &mut clean {
                r[j] /= sd;
            }
        }
    }

    // D x D symmetric sample covariance matrix
    let mut cov = vec![0.0_f64; d * d];
    for r in &clean {
        for i in 0..d {
            for j in i..d {
                cov[i * d + j] += r[i] * r[j];
            }
        }
    }
    let inv_dof = 1.0 / (m - 1) as f64;
    for i in 0..d {
        for j in i..d {
            let val = cov[i * d + j] * inv_dof;
            cov[i * d + j] = val;
            cov[j * d + i] = val;
        }
    }

    let (eigenvals, eigenvecs) = jacobi_symmetric(&cov, d);
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| eigenvals[b].total_cmp(&eigenvals[a]));

    let total_var: f64 = eigenvals.iter().map(|&v| v.max(0.0)).sum::<f64>().max(1e-12);
    let k0 = order[0];
    let k1 = order[1];
    let e0 = eigenvals[k0].max(0.0);
    let e1 = eigenvals[k1].max(0.0);

    let mut scores: Vec<[f64; 2]> = clean
        .iter()
        .map(|r| {
            let s0: f64 = (0..d).map(|j| r[j] * eigenvecs[j * d + k0]).sum();
            let s1: f64 = (0..d).map(|j| r[j] * eigenvecs[j * d + k1]).sum();
            [s0, s1]
        })
        .collect();

    // Enforce deterministic eigenvector sign convention (largest-abs loading positive)
    let sign_for = |col: usize| -> f64 {
        let mut best_abs = 0.0;
        let mut sgn = 1.0;
        for j in 0..d {
            let v = eigenvecs[j * d + col];
            if v.abs() > best_abs {
                best_abs = v.abs();
                sgn = if v < 0.0 { -1.0 } else { 1.0 };
            }
        }
        sgn
    };
    let sgn0 = sign_for(k0);
    let sgn1 = sign_for(k1);
    for sc in &mut scores {
        sc[0] *= sgn0;
        sc[1] *= sgn1;
    }

    let loadings: Vec<[f64; 2]> = (0..d)
        .map(|j| [eigenvecs[j * d + k0] * sgn0, eigenvecs[j * d + k1] * sgn1])
        .collect();

    Some(Pca2DResult {
        scores,
        loadings,
        explained_variance: [e0 / total_var, e1 / total_var],
    })
}

fn jacobi_symmetric(mat: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0_f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    let max_sweeps = 64 * d * d;
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for i in 0..d {
            for j in (i + 1)..d {
                let val = a[i * d + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p * d + p];
        let aqq = a[q * d + q];
        let apq = a[p * d + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * d + p] = app - t * apq;
        a[q * d + q] = aqq + t * apq;
        a[p * d + q] = 0.0;
        a[q * d + p] = 0.0;

        for k in 0..d {
            if k != p && k != q {
                let akp = a[k * d + p];
                let akq = a[k * d + q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k * d + p] = new_kp;
                a[p * d + k] = new_kp;
                a[k * d + q] = new_kq;
                a[q * d + k] = new_kq;
            }
        }
        for k in 0..d {
            let vkp = v[k * d + p];
            let vkq = v[k * d + q];
            v[k * d + p] = c * vkp - s * vkq;
            v[k * d + q] = s * vkp + c * vkq;
        }
    }
    let evals = (0..d).map(|i| a[i * d + i]).collect();
    (evals, v)
}

/// PCA Biplot combining observation scores, 95% group confidence ellipses, and auto-scaled variable loading arrows (`R::biplot`).
pub struct Biplot {
    name: String,
    var_names: Vec<String>,
    pca: Pca2DResult,
    groups: Vec<String>,
    show_ellipses: bool,
    palette: Vec<Color32>,
    arrow_color: Color32,
}

impl Biplot {
    /// Computes PCA on `rows` (`N x D`) and builds a [`Biplot`].
    #[must_use]
    pub fn from_matrix(
        name: impl Into<String>,
        var_names: Vec<String>,
        rows: &[&[f64]],
        standardize: bool,
    ) -> Self {
        let pca = compute_pca_2d(rows, standardize).unwrap_or(Pca2DResult {
            scores: Vec::new(),
            loadings: Vec::new(),
            explained_variance: [0.0, 0.0],
        });
        Self::from_pca(name, var_names, pca)
    }

    /// Creates a [`Biplot`] from a precomputed [`Pca2DResult`].
    #[must_use]
    pub fn from_pca(name: impl Into<String>, var_names: Vec<String>, pca: Pca2DResult) -> Self {
        Self {
            name: name.into(),
            var_names,
            pca,
            groups: Vec::new(),
            show_ellipses: true,
            palette: DEFAULT_PALETTE.to_vec(),
            arrow_color: Color32::from_rgb(190, 35, 35),
        }
    }

    /// Assigns group labels matching `scores.len()` for distinct point colors & covariance ellipses.
    #[must_use]
    pub fn groups(mut self, groups: Vec<String>) -> Self {
        self.groups = groups;
        self
    }

    /// Toggles 95% confidence covariance ellipses per group (default `true`).
    #[inline]
    #[must_use]
    pub const fn show_ellipses(mut self, show: bool) -> Self {
        self.show_ellipses = show;
        self
    }

    /// Sets loading vector arrow color.
    #[inline]
    #[must_use]
    pub const fn arrow_color(mut self, color: Color32) -> Self {
        self.arrow_color = color;
        self
    }

    /// Returns the underlying [`Pca2DResult`].
    #[must_use]
    pub fn pca(&self) -> &Pca2DResult {
        &self.pca
    }

    /// Renders score points, optional group confidence ellipses, loading arrows, and labels into `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let n = self.pca.scores.len();
        if n == 0 {
            return;
        }

        // Group scores
        let mut group_order: Vec<String> = Vec::new();
        let mut group_pts: HashMap<String, Vec<[f64; 2]>> = HashMap::new();
        if self.groups.len() == n {
            for i in 0..n {
                let g = &self.groups[i];
                if !group_pts.contains_key(g) {
                    group_order.push(g.clone());
                }
                group_pts.entry(g.clone()).or_default().push(self.pca.scores[i]);
            }
        } else {
            group_order.push(self.name.clone());
            group_pts.insert(self.name.clone(), self.pca.scores.clone());
        }

        for (gi, gname) in group_order.iter().enumerate() {
            let pts = &group_pts[gname];
            let col = self.palette[gi % self.palette.len()];
            let xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
            let ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
            plot_ui.add(
                PointsExt::new(gname, SeriesBuffer::from_vecs(xs, ys))
                    .color(col)
                    .radius(3.2)
                    .id((&self.name, "biplot_pts", gi)),
            );

            if self.show_ellipses
                && pts.len() >= 4
                && let Some(ring) = covariance_ellipse_95(pts)
            {
                plot_ui.add(
                    PolygonExt::new(format!("{gname} 95%"), ring)
                        .fill_color(col.linear_multiply(0.10))
                        .stroke(Stroke::new(1.25, col)),
                );
            }
        }

        // Auto-scale loading vectors to match 0.8 * max score radius
        let max_score = self
            .pca
            .scores
            .iter()
            .map(|p| p[0].hypot(p[1]))
            .fold(0.0_f64, f64::max)
            .max(1e-9);
        let max_load = self
            .pca
            .loadings
            .iter()
            .map(|l| l[0].hypot(l[1]))
            .fold(0.0_f64, f64::max)
            .max(1e-9);
        let scale = 0.8 * max_score / max_load;

        let d = self.pca.loadings.len();
        let ox = vec![0.0_f64; d];
        let oy = vec![0.0_f64; d];
        let mut ux = Vec::with_capacity(d);
        let mut vy = Vec::with_capacity(d);
        for &[lx, ly] in &self.pca.loadings {
            ux.push(lx * scale);
            vy.push(ly * scale);
        }
        plot_ui.add(
            ArrowsExt::new("Loadings", ox, oy, ux.clone(), vy.clone())
                .color(self.arrow_color)
                .angles(crate::items::ArrowAngles::Xy)
                .scale(Some(1.0)),
        );

        for (i, (&x_end, &y_end)) in ux.iter().zip(vy.iter()).enumerate() {
            let label = self
                .var_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("V{i}"));
            plot_ui.text(Text::new(
                format!("var_{i}"),
                egui_plot::PlotPoint::new(x_end * 1.07, y_end * 1.07),
                label,
            ));
        }
    }
}

fn covariance_ellipse_95(pts: &[[f64; 2]]) -> Option<Vec<[f64; 2]>> {
    let n = pts.len() as f64;
    if pts.len() < 3 {
        return None;
    }
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let mut cxx = 0.0;
    let mut cyy = 0.0;
    let mut cxy = 0.0;
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    cxx /= n - 1.0;
    cyy /= n - 1.0;
    cxy /= n - 1.0;

    let tr = cxx + cyy;
    let disc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).sqrt();
    let l1 = (0.5 * (tr + disc)).max(1e-12);
    let l2 = (0.5 * (tr - disc)).max(1e-12);
    let theta = if cxy.abs() > 1e-15 || (cxx - cyy).abs() > 1e-15 {
        0.5 * (2.0 * cxy).atan2(cxx - cyy)
    } else {
        0.0
    };
    let (st, ct) = theta.sin_cos();
    let chi2_95 = 5.991_464_547_107_979_f64; // chi^2(df=2, 0.95)
    let rx = (chi2_95 * l1).sqrt();
    let ry = (chi2_95 * l2).sqrt();

    let segs = 48;
    let mut ring = Vec::with_capacity(segs);
    for k in 0..segs {
        let ang = 2.0 * PI * (k as f64) / (segs as f64);
        let ex = rx * ang.cos();
        let ey = ry * ang.sin();
        ring.push([mx + ex * ct - ey * st, my + ex * st + ey * ct]);
    }
    Some(ring)
}
