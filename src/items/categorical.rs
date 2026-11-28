use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::{Arc, OnceLock};

use egui::{Color32, Id, Mesh, Pos2, Rect, Shape, Stroke, Ui, pos2};
use egui_plot::{
    ItemId, Orientation, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint,
    PlotTransform, PlotUi,
};

use crate::items::DEFAULT_PALETTE as PALETTE_MATLAB;
use crate::data::SeriesBuffer;
use crate::items::{ErrorBarStyle, ErrorBars, LineExt, PointsExt};
use crate::stats::{
    BandwidthRule, BarError, BarEstimator, BoxSummary, BoxenDepthRule, BoxenSummary, KdeKernel,
    compute_box_summary, compute_boxen, compute_category_stat, compute_kde_1d,
};

#[derive(Clone)]
struct BoxItemEntry {
    pos: f64,
    summary: BoxSummary,
    color: Color32,
}

/// Extended statistical box-and-whisker plot counterpart to [`egui_plot::BoxPlot`].
///
/// Computes quartiles, Tukey fences, median notches, arithmetic mean, and outlier fliers
/// directly from raw observations, with multi-hue dodging and vertical/horizontal orientation.
#[derive(Clone)]
pub struct BoxPlotExt {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    groups: Vec<(f64, Arc<[f64]>, Color32)>,
    whis: f64,
    notch: bool,
    show_fliers: bool,
    show_mean: bool,
    box_width: f64,
    fill_alpha: f32,
    orientation: Orientation,
    computed: Vec<BoxItemEntry>,
    bounds: PlotBounds,
}

impl BoxPlotExt {
    /// Creates an empty [`BoxPlotExt`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            groups: Vec::new(),
            whis: 1.5,
            notch: false,
            show_fliers: true,
            show_mean: false,
            box_width: 0.55,
            fill_alpha: 0.35,
            orientation: Orientation::Vertical,
            computed: Vec::new(),
            bounds: PlotBounds::NOTHING,
        }
    }

    /// Adds a raw-data category group at coordinate `pos`.
    #[must_use]
    pub fn group(mut self, pos: f64, values: Arc<[f64]>) -> Self {
        let idx = self.groups.len();
        let color = PALETTE_MATLAB[idx % PALETTE_MATLAB.len()];
        self.push_group_incremental(pos, values, color);
        self
    }

    /// Adds a raw-data category group at coordinate `pos` with an explicit color.
    #[must_use]
    pub fn group_colored(mut self, pos: f64, values: Arc<[f64]>, color: Color32) -> Self {
        self.push_group_incremental(pos, values, color);
        self
    }

    /// Adds a precomputed [`BoxSummary`] directly without re-scanning raw values.
    #[must_use]
    pub fn group_summary(mut self, pos: f64, summary: BoxSummary, color: Color32) -> Self {
        self.push_computed_entry(pos, summary, color);
        self
    }

    fn push_group_incremental(&mut self, pos: f64, values: Arc<[f64]>, color: Color32) {
        if let Some(summary) = compute_box_summary(&values, self.whis) {
            self.push_computed_entry(pos, summary, color);
        }
        self.groups.push((pos, values, color));
    }

    fn push_computed_entry(&mut self, pos: f64, summary: BoxSummary, color: Color32) {
        let half_w = 0.5 * self.box_width;
        let min_v = summary
            .fliers
            .iter()
            .copied()
            .fold(summary.lower_whisker, f64::min);
        let max_v = summary
            .fliers
            .iter()
            .copied()
            .fold(summary.upper_whisker, f64::max);
        match self.orientation {
            Orientation::Vertical => {
                self.bounds.extend_with(&PlotPoint::new(pos - half_w, min_v));
                self.bounds.extend_with(&PlotPoint::new(pos + half_w, max_v));
            }
            Orientation::Horizontal => {
                self.bounds.extend_with(&PlotPoint::new(min_v, pos - half_w));
                self.bounds.extend_with(&PlotPoint::new(max_v, pos + half_w));
            }
        }
        self.computed.push(BoxItemEntry {
            pos,
            summary,
            color,
        });
    }

    /// Sets Tukey whisker IQR multiplier (default `1.5`).
    #[must_use]
    pub fn whis(mut self, whis: f64) -> Self {
        self.whis = whis.max(0.0);
        self.rebuild();
        self
    }

    /// Enables or disables median confidence notches.
    #[must_use]
    pub const fn notch(mut self, notch: bool) -> Self {
        self.notch = notch;
        self
    }

    /// Toggles outlier flier markers (default `true`).
    #[must_use]
    pub const fn show_fliers(mut self, show: bool) -> Self {
        self.show_fliers = show;
        self
    }

    /// Toggles mean diamond marker (default `false`).
    #[must_use]
    pub const fn show_mean(mut self, show: bool) -> Self {
        self.show_mean = show;
        self
    }

    /// Sets box width in axis coordinate units (default `0.55`).
    #[must_use]
    pub fn box_width(mut self, width: f64) -> Self {
        self.box_width = width.max(0.02);
        self.rebuild();
        self
    }

    /// Sets vertical or horizontal orientation.
    #[must_use]
    pub fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self.rebuild();
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Returns computed summaries (useful for inspection/tests).
    #[must_use]
    pub fn summaries(&self) -> Vec<&BoxSummary> {
        self.computed.iter().map(|e| &e.summary).collect()
    }

    fn rebuild(&mut self) {
        self.computed.clear();
        let mut b = PlotBounds::NOTHING;
        let half_w = 0.5 * self.box_width;

        for &(pos, ref vals, color) in &self.groups {
            let Some(summary) = compute_box_summary(vals, self.whis) else {
                continue;
            };
            let min_v = summary
                .fliers
                .iter()
                .copied()
                .fold(summary.lower_whisker, f64::min);
            let max_v = summary
                .fliers
                .iter()
                .copied()
                .fold(summary.upper_whisker, f64::max);
            match self.orientation {
                Orientation::Vertical => {
                    b.extend_with(&PlotPoint::new(pos - half_w, min_v));
                    b.extend_with(&PlotPoint::new(pos + half_w, max_v));
                }
                Orientation::Horizontal => {
                    b.extend_with(&PlotPoint::new(min_v, pos - half_w));
                    b.extend_with(&PlotPoint::new(max_v, pos + half_w));
                }
            }
            self.computed.push(BoxItemEntry {
                pos,
                summary,
                color,
            });
        }
        self.bounds = b;
    }

    fn to_pt(&self, arg: f64, val: f64) -> PlotPoint {
        match self.orientation {
            Orientation::Vertical => PlotPoint::new(arg, val),
            Orientation::Horizontal => PlotPoint::new(val, arg),
        }
    }
}

impl PlotItem for BoxPlotExt {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let half_w = 0.5 * self.box_width;
        let cap_w = 0.25 * self.box_width;
        let lw = if self.highlight { 2.0 } else { 1.5 };

        for entry in &self.computed {
            let s = &entry.summary;
            let fill = entry.color.linear_multiply(self.fill_alpha);
            let stroke = Stroke::new(lw, entry.color);

            if self.notch && s.notch_high > s.notch_low && s.q3 > s.q1 {
                // Draw concave notched box using two quad bands meeting at the median waist.
                let nw = half_w * 0.55;
                let n_lo = s.notch_low.clamp(s.q1, s.median);
                let n_hi = s.notch_high.clamp(s.median, s.q3);
                let ring = [
                    self.to_pt(entry.pos - half_w, s.q1),
                    self.to_pt(entry.pos + half_w, s.q1),
                    self.to_pt(entry.pos + half_w, n_lo),
                    self.to_pt(entry.pos + nw, s.median),
                    self.to_pt(entry.pos + half_w, n_hi),
                    self.to_pt(entry.pos + half_w, s.q3),
                    self.to_pt(entry.pos - half_w, s.q3),
                    self.to_pt(entry.pos - half_w, n_hi),
                    self.to_pt(entry.pos - nw, s.median),
                    self.to_pt(entry.pos - half_w, n_lo),
                ];
                let screen: Vec<Pos2> = ring
                    .iter()
                    .map(|p| transform.position_from_point(p))
                    .collect();
                let mut mesh = Mesh::default();
                for &p in &screen {
                    mesh.colored_vertex(p, fill);
                }
                // Triangulate symmetric hourglass explicitly (10 vertices, zero concave errors).
                for &[a, b, c] in &[
                    [0, 1, 2],
                    [0, 2, 9],
                    [9, 2, 3],
                    [9, 3, 8],
                    [8, 3, 4],
                    [8, 4, 7],
                    [7, 4, 5],
                    [7, 5, 6],
                ] {
                    mesh.add_triangle(a, b, c);
                }
                shapes.push(Shape::Mesh(Arc::new(mesh)));
                shapes.push(Shape::closed_line(screen, stroke));

                let med_l = transform.position_from_point(&self.to_pt(entry.pos - nw, s.median));
                let med_r = transform.position_from_point(&self.to_pt(entry.pos + nw, s.median));
                shapes.push(Shape::line_segment([med_l, med_r], Stroke::new(lw * 1.5, entry.color)));
            } else {
                let rect = transform.rect_from_values(
                    &self.to_pt(entry.pos - half_w, s.q1),
                    &self.to_pt(entry.pos + half_w, s.q3),
                );
                shapes.push(Shape::rect_filled(rect, 0.0, fill));
                shapes.push(Shape::rect_stroke(
                    rect,
                    0.0,
                    stroke,
                    egui::StrokeKind::Middle,
                ));
                let med_l = transform.position_from_point(&self.to_pt(entry.pos - half_w, s.median));
                let med_r = transform.position_from_point(&self.to_pt(entry.pos + half_w, s.median));
                shapes.push(Shape::line_segment([med_l, med_r], Stroke::new(lw * 1.5, entry.color)));
            }

            // Whiskers and end caps.
            let q1_c = transform.position_from_point(&self.to_pt(entry.pos, s.q1));
            let lo_c = transform.position_from_point(&self.to_pt(entry.pos, s.lower_whisker));
            let q3_c = transform.position_from_point(&self.to_pt(entry.pos, s.q3));
            let hi_c = transform.position_from_point(&self.to_pt(entry.pos, s.upper_whisker));
            shapes.push(Shape::line_segment([q1_c, lo_c], stroke));
            shapes.push(Shape::line_segment([q3_c, hi_c], stroke));

            let cap_l0 = transform.position_from_point(&self.to_pt(entry.pos - cap_w, s.lower_whisker));
            let cap_r0 = transform.position_from_point(&self.to_pt(entry.pos + cap_w, s.lower_whisker));
            let cap_l1 = transform.position_from_point(&self.to_pt(entry.pos - cap_w, s.upper_whisker));
            let cap_r1 = transform.position_from_point(&self.to_pt(entry.pos + cap_w, s.upper_whisker));
            shapes.push(Shape::line_segment([cap_l0, cap_r0], stroke));
            shapes.push(Shape::line_segment([cap_l1, cap_r1], stroke));

            if self.show_mean {
                let mc = transform.position_from_point(&self.to_pt(entry.pos, s.mean));
                let d = 4.0;
                shapes.push(Shape::convex_polygon(
                    vec![
                        pos2(mc.x, mc.y - d),
                        pos2(mc.x + d, mc.y),
                        pos2(mc.x, mc.y + d),
                        pos2(mc.x - d, mc.y),
                    ],
                    entry.color,
                    Stroke::NONE,
                ));
            }

            if self.show_fliers && !s.fliers.is_empty() {
                const FLIER_HEX: [(f32, f32); 6] = [
                    (2.5, 0.0),
                    (1.25, 2.165_063_5),
                    (-1.25, 2.165_063_5),
                    (-2.5, 0.0),
                    (-1.25, -2.165_063_5),
                    (1.25, -2.165_063_5),
                ];
                let mut fmesh = Mesh::default();
                fmesh.reserve_vertices(s.fliers.len() * 6);
                fmesh.reserve_triangles(s.fliers.len() * 4);
                for &f in &s.fliers {
                    let fp = transform.position_from_point(&self.to_pt(entry.pos, f));
                    let base = fmesh.vertices.len() as u32;
                    for &(dx, dy) in &FLIER_HEX {
                        fmesh.colored_vertex(pos2(fp.x + dx, fp.y + dy), entry.color);
                    }
                    fmesh.add_triangle(base, base + 1, base + 2);
                    fmesh.add_triangle(base, base + 2, base + 3);
                    fmesh.add_triangle(base, base + 3, base + 4);
                    fmesh.add_triangle(base, base + 4, base + 5);
                }
                shapes.push(Shape::Mesh(Arc::new(fmesh)));
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.computed.first().map_or(PALETTE_MATLAB[0], |g| g.color)
    }
    fn highlight(&mut self) {
        self.highlight = true;
    }
    fn highlighted(&self) -> bool {
        self.highlight
    }
    fn id(&self) -> ItemId {
        self.id
    }
    fn allow_hover(&self) -> bool {
        false
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.bounds
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

struct BarSeriesInput {
    name: String,
    color: Color32,
    groups: Vec<(f64, Arc<[f64]>)>,
}

/// Statistical grouped/aggregated bar chart counterpart to [`egui_plot::BarChart`]
/// (`sns.barplot`, `sns.countplot`, `StatsPlots.groupedbar`).
pub struct BarChartExt {
    series: Vec<BarSeriesInput>,
    estimator: BarEstimator,
    error: BarError,
    dodge: bool,
    bar_width: f64,
    cap_width_px: f32,
    fill_alpha: f32,
    orientation: Orientation,
}

impl BarChartExt {
    /// Creates an empty [`BarChartExt`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            series: Vec::new(),
            estimator: BarEstimator::Mean,
            error: BarError::StdErr,
            dodge: true,
            bar_width: 0.72,
            cap_width_px: 6.0,
            fill_alpha: 0.78,
            orientation: Orientation::Vertical,
        }
    }

    /// Adds a hue series consisting of `(category_pos, raw_observations)` pairs.
    #[must_use]
    pub fn series(
        mut self,
        name: impl Into<String>,
        color: Color32,
        groups: Vec<(f64, Arc<[f64]>)>,
    ) -> Self {
        self.series.push(BarSeriesInput {
            name: name.into(),
            color,
            groups,
        });
        self
    }

    /// Sets [`BarEstimator`] (`Mean`, `Median`, `Count`, `Sum`).
    #[must_use]
    pub const fn estimator(mut self, estimator: BarEstimator) -> Self {
        self.estimator = estimator;
        self
    }

    /// Sets [`BarError`] (`None`, `StdDev`, `StdErr`, `BootstrapCi`).
    #[must_use]
    pub const fn error(mut self, error: BarError) -> Self {
        self.error = error;
        self
    }

    /// Enables or disables side-by-side dodging for multiple hue series (default `true`).
    #[must_use]
    pub const fn dodge(mut self, dodge: bool) -> Self {
        self.dodge = dodge;
        self
    }

    /// Sets total category slot width (default `0.72`).
    #[must_use]
    pub const fn bar_width(mut self, width: f64) -> Self {
        self.bar_width = width;
        self
    }

    /// Sets vertical or horizontal orientation.
    #[must_use]
    pub const fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Aggregates observations and adds bars + CI error whiskers to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let k = self.series.len().max(1);
        let sub_w = if self.dodge && k > 1 {
            self.bar_width / k as f64
        } else {
            self.bar_width
        };

        let needs_err = !matches!(self.error, BarError::None);

        for (si, s) in self.series.into_iter().enumerate() {
            let offset = if self.dodge && k > 1 {
                (si as f64 - 0.5 * (k as f64 - 1.0)) * sub_w
            } else {
                0.0
            };

            let mut bars = Vec::with_capacity(s.groups.len());
            let mut bounds = PlotBounds::NOTHING;
            let bar_w = sub_w * 0.9;
            let half_bw = 0.5 * bar_w;
            let mut ex = Vec::new();
            let mut ey = Vec::new();
            let mut elo = Vec::new();
            let mut ehi = Vec::new();

            for (pos, vals) in s.groups {
                let Some(stat) = compute_category_stat(&vals, self.estimator, self.error) else {
                    continue;
                };
                let arg = pos + offset;
                bars.push((arg, stat.estimate));
                let y0 = stat.estimate.min(0.0);
                let y1 = stat.estimate.max(0.0);
                match self.orientation {
                    Orientation::Vertical => {
                        bounds.extend_with(&PlotPoint::new(arg - half_bw, y0));
                        bounds.extend_with(&PlotPoint::new(arg + half_bw, y1));
                    }
                    Orientation::Horizontal => {
                        bounds.extend_with(&PlotPoint::new(y0, arg - half_bw));
                        bounds.extend_with(&PlotPoint::new(y1, arg + half_bw));
                    }
                }

                if needs_err && (stat.err_low > 0.0 || stat.err_high > 0.0) {
                    match self.orientation {
                        Orientation::Vertical => {
                            ex.push(arg);
                            ey.push(stat.estimate);
                        }
                        Orientation::Horizontal => {
                            ex.push(stat.estimate);
                            ey.push(arg);
                        }
                    }
                    elo.push(stat.err_low);
                    ehi.push(stat.err_high);
                }
            }

            plot_ui.add(BatchedBars {
                base: PlotItemBase::new(s.name.clone()),
                id: ItemId::new(("bar_ext_series", &s.name, si)),
                highlight: false,
                bars,
                half_width: half_bw,
                orientation: self.orientation,
                fill: s.color.linear_multiply(self.fill_alpha),
                stroke_color: s.color,
                bounds,
            });
            if !ex.is_empty() {
                let mut err = ErrorBars::new(
                    format!("{} (CI)", s.name),
                    SeriesBuffer::from_vecs(ex, ey),
                )
                .style(ErrorBarStyle::Whisker)
                .cap_width(self.cap_width_px)
                .color(Color32::from_gray(40))
                .id(("bar_ext_ci", &s.name, si));
                err = match self.orientation {
                    Orientation::Vertical => err.y_err_asym(Arc::from(elo), Arc::from(ehi)),
                    Orientation::Horizontal => err.x_err_asym(Arc::from(elo), Arc::from(ehi)),
                };
                plot_ui.add(err);
            }
        }
    }
}

struct BatchedBars {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    bars: Vec<(f64, f64)>,
    half_width: f64,
    orientation: Orientation,
    fill: Color32,
    stroke_color: Color32,
    bounds: PlotBounds,
}

impl PlotItem for BatchedBars {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.bars.is_empty() {
            return;
        }
        let clip = ui.clip_rect().expand(4.0);
        let mut fill_mesh = Mesh::default();
        fill_mesh.reserve_vertices(self.bars.len() * 4);
        fill_mesh.reserve_triangles(self.bars.len() * 2);
        let draw_border = self.stroke_color != Color32::TRANSPARENT;
        let lw = if self.highlight { 1.8_f32 } else { 1.0_f32 };
        let mut stroke_mesh = if draw_border {
            let mut m = Mesh::default();
            m.reserve_vertices(self.bars.len() * 8);
            m.reserve_triangles(self.bars.len() * 8);
            Some(m)
        } else {
            None
        };

        for &(arg, val) in &self.bars {
            let v0 = val.min(0.0);
            let v1 = val.max(0.0);
            let (p0, p1) = match self.orientation {
                Orientation::Vertical => (
                    PlotPoint::new(arg - self.half_width, v0),
                    PlotPoint::new(arg + self.half_width, v1),
                ),
                Orientation::Horizontal => (
                    PlotPoint::new(v0, arg - self.half_width),
                    PlotPoint::new(v1, arg + self.half_width),
                ),
            };
            let rect = transform.rect_from_values(&p0, &p1);
            if !rect.is_positive() && rect.width() < 0.1 && rect.height() < 0.1 {
                continue;
            }
            if !clip.intersects(rect) {
                continue;
            }
            let r = Rect::from_min_max(
                rect.min,
                pos2(
                    rect.max.x.max(rect.min.x + 0.5),
                    rect.max.y.max(rect.min.y + 0.5),
                ),
            );
            let base = fill_mesh.vertices.len() as u32;
            fill_mesh.colored_vertex(r.left_top(), self.fill);
            fill_mesh.colored_vertex(r.right_top(), self.fill);
            fill_mesh.colored_vertex(r.right_bottom(), self.fill);
            fill_mesh.colored_vertex(r.left_bottom(), self.fill);
            fill_mesh.add_triangle(base, base + 1, base + 2);
            fill_mesh.add_triangle(base, base + 2, base + 3);

            if let Some(sm) = stroke_mesh.as_mut()
                && r.width() >= 3.0
                && r.height() >= 3.0
            {
                let h = 0.5 * lw;
                let outer = r.expand(h);
                let inner = r.shrink(h);
                if inner.is_positive() {
                    let b = sm.vertices.len() as u32;
                    sm.colored_vertex(outer.left_top(), self.stroke_color);
                    sm.colored_vertex(outer.right_top(), self.stroke_color);
                    sm.colored_vertex(outer.right_bottom(), self.stroke_color);
                    sm.colored_vertex(outer.left_bottom(), self.stroke_color);
                    sm.colored_vertex(inner.left_top(), self.stroke_color);
                    sm.colored_vertex(inner.right_top(), self.stroke_color);
                    sm.colored_vertex(inner.right_bottom(), self.stroke_color);
                    sm.colored_vertex(inner.left_bottom(), self.stroke_color);
                    // 4 border quads around inner rect
                    sm.add_triangle(b, b + 1, b + 5);
                    sm.add_triangle(b, b + 5, b + 4);
                    sm.add_triangle(b + 1, b + 2, b + 6);
                    sm.add_triangle(b + 1, b + 6, b + 5);
                    sm.add_triangle(b + 2, b + 3, b + 7);
                    sm.add_triangle(b + 2, b + 7, b + 6);
                    sm.add_triangle(b + 3, b, b + 4);
                    sm.add_triangle(b + 3, b + 4, b + 7);
                }
            }
        }

        if !fill_mesh.vertices.is_empty() {
            shapes.push(Shape::Mesh(Arc::new(fill_mesh)));
        }
        if let Some(sm) = stroke_mesh
            && !sm.vertices.is_empty()
        {
            shapes.push(Shape::Mesh(Arc::new(sm)));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.stroke_color
    }
    fn highlight(&mut self) {
        self.highlight = true;
    }
    fn highlighted(&self) -> bool {
        self.highlight
    }
    fn id(&self) -> ItemId {
        self.id
    }
    fn allow_hover(&self) -> bool {
        false
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.bounds
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

impl Default for BarChartExt {
    fn default() -> Self {
        Self::new()
    }
}

/// Side of a violin lobe (`Both`, `Left`, or `Right` for split/raincloud layouts).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ViolinSide {
    /// Symmetric two-sided violin (default).
    #[default]
    Both,
    /// Left/lower half-violin only.
    Left,
    /// Right/upper half-violin only.
    Right,
}

/// Width normalization mode across multiple violins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ViolinScale {
    /// All violins have the same area (default).
    #[default]
    Area,
    /// Violin width scales with sample count.
    Count,
    /// All violins share the exact same peak half-width.
    Width,
}

/// Interior overlay inside [`ViolinPlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ViolinInner {
    /// Miniature box and whiskers inside the violin (default).
    #[default]
    Box,
    /// Dashed quartile and median lines spanning the violin width.
    Quartiles,
    /// No interior overlay.
    None,
}

#[derive(Clone)]
struct ViolinEntry {
    pos: f64,
    grid: Vec<f64>,
    density: Vec<f64>,
    summary: BoxSummary,
    side: ViolinSide,
    color: Color32,
}

/// Violin and split-violin distribution plot (`sns.violinplot`, `Makie.violin`, `geom_violin`).
///
/// Renders each violin lobe as a quad-strip [`Mesh`] directly along the FFT-KDE grid so
/// bimodal and hourglass silhouettes never suffer concave polygon artifacts.
#[derive(Clone)]
pub struct ViolinPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    raw: Vec<(f64, Arc<[f64]>, ViolinSide, Color32)>,
    scale: ViolinScale,
    inner: ViolinInner,
    max_width: f64,
    bw_adjust: f64,
    fill_alpha: f32,
    orientation: Orientation,
    /// Lazily computed KDE lobes, shared by clones so a retained item computes once.
    computed: Arc<OnceLock<ViolinComputed>>,
}

struct ViolinComputed {
    entries: Vec<ViolinEntry>,
    bounds: PlotBounds,
}

impl ViolinPlot {
    /// Creates an empty [`ViolinPlot`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            raw: Vec::new(),
            scale: ViolinScale::Area,
            inner: ViolinInner::Box,
            max_width: 0.4,
            bw_adjust: 1.0,
            fill_alpha: 0.45,
            orientation: Orientation::Vertical,
            computed: Arc::new(OnceLock::new()),
        }
    }

    /// Adds a standard symmetric violin at `pos`.
    #[must_use]
    pub fn group(mut self, pos: f64, values: Arc<[f64]>, color: Color32) -> Self {
        self.raw.push((pos, values, ViolinSide::Both, color));
        self.rebuild();
        self
    }

    /// Adds a split pair (`left_values`, `right_values`) sharing category position `pos`.
    #[must_use]
    pub fn split_group(
        mut self,
        pos: f64,
        left_values: Arc<[f64]>,
        left_color: Color32,
        right_values: Arc<[f64]>,
        right_color: Color32,
    ) -> Self {
        self.raw.push((pos, left_values, ViolinSide::Left, left_color));
        self.raw.push((pos, right_values, ViolinSide::Right, right_color));
        self.rebuild();
        self
    }

    /// Sets [`ViolinScale`] (`Area`, `Count`, `Width`).
    #[must_use]
    pub fn scale(mut self, scale: ViolinScale) -> Self {
        self.scale = scale;
        self.rebuild();
        self
    }

    /// Sets [`ViolinInner`] (`Box`, `Quartiles`, `None`).
    #[must_use]
    pub const fn inner(mut self, inner: ViolinInner) -> Self {
        self.inner = inner;
        self
    }

    /// Sets maximum half-width of a violin lobe in axis coordinates (default `0.4`).
    #[must_use]
    pub fn max_width(mut self, half_width: f64) -> Self {
        self.max_width = half_width.max(0.05);
        self.rebuild();
        self
    }

    /// Sets vertical or horizontal orientation.
    #[must_use]
    pub fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self.rebuild();
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Invalidates the computed lobes; they are recomputed on first use, so adding N groups costs O(N).
    fn rebuild(&mut self) {
        self.computed = Arc::new(OnceLock::new());
    }

    fn state(&self) -> &ViolinComputed {
        self.computed.get_or_init(|| self.compute())
    }

    fn compute(&self) -> ViolinComputed {
        let mut entries = Vec::new();
        let mut temp = Vec::new();
        let mut global_max_peak = 0.0_f64;
        let mut global_max_n = 1.0_f64;

        for (pos, vals, side, color) in &self.raw {
            let Some(summary) = compute_box_summary(vals, 1.5) else {
                continue;
            };
            let kde = compute_kde_1d(
                vals,
                None,
                KdeKernel::Gaussian,
                BandwidthRule::Silverman,
                self.bw_adjust,
                2.5,
                None,
                false,
                128,
            );
            if kde.x.len() < 2 {
                continue;
            }
            let peak = kde.density.iter().copied().fold(0.0_f64, f64::max);
            global_max_peak = global_max_peak.max(peak);
            global_max_n = global_max_n.max(summary.n as f64);
            temp.push((*pos, kde, summary, *side, *color, peak));
        }

        let mut b = PlotBounds::NOTHING;
        for (pos, kde, summary, side, color, local_peak) in temp {
            let factor = match self.scale {
                ViolinScale::Area => {
                    if global_max_peak > 0.0 {
                        self.max_width / global_max_peak
                    } else {
                        1.0
                    }
                }
                ViolinScale::Width => {
                    if local_peak > 0.0 {
                        self.max_width / local_peak
                    } else {
                        1.0
                    }
                }
                ViolinScale::Count => {
                    if global_max_peak > 0.0 {
                        (self.max_width / global_max_peak) * (summary.n as f64 / global_max_n)
                    } else {
                        1.0
                    }
                }
            };
            let density: Vec<f64> = kde.density.iter().map(|&d| d * factor).collect();
            for (&g, &w) in kde.x.iter().zip(&density) {
                let (w_lo, w_hi) = match side {
                    ViolinSide::Both => (-w, w),
                    ViolinSide::Left => (-w, 0.0),
                    ViolinSide::Right => (0.0, w),
                };
                match self.orientation {
                    Orientation::Vertical => {
                        b.extend_with(&PlotPoint::new(pos + w_lo, g));
                        b.extend_with(&PlotPoint::new(pos + w_hi, g));
                    }
                    Orientation::Horizontal => {
                        b.extend_with(&PlotPoint::new(g, pos + w_lo));
                        b.extend_with(&PlotPoint::new(g, pos + w_hi));
                    }
                }
            }
            entries.push(ViolinEntry {
                pos,
                grid: kde.x,
                density,
                summary,
                side,
                color,
            });
        }
        ViolinComputed { entries, bounds: b }
    }

    fn to_pt(&self, arg: f64, val: f64) -> PlotPoint {
        match self.orientation {
            Orientation::Vertical => PlotPoint::new(arg, val),
            Orientation::Horizontal => PlotPoint::new(val, arg),
        }
    }
}

impl PlotItem for ViolinPlot {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let lw = if self.highlight { 2.0 } else { 1.4 };

        for e in &self.state().entries {
            let n = e.grid.len();
            if n < 2 {
                continue;
            }
            let fill = e.color.linear_multiply(self.fill_alpha);
            let stroke = Stroke::new(lw, e.color);
            let mut mesh = Mesh::default();
            mesh.reserve_vertices(n * 2);
            mesh.reserve_triangles((n - 1) * 2);

            let mut left_line = Vec::with_capacity(n);
            let mut right_line = Vec::with_capacity(n);

            for i in 0..n {
                let w = e.density[i];
                let (a_lo, a_hi) = match e.side {
                    ViolinSide::Both => (e.pos - w, e.pos + w),
                    ViolinSide::Left => (e.pos - w, e.pos),
                    ViolinSide::Right => (e.pos, e.pos + w),
                };
                let p_lo = transform.position_from_point(&self.to_pt(a_lo, e.grid[i]));
                let p_hi = transform.position_from_point(&self.to_pt(a_hi, e.grid[i]));
                mesh.colored_vertex(p_lo, fill);
                mesh.colored_vertex(p_hi, fill);
                left_line.push(p_lo);
                right_line.push(p_hi);
            }
            for i in 0..(n - 1) as u32 {
                let v = i * 2;
                mesh.add_triangle(v, v + 1, v + 2);
                mesh.add_triangle(v + 1, v + 3, v + 2);
            }
            shapes.push(Shape::Mesh(Arc::new(mesh)));

            let mut outline = left_line;
            outline.extend(right_line.into_iter().rev());
            shapes.push(Shape::closed_line(outline, stroke));

            match self.inner {
                ViolinInner::Box => {
                    let s = &e.summary;
                    let w_pos = transform.position_from_point(&self.to_pt(e.pos, s.lower_whisker));
                    let w_top = transform.position_from_point(&self.to_pt(e.pos, s.upper_whisker));
                    shapes.push(Shape::line_segment([w_pos, w_top], Stroke::new(1.5, Color32::from_gray(45))));

                    let bw = self.max_width * 0.14;
                    let rect = transform.rect_from_values(
                        &self.to_pt(e.pos - bw, s.q1),
                        &self.to_pt(e.pos + bw, s.q3),
                    );
                    shapes.push(Shape::rect_filled(rect, 0.0, Color32::from_gray(45)));
                    let med = transform.position_from_point(&self.to_pt(e.pos, s.median));
                    shapes.push(Shape::circle_filled(med, 3.0, Color32::WHITE));
                }
                ViolinInner::Quartiles => {
                    let s = &e.summary;
                    let hw = self.max_width * 0.35;
                    for &q in &[s.q1, s.median, s.q3] {
                        let p0 = transform.position_from_point(&self.to_pt(e.pos - hw, q));
                        let p1 = transform.position_from_point(&self.to_pt(e.pos + hw, q));
                        shapes.push(Shape::line_segment([p0, p1], Stroke::new(1.4, e.color)));
                    }
                }
                ViolinInner::None => {}
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.state().entries.first().map_or(PALETTE_MATLAB[0], |v| v.color)
    }
    fn highlight(&mut self) {
        self.highlight = true;
    }
    fn highlighted(&self) -> bool {
        self.highlight
    }
    fn id(&self) -> ItemId {
        self.id
    }
    fn allow_hover(&self) -> bool {
        false
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.state().bounds
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Raincloud plot combining a half-violin cloud, miniature boxplot umbrella, and jittered rain
/// (`Makie.rainclouds`, `ggdist`).
pub struct RaincloudPlot {
    name: String,
    groups: Vec<(f64, Arc<[f64]>, Color32)>,
    orientation: Orientation,
    point_radius: f32,
}

impl RaincloudPlot {
    /// Creates an empty [`RaincloudPlot`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            groups: Vec::new(),
            orientation: Orientation::Vertical,
            point_radius: 2.2,
        }
    }

    /// Adds a category group `(pos, values, color)`.
    #[must_use]
    pub fn group(mut self, pos: f64, values: Arc<[f64]>, color: Color32) -> Self {
        self.groups.push((pos, values, color));
        self
    }

    /// Sets vertical or horizontal orientation.
    #[must_use]
    pub const fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Emits half-violin, box, and deterministic jittered points into `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        if self.groups.is_empty() {
            return;
        }
        let mut violin = ViolinPlot::new(format!("{} (cloud)", self.name))
            .inner(ViolinInner::None)
            .max_width(0.38)
            .orientation(self.orientation)
            .id(("raincloud_violin", &self.name));
        let mut boxes = BoxPlotExt::new(format!("{} (box)", self.name))
            .box_width(0.10)
            .show_fliers(false)
            .orientation(self.orientation)
            .id(("raincloud_box", &self.name));

        let mut rx = Vec::new();
        let mut ry = Vec::new();
        let mut rcolors = Vec::new();

        for (gi, (pos, vals, color)) in self.groups.into_iter().enumerate() {
            violin.raw.push((pos + 0.04, Arc::clone(&vals), ViolinSide::Right, color));
            boxes.groups.push((pos - 0.05, Arc::clone(&vals), color));

            // Deterministic xorshift jitter in [pos - 0.34, pos - 0.14].
            let mut rng = 0x517C_C1B7_2722_0A95_u64 ^ (gi as u64 + 1);
            for &v in vals.iter() {
                if !v.is_finite() {
                    continue;
                }
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                let u = ((rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1_u64 << 53) as f64);
                let jitter = pos - 0.34 + 0.20 * u;
                match self.orientation {
                    Orientation::Vertical => {
                        rx.push(jitter);
                        ry.push(v);
                    }
                    Orientation::Horizontal => {
                        rx.push(v);
                        ry.push(jitter);
                    }
                }
                rcolors.push(color.linear_multiply(0.75));
            }
        }
        violin.rebuild();
        boxes.rebuild();

        plot_ui.add(violin);
        plot_ui.add(boxes);
        plot_ui.add(
            PointsExt::from_vecs(format!("{} (rain)", self.name), rx, ry)
                .colors(Arc::from(rcolors))
                .radius(self.point_radius)
                .decimate(false)
                .id(("raincloud_rain", &self.name)),
        );
    }
}

struct BoxenEntry {
    pos: f64,
    summary: BoxenSummary,
    color: Color32,
}

/// Letter-value plot (`sns.boxenplot`) showing nested dyadic quantiles without heavy outlier clutter.
pub struct BoxenPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    groups: Vec<(f64, Arc<[f64]>, Color32)>,
    depth_rule: BoxenDepthRule,
    max_width: f64,
    show_fliers: bool,
    orientation: Orientation,
    computed: Vec<BoxenEntry>,
    bounds: PlotBounds,
}

impl BoxenPlot {
    /// Creates an empty [`BoxenPlot`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            groups: Vec::new(),
            depth_rule: BoxenDepthRule::Trustworthy,
            max_width: 0.65,
            show_fliers: true,
            orientation: Orientation::Vertical,
            computed: Vec::new(),
            bounds: PlotBounds::NOTHING,
        }
    }

    /// Adds a category group `(pos, values, color)`.
    #[must_use]
    pub fn group(mut self, pos: f64, values: Arc<[f64]>, color: Color32) -> Self {
        self.groups.push((pos, values, color));
        self.rebuild();
        self
    }

    /// Sets [`BoxenDepthRule`].
    #[must_use]
    pub fn depth_rule(mut self, rule: BoxenDepthRule) -> Self {
        self.depth_rule = rule;
        self.rebuild();
        self
    }

    /// Sets outermost box width (default `0.65`).
    #[must_use]
    pub fn max_width(mut self, width: f64) -> Self {
        self.max_width = width.max(0.05);
        self.rebuild();
        self
    }

    /// Sets vertical or horizontal orientation.
    #[must_use]
    pub fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self.rebuild();
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    fn rebuild(&mut self) {
        self.computed.clear();
        let mut b = PlotBounds::NOTHING;
        let hw = 0.5 * self.max_width;
        for (pos, vals, color) in &self.groups {
            let Some(summary) = compute_boxen(vals, self.depth_rule) else {
                continue;
            };
            let min_v = summary.fliers.iter().copied().fold(
                summary.levels.last().map_or(summary.median, |l| l.low),
                f64::min,
            );
            let max_v = summary.fliers.iter().copied().fold(
                summary.levels.last().map_or(summary.median, |l| l.high),
                f64::max,
            );
            match self.orientation {
                Orientation::Vertical => {
                    b.extend_with(&PlotPoint::new(pos - hw, min_v));
                    b.extend_with(&PlotPoint::new(pos + hw, max_v));
                }
                Orientation::Horizontal => {
                    b.extend_with(&PlotPoint::new(min_v, pos - hw));
                    b.extend_with(&PlotPoint::new(max_v, pos + hw));
                }
            }
            self.computed.push(BoxenEntry {
                pos: *pos,
                summary,
                color: *color,
            });
        }
        self.bounds = b;
    }

    fn to_pt(&self, arg: f64, val: f64) -> PlotPoint {
        match self.orientation {
            Orientation::Vertical => PlotPoint::new(arg, val),
            Orientation::Horizontal => PlotPoint::new(val, arg),
        }
    }
}

impl PlotItem for BoxenPlot {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        for e in &self.computed {
            let k = e.summary.levels.len().max(1);
            // Draw widest/deepest levels first? Actually innermost (d=0) is widest in Seaborn boxen!
            for lvl in &e.summary.levels {
                let w = self.max_width * 0.5_f64.powf(lvl.depth as f64 * 0.45);
                let hw = 0.5 * w;
                let alpha = 0.85 - (lvl.depth as f32 / k as f32) * 0.5;
                let fill = e.color.linear_multiply(alpha.clamp(0.2, 0.9));
                let rect = transform.rect_from_values(
                    &self.to_pt(e.pos - hw, lvl.low),
                    &self.to_pt(e.pos + hw, lvl.high),
                );
                shapes.push(Shape::rect_filled(rect, 0.0, fill));
                shapes.push(Shape::rect_stroke(
                    rect,
                    0.0,
                    Stroke::new(0.8, Color32::from_black_alpha(90)),
                    egui::StrokeKind::Middle,
                ));
            }
            let med_hw = 0.5 * self.max_width;
            let m0 = transform.position_from_point(&self.to_pt(e.pos - med_hw, e.summary.median));
            let m1 = transform.position_from_point(&self.to_pt(e.pos + med_hw, e.summary.median));
            shapes.push(Shape::line_segment([m0, m1], Stroke::new(2.0, Color32::WHITE)));

            if self.show_fliers {
                for &f in &e.summary.fliers {
                    let fp = transform.position_from_point(&self.to_pt(e.pos, f));
                    shapes.push(Shape::circle_filled(fp, 2.0, e.color));
                }
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.computed.first().map_or(PALETTE_MATLAB[0], |v| v.color)
    }
    fn highlight(&mut self) {
        self.highlight = true;
    }
    fn highlighted(&self) -> bool {
        self.highlight
    }
    fn id(&self) -> ItemId {
        self.id
    }
    fn allow_hover(&self) -> bool {
        false
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.bounds
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Computes non-overlapping categorical axis offsets (in data units) for a beeswarm plot
/// via a sorted sweep-line collision resolver in screen-pixel space.
#[must_use]
pub fn compute_swarm_offsets(
    values: &[f64],
    point_radius_px: f32,
    dpos_dval_val_axis: f64,
    dpos_dval_cat_axis: f64,
    max_half_width: f64,
) -> Vec<f64> {
    let n = values.len();
    let mut offsets = vec![0.0_f64; n];
    if n == 0 || !dpos_dval_val_axis.is_finite() || !dpos_dval_cat_axis.is_finite() {
        return offsets;
    }
    let scale_val = dpos_dval_val_axis.abs().max(1e-9);
    let scale_cat = dpos_dval_cat_axis.abs().max(1e-9);
    let d_px = (2.0 * point_radius_px as f64).max(1.0);
    let d_sq = d_px * d_px;

    let mut order: Vec<usize> = (0..n).filter(|&i| values[i].is_finite()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

    // Placed points as (val_px, cat_px).
    let mut placed: Vec<(f64, f64)> = Vec::with_capacity(order.len());
    let mut sign_toggle = 1.0_f64;

    for &idx in &order {
        let vy_px = values[idx] * scale_val;
        // Gather nearby placed points within |dy| < d_px.
        let mut candidates_x = vec![0.0_f64];
        for &(py, px) in placed.iter().rev() {
            if (vy_px - py).abs() >= d_px {
                break;
            }
            let dy = vy_px - py;
            let dx = (d_sq - dy * dy).max(0.0).sqrt() + 0.25;
            candidates_x.push(px - dx);
            candidates_x.push(px + dx);
        }

        // Prefer smallest |x| alternating sides symmetrically.
        candidates_x.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        let mut chosen_px = 0.0_f64;
        for &cand in &candidates_x {
            let cand_signed = if cand == 0.0 { 0.0 } else { cand };
            let overlaps = placed.iter().rev().take_while(|&&(py, _)| (vy_px - py).abs() < d_px).any(|&(py, px)| {
                let dx = cand_signed - px;
                let dy = vy_px - py;
                dx * dx + dy * dy < d_sq - 1e-4
            });
            if !overlaps {
                chosen_px = cand_signed;
                break;
            }
        }
        if chosen_px == 0.0 && candidates_x.len() > 1 {
            sign_toggle = -sign_toggle;
        }
        placed.push((vy_px, chosen_px));
        let data_off = (chosen_px / scale_cat).clamp(-max_half_width, max_half_width);
        offsets[idx] = data_off;
    }

    offsets
}

#[derive(Clone)]
struct CachedSwarm {
    aspect_bucket: i64,
    offsets: Vec<Vec<f64>>,
}

/// Non-overlapping categorical scatter plot (`sns.swarmplot`, `ggbeeswarm`).
pub struct SwarmPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    groups: Vec<(f64, Arc<[f64]>, Color32)>,
    point_radius: f32,
    max_half_width: f64,
    max_swarm_points: usize,
    orientation: Orientation,
    bounds: PlotBounds,
}

impl SwarmPlot {
    /// Creates an empty [`SwarmPlot`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            groups: Vec::new(),
            point_radius: 3.0,
            max_half_width: 0.4,
            max_swarm_points: 3_000,
            orientation: Orientation::Vertical,
            bounds: PlotBounds::NOTHING,
        }
    }

    /// Adds a category group `(pos, values, color)`.
    #[must_use]
    pub fn group(mut self, pos: f64, values: Arc<[f64]>, color: Color32) -> Self {
        self.groups.push((pos, values, color));
        self.recompute_bounds();
        self
    }

    /// Sets marker radius in screen pixels (default `3.0`).
    #[must_use]
    pub const fn point_radius(mut self, radius: f32) -> Self {
        self.point_radius = radius.max(1.0);
        self
    }

    /// Sets maximum horizontal swarm spread half-width in category axis units (default `0.4`).
    #[must_use]
    pub fn max_half_width(mut self, half_width: f64) -> Self {
        self.max_half_width = half_width.max(0.05);
        self.recompute_bounds();
        self
    }

    /// Sets vertical or horizontal orientation.
    #[must_use]
    pub fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self.recompute_bounds();
        self
    }

    /// Sets an explicit [`ItemId`].
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    fn recompute_bounds(&mut self) {
        let mut b = PlotBounds::NOTHING;
        for (pos, vals, _) in &self.groups {
            for &v in vals.iter() {
                if v.is_finite() {
                    match self.orientation {
                        Orientation::Vertical => {
                            b.extend_with(&PlotPoint::new(*pos - self.max_half_width, v));
                            b.extend_with(&PlotPoint::new(*pos + self.max_half_width, v));
                        }
                        Orientation::Horizontal => {
                            b.extend_with(&PlotPoint::new(v, *pos - self.max_half_width));
                            b.extend_with(&PlotPoint::new(v, *pos + self.max_half_width));
                        }
                    }
                }
            }
        }
        self.bounds = b;
    }
}

impl PlotItem for SwarmPlot {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let dp = transform.dpos_dvalue();
        let (scale_cat, scale_val) = match self.orientation {
            Orientation::Vertical => (dp[0].abs(), dp[1].abs()),
            Orientation::Horizontal => (dp[1].abs(), dp[0].abs()),
        };
        let ratio = (scale_val / scale_cat.max(1e-9)).max(1e-9);
        // Quantize to ~5% aspect buckets so panning never recomputes swarm offsets.
        let aspect_bucket = (ratio.ln() / 0.05).round() as i64;
        let ctx_id = Id::unique(("egui_plot_ext_swarm", self.id.value(), self.groups.len()));

        let offsets: Vec<Vec<f64>> = if let Some(cached) = ui.ctx().data_mut(|d| d.get_temp::<CachedSwarm>(ctx_id))
            && cached.aspect_bucket == aspect_bucket
        {
            cached.offsets
        } else {
            let computed: Vec<Vec<f64>> = self
                .groups
                .iter()
                .map(|(_, vals, _)| {
                    if vals.len() <= self.max_swarm_points {
                        compute_swarm_offsets(
                            vals,
                            self.point_radius,
                            scale_val,
                            scale_cat,
                            self.max_half_width,
                        )
                    } else {
                        vec![0.0; vals.len()]
                    }
                })
                .collect();
            ui.ctx().data_mut(|d| {
                d.insert_temp(
                    ctx_id,
                    CachedSwarm {
                        aspect_bucket,
                        offsets: computed.clone(),
                    },
                );
            });
            computed
        };

        let clip = ui.clip_rect().expand(self.point_radius + 4.0);
        for ((pos, vals, color), offs) in self.groups.iter().zip(offsets.iter()) {
            for (&v, &off) in vals.iter().zip(offs.iter()) {
                if !v.is_finite() {
                    continue;
                }
                let pt = match self.orientation {
                    Orientation::Vertical => PlotPoint::new(*pos + off, v),
                    Orientation::Horizontal => PlotPoint::new(v, *pos + off),
                };
                let sp = transform.position_from_point(&pt);
                if clip.contains(sp) {
                    shapes.push(Shape::circle_filled(sp, self.point_radius, *color));
                }
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.groups.first().map_or(PALETTE_MATLAB[0], |g| g.2)
    }
    fn highlight(&mut self) {
        self.highlight = true;
    }
    fn highlighted(&self) -> bool {
        self.highlight
    }
    fn id(&self) -> ItemId {
        self.id
    }
    fn allow_hover(&self) -> bool {
        false
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.bounds
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Point estimates and CI whiskers connected across categories (`sns.pointplot`).
pub struct PointPlot {
    series: Vec<BarSeriesInput>,
    estimator: BarEstimator,
    error: BarError,
    dodge: f64,
    cap_width_px: f32,
}

impl PointPlot {
    /// Creates an empty [`PointPlot`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            series: Vec::new(),
            estimator: BarEstimator::Mean,
            error: BarError::StdErr,
            dodge: 0.08,
            cap_width_px: 6.0,
        }
    }

    /// Adds a hue series of `(category_pos, raw_observations)` pairs.
    #[must_use]
    pub fn series(
        mut self,
        name: impl Into<String>,
        color: Color32,
        groups: Vec<(f64, Arc<[f64]>)>,
    ) -> Self {
        self.series.push(BarSeriesInput {
            name: name.into(),
            color,
            groups,
        });
        self
    }

    /// Sets [`BarEstimator`].
    #[must_use]
    pub const fn estimator(mut self, estimator: BarEstimator) -> Self {
        self.estimator = estimator;
        self
    }

    /// Sets [`BarError`].
    #[must_use]
    pub const fn error(mut self, error: BarError) -> Self {
        self.error = error;
        self
    }

    /// Sets horizontal dodge step between hue levels (default `0.08`).
    #[must_use]
    pub const fn dodge(mut self, dodge: f64) -> Self {
        self.dodge = dodge;
        self
    }

    /// Computes estimates and adds connected markers + CI error bars to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let k = self.series.len().max(1);
        for (si, s) in self.series.into_iter().enumerate() {
            let offset = if k > 1 {
                (si as f64 - 0.5 * (k as f64 - 1.0)) * self.dodge
            } else {
                0.0
            };
            let mut xs = Vec::with_capacity(s.groups.len());
            let mut ys = Vec::with_capacity(s.groups.len());
            let mut elo = Vec::with_capacity(s.groups.len());
            let mut ehi = Vec::with_capacity(s.groups.len());
            for (pos, vals) in s.groups {
                if let Some(stat) = compute_category_stat(&vals, self.estimator, self.error) {
                    xs.push(pos + offset);
                    ys.push(stat.estimate);
                    elo.push(stat.err_low);
                    ehi.push(stat.err_high);
                }
            }
            let buf = SeriesBuffer::from_vecs(xs, ys);
            plot_ui.add(
                LineExt::new(s.name.clone(), buf.clone())
                    .color(s.color)
                    .width(1.75)
                    .id(("pointplot_line", &s.name, si)),
            );
            plot_ui.add(
                PointsExt::new(format!("{} (pts)", s.name), buf.clone())
                    .color(s.color)
                    .radius(4.0)
                    .id(("pointplot_pts", &s.name, si)),
            );
            if !matches!(self.error, BarError::None) {
                plot_ui.add(
                    ErrorBars::new(format!("{} (CI)", s.name), buf)
                        .y_err_asym(Arc::from(elo), Arc::from(ehi))
                        .cap_width(self.cap_width_px)
                        .color(s.color)
                        .id(("pointplot_err", &s.name, si)),
                );
            }
        }
    }
}

impl Default for PointPlot {
    fn default() -> Self {
        Self::new()
    }
}
