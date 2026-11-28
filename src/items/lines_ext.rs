use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Mesh, Pos2, Rect, Shape, Stroke, Ui, pos2};
use egui_plot::{
    ItemId, LineStyle, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform,
    PlotUi,
};

use crate::data::{DIRECT_POINTS, SeriesBuffer, decimate_step};
use crate::items::{FilledAreaExt, LineExt};

const DEFAULT_COLOR: Color32 = Color32::from_rgb(0, 114, 189);

/// Step transition placement for [`StepLine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum StepWhere {
    /// Step occurs vertically at the start of each interval (`x[i], y[i+1]`).
    Pre,
    /// Step stays constant until the next X sample, then jumps (`x[i+1], y[i]`, default).
    #[default]
    Post,
    /// Step jumps halfway between consecutive X samples.
    Mid,
}

/// Staircase / step plot built on [`SeriesBuffer`] with NaN-gap splitting and optional fill.
pub struct StepLine {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    series: SeriesBuffer,
    step_where: StepWhere,
    stroke: Stroke,
    style: LineStyle,
    fill_to: Option<f64>,
    fill_alpha: f32,
}

impl StepLine {
    /// Creates a new [`StepLine`] from a [`SeriesBuffer`].
    #[must_use]
    pub fn new(name: impl Into<String>, series: SeriesBuffer) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            series,
            step_where: StepWhere::Post,
            stroke: Stroke::new(1.5, DEFAULT_COLOR),
            style: LineStyle::Solid,
            fill_to: None,
            fill_alpha: 0.15,
        }
    }

    /// Sets step placement (`Pre`, `Post`, `Mid`).
    #[inline]
    #[must_use]
    pub const fn step_where(mut self, step_where: StepWhere) -> Self {
        self.step_where = step_where;
        self
    }

    /// Sets the stroke color.
    #[inline]
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.stroke.color = color.into();
        self
    }

    /// Sets the stroke width.
    #[inline]
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.stroke.width = width;
        self
    }

    /// Sets the [`LineStyle`].
    #[inline]
    #[must_use]
    pub const fn style(mut self, style: LineStyle) -> Self {
        self.style = style;
        self
    }

    /// Fills the area between the step curve and horizontal reference `y_ref`.
    #[inline]
    #[must_use]
    pub const fn fill_to(mut self, y_ref: f64) -> Self {
        self.fill_to = Some(y_ref);
        self
    }

    /// Sets the fill alpha in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn fill_alpha(mut self, alpha: f32) -> Self {
        self.fill_alpha = alpha.clamp(0.0, 1.0);
        self
    }

    /// Sets an explicit [`ItemId`].
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    fn expand_steps(&self, view: [f64; 4], px_w: usize) -> Vec<[f64; 2]> {
        let xs = self.series.x();
        let ys = self.series.y();
        let n = self.series.len();
        if n == 0 {
            return Vec::new();
        }
        if self.step_where == StepWhere::Post && n > DIRECT_POINTS {
            return decimate_step(xs, ys, self.series.is_sorted_x(), view[0], view[1], px_w);
        }

        let (lo, hi) = if self.series.is_sorted_x() && view[0] < view[1] && n > DIRECT_POINTS {
            (
                xs.partition_point(|&v| v < view[0]).saturating_sub(1),
                (xs.partition_point(|&v| v <= view[1]) + 1).min(n),
            )
        } else {
            (0, n)
        };

        let mut out = Vec::with_capacity((hi - lo) * 2);
        for i in lo..hi {
            if !xs[i].is_finite() || !ys[i].is_finite() {
                out.push([f64::NAN, f64::NAN]);
                continue;
            }
            if i > lo && xs[i - 1].is_finite() && ys[i - 1].is_finite() {
                match self.step_where {
                    StepWhere::Post => out.push([xs[i], ys[i - 1]]),
                    StepWhere::Pre => out.push([xs[i - 1], ys[i]]),
                    StepWhere::Mid => {
                        let xm = 0.5 * (xs[i - 1] + xs[i]);
                        out.push([xm, ys[i - 1]]);
                        out.push([xm, ys[i]]);
                    }
                }
            }
            out.push([xs[i], ys[i]]);
        }
        out
    }

    fn emit_run(&self, run: Vec<Pos2>, stroke: Stroke, shapes: &mut Vec<Shape>) {
        if run.len() < 2 {
            return;
        }
        if let Some(y_ref) = self.fill_to {
            let y_base = run
                .first()
                .map(|_| y_ref)
                .unwrap_or(0.0);
            let _ = y_base;
        }
        match self.style {
            LineStyle::Solid => shapes.push(Shape::line(run, stroke)),
            LineStyle::Dotted { spacing } => {
                shapes.extend(Shape::dotted_line(&run, stroke.color, spacing, stroke.width));
            }
            LineStyle::Dashed { length } => {
                let golden = std::f32::consts::GOLDEN_RATIO - 1.0;
                shapes.extend(Shape::dashed_line(&run, stroke, length, length * golden));
            }
        }
    }
}

impl PlotItem for StepLine {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.series.is_empty() {
            return;
        }
        let b = transform.bounds();
        let frame = *transform.frame();
        let pts = self.expand_steps(
            [b.min()[0], b.max()[0], b.min()[1], b.max()[1]],
            frame.width().max(1.0) as usize,
        );
        let clip = ui.clip_rect();
        let mut stroke = self.stroke;
        if self.highlight {
            stroke.width *= 1.5;
        }
        let y_ref_px = self
            .fill_to
            .map(|y| transform.position_from_point(&PlotPoint::new(0.0, y)).y);
        let fill_color = stroke.color.linear_multiply(self.fill_alpha);

        let mut run: Vec<Pos2> = Vec::new();
        let mut prev_pos: Option<Pos2> = None;

        let flush_fill = |r: &[Pos2], shapes: &mut Vec<Shape>| {
            let Some(yr) = y_ref_px else {
                return;
            };
            if r.len() < 2 {
                return;
            }
            let mut mesh = Mesh::default();
            mesh.reserve_vertices(r.len() * 2);
            mesh.reserve_triangles((r.len() - 1) * 2);
            for &p in r {
                mesh.colored_vertex(p, fill_color);
                mesh.colored_vertex(pos2(p.x, yr), fill_color);
            }
            for i in 0..(r.len() - 1) as u32 {
                let v = i * 2;
                mesh.add_triangle(v, v + 1, v + 2);
                mesh.add_triangle(v + 1, v + 3, v + 2);
            }
            shapes.push(Shape::Mesh(Arc::new(mesh)));
        };

        for [x, y] in pts {
            if x.is_finite() && y.is_finite() {
                let pos = transform.position_from_point(&PlotPoint::new(x, y));
                if pos.is_finite() {
                    if let Some(prev) = prev_pos {
                        if clip.intersects(Rect::from_two_pos(prev, pos)) {
                            if run.is_empty() {
                                run.push(prev);
                            }
                            run.push(pos);
                        } else if !run.is_empty() {
                            flush_fill(&run, shapes);
                            self.emit_run(std::mem::take(&mut run), stroke, shapes);
                        }
                    }
                    prev_pos = Some(pos);
                    continue;
                }
            }
            prev_pos = None;
            if !run.is_empty() {
                flush_fill(&run, shapes);
                self.emit_run(std::mem::take(&mut run), stroke, shapes);
            }
        }
        if !run.is_empty() {
            flush_fill(&run, shapes);
            self.emit_run(run, stroke, shapes);
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.stroke.color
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
        self.series
            .bounds()
            .map_or(PlotBounds::NOTHING, |[x0, x1, y0, y1]| {
                PlotBounds::from_min_max([x0, y0], [x1, y1])
            })
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Stacking baseline mode for [`StackedArea`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum StackBaseline {
    /// Stack layers cumulatively starting from `y = 0.0`.
    #[default]
    Zero,
    /// Normalize each X column so stacked layers sum to `1.0` (100% stacked area).
    Normalized,
}

/// Stacked area chart builder emitting one [`FilledAreaExt`] per layer for clean legend entries.
#[derive(Clone, Debug)]
pub struct StackedArea {
    x: Arc<[f64]>,
    layers: Vec<(String, Arc<[f64]>, Color32)>,
    baseline: StackBaseline,
    stroke_width: Option<f32>,
}

impl StackedArea {
    /// Creates an empty [`StackedArea`] sharing coordinate vector `x`.
    #[must_use]
    pub fn new(x: Arc<[f64]>) -> Self {
        Self {
            x,
            layers: Vec::new(),
            baseline: StackBaseline::Zero,
            stroke_width: Some(1.0),
        }
    }

    /// Appends a stacked layer `(name, y_values, fill_color)`.
    #[must_use]
    pub fn layer(
        mut self,
        name: impl Into<String>,
        y: Arc<[f64]>,
        color: impl Into<Color32>,
    ) -> Self {
        self.layers.push((name.into(), y, color.into()));
        self
    }

    /// Sets [`StackBaseline`] (`Zero` or `Normalized`).
    #[must_use]
    pub const fn baseline(mut self, baseline: StackBaseline) -> Self {
        self.baseline = baseline;
        self
    }

    /// Sets boundary stroke width (`None` disables strokes).
    #[must_use]
    pub const fn stroke_width(mut self, width: Option<f32>) -> Self {
        self.stroke_width = width;
        self
    }

    /// Computes cumulative layer bands and returns one [`FilledAreaExt`] per layer.
    #[must_use]
    pub fn into_areas(&self) -> Vec<FilledAreaExt> {
        if self.layers.is_empty() || self.x.is_empty() {
            return Vec::new();
        }
        let n = self
            .layers
            .iter()
            .fold(self.x.len(), |acc, (_, y, _)| acc.min(y.len()));
        if n == 0 {
            return Vec::new();
        }

        let totals: Option<Vec<f64>> = match self.baseline {
            StackBaseline::Zero => None,
            StackBaseline::Normalized => {
                let mut sums = vec![0.0_f64; n];
                for (_, y, _) in &self.layers {
                    for (i, &val) in y[..n].iter().enumerate() {
                        if val.is_finite() {
                            sums[i] += val.max(0.0);
                        }
                    }
                }
                Some(sums)
            }
        };

        let mut prev = vec![0.0_f64; n];
        let mut out = Vec::with_capacity(self.layers.len());
        let x_arc: Arc<[f64]> = Arc::from(&self.x[..n]);

        for (idx, (name, y, color)) in self.layers.iter().enumerate() {
            let mut next = vec![0.0_f64; n];
            for i in 0..n {
                let v = if y[i].is_finite() { y[i] } else { 0.0 };
                let scaled = match &totals {
                    Some(sums) if sums[i] > 0.0 => v.max(0.0) / sums[i],
                    Some(_) => 0.0,
                    None => v,
                };
                next[i] = prev[i] + scaled;
            }
            let mut area = FilledAreaExt::new(
                name.clone(),
                Arc::clone(&x_arc),
                Arc::from(prev.as_slice()),
                Arc::from(next.as_slice()),
            )
            .fill_color(*color)
            .id(("stacked_area", name, idx));
            if let Some(w) = self.stroke_width {
                area = area.stroke(Stroke::new(w, color.to_opaque()));
            }
            out.push(area);
            prev = next;
        }
        out
    }

    /// Adds all stacked layers to `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        for area in self.into_areas() {
            plot_ui.add(area);
        }
    }
}

/// Central tendency estimator for [`ConfidenceLine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum Estimator {
    /// Arithmetic mean per X group.
    #[default]
    Mean,
    /// Sample median per X group.
    Median,
}

/// Interval spread method for [`ConfidenceLine`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ErrorMethod {
    /// Sample standard deviation (`center ± sd`).
    StdDev,
    /// Standard error of the mean (`center ± sd / sqrt(n)`, default).
    #[default]
    StdErr,
    /// Symmetric central percentile interval (e.g. `95.0` -> `[2.5%, 97.5%]`).
    Percentile(f64),
}

/// Line with shaded uncertainty band (counterpart to `sns.lineplot` / `StatsPlots.errorline`).
pub struct ConfidenceLine {
    name: String,
    x: Arc<[f64]>,
    center: Arc<[f64]>,
    low: Arc<[f64]>,
    high: Arc<[f64]>,
    color: Color32,
    fill_alpha: f32,
    width: f32,
}

impl ConfidenceLine {
    /// Creates a [`ConfidenceLine`] from precomputed `(x, center, low, high)` vectors.
    #[must_use]
    pub fn from_precomputed(
        name: impl Into<String>,
        x: Arc<[f64]>,
        center: Arc<[f64]>,
        low: Arc<[f64]>,
        high: Arc<[f64]>,
    ) -> Self {
        Self {
            name: name.into(),
            x,
            center,
            low,
            high,
            color: DEFAULT_COLOR,
            fill_alpha: 0.2,
            width: 1.5,
        }
    }

    /// Groups repeated `(x, y)` observations by `x` and computes `estimator ± method` once.
    #[must_use]
    pub fn from_observations(
        name: impl Into<String>,
        x: &[f64],
        y: &[f64],
        estimator: Estimator,
        method: ErrorMethod,
    ) -> Self {
        let n = x.len().min(y.len());
        let mut pairs: Vec<(f64, f64)> = x[..n]
            .iter()
            .copied()
            .zip(y[..n].iter().copied())
            .filter(|(xv, yv)| xv.is_finite() && yv.is_finite())
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut gx = Vec::new();
        let mut gcenter = Vec::new();
        let mut glow = Vec::new();
        let mut ghigh = Vec::new();

        let mut i = 0;
        while i < pairs.len() {
            let key_x = pairs[i].0;
            let start = i;
            while i < pairs.len() && pairs[i].0 == key_x {
                i += 1;
            }
            let mut vals: Vec<f64> = pairs[start..i].iter().map(|p| p.1).collect();
            vals.sort_by(f64::total_cmp);
            let m = vals.len();
            let mean = vals.iter().sum::<f64>() / m as f64;
            let center = match estimator {
                Estimator::Mean => mean,
                Estimator::Median => quantile_sorted(&vals, 0.5),
            };
            let (lo, hi) = match method {
                ErrorMethod::StdDev | ErrorMethod::StdErr => {
                    let var = if m > 1 {
                        vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (m - 1) as f64
                    } else {
                        0.0
                    };
                    let sd = var.sqrt();
                    let delta = if matches!(method, ErrorMethod::StdErr) {
                        sd / (m as f64).sqrt()
                    } else {
                        sd
                    };
                    (center - delta, center + delta)
                }
                ErrorMethod::Percentile(pct) => {
                    let tail = ((100.0 - pct.clamp(0.0, 100.0)) * 0.5) / 100.0;
                    (quantile_sorted(&vals, tail), quantile_sorted(&vals, 1.0 - tail))
                }
            };
            gx.push(key_x);
            gcenter.push(center);
            glow.push(lo);
            ghigh.push(hi);
        }

        Self::from_precomputed(name, Arc::from(gx), Arc::from(gcenter), Arc::from(glow), Arc::from(ghigh))
    }

    /// Sets the line and band color.
    #[inline]
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.color = color.into();
        self
    }

    /// Sets the confidence band alpha in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn fill_alpha(mut self, alpha: f32) -> Self {
        self.fill_alpha = alpha.clamp(0.0, 1.0);
        self
    }

    /// Sets the center line width.
    #[inline]
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.width = width;
        self
    }

    /// Emits the shaded band ([`FilledAreaExt`]) and center line ([`LineExt`]) into `plot_ui`.
    pub fn add_to(self, plot_ui: &mut PlotUi<'_>) {
        let band = FilledAreaExt::new(
            format!("{} (interval)", self.name),
            Arc::clone(&self.x),
            self.low,
            self.high,
        )
        .fill_color(self.color.linear_multiply(self.fill_alpha))
        .id(("confidence_band", &self.name));
        let line = LineExt::new(
            self.name.clone(),
            SeriesBuffer::from_arcs(self.x, self.center),
        )
        .color(self.color)
        .width(self.width)
        .id(("confidence_line", &self.name));

        plot_ui.add(band);
        plot_ui.add(line);
    }
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Infinite slope-intercept reference line `y = slope * x + intercept` (`ggplot2::geom_abline`).
pub struct AbLine {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    slope: f64,
    intercept: f64,
    stroke: Stroke,
    style: LineStyle,
}

impl AbLine {
    /// Creates an `AbLine` defined by `y = slope * x + intercept`.
    #[must_use]
    pub fn new(name: impl Into<String>, slope: f64, intercept: f64) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            slope,
            intercept,
            stroke: Stroke::new(1.5, DEFAULT_COLOR),
            style: LineStyle::Dashed { length: 8.0 },
        }
    }

    /// Sets line color.
    #[inline]
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.stroke.color = color.into();
        self
    }

    /// Sets line width.
    #[inline]
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.stroke.width = width;
        self
    }

    /// Sets [`LineStyle`].
    #[inline]
    #[must_use]
    pub const fn style(mut self, style: LineStyle) -> Self {
        self.style = style;
        self
    }

    /// Sets an explicit [`ItemId`].
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }
}

impl PlotItem for AbLine {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if !self.slope.is_finite() || !self.intercept.is_finite() {
            return;
        }
        let b = transform.bounds();
        let (x0, x1) = (b.min()[0], b.max()[0]);
        if !x0.is_finite() || !x1.is_finite() {
            return;
        }
        let p0 = transform.position_from_point(&PlotPoint::new(x0, self.slope * x0 + self.intercept));
        let p1 = transform.position_from_point(&PlotPoint::new(x1, self.slope * x1 + self.intercept));
        let mut stroke = self.stroke;
        if self.highlight {
            stroke.width *= 1.5;
        }
        match self.style {
            LineStyle::Solid => shapes.push(Shape::line_segment([p0, p1], stroke)),
            LineStyle::Dotted { spacing } => {
                shapes.extend(Shape::dotted_line(&[p0, p1], stroke.color, spacing, stroke.width));
            }
            LineStyle::Dashed { length } => {
                let golden = std::f32::consts::GOLDEN_RATIO - 1.0;
                shapes.extend(Shape::dashed_line(&[p0, p1], stroke, length, length * golden));
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.stroke.color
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
        PlotBounds::NOTHING
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Edge placement for [`RugPlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum RugSide {
    /// Bottom X edge (default).
    #[default]
    Bottom,
    /// Top X edge.
    Top,
    /// Left Y edge.
    Left,
    /// Right Y edge.
    Right,
}

/// Marginal observation ticks along a plot edge (`sns.rugplot`, `ggplot2::geom_rug`).
pub struct RugPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    values: Arc<[f64]>,
    side: RugSide,
    tick_length: f32,
    stroke: Stroke,
    bounds: PlotBounds,
}

impl RugPlot {
    /// Creates a [`RugPlot`] from observation coordinates.
    #[must_use]
    pub fn new(name: impl Into<String>, values: Arc<[f64]>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bounds = rug_bounds(&values, RugSide::Bottom);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            values,
            side: RugSide::Bottom,
            tick_length: 8.0,
            stroke: Stroke::new(1.0, DEFAULT_COLOR),
            bounds,
        }
    }

    /// Sets which plot edge the rug ticks anchor to.
    #[must_use]
    pub fn side(mut self, side: RugSide) -> Self {
        self.side = side;
        self.bounds = rug_bounds(&self.values, side);
        self
    }

    /// Sets tick length in UI points (default `8.0`).
    #[inline]
    #[must_use]
    pub const fn tick_length(mut self, len_px: f32) -> Self {
        self.tick_length = len_px.max(1.0);
        self
    }

    /// Sets tick stroke.
    #[inline]
    #[must_use]
    pub fn stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.stroke = stroke.into();
        self
    }

    /// Sets tick color.
    #[inline]
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.stroke.color = color.into();
        self
    }

    /// Sets an explicit [`ItemId`].
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }
}

fn rug_bounds(values: &[f64], side: RugSide) -> PlotBounds {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            min = min.min(v);
            max = max.max(v);
        }
    }
    if !min.is_finite() {
        return PlotBounds::NOTHING;
    }
    let mut b = PlotBounds::NOTHING;
    match side {
        RugSide::Bottom | RugSide::Top => {
            b.extend_with_x(min);
            b.extend_with_x(max);
        }
        RugSide::Left | RugSide::Right => {
            b.extend_with_y(min);
            b.extend_with_y(max);
        }
    }
    b
}

impl PlotItem for RugPlot {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let frame = *transform.frame();
        let b = transform.bounds();
        let mut stroke = self.stroke;
        if self.highlight {
            stroke.width *= 1.5;
        }
        for &v in self.values.iter() {
            if !v.is_finite() {
                continue;
            }
            match self.side {
                RugSide::Bottom if v >= b.min()[0] && v <= b.max()[0] => {
                    let x = transform.position_from_point_x(v);
                    shapes.push(Shape::line_segment(
                        [pos2(x, frame.bottom()), pos2(x, frame.bottom() - self.tick_length)],
                        stroke,
                    ));
                }
                RugSide::Top if v >= b.min()[0] && v <= b.max()[0] => {
                    let x = transform.position_from_point_x(v);
                    shapes.push(Shape::line_segment(
                        [pos2(x, frame.top()), pos2(x, frame.top() + self.tick_length)],
                        stroke,
                    ));
                }
                RugSide::Left if v >= b.min()[1] && v <= b.max()[1] => {
                    let y = transform.position_from_point_y(v);
                    shapes.push(Shape::line_segment(
                        [pos2(frame.left(), y), pos2(frame.left() + self.tick_length, y)],
                        stroke,
                    ));
                }
                RugSide::Right if v >= b.min()[1] && v <= b.max()[1] => {
                    let y = transform.position_from_point_y(v);
                    shapes.push(Shape::line_segment(
                        [pos2(frame.right(), y), pos2(frame.right() - self.tick_length, y)],
                        stroke,
                    ));
                }
                _ => {}
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.stroke.color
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
