use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Rect, Shape, Stroke, Ui, pos2};
use egui_plot::{
    ItemId, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform,
};

use crate::data::SeriesBuffer;

const DEFAULT_ERR_COLOR: Color32 = Color32::from_rgb(0, 114, 189);
type ErrorBounds = (Arc<[f64]>, Arc<[f64]>);

/// Visual style for [`ErrorBars`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ErrorBarStyle {
    /// Traditional error whiskers with end caps (default).
    #[default]
    Whisker,
    /// Clean interval bars without end caps (`Makie.rangebars`, `geom_linerange`).
    RangeBar,
    /// Box spanning `[y - lo, y + hi]` with a central horizontal median line (`geom_crossbar`).
    Crossbar,
    /// Interval line without caps plus a central point marker (`geom_pointrange`).
    PointRange,
}

/// Asymmetric or symmetric X/Y error bars, range bars, crossbars, and point-ranges.
///
/// Caps and crossbar widths are specified in **screen pixels** so they never distort under
/// anisotropic plot zoom.
#[derive(Clone)]
pub struct ErrorBars {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    series: SeriesBuffer,
    x_err: Option<ErrorBounds>,
    y_err: Option<ErrorBounds>,
    style: ErrorBarStyle,
    cap_width_px: f32,
    box_width_px: f32,
    marker_radius: f32,
    stroke: Stroke,
    fill_color: Option<Color32>,
    bounds: PlotBounds,
}

impl ErrorBars {
    /// Creates an [`ErrorBars`] item anchored at `(x, y)` from a [`SeriesBuffer`].
    #[must_use]
    pub fn new(name: impl Into<String>, series: SeriesBuffer) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bounds = compute_err_bounds(&series, None, None);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            series,
            x_err: None,
            y_err: None,
            style: ErrorBarStyle::Whisker,
            cap_width_px: 6.0,
            box_width_px: 14.0,
            marker_radius: 3.5,
            stroke: Stroke::new(1.5, DEFAULT_ERR_COLOR),
            fill_color: None,
            bounds,
        }
    }

    /// Sets symmetric Y error magnitudes (`y ± err`).
    #[must_use]
    pub fn y_err(self, err: Arc<[f64]>) -> Self {
        self.y_err_asym(Arc::clone(&err), err)
    }

    /// Sets asymmetric Y error magnitudes (`[y - low, y + high]`).
    #[must_use]
    pub fn y_err_asym(mut self, low: Arc<[f64]>, high: Arc<[f64]>) -> Self {
        self.y_err = Some((low, high));
        self.bounds = compute_err_bounds(&self.series, self.x_err.as_ref(), self.y_err.as_ref());
        self
    }

    /// Sets symmetric X error magnitudes (`x ± err`).
    #[must_use]
    pub fn x_err(self, err: Arc<[f64]>) -> Self {
        self.x_err_asym(Arc::clone(&err), err)
    }

    /// Sets asymmetric X error magnitudes (`[x - low, x + high]`).
    #[must_use]
    pub fn x_err_asym(mut self, low: Arc<[f64]>, high: Arc<[f64]>) -> Self {
        self.x_err = Some((low, high));
        self.bounds = compute_err_bounds(&self.series, self.x_err.as_ref(), self.y_err.as_ref());
        self
    }

    /// Sets [`ErrorBarStyle`].
    #[inline]
    #[must_use]
    pub const fn style(mut self, style: ErrorBarStyle) -> Self {
        self.style = style;
        self
    }

    /// Sets whisker end-cap width in UI points (default `6.0`).
    #[inline]
    #[must_use]
    pub const fn cap_width(mut self, px: f32) -> Self {
        self.cap_width_px = px.max(0.0);
        self
    }

    /// Sets crossbar box width in UI points (default `14.0`).
    #[inline]
    #[must_use]
    pub const fn box_width(mut self, px: f32) -> Self {
        self.box_width_px = px.max(2.0);
        self
    }

    /// Sets central marker radius for [`ErrorBarStyle::PointRange`].
    #[inline]
    #[must_use]
    pub const fn marker_radius(mut self, radius: f32) -> Self {
        self.marker_radius = radius.max(1.0);
        self
    }

    /// Sets line color.
    #[inline]
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.stroke.color = color.into();
        self
    }

    /// Sets line stroke.
    #[inline]
    #[must_use]
    pub fn stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.stroke = stroke.into();
        self
    }

    /// Sets crossbar fill color.
    #[inline]
    #[must_use]
    pub fn fill_color(mut self, color: impl Into<Color32>) -> Self {
        self.fill_color = Some(color.into());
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

fn compute_err_bounds(
    series: &SeriesBuffer,
    x_err: Option<&ErrorBounds>,
    y_err: Option<&ErrorBounds>,
) -> PlotBounds {
    let mut b = PlotBounds::NOTHING;
    let xs = series.x();
    let ys = series.y();
    for i in 0..series.len() {
        let (x, y) = (xs[i], ys[i]);
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        let (xl, xh) = x_err
            .and_then(|(l, h)| Some((*l.get(i)?, *h.get(i)?)))
            .filter(|(a, b)| a.is_finite() && b.is_finite())
            .unwrap_or((0.0, 0.0));
        let (yl, yh) = y_err
            .and_then(|(l, h)| Some((*l.get(i)?, *h.get(i)?)))
            .filter(|(a, b)| a.is_finite() && b.is_finite())
            .unwrap_or((0.0, 0.0));
        b.extend_with(&PlotPoint::new(x - xl.abs(), y - yl.abs()));
        b.extend_with(&PlotPoint::new(x + xh.abs(), y + yh.abs()));
    }
    b
}

impl PlotItem for ErrorBars {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.series.is_empty() {
            return;
        }
        let clip = ui.clip_rect().expand(self.box_width_px.max(self.cap_width_px) + 8.0);
        let mut stroke = self.stroke;
        if self.highlight {
            stroke.width *= 1.5;
        }
        let xs = self.series.x();
        let ys = self.series.y();
        let half_cap = 0.5 * self.cap_width_px;
        let half_box = 0.5 * self.box_width_px;
        let crossbar_fill = self
            .fill_color
            .unwrap_or_else(|| stroke.color.linear_multiply(0.25));

        for i in 0..self.series.len() {
            let (xv, yv) = (xs[i], ys[i]);
            if !xv.is_finite() || !yv.is_finite() {
                continue;
            }
            let center = transform.position_from_point(&PlotPoint::new(xv, yv));
            if !center.is_finite() {
                continue;
            }

            if let Some((yl, yh)) = &self.y_err
                && let (Some(&lo), Some(&hi)) = (yl.get(i), yh.get(i))
                && lo.is_finite()
                && hi.is_finite()
            {
                let p_lo = transform.position_from_point(&PlotPoint::new(xv, yv - lo.abs()));
                let p_hi = transform.position_from_point(&PlotPoint::new(xv, yv + hi.abs()));
                if clip.intersects(Rect::from_two_pos(p_lo, p_hi)) {
                    match self.style {
                        ErrorBarStyle::Whisker => {
                            shapes.push(Shape::line_segment([p_lo, p_hi], stroke));
                            if half_cap > 0.0 {
                                shapes.push(Shape::line_segment(
                                    [pos2(p_lo.x - half_cap, p_lo.y), pos2(p_lo.x + half_cap, p_lo.y)],
                                    stroke,
                                ));
                                shapes.push(Shape::line_segment(
                                    [pos2(p_hi.x - half_cap, p_hi.y), pos2(p_hi.x + half_cap, p_hi.y)],
                                    stroke,
                                ));
                            }
                        }
                        ErrorBarStyle::RangeBar | ErrorBarStyle::PointRange => {
                            shapes.push(Shape::line_segment([p_lo, p_hi], stroke));
                        }
                        ErrorBarStyle::Crossbar => {
                            let rect = Rect::from_min_max(
                                pos2(center.x - half_box, p_hi.y.min(p_lo.y)),
                                pos2(center.x + half_box, p_hi.y.max(p_lo.y)),
                            );
                            shapes.push(Shape::rect_filled(rect, 0.0, crossbar_fill));
                            shapes.push(Shape::rect_stroke(
                                rect,
                                0.0,
                                stroke,
                                egui::StrokeKind::Middle,
                            ));
                            shapes.push(Shape::line_segment(
                                [pos2(rect.left(), center.y), pos2(rect.right(), center.y)],
                                Stroke::new(stroke.width * 1.4, stroke.color),
                            ));
                        }
                    }
                }
            }

            if let Some((xl, xh)) = &self.x_err
                && let (Some(&lo), Some(&hi)) = (xl.get(i), xh.get(i))
                && lo.is_finite()
                && hi.is_finite()
            {
                let p_lo = transform.position_from_point(&PlotPoint::new(xv - lo.abs(), yv));
                let p_hi = transform.position_from_point(&PlotPoint::new(xv + hi.abs(), yv));
                if clip.intersects(Rect::from_two_pos(p_lo, p_hi)) {
                    shapes.push(Shape::line_segment([p_lo, p_hi], stroke));
                    if self.style == ErrorBarStyle::Whisker && half_cap > 0.0 {
                        shapes.push(Shape::line_segment(
                            [pos2(p_lo.x, p_lo.y - half_cap), pos2(p_lo.x, p_lo.y + half_cap)],
                            stroke,
                        ));
                        shapes.push(Shape::line_segment(
                            [pos2(p_hi.x, p_hi.y - half_cap), pos2(p_hi.x, p_hi.y + half_cap)],
                            stroke,
                        ));
                    }
                }
            }

            if self.style == ErrorBarStyle::PointRange && clip.contains(center) {
                shapes.push(Shape::circle_filled(center, self.marker_radius, stroke.color));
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
