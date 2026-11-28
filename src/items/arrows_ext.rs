use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, CornerRadius, FontId, Mesh, Pos2, Shape, Stroke, Ui, pos2, vec2};
use egui_plot::{
    ClosestElem, Corner, Cursor, ItemId, LabelFormatterFn, PlotBounds, PlotConfig, PlotGeometry,
    PlotItem, PlotItemBase, PlotPoint, PlotTransform,
};

#[cfg(feature = "colormaps")]
use crate::color::{ColorNorm, Colorbar, Colormap};
use crate::data::GridBuffer;

/// Anchor position of each arrow relative to its `(x, y)` coordinate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ArrowPivot {
    /// Arrow starts at `(x, y)` and points toward `(x, y) + vector`.
    #[default]
    Tail,
    /// Arrow is centered on `(x, y)`.
    Mid,
    /// Arrow tip ends at `(x, y)`.
    Tip,
}

/// Angle interpretation between vector components `(u, v)` and plot axes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ArrowAngles {
    /// Keep visual direction directly in screen aspect `(u, -v)` (default `matplotlib` `"uv"`).
    #[default]
    Uv,
    /// True data-space vector endpoint transformed through axis scaling (`"xy"`).
    Xy,
}

/// Optional reference arrow legend (`plt.quiverkey`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct QuiverKey {
    /// Reference vector magnitude represented in the key.
    pub length: f64,
    /// Reference text label (e.g. `"10 m/s"`).
    pub label: String,
    /// Plot corner placement.
    pub corner: Corner,
}

/// Extended quiver / vector-field counterpart to [`egui_plot::Arrows`].
///
/// Adds magnitude colormapping, `pivot` (`Tail`/`Mid`/`Tip`), `"uv"` vs `"xy"` aspect handling,
/// adaptive viewport stride decimation above `max_arrows_visible`, batched `Mesh` rendering,
/// and optional [`QuiverKey`].
#[derive(Clone)]
pub struct ArrowsExt {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    x: Arc<[f64]>,
    y: Arc<[f64]>,
    u: Arc<[f64]>,
    v: Arc<[f64]>,
    #[cfg(feature = "colormaps")]
    c_values: Option<Arc<[f64]>>,
    #[cfg(feature = "colormaps")]
    colormap: Option<Colormap>,
    #[cfg(feature = "colormaps")]
    norm: Option<ColorNorm>,
    #[cfg(feature = "colormaps")]
    color_by_magnitude: bool,
    color: Color32,
    pivot: ArrowPivot,
    angles: ArrowAngles,
    scale: Option<f64>,
    head_length_px: f32,
    head_angle_deg: f32,
    stroke_width: f32,
    max_arrows_visible: usize,
    quiver_key: Option<QuiverKey>,
    bounds: PlotBounds,
    ref_mag: f64,
}

impl ArrowsExt {
    /// Builds an [`ArrowsExt`] vector field from origin `(x, y)` and component `(u, v)` vectors.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        x: Vec<f64>,
        y: Vec<f64>,
        u: Vec<f64>,
        v: Vec<f64>,
    ) -> Self {
        Self::from_arcs(name, Arc::from(x), Arc::from(y), Arc::from(u), Arc::from(v))
    }

    /// Zero-copy constructor from shared `Arc<[f64]>` buffers.
    #[must_use]
    pub fn from_arcs(
        name: impl Into<String>,
        x: Arc<[f64]>,
        y: Arc<[f64]>,
        u: Arc<[f64]>,
        v: Arc<[f64]>,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let n = x.len().min(y.len()).min(u.len()).min(v.len());
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut sum_mag = 0.0;
        let mut mag_count = 0usize;
        for i in 0..n {
            let (xi, yi, ui, vi) = (x[i], y[i], u[i], v[i]);
            if xi.is_finite() && yi.is_finite() && ui.is_finite() && vi.is_finite() {
                min_x = min_x.min(xi);
                max_x = max_x.max(xi);
                min_y = min_y.min(yi);
                max_y = max_y.max(yi);
                sum_mag += ui.hypot(vi);
                mag_count += 1;
            }
        }
        let bounds = if min_x.is_finite() {
            let span_x = (max_x - min_x).max(1.0);
            let span_y = (max_y - min_y).max(1.0);
            let pad_x = span_x * 0.04;
            let pad_y = span_y * 0.04;
            PlotBounds::from_min_max([min_x - pad_x, min_y - pad_y], [max_x + pad_x, max_y + pad_y])
        } else {
            PlotBounds::NOTHING
        };
        let ref_mag = if mag_count > 0 {
            (sum_mag / mag_count as f64).max(1e-9)
        } else {
            1.0
        };

        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            x,
            y,
            u,
            v,
            #[cfg(feature = "colormaps")]
            c_values: None,
            #[cfg(feature = "colormaps")]
            colormap: None,
            #[cfg(feature = "colormaps")]
            norm: None,
            #[cfg(feature = "colormaps")]
            color_by_magnitude: false,
            color: Color32::from_rgb(0, 114, 189),
            pivot: ArrowPivot::Tail,
            angles: ArrowAngles::Uv,
            scale: None,
            head_length_px: 7.0,
            head_angle_deg: 24.0,
            stroke_width: 1.5,
            max_arrows_visible: 2_500,
            quiver_key: None,
            bounds,
            ref_mag,
        }
    }

    /// Sets a uniform arrow color (disables magnitude/scalar colormapping).
    #[must_use]
    pub fn color(mut self, color: Color32) -> Self {
        self.color = color;
        #[cfg(feature = "colormaps")]
        {
            self.colormap = None;
            self.color_by_magnitude = false;
        }
        self
    }

    /// Colors each arrow by vector speed `hypot(u, v)` using `colormap`.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn color_by_magnitude(mut self, colormap: Colormap) -> Self {
        self.colormap = Some(colormap);
        self.color_by_magnitude = true;
        self
    }

    /// Colors each arrow using explicit scalar values `values` mapped through `colormap`.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn color_values(mut self, values: Vec<f64>, colormap: Colormap) -> Self {
        self.c_values = Some(Arc::from(values));
        self.colormap = Some(colormap);
        self.color_by_magnitude = false;
        self
    }

    /// Sets an explicit [`ColorNorm`].
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets arrow pivot anchor (`Tail`, `Mid`, or `Tip`).
    #[inline]
    #[must_use]
    pub const fn pivot(mut self, pivot: ArrowPivot) -> Self {
        self.pivot = pivot;
        self
    }

    /// Sets angle mode (`Uv` screen-aspect or `Xy` true data coordinates).
    #[inline]
    #[must_use]
    pub const fn angles(mut self, angles: ArrowAngles) -> Self {
        self.angles = angles;
        self
    }

    /// Sets explicit vector length scale factor (data units in `Xy` mode, UI px per `ref_mag` in `Uv` mode).
    #[inline]
    #[must_use]
    pub const fn scale(mut self, scale: Option<f64>) -> Self {
        self.scale = scale;
        self
    }

    /// Sets arrowhead length in UI points (default `7.0`).
    #[inline]
    #[must_use]
    pub fn head_length_px(mut self, len: f32) -> Self {
        self.head_length_px = len.max(2.0);
        self
    }

    /// Sets arrowhead half-angle in degrees (default `24.0`).
    #[inline]
    #[must_use]
    pub fn head_angle_deg(mut self, deg: f32) -> Self {
        self.head_angle_deg = deg.clamp(5.0, 60.0);
        self
    }

    /// Sets shaft stroke width in UI points (default `1.5`).
    #[inline]
    #[must_use]
    pub fn stroke_width(mut self, width: f32) -> Self {
        self.stroke_width = width.max(0.5);
        self
    }

    /// Caps visible arrows via adaptive index stride (default `2_500`).
    #[inline]
    #[must_use]
    pub fn max_arrows_visible(mut self, limit: usize) -> Self {
        self.max_arrows_visible = limit.max(64);
        self
    }

    /// Attaches a reference [`QuiverKey`] overlay.
    #[must_use]
    pub fn quiver_key(mut self, key: QuiverKey) -> Self {
        self.quiver_key = Some(key);
        self
    }

    /// Builds a matching [`Colorbar`] when colormapped.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn colorbar(&self) -> Option<Colorbar> {
        let cmap = self.colormap?;
        let norm = self.resolved_norm()?;
        Some(Colorbar::with_norm(cmap, norm))
    }

    #[cfg(feature = "colormaps")]
    fn resolved_norm(&self) -> Option<ColorNorm> {
        if let Some(norm) = &self.norm {
            return Some(norm.clone());
        }
        let n = self.x.len().min(self.y.len()).min(self.u.len()).min(self.v.len());
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        if let Some(cs) = &self.c_values {
            for &c in cs.iter().take(n) {
                if c.is_finite() {
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
            }
        } else if self.color_by_magnitude {
            for i in 0..n {
                let m = self.u[i].hypot(self.v[i]);
                if m.is_finite() {
                    lo = lo.min(m);
                    hi = hi.max(m);
                }
            }
        }
        let norm_val = if hi > lo {
            ColorNorm::Linear { vmin: lo, vmax: hi }
        } else {
            ColorNorm::Linear {
                vmin: lo - 0.5,
                vmax: lo + 0.5,
            }
        };
        lo.is_finite().then_some(norm_val)
    }

    #[cfg(feature = "colormaps")]
    fn arrow_color(&self, idx: usize, mag: f64, norm: Option<&ColorNorm>) -> Color32 {
        if let (Some(cmap), Some(nrm)) = (self.colormap, norm) {
            let val = if let Some(cs) = &self.c_values {
                cs.get(idx).copied().unwrap_or(f64::NAN)
            } else if self.color_by_magnitude {
                mag
            } else {
                f64::NAN
            };
            if let Some(t) = nrm.normalize(val) {
                return cmap.sample(t);
            }
        }
        self.color
    }

    #[cfg(not(feature = "colormaps"))]
    fn arrow_color(&self, _idx: usize, _mag: f64) -> Color32 {
        self.color
    }
}

impl PlotItem for ArrowsExt {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let n = self.x.len().min(self.y.len()).min(self.u.len()).min(self.v.len());
        if n == 0 {
            return;
        }

        let bounds = transform.bounds();
        let pad_x = bounds.width().abs() * 0.15;
        let pad_y = bounds.height().abs() * 0.15;
        let vis_min_x = bounds.min()[0] - pad_x;
        let vis_max_x = bounds.max()[0] + pad_x;
        let vis_min_y = bounds.min()[1] - pad_y;
        let vis_max_y = bounds.max()[1] + pad_y;

        // First count visible indices to choose adaptive stride.
        let mut vis_count = 0usize;
        for i in 0..n {
            let (xi, yi) = (self.x[i], self.y[i]);
            if xi.is_finite()
                && yi.is_finite()
                && xi >= vis_min_x
                && xi <= vis_max_x
                && yi >= vis_min_y
                && yi <= vis_max_y
            {
                vis_count += 1;
            }
        }
        if vis_count == 0 {
            return;
        }
        let stride = (vis_count / self.max_arrows_visible).max(1);

        #[cfg(feature = "colormaps")]
        let norm = self.resolved_norm();

        let width = if self.highlight {
            self.stroke_width * 1.5
        } else {
            self.stroke_width
        };
        let half_w = 0.5 * width;
        let head_angle = self.head_angle_deg.to_radians();
        let head_base_half = self.head_length_px * head_angle.tan();

        let uv_px_per_unit = match self.scale {
            Some(s) if s.is_finite() && s > 0.0 => s as f32,
            _ => {
                let area = transform.frame().width().min(transform.frame().height()).max(40.0);
                let cell_guess = (area / (vis_count as f32).sqrt().max(2.0)).clamp(12.0, 44.0);
                cell_guess / (self.ref_mag as f32).max(1e-6)
            }
        };
        let xy_scale = match self.scale {
            Some(s) if s.is_finite() && s > 0.0 => s,
            _ => 1.0,
        };

        let mut mesh = Mesh::default();
        let mut arrow_in_mesh = 0usize;
        let mut seen = 0usize;

        for i in 0..n {
            let (xi, yi, ui_val, vi_val) = (self.x[i], self.y[i], self.u[i], self.v[i]);
            if !(xi.is_finite()
                && yi.is_finite()
                && ui_val.is_finite()
                && vi_val.is_finite()
                && xi >= vis_min_x
                && xi <= vis_max_x
                && yi >= vis_min_y
                && yi <= vis_max_y)
            {
                continue;
            }
            if !seen.is_multiple_of(stride) {
                seen += 1;
                continue;
            }
            seen += 1;

            let mag = ui_val.hypot(vi_val);
            if mag <= 1e-12 {
                continue;
            }

            #[cfg(feature = "colormaps")]
            let color = self.arrow_color(i, mag, norm.as_ref());
            #[cfg(not(feature = "colormaps"))]
            let color = self.arrow_color(i, mag);

            let anchor = transform.position_from_point(&PlotPoint::new(xi, yi));
            let vec_screen = match self.angles {
                ArrowAngles::Uv => vec2(ui_val as f32 * uv_px_per_unit, -vi_val as f32 * uv_px_per_unit),
                ArrowAngles::Xy => {
                    let tip_pt = transform.position_from_point(&PlotPoint::new(
                        xi + ui_val * xy_scale,
                        yi + vi_val * xy_scale,
                    ));
                    tip_pt - anchor
                }
            };

            let len_px = vec_screen.length();
            if len_px < 1.5 {
                continue;
            }
            let (tail, tip) = match self.pivot {
                ArrowPivot::Tail => (anchor, anchor + vec_screen),
                ArrowPivot::Mid => (anchor - vec_screen * 0.5, anchor + vec_screen * 0.5),
                ArrowPivot::Tip => (anchor - vec_screen, anchor),
            };

            push_batched_arrow(
                &mut mesh,
                tail,
                tip,
                half_w,
                self.head_length_px.min(len_px * 0.65),
                head_base_half.min(len_px * 0.45).max(half_w + 1.0),
                color,
            );
            arrow_in_mesh += 1;
            if arrow_in_mesh >= 8_000 {
                shapes.push(Shape::mesh(core::mem::take(&mut mesh)));
                arrow_in_mesh = 0;
            }
        }
        if !mesh.vertices.is_empty() {
            shapes.push(Shape::mesh(mesh));
        }

        if let Some(key) = &self.quiver_key {
            let key_len_px = (key.length as f32 * uv_px_per_unit).clamp(16.0, 96.0);
            let frame = transform.frame().shrink(12.0);
            let font = FontId::proportional(11.0);
            let text_col = ui.visuals().strong_text_color();
            let galley = ui.painter().layout_no_wrap(key.label.clone(), font, text_col);
            let box_w = key_len_px.max(galley.size().x) + 16.0;
            let box_h = galley.size().y + 22.0;

            let rect = match key.corner {
                Corner::LeftTop => egui::Rect::from_min_size(frame.left_top(), vec2(box_w, box_h)),
                Corner::RightTop => egui::Rect::from_min_size(
                    pos2(frame.right() - box_w, frame.top()),
                    vec2(box_w, box_h),
                ),
                Corner::LeftBottom => egui::Rect::from_min_size(
                    pos2(frame.left(), frame.bottom() - box_h),
                    vec2(box_w, box_h),
                ),
                Corner::RightBottom => egui::Rect::from_min_size(
                    pos2(frame.right() - box_w, frame.bottom() - box_h),
                    vec2(box_w, box_h),
                ),
            };
            shapes.push(Shape::rect_filled(
                rect,
                CornerRadius::same(4),
                ui.visuals().window_fill().linear_multiply(0.85),
            ));
            let arrow_y = rect.top() + 9.0;
            let tail = pos2(rect.center().x - 0.5 * key_len_px, arrow_y);
            let tip = pos2(rect.center().x + 0.5 * key_len_px, arrow_y);
            let mut key_mesh = Mesh::default();
            push_batched_arrow(
                &mut key_mesh,
                tail,
                tip,
                half_w,
                self.head_length_px,
                head_base_half,
                self.color(),
            );
            shapes.push(Shape::mesh(key_mesh));
            shapes.push(Shape::galley(
                pos2(rect.center().x - galley.size().x * 0.5, arrow_y + 6.0),
                galley,
                text_col,
            ));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        #[cfg(feature = "colormaps")]
        if let Some(cmap) = self.colormap {
            return cmap.sample(0.6);
        }
        self.color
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

    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }

    fn bounds(&self) -> PlotBounds {
        self.bounds
    }

    fn find_closest(&self, point: Pos2, transform: &PlotTransform) -> Option<ClosestElem> {
        let n = self.x.len().min(self.y.len());
        let mut best = None;
        let mut best_d = f32::INFINITY;
        for i in 0..n {
            let sp = transform.position_from_point(&PlotPoint::new(self.x[i], self.y[i]));
            let d = sp.distance_sq(point);
            if d < best_d {
                best_d = d;
                best = Some(ClosestElem {
                    index: i,
                    dist_sq: d,
                });
            }
        }
        best
    }

    fn on_hover(
        &self,
        _plot_area_response: &egui::Response,
        _elem: ClosestElem,
        _shapes: &mut Vec<Shape>,
        _cursors: &mut Vec<Cursor>,
        _plot: &PlotConfig<'_>,
        _label_formatter: Option<&LabelFormatterFn<'_>>,
    ) {
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Speed discretization increments for meteorological [`Barbs`] (default `5 / 10 / 50`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct BarbIncrements {
    /// Value of a half-tick barb (default `5.0`).
    pub half: f64,
    /// Value of a full-tick barb (default `10.0`).
    pub full: f64,
    /// Value of a triangular pennant flag (default `50.0`).
    pub flag: f64,
}

impl Default for BarbIncrements {
    fn default() -> Self {
        Self {
            half: 5.0,
            full: 10.0,
            flag: 50.0,
        }
    }
}

/// Meteorological wind-barb field [`PlotItem`] (`plt.barbs`).
pub struct Barbs {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    x: Arc<[f64]>,
    y: Arc<[f64]>,
    u: Arc<[f64]>,
    v: Arc<[f64]>,
    increments: BarbIncrements,
    staff_length_px: f32,
    flip_barb: bool,
    color: Color32,
    stroke_width: f32,
    max_barbs_visible: usize,
    bounds: PlotBounds,
}

impl Barbs {
    /// Builds a [`Barbs`] wind-barb field from `(x, y)` station coordinates and `(u, v)` components.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        x: Vec<f64>,
        y: Vec<f64>,
        u: Vec<f64>,
        v: Vec<f64>,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let n = x.len().min(y.len()).min(u.len()).min(v.len());
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            if x[i].is_finite() && y[i].is_finite() {
                min_x = min_x.min(x[i]);
                max_x = max_x.max(x[i]);
                min_y = min_y.min(y[i]);
                max_y = max_y.max(y[i]);
            }
        }
        let bounds = if min_x.is_finite() {
            PlotBounds::from_min_max([min_x, min_y], [max_x, max_y])
        } else {
            PlotBounds::NOTHING
        };
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            x: Arc::from(x),
            y: Arc::from(y),
            u: Arc::from(u),
            v: Arc::from(v),
            increments: BarbIncrements::default(),
            staff_length_px: 28.0,
            flip_barb: false,
            color: Color32::from_rgb(35, 35, 35),
            stroke_width: 1.4,
            max_barbs_visible: 1_500,
            bounds,
        }
    }

    /// Sets custom wind-barb speed increments (`half`, `full`, `flag`).
    #[inline]
    #[must_use]
    pub const fn increments(mut self, increments: BarbIncrements) -> Self {
        self.increments = increments;
        self
    }

    /// Sets barb staff length in UI points (default `28.0`).
    #[inline]
    #[must_use]
    pub fn staff_length_px(mut self, px: f32) -> Self {
        self.staff_length_px = px.max(10.0);
        self
    }

    /// Flips tick/flag side of the staff (Southern Hemisphere convention).
    #[inline]
    #[must_use]
    pub const fn flip_barb(mut self, flip: bool) -> Self {
        self.flip_barb = flip;
        self
    }

    /// Sets barb stroke/flag fill color.
    #[inline]
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Caps visible wind barbs via adaptive stride (default `1_500`).
    #[inline]
    #[must_use]
    pub fn max_barbs_visible(mut self, limit: usize) -> Self {
        self.max_barbs_visible = limit.max(32);
        self
    }
}

impl PlotItem for Barbs {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let n = self.x.len().min(self.y.len()).min(self.u.len()).min(self.v.len());
        if n == 0 {
            return;
        }
        let bounds = transform.bounds();
        let vis_count = (0..n)
            .filter(|&i| {
                let (xi, yi) = (self.x[i], self.y[i]);
                xi.is_finite()
                    && yi.is_finite()
                    && xi >= bounds.min()[0]
                    && xi <= bounds.max()[0]
                    && yi >= bounds.min()[1]
                    && yi <= bounds.max()[1]
            })
            .count();
        let stride = (vis_count / self.max_barbs_visible).max(1);
        let stroke = Stroke::new(
            if self.highlight {
                self.stroke_width * 1.5
            } else {
                self.stroke_width
            },
            self.color,
        );

        let side_sign = if self.flip_barb { -1.0_f32 } else { 1.0_f32 };
        let half_step = self.increments.half.max(1e-6);

        let mut seen = 0usize;
        for i in 0..n {
            let (xi, yi, ui_val, vi_val) = (self.x[i], self.y[i], self.u[i], self.v[i]);
            if !(xi.is_finite() && yi.is_finite() && ui_val.is_finite() && vi_val.is_finite()) {
                continue;
            }
            if xi < bounds.min()[0]
                || xi > bounds.max()[0]
                || yi < bounds.min()[1]
                || yi > bounds.max()[1]
            {
                continue;
            }
            if !seen.is_multiple_of(stride) {
                seen += 1;
                continue;
            }
            seen += 1;

            let origin = transform.position_from_point(&PlotPoint::new(xi, yi));
            let speed = ui_val.hypot(vi_val);
            if speed < 0.5 * half_step {
                shapes.push(Shape::circle_stroke(origin, 3.5, stroke));
                continue;
            }

            // Meteorological barb staff points INTO the wind `(u, v)`.
            let dir = vec2((ui_val / speed) as f32, -(vi_val / speed) as f32).normalized();
            let perp = vec2(-dir.y, dir.x) * side_sign;
            let tip = origin + dir * self.staff_length_px;
            shapes.push(Shape::line_segment([origin, tip], stroke));

            // Round speed to nearest half increment.
            let mut rem = speed + 0.49 * half_step;
            let n_flags = (rem / self.increments.flag).floor() as usize;
            rem -= n_flags as f64 * self.increments.flag;
            let n_full = (rem / self.increments.full).floor() as usize;
            rem -= n_full as f64 * self.increments.full;
            let n_half = (rem / half_step).floor() as usize;

            let tick_len = self.staff_length_px * 0.34;
            let spacing = (self.staff_length_px * 0.14).max(3.5);
            let flag_w = (self.staff_length_px * 0.22).max(5.0);
            let slant = dir * (tick_len * 0.28);

            let mut cursor_dist = 0.0_f32;
            for _ in 0..n_flags.min(5) {
                let a = tip - dir * cursor_dist;
                let b = tip - dir * (cursor_dist + flag_w);
                let c = a + slant + perp * tick_len;
                shapes.push(Shape::convex_polygon(vec![a, b, c], self.color, Stroke::NONE));
                cursor_dist += flag_w + spacing * 0.6;
            }
            for _ in 0..n_full.min(5) {
                let a = tip - dir * cursor_dist;
                let c = a + slant + perp * tick_len;
                shapes.push(Shape::line_segment([a, c], stroke));
                cursor_dist += spacing;
            }
            for _ in 0..n_half.min(1) {
                if n_flags == 0 && n_full == 0 {
                    cursor_dist += spacing;
                }
                let a = tip - dir * cursor_dist;
                let c = a + slant * 0.55 + perp * (tick_len * 0.55);
                shapes.push(Shape::line_segment([a, c], stroke));
                cursor_dist += spacing;
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.color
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

    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }

    fn bounds(&self) -> PlotBounds {
        self.bounds
    }

    fn find_closest(&self, _point: Pos2, _transform: &PlotTransform) -> Option<ClosestElem> {
        None
    }

    fn on_hover(
        &self,
        _plot_area_response: &egui::Response,
        _elem: ClosestElem,
        _shapes: &mut Vec<Shape>,
        _cursors: &mut Vec<Cursor>,
        _plot: &PlotConfig<'_>,
        _label_formatter: Option<&LabelFormatterFn<'_>>,
    ) {
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// RK4 integration direction for [`StreamPlot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum IntegrationDirection {
    /// Integrate downstream along `(u, v)`.
    Forward,
    /// Integrate upstream along `(-u, -v)`.
    Backward,
    /// Integrate both forward and backward from each seed cell (default).
    #[default]
    Both,
}

/// Integrated streamline path, local speeds, and cached plot bounding box.
#[derive(Clone, Debug)]
pub struct Streamline {
    /// Ordered trajectory vertices `[x, y]`.
    pub points: Vec<[f64; 2]>,
    /// Flow speed `hypot(u, v)` at each vertex.
    pub speeds: Vec<f64>,
    /// Axis-aligned bounds covering this streamline for fast viewport culling.
    pub bounds: PlotBounds,
}

/// Streamline integrator configuration ([`compute_streamlines`] / [`StreamPlot`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct StreamPlotConfig {
    /// Controls occupancy grid density (default `1.0` -> `30x30` seed cells).
    pub density: f32,
    /// RK4 integration direction (`Forward`, `Backward`, or `Both`).
    pub direction: IntegrationDirection,
    /// Maximum integration steps per streamline arm (default `500`).
    pub max_steps: usize,
    /// Minimum required point count for an accepted streamline (default `4`).
    pub min_points: usize,
    /// Stagnation speed cutoff below which integration stops cleanly.
    pub min_speed: f64,
}

impl Default for StreamPlotConfig {
    fn default() -> Self {
        Self {
            density: 1.0,
            direction: IntegrationDirection::Both,
            max_steps: 500,
            min_points: 4,
            min_speed: 1e-6,
        }
    }
}

/// Computes evenly spaced RK4 streamlines on a rectilinear velocity field `(x_coords, y_coords, u_grid, v_grid)`.
#[must_use]
pub fn compute_streamlines(
    x_coords: &[f64],
    y_coords: &[f64],
    u_grid: &GridBuffer,
    v_grid: &GridBuffer,
    config: StreamPlotConfig,
) -> Vec<Streamline> {
    let rows = u_grid.rows();
    let cols = u_grid.cols();
    if rows < 2
        || cols < 2
        || v_grid.rows() != rows
        || v_grid.cols() != cols
        || x_coords.len() != cols
        || y_coords.len() != rows
    {
        return Vec::new();
    }

    let x0 = x_coords[0];
    let x1 = x_coords[cols - 1];
    let y0 = y_coords[0];
    let y1 = y_coords[rows - 1];
    let domain_w = (x1 - x0).abs();
    let domain_h = (y1 - y0).abs();
    if domain_w <= 1e-12 || domain_h <= 1e-12 {
        return Vec::new();
    }

    let nx = ((30.0 * config.density).round() as usize).clamp(8, 96);
    let ny = nx;
    let mut occupied = vec![false; nx * ny];

    let ds = 0.25 * (domain_w / nx as f64).min(domain_h / ny as f64);
    let x_min = x0.min(x1);
    let x_max = x0.max(x1);
    let y_min = y0.min(y1);
    let y_max = y0.max(y1);

    let cell_of = |x: f64, y: f64| -> Option<(usize, usize)> {
        if x < x_min || x > x_max || y < y_min || y > y_max {
            return None;
        }
        let ix = (((x - x_min) / domain_w) * nx as f64).floor() as isize;
        let iy = (((y - y_min) / domain_h) * ny as f64).floor() as isize;
        Some((
            ix.clamp(0, nx as isize - 1) as usize,
            iy.clamp(0, ny as isize - 1) as usize,
        ))
    };

    let sample_dir = |x: f64, y: f64, sign: f64| -> Option<([f64; 2], f64)> {
        let (u, v) = sample_velocity_bilinear(x_coords, y_coords, u_grid, v_grid, x, y)?;
        let spd = u.hypot(v);
        if !spd.is_finite() || spd < config.min_speed {
            return None;
        }
        Some(([sign * u / spd, sign * v / spd], spd))
    };

    let mut out = Vec::new();
    // Visit cells from outside/center in a spiral-like center-outward order.
    let mut cells: Vec<(usize, usize)> = Vec::with_capacity(nx * ny);
    let cx = nx as isize / 2;
    let cy = ny as isize / 2;
    for iy in 0..ny {
        for ix in 0..nx {
            cells.push((ix, iy));
        }
    }
    cells.sort_by_key(|&(ix, iy)| {
        let dx = ix as isize - cx;
        let dy = iy as isize - cy;
        dx * dx + dy * dy
    });

    for (gx, gy) in cells {
        if occupied[gy * nx + gx] {
            continue;
        }
        let sx = x_min + (gx as f64 + 0.5) / nx as f64 * domain_w;
        let sy = y_min + (gy as f64 + 0.5) / ny as f64 * domain_h;
        let Some((_, s0)) = sample_dir(sx, sy, 1.0) else {
            continue;
        };

        type StreamArmTrace = (Vec<[f64; 2]>, Vec<f64>, Vec<(usize, usize)>);
        let trace_arm = |sign: f64, occ: &[bool]| -> StreamArmTrace {
            let mut pts = Vec::new();
            let mut spds = Vec::new();
            let mut touched = vec![(gx, gy)];
            let mut px = sx;
            let mut py = sy;
            let mut last_cell = (gx, gy);

            for _ in 0..config.max_steps {
                let Some((k1, _)) = sample_dir(px, py, sign) else {
                    break;
                };
                let Some((k2, _)) = sample_dir(px + 0.5 * ds * k1[0], py + 0.5 * ds * k1[1], sign)
                else {
                    break;
                };
                let Some((k3, _)) = sample_dir(px + 0.5 * ds * k2[0], py + 0.5 * ds * k2[1], sign)
                else {
                    break;
                };
                let Some((k4, _)) = sample_dir(px + ds * k3[0], py + ds * k3[1], sign) else {
                    break;
                };

                let nx_pt = px + (ds / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
                let ny_pt = py + (ds / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
                let Some(cell) = cell_of(nx_pt, ny_pt) else {
                    break;
                };
                if cell != last_cell && occ[cell.1 * nx + cell.0] {
                    break;
                }
                let Some((_, spd)) = sample_dir(nx_pt, ny_pt, sign) else {
                    break;
                };
                pts.push([nx_pt, ny_pt]);
                spds.push(spd);
                if cell != last_cell {
                    touched.push(cell);
                    last_cell = cell;
                }
                px = nx_pt;
                py = ny_pt;
            }
            (pts, spds, touched)
        };

        let mut full_pts = Vec::new();
        let mut full_spds = Vec::new();
        let mut mark_cells = vec![(gx, gy)];

        if matches!(config.direction, IntegrationDirection::Backward | IntegrationDirection::Both) {
            let (mut bp, mut bs, bt) = trace_arm(-1.0, &occupied);
            bp.reverse();
            bs.reverse();
            full_pts.extend(bp);
            full_spds.extend(bs);
            mark_cells.extend(bt);
        }
        full_pts.push([sx, sy]);
        full_spds.push(s0);
        if matches!(config.direction, IntegrationDirection::Forward | IntegrationDirection::Both) {
            let (fp, fs, ft) = trace_arm(1.0, &occupied);
            full_pts.extend(fp);
            full_spds.extend(fs);
            mark_cells.extend(ft);
        }

        if full_pts.len() >= config.min_points {
            for (cx_i, cy_i) in mark_cells {
                occupied[cy_i * nx + cx_i] = true;
            }
            let mut bmin = [f64::INFINITY; 2];
            let mut bmax = [f64::NEG_INFINITY; 2];
            for p in &full_pts {
                bmin[0] = bmin[0].min(p[0]);
                bmin[1] = bmin[1].min(p[1]);
                bmax[0] = bmax[0].max(p[0]);
                bmax[1] = bmax[1].max(p[1]);
            }
            out.push(Streamline {
                points: full_pts,
                speeds: full_spds,
                bounds: PlotBounds::from_min_max(bmin, bmax),
            });
        }
    }

    out
}

/// RK4 streamline flow visualization [`PlotItem`] (`plt.streamplot`).
pub struct StreamPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    streamlines: Arc<Vec<Streamline>>,
    bounds: PlotBounds,
    color: Color32,
    #[cfg(feature = "colormaps")]
    colormap: Option<Colormap>,
    #[cfg(feature = "colormaps")]
    norm: Option<ColorNorm>,
    #[cfg(feature = "colormaps")]
    color_by_speed: bool,
    stroke_width: f32,
    linewidth_by_speed: bool,
    arrow_spacing_px: f32,
    max_speed: f64,
}

impl StreamPlot {
    /// Computes streamlines over regular `(x_coords, y_coords, u_grid, v_grid)` and caches them.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        x_coords: &[f64],
        y_coords: &[f64],
        u_grid: &GridBuffer,
        v_grid: &GridBuffer,
        config: StreamPlotConfig,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let lines = compute_streamlines(x_coords, y_coords, u_grid, v_grid, config);
        let mut bounds = PlotBounds::NOTHING;
        let mut max_speed = 1e-6_f64;
        for sl in &lines {
            if sl.bounds.is_valid() {
                bounds.extend_with(&PlotPoint::new(sl.bounds.min()[0], sl.bounds.min()[1]));
                bounds.extend_with(&PlotPoint::new(sl.bounds.max()[0], sl.bounds.max()[1]));
            }
            for &s in &sl.speeds {
                max_speed = max_speed.max(s);
            }
        }
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            streamlines: Arc::new(lines),
            bounds,
            color: Color32::from_rgb(0, 114, 189),
            #[cfg(feature = "colormaps")]
            colormap: None,
            #[cfg(feature = "colormaps")]
            norm: None,
            #[cfg(feature = "colormaps")]
            color_by_speed: false,
            stroke_width: 1.5,
            linewidth_by_speed: false,
            arrow_spacing_px: 85.0,
            max_speed,
        }
    }

    /// Returns the cached [`Streamline`] trajectories.
    #[must_use]
    pub fn streamlines(&self) -> &[Streamline] {
        &self.streamlines
    }

    /// Sets a uniform streamline stroke/arrowhead color.
    #[must_use]
    pub fn color(mut self, color: Color32) -> Self {
        self.color = color;
        #[cfg(feature = "colormaps")]
        {
            self.colormap = None;
            self.color_by_speed = false;
        }
        self
    }

    /// Colors streamlines by local flow speed using `colormap`.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn color_by_speed(mut self, colormap: Colormap) -> Self {
        self.colormap = Some(colormap);
        self.color_by_speed = true;
        self
    }

    /// Sets an explicit [`ColorNorm`] for speed coloring.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Modulates stroke width proportionally to local speed.
    #[inline]
    #[must_use]
    pub const fn linewidth_by_speed(mut self, enable: bool) -> Self {
        self.linewidth_by_speed = enable;
        self
    }

    /// Sets base stroke width in UI points (default `1.5`).
    #[inline]
    #[must_use]
    pub fn stroke_width(mut self, width: f32) -> Self {
        self.stroke_width = width.max(0.5);
        self
    }

    /// Sets spacing in UI points between directional arrowheads along each streamline (default `85.0`).
    #[inline]
    #[must_use]
    pub fn arrow_spacing_px(mut self, spacing: f32) -> Self {
        self.arrow_spacing_px = spacing.max(20.0);
        self
    }

    /// Builds a matching [`Colorbar`] when speed-colormapped.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn colorbar(&self) -> Option<Colorbar> {
        let cmap = self.colormap?;
        let norm = self.resolved_norm();
        Some(Colorbar::with_norm(cmap, norm))
    }

    #[cfg(feature = "colormaps")]
    fn resolved_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
        }
        ColorNorm::Linear {
            vmin: 0.0,
            vmax: self.max_speed,
        }
    }
}

impl PlotItem for StreamPlot {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.streamlines.is_empty() {
            return;
        }
        let clip = ui.clip_rect();
        #[cfg(feature = "colormaps")]
        let norm = self.resolved_norm();
        let base_w = if self.highlight {
            self.stroke_width * 1.5
        } else {
            self.stroke_width
        };

        for sl in self.streamlines.iter() {
            let sl_rect = transform.rect_from_values(
                &PlotPoint::new(sl.bounds.min()[0], sl.bounds.min()[1]),
                &PlotPoint::new(sl.bounds.max()[0], sl.bounds.max()[1]),
            );
            if !clip.intersects(sl_rect.expand(8.0)) || sl.points.len() < 2 {
                continue;
            }

            let screen_pts: Vec<Pos2> = sl
                .points
                .iter()
                .map(|p| transform.position_from_point(&PlotPoint::new(p[0], p[1])))
                .collect();

            #[cfg(feature = "colormaps")]
            let varied_style = self.color_by_speed || self.linewidth_by_speed;
            #[cfg(not(feature = "colormaps"))]
            let varied_style = self.linewidth_by_speed;

            if !varied_style {
                shapes.push(Shape::line(screen_pts.clone(), Stroke::new(base_w, self.color)));
            } else {
                for i in 0..(screen_pts.len() - 1) {
                    let spd = 0.5 * (sl.speeds[i] + sl.speeds[i + 1]);
                    #[cfg(feature = "colormaps")]
                    let seg_col = if self.color_by_speed {
                        let t = norm.normalize(spd).unwrap_or(0.5);
                        self.colormap.unwrap_or(Colormap::Viridis).sample(t)
                    } else {
                        self.color
                    };
                    #[cfg(not(feature = "colormaps"))]
                    let seg_col = self.color;

                    let seg_w = if self.linewidth_by_speed {
                        base_w * (0.6 + 1.4 * (spd / self.max_speed.max(1e-9)).clamp(0.0, 1.0) as f32)
                    } else {
                        base_w
                    };
                    shapes.push(Shape::line_segment(
                        [screen_pts[i], screen_pts[i + 1]],
                        Stroke::new(seg_w, seg_col),
                    ));
                }
            }

            // Place directional arrowheads at `arrow_spacing_px` intervals.
            let mut accum = self.arrow_spacing_px * 0.5;
            for i in 0..(screen_pts.len() - 1) {
                let p0 = screen_pts[i];
                let p1 = screen_pts[i + 1];
                let seg_len = p0.distance(p1);
                if seg_len < 1e-3 {
                    continue;
                }
                accum += seg_len;
                if accum >= self.arrow_spacing_px {
                    accum = 0.0;
                    let mid = p0.lerp(p1, 0.5);
                    if !clip.contains(mid) {
                        continue;
                    }
                    let dir = (p1 - p0) / seg_len;
                    let perp = vec2(-dir.y, dir.x);
                    let spd = 0.5 * (sl.speeds[i] + sl.speeds[i + 1]);
                    #[cfg(feature = "colormaps")]
                    let col = if self.color_by_speed {
                        let t = norm.normalize(spd).unwrap_or(0.5);
                        self.colormap.unwrap_or(Colormap::Viridis).sample(t)
                    } else {
                        let _ = spd;
                        self.color
                    };
                    #[cfg(not(feature = "colormaps"))]
                    let col = {
                        let _ = spd;
                        self.color
                    };
                    let tip = mid + dir * 4.5;
                    let left = mid - dir * 3.5 + perp * 3.2;
                    let right = mid - dir * 3.5 - perp * 3.2;
                    shapes.push(Shape::convex_polygon(
                        vec![tip, left, right],
                        col,
                        Stroke::NONE,
                    ));
                }
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        #[cfg(feature = "colormaps")]
        if let Some(cmap) = self.colormap {
            return cmap.sample(0.6);
        }
        self.color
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

    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }

    fn bounds(&self) -> PlotBounds {
        self.bounds
    }

    fn find_closest(&self, _point: Pos2, _transform: &PlotTransform) -> Option<ClosestElem> {
        None
    }

    fn on_hover(
        &self,
        _plot_area_response: &egui::Response,
        _elem: ClosestElem,
        _shapes: &mut Vec<Shape>,
        _cursors: &mut Vec<Cursor>,
        _plot: &PlotConfig<'_>,
        _label_formatter: Option<&LabelFormatterFn<'_>>,
    ) {
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

fn push_batched_arrow(
    mesh: &mut Mesh,
    tail: Pos2,
    tip: Pos2,
    half_w: f32,
    head_len: f32,
    head_half_w: f32,
    color: Color32,
) {
    let delta = tip - tail;
    let total = delta.length();
    if total <= 1e-4 {
        return;
    }
    let dir = delta / total;
    let perp = vec2(-dir.y, dir.x);
    let neck = tip - dir * head_len;

    if (neck - tail).length_sq() > 0.25 {
        let b = mesh.vertices.len() as u32;
        mesh.colored_vertex(tail + perp * half_w, color);
        mesh.colored_vertex(neck + perp * half_w, color);
        mesh.colored_vertex(neck - perp * half_w, color);
        mesh.colored_vertex(tail - perp * half_w, color);
        mesh.add_triangle(b, b + 1, b + 2);
        mesh.add_triangle(b, b + 2, b + 3);
    }

    let h = mesh.vertices.len() as u32;
    mesh.colored_vertex(tip, color);
    mesh.colored_vertex(neck + perp * head_half_w, color);
    mesh.colored_vertex(neck - perp * head_half_w, color);
    mesh.add_triangle(h, h + 1, h + 2);
}

fn sample_velocity_bilinear(
    x_coords: &[f64],
    y_coords: &[f64],
    u_grid: &GridBuffer,
    v_grid: &GridBuffer,
    x: f64,
    y: f64,
) -> Option<(f64, f64)> {
    let cols = x_coords.len();
    let rows = y_coords.len();
    if cols < 2 || rows < 2 {
        return None;
    }
    let x_asc = x_coords[cols - 1] > x_coords[0];
    let y_asc = y_coords[rows - 1] > y_coords[0];
    let (c, tx) = locate_coord_fraction(x_coords, x_asc, x)?;
    let (r, ty) = locate_coord_fraction(y_coords, y_asc, y)?;

    let u00 = u_grid.get(r, c)?;
    let u10 = u_grid.get(r, c + 1)?;
    let u01 = u_grid.get(r + 1, c)?;
    let u11 = u_grid.get(r + 1, c + 1)?;
    let v00 = v_grid.get(r, c)?;
    let v10 = v_grid.get(r, c + 1)?;
    let v01 = v_grid.get(r + 1, c)?;
    let v11 = v_grid.get(r + 1, c + 1)?;
    if !(u00.is_finite()
        && u10.is_finite()
        && u01.is_finite()
        && u11.is_finite()
        && v00.is_finite()
        && v10.is_finite()
        && v01.is_finite()
        && v11.is_finite())
    {
        return None;
    }
    let u = (1.0 - ty) * ((1.0 - tx) * u00 + tx * u10) + ty * ((1.0 - tx) * u01 + tx * u11);
    let v = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11);
    Some((u, v))
}

fn locate_coord_fraction(coords: &[f64], ascending: bool, val: f64) -> Option<(usize, f64)> {
    let n = coords.len();
    if n < 2 || !val.is_finite() {
        return None;
    }
    let (i, span) = if ascending {
        if val < coords[0] || val > coords[n - 1] {
            return None;
        }
        let i = coords.partition_point(|&c| c <= val).saturating_sub(1).min(n - 2);
        (i, coords[i + 1] - coords[i])
    } else {
        if val > coords[0] || val < coords[n - 1] {
            return None;
        }
        let i = coords.partition_point(|&c| c >= val).saturating_sub(1).min(n - 2);
        (i, coords[i + 1] - coords[i])
    };
    let t = if span.abs() > 1e-15 {
        ((val - coords[i]) / span).clamp(0.0, 1.0)
    } else {
        0.5
    };
    Some((i, t))
}
