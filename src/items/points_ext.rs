use core::hash::{Hash, Hasher};
use std::collections::hash_map::DefaultHasher;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Id, Mesh, Pos2, Shape, Stroke, Ui, pos2};
#[cfg(feature = "colormaps")]
use egui::{ColorImage, Rect, TextureHandle, TextureOptions};
use egui_plot::{
    ItemId, MarkerShape, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform,
};

#[cfg(feature = "colormaps")]
use crate::color::{ColorNorm, Colormap};
use crate::data::{DIRECT_POINTS, SeriesBuffer, ViewKey, decimate_scatter};

const DEFAULT_POINT_COLOR: Color32 = Color32::from_rgb(0, 114, 189);
const MAX_MARKERS_PER_MESH: usize = 8_192;

const HEX_6: [(f32, f32); 6] = [
    (1.0, 0.0),
    (0.5, 0.866_025_4),
    (-0.5, 0.866_025_4),
    (-1.0, 0.0),
    (-0.5, -0.866_025_4),
    (0.5, -0.866_025_4),
];

const OCT_8: [(f32, f32); 8] = [
    (1.0, 0.0),
    (std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2),
    (0.0, 1.0),
    (-std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2),
    (-1.0, 0.0),
    (-std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2),
    (0.0, -1.0),
    (std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2),
];

const DEC_10: [(f32, f32); 10] = [
    (1.0, 0.0),
    (0.809_017, 0.587_785_24),
    (0.309_017, 0.951_056_54),
    (-0.309_017, 0.951_056_54),
    (-0.809_017, 0.587_785_24),
    (-1.0, 0.0),
    (-0.809_017, -0.587_785_24),
    (-0.309_017, -0.951_056_54),
    (0.309_017, -0.951_056_54),
    (0.809_017, -0.587_785_24),
];

#[inline]
fn push_circle_fan(mesh: &mut Mesh, center: Pos2, r: f32, color: Color32, lut: &[(f32, f32)]) {
    let base = mesh.vertices.len() as u32;
    for &(cos, sin) in lut {
        mesh.colored_vertex(pos2(center.x + r * cos, center.y + r * sin), color);
    }
    for k in 1..(lut.len() as u32 - 1) {
        mesh.add_triangle(base, base + k, base + k + 1);
    }
}

#[derive(Clone, PartialEq, Eq)]
struct PointsCacheKey {
    view_key: ViewKey,
    style_hash: u64,
}

#[derive(Clone)]
struct CachedPointShapes {
    key: PointsCacheKey,
    shapes: Arc<Vec<Shape>>,
}

/// Extended scatter plot counterpart to [`egui_plot::Points`].
///
/// Adds:
/// - Retained [`SeriesBuffer`] storage (zero per-frame `PlotPoints` conversion),
/// - Per-point color (`colors` or scalar `color_values` + [`Colormap`]/[`ColorNorm`]) and per-point `radii`,
/// - Viewport frustum culling and batched [`Mesh`] emission for filled markers,
/// - Optional screen-cell LOD decimation for uniform-style dense clouds.
#[derive(Clone)]
pub struct PointsExt {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    series: SeriesBuffer,
    color: Color32,
    colors: Option<Arc<[Color32]>>,
    radius: f32,
    radii: Option<Arc<[f32]>>,
    shape: MarkerShape,
    filled: bool,
    decimate: bool,
}

impl PointsExt {
    /// Creates a new [`PointsExt`] from a retained [`SeriesBuffer`].
    #[must_use]
    pub fn new(name: impl Into<String>, series: SeriesBuffer) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            series,
            color: DEFAULT_POINT_COLOR,
            colors: None,
            radius: 3.0,
            radii: None,
            shape: MarkerShape::Circle,
            filled: true,
            decimate: true,
        }
    }

    /// Convenience constructor from owned `x` and `y` vectors.
    #[must_use]
    pub fn from_vecs(name: impl Into<String>, x: Vec<f64>, y: Vec<f64>) -> Self {
        Self::new(name, SeriesBuffer::from_vecs(x, y))
    }

    /// Sets a uniform marker color.
    #[inline]
    #[must_use]
    pub fn color(mut self, color: impl Into<Color32>) -> Self {
        self.color = color.into();
        self.colors = None;
        self
    }

    /// Sets explicit per-point marker colors.
    #[inline]
    #[must_use]
    pub fn colors(mut self, colors: Arc<[Color32]>) -> Self {
        self.colors = Some(colors);
        self
    }

    /// Maps scalar values through a [`Colormap`] and [`ColorNorm`] to per-point colors.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn color_values(mut self, values: &[f64], colormap: Colormap, norm: &ColorNorm) -> Self {
        let mapped: Vec<Color32> = values
            .iter()
            .map(|&v| match norm.normalize(v) {
                Some(t) => colormap.sample(t),
                None => Color32::TRANSPARENT,
            })
            .collect();
        self.colors = Some(Arc::from(mapped));
        self
    }

    /// Sets a uniform marker radius in UI points.
    #[inline]
    #[must_use]
    pub fn radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self.radii = None;
        self
    }

    /// Sets explicit per-point marker radii in UI points (useful for bubble plots).
    #[inline]
    #[must_use]
    pub fn radii(mut self, radii: Arc<[f32]>) -> Self {
        self.radii = Some(radii);
        self
    }

    /// Sets area-proportional bubble radii mapped from scalar `values` into `[min_radius, max_radius]`.
    #[must_use]
    pub fn size_values(mut self, values: &[f64], min_radius: f32, max_radius: f32) -> Self {
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for &v in values {
            if v.is_finite() {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
        }
        let span = if vmax > vmin { vmax - vmin } else { 1.0 };
        let mapped: Vec<f32> = values
            .iter()
            .map(|&v| {
                if !v.is_finite() || !vmin.is_finite() {
                    min_radius
                } else {
                    let t = ((v - vmin) / span).clamp(0.0, 1.0).sqrt() as f32;
                    min_radius + (max_radius - min_radius) * t
                }
            })
            .collect();
        self.radii = Some(Arc::from(mapped));
        self
    }

    /// Sets the marker shape.
    #[inline]
    #[must_use]
    pub const fn shape(mut self, shape: MarkerShape) -> Self {
        self.shape = shape;
        self
    }

    /// Sets whether markers are filled (`true`) or outlined (`false`).
    #[inline]
    #[must_use]
    pub const fn filled(mut self, filled: bool) -> Self {
        self.filled = filled;
        self
    }

    /// Enables or disables screen-cell decimation for large uniform-style clouds.
    #[inline]
    #[must_use]
    pub const fn decimate(mut self, enabled: bool) -> Self {
        self.decimate = enabled;
        self
    }

    /// Sets an explicit [`ItemId`].
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    fn batchable_filled(&self) -> bool {
        self.filled
            && matches!(
                self.shape,
                MarkerShape::Circle
                    | MarkerShape::Square
                    | MarkerShape::Diamond
                    | MarkerShape::Up
                    | MarkerShape::Down
                    | MarkerShape::Left
                    | MarkerShape::Right
            )
    }

    fn append_marker_to_mesh(&self, mesh: &mut Mesh, center: Pos2, r: f32, color: Color32) {
        let base = mesh.vertices.len() as u32;
        match self.shape {
            MarkerShape::Square => {
                let s = r / std::f32::consts::SQRT_2;
                mesh.colored_vertex(pos2(center.x - s, center.y - s), color);
                mesh.colored_vertex(pos2(center.x + s, center.y - s), color);
                mesh.colored_vertex(pos2(center.x + s, center.y + s), color);
                mesh.colored_vertex(pos2(center.x - s, center.y + s), color);
                mesh.add_triangle(base, base + 1, base + 2);
                mesh.add_triangle(base, base + 2, base + 3);
            }
            MarkerShape::Diamond => {
                mesh.colored_vertex(pos2(center.x, center.y - r), color);
                mesh.colored_vertex(pos2(center.x + r, center.y), color);
                mesh.colored_vertex(pos2(center.x, center.y + r), color);
                mesh.colored_vertex(pos2(center.x - r, center.y), color);
                mesh.add_triangle(base, base + 1, base + 2);
                mesh.add_triangle(base, base + 2, base + 3);
            }
            MarkerShape::Up => {
                let h = 0.5 * 3_f32.sqrt() * r;
                mesh.colored_vertex(pos2(center.x, center.y - r), color);
                mesh.colored_vertex(pos2(center.x + h, center.y + 0.5 * r), color);
                mesh.colored_vertex(pos2(center.x - h, center.y + 0.5 * r), color);
                mesh.add_triangle(base, base + 1, base + 2);
            }
            MarkerShape::Down => {
                let h = 0.5 * 3_f32.sqrt() * r;
                mesh.colored_vertex(pos2(center.x, center.y + r), color);
                mesh.colored_vertex(pos2(center.x - h, center.y - 0.5 * r), color);
                mesh.colored_vertex(pos2(center.x + h, center.y - 0.5 * r), color);
                mesh.add_triangle(base, base + 1, base + 2);
            }
            MarkerShape::Left => {
                let h = 0.5 * 3_f32.sqrt() * r;
                mesh.colored_vertex(pos2(center.x - r, center.y), color);
                mesh.colored_vertex(pos2(center.x + 0.5 * r, center.y - h), color);
                mesh.colored_vertex(pos2(center.x + 0.5 * r, center.y + h), color);
                mesh.add_triangle(base, base + 1, base + 2);
            }
            MarkerShape::Right => {
                let h = 0.5 * 3_f32.sqrt() * r;
                mesh.colored_vertex(pos2(center.x + r, center.y), color);
                mesh.colored_vertex(pos2(center.x - 0.5 * r, center.y + h), color);
                mesh.colored_vertex(pos2(center.x - 0.5 * r, center.y - h), color);
                mesh.add_triangle(base, base + 1, base + 2);
            }
            _ => {
                let lut: &[(f32, f32)] = if r <= 3.5 {
                    &HEX_6
                } else if r <= 7.5 {
                    &OCT_8
                } else {
                    &DEC_10
                };
                push_circle_fan(mesh, center, r, color, lut);
            }
        }
    }

    fn push_unbatched_marker(&self, shapes: &mut Vec<Shape>, center: Pos2, r: f32, color: Color32) {
        let stroke = Stroke::new((r / 5.0).max(1.0), color);
        let s = r / std::f32::consts::SQRT_2;
        let h = 0.5 * 3_f32.sqrt() * r;
        match self.shape {
            MarkerShape::Circle => shapes.push(Shape::circle_stroke(center, r, stroke)),
            MarkerShape::Square => {
                let pts = vec![
                    pos2(center.x - s, center.y - s),
                    pos2(center.x + s, center.y - s),
                    pos2(center.x + s, center.y + s),
                    pos2(center.x - s, center.y + s),
                ];
                shapes.push(Shape::closed_line(pts, stroke));
            }
            MarkerShape::Diamond => {
                let pts = vec![
                    pos2(center.x, center.y - r),
                    pos2(center.x + r, center.y),
                    pos2(center.x, center.y + r),
                    pos2(center.x - r, center.y),
                ];
                shapes.push(Shape::closed_line(pts, stroke));
            }
            MarkerShape::Cross => {
                shapes.push(Shape::line_segment(
                    [pos2(center.x - s, center.y - s), pos2(center.x + s, center.y + s)],
                    stroke,
                ));
                shapes.push(Shape::line_segment(
                    [pos2(center.x + s, center.y - s), pos2(center.x - s, center.y + s)],
                    stroke,
                ));
            }
            MarkerShape::Plus => {
                shapes.push(Shape::line_segment(
                    [pos2(center.x - r, center.y), pos2(center.x + r, center.y)],
                    stroke,
                ));
                shapes.push(Shape::line_segment(
                    [pos2(center.x, center.y - r), pos2(center.x, center.y + r)],
                    stroke,
                ));
            }
            MarkerShape::Asterisk => {
                shapes.push(Shape::line_segment(
                    [pos2(center.x, center.y - r), pos2(center.x, center.y + r)],
                    stroke,
                ));
                shapes.push(Shape::line_segment(
                    [pos2(center.x - h, center.y + 0.5 * r), pos2(center.x + h, center.y - 0.5 * r)],
                    stroke,
                ));
                shapes.push(Shape::line_segment(
                    [pos2(center.x - h, center.y - 0.5 * r), pos2(center.x + h, center.y + 0.5 * r)],
                    stroke,
                ));
            }
            MarkerShape::Up | MarkerShape::Down | MarkerShape::Left | MarkerShape::Right => {
                shapes.push(Shape::circle_stroke(center, r, stroke));
            }
        }
    }
    fn style_hash(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.color.hash(&mut h);
        self.radius.to_bits().hash(&mut h);
        core::mem::discriminant(&self.shape).hash(&mut h);
        self.filled.hash(&mut h);
        self.highlight.hash(&mut h);
        self.decimate.hash(&mut h);
        if let Some(c) = &self.colors {
            (c.as_ptr().addr(), c.len()).hash(&mut h);
        }
        if let Some(r) = &self.radii {
            (r.as_ptr().addr(), r.len()).hash(&mut h);
        }
        h.finish()
    }
}

impl PlotItem for PointsExt {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.series.is_empty() {
            return;
        }
        let bounds = transform.bounds();
        let frame = *transform.frame();
        let view = [bounds.min()[0], bounds.max()[0], bounds.min()[1], bounds.max()[1]];
        let px = [
            frame.width().round().max(1.0) as u32,
            frame.height().round().max(1.0) as u32,
        ];
        let cache_key = PointsCacheKey {
            view_key: ViewKey::new(self.series.generation(), view, px),
            style_hash: self.style_hash(),
        };
        let ctx_id = Id::unique(("egui_plot_ext_points_shapes", self.id.value()));
        if let Some(cached) = ui.ctx().data_mut(|d| d.get_temp::<CachedPointShapes>(ctx_id))
            && cached.key == cache_key
        {
            shapes.extend(cached.shapes.iter().cloned());
            return;
        }

        let scale = if self.highlight { std::f32::consts::SQRT_2 } else { 1.0 };
        let clip = ui.clip_rect().expand(self.radius * scale + 8.0);
        let use_decimate = self.decimate
            && self.colors.is_none()
            && self.radii.is_none()
            && self.series.len() > DIRECT_POINTS;

        let decimated_pts;
        let coords: &[[f64; 2]] = if use_decimate {
            // One kept point per marker-diameter cell: denser cells only stack fully overlapping
            // markers, which costs tessellation time without changing the picture.
            let cell_px = (self.radius * scale * 2.0).max(1.0);
            let cell_w = (frame.width() / cell_px).max(1.0) as u32;
            let cell_h = (frame.height() / cell_px).max(1.0) as u32;
            decimated_pts = decimate_scatter(
                self.series.x(),
                self.series.y(),
                self.series.bounds(),
                view,
                [cell_w, cell_h],
            );
            &decimated_pts
        } else {
            &[]
        };

        let batch = self.batchable_filled();
        let estimated = if use_decimate {
            coords.len()
        } else {
            self.series.len()
        }
        .min(MAX_MARKERS_PER_MESH);
        let mut built: Vec<Shape> = Vec::new();
        let mut mesh = Mesh::default();
        if batch {
            mesh.reserve_vertices(estimated * 6);
            mesh.reserve_triangles(estimated * 4);
        }
        let mut count_in_mesh = 0usize;

        let mut emit = |xv: f64, yv: f64, r: f32, color: Color32| {
            if !xv.is_finite() || !yv.is_finite() || color == Color32::TRANSPARENT {
                return;
            }
            let pos = transform.position_from_point(&PlotPoint::new(xv, yv));
            if !pos.is_finite() || !clip.contains(pos) {
                return;
            }
            if batch {
                self.append_marker_to_mesh(&mut mesh, pos, r * scale, color);
                count_in_mesh += 1;
                if count_in_mesh >= MAX_MARKERS_PER_MESH {
                    built.push(Shape::Mesh(Arc::new(std::mem::take(&mut mesh))));
                    mesh.reserve_vertices(MAX_MARKERS_PER_MESH * 6);
                    mesh.reserve_triangles(MAX_MARKERS_PER_MESH * 4);
                    count_in_mesh = 0;
                }
            } else {
                self.push_unbatched_marker(&mut built, pos, r * scale, color);
            }
        };

        if use_decimate {
            for &[xv, yv] in coords {
                emit(xv, yv, self.radius, self.color);
            }
        } else {
            let xs = self.series.x();
            let ys = self.series.y();
            let colors = self.colors.as_deref();
            let radii = self.radii.as_deref();
            for i in 0..self.series.len() {
                let c = colors.and_then(|v| v.get(i).copied()).unwrap_or(self.color);
                let r = radii.and_then(|v| v.get(i).copied()).unwrap_or(self.radius);
                emit(xs[i], ys[i], r, c);
            }
        }

        if !mesh.vertices.is_empty() {
            built.push(Shape::Mesh(Arc::new(mesh)));
        }

        let built_arc = Arc::new(built);
        ui.ctx().data_mut(|d| {
            d.insert_temp(
                ctx_id,
                CachedPointShapes {
                    key: cache_key,
                    shapes: Arc::clone(&built_arc),
                },
            );
        });
        shapes.extend(built_arc.iter().cloned());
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

    fn allow_hover(&self) -> bool {
        false
    }

    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }

    fn bounds(&self) -> PlotBounds {
        self.series
            .bounds()
            .map_or(PlotBounds::NOTHING, |[xmin, xmax, ymin, ymax]| {
                PlotBounds::from_min_max([xmin, ymin], [xmax, ymax])
            })
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Reduction operator applied per pixel cell in [`DensityScatter`].
#[cfg(feature = "colormaps")]
#[derive(Clone, Debug)]
pub enum DensityReduction {
    /// Point count per cell.
    Count,
    /// Sum of auxiliary scalar `values` per cell.
    Sum(Arc<[f64]>),
    /// Mean of auxiliary scalar `values` per cell.
    Mean(Arc<[f64]>),
    /// Maximum of auxiliary scalar `values` per cell.
    Max(Arc<[f64]>),
}

/// Transfer function mapping aggregated cell values to `[0, 1]` before colormapping.
#[cfg(feature = "colormaps")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum TransferFn {
    /// Linear normalization over `[0, max]`.
    Linear,
    /// Logarithmic `ln(1 + v)` normalization (default; reveals sparse structure alongside peaks).
    #[default]
    Log1p,
    /// Square-root `sqrt(v)` normalization.
    Sqrt,
}

#[cfg(feature = "colormaps")]
#[derive(Clone, PartialEq)]
struct DensityTexKey {
    view_key: ViewKey,
    colormap: Colormap,
    transfer: TransferFn,
    reduction_kind: u8,
}

#[cfg(feature = "colormaps")]
#[derive(Clone)]
struct CachedDensityTex {
    key: DensityTexKey,
    texture: TextureHandle,
    rebuilds: u64,
}

/// Datashader-style rasterized scatter plot for 1M–50M points without overplotting.
///
/// Aggregates visible points on an offscreen pixel grid (`O(N)` single pass) and caches the
/// resulting GPU [`TextureHandle`] per `(generation, view_bounds, pixel_size)`.
#[cfg(feature = "colormaps")]
pub struct DensityScatter {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    series: SeriesBuffer,
    reduction: DensityReduction,
    transfer: TransferFn,
    colormap: Colormap,
    max_resolution: [usize; 2],
}

#[cfg(feature = "colormaps")]
impl DensityScatter {
    /// Creates a new [`DensityScatter`] over a retained [`SeriesBuffer`].
    #[must_use]
    pub fn new(name: impl Into<String>, series: SeriesBuffer) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            series,
            reduction: DensityReduction::Count,
            transfer: TransferFn::Log1p,
            colormap: Colormap::Inferno,
            max_resolution: [512, 512],
        }
    }

    /// Sets the per-pixel [`DensityReduction`] (`Count`, `Sum`, `Mean`, `Max`).
    #[inline]
    #[must_use]
    pub fn reduction(mut self, reduction: DensityReduction) -> Self {
        self.reduction = reduction;
        self
    }

    /// Sets the [`TransferFn`] applied before colormapping.
    #[inline]
    #[must_use]
    pub const fn transfer(mut self, transfer: TransferFn) -> Self {
        self.transfer = transfer;
        self
    }

    /// Sets the [`Colormap`].
    #[inline]
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Caps the offscreen rasterization grid `[width, height]` (default `[512, 512]`).
    #[inline]
    #[must_use]
    pub fn max_resolution(mut self, res: [usize; 2]) -> Self {
        self.max_resolution = [res[0].clamp(16, 2048), res[1].clamp(16, 2048)];
        self
    }

    /// Sets an explicit [`ItemId`] for persistent texture caching.
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Queries how many times the density texture has been rebuilt in `ctx` (useful in tests).
    #[must_use]
    pub fn texture_rebuilds(ctx: &egui::Context, id: impl Hash) -> Option<u64> {
        let item_id = ItemId::new(id);
        let ctx_id = Id::unique(("egui_plot_ext_density", item_id.value()));
        ctx.data(|d| d.get_temp::<CachedDensityTex>(ctx_id).map(|c| c.rebuilds))
    }

    fn reduction_discriminant(&self) -> u8 {
        match &self.reduction {
            DensityReduction::Count => 0,
            DensityReduction::Sum(_) => 1,
            DensityReduction::Mean(_) => 2,
            DensityReduction::Max(_) => 3,
        }
    }

    fn rasterize(&self, view: [f64; 4], res: [usize; 2]) -> ColorImage {
        let [w, h] = res;
        let [x0, x1, y0, y1] = view;
        let len = self.series.len();
        let xs = self.series.x();
        let ys = self.series.y();

        let mut accum = vec![0.0_f64; w * h];
        let mut counts = vec![0_u32; w * h];
        if matches!(self.reduction, DensityReduction::Max(_)) {
            accum.fill(f64::NEG_INFINITY);
        }

        if x1 > x0 && y1 > y0 {
            let inv_dx = (w - 1) as f64 / (x1 - x0);
            let inv_dy = (h - 1) as f64 / (y1 - y0);
            for i in 0..len {
                let (xv, yv) = (xs[i], ys[i]);
                if !(xv >= x0 && xv <= x1 && yv >= y0 && yv <= y1) {
                    continue;
                }
                let cx = (((xv - x0) * inv_dx) as usize).min(w - 1);
                let cy_bottom = (((yv - y0) * inv_dy) as usize).min(h - 1);
                let cy = h - 1 - cy_bottom;
                let cell = cy * w + cx;

                match &self.reduction {
                    DensityReduction::Count => {
                        counts[cell] = counts[cell].saturating_add(1);
                    }
                    DensityReduction::Sum(vals) | DensityReduction::Mean(vals) => {
                        if let Some(&v) = vals.get(i)
                            && v.is_finite()
                        {
                            accum[cell] += v;
                            counts[cell] = counts[cell].saturating_add(1);
                        }
                    }
                    DensityReduction::Max(vals) => {
                        if let Some(&v) = vals.get(i)
                            && v.is_finite()
                        {
                            accum[cell] = accum[cell].max(v);
                            counts[cell] = counts[cell].saturating_add(1);
                        }
                    }
                }
            }
        }

        let mut scalar = vec![f64::NAN; w * h];
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for idx in 0..(w * h) {
            if counts[idx] == 0 {
                continue;
            }
            let raw = match &self.reduction {
                DensityReduction::Count => counts[idx] as f64,
                DensityReduction::Sum(_) | DensityReduction::Max(_) => accum[idx],
                DensityReduction::Mean(_) => accum[idx] / counts[idx] as f64,
            };
            let v = match self.transfer {
                TransferFn::Linear => raw,
                TransferFn::Log1p => raw.max(0.0).ln_1p(),
                TransferFn::Sqrt => raw.max(0.0).sqrt(),
            };
            if v.is_finite() {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
                scalar[idx] = v;
            }
        }

        let mut rgba = vec![0u8; w * h * 4];
        let lut = self.colormap.lut(256);
        let span = if vmax > vmin { vmax - vmin } else { 1.0 };
        let base = if vmax > vmin { vmin } else { vmin - 0.5 };
        for (idx, &v) in scalar.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let t = ((v - base) / span).clamp(0.0, 1.0);
            let c = lut[(t * 255.0).round() as usize];
            rgba[idx * 4..idx * 4 + 4].copy_from_slice(&c.to_array());
        }
        ColorImage::from_rgba_unmultiplied([w, h], &rgba)
    }
}

#[cfg(feature = "colormaps")]
impl PlotItem for DensityScatter {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.series.is_empty() {
            return;
        }
        let b = transform.bounds();
        let frame = *transform.frame();
        let view = [b.min()[0], b.max()[0], b.min()[1], b.max()[1]];
        let res = [
            (frame.width().round().max(1.0) as usize).min(self.max_resolution[0]),
            (frame.height().round().max(1.0) as usize).min(self.max_resolution[1]),
        ];
        let key = DensityTexKey {
            view_key: ViewKey::new(
                self.series.generation(),
                view,
                [res[0] as u32, res[1] as u32],
            ),
            colormap: self.colormap,
            transfer: self.transfer,
            reduction_kind: self.reduction_discriminant(),
        };

        let ctx_id = Id::unique(("egui_plot_ext_density", self.id.value()));
        let texture = if let Some(cached) = ui.ctx().data_mut(|d| d.get_temp::<CachedDensityTex>(ctx_id))
            && cached.key == key
        {
            cached.texture
        } else {
            let image = self.rasterize(view, res);
            let prev = ui.ctx().data_mut(|d| d.get_temp::<CachedDensityTex>(ctx_id));
            let (tex, rebuilds) = if let Some(mut old) = prev {
                old.texture.set(image, TextureOptions::NEAREST);
                (old.texture, old.rebuilds + 1)
            } else {
                let t = ui.ctx().load_texture(
                    format!("density-scatter-{}", self.id.value()),
                    image,
                    TextureOptions::NEAREST,
                );
                (t, 1)
            };
            ui.ctx().data_mut(|d| {
                d.insert_temp(
                    ctx_id,
                    CachedDensityTex {
                        key,
                        texture: tex.clone(),
                        rebuilds,
                    },
                );
            });
            tex
        };

        let screen_rect = transform.rect_from_values(
            &PlotPoint::new(view[0], view[2]),
            &PlotPoint::new(view[1], view[3]),
        );
        let mut mesh = Mesh::with_texture(texture.id());
        mesh.add_rect_with_uv(
            screen_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        shapes.push(Shape::mesh(mesh));
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.colormap.sample(0.75)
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
            .map_or(PlotBounds::NOTHING, |[xmin, xmax, ymin, ymax]| {
                PlotBounds::from_min_max([xmin, ymin], [xmax, ymax])
            })
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}
