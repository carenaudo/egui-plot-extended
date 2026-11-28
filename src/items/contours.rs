use core::hash::Hash;
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI};
use std::ops::RangeInclusive;
use std::sync::Arc;

#[cfg(feature = "colormaps")]
use egui::{ColorImage, Id, Mesh, Rect, TextureHandle, TextureOptions, pos2};
use egui::{Align2, Color32, FontId, Pos2, Shape, Stroke, Ui, epaint::TextShape};
use egui_plot::{
    ClosestElem, Cursor, ItemId, LabelFormatterFn, PlotBounds, PlotConfig, PlotGeometry, PlotItem,
    PlotItemBase, PlotPoint, PlotTransform,
};

#[cfg(feature = "colormaps")]
use crate::color::{ColorNorm, Colorbar, Colormap};
use crate::data::GridBuffer;

/// Level selection strategy for [`Contour`] and [`ContourF`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ContourLevels {
    /// Choose `count` evenly spaced levels inside the grid's finite `[min, max]` range.
    Count(usize),
    /// Use caller-supplied threshold levels (automatically sorted in ascending order).
    Explicit(Vec<f64>),
}

impl Default for ContourLevels {
    fn default() -> Self {
        Self::Count(8)
    }
}

/// Tail extension behavior for filled contour intervals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ContourExtend {
    /// Fill only intervals `[levels[i], levels[i + 1]]`.
    #[default]
    Neither,
    /// Include values strictly below `levels[0]`.
    Min,
    /// Include values strictly above `*levels.last()`.
    Max,
    /// Include both tails outside `[levels[0], *levels.last()]`.
    Both,
}

/// Inline rotated contour label configuration (`plt.clabel`).
#[derive(Clone)]
pub struct ClabelConfig {
    /// Minimum arc-length spacing in UI points between placed labels on the same polyline.
    pub min_spacing_px: f32,
    /// Font size in UI points.
    pub font_size: f32,
    /// Horizontal margin carved out of the isoline around each placed label (px).
    pub padding_px: f32,
    /// Value formatter for the isoline level.
    pub formatter: Arc<dyn Fn(f64) -> String + Send + Sync>,
}

impl Default for ClabelConfig {
    fn default() -> Self {
        Self {
            min_spacing_px: 120.0,
            font_size: 11.0,
            padding_px: 4.0,
            formatter: Arc::new(|v| format!("{v:.2}")),
        }
    }
}

/// Extracted continuous isoline polyline for one contour level.
#[derive(Clone, Debug, PartialEq)]
pub struct ContourPolyline {
    /// Scalar level value.
    pub level: f64,
    /// Ordered `[x, y]` vertices along the isoline.
    pub points: Vec<[f64; 2]>,
}

/// Triangulated polygons for one scalar band `[low, high]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ContourBandTriangles {
    /// Index of the band in the resolved level list.
    pub level_idx: usize,
    /// Lower band bound (`f64::NEG_INFINITY` for [`ContourExtend::Min`] / `Both` lower tail).
    pub low: f64,
    /// Upper band bound (`f64::INFINITY` for [`ContourExtend::Max`] / `Both` upper tail).
    pub high: f64,
    /// Disjoint CCW/CW triangles covering this band inside finite cells.
    pub triangles: Vec<[[f64; 2]; 3]>,
}

/// Resolves finite ascending contour threshold levels from `grid` and `strategy`.
#[must_use]
pub fn resolve_contour_levels(grid: &GridBuffer, strategy: &ContourLevels) -> Vec<f64> {
    match strategy {
        ContourLevels::Explicit(v) => {
            let mut out: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
            out.sort_by(f64::total_cmp);
            out.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            out
        }
        ContourLevels::Count(count) => {
            let n = (*count).max(1);
            let Some((vmin, vmax)) = grid.min_max() else {
                return Vec::new();
            };
            if (vmax - vmin).abs() <= 1e-12 {
                return vec![vmin];
            }
            if n == 1 {
                return vec![0.5 * (vmin + vmax)];
            }
            (0..n)
                .map(|i| vmin + (i as f64 + 1.0) / (n as f64 + 1.0) * (vmax - vmin))
                .collect()
        }
    }
}

/// Extracts stitched isoline polylines via exact bilinear-center 4-triangle cell decomposition.
///
/// Resolving saddle cells against the bilinear cell midpoint `(x_mid, y_mid, z_avg)` ensures
/// that [`extract_contours`] and [`extract_contour_bands`] agree everywhere without cracks.
#[must_use]
pub fn extract_contours(
    x_coords: &[f64],
    y_coords: &[f64],
    grid: &GridBuffer,
    levels: &[f64],
) -> Vec<ContourPolyline> {
    let rows = grid.rows();
    let cols = grid.cols();
    if rows < 2 || cols < 2 || x_coords.len() != cols || y_coords.len() != rows || levels.is_empty()
    {
        return Vec::new();
    }

    let values = grid.values();
    let (vmin, vmax) = grid.min_max().unwrap_or((0.0, 1.0));
    let eps = (vmax - vmin).abs().max(1.0) * 1e-11;

    let mut out = Vec::new();
    for &level in levels {
        if !level.is_finite() {
            continue;
        }
        let mut segments: Vec<([f64; 2], [f64; 2])> = Vec::new();

        for r in 0..(rows - 1) {
            let y0 = y_coords[r];
            let y1 = y_coords[r + 1];
            let yc = 0.5 * (y0 + y1);
            for c in 0..(cols - 1) {
                let x0 = x_coords[c];
                let x1 = x_coords[c + 1];
                let xc = 0.5 * (x0 + x1);

                let z00 = values[r * cols + c];
                let z10 = values[r * cols + c + 1];
                let z11 = values[(r + 1) * cols + c + 1];
                let z01 = values[(r + 1) * cols + c];
                if !(z00.is_finite() && z10.is_finite() && z11.is_finite() && z01.is_finite()) {
                    continue;
                }
                let cell_min = z00.min(z10).min(z11).min(z01);
                let cell_max = z00.max(z10).max(z11).max(z01);
                if level < cell_min - eps || level > cell_max + eps {
                    continue;
                }

                let zc = 0.25 * (z00 + z10 + z11 + z01);
                let p00 = [x0, y0, nudge_from_level(z00, level, eps)];
                let p10 = [x1, y0, nudge_from_level(z10, level, eps)];
                let p11 = [x1, y1, nudge_from_level(z11, level, eps)];
                let p01 = [x0, y1, nudge_from_level(z01, level, eps)];
                let pc = [xc, yc, nudge_from_level(zc, level, eps)];

                for tri in [
                    [p00, p10, pc],
                    [p10, p11, pc],
                    [p11, p01, pc],
                    [p01, p00, pc],
                ] {
                    if let Some(seg) = triangle_isoline_segment(tri, level) {
                        segments.push(seg);
                    }
                }
            }
        }

        if !segments.is_empty() {
            let polylines = stitch_segments(&segments);
            for pts in polylines {
                if pts.len() >= 2 {
                    out.push(ContourPolyline { level, points: pts });
                }
            }
        }
    }

    out
}

/// Extracts filled contour band triangles (`[low, high]`) using the same bilinear-center decomposition.
#[must_use]
pub fn extract_contour_bands(
    x_coords: &[f64],
    y_coords: &[f64],
    grid: &GridBuffer,
    levels: &[f64],
    extend: ContourExtend,
) -> Vec<ContourBandTriangles> {
    let rows = grid.rows();
    let cols = grid.cols();
    if rows < 2 || cols < 2 || x_coords.len() != cols || y_coords.len() != rows {
        return Vec::new();
    }

    let mut band_bounds: Vec<(f64, f64)> = Vec::new();
    if levels.is_empty() {
        return Vec::new();
    }
    if matches!(extend, ContourExtend::Min | ContourExtend::Both) {
        band_bounds.push((f64::NEG_INFINITY, levels[0]));
    }
    for w in levels.windows(2) {
        band_bounds.push((w[0], w[1]));
    }
    if matches!(extend, ContourExtend::Max | ContourExtend::Both) {
        band_bounds.push((*levels.last().unwrap(), f64::INFINITY));
    }
    if band_bounds.is_empty() && levels.len() == 1 {
        band_bounds.push((f64::NEG_INFINITY, levels[0]));
        band_bounds.push((levels[0], f64::INFINITY));
    }

    let mut bands: Vec<ContourBandTriangles> = band_bounds
        .iter()
        .enumerate()
        .map(|(level_idx, &(low, high))| ContourBandTriangles {
            level_idx,
            low,
            high,
            triangles: Vec::new(),
        })
        .collect();

    let values = grid.values();
    for r in 0..(rows - 1) {
        let y0 = y_coords[r];
        let y1 = y_coords[r + 1];
        let yc = 0.5 * (y0 + y1);
        for c in 0..(cols - 1) {
            let x0 = x_coords[c];
            let x1 = x_coords[c + 1];
            let xc = 0.5 * (x0 + x1);

            let z00 = values[r * cols + c];
            let z10 = values[r * cols + c + 1];
            let z11 = values[(r + 1) * cols + c + 1];
            let z01 = values[(r + 1) * cols + c];
            if !(z00.is_finite() && z10.is_finite() && z11.is_finite() && z01.is_finite()) {
                continue;
            }
            let cell_min = z00.min(z10).min(z11).min(z01);
            let cell_max = z00.max(z10).max(z11).max(z01);
            let zc = 0.25 * (z00 + z10 + z11 + z01);

            let sub_tris = [
                [[x0, y0, z00], [x1, y0, z10], [xc, yc, zc]],
                [[x1, y0, z10], [x1, y1, z11], [xc, yc, zc]],
                [[x1, y1, z11], [x0, y1, z01], [xc, yc, zc]],
                [[x0, y1, z01], [x0, y0, z00], [xc, yc, zc]],
            ];

            for band in &mut bands {
                if cell_max < band.low || cell_min > band.high {
                    continue;
                }
                for tri in sub_tris {
                    clip_triangle_band(tri, band.low, band.high, &mut band.triangles);
                }
            }
        }
    }

    bands
}

/// Contour isoline [`PlotItem`] with optional rotated & line-masked `clabel`s.
#[derive(Clone)]
pub struct Contour {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    bounds: PlotBounds,
    polylines: Arc<Vec<ContourPolyline>>,
    stroke_width: f32,
    fixed_color: Color32,
    #[cfg(feature = "colormaps")]
    colormap: Option<Colormap>,
    #[cfg(feature = "colormaps")]
    norm: Option<ColorNorm>,
    #[cfg(feature = "colormaps")]
    level_range: (f64, f64),
    clabels: Option<ClabelConfig>,
}

impl Contour {
    /// Extracts contour isolines for `(x_coords, y_coords, grid)` and builds a [`Contour`] item.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        x_coords: &[f64],
        y_coords: &[f64],
        grid: &GridBuffer,
        levels: ContourLevels,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let resolved = resolve_contour_levels(grid, &levels);
        let polylines = Arc::new(extract_contours(x_coords, y_coords, grid, &resolved));
        let bounds = grid_coords_bounds(x_coords, y_coords);
        #[cfg(feature = "colormaps")]
        let level_range = (
            resolved.first().copied().unwrap_or(0.0),
            resolved.last().copied().unwrap_or(1.0),
        );
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            bounds,
            polylines,
            stroke_width: 1.5,
            fixed_color: Color32::from_rgb(35, 35, 35),
            #[cfg(feature = "colormaps")]
            colormap: None,
            #[cfg(feature = "colormaps")]
            norm: None,
            #[cfg(feature = "colormaps")]
            level_range,
            clabels: None,
        }
    }

    /// Creates a [`Contour`] on unit cell-center coordinates `0..cols` x `0..rows`.
    #[must_use]
    pub fn from_grid(name: impl Into<String>, grid: &GridBuffer, levels: ContourLevels) -> Self {
        let xs: Vec<f64> = (0..grid.cols()).map(|i| i as f64).collect();
        let ys: Vec<f64> = (0..grid.rows()).map(|i| i as f64).collect();
        Self::new(name, &xs, &ys, grid, levels)
    }

    /// Sets an explicit [`ItemId`] for this item within the plot.
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Returns the extracted contour polylines.
    #[must_use]
    pub fn polylines(&self) -> &[ContourPolyline] {
        &self.polylines
    }

    /// Sets a fixed isoline stroke color (disables colormap coloring).
    #[must_use]
    pub fn color(mut self, color: Color32) -> Self {
        self.fixed_color = color;
        #[cfg(feature = "colormaps")]
        {
            self.colormap = None;
        }
        self
    }

    /// Sets isoline stroke width in UI points (default `1.5`).
    #[inline]
    #[must_use]
    pub fn stroke_width(mut self, width: f32) -> Self {
        self.stroke_width = width.max(0.25);
        self
    }

    /// Colors each isoline level using `colormap`.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = Some(colormap);
        self
    }

    /// Sets an explicit [`ColorNorm`] for colormapped isolines.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Enables inline rotated and line-masked contour level labels (`plt.clabel`).
    #[must_use]
    pub fn clabels(mut self, config: ClabelConfig) -> Self {
        self.clabels = Some(config);
        self
    }

    /// Builds a matching [`Colorbar`] if colormapped (defaults to `Viridis` over level bounds).
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn colorbar(&self) -> Colorbar {
        let cmap = self.colormap.unwrap_or(Colormap::Viridis);
        let norm = self.resolved_norm();
        Colorbar::with_norm(cmap, norm)
    }

    #[cfg(feature = "colormaps")]
    fn resolved_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
        }
        let (vmin, vmax) = self.level_range;
        if vmax > vmin {
            ColorNorm::Linear { vmin, vmax }
        } else {
            ColorNorm::Linear {
                vmin: vmin - 0.5,
                vmax: vmin + 0.5,
            }
        }
    }

    fn level_color(&self, level: f64) -> Color32 {
        #[cfg(feature = "colormaps")]
        if let Some(cmap) = self.colormap {
            let norm = self.resolved_norm();
            if let Some(t) = norm.normalize(level) {
                return cmap.sample(t);
            }
        }
        let _ = level;
        self.fixed_color
    }
}

impl PlotItem for Contour {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.polylines.is_empty() {
            return;
        }
        let clip = ui.clip_rect();
        let mut placed_rects: Vec<egui::Rect> = Vec::new();
        let width = if self.highlight {
            self.stroke_width * 1.6
        } else {
            self.stroke_width
        };

        for poly in self.polylines.iter() {
            if poly.points.len() < 2 {
                continue;
            }
            let screen_pts: Vec<Pos2> = poly
                .points
                .iter()
                .map(|p| transform.position_from_point(&PlotPoint::new(p[0], p[1])))
                .collect();

            let mut min_p = screen_pts[0];
            let mut max_p = screen_pts[0];
            for &sp in &screen_pts[1..] {
                min_p = min_p.min(sp);
                max_p = max_p.max(sp);
            }
            let poly_rect = egui::Rect::from_min_max(min_p, max_p).expand(width + 4.0);
            if !clip.intersects(poly_rect) {
                continue;
            }

            let stroke = Stroke::new(width, self.level_color(poly.level));

            let Some(cfg) = &self.clabels else {
                shapes.push(Shape::line(screen_pts, stroke));
                continue;
            };

            // Walk polyline arc-length and place upright rotated labels without overlap.
            let mut cum_s = Vec::with_capacity(screen_pts.len());
            cum_s.push(0.0_f32);
            for w in screen_pts.windows(2) {
                cum_s.push(cum_s.last().unwrap() + w[0].distance(w[1]));
            }
            let total_s = *cum_s.last().unwrap_or(&0.0);
            let label_text = (cfg.formatter)(poly.level);
            let galley = ui.painter().layout_no_wrap(
                label_text,
                FontId::proportional(cfg.font_size),
                stroke.color,
            );
            let gsize = galley.size();
            let half_mask = gsize.x * 0.5 + cfg.padding_px;

            if total_s < gsize.x + cfg.padding_px * 4.0 {
                shapes.push(Shape::line(screen_pts, stroke));
                continue;
            }

            let mut mask_intervals: Vec<(f32, f32)> = Vec::new();
            let mut next_target_s = (gsize.x * 0.5 + 16.0).min(total_s * 0.5);
            let end_guard = gsize.x * 0.5 + 10.0;

            for (idx, w) in screen_pts.windows(2).enumerate() {
                let s0 = cum_s[idx];
                let s1 = cum_s[idx + 1];
                let seg_len = s1 - s0;
                if seg_len < 1e-3 || s1 < next_target_s {
                    continue;
                }
                let s_mid = next_target_s.clamp(s0, s1);
                if total_s - s_mid < end_guard {
                    break;
                }
                let t = ((s_mid - s0) / seg_len).clamp(0.0, 1.0);
                let pos = w[0].lerp(w[1], t);
                if !clip.contains(pos) {
                    continue;
                }

                let d = w[1] - w[0];
                let mut angle = d.y.atan2(d.x);
                if angle > FRAC_PI_2 {
                    angle -= PI;
                } else if angle < -FRAC_PI_2 {
                    angle += PI;
                }

                let text_shape = TextShape::new(pos - gsize * 0.5, Arc::clone(&galley), stroke.color)
                    .with_angle_and_anchor(angle, Align2::CENTER_CENTER);
                let label_rect = text_shape.visual_bounding_rect().expand(cfg.padding_px);

                if !placed_rects.iter().any(|r| r.intersects(label_rect)) {
                    placed_rects.push(label_rect);
                    mask_intervals.push((s_mid - half_mask, s_mid + half_mask));
                    shapes.push(Shape::Text(text_shape));
                    next_target_s = s_mid + cfg.min_spacing_px.max(gsize.x + 24.0);
                } else {
                    next_target_s = s_mid + 24.0;
                }
            }

            emit_masked_polyline(&screen_pts, &cum_s, &mask_intervals, stroke, shapes);
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        #[cfg(feature = "colormaps")]
        if let Some(cmap) = self.colormap {
            return cmap.sample(0.5);
        }
        self.fixed_color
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
        if self.polylines.is_empty() {
            return None;
        }
        let mut best: Option<ClosestElem> = None;
        let mut best_d = f32::INFINITY;
        for (pi, poly) in self.polylines.iter().enumerate() {
            for pt in &poly.points {
                let sp = transform.position_from_point(&PlotPoint::new(pt[0], pt[1]));
                let d = sp.distance_sq(point);
                if d < best_d {
                    best_d = d;
                    best = Some(ClosestElem {
                        index: pi,
                        dist_sq: d,
                    });
                }
            }
        }
        best
    }

    fn on_hover(
        &self,
        _plot_area_response: &egui::Response,
        elem: ClosestElem,
        _shapes: &mut Vec<Shape>,
        _cursors: &mut Vec<Cursor>,
        _plot: &PlotConfig<'_>,
        _label_formatter: Option<&LabelFormatterFn<'_>>,
    ) {
        let _ = elem;
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

#[cfg(feature = "colormaps")]
#[derive(Clone, PartialEq)]
struct ContourFTexKey {
    generation: u64,
    rows: usize,
    cols: usize,
    colormap: Colormap,
    norm: ColorNorm,
    extend: ContourExtend,
    nan_color: Color32,
    levels_q: Vec<i64>,
}

#[cfg(feature = "colormaps")]
#[derive(Clone)]
struct CachedContourFTex {
    key: ContourFTexKey,
    texture: TextureHandle,
}

/// Filled contour bands (`plt.contourf`) with saddle-consistent mesh polygonization
/// and automatic GPU texture fast path for large (`> 65k` cell, e.g. `512×512`) grids.
#[cfg(feature = "colormaps")]
#[derive(Clone)]
pub struct ContourF {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    bounds: PlotBounds,
    x_coords: Arc<[f64]>,
    y_coords: Arc<[f64]>,
    grid: GridBuffer,
    levels: Vec<f64>,
    extend: ContourExtend,
    colormap: Colormap,
    norm: Option<ColorNorm>,
    nan_color: Color32,
    alpha: f32,
    bands: Option<Arc<Vec<ContourBandTriangles>>>,
    overlay_lines: Option<Arc<Contour>>,
}

#[cfg(feature = "colormaps")]
impl ContourF {
    /// Builds a filled contour plot for `(x_coords, y_coords, grid)`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        x_coords: Vec<f64>,
        y_coords: Vec<f64>,
        grid: GridBuffer,
        levels: ContourLevels,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let resolved = resolve_contour_levels(&grid, &levels);
        let bounds = grid_coords_bounds(&x_coords, &y_coords);
        let extend = ContourExtend::Neither;
        let bands = if grid.len() <= 65_536 && x_coords.len() == grid.cols() && y_coords.len() == grid.rows() {
            Some(Arc::new(extract_contour_bands(
                &x_coords, &y_coords, &grid, &resolved, extend,
            )))
        } else {
            None
        };

        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            bounds,
            x_coords: Arc::from(x_coords),
            y_coords: Arc::from(y_coords),
            grid,
            levels: resolved,
            extend,
            colormap: Colormap::Viridis,
            norm: None,
            nan_color: Color32::TRANSPARENT,
            alpha: 1.0,
            bands,
            overlay_lines: None,
        }
    }

    /// Creates a [`ContourF`] on unit cell-center coordinates `0..cols` x `0..rows`.
    #[must_use]
    pub fn from_grid(name: impl Into<String>, grid: &GridBuffer, levels: ContourLevels) -> Self {
        let xs: Vec<f64> = (0..grid.cols()).map(|i| i as f64).collect();
        let ys: Vec<f64> = (0..grid.rows()).map(|i| i as f64).collect();
        Self::new(name, xs, ys, grid.clone(), levels)
    }

    /// Sets tail extension mode (`Neither`, `Min`, `Max`, `Both`).
    #[must_use]
    pub fn extend(mut self, extend: ContourExtend) -> Self {
        if self.extend != extend {
            self.extend = extend;
            if self.bands.is_some() {
                self.bands = Some(Arc::new(extract_contour_bands(
                    &self.x_coords,
                    &self.y_coords,
                    &self.grid,
                    &self.levels,
                    extend,
                )));
            }
        }
        self
    }

    /// Sets the [`Colormap`].
    #[inline]
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets an explicit [`ColorNorm`].
    #[inline]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets the replacement color for non-finite or unbanded cells (default transparent).
    #[inline]
    #[must_use]
    pub const fn nan_color(mut self, color: Color32) -> Self {
        self.nan_color = color;
        self
    }

    /// Sets overall opacity multiplier in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha.clamp(0.0, 1.0);
        self
    }

    /// Enables optional isoline stroke overlay (with optional `clabel`s).
    #[must_use]
    pub fn line_overlay(mut self, enable: bool, clabels: Option<ClabelConfig>) -> Self {
        if enable {
            let mut contour = Contour::new(
                "",
                &self.x_coords,
                &self.y_coords,
                &self.grid,
                ContourLevels::Explicit(self.levels.clone()),
            )
            .color(Color32::from_rgba_unmultiplied(20, 20, 20, 180))
            .stroke_width(1.0);
            if let Some(cfg) = clabels {
                contour = contour.clabels(cfg);
            }
            self.overlay_lines = Some(Arc::new(contour));
        } else {
            self.overlay_lines = None;
        }
        self
    }

    /// Sets an explicit [`ItemId`] for persistent texture caching on large grids.
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Builds a matching [`Colorbar`] for this filled contour plot.
    #[must_use]
    pub fn colorbar(&self) -> Colorbar {
        Colorbar::with_norm(self.colormap, self.resolved_norm())
    }

    /// Number of computed polygon bands on the vector path (empty when using the large-grid GPU path).
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.bands.as_ref().map_or(0, |b| b.len())
    }

    fn resolved_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
        }
        if let (Some(&lo), Some(&hi)) = (self.levels.first(), self.levels.last())
            && hi > lo
        {
            return ColorNorm::Linear { vmin: lo, vmax: hi };
        }
        match self.grid.min_max() {
            Some((vmin, vmax)) if vmax > vmin => ColorNorm::Linear { vmin, vmax },
            Some((v, _)) => ColorNorm::Linear {
                vmin: v - 0.5,
                vmax: v + 0.5,
            },
            None => ColorNorm::Linear {
                vmin: 0.0,
                vmax: 1.0,
            },
        }
    }

    fn band_color(&self, low: f64, high: f64, norm: &ColorNorm) -> Color32 {
        let mid = match (low.is_finite(), high.is_finite()) {
            (true, true) => 0.5 * (low + high),
            (false, true) => high - 1e-6,
            (true, false) => low + 1e-6,
            (false, false) => 0.0,
        };
        let t = norm.normalize(mid).unwrap_or(0.5);
        let c = self.colormap.sample(t);
        if (self.alpha - 1.0).abs() < 1e-3 {
            c
        } else {
            c.linear_multiply(self.alpha)
        }
    }

    fn ensure_large_texture(&self, ui: &Ui, norm: &ColorNorm) -> TextureHandle {
        let ctx_id = Id::unique(("egui_plot_ext_contourf", self.id.value()));
        let levels_q: Vec<i64> = self
            .levels
            .iter()
            .map(|&l| (l * 1e6).round() as i64)
            .collect();
        let key = ContourFTexKey {
            generation: self.grid.generation(),
            rows: self.grid.rows(),
            cols: self.grid.cols(),
            colormap: self.colormap,
            norm: norm.clone(),
            extend: self.extend,
            nan_color: self.nan_color,
            levels_q,
        };

        if let Some(cached) = ui.ctx().data_mut(|d| d.get_temp::<CachedContourFTex>(ctx_id))
            && cached.key == key
        {
            return cached.texture;
        }

        let rows = self.grid.rows();
        let cols = self.grid.cols();
        let values = self.grid.values();
        let mut band_colors = Vec::new();
        if self.levels.len() >= 2 {
            for w in self.levels.windows(2) {
                band_colors.push(self.band_color(w[0], w[1], norm));
            }
        }
        let min_tail_color = self.levels.first().map_or(self.nan_color, |&hi| {
            self.band_color(f64::NEG_INFINITY, hi, norm)
        });
        let max_tail_color = self.levels.last().map_or(self.nan_color, |&lo| {
            self.band_color(lo, f64::INFINITY, norm)
        });

        let mut rgba = vec![0u8; cols * rows * 4];
        for iy in 0..rows {
            // Top pixel row corresponds to top coordinate.
            let grid_r = rows - 1 - iy;
            let row_slice = &values[grid_r * cols..(grid_r + 1) * cols];
            for (ix, &val) in row_slice.iter().enumerate() {
                let color = if !val.is_finite() || self.levels.is_empty() {
                    self.nan_color
                } else if val < self.levels[0] {
                    if matches!(self.extend, ContourExtend::Min | ContourExtend::Both) {
                        min_tail_color
                    } else {
                        self.nan_color
                    }
                } else if val > *self.levels.last().unwrap() {
                    if matches!(self.extend, ContourExtend::Max | ContourExtend::Both) {
                        max_tail_color
                    } else {
                        self.nan_color
                    }
                } else if self.levels.len() == 1 {
                    min_tail_color
                } else {
                    let b = self
                        .levels
                        .partition_point(|&l| l <= val)
                        .saturating_sub(1)
                        .min(band_colors.len().saturating_sub(1));
                    band_colors[b]
                };
                let dst = (iy * cols + ix) * 4;
                rgba[dst..dst + 4].copy_from_slice(&color.to_array());
            }
        }

        let image = ColorImage::from_rgba_unmultiplied([cols, rows], &rgba);
        let prev = ui.ctx().data_mut(|d| d.get_temp::<CachedContourFTex>(ctx_id));
        let texture = if let Some(mut old) = prev {
            old.texture.set(image, TextureOptions::LINEAR);
            old.texture
        } else {
            ui.ctx().load_texture(
                format!("contourf-{}", self.id.value()),
                image,
                TextureOptions::LINEAR,
            )
        };
        ui.ctx().data_mut(|d| {
            d.insert_temp(
                ctx_id,
                CachedContourFTex {
                    key,
                    texture: texture.clone(),
                },
            );
        });
        texture
    }
}

#[cfg(feature = "colormaps")]
impl PlotItem for ContourF {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.grid.is_empty() || self.levels.is_empty() {
            return;
        }
        let norm = self.resolved_norm();
        let bounds = self.bounds();
        let full_screen = transform.rect_from_values(
            &PlotPoint::new(bounds.min()[0], bounds.min()[1]),
            &PlotPoint::new(bounds.max()[0], bounds.max()[1]),
        );
        if !ui.clip_rect().intersects(full_screen) {
            return;
        }

        if let Some(bands) = &self.bands {
            // The band mesh depends only on the data, the band colours and the screen transform,
            // so idle frames reuse the last one instead of re-projecting every triangle.
            let colors: Vec<Color32> = bands
                .iter()
                .map(|band| self.band_color(band.low, band.high, &norm))
                .collect();
            let key = {
                use core::hash::Hasher;
                let mut h = std::collections::hash_map::DefaultHasher::new();
                self.grid.generation().hash(&mut h);
                Arc::as_ptr(bands).addr().hash(&mut h);
                let b = transform.bounds();
                let f = transform.frame();
                for v in [b.min()[0], b.min()[1], b.max()[0], b.max()[1]] {
                    v.to_bits().hash(&mut h);
                }
                for v in [f.min.x, f.min.y, f.max.x, f.max.y] {
                    v.to_bits().hash(&mut h);
                }
                colors.hash(&mut h);
                h.finish()
            };
            let ctx_id = Id::unique(("egui_plot_ext_contourf_bands", self.id.value()));
            if let Some((cached_key, cached)) =
                ui.ctx().data_mut(|d| d.get_temp::<(u64, Arc<Vec<Shape>>)>(ctx_id))
                && cached_key == key
            {
                shapes.extend(cached.iter().cloned());
            } else {
                let mut built = Vec::new();
                let mut mesh = Mesh::default();
                let mut tri_count = 0usize;
                for (band, &col) in bands.iter().zip(&colors) {
                    if col == Color32::TRANSPARENT {
                        continue;
                    }
                    for tri in &band.triangles {
                        let base = mesh.vertices.len() as u32;
                        for pt in tri {
                            let sp = transform.position_from_point(&PlotPoint::new(pt[0], pt[1]));
                            mesh.colored_vertex(sp, col);
                        }
                        mesh.add_triangle(base, base + 1, base + 2);
                        tri_count += 1;
                        if tri_count >= 20_000 {
                            built.push(Shape::mesh(core::mem::take(&mut mesh)));
                            tri_count = 0;
                        }
                    }
                }
                if !mesh.vertices.is_empty() {
                    built.push(Shape::mesh(mesh));
                }
                let built = Arc::new(built);
                shapes.extend(built.iter().cloned());
                ui.ctx().data_mut(|d| d.insert_temp(ctx_id, (key, built)));
            }
        } else {
            let texture = self.ensure_large_texture(ui, &norm);
            let mut mesh = Mesh::with_texture(texture.id());
            mesh.add_rect_with_uv(
                full_screen,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
            shapes.push(Shape::mesh(mesh));
        }

        if let Some(overlay) = &self.overlay_lines {
            overlay.shapes(ui, transform, shapes);
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.colormap.sample(0.5)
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
        PlotGeometry::Rects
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

fn grid_coords_bounds(x: &[f64], y: &[f64]) -> PlotBounds {
    let (Some((xmin, xmax)), Some((ymin, ymax))) = (finite_slice_minmax(x), finite_slice_minmax(y))
    else {
        return PlotBounds::NOTHING;
    };
    PlotBounds::from_min_max([xmin, ymin], [xmax, ymax])
}

fn finite_slice_minmax(slice: &[f64]) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in slice {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    lo.is_finite().then_some((lo, hi))
}

fn nudge_from_level(z: f64, level: f64, eps: f64) -> f64 {
    if (z - level).abs() <= eps {
        level + eps
    } else {
        z
    }
}

fn triangle_isoline_segment(tri: [[f64; 3]; 3], level: f64) -> Option<([f64; 2], [f64; 2])> {
    let mut crossings = [[0.0_f64; 2]; 2];
    let mut count = 0usize;
    for e in [(0, 1), (1, 2), (2, 0)] {
        let a = tri[e.0];
        let b = tri[e.1];
        let da = a[2] - level;
        let db = b[2] - level;
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let t = da / (a[2] - b[2]);
            crossings[count] = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            count += 1;
            if count == 2 {
                break;
            }
        }
    }
    (count == 2).then_some((crossings[0], crossings[1]))
}

fn quantize_pt(p: [f64; 2]) -> (i64, i64) {
    ((p[0] * 1e7).round() as i64, (p[1] * 1e7).round() as i64)
}

fn stitch_segments(segments: &[([f64; 2], [f64; 2])]) -> Vec<Vec<[f64; 2]>> {
    let mut adj: HashMap<(i64, i64), Vec<(usize, usize)>> = HashMap::new();
    for (idx, &(a, b)) in segments.iter().enumerate() {
        adj.entry(quantize_pt(a)).or_default().push((idx, 0));
        adj.entry(quantize_pt(b)).or_default().push((idx, 1));
    }

    let mut used = vec![false; segments.len()];
    let mut polylines = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (a0, b0) = segments[start_idx];

        let mut forward = vec![a0, b0];
        let mut cur = b0;
        loop {
            let key = quantize_pt(cur);
            let mut next_seg = None;
            if let Some(cands) = adj.get(&key) {
                for &(si, end) in cands {
                    if !used[si] {
                        used[si] = true;
                        let next_pt = if end == 0 { segments[si].1 } else { segments[si].0 };
                        next_seg = Some(next_pt);
                        break;
                    }
                }
            }
            let Some(pt) = next_seg else {
                break;
            };
            forward.push(pt);
            cur = pt;
        }

        let mut backward = Vec::new();
        cur = a0;
        loop {
            let key = quantize_pt(cur);
            let mut next_seg = None;
            if let Some(cands) = adj.get(&key) {
                for &(si, end) in cands {
                    if !used[si] {
                        used[si] = true;
                        let next_pt = if end == 0 { segments[si].1 } else { segments[si].0 };
                        next_seg = Some(next_pt);
                        break;
                    }
                }
            }
            let Some(pt) = next_seg else {
                break;
            };
            backward.push(pt);
            cur = pt;
        }

        if !backward.is_empty() {
            backward.reverse();
            backward.extend(forward);
            polylines.push(backward);
        } else {
            polylines.push(forward);
        }
    }

    polylines
}

fn clip_triangle_band(
    tri: [[f64; 3]; 3],
    low: f64,
    high: f64,
    out_tris: &mut Vec<[[f64; 2]; 3]>,
) {
    let mut poly = [tri[0], tri[1], tri[2], [0.0; 3], [0.0; 3]];
    let mut len = 3usize;

    if low.is_finite() {
        let snapshot = [poly[0], poly[1], poly[2], poly[3], poly[4]];
        len = clip_poly_halfspace(&snapshot[..len], |z| z - low, &mut poly);
        if len < 3 {
            return;
        }
    }
    if high.is_finite() {
        let snapshot = [poly[0], poly[1], poly[2], poly[3], poly[4]];
        len = clip_poly_halfspace(&snapshot[..len], |z| high - z, &mut poly);
        if len < 3 {
            return;
        }
    }

    for i in 1..(len - 1) {
        out_tris.push([
            [poly[0][0], poly[0][1]],
            [poly[i][0], poly[i][1]],
            [poly[i + 1][0], poly[i + 1][1]],
        ]);
    }
}

fn clip_poly_halfspace(
    input: &[[f64; 3]],
    eval: impl Fn(f64) -> f64,
    out: &mut [[f64; 3]; 5],
) -> usize {
    let mut count = 0usize;
    let n = input.len();
    for i in 0..n {
        let a = input[i];
        let b = input[(i + 1) % n];
        let da = eval(a[2]);
        let db = eval(b[2]);
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;

        if a_in && count < out.len() {
            out[count] = a;
            count += 1;
        }
        if a_in != b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-18 {
                (da / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            if count < out.len() {
                out[count] = [
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]),
                    a[2] + t * (b[2] - a[2]),
                ];
                count += 1;
            }
        }
    }
    count
}

fn emit_masked_polyline(
    pts: &[Pos2],
    cum_s: &[f32],
    masks: &[(f32, f32)],
    stroke: Stroke,
    shapes: &mut Vec<Shape>,
) {
    if masks.is_empty() {
        shapes.push(Shape::line(pts.to_vec(), stroke));
        return;
    }

    let mut cur_run: Vec<Pos2> = Vec::new();
    let mut mask_idx = 0usize;

    for i in 0..(pts.len() - 1) {
        let mut p0 = pts[i];
        let mut s0 = cum_s[i];
        let p1 = pts[i + 1];
        let s1 = cum_s[i + 1];
        let seg_len = s1 - s0;
        if seg_len <= 1e-6 {
            continue;
        }

        while mask_idx < masks.len() && masks[mask_idx].1 <= s0 {
            mask_idx += 1;
        }

        while mask_idx < masks.len() && masks[mask_idx].0 < s1 {
            let (m0, m1) = masks[mask_idx];
            if m0 > s0 {
                let t = ((m0 - s0) / seg_len).clamp(0.0, 1.0);
                let cut_p = pts[i].lerp(p1, ((m0 - cum_s[i]) / (cum_s[i + 1] - cum_s[i])).clamp(0.0, 1.0));
                if cur_run.is_empty() {
                    cur_run.push(p0);
                }
                cur_run.push(cut_p);
                if cur_run.len() >= 2 {
                    shapes.push(Shape::line(core::mem::take(&mut cur_run), stroke));
                } else {
                    cur_run.clear();
                }
                let _ = t;
            } else if cur_run.len() >= 2 {
                shapes.push(Shape::line(core::mem::take(&mut cur_run), stroke));
            } else {
                cur_run.clear();
            }

            if m1 >= s1 {
                s0 = s1;
                break;
            }
            let t1 = ((m1 - cum_s[i]) / (cum_s[i + 1] - cum_s[i])).clamp(0.0, 1.0);
            p0 = pts[i].lerp(p1, t1);
            s0 = m1;
            mask_idx += 1;
        }

        if s0 < s1 {
            if cur_run.is_empty() {
                cur_run.push(p0);
            }
            cur_run.push(p1);
        }
    }

    if cur_run.len() >= 2 {
        shapes.push(Shape::line(cur_run, stroke));
    }
}
