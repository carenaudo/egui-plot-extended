use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{
    Color32, ColorImage, Id, Mesh, PopupAnchor, Pos2, Rect, Shape, Stroke, TextStyle,
    TextWrapMode, TextureHandle, TextureOptions, Ui, Vec2, WidgetText, pos2, vec2,
};
use egui_plot::{
    ClosestElem, Cursor, ItemId, LabelFormatterFn, PlotBounds, PlotConfig, PlotGeometry, PlotItem,
    PlotItemBase, PlotPoint, PlotTransform,
};

use crate::color::{ColorNorm, Colorbar, Colormap};
use crate::data::GridBuffer;

/// Controls when cell value labels are rendered inside [`HeatmapExt`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum AnnotMode {
    /// Never draw text annotations inside cells.
    Never,
    /// Draw annotations only for visible cells when projected tile size meets `min_tile_px`.
    Auto {
        /// Minimum projected tile dimensions `[width, height]` in UI points to draw labels.
        min_tile_px: Vec2,
    },
    /// Draw annotations for all visible cells regardless of zoom level.
    Always,
}

impl Default for AnnotMode {
    fn default() -> Self {
        Self::Auto {
            min_tile_px: vec2(28.0, 16.0),
        }
    }
}

#[derive(Clone, PartialEq)]
struct HeatmapTexKey {
    generation: u64,
    rows: usize,
    cols: usize,
    colormap: Colormap,
    norm: ColorNorm,
    nan_color: Color32,
    row_top_down: bool,
    max_texture_side: usize,
}

#[derive(Clone)]
struct CachedHeatmapTex {
    key: HeatmapTexKey,
    texture: TextureHandle,
    rebuilds: u64,
}

/// Texture-backed heatmap counterpart to [`egui_plot::Heatmap`].
///
/// Replaces `egui_plot::Heatmap`'s per-frame CPU mesh + unconditional per-cell text galley
/// allocation with:
/// - Cached GPU [`TextureHandle`] stored in `egui` context memory (rebuilt only on data/style change),
/// - Viewport-culled LOD cell annotations ([`AnnotMode::Auto`] by default),
/// - $O(1)$ grid-arithmetic [`PlotItem::find_closest`] and safe tile hover inspection,
/// - `NaN`/non-finite transparency and companion [`Colorbar`] generation.
#[derive(Clone)]
pub struct HeatmapExt {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    grid: GridBuffer,
    origin: PlotPoint,
    tile_size: Vec2,
    colormap: Colormap,
    norm: Option<ColorNorm>,
    nan_color: Color32,
    interpolation: TextureOptions,
    annot: AnnotMode,
    annot_formatter: Arc<dyn Fn(f64) -> String + Send + Sync>,
    row_top_down: bool,
    max_texture_side: usize,
}

impl HeatmapExt {
    /// Creates a new [`HeatmapExt`] from a retained [`GridBuffer`].
    #[must_use]
    pub fn new(name: impl Into<String>, grid: GridBuffer) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            grid,
            origin: PlotPoint::new(0.0, 0.0),
            tile_size: vec2(1.0, 1.0),
            colormap: Colormap::Viridis,
            norm: None,
            nan_color: Color32::TRANSPARENT,
            interpolation: TextureOptions::NEAREST,
            annot: AnnotMode::default(),
            annot_formatter: Arc::new(|v| format!("{v:.2}")),
            row_top_down: false,
            max_texture_side: 2048,
        }
    }

    /// Sets the lower-left origin of the heatmap in plot coordinates (default `(0.0, 0.0)`).
    #[inline]
    #[must_use]
    pub const fn origin(mut self, origin: PlotPoint) -> Self {
        self.origin = origin;
        self
    }

    /// Sets the size of a single tile in plot coordinates (default `(1.0, 1.0)`).
    #[inline]
    #[must_use]
    pub fn tile_size(mut self, size: impl Into<Vec2>) -> Self {
        self.tile_size = size.into();
        self
    }

    /// Sets the full plot-space extent `[x0, x1, y0, y1]`, adjusting `origin` and `tile_size`.
    #[must_use]
    pub fn extent(mut self, x0: f64, x1: f64, y0: f64, y1: f64) -> Self {
        self.origin = PlotPoint::new(x0.min(x1), y0.min(y1));
        let cols = self.grid.cols().max(1) as f32;
        let rows = self.grid.rows().max(1) as f32;
        self.tile_size = vec2(((x1 - x0).abs() as f32) / cols, ((y1 - y0).abs() as f32) / rows);
        self
    }

    /// Sets the [`Colormap`] used to render cell values.
    #[inline]
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets an explicit [`ColorNorm`] (defaults to `Linear` over finite grid min/max).
    #[inline]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets the replacement color for `NaN`/`Inf` or out-of-domain cells (default transparent).
    #[inline]
    #[must_use]
    pub const fn nan_color(mut self, color: Color32) -> Self {
        self.nan_color = color;
        self
    }

    /// Sets texture filtering (`NEAREST` for crisp cells, `LINEAR` for smooth raster fields).
    #[inline]
    #[must_use]
    pub const fn interpolation(mut self, options: TextureOptions) -> Self {
        self.interpolation = options;
        self
    }

    /// Configures when numeric annotations are drawn inside tiles.
    #[inline]
    #[must_use]
    pub const fn annotations(mut self, mode: AnnotMode) -> Self {
        self.annot = mode;
        self
    }

    /// Sets a custom formatter for cell annotations and hover tooltips.
    #[inline]
    #[must_use]
    pub fn annot_formatter(mut self, fmt: Arc<dyn Fn(f64) -> String + Send + Sync>) -> Self {
        self.annot_formatter = fmt;
        self
    }

    /// Sets whether row `0` is at the top (`true`, `imshow` convention) or bottom (`false`, default).
    #[inline]
    #[must_use]
    pub const fn row_top_down(mut self, top_down: bool) -> Self {
        self.row_top_down = top_down;
        self
    }

    /// Sets the maximum texture dimension per axis before LOD downsampling (default `2048`).
    #[inline]
    #[must_use]
    pub fn max_texture_side(mut self, max_side: usize) -> Self {
        self.max_texture_side = max_side.max(16);
        self
    }

    /// Sets an explicit [`ItemId`] for persistent texture caching.
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Builds a matching [`Colorbar`] for this heatmap's colormap and resolved norm.
    #[must_use]
    pub fn colorbar(&self) -> Colorbar {
        Colorbar::with_norm(self.colormap, self.resolved_norm())
    }

    /// Queries how many times the GPU texture has been built for `id` in `ctx` (useful in tests).
    #[must_use]
    pub fn texture_rebuilds(ctx: &egui::Context, id: impl Hash) -> Option<u64> {
        let item_id = ItemId::new(id);
        let ctx_id = Id::unique(("egui_plot_ext_heatmap", item_id.value()));
        ctx.data(|d| d.get_temp::<CachedHeatmapTex>(ctx_id).map(|c| c.rebuilds))
    }

    fn resolved_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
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

    fn tile_rect_plot(&self, row: usize, col: usize) -> (PlotPoint, PlotPoint) {
        let dx = self.tile_size.x as f64;
        let dy = self.tile_size.y as f64;
        let x0 = self.origin.x + dx * col as f64;
        let x1 = x0 + dx;
        let visual_row = if self.row_top_down {
            self.grid.rows() - 1 - row
        } else {
            row
        };
        let y0 = self.origin.y + dy * visual_row as f64;
        let y1 = y0 + dy;
        (PlotPoint::new(x0, y0), PlotPoint::new(x1, y1))
    }

    fn build_color_image(&self, norm: &ColorNorm) -> ColorImage {
        let rows = self.grid.rows();
        let cols = self.grid.cols();
        let out_w = cols.min(self.max_texture_side).max(1);
        let out_h = rows.min(self.max_texture_side).max(1);
        let mut rgba = vec![0u8; out_w * out_h * 4];
        let lut = self.colormap.lut(256);

        for iy in 0..out_h {
            let src_y = if out_h == rows {
                iy
            } else {
                iy * (rows - 1) / (out_h - 1).max(1)
            };
            let grid_row = if self.row_top_down {
                src_y
            } else {
                rows - 1 - src_y
            };
            for ix in 0..out_w {
                let grid_col = if out_w == cols {
                    ix
                } else {
                    ix * (cols - 1) / (out_w - 1).max(1)
                };
                let val = self.grid.values()[grid_row * cols + grid_col];
                let color = match norm.normalize(val) {
                    Some(t) => lut[(t * 255.0).round() as usize],
                    None => self.nan_color,
                };
                let dst = (iy * out_w + ix) * 4;
                rgba[dst..dst + 4].copy_from_slice(&color.to_array());
            }
        }
        ColorImage::from_rgba_unmultiplied([out_w, out_h], &rgba)
    }

    fn ensure_texture(&self, ui: &Ui, norm: &ColorNorm) -> TextureHandle {
        let ctx_id = Id::unique(("egui_plot_ext_heatmap", self.id.value()));
        let key = HeatmapTexKey {
            generation: self.grid.generation(),
            rows: self.grid.rows(),
            cols: self.grid.cols(),
            colormap: self.colormap,
            norm: norm.clone(),
            nan_color: self.nan_color,
            row_top_down: self.row_top_down,
            max_texture_side: self.max_texture_side,
        };

        if let Some(cached) = ui.ctx().data_mut(|d| d.get_temp::<CachedHeatmapTex>(ctx_id))
            && cached.key == key
        {
            return cached.texture;
        }

        let image = self.build_color_image(norm);
        let prev = ui.ctx().data_mut(|d| d.get_temp::<CachedHeatmapTex>(ctx_id));
        let (texture, rebuilds) = if let Some(mut old) = prev {
            old.texture.set(image, self.interpolation);
            (old.texture, old.rebuilds + 1)
        } else {
            let tex = ui.ctx().load_texture(
                format!("heatmap-ext-{}", self.id.value()),
                image,
                self.interpolation,
            );
            (tex, 1)
        };

        ui.ctx().data_mut(|d| {
            d.insert_temp(
                ctx_id,
                CachedHeatmapTex {
                    key,
                    texture: texture.clone(),
                    rebuilds,
                },
            );
        });
        texture
    }
}

impl PlotItem for HeatmapExt {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.grid.is_empty() {
            return;
        }
        let norm = self.resolved_norm();
        let texture = self.ensure_texture(ui, &norm);

        let p0 = self.origin;
        let p1 = PlotPoint::new(
            self.origin.x + self.tile_size.x as f64 * self.grid.cols() as f64,
            self.origin.y + self.tile_size.y as f64 * self.grid.rows() as f64,
        );
        let screen_rect = transform.rect_from_values(&p0, &p1);
        if !ui.clip_rect().intersects(screen_rect) {
            return;
        }

        let mut mesh = Mesh::with_texture(texture.id());
        mesh.add_rect_with_uv(
            screen_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        shapes.push(Shape::mesh(mesh));

        if self.highlight {
            shapes.push(Shape::rect_stroke(
                screen_rect,
                0.0,
                Stroke::new(1.5, ui.visuals().strong_text_color()),
                egui::StrokeKind::Outside,
            ));
        }

        let tile_px = vec2(
            screen_rect.width() / self.grid.cols() as f32,
            screen_rect.height() / self.grid.rows() as f32,
        );
        let draw_labels = match self.annot {
            AnnotMode::Never => false,
            AnnotMode::Auto { min_tile_px } => {
                tile_px.x >= min_tile_px.x && tile_px.y >= min_tile_px.y
            }
            AnnotMode::Always => true,
        };
        if !draw_labels {
            return;
        }

        // Viewport-cull visible column and row ranges so only on-screen tiles lay out text.
        let vis = screen_rect.intersect(ui.clip_rect());
        let vis_p0 = transform.value_from_position(vis.left_bottom());
        let vis_p1 = transform.value_from_position(vis.right_top());
        let min_x = vis_p0.x.min(vis_p1.x);
        let max_x = vis_p0.x.max(vis_p1.x);
        let min_y = vis_p0.y.min(vis_p1.y);
        let max_y = vis_p0.y.max(vis_p1.y);

        let dx = self.tile_size.x as f64;
        let dy = self.tile_size.y as f64;
        let cols = self.grid.cols();
        let rows = self.grid.rows();
        let c0 = (((min_x - self.origin.x) / dx).floor() as isize).clamp(0, cols as isize - 1) as usize;
        let c1 = (((max_x - self.origin.x) / dx).floor() as isize).clamp(0, cols as isize - 1) as usize;
        let vr0 = (((min_y - self.origin.y) / dy).floor() as isize).clamp(0, rows as isize - 1) as usize;
        let vr1 = (((max_y - self.origin.y) / dy).floor() as isize).clamp(0, rows as isize - 1) as usize;

        for vr in vr0..=vr1 {
            let row = if self.row_top_down { rows - 1 - vr } else { vr };
            for col in c0..=c1 {
                let val = self.grid.values()[row * cols + col];
                let Some(t) = norm.normalize(val) else {
                    continue;
                };
                let fill = self.colormap.sample(t);
                let lum = 0.2126 * fill.r() as f32 + 0.7151 * fill.g() as f32 + 0.0721 * fill.b() as f32;
                let text_color = if lum < 140.0 {
                    Color32::WHITE
                } else {
                    Color32::BLACK
                };
                let (tp0, tp1) = self.tile_rect_plot(row, col);
                let tile_rect = transform.rect_from_values(&tp0, &tp1);
                let label = (self.annot_formatter)(val);
                let galley = WidgetText::from(label).color(text_color).into_galley(
                    ui,
                    Some(TextWrapMode::Truncate),
                    tile_rect.width().max(1.0),
                    TextStyle::Monospace,
                );
                let pos = tile_rect.center() - galley.size() * 0.5;
                shapes.push(Shape::galley(pos, galley, Color32::WHITE));
            }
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
        if self.grid.is_empty() {
            return PlotBounds::NOTHING;
        }
        PlotBounds::from_min_max(
            [self.origin.x, self.origin.y],
            [
                self.origin.x + self.tile_size.x as f64 * self.grid.cols() as f64,
                self.origin.y + self.tile_size.y as f64 * self.grid.rows() as f64,
            ],
        )
    }

    fn find_closest(&self, point: Pos2, transform: &PlotTransform) -> Option<ClosestElem> {
        if self.grid.is_empty() {
            return None;
        }
        let val = transform.value_from_position(point);
        let dx = self.tile_size.x as f64;
        let dy = self.tile_size.y as f64;
        let col_f = (val.x - self.origin.x) / dx;
        let vrow_f = (val.y - self.origin.y) / dy;
        if col_f < 0.0
            || vrow_f < 0.0
            || col_f >= self.grid.cols() as f64
            || vrow_f >= self.grid.rows() as f64
        {
            return None;
        }
        let col = col_f as usize;
        let vrow = vrow_f as usize;
        let row = if self.row_top_down {
            self.grid.rows() - 1 - vrow
        } else {
            vrow
        };
        Some(ClosestElem {
            index: row * self.grid.cols() + col,
            dist_sq: 0.0,
        })
    }

    fn on_hover(
        &self,
        plot_area_response: &egui::Response,
        elem: ClosestElem,
        shapes: &mut Vec<Shape>,
        _cursors: &mut Vec<Cursor>,
        plot: &PlotConfig<'_>,
        _label_formatter: Option<&LabelFormatterFn<'_>>,
    ) {
        let cols = self.grid.cols();
        if cols == 0 || elem.index >= self.grid.len() {
            return;
        }
        let row = elem.index / cols;
        let col = elem.index % cols;
        let (tp0, tp1) = self.tile_rect_plot(row, col);
        let tile_rect = plot.transform.rect_from_values(&tp0, &tp1);
        shapes.push(Shape::rect_stroke(
            tile_rect,
            0.0,
            Stroke::new(1.5, plot.ui.visuals().strong_text_color()),
            egui::StrokeKind::Inside,
        ));

        let val = self.grid.values()[elem.index];
        let text = if self.name().is_empty() {
            format!("[{row}, {col}] = {}", (self.annot_formatter)(val))
        } else {
            format!(
                "{}\n[{row}, {col}] = {}",
                self.name(),
                (self.annot_formatter)(val)
            )
        };
        let tooltip = egui::Tooltip::always_open(
            plot_area_response.ctx.clone(),
            plot_area_response.layer_id,
            plot_area_response.id,
            PopupAnchor::Pointer,
        );
        tooltip.gap(12.0).show(|ui| {
            ui.label(text);
        });
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}
