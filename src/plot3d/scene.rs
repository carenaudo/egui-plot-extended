//! Interactive [`Plot3D`] egui widget, texture cache, and vector/raster export integration.

use std::hash::{Hash, Hasher};

#[cfg(feature = "export-png")]
use std::io::Cursor;

#[cfg(feature = "export-svg")]
use egui::{Align2, vec2};
use egui::{
    Color32, ColorImage, FontId, Id, Modifiers, Pos2, Rect, Response, RichText, Sense,
    TextureHandle, TextureOptions, Ui, Vec2, pos2,
};

use crate::color::{ColorNorm, Colorbar, Colormap};
#[cfg(feature = "export-png")]
use crate::export::ExportError;
#[cfg(feature = "export-svg")]
use crate::export::{SvgCanvas, TextAnchor, export_colorbar_to_canvas};
use crate::theme::PlotTheme;

use super::camera::{Bounds3D, Camera3D, Projection3D, ViewTransform3D};
use super::items::{
    Bar3D, Contour3D, Isosurface, Line3D, Mesh3D, PlotItem3D, Quiver3D, Scatter3D, SurfaceExt,
    VolumeSlice, Wireframe3D,
};
use super::raster::{Label3D, Lighting3D, SoftwareCanvas3D};

/// Rendering backend selection for [`Plot3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum RenderBackend3D {
    /// Portable `#![forbid(unsafe_code)]` CPU Z-buffered rasterizer (default).
    #[default]
    Cpu,
    /// Offscreen `wgpu` GPU rasterizer when an adapter is available, falling back to [`Self::Cpu`].
    #[cfg(feature = "plot3d-wgpu")]
    WgpuAuto,
}

/// Self-contained 3D render output including pixel buffer, screen-space labels, and colorbar info.
#[derive(Clone, Debug)]
pub struct RenderedFrame3D {
    /// Pixel buffer width.
    pub width: usize,
    /// Pixel buffer height.
    pub height: usize,
    /// Tight row-major straight-alpha RGBA8 pixel buffer (`width * height * 4` bytes).
    pub pixels: Vec<u8>,
    /// Collected axis/tick labels positioned in pixel coordinates inside `[0..width, 0..height]`.
    pub labels: Vec<Label3D>,
    /// Padded normalized 3D bounding box used for projection.
    pub bounds: Bounds3D,
    /// Primary colormapped legend range if any item provides one.
    pub colorbar: Option<(Colormap, ColorNorm)>,
    /// Whether this frame was rasterized via the GPU `wgpu` backend.
    pub used_gpu: bool,
}

/// Interactive 3D scientific plotting widget with orbit/pan/zoom camera, LOD drag throttling,
/// 3D axis bounding box, ticks, lighting, colorbar, and SVG/PNG export.
#[derive(Clone, Debug)]
pub struct Plot3D {
    id: Id,
    title: Option<String>,
    xlabel: Option<String>,
    ylabel: Option<String>,
    zlabel: Option<String>,
    theme: PlotTheme,
    initial_camera: Camera3D,
    lighting: Lighting3D,
    show_box: bool,
    show_grid: bool,
    show_ticks: bool,
    show_colorbar: bool,
    colorbar_title: Option<String>,
    backend: RenderBackend3D,
    items: Vec<PlotItem3D>,
}

#[derive(Clone, PartialEq)]
struct RenderKey3D {
    size: [usize; 2],
    camera_bits: [u64; 8],
    is_dragging: bool,
    show_box: bool,
    show_grid: bool,
    show_ticks: bool,
    theme_name: String,
    data_sig: u64,
}

#[derive(Clone)]
struct CachedPlot3D {
    key: RenderKey3D,
    texture: TextureHandle,
    labels: Vec<Label3D>,
    colorbar: Option<(Colormap, ColorNorm)>,
    was_dragging: bool,
}

impl Plot3D {
    /// Creates a new 3D plot widget identified uniquely by `id_source`.
    #[must_use]
    pub fn new(id_source: impl Hash + std::fmt::Debug) -> Self {
        Self {
            id: Id::unique(id_source),
            title: None,
            xlabel: Some("X".to_owned()),
            ylabel: Some("Y".to_owned()),
            zlabel: Some("Z".to_owned()),
            theme: PlotTheme::publication_light(),
            initial_camera: Camera3D::default(),
            lighting: Lighting3D::default(),
            show_box: true,
            show_grid: true,
            show_ticks: true,
            show_colorbar: true,
            colorbar_title: None,
            backend: RenderBackend3D::Cpu,
            items: Vec::new(),
        }
    }

    /// Sets an optional title displayed above the 3D canvas.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        let s = title.into();
        self.title = (!s.is_empty()).then_some(s);
        self
    }

    /// Sets the X axis label (defaults to `"X"`).
    #[must_use]
    pub fn xlabel(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        self.xlabel = (!s.is_empty()).then_some(s);
        self
    }

    /// Sets the Y axis label (defaults to `"Y"`).
    #[must_use]
    pub fn ylabel(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        self.ylabel = (!s.is_empty()).then_some(s);
        self
    }

    /// Sets the Z axis label (defaults to `"Z"`).
    #[must_use]
    pub fn zlabel(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        self.zlabel = (!s.is_empty()).then_some(s);
        self
    }

    /// Applies visual styling from [`PlotTheme`].
    #[must_use]
    pub fn theme(mut self, theme: PlotTheme) -> Self {
        self.theme = theme;
        self
    }

    /// Sets initial [`Camera3D`] angles, zoom, and projection.
    #[must_use]
    pub const fn camera(mut self, camera: Camera3D) -> Self {
        self.initial_camera = camera;
        self
    }

    /// Sets [`Projection3D`] mode (`Orthographic` or `Perspective`).
    #[must_use]
    pub const fn projection(mut self, projection: Projection3D) -> Self {
        self.initial_camera.projection = projection;
        self
    }

    /// Sets directional lighting configuration.
    #[must_use]
    pub const fn lighting(mut self, lighting: Lighting3D) -> Self {
        self.lighting = lighting;
        self
    }

    /// Toggles back-pane bounding box rendering.
    #[must_use]
    pub const fn show_box(mut self, show: bool) -> Self {
        self.show_box = show;
        self
    }

    /// Toggles interior coordinate gridlines on back panes.
    #[must_use]
    pub const fn show_grid(mut self, show: bool) -> Self {
        self.show_grid = show;
        self
    }

    /// Toggles numeric tick marks and axis labels.
    #[must_use]
    pub const fn show_ticks(mut self, show: bool) -> Self {
        self.show_ticks = show;
        self
    }

    /// Toggles automatic docked colorbar when a colormapped 3D item is present.
    #[must_use]
    pub const fn show_colorbar(mut self, show: bool) -> Self {
        self.show_colorbar = show;
        self
    }

    /// Sets an optional title on the docked colorbar.
    #[must_use]
    pub fn colorbar_title(mut self, title: impl Into<String>) -> Self {
        self.colorbar_title = Some(title.into());
        self
    }

    /// Selects CPU or GPU `wgpu` rendering backend.
    #[must_use]
    pub const fn backend(mut self, backend: RenderBackend3D) -> Self {
        self.backend = backend;
        self
    }

    /// Adds any 3D item ([`SurfaceExt`], [`Wireframe3D`], [`Mesh3D`], [`Line3D`], [`Scatter3D`],
    /// [`Contour3D`], [`Quiver3D`], [`Bar3D`], [`VolumeSlice`], [`Isosurface`]).
    #[must_use]
    pub fn add_item(mut self, item: impl Into<PlotItem3D>) -> Self {
        self.items.push(item.into());
        self
    }

    /// Appends a [`SurfaceExt`] item.
    #[must_use]
    pub fn surface(self, surface: SurfaceExt) -> Self {
        self.add_item(surface)
    }

    /// Appends a [`Wireframe3D`] item.
    #[must_use]
    pub fn wireframe(self, wireframe: Wireframe3D) -> Self {
        self.add_item(wireframe)
    }

    /// Appends a [`Mesh3D`] item.
    #[must_use]
    pub fn mesh(self, mesh: Mesh3D) -> Self {
        self.add_item(mesh)
    }

    /// Appends a [`Line3D`] item.
    #[must_use]
    pub fn line(self, line: Line3D) -> Self {
        self.add_item(line)
    }

    /// Appends a [`Scatter3D`] item.
    #[must_use]
    pub fn scatter(self, scatter: Scatter3D) -> Self {
        self.add_item(scatter)
    }

    /// Appends a [`Contour3D`] item.
    #[must_use]
    pub fn contour3(self, contour: Contour3D) -> Self {
        self.add_item(contour)
    }

    /// Appends a [`Quiver3D`] item.
    #[must_use]
    pub fn quiver(self, quiver: Quiver3D) -> Self {
        self.add_item(quiver)
    }

    /// Appends a [`Bar3D`] item.
    #[must_use]
    pub fn bar3(self, bar: Bar3D) -> Self {
        self.add_item(bar)
    }

    /// Appends a [`VolumeSlice`] item.
    #[must_use]
    pub fn volume_slice(self, slice: VolumeSlice) -> Self {
        self.add_item(slice)
    }

    /// Appends an [`Isosurface`] item.
    #[must_use]
    pub fn isosurface(self, iso: Isosurface) -> Self {
        self.add_item(iso)
    }

    /// Computes normalized data bounds covering all added items.
    #[must_use]
    pub fn compute_bounds(&self) -> Bounds3D {
        let mut bounds = Bounds3D::default();
        for item in &self.items {
            item.extend_bounds(&mut bounds);
        }
        bounds.normalized_bounds()
    }

    /// Returns the first available `(Colormap, ColorNorm)` across items for colorbar display.
    #[must_use]
    pub fn colorbar_info(&self) -> Option<(Colormap, ColorNorm)> {
        self.items.iter().find_map(PlotItem3D::colorbar_info)
    }

    fn data_signature(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.items.len().hash(&mut h);
        self.title.hash(&mut h);
        self.xlabel.hash(&mut h);
        self.ylabel.hash(&mut h);
        self.zlabel.hash(&mut h);
        for item in &self.items {
            match item {
                PlotItem3D::Surface(s) => {
                    0_u8.hash(&mut h);
                    s.z.generation().hash(&mut h);
                    s.x.len().hash(&mut h);
                    s.y.len().hash(&mut h);
                    std::mem::discriminant(&s.shading).hash(&mut h);
                    s.wireframe_overlay.hash(&mut h);
                }
                PlotItem3D::Wireframe(w) => {
                    1_u8.hash(&mut h);
                    w.z.generation().hash(&mut h);
                }
                PlotItem3D::Mesh(m) => {
                    2_u8.hash(&mut h);
                    m.vertices.len().hash(&mut h);
                    m.indices.len().hash(&mut h);
                }
                PlotItem3D::Line(l) => {
                    3_u8.hash(&mut h);
                    l.xy.generation().hash(&mut h);
                    l.z.len().hash(&mut h);
                }
                PlotItem3D::Scatter(s) => {
                    4_u8.hash(&mut h);
                    s.xy.generation().hash(&mut h);
                    s.z.len().hash(&mut h);
                }
                PlotItem3D::Contour(c) => {
                    5_u8.hash(&mut h);
                    c.z.generation().hash(&mut h);
                }
                PlotItem3D::Quiver(q) => {
                    6_u8.hash(&mut h);
                    q.x.len().hash(&mut h);
                    q.u.first().map(|v| v.to_bits()).hash(&mut h);
                }
                PlotItem3D::Bar(b) => {
                    7_u8.hash(&mut h);
                    b.x.len().hash(&mut h);
                    b.dz.first().map(|v| v.to_bits()).hash(&mut h);
                }
                PlotItem3D::VolumeSlice(v) => {
                    8_u8.hash(&mut h);
                    v.values.len().hash(&mut h);
                    v.x_slices.len().hash(&mut h);
                    v.y_slices.len().hash(&mut h);
                    v.z_slices.len().hash(&mut h);
                }
                PlotItem3D::Isosurface(iso) => {
                    9_u8.hash(&mut h);
                    iso.isovalue.to_bits().hash(&mut h);
                    iso.mesh().indices.len().hash(&mut h);
                }
            }
        }
        h.finish()
    }

    /// Rasterizes the 3D scene into an RGBA8 image + overlay labels.
    #[must_use]
    pub fn render_rgba(&self, size: [usize; 2], camera: Camera3D, is_dragging: bool) -> RenderedFrame3D {
        let (canvas, bounds, used_gpu) = self.render_canvas(size, camera, is_dragging);
        let w = canvas.width();
        let h = canvas.height();
        let (pixels, labels) = canvas.into_parts();
        let colorbar = if self.show_colorbar {
            self.colorbar_info()
        } else {
            None
        };
        RenderedFrame3D {
            width: w,
            height: h,
            pixels,
            labels,
            bounds,
            colorbar,
            used_gpu,
        }
    }

    fn render_canvas(
        &self,
        size: [usize; 2],
        camera: Camera3D,
        is_dragging: bool,
    ) -> (SoftwareCanvas3D, Bounds3D, bool) {
        let w = size[0].max(1);
        let h = size[1].max(1);
        let bounds = self.compute_bounds();
        let view = ViewTransform3D::new(camera, [w, h]);
        let mut canvas = SoftwareCanvas3D::new(w, h, self.theme.background);

        #[allow(unused_mut)]
        let mut rendered_gpu = false;
        #[cfg(feature = "plot3d-wgpu")]
        if self.backend == RenderBackend3D::WgpuAuto {
            let mut gpu_mesh = super::wgpu_backend::GpuMeshData::default();
            super::raster::append_axes_box_gpu(
                &view,
                &bounds,
                &self.theme,
                self.show_box,
                self.show_grid,
                &mut gpu_mesh.tri_vertices,
                &mut gpu_mesh.line_vertices,
            );
            for item in &self.items {
                item.append_gpu_geometry(
                    &bounds,
                    is_dragging,
                    &mut gpu_mesh.tri_vertices,
                    &mut gpu_mesh.line_vertices,
                );
            }
            if let Ok(rgba) = super::wgpu_backend::render_with_cached_device(
                [w as u32, h as u32],
                self.theme.background,
                view.wgpu_mvp_col_major(),
                self.lighting,
                &gpu_mesh,
            ) {
                canvas.copy_rgba_from(&rgba);
                canvas.draw_axes_ticks_and_labels(
                    &view,
                    &bounds,
                    &self.theme,
                    self.show_ticks,
                    self.xlabel.as_deref(),
                    self.ylabel.as_deref(),
                    self.zlabel.as_deref(),
                    1_000.0,
                );
                rendered_gpu = true;
            }
        }

        if !rendered_gpu {
            canvas.draw_axes_box(
                &view,
                &bounds,
                &self.theme,
                self.show_box,
                self.show_grid,
                self.show_ticks,
                self.xlabel.as_deref(),
                self.ylabel.as_deref(),
                self.zlabel.as_deref(),
            );
            for item in &self.items {
                item.render_cpu(&mut canvas, &view, &bounds, self.lighting, is_dragging);
            }
        }

        (canvas, bounds, rendered_gpu)
    }

    /// Shows the interactive 3D plot storing camera orbit/pan/zoom state in `egui` memory.
    pub fn show(self, ui: &mut Ui) -> Response {
        let cam_id = self.id.with("camera");
        let mut cam = ui
            .ctx()
            .data_mut(|d| d.get_temp::<Camera3D>(cam_id))
            .unwrap_or(self.initial_camera);
        let resp = self.clone_without_move_show(ui, &mut cam);
        ui.ctx().data_mut(|d| d.insert_temp(cam_id, cam));
        resp
    }

    /// Shows the interactive 3D plot driven by an explicit external mutable [`Camera3D`].
    pub fn show_with_camera(self, ui: &mut Ui, camera: &mut Camera3D) -> Response {
        self.clone_without_move_show(ui, camera)
    }

    fn clone_without_move_show(&self, ui: &mut Ui, camera: &mut Camera3D) -> Response {
        if let Some(title) = &self.title {
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new(title)
                        .strong()
                        .size(self.theme.title_font_size)
                        .color(self.theme.text_color),
                );
            });
        }

        let cb_info = if self.show_colorbar {
            self.colorbar_info()
        } else {
            None
        };
        let cb_reserve = if cb_info.is_some() { 84.0 } else { 0.0 };
        let avail = ui.available_size().max(Vec2::splat(32.0));
        let plot_size = Vec2::new((avail.x - cb_reserve).max(24.0), avail.y.max(24.0));

        let (plot_rect, response, scale, active_cache) = ui
            .horizontal(|ui| {
                let (plot_rect, response) = ui.allocate_exact_size(plot_size, Sense::click_and_drag());

                if response.double_clicked() {
                    *camera = Camera3D {
                        projection: camera.projection,
                        ..self.initial_camera
                    };
                } else {
                    let delta = response.drag_delta();
                    if delta != Vec2::ZERO {
                        let shift = ui.input(|i| i.modifiers.contains(Modifiers::SHIFT));
                        if response.dragged_by(egui::PointerButton::Secondary) || shift {
                            camera.pan(delta.x, delta.y, plot_rect.width().min(plot_rect.height()));
                        } else if response.dragged_by(egui::PointerButton::Primary) {
                            camera.orbit(delta.x, delta.y);
                        }
                    }
                    if response.hovered() {
                        let scroll = ui.input(|i| i.smooth_scroll_delta.y as f64);
                        if scroll.abs() > 0.0 {
                            camera.zoom_by((scroll * 0.003).exp());
                        }
                    }
                }

                let is_dragging = response.dragged();
                let scale = ui.pixels_per_point().min(1024.0 / plot_size.x.max(plot_size.y));
                let pixels = [
                    (plot_size.x * scale).round().max(1.0) as usize,
                    (plot_size.y * scale).round().max(1.0) as usize,
                ];
                let proj_bits = match camera.projection {
                    Projection3D::Orthographic => (0_u64, 0_u64),
                    Projection3D::Perspective { fov_y_deg } => (1_u64, fov_y_deg.to_bits()),
                };
                let key = RenderKey3D {
                    size: pixels,
                    camera_bits: [
                        camera.yaw.to_bits(),
                        camera.pitch.to_bits(),
                        camera.zoom.to_bits(),
                        camera.target[0].to_bits(),
                        camera.target[1].to_bits(),
                        camera.target[2].to_bits(),
                        proj_bits.0,
                        proj_bits.1,
                    ],
                    is_dragging,
                    show_box: self.show_box,
                    show_grid: self.show_grid,
                    show_ticks: self.show_ticks,
                    theme_name: self.theme.name.clone(),
                    data_sig: self.data_signature(),
                };

                let tex_id = self.id.with("rendered_frame");
                let cached = ui.ctx().data_mut(|d| d.get_temp::<CachedPlot3D>(tex_id));
                let need_redraw = cached
                    .as_ref()
                    .is_none_or(|c| c.key != key || (c.was_dragging && !is_dragging));

                let active_cache = if need_redraw {
                    let rendered = self.render_rgba(pixels, *camera, is_dragging);
                    let color_image = ColorImage::from_rgba_unmultiplied(pixels, &rendered.pixels);
                    let c = if let Some(mut existing) = cached {
                        existing.texture.set(color_image, TextureOptions::LINEAR);
                        existing.key = key;
                        existing.labels = rendered.labels;
                        existing.colorbar = rendered.colorbar;
                        existing.was_dragging = is_dragging;
                        existing
                    } else {
                        let handle = ui.ctx().load_texture(
                            format!("plot3d-{:?}", self.id),
                            color_image,
                            TextureOptions::LINEAR,
                        );
                        CachedPlot3D {
                            key,
                            texture: handle,
                            labels: rendered.labels,
                            colorbar: rendered.colorbar,
                            was_dragging: is_dragging,
                        }
                    };
                    ui.ctx().data_mut(|d| d.insert_temp(tex_id, c.clone()));
                    c
                } else {
                    cached.expect("cache exists when redraw skipped")
                };

                if let Some((cmap, norm)) = active_cache.colorbar.clone().or(cb_info) {
                    let mut cb = Colorbar::with_norm(cmap, norm).length((plot_rect.height() - 24.0).max(24.0));
                    if let Some(t) = &self.colorbar_title {
                        cb = cb.title(t.clone());
                    }
                    ui.add(cb);
                }

                (plot_rect, response, scale, active_cache)
            })
            .inner;

        ui.painter().image(
            active_cache.texture.id(),
            plot_rect,
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        let inv_scale = 1.0 / scale.max(1e-4);
        let painter = ui.painter_at(plot_rect);
        for lbl in &active_cache.labels {
            let screen_pos = pos2(
                plot_rect.left() + lbl.pos[0] * inv_scale,
                plot_rect.top() + lbl.pos[1] * inv_scale,
            );
            painter.text(
                screen_pos,
                lbl.align,
                &lbl.text,
                FontId::proportional(lbl.size),
                lbl.color,
            );
        }

        response.on_hover_text(
            "Left-drag to orbit · Shift/Right-drag to pan · Scroll to zoom · Double-click to reset",
        )
    }

    /// Exports this 3D scene to an [`SvgCanvas`] (embedded 3D raster view + vector title, labels, and colorbar).
    #[cfg(feature = "export-svg")]
    #[must_use]
    pub fn to_svg_canvas(&self, width: f32, height: f32, camera: Camera3D) -> SvgCanvas {
        let w = width.max(120.0);
        let h = height.max(100.0);
        let mut canvas = SvgCanvas::new(w, h);
        canvas.rect(
            Rect::from_min_size(Pos2::ZERO, vec2(w, h)),
            Some(self.theme.background),
            None,
            0.0,
        );

        let top_pad = if self.title.is_some() { 34.0 } else { 8.0 };
        let cb_info = if self.show_colorbar {
            self.colorbar_info()
        } else {
            None
        };
        let right_pad = if cb_info.is_some() { 96.0 } else { 8.0 };
        let view_rect = Rect::from_min_max(pos2(8.0, top_pad), pos2(w - right_pad, h - 8.0));

        if let Some(title) = &self.title {
            canvas.text(
                pos2(view_rect.center().x, 22.0),
                title.clone(),
                self.theme.title_font_size,
                self.theme.text_color,
                TextAnchor::Middle,
                0.0,
                false,
            );
        }

        let pw = view_rect.width().round().max(16.0) as usize;
        let ph = view_rect.height().round().max(16.0) as usize;
        let frame = self.render_rgba([pw, ph], camera, false);
        canvas.raster_image(view_rect, pw as u32, ph as u32, frame.pixels);

        for lbl in &frame.labels {
            let anchor = match lbl.align {
                Align2::RIGHT_TOP | Align2::RIGHT_CENTER | Align2::RIGHT_BOTTOM => TextAnchor::End,
                Align2::CENTER_TOP | Align2::CENTER_CENTER | Align2::CENTER_BOTTOM => {
                    TextAnchor::Middle
                }
                _ => TextAnchor::Start,
            };
            canvas.text(
                pos2(view_rect.left() + lbl.pos[0], view_rect.top() + lbl.pos[1] + lbl.size * 0.35),
                lbl.text.clone(),
                lbl.size,
                lbl.color,
                anchor,
                0.0,
                false,
            );
        }

        if let Some((cmap, norm)) = frame.colorbar.or(cb_info) {
            let cb_rect = Rect::from_min_max(
                pos2(view_rect.right() + 10.0, view_rect.top() + 8.0),
                pos2(w - 8.0, view_rect.bottom() - 8.0),
            );
            let mut cb = Colorbar::with_norm(cmap, norm);
            if let Some(t) = &self.colorbar_title {
                cb = cb.title(t.clone());
            }
            export_colorbar_to_canvas(&cb, cb_rect, &self.theme, &mut canvas);
        }

        canvas
    }

    /// Exports this 3D scene as an SVG 1.1 document string.
    #[cfg(feature = "export-svg")]
    #[must_use]
    pub fn to_svg(&self, width: f32, height: f32, camera: Camera3D) -> String {
        self.to_svg_canvas(width, height, camera).to_svg()
    }

    /// Exports this 3D scene directly at native `dpi_scale` resolution into PNG bytes.
    #[cfg(feature = "export-png")]
    pub fn to_png(
        &self,
        width: f32,
        height: f32,
        dpi_scale: f32,
        camera: Camera3D,
    ) -> Result<Vec<u8>, ExportError> {
        let scale = dpi_scale.clamp(0.5, 6.0);
        let w = (width * scale).round().max(1.0) as u32;
        let h = (height * scale).round().max(1.0) as u32;
        if w > 16_384 || h > 16_384 {
            return Err(ExportError::InvalidDimensions { width: w, height: h });
        }

        // Render pure vector chrome + colorbar via SvgCanvas at scaled logical dims,
        // and render crisp 3D scene directly at full physical pixel resolution.
        let cb_info = if self.show_colorbar {
            self.colorbar_info()
        } else {
            None
        };
        let top_pad = if self.title.is_some() { 34.0 * scale } else { 8.0 * scale };
        let right_pad = if cb_info.is_some() { 96.0 * scale } else { 8.0 * scale };
        let pad_l = 8.0 * scale;
        let pad_b = 8.0 * scale;
        let vw = ((w as f32) - pad_l - right_pad).round().max(16.0) as usize;
        let vh = ((h as f32) - top_pad - pad_b).round().max(16.0) as usize;

        let (mut scene_canvas, _, _) = self.render_canvas([vw, vh], camera, false);
        scene_canvas.rasterize_labels(scale);
        let (scene_px, _) = scene_canvas.into_parts();

        let mut composite = SvgCanvas::new(width.max(120.0), height.max(100.0));
        composite.rect(
            Rect::from_min_size(Pos2::ZERO, vec2(width.max(120.0), height.max(100.0))),
            Some(self.theme.background),
            None,
            0.0,
        );
        if let Some(title) = &self.title {
            composite.text(
                pos2((width - if cb_info.is_some() { 96.0 } else { 0.0 }) * 0.5, 22.0),
                title.clone(),
                self.theme.title_font_size,
                self.theme.text_color,
                TextAnchor::Middle,
                0.0,
                false,
            );
        }
        let logical_top = if self.title.is_some() { 34.0 } else { 8.0 };
        let logical_right = if cb_info.is_some() { 96.0 } else { 8.0 };
        let view_logical = Rect::from_min_max(
            pos2(8.0, logical_top),
            pos2((width - logical_right).max(24.0), (height - 8.0).max(24.0)),
        );
        composite.raster_image(view_logical, vw as u32, vh as u32, scene_px);

        if let Some((cmap, norm)) = cb_info {
            let cb_rect = Rect::from_min_max(
                pos2(view_logical.right() + 10.0, view_logical.top() + 8.0),
                pos2((width - 8.0).max(view_logical.right() + 30.0), view_logical.bottom() - 8.0),
            );
            let mut cb = Colorbar::with_norm(cmap, norm);
            if let Some(t) = &self.colorbar_title {
                cb = cb.title(t.clone());
            }
            export_colorbar_to_canvas(&cb, cb_rect, &self.theme, &mut composite);
        }

        let img = crate::export::rasterize_canvas(&composite, dpi_scale)?;
        let mut png = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut png, image::ImageFormat::Png)
            .map_err(|e| ExportError::Encode(e.to_string()))?;
        Ok(png.into_inner())
    }
}
