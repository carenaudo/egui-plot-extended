//! Unified resolution-independent SVG and high-DPI PNG export engine.
//!
//! Covers every [`egui_plot::PlotItem`] (including all `egui_plot_ext` extended items) via
//! [`SvgExportable`], multi-panel [`FigureExporter`] / [`SubplotExporter`] compositions, docked
//! colorbars, theme presets, and arbitrary widget capture via [`export_ui_to_svg`].

/// High-DPI CPU rasterizer & PNG encoder (`export-png` feature).
#[cfg(feature = "export-png")]
pub mod png;
/// Typed vector primitive scene and pure-Rust SVG 1.1 serializer.
pub mod svg;

use std::collections::HashMap;
use std::ops::RangeInclusive;

use egui::epaint::ColorMode;
use egui::{Color32, Pos2, RawInput, Rect, Shape, TextureId, Ui, pos2, vec2};
use egui_plot::{PlotBounds, PlotItem, PlotTransform};

#[cfg(feature = "colormaps")]
use crate::color::{Colorbar, ColorbarOrientation};
use crate::scales::AxisScale;
use crate::theme::PlotTheme;

#[cfg(feature = "export-png")]
pub use png::{encode_canvas_png, rasterize_canvas};
pub use svg::{ExportError, ExportGradientStop, ExportPrimitive, SvgCanvas, TextAnchor};

/// Contextual state provided to [`SvgExportable::export_svg`].
pub struct SvgExportContext<'a> {
    /// Active headless UI context for tessellating/laying out item shapes.
    pub ui: &'a Ui,
    /// Coordinate transform mapping plot space onto the SVG inner plot rectangle.
    pub transform: &'a PlotTransform,
    /// Active plot visual theme.
    pub theme: &'a PlotTheme,
    /// Inner plot rectangle in canvas coordinates.
    pub frame: Rect,
    /// Extracted RGBA textures keyed by [`TextureId`] for heatmap/raster shapes.
    pub textures: &'a HashMap<TextureId, (u32, u32, Vec<u8>)>,
}

impl<'a> SvgExportContext<'a> {
    /// Translates a slice of [`egui::Shape`]s into [`ExportPrimitive`]s on `canvas`.
    pub fn emit_egui_shapes(&self, shapes: &[Shape], canvas: &mut SvgCanvas) {
        for shape in shapes {
            self.emit_shape(shape, canvas);
        }
    }

    fn emit_shape(&self, shape: &Shape, canvas: &mut SvgCanvas) {
        match shape {
            Shape::Noop | Shape::Callback(_) => {}
            Shape::Vec(list) => self.emit_egui_shapes(list, canvas),
            Shape::LineSegment { points, stroke } => {
                if stroke.width > 0.0 && stroke.color.a() > 0 {
                    canvas.line(points[0], points[1], stroke.color, stroke.width);
                }
            }
            Shape::Path(path) => {
                let fill = (path.closed && path.fill.a() > 0).then_some(path.fill);
                let stroke = match path.stroke.color {
                    ColorMode::Solid(c) if path.stroke.width > 0.0 && c.a() > 0 => {
                        Some((c, path.stroke.width))
                    }
                    ColorMode::UV(_) if path.stroke.width > 0.0 => {
                        Some((Color32::GRAY, path.stroke.width))
                    }
                    _ => None,
                };
                canvas.polyline(path.points.clone(), path.closed, fill, stroke);
            }
            Shape::Band(band) => {
                if band.points.len() >= 2 && band.fill.a() > 0 {
                    let mut poly = Vec::with_capacity(band.points.len() * 2);
                    for bp in &band.points {
                        poly.push(pos2(bp.x, bp.y.min));
                    }
                    for bp in band.points.iter().rev() {
                        poly.push(pos2(bp.x, bp.y.max));
                    }
                    canvas.polyline(poly, true, Some(band.fill), None);
                }
            }
            Shape::Circle(c) => {
                let fill = (c.fill.a() > 0).then_some(c.fill);
                let stroke = (c.stroke.width > 0.0 && c.stroke.color.a() > 0)
                    .then_some((c.stroke.color, c.stroke.width));
                canvas.circle(c.center, c.radius, fill, stroke);
            }
            Shape::Ellipse(e) => {
                let n = 36usize;
                let pts: Vec<Pos2> = (0..n)
                    .map(|i| {
                        let th = (i as f32 / n as f32) * std::f32::consts::TAU;
                        pos2(
                            e.center.x + e.radius.x * th.cos(),
                            e.center.y + e.radius.y * th.sin(),
                        )
                    })
                    .collect();
                let fill = (e.fill.a() > 0).then_some(e.fill);
                let stroke = (e.stroke.width > 0.0 && e.stroke.color.a() > 0)
                    .then_some((e.stroke.color, e.stroke.width));
                canvas.polyline(pts, true, fill, stroke);
            }
            Shape::Rect(r) => {
                let fill = (r.fill.a() > 0).then_some(r.fill);
                let stroke = (r.stroke.width > 0.0 && r.stroke.color.a() > 0)
                    .then_some((r.stroke.color, r.stroke.width));
                let rounding = f32::from(r.corner_radius.nw);
                canvas.rect(r.rect, fill, stroke, rounding);
            }
            Shape::Text(ts) => {
                let raw = ts.galley.text();
                if raw.is_empty() {
                    return;
                }
                let (font_size, sec_col) = ts
                    .galley
                    .job
                    .sections
                    .first()
                    .map(|s| (s.format.font_id.size, s.format.color))
                    .unwrap_or((12.0, Color32::PLACEHOLDER));
                let color = if let Some(ov) = ts.override_text_color {
                    ov
                } else if sec_col != Color32::PLACEHOLDER && sec_col.a() > 0 {
                    sec_col
                } else if ts.fallback_color != Color32::PLACEHOLDER && ts.fallback_color.a() > 0 {
                    ts.fallback_color
                } else {
                    self.theme.text_color
                };
                canvas.text(
                    pos2(ts.pos.x, ts.pos.y + font_size * 0.82),
                    raw.to_owned(),
                    font_size,
                    color,
                    TextAnchor::Start,
                    ts.angle.to_degrees(),
                    false,
                );
            }
            Shape::Mesh(mesh) => {
                if mesh.texture_id != TextureId::default()
                    && !mesh.vertices.is_empty()
                    && let Some((tw, th, rgba)) = self.textures.get(&mesh.texture_id)
                {
                    let mut min_x = f32::INFINITY;
                    let mut max_x = f32::NEG_INFINITY;
                    let mut min_y = f32::INFINITY;
                    let mut max_y = f32::NEG_INFINITY;
                    for v in &mesh.vertices {
                        min_x = min_x.min(v.pos.x);
                        max_x = max_x.max(v.pos.x);
                        min_y = min_y.min(v.pos.y);
                        max_y = max_y.max(v.pos.y);
                    }
                    if min_x.is_finite() && max_x > min_x && max_y > min_y {
                        canvas.raster_image(
                            Rect::from_min_max(pos2(min_x, min_y), pos2(max_x, max_y)),
                            *tw,
                            *th,
                            rgba.clone(),
                        );
                    }
                    return;
                }
                for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
                    let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
                    if i0 < mesh.vertices.len() && i1 < mesh.vertices.len() && i2 < mesh.vertices.len() {
                        let (v0, v1, v2) = (mesh.vertices[i0], mesh.vertices[i1], mesh.vertices[i2]);
                        canvas.triangle([v0.pos, v1.pos, v2.pos], [v0.color, v1.color, v2.color]);
                    }
                }
            }
            Shape::QuadraticBezier(qb) => {
                let [p0, p1, p2] = qb.points;
                let pts: Vec<Pos2> = (0..=20)
                    .map(|i| {
                        let t = i as f32 / 20.0;
                        let u = 1.0 - t;
                        pos2(
                            u * u * p0.x + 2.0 * u * t * p1.x + t * t * p2.x,
                            u * u * p0.y + 2.0 * u * t * p1.y + t * t * p2.y,
                        )
                    })
                    .collect();
                let fill = (qb.closed && qb.fill.a() > 0).then_some(qb.fill);
                let stroke = match qb.stroke.color {
                    ColorMode::Solid(c) if qb.stroke.width > 0.0 && c.a() > 0 => {
                        Some((c, qb.stroke.width))
                    }
                    _ => None,
                };
                canvas.polyline(pts, qb.closed, fill, stroke);
            }
            Shape::CubicBezier(cb) => {
                let [p0, p1, p2, p3] = cb.points;
                let pts: Vec<Pos2> = (0..=24)
                    .map(|i| {
                        let t = i as f32 / 24.0;
                        let u = 1.0 - t;
                        pos2(
                            u * u * u * p0.x
                                + 3.0 * u * u * t * p1.x
                                + 3.0 * u * t * t * p2.x
                                + t * t * t * p3.x,
                            u * u * u * p0.y
                                + 3.0 * u * u * t * p1.y
                                + 3.0 * u * t * t * p2.y
                                + t * t * t * p3.y,
                        )
                    })
                    .collect();
                let fill = (cb.closed && cb.fill.a() > 0).then_some(cb.fill);
                let stroke = match cb.stroke.color {
                    ColorMode::Solid(c) if cb.stroke.width > 0.0 && c.a() > 0 => {
                        Some((c, cb.stroke.width))
                    }
                    _ => None,
                };
                canvas.polyline(pts, cb.closed, fill, stroke);
            }
        }
    }
}

/// Trait implemented across all [`egui_plot::PlotItem`]s (and custom exportables) for unified SVG/PNG export.
pub trait SvgExportable {
    /// Data bounds of the item for auto-fitting the exported viewport.
    fn export_bounds(&self) -> PlotBounds;

    /// Optional legend `(label, swatch_color)` entry.
    fn legend_entry(&self) -> Option<(String, Color32)> {
        None
    }

    /// Initializes any range-dependent or lazy state prior to export.
    fn prepare(&mut self, _x_range: RangeInclusive<f64>) {}

    /// Emits vector and/or raster primitives onto `canvas`.
    fn export_svg(&self, ctx: &SvgExportContext<'_>, canvas: &mut SvgCanvas);
}

impl<T: PlotItem> SvgExportable for T {
    fn export_bounds(&self) -> PlotBounds {
        self.bounds()
    }

    fn legend_entry(&self) -> Option<(String, Color32)> {
        let name = self.name();
        (!name.is_empty()).then(|| (name.to_owned(), self.color()))
    }

    fn prepare(&mut self, x_range: RangeInclusive<f64>) {
        self.initialize(x_range);
    }

    fn export_svg(&self, ctx: &SvgExportContext<'_>, canvas: &mut SvgCanvas) {
        let mut shapes = Vec::new();
        self.shapes(ctx.ui, ctx.transform, &mut shapes);
        ctx.emit_egui_shapes(&shapes, canvas);
    }
}

/// Renders a [`Colorbar`] onto `canvas` inside `rect` using a crisp SVG `<linearGradient>`.
#[cfg(feature = "colormaps")]
pub fn export_colorbar_to_canvas(
    colorbar: &Colorbar,
    rect: Rect,
    theme: &PlotTheme,
    canvas: &mut SvgCanvas,
) {
    let vertical = colorbar.get_orientation() == ColorbarOrientation::Vertical;
    let bar_w = if vertical { 16.0 } else { (rect.width() - 12.0).max(8.0) };
    let bar_h = if vertical { (rect.height() - 16.0).max(8.0) } else { 16.0 };
    let bar_rect = Rect::from_min_size(pos2(rect.left(), rect.top() + 8.0), vec2(bar_w, bar_h));

    let n = colorbar.get_steps().clamp(8, 64);
    let stops: Vec<ExportGradientStop> = (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            ExportGradientStop {
                offset: t,
                color: colorbar.colormap().sample(f64::from(t)),
            }
        })
        .collect();
    canvas.linear_gradient_rect(bar_rect, vertical, stops, Some((theme.axis_color, 1.0)));

    if let Some((vmin, vmax)) = colorbar.norm().range()
        && colorbar.get_tick_count() >= 2
        && vmax > vmin
    {
        let tc = colorbar.get_tick_count();
        for i in 0..tc {
            let t = i as f64 / (tc - 1) as f64;
            let value = vmin + (vmax - vmin) * t;
            let label = Colorbar::format_tick_value(value);
            if vertical {
                let y = egui::lerp(bar_rect.bottom()..=bar_rect.top(), t as f32);
                canvas.line(
                    pos2(bar_rect.right(), y),
                    pos2(bar_rect.right() + 4.0, y),
                    theme.axis_color,
                    1.0,
                );
                canvas.text(
                    pos2(bar_rect.right() + 6.0, y + 3.5),
                    label,
                    theme.tick_font_size,
                    theme.text_color,
                    TextAnchor::Start,
                    0.0,
                    false,
                );
            } else {
                let x = egui::lerp(bar_rect.left()..=bar_rect.right(), t as f32);
                canvas.line(
                    pos2(x, bar_rect.bottom()),
                    pos2(x, bar_rect.bottom() + 4.0),
                    theme.axis_color,
                    1.0,
                );
                canvas.text(
                    pos2(x, bar_rect.bottom() + 14.0),
                    label,
                    theme.tick_font_size,
                    theme.text_color,
                    TextAnchor::Middle,
                    0.0,
                    false,
                );
            }
        }
    }

    if let Some(title) = colorbar.title_text() {
        let pos = if vertical {
            pos2(bar_rect.right() + 58.0, bar_rect.center().y)
        } else {
            pos2(bar_rect.center().x, bar_rect.bottom() + 30.0)
        };
        canvas.text(
            pos,
            title.to_owned(),
            theme.tick_font_size,
            theme.text_color,
            TextAnchor::Middle,
            if vertical { -90.0 } else { 0.0 },
            false,
        );
    }
}

/// Builds complete figure scenes (background, grid, ticks, items, legends, colorbars) for SVG/PNG export.
pub struct FigureExporter {
    width: f32,
    height: f32,
    theme: PlotTheme,
    title: Option<String>,
    xlabel: Option<String>,
    ylabel: Option<String>,
    x_scale: AxisScale,
    y_scale: AxisScale,
    explicit_bounds: Option<PlotBounds>,
    show_legend: bool,
    show_axes: bool,
    #[cfg(feature = "colormaps")]
    colorbar: Option<Colorbar>,
    items: Vec<Box<dyn SvgExportable>>,
}

impl Default for FigureExporter {
    fn default() -> Self {
        Self::new()
    }
}

impl FigureExporter {
    /// Creates an empty `800 x 500` exporter with [`PlotTheme::publication_light`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 800.0,
            height: 500.0,
            theme: PlotTheme::publication_light(),
            title: None,
            xlabel: None,
            ylabel: None,
            x_scale: AxisScale::Linear,
            y_scale: AxisScale::Linear,
            explicit_bounds: None,
            show_legend: true,
            show_axes: true,
            #[cfg(feature = "colormaps")]
            colorbar: None,
            items: Vec::new(),
        }
    }

    /// Sets figure dimensions in logical points (`800 x 500` by default).
    #[must_use]
    pub fn size(mut self, width: f32, height: f32) -> Self {
        self.width = width.max(120.0);
        self.height = height.max(100.0);
        self
    }

    /// Sets the [`PlotTheme`] used for axes, gridlines, background, and text.
    #[must_use]
    pub fn theme(mut self, theme: PlotTheme) -> Self {
        self.theme = theme;
        self
    }

    /// Sets the figure title.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Sets the X-axis label.
    #[must_use]
    pub fn xlabel(mut self, label: impl Into<String>) -> Self {
        self.xlabel = Some(label.into());
        self
    }

    /// Sets the Y-axis label.
    #[must_use]
    pub fn ylabel(mut self, label: impl Into<String>) -> Self {
        self.ylabel = Some(label.into());
        self
    }

    /// Sets the X-axis [`AxisScale`] for tick formatting.
    #[must_use]
    pub fn x_scale(mut self, scale: AxisScale) -> Self {
        self.x_scale = scale;
        self
    }

    /// Sets the Y-axis [`AxisScale`] for tick formatting.
    #[must_use]
    pub fn y_scale(mut self, scale: AxisScale) -> Self {
        self.y_scale = scale;
        self
    }

    /// Overrides the auto-computed plot bounds.
    #[must_use]
    pub fn bounds(mut self, bounds: PlotBounds) -> Self {
        self.explicit_bounds = Some(bounds);
        self
    }

    /// Controls whether the series legend box is rendered (`true` by default).
    #[must_use]
    pub const fn show_legend(mut self, show: bool) -> Self {
        self.show_legend = show;
        self
    }

    /// Controls whether ticks, tick labels and gridlines are drawn (`true` by default). Turn them
    /// off for items whose coordinates carry no meaning, such as word clouds and graph layouts.
    #[must_use]
    pub const fn show_axes(mut self, show: bool) -> Self {
        self.show_axes = show;
        self
    }

    /// Docks a [`Colorbar`] on the right side of the exported figure.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn colorbar(mut self, colorbar: Colorbar) -> Self {
        self.colorbar = Some(colorbar);
        self
    }

    /// Adds any [`SvgExportable`] (including any [`PlotItem`]) to the figure.
    pub fn add_item<T: SvgExportable + 'static>(&mut self, item: T) {
        self.items.push(Box::new(item));
    }

    /// Builder variant of [`Self::add_item`].
    #[must_use]
    pub fn item<T: SvgExportable + 'static>(mut self, item: T) -> Self {
        self.add_item(item);
        self
    }

    fn compute_bounds(&self) -> PlotBounds {
        if let Some(b) = self.explicit_bounds
            && b.is_valid()
        {
            return sanitize_bounds(b);
        }
        let mut union = PlotBounds::NOTHING;
        for it in &self.items {
            let b = it.export_bounds();
            if b.is_valid() {
                union.merge(&b);
            }
        }
        sanitize_bounds(union)
    }

    /// Executes layout and vector primitive emission into an [`SvgCanvas`].
    #[must_use]
    pub fn build_canvas(&mut self) -> SvgCanvas {
        let mut canvas = SvgCanvas::new(self.width, self.height);
        canvas.rect(
            Rect::from_min_size(Pos2::ZERO, vec2(self.width, self.height)),
            Some(self.theme.background),
            None,
            0.0,
        );

        let left_margin = if self.ylabel.is_some() { 72.0 } else { 58.0 };
        #[cfg(feature = "colormaps")]
        let has_cb = self.colorbar.is_some();
        #[cfg(not(feature = "colormaps"))]
        let has_cb = false;
        let right_margin = if has_cb { 104.0 } else { 24.0 };
        let top_margin = if self.title.is_some() { 44.0 } else { 22.0 };
        let bottom_margin = if self.xlabel.is_some() { 50.0 } else { 36.0 };

        let plot_rect = Rect::from_min_max(
            pos2(left_margin, top_margin),
            pos2(
                (self.width - right_margin).max(left_margin + 40.0),
                (self.height - bottom_margin).max(top_margin + 40.0),
            ),
        );

        canvas.rect(plot_rect, Some(self.theme.plot_background), None, 0.0);

        let bounds = self.compute_bounds();
        let x_min = bounds.min()[0];
        let x_max = bounds.max()[0];
        let y_min = bounds.min()[1];
        let y_max = bounds.max()[1];

        let (x_ticks, x_step) = compute_ticks(&self.x_scale, x_min, x_max, 6);
        let (y_ticks, y_step) = compute_ticks(&self.y_scale, y_min, y_max, 5);

        let map_x = |u: f64| {
            let t = ((u - x_min) / (x_max - x_min).max(1e-12)) as f32;
            plot_rect.left() + t * plot_rect.width()
        };
        let map_y = |v: f64| {
            let t = ((v - y_min) / (y_max - y_min).max(1e-12)) as f32;
            plot_rect.bottom() - t * plot_rect.height()
        };

        if self.show_axes {
            // Gridlines & tick labels
            for &u in &x_ticks {
                let sx = map_x(u);
                if self.theme.show_grid {
                    canvas.line(
                        pos2(sx, plot_rect.top()),
                        pos2(sx, plot_rect.bottom()),
                        self.theme.grid_color,
                        0.8,
                    );
                }
                canvas.line(
                    pos2(sx, plot_rect.bottom()),
                    pos2(sx, plot_rect.bottom() + 4.0),
                    self.theme.axis_color,
                    1.0,
                );
                canvas.text(
                    pos2(sx, plot_rect.bottom() + 15.0),
                    self.x_scale.format_tick(u, x_step),
                    self.theme.tick_font_size,
                    self.theme.text_color,
                    TextAnchor::Middle,
                    0.0,
                    false,
                );
            }

            for &v in &y_ticks {
                let sy = map_y(v);
                if self.theme.show_grid {
                    canvas.line(
                        pos2(plot_rect.left(), sy),
                        pos2(plot_rect.right(), sy),
                        self.theme.grid_color,
                        0.8,
                    );
                }
                canvas.line(
                    pos2(plot_rect.left() - 4.0, sy),
                    pos2(plot_rect.left(), sy),
                    self.theme.axis_color,
                    1.0,
                );
                canvas.text(
                    pos2(plot_rect.left() - 7.0, sy + 3.5),
                    self.y_scale.format_tick(v, y_step),
                    self.theme.tick_font_size,
                    self.theme.text_color,
                    TextAnchor::End,
                    0.0,
                    false,
                );
            }
        }

        // Clipped plot items via 2-frame headless egui session (frame 1 uploads textures, frame 2 captures).
        let transform = PlotTransform::new(plot_rect, bounds, false);
        for it in &mut self.items {
            it.prepare(x_min..=x_max);
        }

        let ctx = egui::Context::default();
        self.theme.apply_to_ctx(&ctx);
        let raw_input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(self.width, self.height))),
            ..Default::default()
        };

        let mut textures: HashMap<TextureId, (u32, u32, Vec<u8>)> = HashMap::new();
        let mut scratch = SvgCanvas::new(self.width, self.height);

        let mut out1 = ctx.run_ui(raw_input.clone(), |ui| {
            let exp_ctx = SvgExportContext {
                ui,
                transform: &transform,
                theme: &self.theme,
                frame: plot_rect,
                textures: &textures,
            };
            for it in &self.items {
                it.export_svg(&exp_ctx, &mut scratch);
            }
        });
        for (id, deltas) in std::mem::take(&mut out1.textures_delta.set) {
            for delta in deltas {
                let egui::ImageData::Color(cimg) = delta.image;
                let rgba: Vec<u8> = cimg
                    .pixels
                    .iter()
                    .flat_map(|p| p.to_srgba_unmultiplied())
                    .collect();
                textures.insert(id, (cimg.width() as u32, cimg.height() as u32, rgba));
            }
        }
        out1.textures_delta.clear();

        canvas.push_clip(plot_rect);
        let mut out2 = ctx.run_ui(raw_input, |ui| {
            let exp_ctx = SvgExportContext {
                ui,
                transform: &transform,
                theme: &self.theme,
                frame: plot_rect,
                textures: &textures,
            };
            for it in &self.items {
                it.export_svg(&exp_ctx, &mut canvas);
            }
        });
        out2.textures_delta.clear();
        canvas.pop_clip();

        // Axis box / spines
        if self.theme.show_box {
            canvas.rect(plot_rect, None, Some((self.theme.axis_color, 1.1)), 0.0);
        } else {
            canvas.line(
                plot_rect.left_bottom(),
                plot_rect.right_bottom(),
                self.theme.axis_color,
                1.1,
            );
            canvas.line(
                plot_rect.left_top(),
                plot_rect.left_bottom(),
                self.theme.axis_color,
                1.1,
            );
        }

        // Docked colorbar
        #[cfg(feature = "colormaps")]
        if let Some(cb) = &self.colorbar {
            let cb_rect = Rect::from_min_max(
                pos2(plot_rect.right() + 14.0, plot_rect.top()),
                pos2(self.width - 8.0, plot_rect.bottom()),
            );
            export_colorbar_to_canvas(cb, cb_rect, &self.theme, &mut canvas);
        }

        // Legend box (top-right inside plot frame)
        if self.show_legend {
            let entries: Vec<(String, Color32)> =
                self.items.iter().filter_map(|it| it.legend_entry()).collect();
            if !entries.is_empty() {
                let row_h = 16.0;
                let max_chars = entries.iter().map(|(l, _)| l.chars().count()).max().unwrap_or(4);
                let leg_w = (34.0 + max_chars as f32 * 6.5).clamp(80.0, plot_rect.width() * 0.48);
                let leg_h = (entries.len() as f32 * row_h + 10.0).min(plot_rect.height() * 0.6);
                let leg_rect = Rect::from_min_size(
                    pos2(plot_rect.right() - leg_w - 8.0, plot_rect.top() + 8.0),
                    vec2(leg_w, leg_h),
                );
                canvas.rect(
                    leg_rect,
                    Some(self.theme.legend_background),
                    Some((self.theme.legend_border, 0.9)),
                    3.0,
                );
                canvas.push_clip(leg_rect);
                for (i, (label, col)) in entries.iter().enumerate() {
                    let cy = leg_rect.top() + 12.0 + i as f32 * row_h;
                    if cy > leg_rect.bottom() - 4.0 {
                        break;
                    }
                    canvas.line(
                        pos2(leg_rect.left() + 8.0, cy - 3.5),
                        pos2(leg_rect.left() + 22.0, cy - 3.5),
                        *col,
                        2.5,
                    );
                    canvas.text(
                        pos2(leg_rect.left() + 27.0, cy),
                        label.clone(),
                        self.theme.tick_font_size,
                        self.theme.text_color,
                        TextAnchor::Start,
                        0.0,
                        false,
                    );
                }
                canvas.pop_clip();
            }
        }

        // Title and axis labels
        if let Some(title) = &self.title {
            canvas.text(
                pos2(plot_rect.center().x, 24.0),
                title.clone(),
                self.theme.title_font_size,
                self.theme.text_color,
                TextAnchor::Middle,
                0.0,
                true,
            );
        }
        if let Some(xlabel) = &self.xlabel {
            canvas.text(
                pos2(plot_rect.center().x, self.height - 12.0),
                xlabel.clone(),
                self.theme.label_font_size,
                self.theme.text_color,
                TextAnchor::Middle,
                0.0,
                false,
            );
        }
        if let Some(ylabel) = &self.ylabel {
            canvas.text(
                pos2(18.0, plot_rect.center().y),
                ylabel.clone(),
                self.theme.label_font_size,
                self.theme.text_color,
                TextAnchor::Middle,
                -90.0,
                false,
            );
        }

        canvas
    }

    /// Exports this figure as an SVG 1.1 document string.
    #[must_use]
    pub fn to_svg(&mut self) -> String {
        self.build_canvas().to_svg()
    }

    /// Rasterizes this figure to `RGBA8` at `dpi_scale` (requires `export-png`).
    #[cfg(feature = "export-png")]
    pub fn to_rgba(&mut self, dpi_scale: f32) -> Result<image::RgbaImage, ExportError> {
        self.build_canvas().to_rgba(dpi_scale)
    }

    /// Encodes this figure to PNG bytes at `dpi_scale` (requires `export-png`).
    #[cfg(feature = "export-png")]
    pub fn to_png(&mut self, dpi_scale: f32) -> Result<Vec<u8>, ExportError> {
        self.build_canvas().to_png(dpi_scale)
    }
}

/// Composes a `rows x cols` grid of [`FigureExporter`] panels into a unified SVG or PNG export.
pub struct SubplotExporter {
    rows: usize,
    cols: usize,
    panel_width: f32,
    panel_height: f32,
    panels: Vec<Option<FigureExporter>>,
}

impl SubplotExporter {
    /// Creates a `rows x cols` subplot grid with default `800 x 500` panel sizing.
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        let rows = rows.max(1);
        let cols = cols.max(1);
        Self {
            rows,
            cols,
            panel_width: 800.0,
            panel_height: 500.0,
            panels: (0..rows * cols).map(|_| None).collect(),
        }
    }

    /// Overrides the individual panel size in logical points.
    #[must_use]
    pub fn panel_size(mut self, width: f32, height: f32) -> Self {
        self.panel_width = width.max(120.0);
        self.panel_height = height.max(100.0);
        self
    }

    /// Places a [`FigureExporter`] at `(row, col)` (0-based).
    pub fn set_panel(&mut self, row: usize, col: usize, figure: FigureExporter) {
        if row < self.rows && col < self.cols {
            let fig = figure.size(self.panel_width, self.panel_height);
            self.panels[row * self.cols + col] = Some(fig);
        }
    }

    /// Builder variant of [`Self::set_panel`].
    #[must_use]
    pub fn panel(mut self, row: usize, col: usize, figure: FigureExporter) -> Self {
        self.set_panel(row, col, figure);
        self
    }

    /// Composes all panels into a single unified [`SvgCanvas`].
    #[must_use]
    pub fn build_canvas(&mut self) -> SvgCanvas {
        let total_w = self.panel_width * self.cols as f32;
        let total_h = self.panel_height * self.rows as f32;
        let mut combined = SvgCanvas::new(total_w, total_h);
        for (i, slot) in self.panels.iter_mut().enumerate() {
            let row = i / self.cols;
            let col = i % self.cols;
            let dx = col as f32 * self.panel_width;
            let dy = row as f32 * self.panel_height;
            let sub = if let Some(fig) = slot {
                fig.build_canvas()
            } else {
                FigureExporter::new()
                    .size(self.panel_width, self.panel_height)
                    .build_canvas()
            };
            combined.append_offset(&sub, dx, dy);
        }
        combined
    }

    /// Serializes the subplot grid to SVG 1.1 (nesting sub-`<svg x="..." y="...">` elements when `rows*cols > 1`).
    #[must_use]
    pub fn to_svg(&mut self) -> String {
        if self.panels.len() == 1 {
            return if let Some(fig) = &mut self.panels[0] {
                fig.to_svg()
            } else {
                FigureExporter::new()
                    .size(self.panel_width, self.panel_height)
                    .to_svg()
            };
        }
        use std::fmt::Write as _;
        let total_w = self.panel_width * self.cols as f32;
        let total_h = self.panel_height * self.rows as f32;
        let mut out = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{total_w:.0}\" height=\"{total_h:.0}\">\n"
        );
        for (i, slot) in self.panels.iter_mut().enumerate() {
            let row = i / self.cols;
            let col = i % self.cols;
            let tile = if let Some(fig) = slot {
                fig.to_svg()
            } else {
                FigureExporter::new()
                    .size(self.panel_width, self.panel_height)
                    .to_svg()
            };
            let rest = tile.strip_prefix("<svg ").unwrap_or(&tile);
            let _ = write!(
                out,
                "<svg x=\"{}\" y=\"{}\" {rest}",
                (col as f32 * self.panel_width).round() as i32,
                (row as f32 * self.panel_height).round() as i32
            );
        }
        out.push_str("</svg>\n");
        out
    }

    /// Rasterizes the full grid to `RGBA8` at `dpi_scale` (requires `export-png`).
    #[cfg(feature = "export-png")]
    pub fn to_rgba(&mut self, dpi_scale: f32) -> Result<image::RgbaImage, ExportError> {
        self.build_canvas().to_rgba(dpi_scale)
    }

    /// Encodes the full grid to PNG bytes at `dpi_scale` (requires `export-png`).
    #[cfg(feature = "export-png")]
    pub fn to_png(&mut self, dpi_scale: f32) -> Result<Vec<u8>, ExportError> {
        self.build_canvas().to_png(dpi_scale)
    }
}

/// Captures an arbitrary themed [`egui::Ui`] closure (such as `PolarPlot`, `PieChart`, `SankeyPlot`,
/// `PairGrid`, `JointGrid`, or `Clustermap`) into an [`SvgCanvas`].
pub fn export_ui_to_canvas(
    width: f32,
    height: f32,
    theme: &PlotTheme,
    mut build_fn: impl FnMut(&mut Ui),
) -> SvgCanvas {
    let width = width.max(64.0);
    let height = height.max(64.0);
    let ctx = egui::Context::default();
    theme.apply_to_ctx(&ctx);
    let raw_input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, height))),
        ..Default::default()
    };

    let mut out1 = ctx.run_ui(raw_input.clone(), &mut build_fn);
    let mut textures: HashMap<TextureId, (u32, u32, Vec<u8>)> = HashMap::new();
    for (id, deltas) in std::mem::take(&mut out1.textures_delta.set) {
        for delta in deltas {
            let egui::ImageData::Color(cimg) = delta.image;
            let rgba: Vec<u8> = cimg
                .pixels
                .iter()
                .flat_map(|p| p.to_srgba_unmultiplied())
                .collect();
            textures.insert(id, (cimg.width() as u32, cimg.height() as u32, rgba));
        }
    }
    out1.textures_delta.clear();

    let mut out2 = ctx.run_ui(raw_input, &mut build_fn);
    for (id, deltas) in std::mem::take(&mut out2.textures_delta.set) {
        for delta in deltas {
            let egui::ImageData::Color(cimg) = delta.image;
            let rgba: Vec<u8> = cimg
                .pixels
                .iter()
                .flat_map(|p| p.to_srgba_unmultiplied())
                .collect();
            textures.insert(id, (cimg.width() as u32, cimg.height() as u32, rgba));
        }
    }
    out2.textures_delta.clear();

    let mut canvas = SvgCanvas::new(width, height);
    canvas.rect(
        Rect::from_min_size(Pos2::ZERO, vec2(width, height)),
        Some(theme.background),
        None,
        0.0,
    );

    let full_rect = Rect::from_min_size(Pos2::ZERO, vec2(width, height));
    let dummy_transform = PlotTransform::new(
        full_rect,
        PlotBounds::from_min_max([0.0, 0.0], [1.0, 1.0]),
        false,
    );

    let _ = ctx.run_ui(
        RawInput {
            screen_rect: Some(full_rect),
            ..Default::default()
        },
        |ui| {
            let exp_ctx = SvgExportContext {
                ui,
                transform: &dummy_transform,
                theme,
                frame: full_rect,
                textures: &textures,
            };
            for clipped in &out2.shapes {
                canvas.push_clip(clipped.clip_rect);
                exp_ctx.emit_shape(&clipped.shape, &mut canvas);
                canvas.pop_clip();
            }
        },
    );

    canvas
}

/// Captures an arbitrary themed [`egui::Ui`] widget closure directly to an SVG 1.1 document string.
#[must_use]
pub fn export_ui_to_svg(
    width: f32,
    height: f32,
    theme: &PlotTheme,
    build_fn: impl FnMut(&mut Ui),
) -> String {
    export_ui_to_canvas(width, height, theme, build_fn).to_svg()
}

/// Captures an arbitrary themed [`egui::Ui`] widget closure to high-DPI PNG bytes.
#[cfg(feature = "export-png")]
pub fn export_ui_to_png(
    width: f32,
    height: f32,
    dpi_scale: f32,
    theme: &PlotTheme,
    build_fn: impl FnMut(&mut Ui),
) -> Result<Vec<u8>, ExportError> {
    export_ui_to_canvas(width, height, theme, build_fn).to_png(dpi_scale)
}

fn sanitize_bounds(b: PlotBounds) -> PlotBounds {
    if !b.is_valid() {
        return PlotBounds::from_min_max([0.0, 0.0], [1.0, 1.0]);
    }
    let mut x0 = b.min()[0];
    let mut x1 = b.max()[0];
    let mut y0 = b.min()[1];
    let mut y1 = b.max()[1];
    if (x1 - x0).abs() <= 1e-12 {
        x0 -= 0.5;
        x1 += 0.5;
    } else {
        let pad = (x1 - x0) * 0.02;
        x0 -= pad;
        x1 += pad;
    }
    if (y1 - y0).abs() <= 1e-12 {
        y0 -= 0.5;
        y1 += 0.5;
    } else {
        let pad = (y1 - y0) * 0.04;
        y0 -= pad;
        y1 += pad;
    }
    PlotBounds::from_min_max([x0, y0], [x1, y1])
}

fn compute_ticks(scale: &AxisScale, min_u: f64, max_u: f64, target_count: usize) -> (Vec<f64>, f64) {
    let span = (max_u - min_u).abs();
    if !span.is_finite() || span <= 1e-12 {
        return (vec![min_u], 1.0);
    }
    match scale {
        AxisScale::Log { .. } => {
            let start = min_u.ceil() as i64;
            let end = max_u.floor() as i64;
            if end >= start && (end - start) <= 10 {
                let ticks: Vec<f64> = (start..=end).map(|k| k as f64).collect();
                if !ticks.is_empty() {
                    return (ticks, 1.0);
                }
            }
        }
        AxisScale::Categorical(labels) if !labels.is_empty() => {
            let start = (min_u.ceil() as i64).max(0);
            let end = (max_u.floor() as i64).min(labels.len() as i64 - 1);
            if end >= start {
                let stride = ((end - start) as usize / target_count.max(1)).max(1);
                let ticks: Vec<f64> = (start..=end)
                    .step_by(stride)
                    .map(|k| k as f64)
                    .collect();
                return (ticks, 1.0);
            }
        }
        _ => {}
    }

    let raw_step = span / target_count.max(2) as f64;
    let mag = 10.0_f64.powf(raw_step.log10().floor());
    let norm = raw_step / mag;
    let step = mag
        * if norm <= 1.2 {
            1.0
        } else if norm <= 2.4 {
            2.0
        } else if norm <= 5.5 {
            5.0
        } else {
            10.0
        };
    let k0 = (min_u / step).ceil() as i64;
    let k1 = (max_u / step).floor() as i64;
    let mut ticks = Vec::new();
    for k in k0..=k1 {
        let v = k as f64 * step;
        if v >= min_u - step * 1e-6 && v <= max_u + step * 1e-6 {
            ticks.push(v);
        }
        if ticks.len() >= 16 {
            break;
        }
    }
    if ticks.is_empty() {
        ticks.push(0.5 * (min_u + max_u));
    }
    (ticks, step)
}
