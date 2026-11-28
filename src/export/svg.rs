//! Vector scene representation and pure-Rust SVG 1.1 encoder.

use std::fmt::{self, Write as _};

use egui::{Color32, Pos2, Rect, Vec2};

/// Error returned by image or document export operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExportError {
    /// Requested canvas width, height, or DPI scale is invalid or overflowed bounds.
    InvalidDimensions {
        /// Canvas width in pixels.
        width: u32,
        /// Canvas height in pixels.
        height: u32,
    },
    /// Underlying image encoding error.
    Encode(String),
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid export dimensions: {width}x{height}")
            }
            Self::Encode(msg) => write!(f, "export encode error: {msg}"),
        }
    }
}

impl std::error::Error for ExportError {}

/// Horizontal alignment anchor for exported text elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TextAnchor {
    /// Left-aligned (SVG `text-anchor="start"`).
    #[default]
    Start,
    /// Center-aligned (SVG `text-anchor="middle"`).
    Middle,
    /// Right-aligned (SVG `text-anchor="end"`).
    End,
}

/// Gradient color stop for [`ExportPrimitive::LinearGradientRect`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExportGradientStop {
    /// Normalized stop offset in `0.0..=1.0`.
    pub offset: f32,
    /// Stop color.
    pub color: Color32,
}

/// Typed 2D vector and embedded-raster drawing primitive stored inside [`SvgCanvas`].
#[derive(Clone, Debug, PartialEq)]
pub enum ExportPrimitive {
    /// Axis-aligned rectangle with optional fill, stroke, and corner rounding.
    Rect {
        /// Bounding rectangle in canvas points.
        rect: Rect,
        /// Optional interior fill color.
        fill: Option<Color32>,
        /// Optional `(color, width)` outline stroke.
        stroke: Option<(Color32, f32)>,
        /// Uniform corner rounding radius in points.
        rounding: f32,
        /// Optional scissor clip rectangle.
        clip: Option<Rect>,
    },
    /// Straight line segment between two points.
    Line {
        /// Start point.
        a: Pos2,
        /// End point.
        b: Pos2,
        /// Stroke color.
        color: Color32,
        /// Stroke width in points.
        width: f32,
        /// Optional scissor clip rectangle.
        clip: Option<Rect>,
    },
    /// Open polyline or closed polygon path.
    Polyline {
        /// Ordered vertex list.
        points: Vec<Pos2>,
        /// Whether the path closes back to the first vertex.
        closed: bool,
        /// Optional polygon fill color (when `closed` is `true`).
        fill: Option<Color32>,
        /// Optional `(color, width)` stroke.
        stroke: Option<(Color32, f32)>,
        /// Optional scissor clip rectangle.
        clip: Option<Rect>,
    },
    /// Circle with optional fill and stroke.
    Circle {
        /// Circle center.
        center: Pos2,
        /// Circle radius in points.
        radius: f32,
        /// Optional interior fill color.
        fill: Option<Color32>,
        /// Optional `(color, width)` outline stroke.
        stroke: Option<(Color32, f32)>,
        /// Optional scissor clip rectangle.
        clip: Option<Rect>,
    },
    /// Filled triangle with per-vertex colors (interpolated across the face).
    Triangle {
        /// Three triangle vertices in screen points.
        pts: [Pos2; 3],
        /// Per-vertex colors.
        colors: [Color32; 3],
        /// Optional scissor clip rectangle.
        clip: Option<Rect>,
    },
    /// Text run with font size, anchor alignment, and optional clockwise rotation.
    Text {
        /// Anchor point in canvas points (SVG baseline / aligned reference).
        pos: Pos2,
        /// Text content (XML-escaped automatically on SVG serialization).
        text: String,
        /// Font size in points.
        size: f32,
        /// Text color.
        color: Color32,
        /// Horizontal anchor.
        anchor: TextAnchor,
        /// Clockwise rotation angle in degrees around `pos`.
        rotation_deg: f32,
        /// Whether bold weight is requested.
        bold: bool,
        /// Optional scissor clip rectangle.
        clip: Option<Rect>,
    },
    /// Axis-aligned rectangle filled with a multi-stop linear gradient (e.g., colorbars).
    LinearGradientRect {
        /// Bounding rectangle in canvas points.
        rect: Rect,
        /// When `true`, bottom-to-top (`0.0` at bottom, `1.0` at top); otherwise left-to-right.
        vertical: bool,
        /// Gradient color stops ordered by `offset`.
        stops: Vec<ExportGradientStop>,
        /// Optional `(color, width)` border stroke.
        stroke: Option<(Color32, f32)>,
        /// Optional scissor clip rectangle.
        clip: Option<Rect>,
    },
    /// Embedded straight-RGBA raster image stretched into `rect` (e.g., heatmaps/spectrograms).
    RasterImage {
        /// Destination rectangle in canvas points.
        rect: Rect,
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
        /// Row-major `RGBA8` unmultiplied pixels (`4 * width * height` bytes).
        rgba: Vec<u8>,
        /// Optional scissor clip rectangle.
        clip: Option<Rect>,
    },
}

/// Resolution-independent vector + embedded-raster scene exportable to SVG or high-DPI PNG.
#[derive(Clone, Debug, PartialEq)]
pub struct SvgCanvas {
    width: f32,
    height: f32,
    primitives: Vec<ExportPrimitive>,
    clip_stack: Vec<Rect>,
}

impl SvgCanvas {
    /// Creates an empty canvas with logical dimensions `width x height` in points.
    #[must_use]
    pub fn new(width: f32, height: f32) -> Self {
        Self {
            width: width.max(1.0),
            height: height.max(1.0),
            primitives: Vec::new(),
            clip_stack: Vec::new(),
        }
    }

    /// Logical width in points.
    #[must_use]
    pub const fn width(&self) -> f32 {
        self.width
    }

    /// Logical height in points.
    #[must_use]
    pub const fn height(&self) -> f32 {
        self.height
    }

    /// Recorded primitives in paint order.
    #[must_use]
    pub fn primitives(&self) -> &[ExportPrimitive] {
        &self.primitives
    }

    fn current_clip(&self) -> Option<Rect> {
        self.clip_stack.last().copied()
    }

    /// Pushes a scissor clip rectangle intersected with any active parent clip.
    pub fn push_clip(&mut self, rect: Rect) {
        let clipped = if let Some(prev) = self.current_clip() {
            prev.intersect(rect)
        } else {
            rect
        };
        self.clip_stack.push(clipped);
    }

    /// Pops the most recent scissor clip rectangle.
    pub fn pop_clip(&mut self) {
        self.clip_stack.pop();
    }

    /// Records a rectangle primitive.
    pub fn rect(
        &mut self,
        rect: Rect,
        fill: Option<Color32>,
        stroke: Option<(Color32, f32)>,
        rounding: f32,
    ) {
        self.primitives.push(ExportPrimitive::Rect {
            rect,
            fill,
            stroke,
            rounding: rounding.max(0.0),
            clip: self.current_clip(),
        });
    }

    /// Records a single line segment.
    pub fn line(&mut self, a: Pos2, b: Pos2, color: Color32, width: f32) {
        if !(a.is_finite() && b.is_finite()) || width <= 0.0 || color == Color32::TRANSPARENT {
            return;
        }
        self.primitives.push(ExportPrimitive::Line {
            a,
            b,
            color,
            width,
            clip: self.current_clip(),
        });
    }

    /// Records an open or closed polyline path.
    pub fn polyline(
        &mut self,
        points: Vec<Pos2>,
        closed: bool,
        fill: Option<Color32>,
        stroke: Option<(Color32, f32)>,
    ) {
        if points.len() < 2 {
            return;
        }
        self.primitives.push(ExportPrimitive::Polyline {
            points,
            closed,
            fill,
            stroke,
            clip: self.current_clip(),
        });
    }

    /// Records a circle primitive.
    pub fn circle(
        &mut self,
        center: Pos2,
        radius: f32,
        fill: Option<Color32>,
        stroke: Option<(Color32, f32)>,
    ) {
        if !center.is_finite() || radius <= 0.0 {
            return;
        }
        self.primitives.push(ExportPrimitive::Circle {
            center,
            radius,
            fill,
            stroke,
            clip: self.current_clip(),
        });
    }

    /// Records a vertex-colored triangle primitive.
    pub fn triangle(&mut self, pts: [Pos2; 3], colors: [Color32; 3]) {
        if pts.iter().any(|p| !p.is_finite()) {
            return;
        }
        self.primitives.push(ExportPrimitive::Triangle {
            pts,
            colors,
            clip: self.current_clip(),
        });
    }

    /// Records a text primitive.
    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        pos: Pos2,
        text: impl Into<String>,
        size: f32,
        color: Color32,
        anchor: TextAnchor,
        rotation_deg: f32,
        bold: bool,
    ) {
        let text = text.into();
        if text.is_empty() || !pos.is_finite() || size <= 0.0 {
            return;
        }
        self.primitives.push(ExportPrimitive::Text {
            pos,
            text,
            size,
            color,
            anchor,
            rotation_deg,
            bold,
            clip: self.current_clip(),
        });
    }

    /// Records a linear gradient rectangle primitive.
    pub fn linear_gradient_rect(
        &mut self,
        rect: Rect,
        vertical: bool,
        stops: Vec<ExportGradientStop>,
        stroke: Option<(Color32, f32)>,
    ) {
        if stops.is_empty() || rect.width() <= 0.0 || rect.height() <= 0.0 {
            return;
        }
        self.primitives.push(ExportPrimitive::LinearGradientRect {
            rect,
            vertical,
            stops,
            stroke,
            clip: self.current_clip(),
        });
    }

    /// Records an embedded RGBA raster image primitive.
    pub fn raster_image(&mut self, rect: Rect, width: u32, height: u32, rgba: Vec<u8>) {
        if width == 0
            || height == 0
            || rgba.len() != (width as usize) * (height as usize) * 4
            || rect.width() <= 0.0
            || rect.height() <= 0.0
        {
            return;
        }
        self.primitives.push(ExportPrimitive::RasterImage {
            rect,
            width,
            height,
            rgba,
            clip: self.current_clip(),
        });
    }

    /// Appends all primitives from `other`, translating coordinates and clip rects by `(dx, dy)`.
    pub fn append_offset(&mut self, other: &SvgCanvas, dx: f32, dy: f32) {
        let delta = Vec2::new(dx, dy);
        for prim in &other.primitives {
            let shifted = match prim {
                ExportPrimitive::Rect {
                    rect,
                    fill,
                    stroke,
                    rounding,
                    clip,
                } => ExportPrimitive::Rect {
                    rect: rect.translate(delta),
                    fill: *fill,
                    stroke: *stroke,
                    rounding: *rounding,
                    clip: clip.map(|c| c.translate(delta)),
                },
                ExportPrimitive::Line {
                    a,
                    b,
                    color,
                    width,
                    clip,
                } => ExportPrimitive::Line {
                    a: *a + delta,
                    b: *b + delta,
                    color: *color,
                    width: *width,
                    clip: clip.map(|c| c.translate(delta)),
                },
                ExportPrimitive::Polyline {
                    points,
                    closed,
                    fill,
                    stroke,
                    clip,
                } => ExportPrimitive::Polyline {
                    points: points.iter().map(|&p| p + delta).collect(),
                    closed: *closed,
                    fill: *fill,
                    stroke: *stroke,
                    clip: clip.map(|c| c.translate(delta)),
                },
                ExportPrimitive::Circle {
                    center,
                    radius,
                    fill,
                    stroke,
                    clip,
                } => ExportPrimitive::Circle {
                    center: *center + delta,
                    radius: *radius,
                    fill: *fill,
                    stroke: *stroke,
                    clip: clip.map(|c| c.translate(delta)),
                },
                ExportPrimitive::Triangle { pts, colors, clip } => ExportPrimitive::Triangle {
                    pts: [pts[0] + delta, pts[1] + delta, pts[2] + delta],
                    colors: *colors,
                    clip: clip.map(|c| c.translate(delta)),
                },
                ExportPrimitive::Text {
                    pos,
                    text,
                    size,
                    color,
                    anchor,
                    rotation_deg,
                    bold,
                    clip,
                } => ExportPrimitive::Text {
                    pos: *pos + delta,
                    text: text.clone(),
                    size: *size,
                    color: *color,
                    anchor: *anchor,
                    rotation_deg: *rotation_deg,
                    bold: *bold,
                    clip: clip.map(|c| c.translate(delta)),
                },
                ExportPrimitive::LinearGradientRect {
                    rect,
                    vertical,
                    stops,
                    stroke,
                    clip,
                } => ExportPrimitive::LinearGradientRect {
                    rect: rect.translate(delta),
                    vertical: *vertical,
                    stops: stops.clone(),
                    stroke: *stroke,
                    clip: clip.map(|c| c.translate(delta)),
                },
                ExportPrimitive::RasterImage {
                    rect,
                    width,
                    height,
                    rgba,
                    clip,
                } => ExportPrimitive::RasterImage {
                    rect: rect.translate(delta),
                    width: *width,
                    height: *height,
                    rgba: rgba.clone(),
                    clip: clip.map(|c| c.translate(delta)),
                },
            };
            self.primitives.push(shifted);
        }
    }

    /// Serializes this canvas into a standalone SVG 1.1 document string.
    #[must_use]
    pub fn to_svg(&self) -> String {
        let mut defs = String::new();
        let mut body = String::new();
        let mut clip_ids: Vec<(Rect, String)> = Vec::new();
        let mut grad_id = 0usize;

        for prim in &self.primitives {
            match prim {
                ExportPrimitive::Rect {
                    rect,
                    fill,
                    stroke,
                    rounding,
                    clip,
                } => {
                    let clip_attr = resolve_clip_attr(*clip, &mut clip_ids, &mut defs);
                    let fill_attr = svg_fill_attr(*fill);
                    let stroke_attr = svg_stroke_attr(*stroke);
                    let rx_attr = if *rounding > 0.01 {
                        format!(" rx=\"{:.2}\" ry=\"{:.2}\"", rounding, rounding)
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        body,
                        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"{rx_attr}{fill_attr}{stroke_attr}{clip_attr}/>",
                        rect.left(),
                        rect.top(),
                        rect.width().max(0.0),
                        rect.height().max(0.0),
                    );
                }
                ExportPrimitive::Line {
                    a,
                    b,
                    color,
                    width,
                    clip,
                } => {
                    let clip_attr = resolve_clip_attr(*clip, &mut clip_ids, &mut defs);
                    let (hex, alpha) = color_hex_alpha(*color);
                    let op = if alpha < 0.999 {
                        format!(" stroke-opacity=\"{alpha:.3}\"")
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        body,
                        "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{hex}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"{op}{clip_attr}/>",
                        a.x, a.y, b.x, b.y
                    );
                }
                ExportPrimitive::Polyline {
                    points,
                    closed,
                    fill,
                    stroke,
                    clip,
                } => {
                    let clip_attr = resolve_clip_attr(*clip, &mut clip_ids, &mut defs);
                    let fill_attr = svg_fill_attr(*fill);
                    let stroke_attr = svg_stroke_attr(*stroke);
                    let mut d = String::with_capacity(points.len() * 14);
                    for (i, p) in points.iter().enumerate() {
                        let cmd = if i == 0 { 'M' } else { 'L' };
                        let _ = write!(d, "{cmd}{:.2},{:.2}", p.x, p.y);
                    }
                    if *closed {
                        d.push('Z');
                    }
                    let _ = writeln!(
                        body,
                        "<path d=\"{d}\" stroke-linejoin=\"round\" stroke-linecap=\"round\"{fill_attr}{stroke_attr}{clip_attr}/>",
                    );
                }
                ExportPrimitive::Circle {
                    center,
                    radius,
                    fill,
                    stroke,
                    clip,
                } => {
                    let clip_attr = resolve_clip_attr(*clip, &mut clip_ids, &mut defs);
                    let fill_attr = svg_fill_attr(*fill);
                    let stroke_attr = svg_stroke_attr(*stroke);
                    let _ = writeln!(
                        body,
                        "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{radius:.2}\"{fill_attr}{stroke_attr}{clip_attr}/>",
                        center.x, center.y
                    );
                }
                ExportPrimitive::Triangle { pts, colors, clip } => {
                    let clip_attr = resolve_clip_attr(*clip, &mut clip_ids, &mut defs);
                    let avg = avg_color(colors);
                    let (hex, alpha) = color_hex_alpha(avg);
                    let op = if alpha < 0.999 {
                        format!(" fill-opacity=\"{alpha:.3}\"")
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        body,
                        "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{hex}\"{op} stroke=\"none\"{clip_attr}/>",
                        pts[0].x, pts[0].y, pts[1].x, pts[1].y, pts[2].x, pts[2].y
                    );
                }
                ExportPrimitive::Text {
                    pos,
                    text,
                    size,
                    color,
                    anchor,
                    rotation_deg,
                    bold,
                    clip,
                } => {
                    let clip_attr = resolve_clip_attr(*clip, &mut clip_ids, &mut defs);
                    let (hex, alpha) = color_hex_alpha(*color);
                    let op = if alpha < 0.999 {
                        format!(" fill-opacity=\"{alpha:.3}\"")
                    } else {
                        String::new()
                    };
                    let anchor_str = match anchor {
                        TextAnchor::Start => "start",
                        TextAnchor::Middle => "middle",
                        TextAnchor::End => "end",
                    };
                    let rot_attr = if rotation_deg.abs() > 0.01 {
                        format!(" transform=\"rotate({rotation_deg:.2} {:.2} {:.2})\"", pos.x, pos.y)
                    } else {
                        String::new()
                    };
                    let weight_attr = if *bold { " font-weight=\"bold\"" } else { "" };
                    let _ = writeln!(
                        body,
                        "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{size:.2}\" text-anchor=\"{anchor_str}\" fill=\"{hex}\"{op}{weight_attr}{rot_attr}{clip_attr}>{}</text>",
                        pos.x,
                        pos.y,
                        svg_escape(text),
                    );
                }
                ExportPrimitive::LinearGradientRect {
                    rect,
                    vertical,
                    stops,
                    stroke,
                    clip,
                } => {
                    let clip_attr = resolve_clip_attr(*clip, &mut clip_ids, &mut defs);
                    let id = format!("grad_{grad_id}");
                    grad_id += 1;
                    let (x1, y1, x2, y2) = if *vertical {
                        ("0%", "100%", "0%", "0%")
                    } else {
                        ("0%", "0%", "100%", "0%")
                    };
                    let _ = writeln!(
                        defs,
                        "<linearGradient id=\"{id}\" x1=\"{x1}\" y1=\"{y1}\" x2=\"{x2}\" y2=\"{y2}\">"
                    );
                    for s in stops {
                        let (hex, alpha) = color_hex_alpha(s.color);
                        let _ = writeln!(
                            defs,
                            "  <stop offset=\"{:.2}%\" stop-color=\"{hex}\" stop-opacity=\"{alpha:.3}\"/>",
                            s.offset.clamp(0.0, 1.0) * 100.0
                        );
                    }
                    defs.push_str("</linearGradient>\n");
                    let stroke_attr = svg_stroke_attr(*stroke);
                    let _ = writeln!(
                        body,
                        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"url(#{id})\"{stroke_attr}{clip_attr}/>",
                        rect.left(),
                        rect.top(),
                        rect.width().max(0.0),
                        rect.height().max(0.0),
                    );
                }
                ExportPrimitive::RasterImage {
                    rect,
                    width,
                    height,
                    rgba,
                    clip,
                } => {
                    let clip_attr = resolve_clip_attr(*clip, &mut clip_ids, &mut defs);
                    let png_bytes = encode_uncompressed_png(*width, *height, rgba);
                    let b64 = encode_base64(&png_bytes);
                    let _ = writeln!(
                        body,
                        "<image x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" preserveAspectRatio=\"none\" image-rendering=\"pixelated\" href=\"data:image/png;base64,{b64}\"{clip_attr}/>",
                        rect.left(),
                        rect.top(),
                        rect.width().max(0.0),
                        rect.height().max(0.0),
                    );
                }
            }
        }

        let mut out = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{:.2}\" height=\"{:.2}\" viewBox=\"0 0 {:.2} {:.2}\" font-family=\"sans-serif\">\n",
            self.width, self.height, self.width, self.height
        );
        if !defs.is_empty() {
            out.push_str("<defs>\n");
            out.push_str(&defs);
            out.push_str("</defs>\n");
        }
        out.push_str(&body);
        out.push_str("</svg>\n");
        out
    }

    /// Rasterizes this canvas to an `RGBA8` image at `dpi_scale` (requires `export-png` feature).
    #[cfg(feature = "export-png")]
    pub fn to_rgba(&self, dpi_scale: f32) -> Result<image::RgbaImage, ExportError> {
        crate::export::png::rasterize_canvas(self, dpi_scale)
    }

    /// Encodes this canvas as PNG bytes at `dpi_scale` (requires `export-png` feature).
    #[cfg(feature = "export-png")]
    pub fn to_png(&self, dpi_scale: f32) -> Result<Vec<u8>, ExportError> {
        crate::export::png::encode_canvas_png(self, dpi_scale)
    }
}

fn resolve_clip_attr(
    clip: Option<Rect>,
    clip_ids: &mut Vec<(Rect, String)>,
    defs: &mut String,
) -> String {
    let Some(c) = clip else {
        return String::new();
    };
    if let Some((_, id)) = clip_ids.iter().find(|(r, _)| {
        (r.min.x - c.min.x).abs() < 1e-2
            && (r.min.y - c.min.y).abs() < 1e-2
            && (r.max.x - c.max.x).abs() < 1e-2
            && (r.max.y - c.max.y).abs() < 1e-2
    }) {
        return format!(" clip-path=\"url(#{id})\"");
    }
    let id = format!("clip_{}", clip_ids.len());
    let _ = writeln!(
        defs,
        "<clipPath id=\"{id}\"><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"/></clipPath>",
        c.left(),
        c.top(),
        c.width().max(0.0),
        c.height().max(0.0),
    );
    clip_ids.push((c, id.clone()));
    format!(" clip-path=\"url(#{id})\"")
}

fn color_hex_alpha(color: Color32) -> (String, f32) {
    let [r, g, b, a] = color.to_srgba_unmultiplied();
    (format!("#{r:02x}{g:02x}{b:02x}"), a as f32 / 255.0)
}

fn svg_fill_attr(fill: Option<Color32>) -> String {
    match fill {
        Some(c) if c.a() > 0 => {
            let (hex, alpha) = color_hex_alpha(c);
            if alpha < 0.999 {
                format!(" fill=\"{hex}\" fill-opacity=\"{alpha:.3}\"")
            } else {
                format!(" fill=\"{hex}\"")
            }
        }
        _ => " fill=\"none\"".to_owned(),
    }
}

fn svg_stroke_attr(stroke: Option<(Color32, f32)>) -> String {
    match stroke {
        Some((c, w)) if w > 0.0 && c.a() > 0 => {
            let (hex, alpha) = color_hex_alpha(c);
            if alpha < 0.999 {
                format!(" stroke=\"{hex}\" stroke-width=\"{w:.2}\" stroke-opacity=\"{alpha:.3}\"")
            } else {
                format!(" stroke=\"{hex}\" stroke-width=\"{w:.2}\"")
            }
        }
        _ => " stroke=\"none\"".to_owned(),
    }
}

fn avg_color(colors: &[Color32; 3]) -> Color32 {
    let c0 = colors[0].to_srgba_unmultiplied();
    let c1 = colors[1].to_srgba_unmultiplied();
    let c2 = colors[2].to_srgba_unmultiplied();
    let avg = |i: usize| ((c0[i] as u16 + c1[i] as u16 + c2[i] as u16) / 3) as u8;
    Color32::from_rgba_unmultiplied(avg(0), avg(1), avg(2), avg(3))
}

fn svg_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

fn encode_uncompressed_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = width as usize * 4;
    let raw_len = height as usize * (1 + row_bytes);
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..height as usize {
        raw.push(0); // filter type 0 (None)
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }

    // Zlib stream using uncompressed DEFLATE stored blocks (max 65535 bytes per block).
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() || raw.is_empty() {
        let take = (raw.len() - offset).min(65_535);
        let is_last = offset + take == raw.len();
        zlib.push(u8::from(is_last));
        let len = take as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + take]);
        offset += take;
        if raw.is_empty() {
            break;
        }
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(64 + zlib.len());
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}
