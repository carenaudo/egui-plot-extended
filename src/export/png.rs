//! High-DPI CPU rasterizer and PNG encoder for [`SvgCanvas`].

use std::io::Cursor;
use std::sync::LazyLock;

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use egui::{Color32, Pos2, Rect};
use image::{DynamicImage, ImageFormat, RgbaImage};

use crate::export::svg::{ExportError, ExportGradientStop, ExportPrimitive, SvgCanvas, TextAnchor};

static FONT: LazyLock<FontRef<'static>> = LazyLock::new(|| {
    FontRef::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT).expect("bundled Ubuntu Light font")
});

/// Rasterizes an [`SvgCanvas`] into an `RGBA8` image scaled by `dpi_scale`.
pub fn rasterize_canvas(canvas: &SvgCanvas, dpi_scale: f32) -> Result<RgbaImage, ExportError> {
    let scale = dpi_scale.clamp(0.5, 6.0);
    let width = (canvas.width() * scale).round().max(1.0) as u32;
    let height = (canvas.height() * scale).round().max(1.0) as u32;
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(ExportError::InvalidDimensions { width, height });
    }

    let mut img = RgbaImage::new(width, height);
    for prim in canvas.primitives() {
        match prim {
            ExportPrimitive::Rect {
                rect,
                fill,
                stroke,
                rounding,
                clip,
            } => {
                let bounds = clip_px(*clip, width, height, scale);
                let srect = scale_rect(*rect, scale);
                if let Some(fill) = *fill
                    && fill.a() > 0
                {
                    fill_rounded_rect(&mut img, srect, *rounding * scale, fill, bounds);
                }
                if let Some((color, sw)) = *stroke
                    && sw > 0.0
                    && color.a() > 0
                {
                    stroke_rect(&mut img, srect, sw * scale, color, bounds);
                }
            }
            ExportPrimitive::Line {
                a,
                b,
                color,
                width: lw,
                clip,
            } => {
                let bounds = clip_px(*clip, width, height, scale);
                draw_capsule_line(
                    &mut img,
                    Pos2::new(a.x * scale, a.y * scale),
                    Pos2::new(b.x * scale, b.y * scale),
                    *lw * scale,
                    *color,
                    bounds,
                );
            }
            ExportPrimitive::Polyline {
                points,
                closed,
                fill,
                stroke,
                clip,
            } => {
                let bounds = clip_px(*clip, width, height, scale);
                let scaled: Vec<Pos2> = points
                    .iter()
                    .map(|p| Pos2::new(p.x * scale, p.y * scale))
                    .collect();
                if *closed
                    && let Some(fill) = *fill
                    && fill.a() > 0
                {
                    fill_polygon(&mut img, &scaled, fill, bounds);
                }
                if let Some((color, sw)) = *stroke
                    && sw > 0.0
                    && color.a() > 0
                {
                    let sw = sw * scale;
                    for pair in scaled.windows(2) {
                        draw_capsule_line(&mut img, pair[0], pair[1], sw, color, bounds);
                    }
                    if *closed && scaled.len() >= 2 {
                        draw_capsule_line(
                            &mut img,
                            *scaled.last().unwrap(),
                            scaled[0],
                            sw,
                            color,
                            bounds,
                        );
                    }
                }
            }
            ExportPrimitive::Circle {
                center,
                radius,
                fill,
                stroke,
                clip,
            } => {
                let bounds = clip_px(*clip, width, height, scale);
                let c = Pos2::new(center.x * scale, center.y * scale);
                let r = *radius * scale;
                if let Some(fill) = *fill
                    && fill.a() > 0
                {
                    fill_circle(&mut img, c, r, fill, bounds);
                }
                if let Some((color, sw)) = *stroke
                    && sw > 0.0
                    && color.a() > 0
                {
                    stroke_circle(&mut img, c, r, sw * scale, color, bounds);
                }
            }
            ExportPrimitive::Triangle { pts, colors, clip } => {
                let bounds = clip_px(*clip, width, height, scale);
                let spts = [
                    Pos2::new(pts[0].x * scale, pts[0].y * scale),
                    Pos2::new(pts[1].x * scale, pts[1].y * scale),
                    Pos2::new(pts[2].x * scale, pts[2].y * scale),
                ];
                fill_triangle(&mut img, spts, *colors, bounds);
            }
            ExportPrimitive::Text {
                pos,
                text,
                size,
                color,
                anchor,
                rotation_deg,
                bold: _,
                clip,
            } => {
                let bounds = clip_px(*clip, width, height, scale);
                draw_text(
                    &mut img,
                    Pos2::new(pos.x * scale, pos.y * scale),
                    text,
                    *size * scale,
                    *color,
                    *anchor,
                    *rotation_deg,
                    bounds,
                );
            }
            ExportPrimitive::LinearGradientRect {
                rect,
                vertical,
                stops,
                stroke,
                clip,
            } => {
                let bounds = clip_px(*clip, width, height, scale);
                let srect = scale_rect(*rect, scale);
                fill_gradient_rect(&mut img, srect, *vertical, stops, bounds);
                if let Some((color, sw)) = *stroke
                    && sw > 0.0
                    && color.a() > 0
                {
                    stroke_rect(&mut img, srect, sw * scale, color, bounds);
                }
            }
            ExportPrimitive::RasterImage {
                rect,
                width: rw,
                height: rh,
                rgba,
                clip,
            } => {
                let bounds = clip_px(*clip, width, height, scale);
                let srect = scale_rect(*rect, scale);
                blit_rgba(&mut img, srect, *rw, *rh, rgba, bounds);
            }
        }
    }

    Ok(img)
}

/// Rasterizes `canvas` at `dpi_scale` and encodes it as PNG bytes.
pub fn encode_canvas_png(canvas: &SvgCanvas, dpi_scale: f32) -> Result<Vec<u8>, ExportError> {
    let img = rasterize_canvas(canvas, dpi_scale)?;
    let mut cursor = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img)
        .write_to(&mut cursor, ImageFormat::Png)
        .map_err(|err| ExportError::Encode(err.to_string()))?;
    Ok(cursor.into_inner())
}

#[derive(Clone, Copy)]
struct PxBounds {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

fn clip_px(clip: Option<Rect>, w: u32, h: u32, scale: f32) -> PxBounds {
    let (mut x0, mut y0, mut x1, mut y1) = (0, 0, w as i32 - 1, h as i32 - 1);
    if let Some(c) = clip {
        x0 = x0.max((c.left() * scale).floor() as i32);
        y0 = y0.max((c.top() * scale).floor() as i32);
        x1 = x1.min((c.right() * scale).ceil() as i32);
        y1 = y1.min((c.bottom() * scale).ceil() as i32);
    }
    PxBounds { x0, y0, x1, y1 }
}

fn scale_rect(r: Rect, s: f32) -> Rect {
    Rect::from_min_max(
        Pos2::new(r.left() * s, r.top() * s),
        Pos2::new(r.right() * s, r.bottom() * s),
    )
}

#[inline]
fn blend_px(img: &mut RgbaImage, x: i32, y: i32, src_rgba: [u8; 4], cov: f32) {
    let [sr, sg, sb, sa] = src_rgba;
    if x < 0 || y < 0 || x as u32 >= img.width() || y as u32 >= img.height() || sa == 0 || cov <= 0.0 {
        return;
    }
    let a = ((sa as f32 / 255.0) * cov).clamp(0.0, 1.0);
    if a <= 0.001 {
        return;
    }
    let px = img.get_pixel_mut(x as u32, y as u32);
    let dst_a = px.0[3] as f32 / 255.0;
    let out_a = a + dst_a * (1.0 - a);
    if out_a <= 1e-5 {
        return;
    }
    for (c, &src) in [sr, sg, sb].iter().enumerate() {
        let dst = px.0[c] as f32 * dst_a;
        let out = (src as f32 * a + dst * (1.0 - a)) / out_a;
        px.0[c] = out.round().clamp(0.0, 255.0) as u8;
    }
    px.0[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}

fn fill_rounded_rect(img: &mut RgbaImage, rect: Rect, rounding: f32, color: Color32, bounds: PxBounds) {
    let rgba = color.to_srgba_unmultiplied();
    let x0 = (rect.left().floor() as i32).max(bounds.x0);
    let x1 = (rect.right().ceil() as i32).min(bounds.x1);
    let y0 = (rect.top().floor() as i32).max(bounds.y0);
    let y1 = (rect.bottom().ceil() as i32).min(bounds.y1);
    let r = rounding.clamp(0.0, (rect.width().min(rect.height()) * 0.5).max(0.0));
    let cx = rect.center().x;
    let cy = rect.center().y;
    let hx = (rect.width() * 0.5 - r).max(0.0);
    let hy = (rect.height() * 0.5 - r).max(0.0);

    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            if r <= 0.25 {
                if px >= rect.left() && px <= rect.right() && py >= rect.top() && py <= rect.bottom() {
                    blend_px(img, x, y, rgba, 1.0);
                }
            } else {
                let dx = ((px - cx).abs() - hx).max(0.0);
                let dy = ((py - cy).abs() - hy).max(0.0);
                let d = (dx * dx + dy * dy).sqrt() - r;
                if d <= 0.5 {
                    let cov = (0.5 - d).clamp(0.0, 1.0);
                    blend_px(img, x, y, rgba, cov);
                }
            }
        }
    }
}

fn stroke_rect(img: &mut RgbaImage, rect: Rect, width: f32, color: Color32, bounds: PxBounds) {
    let c0 = rect.left_top();
    let c1 = rect.right_top();
    let c2 = rect.right_bottom();
    let c3 = rect.left_bottom();
    draw_capsule_line(img, c0, c1, width, color, bounds);
    draw_capsule_line(img, c1, c2, width, color, bounds);
    draw_capsule_line(img, c2, c3, width, color, bounds);
    draw_capsule_line(img, c3, c0, width, color, bounds);
}

fn draw_capsule_line(
    img: &mut RgbaImage,
    a: Pos2,
    b: Pos2,
    width: f32,
    color: Color32,
    bounds: PxBounds,
) {
    let rgba = color.to_srgba_unmultiplied();
    if rgba[3] == 0 {
        return;
    }
    let half = (width * 0.5).max(0.45);
    let pad = half.ceil() as i32 + 1;
    let x0 = (a.x.min(b.x).floor() as i32 - pad).max(bounds.x0);
    let x1 = (a.x.max(b.x).ceil() as i32 + pad).min(bounds.x1);
    let y0 = (a.y.min(b.y).floor() as i32 - pad).max(bounds.y0);
    let y1 = (a.y.max(b.y).ceil() as i32 + pad).min(bounds.y1);
    let vx = b.x - a.x;
    let vy = b.y - a.y;
    let len2 = vx * vx + vy * vy;

    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            let t = if len2 > 1e-6 {
                (((px - a.x) * vx + (py - a.y) * vy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cx = a.x + t * vx;
            let cy = a.y + t * vy;
            let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            if dist <= half + 0.65 {
                let cov = (half + 0.5 - dist).clamp(0.0, 1.0);
                blend_px(img, x, y, rgba, cov);
            }
        }
    }
}

fn fill_circle(img: &mut RgbaImage, c: Pos2, r: f32, color: Color32, bounds: PxBounds) {
    let rgba = color.to_srgba_unmultiplied();
    let pad = r.ceil() as i32 + 1;
    let x0 = (c.x.floor() as i32 - pad).max(bounds.x0);
    let x1 = (c.x.ceil() as i32 + pad).min(bounds.x1);
    let y0 = (c.y.floor() as i32 - pad).max(bounds.y0);
    let y1 = (c.y.ceil() as i32 + pad).min(bounds.y1);

    for y in y0..=y1 {
        let dy = y as f32 + 0.5 - c.y;
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - c.x;
            let d = (dx * dx + dy * dy).sqrt();
            if d <= r + 0.65 {
                let cov = (r + 0.5 - d).clamp(0.0, 1.0);
                blend_px(img, x, y, rgba, cov);
            }
        }
    }
}

fn stroke_circle(
    img: &mut RgbaImage,
    c: Pos2,
    r: f32,
    width: f32,
    color: Color32,
    bounds: PxBounds,
) {
    let rgba = color.to_srgba_unmultiplied();
    let half = (width * 0.5).max(0.45);
    let pad = (r + half).ceil() as i32 + 1;
    let x0 = (c.x.floor() as i32 - pad).max(bounds.x0);
    let x1 = (c.x.ceil() as i32 + pad).min(bounds.x1);
    let y0 = (c.y.floor() as i32 - pad).max(bounds.y0);
    let y1 = (c.y.ceil() as i32 + pad).min(bounds.y1);

    for y in y0..=y1 {
        let dy = y as f32 + 0.5 - c.y;
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - c.x;
            let d = ((dx * dx + dy * dy).sqrt() - r).abs();
            if d <= half + 0.65 {
                let cov = (half + 0.5 - d).clamp(0.0, 1.0);
                blend_px(img, x, y, rgba, cov);
            }
        }
    }
}

fn fill_polygon(img: &mut RgbaImage, pts: &[Pos2], color: Color32, bounds: PxBounds) {
    if pts.len() < 3 {
        return;
    }
    let rgba = color.to_srgba_unmultiplied();
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in pts {
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    let y0 = (min_y.floor() as i32).max(bounds.y0);
    let y1 = (max_y.ceil() as i32).min(bounds.y1);
    let n = pts.len();
    let mut xs = Vec::with_capacity(n);

    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        xs.clear();
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            if (a.y <= py && b.y > py) || (b.y <= py && a.y > py) {
                let t = (py - a.y) / (b.y - a.y);
                xs.push(a.x + t * (b.x - a.x));
            }
        }
        xs.sort_by(f32::total_cmp);
        for &[span0, span1] in xs.as_chunks::<2>().0 {
            let sx0 = (span0.floor() as i32).max(bounds.x0);
            let sx1 = (span1.ceil() as i32).min(bounds.x1);
            for x in sx0..=sx1 {
                let px = x as f32 + 0.5;
                if px >= span0 && px <= span1 {
                    blend_px(img, x, y, rgba, 1.0);
                }
            }
        }
    }
}

fn fill_triangle(img: &mut RgbaImage, pts: [Pos2; 3], colors: [Color32; 3], bounds: PxBounds) {
    let cross = |a: Pos2, b: Pos2, c: Pos2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let area = cross(pts[0], pts[1], pts[2]);
    if area.abs() <= 1e-6 {
        return;
    }
    let c0 = colors[0].to_srgba_unmultiplied();
    let c1 = colors[1].to_srgba_unmultiplied();
    let c2 = colors[2].to_srgba_unmultiplied();

    let x0 = (pts[0].x.min(pts[1].x).min(pts[2].x).floor() as i32).max(bounds.x0);
    let x1 = (pts[0].x.max(pts[1].x).max(pts[2].x).ceil() as i32).min(bounds.x1);
    let y0 = (pts[0].y.min(pts[1].y).min(pts[2].y).floor() as i32).max(bounds.y0);
    let y1 = (pts[0].y.max(pts[1].y).max(pts[2].y).ceil() as i32).min(bounds.y1);

    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        for x in x0..=x1 {
            let p = Pos2::new(x as f32 + 0.5, py);
            let w0 = cross(pts[1], pts[2], p) / area;
            let w1 = cross(pts[2], pts[0], p) / area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                let lerp = |i: usize| {
                    (w0 * c0[i] as f32 + w1 * c1[i] as f32 + w2 * c2[i] as f32)
                        .round()
                        .clamp(0.0, 255.0) as u8
                };
                blend_px(img, x, y, [lerp(0), lerp(1), lerp(2), lerp(3)], 1.0);
            }
        }
    }
}

fn fill_gradient_rect(
    img: &mut RgbaImage,
    rect: Rect,
    vertical: bool,
    stops: &[ExportGradientStop],
    bounds: PxBounds,
) {
    let x0 = (rect.left().floor() as i32).max(bounds.x0);
    let x1 = (rect.right().ceil() as i32).min(bounds.x1);
    let y0 = (rect.top().floor() as i32).max(bounds.y0);
    let y1 = (rect.bottom().ceil() as i32).min(bounds.y1);
    let w = rect.width().max(1.0);
    let h = rect.height().max(1.0);

    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        if py < rect.top() || py > rect.bottom() {
            continue;
        }
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            if px < rect.left() || px > rect.right() {
                continue;
            }
            let t = if vertical {
                ((rect.bottom() - py) / h).clamp(0.0, 1.0)
            } else {
                ((px - rect.left()) / w).clamp(0.0, 1.0)
            };
            let rgba = sample_stops(stops, t).to_srgba_unmultiplied();
            blend_px(img, x, y, rgba, 1.0);
        }
    }
}

fn sample_stops(stops: &[ExportGradientStop], t: f32) -> Color32 {
    if stops.len() == 1 || t <= stops[0].offset {
        return stops[0].color;
    }
    let last = stops.last().unwrap();
    if t >= last.offset {
        return last.color;
    }
    for win in stops.windows(2) {
        if t >= win[0].offset && t <= win[1].offset {
            let span = (win[1].offset - win[0].offset).max(1e-6);
            let f = (t - win[0].offset) / span;
            let a = win[0].color.to_srgba_unmultiplied();
            let b = win[1].color.to_srgba_unmultiplied();
            let mix = |i: usize| (a[i] as f32 * (1.0 - f) + b[i] as f32 * f).round() as u8;
            return Color32::from_rgba_unmultiplied(mix(0), mix(1), mix(2), mix(3));
        }
    }
    last.color
}

fn blit_rgba(
    img: &mut RgbaImage,
    rect: Rect,
    src_w: u32,
    src_h: u32,
    rgba: &[u8],
    bounds: PxBounds,
) {
    let x0 = (rect.left().floor() as i32).max(bounds.x0);
    let x1 = (rect.right().ceil() as i32).min(bounds.x1);
    let y0 = (rect.top().floor() as i32).max(bounds.y0);
    let y1 = (rect.bottom().ceil() as i32).min(bounds.y1);
    let w = rect.width().max(1.0);
    let h = rect.height().max(1.0);

    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        if py < rect.top() || py > rect.bottom() {
            continue;
        }
        let v = ((py - rect.top()) / h).clamp(0.0, 0.999_999);
        let sy = ((v * src_h as f32) as u32).min(src_h - 1);
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            if px < rect.left() || px > rect.right() {
                continue;
            }
            let u = ((px - rect.left()) / w).clamp(0.0, 0.999_999);
            let sx = ((u * src_w as f32) as u32).min(src_w - 1);
            let idx = ((sy * src_w + sx) * 4) as usize;
            blend_px(
                img,
                x,
                y,
                [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]],
                1.0,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_text(
    img: &mut RgbaImage,
    pos: Pos2,
    text: &str,
    size: f32,
    color: Color32,
    anchor: TextAnchor,
    rotation_deg: f32,
    bounds: PxBounds,
) {
    let rgba = color.to_srgba_unmultiplied();
    if rgba[3] == 0 || size <= 0.5 {
        return;
    }
    let scaled = FONT.as_scaled(PxScale::from(size));
    let glyphs: Vec<_> = text.chars().map(|ch| scaled.glyph_id(ch)).collect();
    let total_w: f32 = glyphs.iter().map(|&id| scaled.h_advance(id)).sum();
    let mut pen = match anchor {
        TextAnchor::Start => 0.0,
        TextAnchor::Middle => -total_w * 0.5,
        TextAnchor::End => -total_w,
    };

    let (sin_a, cos_a) = rotation_deg.to_radians().sin_cos();
    let rotated = rotation_deg.abs() > 0.01;

    for gid in glyphs {
        let g = gid.with_scale_and_position(size, point(if rotated { 0.0 } else { pos.x + pen }, if rotated { 0.0 } else { pos.y }));
        if let Some(outline) = scaled.outline_glyph(g) {
            let px_b = outline.px_bounds();
            outline.draw(|gx, gy, alpha| {
                let lx = px_b.min.x + gx as f32 + if rotated { pen } else { 0.0 };
                let ly = px_b.min.y + gy as f32;
                let (dx, dy) = if rotated {
                    let rx = pos.x + lx * cos_a - ly * sin_a;
                    let ry = pos.y + lx * sin_a + ly * cos_a;
                    (rx.round() as i32, ry.round() as i32)
                } else {
                    (lx.round() as i32, ly.round() as i32)
                };
                if dx >= bounds.x0 && dx <= bounds.x1 && dy >= bounds.y0 && dy <= bounds.y1 {
                    blend_px(img, dx, dy, rgba, alpha);
                }
            });
        }
        pen += scaled.h_advance(gid);
    }
}
