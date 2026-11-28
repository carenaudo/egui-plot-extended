//! Portable `#![forbid(unsafe_code)]` CPU Z-buffered rasterizer, lighting, and 3D axis box.

#[cfg(feature = "export-png")]
use std::sync::LazyLock;

#[cfg(feature = "export-png")]
use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use egui::{Align2, Color32};

use crate::theme::PlotTheme;

use super::camera::{Bounds3D, ViewTransform3D, dot3, format_tick_3d, nice_ticks_3d, normalize3};

/// 3D surface and mesh shading style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ShadingMode {
    /// Unlit per-face flat colormap shading.
    Flat,
    /// Lambertian + ambient directional shading computed from triangle normals (default).
    #[default]
    Lit,
    /// Wireframe grid edges only.
    Wireframe,
    /// Lit surface paired with projected contour lines on the bounding floor (`surfc`).
    SurfaceWithContours,
}

/// Directional + ambient lighting parameters for 3D surfaces, bars, and meshes.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Lighting3D {
    /// Light direction pointing **toward** the light source in world space (normalized internally).
    pub direction: [f64; 3],
    /// Ambient light floor in `[0.0, 1.0]`.
    pub ambient: f32,
    /// Diffuse Lambertian weight in `[0.0, 1.0]`.
    pub diffuse: f32,
    /// Whether back-facing surface normals still catch diffuse light (double-sided sheets).
    pub two_sided: bool,
}

impl Default for Lighting3D {
    fn default() -> Self {
        Self {
            direction: [0.45, -0.35, 0.82],
            ambient: 0.42,
            diffuse: 0.58,
            two_sided: true,
        }
    }
}

impl Lighting3D {
    /// Computes the shaded [`Color32`] for a surface with base `color` and unit `normal`.
    #[must_use]
    pub fn shade_color(&self, color: Color32, normal: [f64; 3]) -> Color32 {
        let dir = normalize3(self.direction);
        let ndotl = dot3(normal, dir);
        let ndotl = if self.two_sided { ndotl.abs() } else { ndotl.max(0.0) } as f32;
        let factor = (self.ambient + self.diffuse * ndotl).clamp(0.0, 1.25);
        let [r, g, b, a] = color.to_srgba_unmultiplied();
        let scale = |c: u8| -> u8 { (f32::from(c) * factor).round().clamp(0.0, 255.0) as u8 };
        Color32::from_rgba_unmultiplied(scale(r), scale(g), scale(b), a)
    }
}

/// Screen-space 3D axis or tick label collected during scene rasterization.
#[derive(Clone, Debug, PartialEq)]
pub struct Label3D {
    /// Screen-space anchor coordinate inside `[0..width, 0..height]`.
    pub pos: [f32; 2],
    /// Label text content.
    pub text: String,
    /// Font size in logical/canvas pixels.
    pub size: f32,
    /// Text foreground color.
    pub color: Color32,
    /// Alignment anchor relative to `pos`.
    pub align: Align2,
}

/// Software RGBA8 + Z-buffer framebuffer used by the portable CPU 3D engine.
pub struct SoftwareCanvas3D {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    depth: Vec<f32>,
    labels: Vec<Label3D>,
    background: Color32,
}

impl SoftwareCanvas3D {
    /// Allocates a new software framebuffer cleared to `background`.
    #[must_use]
    pub fn new(width: usize, height: usize, background: Color32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let rgba = background.to_srgba_unmultiplied();
        let mut pixels = vec![0_u8; w * h * 4];
        for px in pixels.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&rgba);
        }
        Self {
            width: w,
            height: h,
            pixels,
            depth: vec![f32::NEG_INFINITY; w * h],
            labels: Vec::new(),
            background,
        }
    }

    /// Canvas width in pixels.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Canvas height in pixels.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Tight row-major RGBA8 pixel slice.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Consumes the canvas and returns `(pixels, labels)`.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u8>, Vec<Label3D>) {
        (self.pixels, self.labels)
    }

    /// Mutable access to accumulated 2D screen-space axis/tick labels.
    #[must_use]
    pub fn labels(&self) -> &[Label3D] {
        &self.labels
    }

    /// Clears color and depth buffers while keeping allocations.
    pub fn clear(&mut self, background: Color32) {
        self.background = background;
        let rgba = background.to_srgba_unmultiplied();
        for px in self.pixels.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&rgba);
        }
        self.depth.fill(f32::NEG_INFINITY);
        self.labels.clear();
    }

    /// Adds a screen-space label overlay.
    pub fn push_label(&mut self, label: Label3D) {
        self.labels.push(label);
    }

    /// Replaces the raw RGBA framebuffer pixels (used when importing a GPU `wgpu` pass before label overlay).
    pub fn copy_rgba_from(&mut self, rgba: &[u8]) {
        if rgba.len() == self.pixels.len() {
            self.pixels.copy_from_slice(rgba);
        }
    }

    /// Writes one depth-tested pixel (`depth >= current_depth` wins).
    #[inline]
    pub fn pixel(&mut self, x: i32, y: i32, depth: f32, rgba: [u8; 4]) {
        if x < 0 || y < 0 || rgba[3] == 0 {
            return;
        }
        let ux = x as usize;
        let uy = y as usize;
        if ux >= self.width || uy >= self.height {
            return;
        }
        let idx = uy * self.width + ux;
        if self.depth[idx] <= depth {
            let off = idx * 4;
            if rgba[3] == 255 {
                self.depth[idx] = depth;
                self.pixels[off..off + 4].copy_from_slice(&rgba);
            } else {
                let a = f32::from(rgba[3]) / 255.0;
                let inv = 1.0 - a;
                for (c, &src_ch) in rgba.iter().enumerate().take(3) {
                    let dst = f32::from(self.pixels[off + c]);
                    let src = f32::from(src_ch);
                    self.pixels[off + c] = (dst * inv + src * a).round().clamp(0.0, 255.0) as u8;
                }
                self.pixels[off + 3] = 255;
            }
        }
    }

    /// Draws a depth-tested circular point marker centered at projected `p`.
    pub fn draw_dot(&mut self, p: [f64; 3], color: Color32, radius: i32, depth_bias: f32) {
        let rgba = color.to_srgba_unmultiplied();
        let r = radius.max(1);
        let cx = p[0].round() as i32;
        let cy = p[1].round() as i32;
        let z = p[2] as f32 + depth_bias;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.pixel(cx + dx, cy + dy, z, rgba);
                }
            }
        }
    }

    /// Draws a Liang-Barsky clipped 3D line segment between projected endpoints `[sx, sy, depth]`.
    pub fn draw_line(
        &mut self,
        a: [f64; 3],
        b: [f64; 3],
        color: Color32,
        width: f32,
        depth_bias: f32,
    ) {
        let delta = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        for (i, edge) in [self.width.saturating_sub(1), self.height.saturating_sub(1)]
            .into_iter()
            .enumerate()
        {
            let edge = edge as f64;
            if delta[i].abs() <= 1e-12 {
                if a[i] < 0.0 || a[i] > edge {
                    return;
                }
            } else {
                let first = -a[i] / delta[i];
                let last = (edge - a[i]) / delta[i];
                t0 = t0.max(first.min(last));
                t1 = t1.min(first.max(last));
                if t1 < t0 {
                    return;
                }
            }
        }
        let p0 = [a[0] + delta[0] * t0, a[1] + delta[1] * t0, a[2] + delta[2] * t0];
        let p1 = [a[0] + delta[0] * t1, a[1] + delta[1] * t1, a[2] + delta[2] * t1];
        let steps = (p0[0] - p1[0]).abs().max((p0[1] - p1[1]).abs()).ceil() as usize;
        let rgba = color.to_srgba_unmultiplied();
        let half = ((width - 1.0) * 0.5).round() as i32;

        for step in 0..=steps {
            let t = if steps == 0 {
                0.0
            } else {
                step as f64 / steps as f64
            };
            let x = (p0[0] + (p1[0] - p0[0]) * t).round() as i32;
            let y = (p0[1] + (p1[1] - p0[1]) * t).round() as i32;
            let z = (p0[2] + (p1[2] - p0[2]) * t) as f32 + depth_bias;
            if half <= 0 {
                self.pixel(x, y, z, rgba);
            } else {
                for dy in -half..=half {
                    for dx in -half..=half {
                        self.pixel(x + dx, y + dy, z, rgba);
                    }
                }
            }
        }
    }

    /// Rasterizes a flat-colored triangle using projected coordinates `[sx, sy, depth]`.
    pub fn draw_triangle_flat(&mut self, tri: [[f64; 3]; 3], color: Color32, depth_bias: f32) {
        let rgba = color.to_srgba_unmultiplied();
        if rgba[3] == 0 {
            return;
        }
        let [a, b, c] = tri;
        let area = edge_cross(a, b, c);
        if area.abs() <= 1e-6 {
            return;
        }
        let inv_area = 1.0 / area;
        let min_x = a[0].min(b[0]).min(c[0]).floor().max(0.0) as i32;
        let max_x = a[0]
            .max(b[0])
            .max(c[0])
            .ceil()
            .min(self.width.saturating_sub(1) as f64) as i32;
        let min_y = a[1].min(b[1]).min(c[1]).floor().max(0.0) as i32;
        let max_y = a[1]
            .max(b[1])
            .max(c[1])
            .ceil()
            .min(self.height.saturating_sub(1) as f64) as i32;

        for y in min_y..=max_y {
            let py = y as f64 + 0.5;
            for x in min_x..=max_x {
                let px = x as f64 + 0.5;
                let p = [px, py, 0.0];
                let u = edge_cross(b, c, p) * inv_area;
                let v = edge_cross(c, a, p) * inv_area;
                let w = 1.0 - u - v;
                if u >= -1e-4 && v >= -1e-4 && w >= -1e-4 {
                    let z = (u * a[2] + v * b[2] + w * c[2]) as f32 + depth_bias;
                    self.pixel(x, y, z, rgba);
                }
            }
        }
    }

    /// Rasterizes a vertex-colored (Gouraud) triangle using projected coordinates `[sx, sy, depth]`.
    pub fn draw_triangle_gouraud(
        &mut self,
        tri: [[f64; 3]; 3],
        colors: [Color32; 3],
        depth_bias: f32,
    ) {
        let [a, b, c] = tri;
        let area = edge_cross(a, b, c);
        if area.abs() <= 1e-6 {
            return;
        }
        let inv_area = 1.0 / area;
        let c0 = colors[0].to_srgba_unmultiplied();
        let c1 = colors[1].to_srgba_unmultiplied();
        let c2 = colors[2].to_srgba_unmultiplied();

        let min_x = a[0].min(b[0]).min(c[0]).floor().max(0.0) as i32;
        let max_x = a[0]
            .max(b[0])
            .max(c[0])
            .ceil()
            .min(self.width.saturating_sub(1) as f64) as i32;
        let min_y = a[1].min(b[1]).min(c[1]).floor().max(0.0) as i32;
        let max_y = a[1]
            .max(b[1])
            .max(c[1])
            .ceil()
            .min(self.height.saturating_sub(1) as f64) as i32;

        for y in min_y..=max_y {
            let py = y as f64 + 0.5;
            for x in min_x..=max_x {
                let px = x as f64 + 0.5;
                let p = [px, py, 0.0];
                let u = edge_cross(b, c, p) * inv_area;
                let v = edge_cross(c, a, p) * inv_area;
                let w = 1.0 - u - v;
                if u >= -1e-4 && v >= -1e-4 && w >= -1e-4 {
                    let z = (u * a[2] + v * b[2] + w * c[2]) as f32 + depth_bias;
                    let mix = |ch: usize| -> u8 {
                        (u * f64::from(c0[ch]) + v * f64::from(c1[ch]) + w * f64::from(c2[ch]))
                            .round()
                            .clamp(0.0, 255.0) as u8
                    };
                    self.pixel(x, y, z, [mix(0), mix(1), mix(2), mix(3)]);
                }
            }
        }
    }

    /// Draws the 3D axis bounding box, back panes, tick gridlines, numeric tick labels, and axis titles.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_axes_box(
        &mut self,
        view: &ViewTransform3D,
        bounds: &Bounds3D,
        theme: &PlotTheme,
        show_box: bool,
        show_grid: bool,
        show_ticks: bool,
        xlabel: Option<&str>,
        ylabel: Option<&str>,
        zlabel: Option<&str>,
    ) {
        if !show_box && !show_grid && !show_ticks {
            return;
        }
        let eye = view.eye_dir_norm();
        // Identify which side of each axis faces AWAY from the camera (back wall).
        let back_x = if eye[0] >= 0.0 { -1.0 } else { 1.0 };
        let back_y = if eye[1] >= 0.0 { -1.0 } else { 1.0 };
        let back_z = if eye[2] >= 0.0 { -1.0 } else { 1.0 };

        let pane_color = blend_rgb(theme.plot_background, theme.grid_color, if theme.is_dark { 0.14 } else { 0.20 });
        let axis_color = theme.axis_color;
        let grid_color = theme.grid_color;

        if show_box {
            // Draw the three back panes with slight negative depth bias so surfaces sit cleanly ahead.
            let back_quads = [
                // X = back_x face
                [
                    [back_x, -1.0, -1.0],
                    [back_x, 1.0, -1.0],
                    [back_x, 1.0, 1.0],
                    [back_x, -1.0, 1.0],
                ],
                // Y = back_y face
                [
                    [-1.0, back_y, -1.0],
                    [1.0, back_y, -1.0],
                    [1.0, back_y, 1.0],
                    [-1.0, back_y, 1.0],
                ],
                // Z = back_z face (floor / ceiling)
                [
                    [-1.0, -1.0, back_z],
                    [1.0, -1.0, back_z],
                    [1.0, 1.0, back_z],
                    [-1.0, 1.0, back_z],
                ],
            ];
            for quad in back_quads {
                if let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                    view.project_norm(quad[0]),
                    view.project_norm(quad[1]),
                    view.project_norm(quad[2]),
                    view.project_norm(quad[3]),
                ) {
                    self.draw_triangle_flat([p0, p1, p2], pane_color, -0.008);
                    self.draw_triangle_flat([p0, p2, p3], pane_color, -0.008);
                }
            }

            // Draw the 9 visible edges of the three back walls.
            let edges = [
                // Floor/back_z rectangle
                ([-1.0, -1.0, back_z], [1.0, -1.0, back_z]),
                ([1.0, -1.0, back_z], [1.0, 1.0, back_z]),
                ([1.0, 1.0, back_z], [-1.0, 1.0, back_z]),
                ([-1.0, 1.0, back_z], [-1.0, -1.0, back_z]),
                // Top edges on X=back_x and Y=back_y walls
                ([back_x, -1.0, -back_z], [back_x, 1.0, -back_z]),
                ([-1.0, back_y, -back_z], [1.0, back_y, -back_z]),
                // Three vertical corners of the back walls
                ([back_x, back_y, -1.0], [back_x, back_y, 1.0]),
                ([back_x, -back_y, -1.0], [back_x, -back_y, 1.0]),
                ([-back_x, back_y, -1.0], [-back_x, back_y, 1.0]),
            ];
            for (a, b) in edges {
                if let (Some(pa), Some(pb)) = (view.project_norm(a), view.project_norm(b)) {
                    self.draw_line(pa, pb, axis_color, 1.0, -0.004);
                }
            }
        }

        let x_ticks = nice_ticks_3d(bounds.min[0], bounds.max[0], 5);
        let y_ticks = nice_ticks_3d(bounds.min[1], bounds.max[1], 5);
        let z_ticks = nice_ticks_3d(bounds.min[2], bounds.max[2], 5);

        if show_grid {
            for &tx in &x_ticks {
                let nx = bounds.normalize_axis(0, tx);
                for (a, b) in [
                    ([nx, -1.0, back_z], [nx, 1.0, back_z]),
                    ([nx, back_y, -1.0], [nx, back_y, 1.0]),
                ] {
                    if let (Some(pa), Some(pb)) = (view.project_norm(a), view.project_norm(b)) {
                        self.draw_line(pa, pb, grid_color, 1.0, -0.005);
                    }
                }
            }
            for &ty in &y_ticks {
                let ny = bounds.normalize_axis(1, ty);
                for (a, b) in [
                    ([-1.0, ny, back_z], [1.0, ny, back_z]),
                    ([back_x, ny, -1.0], [back_x, ny, 1.0]),
                ] {
                    if let (Some(pa), Some(pb)) = (view.project_norm(a), view.project_norm(b)) {
                        self.draw_line(pa, pb, grid_color, 1.0, -0.005);
                    }
                }
            }
            for &tz in &z_ticks {
                let nz = bounds.normalize_axis(2, tz);
                for (a, b) in [
                    ([back_x, -1.0, nz], [back_x, 1.0, nz]),
                    ([-1.0, back_y, nz], [1.0, back_y, nz]),
                ] {
                    if let (Some(pa), Some(pb)) = (view.project_norm(a), view.project_norm(b)) {
                        self.draw_line(pa, pb, grid_color, 1.0, -0.005);
                    }
                }
            }
        }

        if show_ticks {
            self.draw_axes_ticks_and_labels(
                view,
                bounds,
                theme,
                show_ticks,
                xlabel,
                ylabel,
                zlabel,
                0.002,
            );
        }
    }

    /// Draws numeric tick stubs along the 3 outer edges and records [`Label3D`] overlays.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_axes_ticks_and_labels(
        &mut self,
        view: &ViewTransform3D,
        bounds: &Bounds3D,
        theme: &PlotTheme,
        show_ticks: bool,
        xlabel: Option<&str>,
        ylabel: Option<&str>,
        zlabel: Option<&str>,
        tick_depth_bias: f32,
    ) {
        if !show_ticks {
            return;
        }
        let eye = view.eye_dir_norm();
        let back_x = if eye[0] >= 0.0 { -1.0 } else { 1.0 };
        let back_y = if eye[1] >= 0.0 { -1.0 } else { 1.0 };
        let back_z = if eye[2] >= 0.0 { -1.0 } else { 1.0 };
        let axis_color = theme.axis_color;

        let x_ticks = nice_ticks_3d(bounds.min[0], bounds.max[0], 5);
        let y_ticks = nice_ticks_3d(bounds.min[1], bounds.max[1], 5);
        let z_ticks = nice_ticks_3d(bounds.min[2], bounds.max[2], 5);

        let center_2d = view
            .project_norm([0.0, 0.0, 0.0])
            .unwrap_or([self.width as f64 * 0.5, self.height as f64 * 0.5, 0.0]);
        let tick_size = (theme.tick_font_size * 0.92).max(10.0);
        let title_size = theme.label_font_size.max(11.5);

        // Helper to compute normalized 2D outward vector away from box center.
        let outward_2d = |p2: [f64; 3]| -> [f64; 2] {
            let dx = p2[0] - center_2d[0];
            let dy = p2[1] - center_2d[1];
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            [dx / len, dy / len]
        };

        // X ticks & title along the front floor edge (y = -back_y, z = back_z).
        for &tx in &x_ticks {
            let nx = bounds.normalize_axis(0, tx);
            if let Some(p) = view.project_norm([nx, -back_y, back_z]) {
                let dir = outward_2d(p);
                self.draw_line(
                    p,
                    [p[0] + dir[0] * 5.0, p[1] + dir[1] * 5.0, p[2]],
                    axis_color,
                    1.0,
                    tick_depth_bias,
                );
                self.push_label(Label3D {
                    pos: [(p[0] + dir[0] * 14.0) as f32, (p[1] + dir[1] * 14.0) as f32],
                    text: format_tick_3d(tx),
                    size: tick_size,
                    color: theme.text_color,
                    align: Align2::CENTER_CENTER,
                });
            }
        }
        if let Some(xl) = xlabel.filter(|s| !s.is_empty())
            && let Some(mid) = view.project_norm([0.0, -back_y, back_z])
        {
            let dir = outward_2d(mid);
            self.push_label(Label3D {
                pos: [(mid[0] + dir[0] * 32.0) as f32, (mid[1] + dir[1] * 32.0) as f32],
                text: xl.to_owned(),
                size: title_size,
                color: theme.text_color,
                align: Align2::CENTER_CENTER,
            });
        }

        // Y ticks & title along the front floor edge (x = -back_x, z = back_z).
        for &ty in &y_ticks {
            let ny = bounds.normalize_axis(1, ty);
            if let Some(p) = view.project_norm([-back_x, ny, back_z]) {
                let dir = outward_2d(p);
                self.draw_line(
                    p,
                    [p[0] + dir[0] * 5.0, p[1] + dir[1] * 5.0, p[2]],
                    axis_color,
                    1.0,
                    tick_depth_bias,
                );
                self.push_label(Label3D {
                    pos: [(p[0] + dir[0] * 14.0) as f32, (p[1] + dir[1] * 14.0) as f32],
                    text: format_tick_3d(ty),
                    size: tick_size,
                    color: theme.text_color,
                    align: Align2::CENTER_CENTER,
                });
            }
        }
        if let Some(yl) = ylabel.filter(|s| !s.is_empty())
            && let Some(mid) = view.project_norm([-back_x, 0.0, back_z])
        {
            let dir = outward_2d(mid);
            self.push_label(Label3D {
                pos: [(mid[0] + dir[0] * 32.0) as f32, (mid[1] + dir[1] * 32.0) as f32],
                text: yl.to_owned(),
                size: title_size,
                color: theme.text_color,
                align: Align2::CENTER_CENTER,
            });
        }

        // Z ticks & title along the leftmost outer vertical edge for clean unobstructed placement.
        let (zx, zy) = [
            (back_x, -back_y),
            (-back_x, back_y),
            (back_x, back_y),
            (-back_x, -back_y),
        ]
        .into_iter()
        .min_by(|&(ax, ay), &(bx, by)| {
            let pa = view.project_norm([ax, ay, 0.0]).map_or(f64::INFINITY, |p| p[0]);
            let pb = view.project_norm([bx, by, 0.0]).map_or(f64::INFINITY, |p| p[0]);
            pa.total_cmp(&pb)
        })
        .unwrap_or((back_x, -back_y));

        for &tz in &z_ticks {
            let nz = bounds.normalize_axis(2, tz);
            if let Some(p) = view.project_norm([zx, zy, nz]) {
                self.draw_line(
                    p,
                    [p[0] - 5.0, p[1], p[2]],
                    axis_color,
                    1.0,
                    tick_depth_bias,
                );
                self.push_label(Label3D {
                    pos: [p[0] as f32 - 8.0, p[1] as f32],
                    text: format_tick_3d(tz),
                    size: tick_size,
                    color: theme.text_color,
                    align: Align2::RIGHT_CENTER,
                });
            }
        }
        if let Some(zl) = zlabel.filter(|s| !s.is_empty())
            && let Some(mid) = view.project_norm([zx, zy, 0.0])
        {
            self.push_label(Label3D {
                pos: [mid[0] as f32 - 40.0, mid[1] as f32],
                text: zl.to_owned(),
                size: title_size,
                color: theme.text_color,
                align: Align2::RIGHT_CENTER,
            });
        }
    }

    /// Renders collected [`Label3D`] overlays directly into the RGBA pixel buffer (for headless PNG export).
    #[cfg(feature = "export-png")]
    pub fn rasterize_labels(&mut self, dpi_scale: f32) {
        static FONT: LazyLock<FontRef<'static>> = LazyLock::new(|| {
            FontRef::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT)
                .expect("bundled Ubuntu Light font")
        });
        let w = self.width as i32;
        let h = self.height as i32;
        let font_scale = dpi_scale.clamp(0.5, 6.0);
        for lbl in &self.labels {
            let px_size = (lbl.size * font_scale).max(6.0);
            let scaled = FONT.as_scaled(PxScale::from(px_size));
            let glyphs: Vec<_> = lbl.text.chars().take(128).map(|c| scaled.glyph_id(c)).collect();
            let total_w: f32 = glyphs.iter().map(|&id| scaled.h_advance(id)).sum();
            let baseline_y = match lbl.align {
                Align2::LEFT_TOP | Align2::CENTER_TOP | Align2::RIGHT_TOP => {
                    lbl.pos[1] + scaled.ascent()
                }
                Align2::LEFT_BOTTOM | Align2::CENTER_BOTTOM | Align2::RIGHT_BOTTOM => lbl.pos[1],
                _ => lbl.pos[1] + px_size * 0.34,
            };
            let start_x = match lbl.align {
                Align2::CENTER_TOP | Align2::CENTER_CENTER | Align2::CENTER_BOTTOM => {
                    lbl.pos[0] - total_w * 0.5
                }
                Align2::RIGHT_TOP | Align2::RIGHT_CENTER | Align2::RIGHT_BOTTOM => {
                    lbl.pos[0] - total_w
                }
                _ => lbl.pos[0],
            };
            let rgba = lbl.color.to_srgba_unmultiplied();
            let mut pen = start_x;
            for gid in glyphs {
                let g = gid.with_scale_and_position(px_size, point(pen, baseline_y));
                if let Some(outline) = scaled.outline_glyph(g) {
                    let b = outline.px_bounds();
                    outline.draw(|gx, gy, alpha| {
                        let px = b.min.x as i32 + gx as i32;
                        let py = b.min.y as i32 + gy as i32;
                        if px >= 0 && px < w && py >= 0 && py < h {
                            let off = (py as usize * self.width + px as usize) * 4;
                            let a = alpha * (f32::from(rgba[3]) / 255.0);
                            let inv = 1.0 - a;
                            for (c, &src_ch) in rgba.iter().enumerate().take(3) {
                                let dst = f32::from(self.pixels[off + c]);
                                let src = f32::from(src_ch);
                                self.pixels[off + c] =
                                    (dst * inv + src * a).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    });
                }
                pen += scaled.h_advance(gid);
            }
        }
    }
}

#[inline]
fn edge_cross(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn blend_rgb(a: Color32, b: Color32, t: f32) -> Color32 {
    let ca = a.to_srgba_unmultiplied();
    let cb = b.to_srgba_unmultiplied();
    let mix = |i: usize| -> u8 {
        (f32::from(ca[i]) * (1.0 - t) + f32::from(cb[i]) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    Color32::from_rgba_unmultiplied(mix(0), mix(1), mix(2), 255)
}

/// Emits the 3D back panes, gridlines, and outer box edges into GPU triangle/line vertex arrays.
#[cfg(feature = "plot3d-wgpu")]
pub(crate) fn append_axes_box_gpu(
    view: &ViewTransform3D,
    bounds: &Bounds3D,
    theme: &PlotTheme,
    show_box: bool,
    show_grid: bool,
    tri_vertices: &mut Vec<[f32; 10]>,
    line_vertices: &mut Vec<[f32; 7]>,
) {
    if !show_box && !show_grid {
        return;
    }
    let eye = view.eye_dir_norm();
    let back_x = if eye[0] >= 0.0 { -1.0_f64 } else { 1.0_f64 };
    let back_y = if eye[1] >= 0.0 { -1.0_f64 } else { 1.0_f64 };
    let back_z = if eye[2] >= 0.0 { -1.0_f64 } else { 1.0_f64 };

    let rgba_f32 = |c: Color32| -> [f32; 4] {
        let [r, g, b, a] = c.to_srgba_unmultiplied();
        [
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
            f32::from(a) / 255.0,
        ]
    };
    let push_tri = |tris: &mut Vec<[f32; 10]>, pts: [[f64; 3]; 3], rgba: [f32; 4]| {
        for p in pts {
            tris.push([
                p[0] as f32,
                p[1] as f32,
                p[2] as f32,
                0.0,
                0.0,
                0.0,
                rgba[0],
                rgba[1],
                rgba[2],
                rgba[3],
            ]);
        }
    };
    let push_line = |lines: &mut Vec<[f32; 7]>, a: [f64; 3], b: [f64; 3], rgba: [f32; 4]| {
        lines.push([
            a[0] as f32,
            a[1] as f32,
            a[2] as f32,
            rgba[0],
            rgba[1],
            rgba[2],
            rgba[3],
        ]);
        lines.push([
            b[0] as f32,
            b[1] as f32,
            b[2] as f32,
            rgba[0],
            rgba[1],
            rgba[2],
            rgba[3],
        ]);
    };

    if show_box {
        let pane_color = blend_rgb(
            theme.plot_background,
            theme.grid_color,
            if theme.is_dark { 0.14 } else { 0.20 },
        );
        let pane_rgba = rgba_f32(pane_color);
        let px = back_x * 1.015;
        let py = back_y * 1.015;
        let pz = back_z * 1.015;
        let back_quads = [
            [[px, -1.0, -1.0], [px, 1.0, -1.0], [px, 1.0, 1.0], [px, -1.0, 1.0]],
            [[-1.0, py, -1.0], [1.0, py, -1.0], [1.0, py, 1.0], [-1.0, py, 1.0]],
            [[-1.0, -1.0, pz], [1.0, -1.0, pz], [1.0, 1.0, pz], [-1.0, 1.0, pz]],
        ];
        for quad in back_quads {
            push_tri(tri_vertices, [quad[0], quad[1], quad[2]], pane_rgba);
            push_tri(tri_vertices, [quad[0], quad[2], quad[3]], pane_rgba);
        }

        let axis_rgba = rgba_f32(theme.axis_color);
        let ex = back_x * 1.008;
        let ey = back_y * 1.008;
        let ez = back_z * 1.008;
        let edges = [
            ([-1.0, -1.0, ez], [1.0, -1.0, ez]),
            ([1.0, -1.0, ez], [1.0, 1.0, ez]),
            ([1.0, 1.0, ez], [-1.0, 1.0, ez]),
            ([-1.0, 1.0, ez], [-1.0, -1.0, ez]),
            ([ex, -1.0, -back_z], [ex, 1.0, -back_z]),
            ([-1.0, ey, -back_z], [1.0, ey, -back_z]),
            ([ex, ey, -1.0], [ex, ey, 1.0]),
            ([ex, -back_y, -1.0], [ex, -back_y, 1.0]),
            ([-back_x, ey, -1.0], [-back_x, ey, 1.0]),
        ];
        for (a, b) in edges {
            push_line(line_vertices, a, b, axis_rgba);
        }
    }

    if show_grid {
        let grid_rgba = rgba_f32(theme.grid_color);
        let gx = back_x * 1.012;
        let gy = back_y * 1.012;
        let gz = back_z * 1.012;
        let x_ticks = nice_ticks_3d(bounds.min[0], bounds.max[0], 5);
        let y_ticks = nice_ticks_3d(bounds.min[1], bounds.max[1], 5);
        let z_ticks = nice_ticks_3d(bounds.min[2], bounds.max[2], 5);
        for &tx in &x_ticks {
            let nx = bounds.normalize_axis(0, tx);
            push_line(line_vertices, [nx, -1.0, gz], [nx, 1.0, gz], grid_rgba);
            push_line(line_vertices, [nx, gy, -1.0], [nx, gy, 1.0], grid_rgba);
        }
        for &ty in &y_ticks {
            let ny = bounds.normalize_axis(1, ty);
            push_line(line_vertices, [-1.0, ny, gz], [1.0, ny, gz], grid_rgba);
            push_line(line_vertices, [gx, ny, -1.0], [gx, ny, 1.0], grid_rgba);
        }
        for &tz in &z_ticks {
            let nz = bounds.normalize_axis(2, tz);
            push_line(line_vertices, [gx, -1.0, nz], [gx, 1.0, nz], grid_rgba);
            push_line(line_vertices, [-1.0, gy, nz], [1.0, gy, nz], grid_rgba);
        }
    }
}
