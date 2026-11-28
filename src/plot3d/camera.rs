//! 3D camera, orthographic/perspective projections, bounding boxes, and tick generation.

use std::fmt;

/// Camera projection mode for [`Plot3D`](crate::plot3d::Plot3D).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum Projection3D {
    /// Parallel orthographic projection (preserves parallel lines and equal scale).
    #[default]
    Orthographic,
    /// Perspective projection with vertical field of view in degrees.
    Perspective {
        /// Vertical field of view in degrees (clamped to `15.0..=110.0`).
        fov_y_deg: f64,
    },
}

/// Interactive orbit, pan, and zoom camera in right-handed Z-up normalized space.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Camera3D {
    /// Azimuthal orbit angle in radians around the Z axis.
    pub yaw: f64,
    /// Elevation angle in radians (`-1.55..=1.55`).
    pub pitch: f64,
    /// Zoom multiplier (`0.2..=20.0`).
    pub zoom: f64,
    /// Orbit target offset in normalized `[-1, 1]^3` data-box space.
    pub target: [f64; 3],
    /// Camera distance from `target` in normalized units (used in perspective and WGSL MVP).
    pub distance: f64,
    /// Orthographic or perspective projection mode.
    pub projection: Projection3D,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            yaw: -0.67,
            pitch: 0.50,
            zoom: 1.0,
            target: [0.0, 0.0, 0.0],
            distance: 4.5,
            projection: Projection3D::Orthographic,
        }
    }
}

impl Camera3D {
    /// Sets azimuth (`yaw`) in radians.
    #[must_use]
    pub const fn yaw(mut self, yaw: f64) -> Self {
        self.yaw = yaw;
        self
    }

    /// Sets elevation (`pitch`) in radians, clamped to `[-1.55, 1.55]`.
    #[must_use]
    pub fn pitch(mut self, pitch: f64) -> Self {
        self.pitch = pitch.clamp(-1.55, 1.55);
        self
    }

    /// Sets camera zoom factor, clamped to `[0.2, 20.0]`.
    #[must_use]
    pub fn zoom(mut self, zoom: f64) -> Self {
        self.zoom = zoom.clamp(0.2, 20.0);
        self
    }

    /// Sets the camera look-at target in normalized `[-1, 1]^3` coordinates.
    #[must_use]
    pub const fn target(mut self, target: [f64; 3]) -> Self {
        self.target = target;
        self
    }

    /// Sets projection mode (`Orthographic` or `Perspective`).
    #[must_use]
    pub const fn projection(mut self, projection: Projection3D) -> Self {
        self.projection = projection;
        self
    }

    /// Applies pointer drag delta in UI points to orbit the camera.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw += f64::from(dx) * 0.012;
        self.pitch = (self.pitch + f64::from(dy) * 0.012).clamp(-1.55, 1.55);
    }

    /// Applies pointer drag delta in UI points to pan the look-at target along screen axes.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_min_dim: f32) {
        let denom = (viewport_min_dim.max(64.0) as f64) * 0.34 * self.zoom.max(0.2);
        let (right, up, _) = self.basis();
        let shift_x = -f64::from(dx) / denom;
        let shift_y = f64::from(dy) / denom;
        for i in 0..3 {
            self.target[i] = (self.target[i] + right[i] * shift_x + up[i] * shift_y).clamp(-2.5, 2.5);
        }
    }

    /// Multiplies zoom by `factor`, clamped to `[0.2, 20.0]`.
    pub fn zoom_by(&mut self, factor: f64) {
        if factor.is_finite() && factor > 0.0 {
            self.zoom = (self.zoom * factor).clamp(0.2, 20.0);
        }
    }

    /// Resets orbit, pan, and zoom while keeping the selected [`Projection3D`].
    pub fn reset(&mut self) {
        let proj = self.projection;
        *self = Self {
            projection: proj,
            ..Self::default()
        };
    }

    /// Computes orthonormal `(right, up, forward)` vectors in Z-up space (`forward` points toward the camera eye).
    #[must_use]
    pub fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let right = [cy, -sy, 0.0];
        let horiz = [-sy, -cy, 0.0];
        let forward = [cp * horiz[0], cp * horiz[1], sp];
        let up = [-sp * horiz[0], -sp * horiz[1], cp];
        (right, up, forward)
    }
}

/// Axis-aligned 3D data bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds3D {
    /// Minimum `[x, y, z]` corner.
    pub min: [f64; 3],
    /// Maximum `[x, y, z]` corner.
    pub max: [f64; 3],
}

impl Default for Bounds3D {
    fn default() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }
}

impl Bounds3D {
    /// Expands the bounding box to include a finite 3D point.
    pub fn include(&mut self, p: [f64; 3]) {
        if p.iter().all(|v| v.is_finite()) {
            for (i, v) in p.into_iter().enumerate() {
                self.min[i] = self.min[i].min(v);
                self.max[i] = self.max[i].max(v);
            }
        }
    }

    /// Returns `true` when all bounds are finite and non-inverted.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        (0..3).all(|i| self.min[i].is_finite() && self.max[i].is_finite() && self.min[i] <= self.max[i])
    }

    /// Returns a padded, non-degenerate bounding box (falls back to `[-1, 1]^3` if empty).
    #[must_use]
    pub fn normalized_bounds(&self) -> Self {
        if !self.is_valid() {
            return Self {
                min: [-1.0; 3],
                max: [1.0; 3],
            };
        }
        let mut out = *self;
        for i in 0..3 {
            let span = out.max[i] - out.min[i];
            if !span.is_finite() || span <= 1e-12 {
                let half = (out.min[i].abs() * 0.1).max(0.5);
                out.min[i] -= half;
                out.max[i] += half;
            }
        }
        out
    }

    /// Maps data-space `[x, y, z]` into normalized `[-1.0, 1.0]^3`.
    #[must_use]
    pub fn normalize_point(&self, p: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| self.normalize_axis(i, p[i]))
    }

    /// Maps a single axis value into `[-1.0, 1.0]`.
    #[must_use]
    pub fn normalize_axis(&self, axis: usize, value: f64) -> f64 {
        let min = self.min[axis];
        let max = self.max[axis];
        let span = max - min;
        let t = if min >= max {
            0.5
        } else if span.is_finite() {
            (value - min) / span
        } else {
            (value / 2.0 - min / 2.0) / (max / 2.0 - min / 2.0)
        };
        t * 2.0 - 1.0
    }

    /// Maps a normalized `[-1.0, 1.0]` coordinate on `axis` back to data space.
    #[must_use]
    pub fn unnormalize_axis(&self, axis: usize, norm: f64) -> f64 {
        let t = 0.5 * (norm + 1.0);
        self.min[axis] + t * (self.max[axis] - self.min[axis])
    }
}

/// Screen-space projection transform constructed from [`Camera3D`] and viewport pixel size.
#[derive(Clone, Copy, Debug)]
pub struct ViewTransform3D {
    width: f64,
    height: f64,
    right: [f64; 3],
    up: [f64; 3],
    forward: [f64; 3],
    target: [f64; 3],
    distance: f64,
    zoom: f64,
    projection: Projection3D,
    ortho_scale: f64,
    persp_focal: f64,
}

impl ViewTransform3D {
    /// Creates a new transform for pixel canvas dimensions `[width, height]`.
    #[must_use]
    pub fn new(camera: Camera3D, size: [usize; 2]) -> Self {
        let width = (size[0].max(1)) as f64;
        let height = (size[1].max(1)) as f64;
        let min_dim = width.min(height);
        let (right, up, forward) = camera.basis();
        let zoom = camera.zoom.clamp(0.2, 20.0);
        let distance = camera.distance.max(2.2);
        let fov_rad = match camera.projection {
            Projection3D::Orthographic => 40.0_f64.to_radians(),
            Projection3D::Perspective { fov_y_deg } => fov_y_deg.clamp(15.0, 110.0).to_radians(),
        };
        let ortho_scale = min_dim * 0.30 * zoom;
        let persp_focal = (0.5 * min_dim * zoom) / (0.5 * fov_rad).tan();
        Self {
            width,
            height,
            right,
            up,
            forward,
            target: camera.target,
            distance,
            zoom,
            projection: camera.projection,
            ortho_scale,
            persp_focal,
        }
    }

    /// Unit direction pointing from scene origin toward the camera eye in normalized space.
    #[must_use]
    pub const fn eye_dir_norm(&self) -> [f64; 3] {
        self.forward
    }

    /// Screen pixel width.
    #[must_use]
    pub const fn width(&self) -> f64 {
        self.width
    }

    /// Screen pixel height.
    #[must_use]
    pub const fn height(&self) -> f64 {
        self.height
    }

    /// World-space right basis vector.
    #[must_use]
    pub const fn right(&self) -> [f64; 3] {
        self.right
    }

    /// World-space up basis vector.
    #[must_use]
    pub const fn up(&self) -> [f64; 3] {
        self.up
    }

    /// Projects a normalized point in `[-1, 1]^3` into `[screen_x, screen_y, depth]`.
    ///
    /// Larger `depth` always represents points **nearer** to the camera. Returns `None` if behind the near plane.
    #[must_use]
    pub fn project_norm(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        let rel = sub3(p, self.target);
        let cx = dot3(rel, self.right);
        let cy = dot3(rel, self.up);
        let cz = dot3(rel, self.forward);
        match self.projection {
            Projection3D::Orthographic => Some([
                self.width * 0.5 + cx * self.ortho_scale,
                self.height * 0.5 - cy * self.ortho_scale,
                cz,
            ]),
            Projection3D::Perspective { .. } => {
                let eye_dist = self.distance - cz;
                if eye_dist <= 0.15 {
                    return None;
                }
                let inv_z = 1.0 / eye_dist;
                Some([
                    self.width * 0.5 + (cx * self.persp_focal) * inv_z,
                    self.height * 0.5 - (cy * self.persp_focal) * inv_z,
                    inv_z,
                ])
            }
        }
    }

    /// Projects a data-space `[x, y, z]` coordinate using `bounds` into `[screen_x, screen_y, depth]`.
    #[must_use]
    pub fn project_data(&self, bounds: &Bounds3D, p: [f64; 3]) -> Option<[f64; 3]> {
        if !p.iter().all(|v| v.is_finite()) {
            return None;
        }
        self.project_norm(bounds.normalize_point(p))
    }

    /// Screen pixels corresponding to 1 normalized unit (at the orbit target depth).
    #[must_use]
    pub fn pixels_per_norm_unit(&self) -> f64 {
        match self.projection {
            Projection3D::Orthographic => self.ortho_scale,
            Projection3D::Perspective { .. } => self.persp_focal / self.distance.max(0.25),
        }
    }

    /// Column-major 4x4 View-Projection matrix mapping normalized `[-1, 1]^3` points to WebGPU NDC
    /// (`x, y in [-1, 1]`, `z in [0, 1]` with `0` = nearest, `1` = farthest).
    #[must_use]
    pub fn wgpu_mvp_col_major(&self) -> [[f32; 4]; 4] {
        let aspect = (self.width / self.height.max(1.0)).max(1e-3);
        let min_dim = self.width.min(self.height);
        // Scale normalized coordinates so NDC matches CPU viewport framing.
        let sx = (2.0 * self.ortho_scale) / self.width;
        let sy = (2.0 * self.ortho_scale) / self.height;

        // Build view matrix mapping `p` -> camera space where camera sits at `+distance * forward`.
        let r = self.right;
        let u = self.up;
        let f = self.forward;
        let tx = -dot3(r, self.target);
        let ty = -dot3(u, self.target);
        let tz = -dot3(f, self.target) - self.distance;

        // With `cz = dot(p - target, f)`, keep camera-space z_cam = cz - distance (< 0 in front).
        let view_cam = [
            [r[0], u[0], f[0], 0.0],
            [r[1], u[1], f[1], 0.0],
            [r[2], u[2], f[2], 0.0],
            [tx, ty, tz, 1.0],
        ];

        let proj = match self.projection {
            Projection3D::Orthographic => {
                // Map wide orthographic depth range into WebGPU z_ndc in [0, 1] so panned targets never clip.
                let near_z = -self.distance + 8.0;
                let far_z = -self.distance - 8.0;
                let inv = 1.0 / (far_z - near_z); // negative
                [
                    [sx, 0.0, 0.0, 0.0],
                    [0.0, sy, 0.0, 0.0],
                    [0.0, 0.0, inv, 0.0],
                    [0.0, 0.0, -near_z * inv, 1.0],
                ]
            }
            Projection3D::Perspective { fov_y_deg } => {
                let fov_rad = fov_y_deg.clamp(15.0, 110.0).to_radians();
                let focal_y = (min_dim / self.height) * self.zoom / (0.5 * fov_rad).tan();
                let focal_x = focal_y / aspect;
                let near = 0.2_f64;
                let far = self.distance + 8.0;
                // z_cam is negative in front; clip.w = -z_cam > 0.
                // Map -z_cam == near -> z_ndc = 0; -z_cam == far -> z_ndc = 1:
                // z_clip = -z_cam * (far / (far - near)) - (near * far / (far - near))
                let a = -far / (far - near);
                let b = -(near * far) / (far - near);
                [
                    [focal_x, 0.0, 0.0, 0.0],
                    [0.0, focal_y, 0.0, 0.0],
                    [0.0, 0.0, a, -1.0],
                    [0.0, 0.0, b, 0.0],
                ]
            }
        };
        mul_mat4(proj, view_cam)
    }
}

fn mul_mat4(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0_f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k][r] * b[c][k];
            }
            out[c][r] = sum as f32;
        }
    }
    out
}

/// 3D dot product.
#[inline]
#[must_use]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 3D vector subtraction `a - b`.
#[inline]
#[must_use]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 3D vector addition `a + b`.
#[inline]
#[must_use]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// 3D vector scalar scaling.
#[inline]
#[must_use]
pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// 3D cross product `a x b`.
#[inline]
#[must_use]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Normalizes a 3D vector, falling back to `[0.0, 0.0, 1.0]` for near-zero lengths.
#[inline]
#[must_use]
pub fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = dot3(v, v).sqrt();
    if len <= 1e-12 || !len.is_finite() {
        [0.0, 0.0, 1.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

/// Computes `target_count` aesthetic 1-2-5 tick positions inside `[min, max]`.
#[must_use]
pub fn nice_ticks_3d(min: f64, max: f64, target_count: usize) -> Vec<f64> {
    if !(min.is_finite() && max.is_finite()) || max <= min {
        return Vec::new();
    }
    let span = max - min;
    let rough = span / (target_count.saturating_sub(1).max(1)) as f64;
    let mag = 10.0_f64.powf(rough.log10().floor());
    let norm = rough / mag;
    let nice_mult = if norm <= 1.25 {
        1.0
    } else if norm <= 2.5 {
        2.0
    } else if norm <= 5.5 {
        5.0
    } else {
        10.0
    };
    let step = nice_mult * mag;
    if step <= 0.0 || !step.is_finite() {
        return Vec::new();
    }
    let start = (min / step).ceil() * step;
    let mut ticks = Vec::new();
    let mut v = start;
    for _ in 0..64 {
        if v > max + step * 1e-6 {
            break;
        }
        let cleaned = if v.abs() < step * 1e-9 { 0.0 } else { v };
        ticks.push(cleaned);
        v += step;
    }
    ticks
}

/// Formats a numeric 3D axis tick cleanly without trailing noise.
#[must_use]
pub fn format_tick_3d(v: f64) -> String {
    if v.abs() < 1e-12 {
        return "0".to_owned();
    }
    if v.abs() >= 1e5 || v.abs() < 1e-3 {
        format!("{v:.2e}")
    } else {
        let s = format!("{v:.3}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" {
            "0".to_owned()
        } else {
            trimmed.to_owned()
        }
    }
}

impl fmt::Display for Projection3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Orthographic => f.write_str("Orthographic"),
            Self::Perspective { fov_y_deg } => write!(f, "Perspective({fov_y_deg:.1} deg)"),
        }
    }
}
