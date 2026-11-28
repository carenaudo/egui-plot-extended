//! 3D plotting primitives, Marching Tetrahedra isosurfaces, and CPU/GPU mesh emission.

use std::sync::Arc;

use egui::Color32;

use crate::color::{ColorNorm, Colormap, PALETTE_MATLAB};
use crate::data::{GridBuffer, SeriesBuffer};
use crate::items::{ContourLevels, extract_contours, resolve_contour_levels};

use super::camera::{
    Bounds3D, ViewTransform3D, add3, cross3, dot3, normalize3, scale3, sub3,
};
use super::raster::{Lighting3D, ShadingMode, SoftwareCanvas3D};

/// Samples up to `cap` evenly spaced indices in `0..len`, always including both endpoints.
#[must_use]
pub fn sample_indices(len: usize, cap: usize) -> Vec<usize> {
    if len == 0 || cap == 0 {
        return Vec::new();
    }
    let count = len.min(cap);
    if count == 1 {
        return vec![0];
    }
    (0..count)
        .map(|i| i * (len - 1) / (count - 1).max(1))
        .collect()
}

/// 3D surface grid with colormap, lighting, wireframe overlay, and projected floor contours (`surfc`).
#[derive(Clone, Debug)]
pub struct SurfaceExt {
    /// Monotonic X coordinates (`cols` entries).
    pub x: Arc<[f64]>,
    /// Monotonic Y coordinates (`rows` entries).
    pub y: Arc<[f64]>,
    /// Height grid (`rows * cols`).
    pub z: GridBuffer,
    /// Optional separate scalar grid driving surface color (falls back to `z`).
    pub color_values: Option<GridBuffer>,
    /// Surface colormap.
    pub colormap: Colormap,
    /// Optional explicit color norm.
    pub norm: Option<ColorNorm>,
    /// Shading mode (`Flat`, `Lit`, `Wireframe`, `SurfaceWithContours`).
    pub shading: ShadingMode,
    /// Overlay mesh grid lines on top of filled surface quads.
    pub wireframe_overlay: bool,
    /// Overlay wireframe stroke color.
    pub wireframe_color: Color32,
    /// Contour levels used when `shading == ShadingMode::SurfaceWithContours`.
    pub contour_levels: ContourLevels,
    /// Grid resolution cap along each axis when pointer is idle (default `128`).
    pub idle_resolution: usize,
    /// Grid resolution cap along each axis while dragging (default `48`).
    pub drag_resolution: usize,
    /// Legend/series label.
    pub label: String,
}

impl SurfaceExt {
    /// Creates a lit viridis [`SurfaceExt`] from grid axis vectors and [`GridBuffer`].
    #[must_use]
    pub fn new(x: Vec<f64>, y: Vec<f64>, z: GridBuffer) -> Self {
        Self::from_arcs(Arc::from(x), Arc::from(y), z)
    }

    /// Creates a [`SurfaceExt`] sharing existing `Arc<[f64]>` coordinate arrays.
    #[must_use]
    pub fn from_arcs(x: Arc<[f64]>, y: Arc<[f64]>, z: GridBuffer) -> Self {
        Self {
            x,
            y,
            z,
            color_values: None,
            colormap: Colormap::Viridis,
            norm: None,
            shading: ShadingMode::Lit,
            wireframe_overlay: false,
            wireframe_color: Color32::from_rgba_unmultiplied(25, 25, 30, 120),
            contour_levels: ContourLevels::Count(8),
            idle_resolution: 128,
            drag_resolution: 48,
            label: String::new(),
        }
    }

    /// Sets a custom scalar field for coloring independently of height `z`.
    #[must_use]
    pub fn color_values(mut self, values: GridBuffer) -> Self {
        self.color_values = Some(values);
        self
    }

    /// Sets the surface colormap.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets an explicit [`ColorNorm`] override.
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets [`ShadingMode`] (`Flat`, `Lit`, `Wireframe`, `SurfaceWithContours`).
    #[must_use]
    pub const fn shading(mut self, shading: ShadingMode) -> Self {
        self.shading = shading;
        self
    }

    /// Toggles grid wireframe lines drawn slightly ahead of the surface triangles.
    #[must_use]
    pub const fn wireframe_overlay(mut self, enabled: bool) -> Self {
        self.wireframe_overlay = enabled;
        self
    }

    /// Sets the wireframe overlay color.
    #[must_use]
    pub const fn wireframe_color(mut self, color: Color32) -> Self {
        self.wireframe_color = color;
        self
    }

    /// Sets contour levels when using [`ShadingMode::SurfaceWithContours`].
    #[must_use]
    pub fn contour_levels(mut self, levels: ContourLevels) -> Self {
        self.contour_levels = levels;
        self
    }

    /// Sets the per-axis resolution cap used when idle and when actively dragging.
    #[must_use]
    pub fn resolution_caps(mut self, idle: usize, drag: usize) -> Self {
        self.idle_resolution = idle.max(4);
        self.drag_resolution = drag.max(4);
        self
    }

    /// Sets the display label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    fn effective_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
        }
        let grid = self.color_values.as_ref().unwrap_or(&self.z);
        let (vmin, vmax) = grid.min_max().unwrap_or((0.0, 1.0));
        let hi = if (vmax - vmin).abs() <= 1e-12 {
            vmin + 1.0
        } else {
            vmax
        };
        ColorNorm::Linear { vmin, vmax: hi }
    }
}

/// Pure 3D wireframe mesh surface (`Wireframe`).
#[derive(Clone, Debug)]
pub struct Wireframe3D {
    /// Monotonic X coordinates.
    pub x: Arc<[f64]>,
    /// Monotonic Y coordinates.
    pub y: Arc<[f64]>,
    /// Height grid (`rows * cols`).
    pub z: GridBuffer,
    /// Optional colormap; if `None`, uses solid `color`.
    pub colormap: Option<Colormap>,
    /// Optional explicit color norm when `colormap` is set.
    pub norm: Option<ColorNorm>,
    /// Solid line color used when `colormap` is `None`.
    pub color: Color32,
    /// Stroke width in canvas pixels.
    pub width: f32,
    /// Idle mesh line cap per axis (default `64`).
    pub idle_resolution: usize,
    /// Drag mesh line cap per axis (default `32`).
    pub drag_resolution: usize,
    /// Display label.
    pub label: String,
}

impl Wireframe3D {
    /// Creates a new [`Wireframe3D`].
    #[must_use]
    pub fn new(x: Vec<f64>, y: Vec<f64>, z: GridBuffer) -> Self {
        Self {
            x: Arc::from(x),
            y: Arc::from(y),
            z,
            colormap: None,
            norm: None,
            color: PALETTE_MATLAB[0],
            width: 1.0,
            idle_resolution: 64,
            drag_resolution: 32,
            label: String::new(),
        }
    }

    /// Colors wireframe segments by height using `colormap`.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = Some(colormap);
        self
    }

    /// Sets an explicit [`ColorNorm`].
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets uniform stroke color (clears any colormap).
    #[must_use]
    pub fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self.colormap = None;
        self
    }

    /// Sets line width in pixels.
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.width = width.max(0.5);
        self
    }

    /// Sets display label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }
}

/// Arbitrary indexed triangle mesh (`Mesh3D`).
#[derive(Clone, Debug)]
pub struct Mesh3D {
    /// 3D vertex positions `[x, y, z]`.
    pub vertices: Vec<[f64; 3]>,
    /// Triangle vertex index triples `[i0, i1, i2]`.
    pub indices: Vec<[usize; 3]>,
    /// Optional per-vertex scalar values mapped through `colormap`.
    pub values: Option<Vec<f64>>,
    /// Optional explicit per-vertex colors.
    pub colors: Option<Vec<Color32>>,
    /// Fallback uniform color when neither `values` nor `colors` is given.
    pub color: Color32,
    /// Colormap used when `values` is provided.
    pub colormap: Colormap,
    /// Optional explicit color norm.
    pub norm: Option<ColorNorm>,
    /// Surface shading style.
    pub shading: ShadingMode,
    /// Draw triangle edges on top.
    pub wireframe_overlay: bool,
    /// Maximum triangles rendered during interactive drag (default `12_000`).
    pub drag_triangle_cap: usize,
    /// Display label.
    pub label: String,
}

impl Mesh3D {
    /// Creates an indexed [`Mesh3D`] with [`ShadingMode::Lit`].
    #[must_use]
    pub fn new(vertices: Vec<[f64; 3]>, indices: Vec<[usize; 3]>) -> Self {
        Self {
            vertices,
            indices,
            values: None,
            colors: None,
            color: PALETTE_MATLAB[0],
            colormap: Colormap::Viridis,
            norm: None,
            shading: ShadingMode::Lit,
            wireframe_overlay: false,
            drag_triangle_cap: 12_000,
            label: String::new(),
        }
    }

    /// Sets per-vertex scalar values for colormapping.
    #[must_use]
    pub fn values(mut self, values: Vec<f64>) -> Self {
        self.values = Some(values);
        self
    }

    /// Sets explicit per-vertex colors.
    #[must_use]
    pub fn colors(mut self, colors: Vec<Color32>) -> Self {
        self.colors = Some(colors);
        self
    }

    /// Sets uniform base color.
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Sets colormap for `values`.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets shading mode.
    #[must_use]
    pub const fn shading(mut self, shading: ShadingMode) -> Self {
        self.shading = shading;
        self
    }

    /// Enables or disables triangle wireframe edge overlay.
    #[must_use]
    pub const fn wireframe_overlay(mut self, enabled: bool) -> Self {
        self.wireframe_overlay = enabled;
        self
    }

    /// Sets display label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    fn effective_norm(&self) -> Option<ColorNorm> {
        if let Some(norm) = &self.norm {
            return Some(norm.clone());
        }
        let vals = self.values.as_ref()?;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in vals.iter().filter(|v| v.is_finite()) {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if !lo.is_finite() {
            return None;
        }
        if (hi - lo).abs() <= 1e-12 {
            hi = lo + 1.0;
        }
        Some(ColorNorm::Linear { vmin: lo, vmax: hi })
    }
}

/// NaN-aware 3D polyline (`plot3`).
#[derive(Clone, Debug)]
pub struct Line3D {
    /// X and Y paired buffer (`xy.x()`, `xy.y()`).
    pub xy: SeriesBuffer,
    /// Z coordinates slice.
    pub z: Arc<[f64]>,
    /// Optional per-vertex scalar values for colormapped lines.
    pub values: Option<Arc<[f64]>>,
    /// Colormap used when `values` is set.
    pub colormap: Colormap,
    /// Solid line color used when `values` is `None`.
    pub color: Color32,
    /// Stroke width in canvas pixels.
    pub width: f32,
    /// Display label.
    pub label: String,
}

impl Line3D {
    /// Creates a [`Line3D`] from owned coordinate vectors.
    #[must_use]
    pub fn from_vecs(label: impl Into<String>, x: Vec<f64>, y: Vec<f64>, z: Vec<f64>) -> Self {
        Self {
            xy: SeriesBuffer::from_vecs(x, y),
            z: Arc::from(z),
            values: None,
            colormap: Colormap::Viridis,
            color: PALETTE_MATLAB[0],
            width: 1.5,
            label: label.into(),
        }
    }

    /// Sets optional scalar values to colormap along the curve.
    #[must_use]
    pub fn values(mut self, values: Vec<f64>) -> Self {
        self.values = Some(Arc::from(values));
        self
    }

    /// Sets colormap for `values`.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets line color.
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Sets line width in pixels.
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.width = width.max(0.5);
        self
    }

    /// Number of valid `(x, y, z)` points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.xy.len().min(self.z.len())
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// 3D scatter cloud with optional scalar colormapping and variable marker sizes (`scatter3`).
#[derive(Clone, Debug)]
pub struct Scatter3D {
    /// X and Y paired buffer.
    pub xy: SeriesBuffer,
    /// Z coordinates.
    pub z: Arc<[f64]>,
    /// Optional per-point color scalars.
    pub values: Option<Arc<[f64]>>,
    /// Optional per-point pixel radii.
    pub sizes: Option<Arc<[f64]>>,
    /// Colormap when `values` is present.
    pub colormap: Colormap,
    /// Optional explicit color norm.
    pub norm: Option<ColorNorm>,
    /// Uniform marker color when `values` is absent.
    pub color: Color32,
    /// Default marker radius in pixels.
    pub radius: f32,
    /// Display label.
    pub label: String,
}

impl Scatter3D {
    /// Creates a [`Scatter3D`] from owned coordinate vectors.
    #[must_use]
    pub fn from_vecs(label: impl Into<String>, x: Vec<f64>, y: Vec<f64>, z: Vec<f64>) -> Self {
        Self {
            xy: SeriesBuffer::from_vecs(x, y),
            z: Arc::from(z),
            values: None,
            sizes: None,
            colormap: Colormap::Viridis,
            norm: None,
            color: PALETTE_MATLAB[1],
            radius: 2.5,
            label: label.into(),
        }
    }

    /// Sets per-point scalar color values.
    #[must_use]
    pub fn values(mut self, values: Vec<f64>) -> Self {
        self.values = Some(Arc::from(values));
        self
    }

    /// Sets per-point marker radii in pixels.
    #[must_use]
    pub fn sizes(mut self, sizes: Vec<f64>) -> Self {
        self.sizes = Some(Arc::from(sizes));
        self
    }

    /// Sets colormap for `values`.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets uniform marker color.
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Sets marker radius in pixels.
    #[must_use]
    pub const fn radius(mut self, radius: f32) -> Self {
        self.radius = radius.max(1.0);
        self
    }

    /// Number of valid `(x, y, z)` points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.xy.len().min(self.z.len())
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// 3D isoline curves stacked at each contour height `z = level` or projected onto a constant `z_offset`.
#[derive(Clone, Debug)]
pub struct Contour3D {
    /// Monotonic X coordinates.
    pub x: Arc<[f64]>,
    /// Monotonic Y coordinates.
    pub y: Arc<[f64]>,
    /// Height grid (`rows * cols`).
    pub z: GridBuffer,
    /// Contour level strategy.
    pub levels: ContourLevels,
    /// Colormap coloring each level.
    pub colormap: Colormap,
    /// Optional explicit color norm.
    pub norm: Option<ColorNorm>,
    /// If `Some(z0)`, projects every contour onto plane `z = z0`; if `None`, draws at `z = level`.
    pub z_offset: Option<f64>,
    /// Stroke width in pixels.
    pub width: f32,
    /// Display label.
    pub label: String,
}

impl Contour3D {
    /// Creates a new [`Contour3D`].
    #[must_use]
    pub fn new(x: Vec<f64>, y: Vec<f64>, z: GridBuffer) -> Self {
        Self {
            x: Arc::from(x),
            y: Arc::from(y),
            z,
            levels: ContourLevels::Count(10),
            colormap: Colormap::Viridis,
            norm: None,
            z_offset: None,
            width: 1.5,
            label: String::new(),
        }
    }

    /// Sets contour levels strategy.
    #[must_use]
    pub fn levels(mut self, levels: ContourLevels) -> Self {
        self.levels = levels;
        self
    }

    /// Sets colormap for contour isolines.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Projects all contours onto plane `z = offset` when `Some`, or `z = level` when `None`.
    #[must_use]
    pub const fn z_offset(mut self, z_offset: Option<f64>) -> Self {
        self.z_offset = z_offset;
        self
    }

    /// Sets line width in pixels.
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.width = width.max(0.5);
        self
    }

    /// Sets display label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }
}

/// 3D vector field arrows (`quiver3`).
#[derive(Clone, Debug)]
pub struct Quiver3D {
    /// Tail X coordinates.
    pub x: Vec<f64>,
    /// Tail Y coordinates.
    pub y: Vec<f64>,
    /// Tail Z coordinates.
    pub z: Vec<f64>,
    /// Vector X components.
    pub u: Vec<f64>,
    /// Vector Y components.
    pub v: Vec<f64>,
    /// Vector Z components.
    pub w: Vec<f64>,
    /// Uniform length scale multiplier in data units.
    pub length_scale: f64,
    /// Normalize all arrows to equal direction length before applying `length_scale`.
    pub normalize: bool,
    /// Color each arrow by vector magnitude via `colormap`.
    pub color_by_magnitude: bool,
    /// Colormap used when `color_by_magnitude` is `true`.
    pub colormap: Colormap,
    /// Fallback solid arrow color.
    pub color: Color32,
    /// Arrowhead size ratio relative to shaft length.
    pub head_ratio: f64,
    /// Display label.
    pub label: String,
}

impl Quiver3D {
    /// Creates a [`Quiver3D`] from parallel tail `(x, y, z)` and vector `(u, v, w)` slices.
    #[must_use]
    pub fn new(
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        u: Vec<f64>,
        v: Vec<f64>,
        w: Vec<f64>,
    ) -> Self {
        Self {
            x,
            y,
            z,
            u,
            v,
            w,
            length_scale: 1.0,
            normalize: false,
            color_by_magnitude: true,
            colormap: Colormap::Viridis,
            color: PALETTE_MATLAB[0],
            head_ratio: 0.28,
            label: String::new(),
        }
    }

    /// Sets arrow length scale factor.
    #[must_use]
    pub fn length_scale(mut self, scale: f64) -> Self {
        self.length_scale = scale.max(1e-6);
        self
    }

    /// Normalizes all vectors to unit length before scaling.
    #[must_use]
    pub const fn normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }

    /// Enables or disables magnitude-based colormapping.
    #[must_use]
    pub const fn color_by_magnitude(mut self, enabled: bool) -> Self {
        self.color_by_magnitude = enabled;
        self
    }

    /// Sets colormap for magnitude coloring.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets solid arrow color when magnitude coloring is off.
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Sets arrowhead fraction in `0.05..=0.6`.
    #[must_use]
    pub fn head_ratio(mut self, ratio: f64) -> Self {
        self.head_ratio = ratio.clamp(0.05, 0.6);
        self
    }

    /// Sets display label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    fn len(&self) -> usize {
        self.x
            .len()
            .min(self.y.len())
            .min(self.z.len())
            .min(self.u.len())
            .min(self.v.len())
            .min(self.w.len())
    }
}

/// Solid shaded 3D rectangular prism bars (`bar3`).
#[derive(Clone, Debug)]
pub struct Bar3D {
    /// Bar base corner X coordinates.
    pub x: Vec<f64>,
    /// Bar base corner Y coordinates.
    pub y: Vec<f64>,
    /// Bar base elevation Z coordinates.
    pub z_base: Vec<f64>,
    /// Bar X widths.
    pub dx: Vec<f64>,
    /// Bar Y depths.
    pub dy: Vec<f64>,
    /// Bar signed heights along Z.
    pub dz: Vec<f64>,
    /// Optional colormap coloring bars by top height (`z_base + dz`).
    pub colormap: Option<Colormap>,
    /// Optional explicit color norm.
    pub norm: Option<ColorNorm>,
    /// Uniform fill color when `colormap` is `None`.
    pub color: Color32,
    /// Optional edge stroke drawn around each bar prism.
    pub edge_color: Option<Color32>,
    /// Display label.
    pub label: String,
}

impl Bar3D {
    /// Creates a [`Bar3D`] from explicit box corners `(x, y, z_base)` and extents `(dx, dy, dz)`.
    #[must_use]
    pub fn new(
        x: Vec<f64>,
        y: Vec<f64>,
        z_base: Vec<f64>,
        dx: Vec<f64>,
        dy: Vec<f64>,
        dz: Vec<f64>,
    ) -> Self {
        Self {
            x,
            y,
            z_base,
            dx,
            dy,
            dz,
            colormap: Some(Colormap::Viridis),
            norm: None,
            color: PALETTE_MATLAB[0],
            edge_color: Some(Color32::from_rgba_unmultiplied(30, 35, 42, 180)),
            label: String::new(),
        }
    }

    /// Creates a [`Bar3D`] from a 2D height matrix over `(x, y)` coordinates (`bar3(Z)` style).
    #[must_use]
    pub fn from_grid(xs: &[f64], ys: &[f64], z: &GridBuffer) -> Self {
        let rows = ys.len().min(z.rows());
        let cols = xs.len().min(z.cols());
        let step_x = if cols >= 2 {
            xs.windows(2).map(|w| (w[1] - w[0]).abs()).fold(f64::INFINITY, f64::min)
        } else {
            1.0
        };
        let step_y = if rows >= 2 {
            ys.windows(2).map(|w| (w[1] - w[0]).abs()).fold(f64::INFINITY, f64::min)
        } else {
            1.0
        };
        let wx = if step_x.is_finite() && step_x > 0.0 { step_x * 0.72 } else { 0.72 };
        let wy = if step_y.is_finite() && step_y > 0.0 { step_y * 0.72 } else { 0.72 };

        let cap = rows * cols;
        let (mut x, mut y, mut zb, mut dx, mut dy, mut dz) = (
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
        );
        for (r, &yv) in ys.iter().take(rows).enumerate() {
            for (c, &xv) in xs.iter().take(cols).enumerate() {
                let Some(h) = z.get(r, c).filter(|v| v.is_finite()) else {
                    continue;
                };
                x.push(xv - wx * 0.5);
                y.push(yv - wy * 0.5);
                zb.push(0.0);
                dx.push(wx);
                dy.push(wy);
                dz.push(h);
            }
        }
        Self::new(x, y, zb, dx, dy, dz)
    }

    /// Sets colormap for bar heights.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = Some(colormap);
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Uses a solid bar fill color instead of a colormap.
    #[must_use]
    pub fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self.colormap = None;
        self
    }

    /// Sets optional bar wireframe edge color (`None` disables edges).
    #[must_use]
    pub const fn edge_color(mut self, color: Option<Color32>) -> Self {
        self.edge_color = color;
        self
    }

    /// Sets display label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    fn len(&self) -> usize {
        self.x
            .len()
            .min(self.y.len())
            .min(self.z_base.len())
            .min(self.dx.len())
            .min(self.dy.len())
            .min(self.dz.len())
    }
}

/// Orthogonal volumetric scalar slices (`slice` / `volumeslices`).
#[derive(Clone, Debug)]
pub struct VolumeSlice {
    /// Monotonic X grid coordinates (`nx`).
    pub x: Arc<[f64]>,
    /// Monotonic Y grid coordinates (`ny`).
    pub y: Arc<[f64]>,
    /// Monotonic Z grid coordinates (`nz`).
    pub z: Arc<[f64]>,
    /// Row-major scalar volume flattened at `k * ny * nx + j * nx + i`.
    pub values: Arc<[f64]>,
    /// Constant-X slice positions.
    pub x_slices: Vec<f64>,
    /// Constant-Y slice positions.
    pub y_slices: Vec<f64>,
    /// Constant-Z slice positions.
    pub z_slices: Vec<f64>,
    /// Slice colormap.
    pub colormap: Colormap,
    /// Optional explicit color norm.
    pub norm: Option<ColorNorm>,
    /// Slice sampling resolution when idle (default `96`).
    pub idle_resolution: usize,
    /// Slice sampling resolution when dragging (default `40`).
    pub drag_resolution: usize,
    /// Display label.
    pub label: String,
}

impl VolumeSlice {
    /// Creates a [`VolumeSlice`] from 3D coordinate axes and flattened `nz * ny * nx` values.
    #[must_use]
    pub fn new(x: Vec<f64>, y: Vec<f64>, z: Vec<f64>, values: Vec<f64>) -> Self {
        Self {
            x: Arc::from(x),
            y: Arc::from(y),
            z: Arc::from(z),
            values: Arc::from(values),
            x_slices: Vec::new(),
            y_slices: Vec::new(),
            z_slices: Vec::new(),
            colormap: Colormap::Viridis,
            norm: None,
            idle_resolution: 96,
            drag_resolution: 40,
            label: String::new(),
        }
    }

    /// Adds a constant-X plane slice.
    #[must_use]
    pub fn x_slice(mut self, x_val: f64) -> Self {
        self.x_slices.push(x_val);
        self
    }

    /// Adds a constant-Y plane slice.
    #[must_use]
    pub fn y_slice(mut self, y_val: f64) -> Self {
        self.y_slices.push(y_val);
        self
    }

    /// Adds a constant-Z plane slice.
    #[must_use]
    pub fn z_slice(mut self, z_val: f64) -> Self {
        self.z_slices.push(z_val);
        self
    }

    /// Sets the colormap.
    #[must_use]
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets display label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    fn effective_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
        }
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in self.values.iter().filter(|v| v.is_finite()) {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if !lo.is_finite() {
            return ColorNorm::Linear { vmin: 0.0, vmax: 1.0 };
        }
        if (hi - lo).abs() <= 1e-12 {
            hi = lo + 1.0;
        }
        ColorNorm::Linear { vmin: lo, vmax: hi }
    }

    /// Evaluates trilinear interpolation at `(px, py, pz)` if valid.
    #[must_use]
    pub fn sample_trilinear(&self, px: f64, py: f64, pz: f64) -> Option<f64> {
        let (nx, ny, nz) = (self.x.len(), self.y.len(), self.z.len());
        if nx < 2 || ny < 2 || nz < 2 || self.values.len() < nx * ny * nz {
            return None;
        }
        let (i0, i1, tx) = find_bracket(&self.x, px)?;
        let (j0, j1, ty) = find_bracket(&self.y, py)?;
        let (k0, k1, tz) = find_bracket(&self.z, pz)?;

        let at = |i: usize, j: usize, k: usize| self.values[k * ny * nx + j * nx + i];
        let c000 = at(i0, j0, k0);
        let c100 = at(i1, j0, k0);
        let c010 = at(i0, j1, k0);
        let c110 = at(i1, j1, k0);
        let c001 = at(i0, j0, k1);
        let c101 = at(i1, j0, k1);
        let c011 = at(i0, j1, k1);
        let c111 = at(i1, j1, k1);
        if ![c000, c100, c010, c110, c001, c101, c011, c111]
            .into_iter()
            .all(f64::is_finite)
        {
            return None;
        }
        let c00 = c000 * (1.0 - tx) + c100 * tx;
        let c10 = c010 * (1.0 - tx) + c110 * tx;
        let c01 = c001 * (1.0 - tx) + c101 * tx;
        let c11 = c011 * (1.0 - tx) + c111 * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        Some(c0 * (1.0 - tz) + c1 * tz)
    }
}

fn find_bracket(axis: &[f64], val: f64) -> Option<(usize, usize, f64)> {
    if axis.len() < 2 || !val.is_finite() {
        return None;
    }
    let last = axis.len() - 1;
    let lo = axis[0].min(axis[last]);
    let hi = axis[0].max(axis[last]);
    if val < lo - 1e-9 || val > hi + 1e-9 {
        return None;
    }
    let clamped = val.clamp(lo, hi);
    for idx in 0..last {
        let a = axis[idx];
        let b = axis[idx + 1];
        if (clamped >= a.min(b) - 1e-12) && (clamped <= a.max(b) + 1e-12) {
            let denom = b - a;
            let t = if denom.abs() <= 1e-12 {
                0.0
            } else {
                ((clamped - a) / denom).clamp(0.0, 1.0)
            };
            return Some((idx, idx + 1, t));
        }
    }
    None
}

/// Watertight scalar-field isosurface extracted via Marching Tetrahedra (`isosurface`).
#[derive(Clone, Debug)]
pub struct Isosurface {
    mesh: Mesh3D,
    data_bounds: Bounds3D,
    /// Scalar threshold level.
    pub isovalue: f64,
}

impl Isosurface {
    /// Extracts a watertight isosurface from flattened `nz * ny * nx` `values` at `isovalue`.
    #[must_use]
    pub fn new(x: &[f64], y: &[f64], z: &[f64], values: &[f64], isovalue: f64) -> Self {
        let mesh = extract_isosurface(x, y, z, values, isovalue);
        let mut data_bounds = Bounds3D::default();
        if let (Some(&x0), Some(&x1), Some(&y0), Some(&y1), Some(&z0), Some(&z1)) = (
            x.first(),
            x.last(),
            y.first(),
            y.last(),
            z.first(),
            z.last(),
        ) {
            data_bounds.include([x0, y0, z0]);
            data_bounds.include([x1, y1, z1]);
        }
        Self {
            mesh,
            data_bounds,
            isovalue,
        }
    }

    /// Sets the uniform surface color.
    #[must_use]
    pub fn color(mut self, color: Color32) -> Self {
        self.mesh = self.mesh.color(color);
        self
    }

    /// Sets shading mode (`Lit`, `Flat`, `Wireframe`).
    #[must_use]
    pub fn shading(mut self, shading: ShadingMode) -> Self {
        self.mesh = self.mesh.shading(shading);
        self
    }

    /// Enables triangle wireframe edge overlay.
    #[must_use]
    pub fn wireframe_overlay(mut self, enabled: bool) -> Self {
        self.mesh = self.mesh.wireframe_overlay(enabled);
        self
    }

    /// Sets display label.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.mesh = self.mesh.label(label);
        self
    }

    /// Borrowed reference to the extracted [`Mesh3D`].
    #[must_use]
    pub const fn mesh(&self) -> &Mesh3D {
        &self.mesh
    }
}

/// Extracts a watertight triangle [`Mesh3D`] at scalar `isovalue` using 6-tetrahedron Marching Tetrahedra.
#[must_use]
pub fn extract_isosurface(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    values: &[f64],
    isovalue: f64,
) -> Mesh3D {
    let (nx, ny, nz) = (x.len(), y.len(), z.len());
    if nx < 2 || ny < 2 || nz < 2 || !isovalue.is_finite() || values.len() < nx * ny * nz {
        return Mesh3D::new(Vec::new(), Vec::new());
    }
    let idx = |i: usize, j: usize, k: usize| k * ny * nx + j * nx + i;

    const TETRAS: [[usize; 4]; 6] = [
        [0, 1, 2, 6],
        [0, 1, 5, 6],
        [0, 5, 4, 6],
        [0, 4, 7, 6],
        [0, 7, 3, 6],
        [0, 3, 2, 6],
    ];

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let corners_pos = [
                    [x[i], y[j], z[k]],
                    [x[i + 1], y[j], z[k]],
                    [x[i + 1], y[j + 1], z[k]],
                    [x[i], y[j + 1], z[k]],
                    [x[i], y[j], z[k + 1]],
                    [x[i + 1], y[j], z[k + 1]],
                    [x[i + 1], y[j + 1], z[k + 1]],
                    [x[i], y[j + 1], z[k + 1]],
                ];
                let corners_val = [
                    values[idx(i, j, k)],
                    values[idx(i + 1, j, k)],
                    values[idx(i + 1, j + 1, k)],
                    values[idx(i, j + 1, k)],
                    values[idx(i, j, k + 1)],
                    values[idx(i + 1, j, k + 1)],
                    values[idx(i + 1, j + 1, k + 1)],
                    values[idx(i, j + 1, k + 1)],
                ];
                if corners_val.iter().any(|v| !v.is_finite()) {
                    continue;
                }

                for tet in TETRAS {
                    let mut above = [0usize; 4];
                    let mut below = [0usize; 4];
                    let mut na = 0usize;
                    let mut nb = 0usize;
                    for &c in &tet {
                        if corners_val[c] >= isovalue {
                            above[na] = c;
                            na += 1;
                        } else {
                            below[nb] = c;
                            nb += 1;
                        }
                    }
                    if na == 0 || na == 4 {
                        continue;
                    }

                    let interp = |a: usize, b: usize| -> [f64; 3] {
                        let va = corners_val[a];
                        let vb = corners_val[b];
                        let denom = vb - va;
                        let t = if denom.abs() <= 1e-12 {
                            0.5
                        } else {
                            ((isovalue - va) / denom).clamp(0.0, 1.0)
                        };
                        let pa = corners_pos[a];
                        let pb = corners_pos[b];
                        [
                            pa[0] + (pb[0] - pa[0]) * t,
                            pa[1] + (pb[1] - pa[1]) * t,
                            pa[2] + (pb[2] - pa[2]) * t,
                        ]
                    };

                    let push_oriented = |verts: &mut Vec<[f64; 3]>,
                                         tris: &mut Vec<[usize; 3]>,
                                         mut p0: [f64; 3],
                                         p1: [f64; 3],
                                         mut p2: [f64; 3],
                                         ref_above: [f64; 3]| {
                        let n = cross3(sub3(p1, p0), sub3(p2, p0));
                        // Ensure outward normal points away from the above-threshold side.
                        if dot3(n, sub3(ref_above, p0)) > 0.0 {
                            std::mem::swap(&mut p0, &mut p2);
                        }
                        let base = verts.len();
                        verts.push(p0);
                        verts.push(p1);
                        verts.push(p2);
                        tris.push([base, base + 1, base + 2]);
                    };

                    if na == 1 {
                        let p = above[0];
                        let v0 = interp(p, below[0]);
                        let v1 = interp(p, below[1]);
                        let v2 = interp(p, below[2]);
                        push_oriented(&mut vertices, &mut indices, v0, v1, v2, corners_pos[p]);
                    } else if na == 3 {
                        let p = below[0];
                        let v0 = interp(p, above[0]);
                        let v1 = interp(p, above[1]);
                        let v2 = interp(p, above[2]);
                        push_oriented(
                            &mut vertices,
                            &mut indices,
                            v0,
                            v2,
                            v1,
                            corners_pos[above[0]],
                        );
                    } else {
                        // na == 2 && nb == 2
                        let v00 = interp(above[0], below[0]);
                        let v01 = interp(above[0], below[1]);
                        let v10 = interp(above[1], below[0]);
                        let v11 = interp(above[1], below[1]);
                        let mid_above = scale3(add3(corners_pos[above[0]], corners_pos[above[1]]), 0.5);
                        push_oriented(&mut vertices, &mut indices, v00, v10, v11, mid_above);
                        push_oriented(&mut vertices, &mut indices, v00, v11, v01, mid_above);
                    }
                }
            }
        }
    }

    Mesh3D::new(vertices, indices).color(Color32::from_rgb(76, 158, 224))
}

/// Polymorphic 3D plot item enum accepted by [`Plot3D`](crate::plot3d::Plot3D).
#[derive(Clone, Debug)]
pub enum PlotItem3D {
    /// 3D colormapped/lit surface.
    Surface(SurfaceExt),
    /// 3D wireframe mesh.
    Wireframe(Wireframe3D),
    /// Arbitrary indexed 3D triangle mesh.
    Mesh(Mesh3D),
    /// 3D polyline.
    Line(Line3D),
    /// 3D point cloud.
    Scatter(Scatter3D),
    /// 3D contour lines.
    Contour(Contour3D),
    /// 3D vector arrows.
    Quiver(Quiver3D),
    /// 3D vertical prism bars.
    Bar(Bar3D),
    /// Orthogonal 3D scalar volume slices.
    VolumeSlice(VolumeSlice),
    /// Watertight Marching Tetrahedra isosurface.
    Isosurface(Isosurface),
}

impl From<SurfaceExt> for PlotItem3D {
    fn from(v: SurfaceExt) -> Self {
        Self::Surface(v)
    }
}
impl From<Wireframe3D> for PlotItem3D {
    fn from(v: Wireframe3D) -> Self {
        Self::Wireframe(v)
    }
}
impl From<Mesh3D> for PlotItem3D {
    fn from(v: Mesh3D) -> Self {
        Self::Mesh(v)
    }
}
impl From<Line3D> for PlotItem3D {
    fn from(v: Line3D) -> Self {
        Self::Line(v)
    }
}
impl From<Scatter3D> for PlotItem3D {
    fn from(v: Scatter3D) -> Self {
        Self::Scatter(v)
    }
}
impl From<Contour3D> for PlotItem3D {
    fn from(v: Contour3D) -> Self {
        Self::Contour(v)
    }
}
impl From<Quiver3D> for PlotItem3D {
    fn from(v: Quiver3D) -> Self {
        Self::Quiver(v)
    }
}
impl From<Bar3D> for PlotItem3D {
    fn from(v: Bar3D) -> Self {
        Self::Bar(v)
    }
}
impl From<VolumeSlice> for PlotItem3D {
    fn from(v: VolumeSlice) -> Self {
        Self::VolumeSlice(v)
    }
}
impl From<Isosurface> for PlotItem3D {
    fn from(v: Isosurface) -> Self {
        Self::Isosurface(v)
    }
}

impl PlotItem3D {
    /// Expands `bounds` to contain all finite coordinates of this item.
    pub fn extend_bounds(&self, bounds: &mut Bounds3D) {
        match self {
            Self::Surface(s) => extend_grid_bounds(&s.x, &s.y, &s.z, bounds),
            Self::Wireframe(w) => extend_grid_bounds(&w.x, &w.y, &w.z, bounds),
            Self::Mesh(m) => {
                for &p in &m.vertices {
                    bounds.include(p);
                }
            }
            Self::Line(l) => {
                let n = l.len();
                let (xs, ys, zs) = (l.xy.x(), l.xy.y(), &l.z[..n]);
                for i in 0..n {
                    bounds.include([xs[i], ys[i], zs[i]]);
                }
            }
            Self::Scatter(s) => {
                let n = s.len();
                let (xs, ys, zs) = (s.xy.x(), s.xy.y(), &s.z[..n]);
                for i in 0..n {
                    bounds.include([xs[i], ys[i], zs[i]]);
                }
            }
            Self::Contour(c) => {
                if let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) =
                    (c.x.first(), c.x.last(), c.y.first(), c.y.last())
                {
                    if let Some(z0) = c.z_offset {
                        bounds.include([x0, y0, z0]);
                        bounds.include([x1, y1, z0]);
                    } else if let Some((zmin, zmax)) = c.z.min_max() {
                        bounds.include([x0, y0, zmin]);
                        bounds.include([x1, y1, zmax]);
                    }
                }
            }
            Self::Quiver(q) => {
                let n = q.len();
                for i in 0..n {
                    let base = [q.x[i], q.y[i], q.z[i]];
                    let dir = [q.u[i], q.v[i], q.w[i]];
                    if !base.iter().all(|v| v.is_finite()) || !dir.iter().all(|v| v.is_finite()) {
                        continue;
                    }
                    let scaled = if q.normalize {
                        scale3(normalize3(dir), q.length_scale)
                    } else {
                        scale3(dir, q.length_scale)
                    };
                    bounds.include(base);
                    bounds.include(add3(base, scaled));
                }
            }
            Self::Bar(b) => {
                let n = b.len();
                for i in 0..n {
                    let x0 = b.x[i];
                    let y0 = b.y[i];
                    let z0 = b.z_base[i];
                    bounds.include([x0, y0, z0]);
                    bounds.include([x0 + b.dx[i], y0 + b.dy[i], z0 + b.dz[i]]);
                }
            }
            Self::VolumeSlice(v) => {
                if let (Some(&x0), Some(&x1), Some(&y0), Some(&y1), Some(&z0), Some(&z1)) = (
                    v.x.first(),
                    v.x.last(),
                    v.y.first(),
                    v.y.last(),
                    v.z.first(),
                    v.z.last(),
                ) {
                    bounds.include([x0, y0, z0]);
                    bounds.include([x1, y1, z1]);
                }
            }
            Self::Isosurface(iso) => {
                if iso.data_bounds.is_valid() {
                    bounds.include(iso.data_bounds.min);
                    bounds.include(iso.data_bounds.max);
                } else {
                    for &p in &iso.mesh.vertices {
                        bounds.include(p);
                    }
                }
            }
        }
    }

    /// Returns `(Colormap, ColorNorm)` if this item carries colormapped data (for docked colorbar).
    #[must_use]
    pub fn colorbar_info(&self) -> Option<(Colormap, ColorNorm)> {
        match self {
            Self::Surface(s) => Some((s.colormap, s.effective_norm())),
            Self::Wireframe(w) => {
                let cmap = w.colormap?;
                let norm = if let Some(n) = &w.norm {
                    n.clone()
                } else {
                    let (vmin, vmax) = w.z.min_max()?;
                    ColorNorm::Linear {
                        vmin,
                        vmax: if (vmax - vmin).abs() <= 1e-12 {
                            vmin + 1.0
                        } else {
                            vmax
                        },
                    }
                };
                Some((cmap, norm))
            }
            Self::Mesh(m) => Some((m.colormap, m.effective_norm()?)),
            Self::Scatter(s) => {
                let vals = s.values.as_ref()?;
                let norm = s.norm.clone().or_else(|| slice_linear_norm(vals))?;
                Some((s.colormap, norm))
            }
            Self::Contour(c) => {
                let (vmin, vmax) = c.z.min_max()?;
                let norm = c.norm.clone().unwrap_or(ColorNorm::Linear {
                    vmin,
                    vmax: if (vmax - vmin).abs() <= 1e-12 {
                        vmin + 1.0
                    } else {
                        vmax
                    },
                });
                Some((c.colormap, norm))
            }
            Self::Bar(b) => {
                let cmap = b.colormap?;
                let norm = b.norm.clone().or_else(|| bar_linear_norm(b))?;
                Some((cmap, norm))
            }
            Self::VolumeSlice(v) => Some((v.colormap, v.effective_norm())),
            Self::Quiver(q) if q.color_by_magnitude => {
                let mut max_m = 0.0_f64;
                let n = q.len();
                for i in 0..n {
                    let m = (q.u[i] * q.u[i] + q.v[i] * q.v[i] + q.w[i] * q.w[i]).sqrt();
                    if m.is_finite() {
                        max_m = max_m.max(m);
                    }
                }
                if max_m > 0.0 {
                    Some((
                        q.colormap,
                        ColorNorm::Linear {
                            vmin: 0.0,
                            vmax: max_m,
                        },
                    ))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Renders this 3D item into a [`SoftwareCanvas3D`].
    pub fn render_cpu(
        &self,
        canvas: &mut SoftwareCanvas3D,
        view: &ViewTransform3D,
        bounds: &Bounds3D,
        lighting: Lighting3D,
        is_dragging: bool,
    ) {
        match self {
            Self::Surface(s) => render_surface_cpu(s, canvas, view, bounds, lighting, is_dragging),
            Self::Wireframe(w) => render_wireframe_cpu(w, canvas, view, bounds, is_dragging),
            Self::Mesh(m) => render_mesh_cpu(m, canvas, view, bounds, lighting, is_dragging),
            Self::Line(l) => render_line_cpu(l, canvas, view, bounds),
            Self::Scatter(s) => render_scatter_cpu(s, canvas, view, bounds),
            Self::Contour(c) => render_contour_cpu(c, canvas, view, bounds),
            Self::Quiver(q) => render_quiver_cpu(q, canvas, view, bounds),
            Self::Bar(b) => render_bar_cpu(b, canvas, view, bounds, lighting),
            Self::VolumeSlice(v) => render_volume_slice_cpu(v, canvas, view, bounds, is_dragging),
            Self::Isosurface(iso) => {
                render_mesh_cpu(&iso.mesh, canvas, view, bounds, lighting, is_dragging)
            }
        }
    }

    /// Appends triangles `(pos3 + normal3 + rgba4)` and lines `(pos3 + rgba4)` in normalized
    /// `[-1, 1]^3` space for GPU `wgpu` rendering.
    #[cfg(feature = "plot3d-wgpu")]
    pub fn append_gpu_geometry(
        &self,
        bounds: &Bounds3D,
        is_dragging: bool,
        tri_vertices: &mut Vec<[f32; 10]>,
        line_vertices: &mut Vec<[f32; 7]>,
    ) {
        match self {
            Self::Surface(s) => append_surface_gpu(s, bounds, is_dragging, tri_vertices, line_vertices),
            Self::Wireframe(w) => append_wireframe_gpu(w, bounds, is_dragging, line_vertices),
            Self::Mesh(m) => append_mesh_gpu(m, bounds, is_dragging, tri_vertices, line_vertices),
            Self::Isosurface(iso) => {
                append_mesh_gpu(&iso.mesh, bounds, is_dragging, tri_vertices, line_vertices)
            }
            Self::Line(l) => append_line_gpu(l, bounds, line_vertices),
            Self::Bar(b) => append_bar_gpu(b, bounds, tri_vertices, line_vertices),
            Self::Contour(c) => append_contour_gpu(c, bounds, line_vertices),
            Self::Quiver(q) => append_quiver_gpu(q, bounds, line_vertices),
            Self::VolumeSlice(v) => append_volume_slice_gpu(v, bounds, is_dragging, tri_vertices),
            Self::Scatter(s) => append_scatter_gpu(s, bounds, tri_vertices),
        }
    }
}

fn extend_grid_bounds(xs: &[f64], ys: &[f64], z: &GridBuffer, bounds: &mut Bounds3D) {
    let rows = ys.len().min(z.rows());
    let cols = xs.len().min(z.cols());
    if rows == 0 || cols == 0 {
        return;
    }
    let Some((zmin, zmax)) = z.min_max() else {
        return;
    };
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for &xv in &xs[..cols] {
        if xv.is_finite() {
            xmin = xmin.min(xv);
            xmax = xmax.max(xv);
        }
    }
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
    for &yv in &ys[..rows] {
        if yv.is_finite() {
            ymin = ymin.min(yv);
            ymax = ymax.max(yv);
        }
    }
    bounds.include([xmin, ymin, zmin]);
    bounds.include([xmax, ymax, zmax]);
}

fn slice_linear_norm(vals: &[f64]) -> Option<ColorNorm> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in vals.iter().filter(|v| v.is_finite()) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    lo.is_finite().then(|| ColorNorm::Linear {
        vmin: lo,
        vmax: if (hi - lo).abs() <= 1e-12 { lo + 1.0 } else { hi },
    })
}

fn bar_linear_norm(b: &Bar3D) -> Option<ColorNorm> {
    let n = b.len();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        let top = b.z_base[i] + b.dz[i];
        if top.is_finite() {
            lo = lo.min(top);
            hi = hi.max(top);
        }
    }
    lo.is_finite().then(|| ColorNorm::Linear {
        vmin: lo,
        vmax: if (hi - lo).abs() <= 1e-12 { lo + 1.0 } else { hi },
    })
}

fn map_norm_color(cmap: &Colormap, norm: &ColorNorm, val: f64) -> Color32 {
    let t = norm.normalize(val).unwrap_or(0.5);
    cmap.sample(t)
}

fn render_surface_cpu(
    s: &SurfaceExt,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
    lighting: Lighting3D,
    is_dragging: bool,
) {
    let rows_avail = s.y.len().min(s.z.rows());
    let cols_avail = s.x.len().min(s.z.cols());
    if rows_avail < 2 || cols_avail < 2 {
        return;
    }
    if s.shading == ShadingMode::Wireframe {
        let mut wf = Wireframe3D::new(s.x[..cols_avail].to_vec(), s.y[..rows_avail].to_vec(), s.z.clone())
            .colormap(s.colormap);
        if let Some(n) = &s.norm {
            wf = wf.norm(n.clone());
        }
        render_wireframe_cpu(&wf, canvas, view, bounds, is_dragging);
        return;
    }

    let cap = if is_dragging {
        s.drag_resolution
    } else {
        s.idle_resolution
    };
    let rows = sample_indices(rows_avail, cap);
    let cols = sample_indices(cols_avail, cap);
    let nr = rows.len();
    let nc = cols.len();
    let norm = s.effective_norm();
    let cgrid = s.color_values.as_ref().unwrap_or(&s.z);

    let mut world = vec![None; nr * nc];
    let mut proj = vec![None; nr * nc];
    let mut cols_rgba = vec![Color32::TRANSPARENT; nr * nc];

    for (ri, &r) in rows.iter().enumerate() {
        for (ci, &c) in cols.iter().enumerate() {
            let idx = ri * nc + ci;
            let z = s.z.get(r, c).unwrap_or(f64::NAN);
            let p = [s.x[c], s.y[r], z];
            if p.iter().all(|v| v.is_finite()) {
                let p_norm = bounds.normalize_point(p);
                world[idx] = Some(p_norm);
                proj[idx] = view.project_norm(p_norm);
                let cv = cgrid.get(r, c).unwrap_or(z);
                cols_rgba[idx] = map_norm_color(&s.colormap, &norm, cv);
            }
        }
    }

    for ri in 0..nr - 1 {
        for ci in 0..nc - 1 {
            let a = ri * nc + ci;
            for tri_idx in [[a, a + 1, a + nc + 1], [a, a + nc + 1, a + nc]] {
                if let (
                    Some(w0),
                    Some(w1),
                    Some(w2),
                    Some(p0),
                    Some(p1),
                    Some(p2),
                ) = (
                    world[tri_idx[0]],
                    world[tri_idx[1]],
                    world[tri_idx[2]],
                    proj[tri_idx[0]],
                    proj[tri_idx[1]],
                    proj[tri_idx[2]],
                ) {
                    let normal = normalize3(cross3(sub3(w1, w0), sub3(w2, w0)));
                    match s.shading {
                        ShadingMode::Flat => {
                            let c0 = cols_rgba[tri_idx[0]].to_srgba_unmultiplied();
                            let c1 = cols_rgba[tri_idx[1]].to_srgba_unmultiplied();
                            let c2 = cols_rgba[tri_idx[2]].to_srgba_unmultiplied();
                            let avg = |k: usize| ((u16::from(c0[k]) + u16::from(c1[k]) + u16::from(c2[k])) / 3) as u8;
                            canvas.draw_triangle_flat(
                                [p0, p1, p2],
                                Color32::from_rgba_unmultiplied(avg(0), avg(1), avg(2), 255),
                                0.0,
                            );
                        }
                        ShadingMode::Lit | ShadingMode::SurfaceWithContours => {
                            let lit0 = lighting.shade_color(cols_rgba[tri_idx[0]], normal);
                            let lit1 = lighting.shade_color(cols_rgba[tri_idx[1]], normal);
                            let lit2 = lighting.shade_color(cols_rgba[tri_idx[2]], normal);
                            canvas.draw_triangle_gouraud([p0, p1, p2], [lit0, lit1, lit2], 0.0);
                        }
                        ShadingMode::Wireframe => {}
                    }
                }
            }
        }
    }

    if s.wireframe_overlay {
        let stride_step = ((nr.max(nc)) / 36).max(1);
        for ri in (0..nr).step_by(stride_step) {
            for ci in 0..nc - 1 {
                if let (Some(a), Some(b)) = (proj[ri * nc + ci], proj[ri * nc + ci + 1]) {
                    canvas.draw_line(a, b, s.wireframe_color, 1.0, 0.002);
                }
            }
        }
        for ci in (0..nc).step_by(stride_step) {
            for ri in 0..nr - 1 {
                if let (Some(a), Some(b)) = (proj[ri * nc + ci], proj[(ri + 1) * nc + ci]) {
                    canvas.draw_line(a, b, s.wireframe_color, 1.0, 0.002);
                }
            }
        }
    }

    if s.shading == ShadingMode::SurfaceWithContours {
        let contour = Contour3D {
            x: Arc::clone(&s.x),
            y: Arc::clone(&s.y),
            z: s.z.clone(),
            levels: s.contour_levels.clone(),
            colormap: s.colormap,
            norm: Some(norm),
            z_offset: Some(bounds.min[2]),
            width: 1.5,
            label: String::new(),
        };
        render_contour_cpu(&contour, canvas, view, bounds);
    }
}

fn render_wireframe_cpu(
    w: &Wireframe3D,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
    is_dragging: bool,
) {
    let rows_avail = w.y.len().min(w.z.rows());
    let cols_avail = w.x.len().min(w.z.cols());
    if rows_avail < 2 || cols_avail < 2 {
        return;
    }
    let cap = if is_dragging {
        w.drag_resolution
    } else {
        w.idle_resolution
    };
    let rows = sample_indices(rows_avail, cap);
    let cols = sample_indices(cols_avail, cap);
    let norm = w.colormap.as_ref().map(|_| {
        if let Some(n) = &w.norm {
            n.clone()
        } else {
            let (vmin, vmax) = w.z.min_max().unwrap_or((0.0, 1.0));
            ColorNorm::Linear {
                vmin,
                vmax: if (vmax - vmin).abs() <= 1e-12 { vmin + 1.0 } else { vmax },
            }
        }
    });

    let mut grid = Vec::with_capacity(rows.len() * cols.len());
    for &r in &rows {
        for &c in &cols {
            let z = w.z.get(r, c).unwrap_or(f64::NAN);
            let pt = [w.x[c], w.y[r], z];
            let p = view.project_data(bounds, pt);
            let col = match (&w.colormap, &norm) {
                (Some(cmap), Some(n)) => map_norm_color(cmap, n, z),
                _ => w.color,
            };
            grid.push(p.map(|pr| (pr, col)));
        }
    }
    let nc = cols.len();
    for ri in 0..rows.len() {
        for ci in 0..nc - 1 {
            if let (Some((pa, ca)), Some((pb, _))) = (grid[ri * nc + ci], grid[ri * nc + ci + 1]) {
                canvas.draw_line(pa, pb, ca, w.width, 0.0);
            }
        }
    }
    for ci in 0..nc {
        for ri in 0..rows.len() - 1 {
            if let (Some((pa, ca)), Some((pb, _))) = (grid[ri * nc + ci], grid[(ri + 1) * nc + ci]) {
                canvas.draw_line(pa, pb, ca, w.width, 0.0);
            }
        }
    }
}

fn render_mesh_cpu(
    m: &Mesh3D,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
    lighting: Lighting3D,
    is_dragging: bool,
) {
    if m.vertices.is_empty() || m.indices.is_empty() {
        return;
    }
    let norm = m.effective_norm();
    let stride = if is_dragging && m.indices.len() > m.drag_triangle_cap.max(1) {
        (m.indices.len() / m.drag_triangle_cap.max(1)).max(1)
    } else {
        1
    };
    let vert_color = |vi: usize| -> Color32 {
        if let Some(colors) = &m.colors
            && let Some(&c) = colors.get(vi)
        {
            return c;
        }
        if let (Some(vals), Some(n)) = (&m.values, &norm)
            && let Some(&v) = vals.get(vi)
        {
            return map_norm_color(&m.colormap, n, v);
        }
        m.color
    };

    for &[i0, i1, i2] in m.indices.iter().step_by(stride) {
        if i0 >= m.vertices.len() || i1 >= m.vertices.len() || i2 >= m.vertices.len() {
            continue;
        }
        let w0 = bounds.normalize_point(m.vertices[i0]);
        let w1 = bounds.normalize_point(m.vertices[i1]);
        let w2 = bounds.normalize_point(m.vertices[i2]);
        let (Some(p0), Some(p1), Some(p2)) = (
            view.project_norm(w0),
            view.project_norm(w1),
            view.project_norm(w2),
        ) else {
            continue;
        };
        let c0 = vert_color(i0);
        let c1 = vert_color(i1);
        let c2 = vert_color(i2);
        if m.shading == ShadingMode::Wireframe {
            canvas.draw_line(p0, p1, c0, 1.0, 0.0);
            canvas.draw_line(p1, p2, c1, 1.0, 0.0);
            canvas.draw_line(p2, p0, c2, 1.0, 0.0);
            continue;
        }
        let normal = normalize3(cross3(sub3(w1, w0), sub3(w2, w0)));
        if m.shading == ShadingMode::Flat {
            canvas.draw_triangle_flat([p0, p1, p2], c0, 0.0);
        } else {
            canvas.draw_triangle_gouraud(
                [p0, p1, p2],
                [
                    lighting.shade_color(c0, normal),
                    lighting.shade_color(c1, normal),
                    lighting.shade_color(c2, normal),
                ],
                0.0,
            );
        }
        if m.wireframe_overlay {
            let wc = Color32::from_rgba_unmultiplied(20, 25, 30, 110);
            canvas.draw_line(p0, p1, wc, 1.0, 0.002);
            canvas.draw_line(p1, p2, wc, 1.0, 0.002);
            canvas.draw_line(p2, p0, wc, 1.0, 0.002);
        }
    }
}

fn render_line_cpu(
    l: &Line3D,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
) {
    let n = l.len();
    if n == 0 {
        return;
    }
    let (xs, ys, zs) = (l.xy.x(), l.xy.y(), &l.z[..n]);
    let norm = l.values.as_deref().and_then(slice_linear_norm);
    let mut prev: Option<([f64; 3], Color32)> = None;
    for j in sample_indices(n, 16_384) {
        let p = [xs[j], ys[j], zs[j]];
        let col = match (&l.values, &norm) {
            (Some(vals), Some(nm)) => vals.get(j).copied().map_or(l.color, |v| map_norm_color(&l.colormap, nm, v)),
            _ => l.color,
        };
        if let Some(sp) = view.project_data(bounds, p) {
            if let Some((pa, ca)) = prev {
                canvas.draw_line(pa, sp, ca, l.width, 0.001);
            }
            prev = Some((sp, col));
        } else {
            prev = None;
        }
    }
}

fn render_scatter_cpu(
    s: &Scatter3D,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
) {
    let n = s.len();
    if n == 0 {
        return;
    }
    let (xs, ys, zs) = (s.xy.x(), s.xy.y(), &s.z[..n]);
    let norm = s
        .norm
        .clone()
        .or_else(|| s.values.as_deref().and_then(slice_linear_norm));

    for j in sample_indices(n, 24_000) {
        let Some(sp) = view.project_data(bounds, [xs[j], ys[j], zs[j]]) else {
            continue;
        };
        let col = match (&s.values, &norm) {
            (Some(vals), Some(nm)) => vals.get(j).copied().map_or(s.color, |v| map_norm_color(&s.colormap, nm, v)),
            _ => s.color,
        };
        let r = s
            .sizes
            .as_ref()
            .and_then(|sz| sz.get(j).copied())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(s.radius, |v| v as f32)
            .clamp(1.0, 24.0);
        canvas.draw_dot(sp, col, r.round() as i32, 0.002);
    }
}

fn render_contour_cpu(
    c: &Contour3D,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
) {
    let rows = c.y.len().min(c.z.rows());
    let cols = c.x.len().min(c.z.cols());
    if rows < 2 || cols < 2 {
        return;
    }
    let levels = resolve_contour_levels(&c.z, &c.levels);
    if levels.is_empty() {
        return;
    }
    let norm = c.norm.clone().unwrap_or_else(|| {
        let (vmin, vmax) = c.z.min_max().unwrap_or((0.0, 1.0));
        ColorNorm::Linear {
            vmin,
            vmax: if (vmax - vmin).abs() <= 1e-12 { vmin + 1.0 } else { vmax },
        }
    });
    let polylines = extract_contours(&c.x[..cols], &c.y[..rows], &c.z, &levels);
    let bias = if c.z_offset.is_some() { 0.004 } else { 0.002 };

    for poly in polylines {
        let col = map_norm_color(&c.colormap, &norm, poly.level);
        let pz = c.z_offset.unwrap_or(poly.level);
        let mut prev: Option<[f64; 3]> = None;
        for [x, y] in poly.points {
            if let Some(sp) = view.project_data(bounds, [x, y, pz]) {
                if let Some(pa) = prev {
                    canvas.draw_line(pa, sp, col, c.width, bias);
                }
                prev = Some(sp);
            } else {
                prev = None;
            }
        }
    }
}

fn render_quiver_cpu(
    q: &Quiver3D,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
) {
    let n = q.len();
    if n == 0 {
        return;
    }
    let mut max_m = 0.0_f64;
    for i in 0..n {
        let m = (q.u[i] * q.u[i] + q.v[i] * q.v[i] + q.w[i] * q.w[i]).sqrt();
        if m.is_finite() {
            max_m = max_m.max(m);
        }
    }
    let norm = ColorNorm::Linear {
        vmin: 0.0,
        vmax: max_m.max(1e-9),
    };

    for i in sample_indices(n, 4096) {
        let base = [q.x[i], q.y[i], q.z[i]];
        let dir = [q.u[i], q.v[i], q.w[i]];
        if !base.iter().all(|v| v.is_finite()) || !dir.iter().all(|v| v.is_finite()) {
            continue;
        }
        let mag = dot3(dir, dir).sqrt();
        if mag <= 1e-12 {
            continue;
        }
        let vec_world = if q.normalize {
            scale3(normalize3(dir), q.length_scale)
        } else {
            scale3(dir, q.length_scale)
        };
        let tip = add3(base, vec_world);
        let col = if q.color_by_magnitude {
            map_norm_color(&q.colormap, &norm, mag)
        } else {
            q.color
        };

        let Some(p_base) = view.project_data(bounds, base) else {
            continue;
        };
        let Some(p_tip) = view.project_data(bounds, tip) else {
            continue;
        };
        canvas.draw_line(p_base, p_tip, col, 1.5, 0.002);

        // Build 3-fin 3D arrowhead in normalized box coordinates so head angles look uniform regardless of aspect ratio.
        let nb = bounds.normalize_point(base);
        let nt = bounds.normalize_point(tip);
        let delta = sub3(nt, nb);
        let len_n = dot3(delta, delta).sqrt();
        if len_n <= 1e-9 {
            continue;
        }
        let axis = scale3(delta, 1.0 / len_n);
        let ref_up = if axis[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let u1 = normalize3(cross3(axis, ref_up));
        let u2 = cross3(axis, u1);
        let head_len = len_n * q.head_ratio;
        let head_rad = head_len * 0.42;
        let neck = sub3(nt, scale3(axis, head_len));

        for fin in 0..3 {
            let ang = (fin as f64) * std::f64::consts::TAU / 3.0;
            let side = add3(
                neck,
                add3(scale3(u1, head_rad * ang.cos()), scale3(u2, head_rad * ang.sin())),
            );
            if let Some(p_side) = view.project_norm(side) {
                canvas.draw_line(p_tip, p_side, col, 1.5, 0.002);
            }
        }
    }
}

fn bar_prism_faces(
    bounds: &Bounds3D,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
) -> [([[f64; 3]; 4], [f64; 3]); 6] {
    let p = |x, y, z| bounds.normalize_point([x, y, z]);
    let c000 = p(x0, y0, z0);
    let c100 = p(x1, y0, z0);
    let c110 = p(x1, y1, z0);
    let c010 = p(x0, y1, z0);
    let c001 = p(x0, y0, z1);
    let c101 = p(x1, y0, z1);
    let c111 = p(x1, y1, z1);
    let c011 = p(x0, y1, z1);
    [
        ([c001, c101, c111, c011], [0.0, 0.0, 1.0]),   // top
        ([c000, c010, c110, c100], [0.0, 0.0, -1.0]),  // bottom
        ([c000, c100, c101, c001], [0.0, -1.0, 0.0]),  // -Y
        ([c010, c011, c111, c110], [0.0, 1.0, 0.0]),   // +Y
        ([c000, c001, c011, c010], [-1.0, 0.0, 0.0]),  // -X
        ([c100, c110, c111, c101], [1.0, 0.0, 0.0]),   // +X
    ]
}

fn render_bar_cpu(
    b: &Bar3D,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
    lighting: Lighting3D,
) {
    let n = b.len();
    let norm = b.colormap.as_ref().and_then(|_| {
        b.norm.clone().or_else(|| bar_linear_norm(b))
    });

    for i in 0..n {
        let (x0, y0, zb) = (b.x[i], b.y[i], b.z_base[i]);
        let (x1, y1, zt) = (x0 + b.dx[i], y0 + b.dy[i], zb + b.dz[i]);
        if ![x0, y0, zb, x1, y1, zt].into_iter().all(f64::is_finite) {
            continue;
        }
        let base_col = match (&b.colormap, &norm) {
            (Some(cmap), Some(nm)) => map_norm_color(cmap, nm, zt),
            _ => b.color,
        };
        let (za, zb_hi) = if zt >= zb { (zb, zt) } else { (zt, zb) };
        let faces = bar_prism_faces(bounds, x0.min(x1), y0.min(y1), za, x0.max(x1), y0.max(y1), zb_hi);
        for (quad, normal) in faces {
            let shaded = lighting.shade_color(base_col, normal);
            if let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                view.project_norm(quad[0]),
                view.project_norm(quad[1]),
                view.project_norm(quad[2]),
                view.project_norm(quad[3]),
            ) {
                canvas.draw_triangle_flat([p0, p1, p2], shaded, 0.0);
                canvas.draw_triangle_flat([p0, p2, p3], shaded, 0.0);
            }
        }
        if let Some(ec) = b.edge_color {
            let top = [
                bounds.normalize_point([x0.min(x1), y0.min(y1), zb_hi]),
                bounds.normalize_point([x0.max(x1), y0.min(y1), zb_hi]),
                bounds.normalize_point([x0.max(x1), y0.max(y1), zb_hi]),
                bounds.normalize_point([x0.min(x1), y0.max(y1), zb_hi]),
            ];
            let bot = [
                bounds.normalize_point([x0.min(x1), y0.min(y1), za]),
                bounds.normalize_point([x0.max(x1), y0.min(y1), za]),
                bounds.normalize_point([x0.max(x1), y0.max(y1), za]),
                bounds.normalize_point([x0.min(x1), y0.max(y1), za]),
            ];
            for k in 0..4 {
                let next = (k + 1) % 4;
                if let (Some(a), Some(b0), Some(b1)) = (
                    view.project_norm(top[k]),
                    view.project_norm(top[next]),
                    view.project_norm(bot[k]),
                ) {
                    canvas.draw_line(a, b0, ec, 1.0, 0.002);
                    canvas.draw_line(a, b1, ec, 1.0, 0.002);
                }
            }
        }
    }
}

fn render_volume_slice_cpu(
    v: &VolumeSlice,
    canvas: &mut SoftwareCanvas3D,
    view: &ViewTransform3D,
    bounds: &Bounds3D,
    is_dragging: bool,
) {
    let (Some(&x0), Some(&x1), Some(&y0), Some(&y1), Some(&z0), Some(&z1)) = (
        v.x.first(),
        v.x.last(),
        v.y.first(),
        v.y.last(),
        v.z.first(),
        v.z.last(),
    ) else {
        return;
    };
    let res = if is_dragging {
        v.drag_resolution
    } else {
        v.idle_resolution
    }
    .max(4);
    let norm = v.effective_norm();

    let mut draw_plane = |coords: Vec<Vec<[f64; 3]>>| {
        let nr = coords.len();
        let nc = coords.first().map_or(0, Vec::len);
        if nr < 2 || nc < 2 {
            return;
        }
        let mut proj = vec![None; nr * nc];
        let mut cols = vec![None; nr * nc];
        for r in 0..nr {
            for c in 0..nc {
                let p = coords[r][c];
                if let Some(val) = v.sample_trilinear(p[0], p[1], p[2]) {
                    proj[r * nc + c] = view.project_data(bounds, p);
                    cols[r * nc + c] = Some(map_norm_color(&v.colormap, &norm, val));
                }
            }
        }
        for r in 0..nr - 1 {
            for c in 0..nc - 1 {
                let a = r * nc + c;
                for t in [[a, a + 1, a + nc + 1], [a, a + nc + 1, a + nc]] {
                    if let (Some(p0), Some(p1), Some(p2), Some(c0), Some(c1), Some(c2)) = (
                        proj[t[0]],
                        proj[t[1]],
                        proj[t[2]],
                        cols[t[0]],
                        cols[t[1]],
                        cols[t[2]],
                    ) {
                        canvas.draw_triangle_gouraud([p0, p1, p2], [c0, c1, c2], 0.0);
                    }
                }
            }
        }
    };

    for &xs in &v.x_slices {
        let plane = (0..res)
            .map(|r| {
                let y = y0 + (y1 - y0) * (r as f64 / (res - 1) as f64);
                (0..res)
                    .map(|c| [xs, y, z0 + (z1 - z0) * (c as f64 / (res - 1) as f64)])
                    .collect()
            })
            .collect();
        draw_plane(plane);
    }
    for &ys in &v.y_slices {
        let plane = (0..res)
            .map(|r| {
                let x = x0 + (x1 - x0) * (r as f64 / (res - 1) as f64);
                (0..res)
                    .map(|c| [x, ys, z0 + (z1 - z0) * (c as f64 / (res - 1) as f64)])
                    .collect()
            })
            .collect();
        draw_plane(plane);
    }
    for &zs in &v.z_slices {
        let plane = (0..res)
            .map(|r| {
                let y = y0 + (y1 - y0) * (r as f64 / (res - 1) as f64);
                (0..res)
                    .map(|c| [x0 + (x1 - x0) * (c as f64 / (res - 1) as f64), y, zs])
                    .collect()
            })
            .collect();
        draw_plane(plane);
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn color32_to_rgba_f32(c: Color32) -> [f32; 4] {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    [
        f32::from(r) / 255.0,
        f32::from(g) / 255.0,
        f32::from(b) / 255.0,
        f32::from(a) / 255.0,
    ]
}

#[cfg(feature = "plot3d-wgpu")]
fn push_gpu_tri(
    out: &mut Vec<[f32; 10]>,
    pts: [[f64; 3]; 3],
    normal: [f64; 3],
    cols: [Color32; 3],
) {
    let nx = normal[0] as f32;
    let ny = normal[1] as f32;
    let nz = normal[2] as f32;
    for k in 0..3 {
        let rgba = color32_to_rgba_f32(cols[k]);
        out.push([
            pts[k][0] as f32,
            pts[k][1] as f32,
            pts[k][2] as f32,
            nx,
            ny,
            nz,
            rgba[0],
            rgba[1],
            rgba[2],
            rgba[3],
        ]);
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn push_gpu_line(out: &mut Vec<[f32; 7]>, a: [f64; 3], b: [f64; 3], col: Color32) {
    let rgba = color32_to_rgba_f32(col);
    out.push([a[0] as f32, a[1] as f32, a[2] as f32, rgba[0], rgba[1], rgba[2], rgba[3]]);
    out.push([b[0] as f32, b[1] as f32, b[2] as f32, rgba[0], rgba[1], rgba[2], rgba[3]]);
}

#[cfg(feature = "plot3d-wgpu")]
fn append_surface_gpu(
    s: &SurfaceExt,
    bounds: &Bounds3D,
    is_dragging: bool,
    tris: &mut Vec<[f32; 10]>,
    lines: &mut Vec<[f32; 7]>,
) {
    let rows_avail = s.y.len().min(s.z.rows());
    let cols_avail = s.x.len().min(s.z.cols());
    if rows_avail < 2 || cols_avail < 2 {
        return;
    }
    if s.shading == ShadingMode::Wireframe {
        let wf = Wireframe3D::new(s.x[..cols_avail].to_vec(), s.y[..rows_avail].to_vec(), s.z.clone())
            .colormap(s.colormap);
        append_wireframe_gpu(&wf, bounds, is_dragging, lines);
        return;
    }
    let cap = if is_dragging { s.drag_resolution } else { s.idle_resolution };
    let rows = sample_indices(rows_avail, cap);
    let cols = sample_indices(cols_avail, cap);
    let (nr, nc) = (rows.len(), cols.len());
    let norm = s.effective_norm();
    let cgrid = s.color_values.as_ref().unwrap_or(&s.z);

    let mut world = vec![None; nr * nc];
    let mut colors = vec![Color32::TRANSPARENT; nr * nc];
    for (ri, &r) in rows.iter().enumerate() {
        for (ci, &c) in cols.iter().enumerate() {
            let z = s.z.get(r, c).unwrap_or(f64::NAN);
            let p = [s.x[c], s.y[r], z];
            if p.iter().all(|v| v.is_finite()) {
                world[ri * nc + ci] = Some(bounds.normalize_point(p));
                colors[ri * nc + ci] = map_norm_color(&s.colormap, &norm, cgrid.get(r, c).unwrap_or(z));
            }
        }
    }
    for ri in 0..nr - 1 {
        for ci in 0..nc - 1 {
            let a = ri * nc + ci;
            for tri in [[a, a + 1, a + nc + 1], [a, a + nc + 1, a + nc]] {
                if let (Some(w0), Some(w1), Some(w2)) = (world[tri[0]], world[tri[1]], world[tri[2]]) {
                    let normal = if s.shading == ShadingMode::Flat {
                        [0.0, 0.0, 0.0]
                    } else {
                        normalize3(cross3(sub3(w1, w0), sub3(w2, w0)))
                    };
                    let tri_cols = if s.shading == ShadingMode::Flat {
                        let c0 = colors[tri[0]].to_srgba_unmultiplied();
                        let c1 = colors[tri[1]].to_srgba_unmultiplied();
                        let c2 = colors[tri[2]].to_srgba_unmultiplied();
                        let avg = |k: usize| {
                            ((u16::from(c0[k]) + u16::from(c1[k]) + u16::from(c2[k])) / 3) as u8
                        };
                        let flat_c = Color32::from_rgba_unmultiplied(avg(0), avg(1), avg(2), 255);
                        [flat_c, flat_c, flat_c]
                    } else {
                        [colors[tri[0]], colors[tri[1]], colors[tri[2]]]
                    };
                    push_gpu_tri(tris, [w0, w1, w2], normal, tri_cols);
                }
            }
        }
    }
    if s.wireframe_overlay {
        let stride_step = ((nr.max(nc)) / 36).max(1);
        for ri in (0..nr).step_by(stride_step) {
            for ci in 0..nc - 1 {
                if let (Some(a), Some(b)) = (world[ri * nc + ci], world[ri * nc + ci + 1]) {
                    push_gpu_line(lines, a, b, s.wireframe_color);
                }
            }
        }
        for ci in (0..nc).step_by(stride_step) {
            for ri in 0..nr - 1 {
                if let (Some(a), Some(b)) = (world[ri * nc + ci], world[(ri + 1) * nc + ci]) {
                    push_gpu_line(lines, a, b, s.wireframe_color);
                }
            }
        }
    }
    if s.shading == ShadingMode::SurfaceWithContours {
        let contour = Contour3D {
            x: Arc::clone(&s.x),
            y: Arc::clone(&s.y),
            z: s.z.clone(),
            levels: s.contour_levels.clone(),
            colormap: s.colormap,
            norm: Some(norm),
            z_offset: Some(bounds.min[2]),
            width: 1.5,
            label: String::new(),
        };
        append_contour_gpu(&contour, bounds, lines);
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn append_wireframe_gpu(
    w: &Wireframe3D,
    bounds: &Bounds3D,
    is_dragging: bool,
    lines: &mut Vec<[f32; 7]>,
) {
    let rows_avail = w.y.len().min(w.z.rows());
    let cols_avail = w.x.len().min(w.z.cols());
    if rows_avail < 2 || cols_avail < 2 {
        return;
    }
    let cap = if is_dragging { w.drag_resolution } else { w.idle_resolution };
    let rows = sample_indices(rows_avail, cap);
    let cols = sample_indices(cols_avail, cap);
    let norm = w.colormap.as_ref().map(|_| {
        w.norm.clone().unwrap_or_else(|| {
            let (vmin, vmax) = w.z.min_max().unwrap_or((0.0, 1.0));
            ColorNorm::Linear {
                vmin,
                vmax: if (vmax - vmin).abs() <= 1e-12 { vmin + 1.0 } else { vmax },
            }
        })
    });
    let nc = cols.len();
    let mut pts = Vec::with_capacity(rows.len() * nc);
    for &r in &rows {
        for &c in &cols {
            let z = w.z.get(r, c).unwrap_or(f64::NAN);
            let p = [w.x[c], w.y[r], z];
            if p.iter().all(|v| v.is_finite()) {
                let col = match (&w.colormap, &norm) {
                    (Some(cmap), Some(n)) => map_norm_color(cmap, n, z),
                    _ => w.color,
                };
                pts.push(Some((bounds.normalize_point(p), col)));
            } else {
                pts.push(None);
            }
        }
    }
    for ri in 0..rows.len() {
        for ci in 0..nc - 1 {
            if let (Some((a, ca)), Some((b, _))) = (pts[ri * nc + ci], pts[ri * nc + ci + 1]) {
                push_gpu_line(lines, a, b, ca);
            }
        }
    }
    for ci in 0..nc {
        for ri in 0..rows.len() - 1 {
            if let (Some((a, ca)), Some((b, _))) = (pts[ri * nc + ci], pts[(ri + 1) * nc + ci]) {
                push_gpu_line(lines, a, b, ca);
            }
        }
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn append_mesh_gpu(
    m: &Mesh3D,
    bounds: &Bounds3D,
    is_dragging: bool,
    tris: &mut Vec<[f32; 10]>,
    lines: &mut Vec<[f32; 7]>,
) {
    let norm = m.effective_norm();
    let stride = if is_dragging && m.indices.len() > m.drag_triangle_cap.max(1) {
        (m.indices.len() / m.drag_triangle_cap.max(1)).max(1)
    } else {
        1
    };
    let vc = |vi: usize| {
        if let Some(colors) = &m.colors
            && let Some(&c) = colors.get(vi)
        {
            return c;
        }
        if let (Some(vals), Some(nm)) = (&m.values, &norm)
            && let Some(&v) = vals.get(vi)
        {
            return map_norm_color(&m.colormap, nm, v);
        }
        m.color
    };
    for &[i0, i1, i2] in m.indices.iter().step_by(stride) {
        if i0 >= m.vertices.len() || i1 >= m.vertices.len() || i2 >= m.vertices.len() {
            continue;
        }
        let w0 = bounds.normalize_point(m.vertices[i0]);
        let w1 = bounds.normalize_point(m.vertices[i1]);
        let w2 = bounds.normalize_point(m.vertices[i2]);
        let normal = if m.shading == ShadingMode::Flat {
            [0.0, 0.0, 0.0]
        } else {
            normalize3(cross3(sub3(w1, w0), sub3(w2, w0)))
        };
        if m.shading == ShadingMode::Wireframe {
            push_gpu_line(lines, w0, w1, vc(i0));
            push_gpu_line(lines, w1, w2, vc(i1));
            push_gpu_line(lines, w2, w0, vc(i2));
        } else {
            push_gpu_tri(tris, [w0, w1, w2], normal, [vc(i0), vc(i1), vc(i2)]);
        }
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn append_line_gpu(l: &Line3D, bounds: &Bounds3D, lines: &mut Vec<[f32; 7]>) {
    let n = l.len();
    let (xs, ys, zs) = (l.xy.x(), l.xy.y(), &l.z[..n]);
    let norm = l.values.as_deref().and_then(slice_linear_norm);
    let mut prev: Option<[f64; 3]> = None;
    for j in sample_indices(n, 32_768) {
        let p = [xs[j], ys[j], zs[j]];
        if p.iter().all(|v| v.is_finite()) {
            let np = bounds.normalize_point(p);
            if let Some(a) = prev {
                let col = match (&l.values, &norm) {
                    (Some(vals), Some(nm)) => vals.get(j).copied().map_or(l.color, |v| map_norm_color(&l.colormap, nm, v)),
                    _ => l.color,
                };
                push_gpu_line(lines, a, np, col);
            }
            prev = Some(np);
        } else {
            prev = None;
        }
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn append_bar_gpu(
    b: &Bar3D,
    bounds: &Bounds3D,
    tris: &mut Vec<[f32; 10]>,
    lines: &mut Vec<[f32; 7]>,
) {
    let n = b.len();
    let norm = b.colormap.as_ref().and_then(|_| b.norm.clone().or_else(|| bar_linear_norm(b)));
    for i in 0..n {
        let (x0, y0, zb) = (b.x[i], b.y[i], b.z_base[i]);
        let (x1, y1, zt) = (x0 + b.dx[i], y0 + b.dy[i], zb + b.dz[i]);
        if ![x0, y0, zb, x1, y1, zt].into_iter().all(f64::is_finite) {
            continue;
        }
        let col = match (&b.colormap, &norm) {
            (Some(cmap), Some(nm)) => map_norm_color(cmap, nm, zt),
            _ => b.color,
        };
        let (za, zb_hi) = if zt >= zb { (zb, zt) } else { (zt, zb) };
        let faces = bar_prism_faces(bounds, x0.min(x1), y0.min(y1), za, x0.max(x1), y0.max(y1), zb_hi);
        for (quad, normal) in faces {
            push_gpu_tri(tris, [quad[0], quad[1], quad[2]], normal, [col, col, col]);
            push_gpu_tri(tris, [quad[0], quad[2], quad[3]], normal, [col, col, col]);
        }
        let _ = lines;
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn append_contour_gpu(c: &Contour3D, bounds: &Bounds3D, lines: &mut Vec<[f32; 7]>) {
    let rows = c.y.len().min(c.z.rows());
    let cols = c.x.len().min(c.z.cols());
    if rows < 2 || cols < 2 {
        return;
    }
    let levels = resolve_contour_levels(&c.z, &c.levels);
    let norm = c.norm.clone().unwrap_or_else(|| {
        let (vmin, vmax) = c.z.min_max().unwrap_or((0.0, 1.0));
        ColorNorm::Linear {
            vmin,
            vmax: if (vmax - vmin).abs() <= 1e-12 { vmin + 1.0 } else { vmax },
        }
    });
    for poly in extract_contours(&c.x[..cols], &c.y[..rows], &c.z, &levels) {
        let col = map_norm_color(&c.colormap, &norm, poly.level);
        let pz = c.z_offset.unwrap_or(poly.level);
        let mut prev = None;
        for [x, y] in poly.points {
            let p = [x, y, pz];
            if p.iter().all(|v| v.is_finite()) {
                let np = bounds.normalize_point(p);
                if let Some(a) = prev {
                    push_gpu_line(lines, a, np, col);
                }
                prev = Some(np);
            } else {
                prev = None;
            }
        }
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn append_quiver_gpu(q: &Quiver3D, bounds: &Bounds3D, lines: &mut Vec<[f32; 7]>) {
    let n = q.len();
    let max_m = (0..n)
        .map(|i| (q.u[i] * q.u[i] + q.v[i] * q.v[i] + q.w[i] * q.w[i]).sqrt())
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    let norm = ColorNorm::Linear {
        vmin: 0.0,
        vmax: max_m.max(1e-9),
    };
    for i in sample_indices(n, 4096) {
        let base = [q.x[i], q.y[i], q.z[i]];
        let dir = [q.u[i], q.v[i], q.w[i]];
        if !base.iter().all(|v| v.is_finite()) || !dir.iter().all(|v| v.is_finite()) {
            continue;
        }
        let mag = dot3(dir, dir).sqrt();
        if mag <= 1e-12 {
            continue;
        }
        let v = if q.normalize {
            scale3(normalize3(dir), q.length_scale)
        } else {
            scale3(dir, q.length_scale)
        };
        let nb = bounds.normalize_point(base);
        let nt = bounds.normalize_point(add3(base, v));
        let col = if q.color_by_magnitude {
            map_norm_color(&q.colormap, &norm, mag)
        } else {
            q.color
        };
        push_gpu_line(lines, nb, nt, col);
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn append_volume_slice_gpu(
    v: &VolumeSlice,
    bounds: &Bounds3D,
    is_dragging: bool,
    tris: &mut Vec<[f32; 10]>,
) {
    let (Some(&x0), Some(&x1), Some(&y0), Some(&y1), Some(&z0), Some(&z1)) = (
        v.x.first(),
        v.x.last(),
        v.y.first(),
        v.y.last(),
        v.z.first(),
        v.z.last(),
    ) else {
        return;
    };
    let res = if is_dragging { v.drag_resolution } else { v.idle_resolution }.max(4);
    let norm = v.effective_norm();
    let mut emit_plane = |coords: Vec<Vec<[f64; 3]>>| {
        let nr = coords.len();
        let nc = coords.first().map_or(0, Vec::len);
        for r in 0..nr.saturating_sub(1) {
            for c in 0..nc.saturating_sub(1) {
                let ps = [coords[r][c], coords[r][c + 1], coords[r + 1][c + 1], coords[r + 1][c]];
                if let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
                    v.sample_trilinear(ps[0][0], ps[0][1], ps[0][2]),
                    v.sample_trilinear(ps[1][0], ps[1][1], ps[1][2]),
                    v.sample_trilinear(ps[2][0], ps[2][1], ps[2][2]),
                    v.sample_trilinear(ps[3][0], ps[3][1], ps[3][2]),
                ) {
                    let wp = ps.map(|p| bounds.normalize_point(p));
                    let cs = [v0, v1, v2, v3].map(|val| map_norm_color(&v.colormap, &norm, val));
                    push_gpu_tri(tris, [wp[0], wp[1], wp[2]], [0.0, 0.0, 0.0], [cs[0], cs[1], cs[2]]);
                    push_gpu_tri(tris, [wp[0], wp[2], wp[3]], [0.0, 0.0, 0.0], [cs[0], cs[2], cs[3]]);
                }
            }
        }
    };
    for &xs in &v.x_slices {
        emit_plane(
            (0..res)
                .map(|r| {
                    let y = y0 + (y1 - y0) * (r as f64 / (res - 1) as f64);
                    (0..res).map(|c| [xs, y, z0 + (z1 - z0) * (c as f64 / (res - 1) as f64)]).collect()
                })
                .collect(),
        );
    }
    for &ys in &v.y_slices {
        emit_plane(
            (0..res)
                .map(|r| {
                    let x = x0 + (x1 - x0) * (r as f64 / (res - 1) as f64);
                    (0..res).map(|c| [x, ys, z0 + (z1 - z0) * (c as f64 / (res - 1) as f64)]).collect()
                })
                .collect(),
        );
    }
    for &zs in &v.z_slices {
        emit_plane(
            (0..res)
                .map(|r| {
                    let y = y0 + (y1 - y0) * (r as f64 / (res - 1) as f64);
                    (0..res).map(|c| [x0 + (x1 - x0) * (c as f64 / (res - 1) as f64), y, zs]).collect()
                })
                .collect(),
        );
    }
}

#[cfg(feature = "plot3d-wgpu")]
fn append_scatter_gpu(s: &Scatter3D, bounds: &Bounds3D, tris: &mut Vec<[f32; 10]>) {
    let n = s.len();
    let (xs, ys, zs) = (s.xy.x(), s.xy.y(), &s.z[..n]);
    let norm = s
        .norm
        .clone()
        .or_else(|| s.values.as_deref().and_then(slice_linear_norm));
    let d = 0.022_f64;
    for j in sample_indices(n, 24_000) {
        let p = [xs[j], ys[j], zs[j]];
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let np = bounds.normalize_point(p);
        let col = match (&s.values, &norm) {
            (Some(vals), Some(nm)) => vals.get(j).copied().map_or(s.color, |v| map_norm_color(&s.colormap, nm, v)),
            _ => s.color,
        };
        // Small axis-aligned diamond octahedron in normalized coordinates.
        let top = [np[0], np[1], np[2] + d];
        let bot = [np[0], np[1], np[2] - d];
        let ring = [
            [np[0] + d, np[1], np[2]],
            [np[0], np[1] + d, np[2]],
            [np[0] - d, np[1], np[2]],
            [np[0], np[1] - d, np[2]],
        ];
        for k in 0..4 {
            let kn = (k + 1) % 4;
            push_gpu_tri(tris, [top, ring[k], ring[kn]], [0.0, 0.0, 0.0], [col, col, col]);
            push_gpu_tri(tris, [bot, ring[kn], ring[k]], [0.0, 0.0, 0.0], [col, col, col]);
        }
    }
}
