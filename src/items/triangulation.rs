use std::collections::HashSet;
use std::ops::RangeInclusive;
use std::sync::Arc;

#[cfg(feature = "colormaps")]
use egui::Mesh;
use egui::{Color32, Pos2, Shape, Stroke, Ui};
use egui_plot::{
    ItemId, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform,
};

#[cfg(feature = "colormaps")]
use crate::color::{ColorNorm, Colorbar, Colormap};
use crate::items::ContourLevels;
#[cfg(feature = "colormaps")]
use crate::items::{ContourExtend, PColorShading};

/// Delaunay triangulation output returned by [`delaunay_triangulate`].
#[derive(Clone, Debug, PartialEq)]
pub struct DelaunayMesh {
    /// Deduplicated 2D points `[x, y]`.
    pub points: Vec<[f64; 2]>,
    /// Counter-clockwise triangle vertex indices `[i, j, k]` into `points`.
    pub triangles: Vec<[usize; 3]>,
    /// Maps each original input index to its deduplicated index inside `points` (or `usize::MAX` if non-finite).
    pub orig_to_unique: Vec<usize>,
}

/// Computes a pure-Rust 2D Delaunay triangulation using Bowyer-Watson circumcircle insertion.
///
/// Non-finite and near-duplicate points (within `1e-11 * domain_extent`) are deduplicated
/// prior to triangulation so sliver degeneracies are avoided cleanly.
#[must_use]
pub fn delaunay_triangulate(raw_points: &[[f64; 2]]) -> DelaunayMesh {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in raw_points {
        if p[0].is_finite() && p[1].is_finite() {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
    }
    if !min_x.is_finite() {
        return DelaunayMesh {
            points: Vec::new(),
            triangles: Vec::new(),
            orig_to_unique: vec![usize::MAX; raw_points.len()],
        };
    }

    let dx = (max_x - min_x).max(1.0);
    let dy = (max_y - min_y).max(1.0);
    let span = dx.max(dy);
    let tol_sq = (span * 1e-11) * (span * 1e-11);

    let mut unique: Vec<[f64; 2]> = Vec::with_capacity(raw_points.len());
    let mut orig_to_unique = vec![usize::MAX; raw_points.len()];

    for (orig_i, p) in raw_points.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite()) {
            continue;
        }
        // Check existing buckets or scan near matches? For general sizes, use hash quantization.
        let found = unique.iter().position(|q| {
            let ex = p[0] - q[0];
            let ey = p[1] - q[1];
            ex * ex + ey * ey <= tol_sq
        });
        if let Some(ui) = found {
            orig_to_unique[orig_i] = ui;
        } else {
            let idx = unique.len();
            unique.push(*p);
            orig_to_unique[orig_i] = idx;
        }
    }

    let n = unique.len();
    if n < 3 {
        return DelaunayMesh {
            points: unique,
            triangles: Vec::new(),
            orig_to_unique,
        };
    }

    // Super-triangle vertices appended temporarily at indices `n, n+1, n+2`
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let delta = 20.0 * span;
    let mut pts = unique.clone();
    pts.push([cx - delta, cy - delta]);
    pts.push([cx + 2.0 * delta, cy - delta]);
    pts.push([cx, cy + 2.0 * delta]);

    let mut tris: Vec<[usize; 3]> = vec![ensure_ccw(&pts, [n, n + 1, n + 2])];

    for pi in 0..n {
        let p = pts[pi];
        let mut bad = Vec::new();
        for (ti, &t) in tris.iter().enumerate() {
            if in_circumcircle(pts[t[0]], pts[t[1]], pts[t[2]], p) {
                bad.push(ti);
            }
        }
        if bad.is_empty() {
            continue;
        }

        // Collect directed boundary edges appearing exactly once among bad triangles
        let mut poly_edges: Vec<[usize; 2]> = Vec::new();
        for &ti in &bad {
            let t = tris[ti];
            for e in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                if let Some(rev_pos) = poly_edges.iter().position(|o| o[0] == e[1] && o[1] == e[0]) {
                    poly_edges.swap_remove(rev_pos);
                } else {
                    poly_edges.push(e);
                }
            }
        }

        for &ti in bad.iter().rev() {
            tris.swap_remove(ti);
        }

        for [ea, eb] in poly_edges {
            let tri = [ea, eb, pi];
            if orient2d(pts[tri[0]], pts[tri[1]], pts[tri[2]]).abs() > 1e-18 * span * span {
                tris.push(ensure_ccw(&pts, tri));
            }
        }
    }

    tris.retain(|t| t[0] < n && t[1] < n && t[2] < n);

    DelaunayMesh {
        points: unique,
        triangles: tris,
        orig_to_unique,
    }
}

/// Wireframe triangular mesh plot (`plt.triplot`).
pub struct TriPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    points: Arc<[[f64; 2]]>,
    edges: Arc<[(usize, usize)]>,
    show_vertices: bool,
    color: Color32,
    stroke_width: f32,
    bounds: PlotBounds,
}

impl TriPlot {
    /// Builds a [`TriPlot`] from scattered points (automatically Delaunay-triangulated).
    #[must_use]
    pub fn from_points(name: impl Into<String>, points: &[[f64; 2]]) -> Self {
        let mesh = delaunay_triangulate(points);
        Self::new(name, mesh.points, mesh.triangles)
    }

    /// Creates a [`TriPlot`] from explicit vertices and triangle indices `[i, j, k]`.
    #[must_use]
    pub fn new(name: impl Into<String>, points: Vec<[f64; 2]>, triangles: Vec<[usize; 3]>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
        for [a, b, c] in triangles {
            if a < points.len() && b < points.len() && c < points.len() {
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    edge_set.insert(if u < v { (u, v) } else { (v, u) });
                }
            }
        }
        let edges: Vec<(usize, usize)> = edge_set.into_iter().collect();
        let bounds = pts_bounds(&points);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            points: Arc::from(points),
            edges: Arc::from(edges),
            show_vertices: false,
            color: Color32::from_rgb(0, 114, 189),
            stroke_width: 1.0,
            bounds,
        }
    }

    /// Toggles vertex dots at triangulation nodes.
    #[inline]
    #[must_use]
    pub const fn show_vertices(mut self, show: bool) -> Self {
        self.show_vertices = show;
        self
    }

    /// Sets wireframe line color.
    #[inline]
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }

    /// Sets wireframe stroke width in UI points.
    #[inline]
    #[must_use]
    pub fn stroke_width(mut self, width: f32) -> Self {
        self.stroke_width = width.max(0.4);
        self
    }

    /// Number of unique triangulation edges.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }
}

impl PlotItem for TriPlot {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let stroke = Stroke::new(
            if self.highlight {
                self.stroke_width * 1.5
            } else {
                self.stroke_width
            },
            self.color,
        );
        for &(a, b) in self.edges.iter() {
            let pa = transform.position_from_point(&PlotPoint::new(self.points[a][0], self.points[a][1]));
            let pb = transform.position_from_point(&PlotPoint::new(self.points[b][0], self.points[b][1]));
            shapes.push(Shape::line_segment([pa, pb], stroke));
        }
        if self.show_vertices {
            for p in self.points.iter() {
                let sp = transform.position_from_point(&PlotPoint::new(p[0], p[1]));
                shapes.push(Shape::circle_filled(sp, 2.5, self.color));
            }
        }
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
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.bounds
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Scalar-colored unstructured triangular mesh (`plt.tripcolor`).
#[cfg(feature = "colormaps")]
pub struct TriPColor {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    points: Arc<[[f64; 2]]>,
    triangles: Arc<[[usize; 3]]>,
    z: Arc<[f64]>,
    shading: PColorShading,
    colormap: Colormap,
    norm: Option<ColorNorm>,
    edge_stroke: Option<Stroke>,
    bounds: PlotBounds,
}

#[cfg(feature = "colormaps")]
impl TriPColor {
    /// Automatically Delaunay-triangulates `(points, z)` and builds a [`TriPColor`] item.
    #[must_use]
    pub fn from_points(name: impl Into<String>, points: &[[f64; 2]], z: &[f64]) -> Self {
        let mesh = delaunay_triangulate(points);
        let mut uz = vec![f64::NAN; mesh.points.len()];
        for (orig_i, &ui) in mesh.orig_to_unique.iter().enumerate() {
            if ui < uz.len()
                && let Some(&zv) = z.get(orig_i)
                && zv.is_finite()
                && !uz[ui].is_finite()
            {
                uz[ui] = zv;
            }
        }
        Self::new(name, mesh.points, mesh.triangles, uz)
    }

    /// Creates a [`TriPColor`] from explicit triangulation geometry and vertex scalars `z`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        points: Vec<[f64; 2]>,
        triangles: Vec<[usize; 3]>,
        z: Vec<f64>,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bounds = pts_bounds(&points);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            points: Arc::from(points),
            triangles: Arc::from(triangles),
            z: Arc::from(z),
            shading: PColorShading::Gouraud,
            colormap: Colormap::Viridis,
            norm: None,
            edge_stroke: None,
            bounds,
        }
    }

    /// Configures `Flat` vs. `Gouraud` triangle shading (default `Gouraud`).
    #[inline]
    #[must_use]
    pub const fn shading(mut self, shading: PColorShading) -> Self {
        self.shading = shading;
        self
    }

    /// Sets [`Colormap`].
    #[inline]
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[inline]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Draws optional triangle edges over shaded facets.
    #[inline]
    #[must_use]
    pub const fn edge_stroke(mut self, stroke: Option<Stroke>) -> Self {
        self.edge_stroke = stroke;
        self
    }

    /// Builds a matching [`Colorbar`].
    #[must_use]
    pub fn colorbar(&self) -> Colorbar {
        Colorbar::with_norm(self.colormap, self.resolved_norm())
    }

    fn resolved_norm(&self) -> ColorNorm {
        if let Some(norm) = &self.norm {
            return norm.clone();
        }
        z_norm(&self.z)
    }
}

#[cfg(feature = "colormaps")]
impl PlotItem for TriPColor {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.triangles.is_empty() {
            return;
        }
        let norm = self.resolved_norm();
        let lut = self.colormap.lut(256);
        let sample_col = |v: f64| -> Color32 {
            match norm.normalize(v) {
                Some(t) => lut[(t * 255.0).round() as usize],
                None => Color32::TRANSPARENT,
            }
        };

        let mut mesh = Mesh::default();
        let mut count = 0usize;
        for &[ia, ib, ic] in self.triangles.iter() {
            if ia >= self.z.len() || ib >= self.z.len() || ic >= self.z.len() {
                continue;
            }
            let (za, zb, zc) = (self.z[ia], self.z[ib], self.z[ic]);
            if !(za.is_finite() && zb.is_finite() && zc.is_finite()) {
                continue;
            }
            let pa = transform.position_from_point(&PlotPoint::new(self.points[ia][0], self.points[ia][1]));
            let pb = transform.position_from_point(&PlotPoint::new(self.points[ib][0], self.points[ib][1]));
            let pc = transform.position_from_point(&PlotPoint::new(self.points[ic][0], self.points[ic][1]));

            let (ca, cb, cc) = match self.shading {
                PColorShading::Flat => {
                    let c = sample_col((za + zb + zc) / 3.0);
                    (c, c, c)
                }
                PColorShading::Gouraud => (sample_col(za), sample_col(zb), sample_col(zc)),
            };
            let b = mesh.vertices.len() as u32;
            mesh.colored_vertex(pa, ca);
            mesh.colored_vertex(pb, cb);
            mesh.colored_vertex(pc, cc);
            mesh.add_triangle(b, b + 1, b + 2);
            count += 1;
            if let Some(stroke) = self.edge_stroke {
                shapes.push(Shape::closed_line(vec![pa, pb, pc], stroke));
            }
            if count >= 20_000 {
                shapes.push(Shape::mesh(core::mem::take(&mut mesh)));
                count = 0;
            }
        }
        if !mesh.vertices.is_empty() {
            shapes.push(Shape::mesh(mesh));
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
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

type TriIsolineSegment = (f64, [f64; 2], [f64; 2]);

#[cfg(feature = "colormaps")]
type TriContourBand = (f64, f64, Vec<[[f64; 2]; 3]>);

/// Unstructured triangle contour isolines (`plt.tricontour`).
pub struct TriContour {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    segments: Arc<Vec<TriIsolineSegment>>,
    color: Color32,
    stroke_width: f32,
    bounds: PlotBounds,
}

impl TriContour {
    /// Extracts isolines directly over an unstructured triangulation `(points, triangles, z)`.
    #[must_use]
    pub fn from_points(
        name: impl Into<String>,
        points: &[[f64; 2]],
        z: &[f64],
        levels: ContourLevels,
    ) -> Self {
        let mesh = delaunay_triangulate(points);
        let mut uz = vec![f64::NAN; mesh.points.len()];
        for (orig_i, &ui) in mesh.orig_to_unique.iter().enumerate() {
            if ui < uz.len()
                && let Some(&zv) = z.get(orig_i)
                && zv.is_finite()
                && !uz[ui].is_finite()
            {
                uz[ui] = zv;
            }
        }
        Self::new(name, &mesh.points, &mesh.triangles, &uz, levels)
    }

    /// Creates a [`TriContour`] from explicit triangulation geometry and vertex values.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        points: &[[f64; 2]],
        triangles: &[[usize; 3]],
        z: &[f64],
        levels: ContourLevels,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bounds = pts_bounds(points);
        let resolved = resolve_slice_levels(z, &levels);
        let mut segs = Vec::new();
        let eps = 1e-11;

        for &level in &resolved {
            for &[ia, ib, ic] in triangles {
                if ia >= z.len() || ib >= z.len() || ic >= z.len() {
                    continue;
                }
                let (za, zb, zc) = (z[ia], z[ib], z[ic]);
                if !(za.is_finite() && zb.is_finite() && zc.is_finite()) {
                    continue;
                }
                let t = [
                    [points[ia][0], points[ia][1], nudge(za, level, eps)],
                    [points[ib][0], points[ib][1], nudge(zb, level, eps)],
                    [points[ic][0], points[ic][1], nudge(zc, level, eps)],
                ];
                let mut crossings = [[0.0_f64; 2]; 2];
                let mut count = 0usize;
                for (u, v) in [(0, 1), (1, 2), (2, 0)] {
                    let da = t[u][2] - level;
                    let db = t[v][2] - level;
                    if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                        let s = da / (t[u][2] - t[v][2]);
                        crossings[count] = [
                            t[u][0] + s * (t[v][0] - t[u][0]),
                            t[u][1] + s * (t[v][1] - t[u][1]),
                        ];
                        count += 1;
                        if count == 2 {
                            break;
                        }
                    }
                }
                if count == 2 {
                    segs.push((level, crossings[0], crossings[1]));
                }
            }
        }

        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            segments: Arc::from(segs),
            color: Color32::from_rgb(35, 35, 35),
            stroke_width: 1.4,
            bounds,
        }
    }

    /// Number of extracted contour segments.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    /// Sets stroke color.
    #[inline]
    #[must_use]
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = color;
        self
    }
}

impl PlotItem for TriContour {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let stroke = Stroke::new(
            if self.highlight {
                self.stroke_width * 1.5
            } else {
                self.stroke_width
            },
            self.color,
        );
        for &(_lvl, a, b) in self.segments.iter() {
            let pa = transform.position_from_point(&PlotPoint::new(a[0], a[1]));
            let pb = transform.position_from_point(&PlotPoint::new(b[0], b[1]));
            shapes.push(Shape::line_segment([pa, pb], stroke));
        }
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
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        self.bounds
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Unstructured filled triangle contour bands (`plt.tricontourf`).
#[cfg(feature = "colormaps")]
pub struct TriContourF {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    bands: Arc<Vec<TriContourBand>>,
    colormap: Colormap,
    norm: ColorNorm,
    bounds: PlotBounds,
}

#[cfg(feature = "colormaps")]
impl TriContourF {
    /// Delaunay-triangulates scattered `(points, z)` and builds filled contour bands.
    #[must_use]
    pub fn from_points(
        name: impl Into<String>,
        points: &[[f64; 2]],
        z: &[f64],
        levels: ContourLevels,
        extend: ContourExtend,
    ) -> Self {
        let mesh = delaunay_triangulate(points);
        let mut uz = vec![f64::NAN; mesh.points.len()];
        for (orig_i, &ui) in mesh.orig_to_unique.iter().enumerate() {
            if ui < uz.len()
                && let Some(&zv) = z.get(orig_i)
                && zv.is_finite()
                && !uz[ui].is_finite()
            {
                uz[ui] = zv;
            }
        }
        Self::new(name, &mesh.points, &mesh.triangles, &uz, levels, extend)
    }

    /// Creates filled contour bands directly on an explicit triangulation.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        points: &[[f64; 2]],
        triangles: &[[usize; 3]],
        z: &[f64],
        levels: ContourLevels,
        extend: ContourExtend,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bounds = pts_bounds(points);
        let resolved = resolve_slice_levels(z, &levels);
        let mut band_defs = Vec::new();
        if !resolved.is_empty() {
            if matches!(extend, ContourExtend::Min | ContourExtend::Both) {
                band_defs.push((f64::NEG_INFINITY, resolved[0]));
            }
            for w in resolved.windows(2) {
                band_defs.push((w[0], w[1]));
            }
            if matches!(extend, ContourExtend::Max | ContourExtend::Both) {
                band_defs.push((*resolved.last().unwrap(), f64::INFINITY));
            }
            if band_defs.is_empty() && resolved.len() == 1 {
                band_defs.push((f64::NEG_INFINITY, resolved[0]));
                band_defs.push((resolved[0], f64::INFINITY));
            }
        }

        let mut bands: Vec<TriContourBand> = band_defs
            .into_iter()
            .map(|(lo, hi)| (lo, hi, Vec::new()))
            .collect();

        for &[ia, ib, ic] in triangles {
            if ia >= z.len() || ib >= z.len() || ic >= z.len() {
                continue;
            }
            let (za, zb, zc) = (z[ia], z[ib], z[ic]);
            if !(za.is_finite() && zb.is_finite() && zc.is_finite()) {
                continue;
            }
            let tri = [
                [points[ia][0], points[ia][1], za],
                [points[ib][0], points[ib][1], zb],
                [points[ic][0], points[ic][1], zc],
            ];
            let tmin = za.min(zb).min(zc);
            let tmax = za.max(zb).max(zc);
            for (lo, hi, out_tris) in &mut bands {
                if tmax < *lo || tmin > *hi {
                    continue;
                }
                clip_tri(tri, *lo, *hi, out_tris);
            }
        }

        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            bands: Arc::from(bands),
            colormap: Colormap::Viridis,
            norm: z_norm(z),
            bounds,
        }
    }

    /// Sets [`Colormap`].
    #[inline]
    #[must_use]
    pub const fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets explicit [`ColorNorm`].
    #[inline]
    #[must_use]
    pub fn norm(mut self, norm: ColorNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Builds a matching [`Colorbar`].
    #[must_use]
    pub fn colorbar(&self) -> Colorbar {
        Colorbar::with_norm(self.colormap, self.norm.clone())
    }
}

#[cfg(feature = "colormaps")]
impl PlotItem for TriContourF {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let mut mesh = Mesh::default();
        let mut count = 0usize;
        for (lo, hi, tris) in self.bands.iter() {
            let mid = match (lo.is_finite(), hi.is_finite()) {
                (true, true) => 0.5 * (*lo + *hi),
                (false, true) => *hi - 1e-6,
                (true, false) => *lo + 1e-6,
                (false, false) => 0.0,
            };
            let col = self.colormap.sample(self.norm.normalize(mid).unwrap_or(0.5));
            for tri in tris {
                let b = mesh.vertices.len() as u32;
                for pt in tri {
                    mesh.colored_vertex(
                        transform.position_from_point(&PlotPoint::new(pt[0], pt[1])),
                        col,
                    );
                }
                mesh.add_triangle(b, b + 1, b + 2);
                count += 1;
                if count >= 20_000 {
                    shapes.push(Shape::mesh(core::mem::take(&mut mesh)));
                    count = 0;
                }
            }
        }
        if !mesh.vertices.is_empty() {
            shapes.push(Shape::mesh(mesh));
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
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Clipped convex polygon cell for one Voronoi generator site.
#[derive(Clone, Debug, PartialEq)]
pub struct VoronoiCell {
    /// Index of the deduplicated site inside `DelaunayMesh::points`.
    pub site_index: usize,
    /// Generator site coordinates `[x, y]`.
    pub site: [f64; 2],
    /// Clipped convex Voronoi cell vertices in CCW/CW boundary order.
    pub polygon: Vec<[f64; 2]>,
}

/// Computes clipped convex Voronoi cells via perpendicular-bisector Sutherland-Hodgman half-plane clipping.
#[must_use]
pub fn compute_voronoi_cells(raw_points: &[[f64; 2]], clip_bounds: PlotBounds) -> Vec<VoronoiCell> {
    let mesh = delaunay_triangulate(raw_points);
    if mesh.points.is_empty() || !clip_bounds.is_valid() {
        return Vec::new();
    }
    let n = mesh.points.len();

    // Build 1-ring + 2-ring neighbor sets from Delaunay triangles (or full set when n <= 128)
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &[a, b, c] in &mesh.triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if !adj[u].contains(&v) {
                adj[u].push(v);
            }
            if !adj[v].contains(&u) {
                adj[v].push(u);
            }
        }
    }

    let xmin = clip_bounds.min()[0];
    let xmax = clip_bounds.max()[0];
    let ymin = clip_bounds.min()[1];
    let ymax = clip_bounds.max()[1];
    let rect_poly = vec![[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]];

    let mut cells = Vec::with_capacity(n);
    for (si, &p) in mesh.points.iter().enumerate() {
        let mut poly = rect_poly.clone();
        let candidates: Vec<usize> = if n <= 128 {
            (0..n).filter(|&j| j != si).collect()
        } else {
            let mut set = adj[si].clone();
            for &nb in &adj[si] {
                for &nb2 in &adj[nb] {
                    if nb2 != si && !set.contains(&nb2) {
                        set.push(nb2);
                    }
                }
            }
            if set.is_empty() {
                (0..n).filter(|&j| j != si).collect()
            } else {
                set
            }
        };

        for q_idx in candidates {
            let q = mesh.points[q_idx];
            // Half-plane closer to p than q: (x - mid) . (q - p) <= 0
            let mid_x = 0.5 * (p[0] + q[0]);
            let mid_y = 0.5 * (p[1] + q[1]);
            let nx = q[0] - p[0];
            let ny = q[1] - p[1];
            poly = clip_poly_halfplane(&poly, |pt| (pt[0] - mid_x) * nx + (pt[1] - mid_y) * ny <= 0.0, |a, b| {
                let da = (a[0] - mid_x) * nx + (a[1] - mid_y) * ny;
                let db = (b[0] - mid_x) * nx + (b[1] - mid_y) * ny;
                let denom = da - db;
                let t = if denom.abs() > 1e-18 {
                    (da / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
            });
            if poly.len() < 3 {
                break;
            }
        }
        if poly.len() >= 3 {
            cells.push(VoronoiCell {
                site_index: si,
                site: p,
                polygon: poly,
            });
        }
    }
    cells
}

/// Voronoi tessellation [`PlotItem`] (`Makie.voronoiplot`).
pub struct VoronoiPlot {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    cells: Arc<Vec<VoronoiCell>>,
    bounds: PlotBounds,
    stroke_color: Color32,
    stroke_width: f32,
    fill_color: Color32,
    show_sites: bool,
    #[cfg(feature = "colormaps")]
    site_values: Option<Vec<f64>>,
    #[cfg(feature = "colormaps")]
    colormap: Option<Colormap>,
    #[cfg(feature = "colormaps")]
    norm: Option<ColorNorm>,
}

impl VoronoiPlot {
    /// Computes Voronoi cells inside `clip_bounds` (if `None`, auto-expands data bounds by `15%`).
    #[must_use]
    pub fn new(name: impl Into<String>, points: &[[f64; 2]], clip_bounds: Option<PlotBounds>) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bounds = clip_bounds.unwrap_or_else(|| {
            let mut b = pts_bounds(points);
            if b.is_valid() {
                let w = b.width().max(1.0);
                let h = b.height().max(1.0);
                PlotBounds::from_min_max(
                    [b.min()[0] - 0.15 * w, b.min()[1] - 0.15 * h],
                    [b.max()[0] + 0.15 * w, b.max()[1] + 0.15 * h],
                )
            } else {
                b.set_x(&PlotBounds::NOTHING);
                PlotBounds::NOTHING
            }
        });
        let cells = Arc::new(compute_voronoi_cells(points, bounds));
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            cells,
            bounds,
            stroke_color: Color32::from_rgb(35, 35, 35),
            stroke_width: 1.2,
            fill_color: Color32::from_rgba_unmultiplied(0, 114, 189, 36),
            show_sites: true,
            #[cfg(feature = "colormaps")]
            site_values: None,
            #[cfg(feature = "colormaps")]
            colormap: None,
            #[cfg(feature = "colormaps")]
            norm: None,
        }
    }

    /// Returns computed clipped [`VoronoiCell`]s.
    #[must_use]
    pub fn cells(&self) -> &[VoronoiCell] {
        &self.cells
    }

    /// Toggles site point markers.
    #[inline]
    #[must_use]
    pub const fn show_sites(mut self, show: bool) -> Self {
        self.show_sites = show;
        self
    }

    /// Sets border stroke color and width.
    #[inline]
    #[must_use]
    pub fn stroke(mut self, color: Color32, width: f32) -> Self {
        self.stroke_color = color;
        self.stroke_width = width.max(0.4);
        self
    }

    /// Colors each Voronoi cell by scalar values mapped through `colormap`.
    #[cfg(feature = "colormaps")]
    #[must_use]
    pub fn color_values(mut self, values: Vec<f64>, colormap: Colormap) -> Self {
        self.norm = Some(z_norm(&values));
        self.site_values = Some(values);
        self.colormap = Some(colormap);
        self
    }
}

impl PlotItem for VoronoiPlot {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let stroke = Stroke::new(
            if self.highlight {
                self.stroke_width * 1.5
            } else {
                self.stroke_width
            },
            self.stroke_color,
        );
        for cell in self.cells.iter() {
            let pts: Vec<Pos2> = cell
                .polygon
                .iter()
                .map(|p| transform.position_from_point(&PlotPoint::new(p[0], p[1])))
                .collect();
            if pts.len() < 3 {
                continue;
            }
            #[cfg(feature = "colormaps")]
            let fill = if let (Some(vals), Some(cmap), Some(norm)) =
                (&self.site_values, self.colormap, &self.norm)
                && let Some(&v) = vals.get(cell.site_index)
                && let Some(t) = norm.normalize(v)
            {
                cmap.sample(t)
            } else {
                self.fill_color
            };
            #[cfg(not(feature = "colormaps"))]
            let fill = self.fill_color;

            shapes.push(Shape::convex_polygon(pts, fill, stroke));
            if self.show_sites {
                let sp = transform.position_from_point(&PlotPoint::new(cell.site[0], cell.site[1]));
                shapes.push(Shape::circle_filled(sp, 2.5, self.stroke_color));
            }
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        self.stroke_color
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
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn ensure_ccw(pts: &[[f64; 2]], t: [usize; 3]) -> [usize; 3] {
    if orient2d(pts[t[0]], pts[t[1]], pts[t[2]]) >= 0.0 {
        t
    } else {
        [t[0], t[2], t[1]]
    }
}

fn in_circumcircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let ax = a[0] - d[0];
    let ay = a[1] - d[1];
    let bx = b[0] - d[0];
    let by = b[1] - d[1];
    let cx = c[0] - d[0];
    let cy = c[1] - d[1];
    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let det = ax * (by * c2 - b2 * cy) - ay * (bx * c2 - b2 * cx) + a2 * (bx * cy - by * cx);
    det > 0.0
}

fn pts_bounds(points: &[[f64; 2]]) -> PlotBounds {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in points {
        if p[0].is_finite() && p[1].is_finite() {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
    }
    if min_x.is_finite() {
        PlotBounds::from_min_max([min_x, min_y], [max_x, max_y])
    } else {
        PlotBounds::NOTHING
    }
}

fn resolve_slice_levels(z: &[f64], levels: &ContourLevels) -> Vec<f64> {
    match levels {
        ContourLevels::Explicit(v) => {
            let mut out: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
            out.sort_by(f64::total_cmp);
            out.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            out
        }
        ContourLevels::Count(n) => {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in z {
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            if !lo.is_finite() {
                return Vec::new();
            }
            let c = (*n).max(1);
            if (hi - lo).abs() <= 1e-12 {
                return vec![lo];
            }
            if c == 1 {
                return vec![0.5 * (lo + hi)];
            }
            (0..c)
                .map(|i| lo + (i as f64 + 1.0) / (c as f64 + 1.0) * (hi - lo))
                .collect()
        }
    }
}

fn nudge(z: f64, level: f64, eps: f64) -> f64 {
    if (z - level).abs() <= eps {
        level + eps
    } else {
        z
    }
}

#[cfg(feature = "colormaps")]
fn z_norm(z: &[f64]) -> ColorNorm {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in z {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo.is_finite() && hi > lo {
        ColorNorm::Linear { vmin: lo, vmax: hi }
    } else if lo.is_finite() {
        ColorNorm::Linear {
            vmin: lo - 0.5,
            vmax: lo + 0.5,
        }
    } else {
        ColorNorm::Linear { vmin: 0.0, vmax: 1.0 }
    }
}

#[cfg(feature = "colormaps")]
fn clip_tri(tri: [[f64; 3]; 3], low: f64, high: f64, out_tris: &mut Vec<[[f64; 2]; 3]>) {
    let mut poly = tri.to_vec();
    if low.is_finite() {
        poly = clip_half3(&poly, |v| v[2] >= low, low);
    }
    if high.is_finite() && poly.len() >= 3 {
        poly = clip_half3(&poly, |v| v[2] <= high, high);
    }
    if poly.len() >= 3 {
        for i in 1..(poly.len() - 1) {
            out_tris.push([
                [poly[0][0], poly[0][1]],
                [poly[i][0], poly[i][1]],
                [poly[i + 1][0], poly[i + 1][1]],
            ]);
        }
    }
}

#[cfg(feature = "colormaps")]
fn clip_half3(poly: &[[f64; 3]], inside: impl Fn([f64; 3]) -> bool, thresh: f64) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ia = inside(a);
        let ib = inside(b);
        if ia {
            out.push(a);
        }
        if ia != ib {
            let da = a[2] - thresh;
            let db = b[2] - thresh;
            let t = if (da - db).abs() > 1e-18 {
                (da / (da - db)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            out.push([
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ]);
        }
    }
    out
}

fn clip_poly_halfplane(
    poly: &[[f64; 2]],
    inside: impl Fn([f64; 2]) -> bool,
    intersect: impl Fn([f64; 2], [f64; 2]) -> [f64; 2],
) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ia = inside(a);
        let ib = inside(b);
        if ia {
            out.push(a);
        }
        if ia != ib {
            out.push(intersect(a, b));
        }
    }
    out
}
