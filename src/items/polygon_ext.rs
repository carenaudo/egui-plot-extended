use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Mesh, Pos2, Shape, Stroke, Ui};
use egui_plot::{
    ItemId, LineStyle, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform,
};

const DEFAULT_POLY_COLOR: Color32 = Color32::from_rgb(0, 114, 189);

/// Extended polygon item counterpart to [`egui_plot::Polygon`].
///
/// Unlike `egui_plot::Polygon` (which uses `Shape::convex_polygon` and corrupts non-convex
/// geometry), [`PolygonExt`] triangulates arbitrary **concave** rings and **interior holes**
/// once on construction using pure-Rust ear-clipping and renders via a single GPU [`Mesh`].
pub struct PolygonExt {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    outer: Vec<[f64; 2]>,
    holes: Vec<Vec<[f64; 2]>>,
    vertices: Vec<[f64; 2]>,
    indices: Vec<u32>,
    fill_color: Option<Color32>,
    stroke: Stroke,
    style: LineStyle,
    bounds: PlotBounds,
}

impl PolygonExt {
    /// Creates a polygon from an outer boundary ring (supports both convex and concave shapes).
    #[must_use]
    pub fn new(name: impl Into<String>, outer: Vec<[f64; 2]>) -> Self {
        Self::with_holes(name, outer, Vec::new())
    }

    /// Creates a polygon with an outer boundary ring and zero or more interior hole rings.
    #[must_use]
    pub fn with_holes(
        name: impl Into<String>,
        outer: Vec<[f64; 2]>,
        holes: Vec<Vec<[f64; 2]>>,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let bounds = compute_poly_bounds(&outer);
        let (vertices, indices) = triangulate_polygon(&outer, &holes);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            outer,
            holes,
            vertices,
            indices,
            fill_color: None,
            stroke: Stroke::new(1.5, DEFAULT_POLY_COLOR),
            style: LineStyle::Solid,
            bounds,
        }
    }

    /// Sets the fill color (defaults to stroke color with `~0.25` alpha).
    #[inline]
    #[must_use]
    pub fn fill_color(mut self, color: impl Into<Color32>) -> Self {
        self.fill_color = Some(color.into());
        self
    }

    /// Sets the outline stroke.
    #[inline]
    #[must_use]
    pub fn stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.stroke = stroke.into();
        self
    }

    /// Sets the outline stroke width.
    #[inline]
    #[must_use]
    pub const fn width(mut self, width: f32) -> Self {
        self.stroke.width = width;
        self
    }

    /// Sets the outline [`LineStyle`].
    #[inline]
    #[must_use]
    pub const fn style(mut self, style: LineStyle) -> Self {
        self.style = style;
        self
    }

    /// Sets an explicit [`ItemId`].
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    /// Returns the precomputed triangulation `(vertices, triangle_indices)`.
    #[must_use]
    pub fn triangulation(&self) -> (&[[f64; 2]], &[u32]) {
        (&self.vertices, &self.indices)
    }

    fn emit_ring_outline(&self, ring: &[[f64; 2]], transform: &PlotTransform, stroke: Stroke, shapes: &mut Vec<Shape>) {
        if ring.len() < 2 || stroke.width <= 0.0 || stroke.color == Color32::TRANSPARENT {
            return;
        }
        let mut pts: Vec<Pos2> = ring
            .iter()
            .filter(|p| p[0].is_finite() && p[1].is_finite())
            .map(|p| transform.position_from_point(&PlotPoint::new(p[0], p[1])))
            .collect();
        if pts.len() < 2 {
            return;
        }
        pts.push(pts[0]);
        match self.style {
            LineStyle::Solid => shapes.push(Shape::line(pts, stroke)),
            LineStyle::Dotted { spacing } => {
                shapes.extend(Shape::dotted_line(&pts, stroke.color, spacing, stroke.width));
            }
            LineStyle::Dashed { length } => {
                let golden = std::f32::consts::GOLDEN_RATIO - 1.0;
                shapes.extend(Shape::dashed_line(&pts, stroke, length, length * golden));
            }
        }
    }
}

impl PlotItem for PolygonExt {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let fill = self
            .fill_color
            .unwrap_or_else(|| self.stroke.color.linear_multiply(0.25));

        if !self.indices.is_empty() && fill != Color32::TRANSPARENT {
            let mut mesh = Mesh::default();
            mesh.reserve_vertices(self.vertices.len());
            mesh.reserve_triangles(self.indices.len() / 3);
            for &[x, y] in &self.vertices {
                let pos = transform.position_from_point(&PlotPoint::new(x, y));
                mesh.colored_vertex(pos, fill);
            }
            mesh.indices.extend_from_slice(&self.indices);
            shapes.push(Shape::Mesh(Arc::new(mesh)));
        }

        let mut stroke = self.stroke;
        if self.highlight {
            stroke.width *= 1.5;
        }
        self.emit_ring_outline(&self.outer, transform, stroke, shapes);
        for hole in &self.holes {
            self.emit_ring_outline(hole, transform, stroke, shapes);
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.stroke.color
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

    fn allow_hover(&self) -> bool {
        false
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

fn compute_poly_bounds(outer: &[[f64; 2]]) -> PlotBounds {
    let mut b = PlotBounds::NOTHING;
    for &[x, y] in outer {
        if x.is_finite() && y.is_finite() {
            b.extend_with(&PlotPoint::new(x, y));
        }
    }
    b
}

/// Triangulates an arbitrary simple polygon (convex or concave) with optional interior holes
/// using pure-Rust ear clipping (`O(V^2)`).
#[must_use]
pub fn triangulate_polygon(
    outer: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
) -> (Vec<[f64; 2]>, Vec<u32>) {
    let mut outer_ring = clean_ring(outer);
    if outer_ring.len() < 3 {
        return (Vec::new(), Vec::new());
    }
    if signed_area(&outer_ring) < 0.0 {
        outer_ring.reverse();
    }

    let mut clean_holes: Vec<Vec<[f64; 2]>> = holes
        .iter()
        .map(|h| clean_ring(h))
        .filter(|h| h.len() >= 3)
        .map(|mut h| {
            if signed_area(&h) > 0.0 {
                h.reverse();
            }
            h
        })
        .collect();

    // Sort holes descending by rightmost X so inner bridges never cross outer bridges.
    clean_holes.sort_by(|a, b| {
        let ax = a.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let bx = b.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        bx.total_cmp(&ax)
    });

    for hole in &clean_holes {
        outer_ring = bridge_hole(outer_ring, hole);
    }

    let indices = if clean_holes.is_empty() && is_convex_ccw(&outer_ring) {
        let mut fan = Vec::with_capacity((outer_ring.len() - 2) * 3);
        for i in 1..(outer_ring.len() - 1) {
            fan.extend_from_slice(&[0, i as u32, (i + 1) as u32]);
        }
        fan
    } else {
        earclip_ccw(&outer_ring)
    };
    (outer_ring, indices)
}

fn is_convex_ccw(pts: &[[f64; 2]]) -> bool {
    let n = pts.len();
    if n < 3 {
        return false;
    }
    let mut x_reversals = 0usize;
    let mut prev_dx = 0.0_f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let c = pts[(i + 2) % n];
        if cross2(a, b, c) < -1e-12 {
            return false;
        }
        let dx = b[0] - a[0];
        if dx.abs() > 1e-12 {
            if prev_dx != 0.0 && dx * prev_dx < 0.0 {
                x_reversals += 1;
                if x_reversals > 2 {
                    return false;
                }
            }
            prev_dx = dx;
        }
    }
    true
}

fn clean_ring(ring: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(ring.len());
    for &p in ring {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if out.last().is_none_or(|prev| (prev[0] - p[0]).abs() > 1e-12 || (prev[1] - p[1]).abs() > 1e-12) {
            out.push(p);
        }
    }
    if out.len() >= 2 {
        let first = out[0];
        let last = out[out.len() - 1];
        if (first[0] - last[0]).abs() <= 1e-12 && (first[1] - last[1]).abs() <= 1e-12 {
            out.pop();
        }
    }
    out
}

fn signed_area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut area = 0.0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        area += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * area
}

fn bridge_hole(mut outer: Vec<[f64; 2]>, hole: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let (h_idx, m) = hole
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a[0].total_cmp(&b[0]))
        .map(|(i, p)| (i, *p))
        .expect("hole has >= 3 points");

    // Ray-cast +x from `m` to find the nearest visible point `x_int` on an outer edge.
    let n = outer.len();
    let mut best_x = f64::INFINITY;
    let mut best_edge_end = 0usize;
    for i in 0..n {
        let a = outer[i];
        let b = outer[(i + 1) % n];
        // Outer is CCW, so rightward edges crossing y = m[1] go upward (a[1] <= m[1] < b[1]) or cross.
        if (a[1] <= m[1] && b[1] > m[1]) || (b[1] <= m[1] && a[1] > m[1]) {
            let t = (m[1] - a[1]) / (b[1] - a[1]);
            let x_int = a[0] + t * (b[0] - a[0]);
            if x_int >= m[0] - 1e-12 && x_int < best_x {
                best_x = x_int;
                best_edge_end = if a[0] >= b[0] { i } else { (i + 1) % n };
            }
        }
    }

    if !best_x.is_finite() {
        return outer;
    }

    let mut p_idx = best_edge_end;
    let p_cand = outer[p_idx];
    let intersect_pt = [best_x, m[1]];

    // Check if any reflex vertex lies inside triangle (m, intersect_pt, p_cand); pick closest angle.
    let mut min_dist_sq = f64::INFINITY;
    let mut better_idx = None;
    for (idx, &v) in outer.iter().enumerate() {
        if idx == p_idx {
            continue;
        }
        if point_in_triangle_or_edge(v, m, intersect_pt, p_cand) {
            let d2 = (v[0] - m[0]).powi(2) + (v[1] - m[1]).powi(2);
            if d2 < min_dist_sq {
                min_dist_sq = d2;
                better_idx = Some(idx);
            }
        }
    }
    if let Some(idx) = better_idx {
        p_idx = idx;
    }

    // Splice hole into outer at p_idx <-> h_idx.
    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    merged.extend_from_slice(&outer[..=p_idx]);
    for k in 0..hole.len() {
        merged.push(hole[(h_idx + k) % hole.len()]);
    }
    merged.push(hole[h_idx]);
    merged.push(outer[p_idx]);
    if p_idx + 1 < outer.len() {
        merged.extend_from_slice(&outer[p_idx + 1..]);
    }
    outer.clear();
    merged
}

fn earclip_ccw(pts: &[[f64; 2]]) -> Vec<u32> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut active: Vec<usize> = (0..n).collect();
    let mut is_reflex: Vec<bool> = (0..n)
        .map(|i| {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            cross2(prev, curr, next) <= 1e-12
        })
        .collect();
    let mut indices = Vec::with_capacity((n - 2) * 3);
    let mut guard = n * n + 16;

    while active.len() > 3 && guard > 0 {
        guard -= 1;
        let len = active.len();
        let mut clipped = false;
        for i in 0..len {
            let prev_idx = (i + len - 1) % len;
            let next_idx = (i + 1) % len;
            let prev = active[prev_idx];
            let curr = active[i];
            let next = active[next_idx];
            let (a, b, c) = (pts[prev], pts[curr], pts[next]);
            if cross2(a, b, c) <= 1e-12 {
                continue;
            }
            let min_x = a[0].min(b[0]).min(c[0]) - 1e-12;
            let max_x = a[0].max(b[0]).max(c[0]) + 1e-12;
            let min_y = a[1].min(b[1]).min(c[1]) - 1e-12;
            let max_y = a[1].max(b[1]).max(c[1]) + 1e-12;
            let contains_other = active.iter().any(|&v| {
                if !is_reflex[v] || v == prev || v == curr || v == next {
                    return false;
                }
                let p = pts[v];
                if p[0] < min_x || p[0] > max_x || p[1] < min_y || p[1] > max_y {
                    return false;
                }
                if eq_pt(p, a) || eq_pt(p, b) || eq_pt(p, c) {
                    return false;
                }
                point_in_triangle_strict(p, a, b, c)
            });
            if contains_other {
                continue;
            }
            indices.extend_from_slice(&[prev as u32, curr as u32, next as u32]);
            active.remove(i);
            let new_len = active.len();
            if new_len >= 3 {
                let p_pos = if i == 0 { new_len - 1 } else { i - 1 };
                let n_pos = i % new_len;
                for pos in [p_pos, n_pos] {
                    let v = active[pos];
                    if is_reflex[v] {
                        let vp = pts[active[(pos + new_len - 1) % new_len]];
                        let vc = pts[v];
                        let vn = pts[active[(pos + 1) % new_len]];
                        if cross2(vp, vc, vn) >= -1e-12 {
                            is_reflex[v] = false;
                        }
                    }
                }
            }
            clipped = true;
            break;
        }
        if !clipped {
            // Remove collinear vertices if any remain.
            let mut removed = false;
            for i in 0..active.len() {
                let len = active.len();
                let a = pts[active[(i + len - 1) % len]];
                let b = pts[active[i]];
                let c = pts[active[(i + 1) % len]];
                if cross2(a, b, c).abs() <= 1e-12 {
                    active.remove(i);
                    removed = true;
                    break;
                }
            }
            if !removed {
                break;
            }
        }
    }

    if active.len() == 3 {
        indices.extend_from_slice(&[active[0] as u32, active[1] as u32, active[2] as u32]);
    }
    indices
}

#[inline]
fn eq_pt(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1e-12 && (a[1] - b[1]).abs() <= 1e-12
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_triangle_strict(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12
}

fn point_in_triangle_or_edge(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    (c1 >= 0.0 && c2 >= 0.0 && c3 >= 0.0) || (c1 <= 0.0 && c2 <= 0.0 && c3 <= 0.0)
}
