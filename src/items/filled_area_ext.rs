use core::hash::Hash;
use std::ops::RangeInclusive;
use std::sync::Arc;

use egui::{Color32, Mesh, Pos2, Shape, Stroke, Ui};
use egui_plot::{
    ItemId, Orientation, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform,
};

use crate::data::DIRECT_POINTS;

const DEFAULT_FILL_COLOR: Color32 = Color32::from_rgba_premultiplied(0, 114, 189, 64);

/// Extended filled-band counterpart to [`egui_plot::FilledArea`].
///
/// Upgrades `egui_plot::FilledArea` with:
/// - Retained `Arc<[f64]>` coordinates (no per-frame `Vec<PlotPoint>` copies),
/// - Safe splitting across non-finite (`NaN` / `Inf`) gaps,
/// - Envelope-preserving M4 decimation for `> 20,000` points,
/// - Exact two-color `where` crossing fill ([`Self::fill_below_color`]),
/// - Vertical (`fill_between`) and horizontal (`fill_betweenx`) orientation.
pub struct FilledAreaExt {
    base: PlotItemBase,
    id: ItemId,
    highlight: bool,
    t: Arc<[f64]>,
    lo: Arc<[f64]>,
    hi: Arc<[f64]>,
    sorted_t: bool,
    bounds: Option<[f64; 4]>,
    orientation: Orientation,
    fill_color: Color32,
    fill_below_color: Option<Color32>,
    stroke: Option<Stroke>,
    decimate: bool,
}

impl FilledAreaExt {
    /// Creates a vertical filled band between `y_low(x)` and `y_high(x)`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        x: Arc<[f64]>,
        y_low: Arc<[f64]>,
        y_high: Arc<[f64]>,
    ) -> Self {
        let name = name.into();
        let id = ItemId::new(&name);
        let len = x.len().min(y_low.len()).min(y_high.len());
        let sorted_t = x[..len]
            .windows(2)
            .all(|w| w[0].is_finite() && w[1].is_finite() && w[0] <= w[1]);
        let bounds = band_bounds(&x[..len], &y_low[..len], &y_high[..len], Orientation::Vertical);
        Self {
            base: PlotItemBase::new(name),
            id,
            highlight: false,
            t: x,
            lo: y_low,
            hi: y_high,
            sorted_t,
            bounds,
            orientation: Orientation::Vertical,
            fill_color: DEFAULT_FILL_COLOR,
            fill_below_color: None,
            stroke: None,
            decimate: true,
        }
    }

    /// Convenience constructor from owned `Vec<f64>` slices.
    #[must_use]
    pub fn from_vecs(
        name: impl Into<String>,
        x: Vec<f64>,
        y_low: Vec<f64>,
        y_high: Vec<f64>,
    ) -> Self {
        Self::new(name, Arc::from(x), Arc::from(y_low), Arc::from(y_high))
    }

    /// Sets vertical (`fill_between`, default) or horizontal (`fill_betweenx`) orientation.
    #[must_use]
    pub fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        let len = self.len();
        self.bounds = band_bounds(&self.t[..len], &self.lo[..len], &self.hi[..len], orientation);
        self
    }

    /// Sets the primary fill color (used when `hi >= lo`, or everywhere if no `fill_below_color` is set).
    #[inline]
    #[must_use]
    pub fn fill_color(mut self, color: impl Into<Color32>) -> Self {
        self.fill_color = color.into();
        self
    }

    /// Enables two-color `where` crossing fill: uses this color whenever `y_high < y_low`.
    #[inline]
    #[must_use]
    pub fn fill_below_color(mut self, color: impl Into<Color32>) -> Self {
        self.fill_below_color = Some(color.into());
        self
    }

    /// Draws an optional boundary stroke along both envelopes.
    #[inline]
    #[must_use]
    pub fn stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.stroke = Some(stroke.into());
        self
    }

    /// Enables or disables envelope-preserving LOD decimation for large series.
    #[inline]
    #[must_use]
    pub const fn decimate(mut self, enabled: bool) -> Self {
        self.decimate = enabled;
        self
    }

    /// Sets an explicit [`ItemId`].
    #[inline]
    #[must_use]
    pub fn id(mut self, id: impl Hash) -> Self {
        self.id = ItemId::new(id);
        self
    }

    fn len(&self) -> usize {
        self.t.len().min(self.lo.len()).min(self.hi.len())
    }

    fn to_plot_point(&self, t: f64, v: f64) -> PlotPoint {
        match self.orientation {
            Orientation::Vertical => PlotPoint::new(t, v),
            Orientation::Horizontal => PlotPoint::new(v, t),
        }
    }

    fn decimate_band(&self, view: [f64; 4], px: [u32; 2]) -> Vec<[f64; 3]> {
        let n = self.len();
        let (ts, los, his) = (&self.t[..n], &self.lo[..n], &self.hi[..n]);
        if !self.decimate || n <= DIRECT_POINTS {
            return (0..n).map(|i| [ts[i], los[i], his[i]]).collect();
        }
        let buckets = match self.orientation {
            Orientation::Vertical => px[0],
            Orientation::Horizontal => px[1],
        }
        .clamp(64, 4096) as usize;

        let (lo_idx, hi_idx) = if self.sorted_t {
            let (a, b) = match self.orientation {
                Orientation::Vertical => (view[0], view[1]),
                Orientation::Horizontal => (view[2], view[3]),
            };
            if a < b {
                (
                    ts.partition_point(|&v| v < a).saturating_sub(1),
                    (ts.partition_point(|&v| v <= b) + 1).min(n),
                )
            } else {
                (0, n)
            }
        } else {
            (0, n)
        };

        let mut out = Vec::with_capacity(buckets * 2 + 64);
        decimate_band_range(ts, los, his, 0..lo_idx, (buckets / 8).max(16), &mut out);
        decimate_band_range(ts, los, his, lo_idx..hi_idx, buckets, &mut out);
        decimate_band_range(ts, los, his, hi_idx..n, (buckets / 8).max(16), &mut out);
        out
    }

    fn emit_segment(
        &self,
        run: &[[f64; 3]],
        transform: &PlotTransform,
        shapes: &mut Vec<Shape>,
    ) {
        if run.len() < 2 {
            return;
        }
        let mut mesh = Mesh::default();
        let mut lo_pts: Vec<Pos2> = Vec::with_capacity(run.len());
        let mut hi_pts: Vec<Pos2> = Vec::with_capacity(run.len());

        for &[t, l, h] in run {
            lo_pts.push(transform.position_from_point(&self.to_plot_point(t, l)));
            hi_pts.push(transform.position_from_point(&self.to_plot_point(t, h)));
        }

        if let Some(below_color) = self.fill_below_color {
            for i in 0..(run.len() - 1) {
                let [t0, l0, h0] = run[i];
                let [t1, l1, h1] = run[i + 1];
                let d0 = h0 - l0;
                let d1 = h1 - l1;
                let p_lo0 = lo_pts[i];
                let p_hi0 = hi_pts[i];
                let p_lo1 = lo_pts[i + 1];
                let p_hi1 = hi_pts[i + 1];

                if (d0 >= 0.0) == (d1 >= 0.0) || (d0 - d1).abs() <= 1e-15 {
                    let c = if 0.5 * (d0 + d1) >= 0.0 {
                        self.fill_color
                    } else {
                        below_color
                    };
                    push_quad(&mut mesh, p_hi0, p_lo0, p_hi1, p_lo1, c);
                } else {
                    let frac = d0 / (d0 - d1);
                    let tc = t0 + frac * (t1 - t0);
                    let vc = l0 + frac * (l1 - l0);
                    let p_cross = transform.position_from_point(&self.to_plot_point(tc, vc));
                    let c0 = if d0 >= 0.0 { self.fill_color } else { below_color };
                    let c1 = if d1 >= 0.0 { self.fill_color } else { below_color };
                    push_tri(&mut mesh, p_hi0, p_lo0, p_cross, c0);
                    push_tri(&mut mesh, p_cross, p_lo1, p_hi1, c1);
                }
            }
        } else {
            mesh.reserve_vertices(run.len() * 2);
            mesh.reserve_triangles((run.len() - 1) * 2);
            let n = run.len();
            for &p in &hi_pts {
                mesh.colored_vertex(p, self.fill_color);
            }
            for &p in &lo_pts {
                mesh.colored_vertex(p, self.fill_color);
            }
            for i in 0..(n - 1) {
                let i = i as u32;
                let n = n as u32;
                mesh.add_triangle(i, n + i, i + 1);
                mesh.add_triangle(n + i, n + i + 1, i + 1);
            }
        }

        if !mesh.vertices.is_empty() {
            shapes.push(Shape::Mesh(Arc::new(mesh)));
        }
        if let Some(stroke) = self.stroke {
            shapes.push(Shape::line(hi_pts, stroke));
            shapes.push(Shape::line(lo_pts, stroke));
        }
    }
}

fn push_tri(mesh: &mut Mesh, a: Pos2, b: Pos2, c: Pos2, color: Color32) {
    let base = mesh.vertices.len() as u32;
    mesh.colored_vertex(a, color);
    mesh.colored_vertex(b, color);
    mesh.colored_vertex(c, color);
    mesh.add_triangle(base, base + 1, base + 2);
}

fn push_quad(mesh: &mut Mesh, a0: Pos2, b0: Pos2, a1: Pos2, b1: Pos2, color: Color32) {
    let base = mesh.vertices.len() as u32;
    mesh.colored_vertex(a0, color);
    mesh.colored_vertex(b0, color);
    mesh.colored_vertex(a1, color);
    mesh.colored_vertex(b1, color);
    mesh.add_triangle(base, base + 1, base + 2);
    mesh.add_triangle(base + 1, base + 3, base + 2);
}

fn decimate_band_range(
    t: &[f64],
    lo: &[f64],
    hi: &[f64],
    range: std::ops::Range<usize>,
    buckets: usize,
    out: &mut Vec<[f64; 3]>,
) {
    let (a, b) = (range.start, range.end);
    if b <= a {
        return;
    }
    let buckets = buckets.max(1);
    if b - a <= buckets * 2 {
        out.extend((a..b).map(|i| [t[i], lo[i], hi[i]]));
        return;
    }
    let step = (b - a).div_ceil(buckets);
    for chunk in (a..b).collect::<Vec<_>>().chunks(step) {
        let first = chunk[0];
        let last = chunk[chunk.len() - 1];
        let mut lmin = f64::INFINITY;
        let mut hmax = f64::NEG_INFINITY;
        let mut any_nan = false;
        for &idx in chunk {
            if t[idx].is_finite() && lo[idx].is_finite() && hi[idx].is_finite() {
                lmin = lmin.min(lo[idx].min(hi[idx]));
                hmax = hmax.max(hi[idx].max(lo[idx]));
            } else {
                any_nan = true;
            }
        }
        if any_nan && !lmin.is_finite() {
            out.push([t[first], f64::NAN, f64::NAN]);
            continue;
        }
        out.push([t[first], lo[first], hi[first]]);
        if chunk.len() > 2 && lmin.is_finite() && hmax.is_finite() {
            out.push([0.5 * (t[first] + t[last]), lmin, hmax]);
        }
        if last != first {
            out.push([t[last], lo[last], hi[last]]);
        }
    }
}

fn band_bounds(t: &[f64], lo: &[f64], hi: &[f64], orientation: Orientation) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
    for ((&tv, &lv), &hv) in t.iter().zip(lo).zip(hi) {
        if tv.is_finite() && lv.is_finite() && hv.is_finite() {
            let vmin = lv.min(hv);
            let vmax = lv.max(hv);
            match orientation {
                Orientation::Vertical => {
                    b = [b[0].min(tv), b[1].max(tv), b[2].min(vmin), b[3].max(vmax)];
                }
                Orientation::Horizontal => {
                    b = [b[0].min(vmin), b[1].max(vmax), b[2].min(tv), b[3].max(tv)];
                }
            }
        }
    }
    b[0].is_finite().then_some(b)
}

impl PlotItem for FilledAreaExt {
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.len() < 2 {
            return;
        }
        let b = transform.bounds();
        let frame = *transform.frame();
        let view = [b.min()[0], b.max()[0], b.min()[1], b.max()[1]];
        let px = [frame.width().max(1.0) as u32, frame.height().max(1.0) as u32];
        let sampled = self.decimate_band(view, px);

        let mut run: Vec<[f64; 3]> = Vec::new();
        for triple in sampled {
            if triple.iter().all(|v| v.is_finite()) {
                run.push(triple);
            } else if !run.is_empty() {
                self.emit_segment(&run, transform, shapes);
                run.clear();
            }
        }
        if !run.is_empty() {
            self.emit_segment(&run, transform, shapes);
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.fill_color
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
            .map_or(PlotBounds::NOTHING, |[x0, x1, y0, y1]| {
                PlotBounds::from_min_max([x0, y0], [x1, y1])
            })
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}
