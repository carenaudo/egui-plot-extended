use std::sync::Arc;

/// Retained, immutable-shareable 2D columnar `(x, y)` buffer with precomputed metadata.
///
/// Storing coordinates in `Arc<[f64]>` avoids per-frame `Vec<PlotPoint>` allocations and
/// lets multiple plots or cached LOD passes share the underlying array with zero copies.
#[derive(Clone, Debug)]
pub struct SeriesBuffer {
    x: Arc<[f64]>,
    y: Arc<[f64]>,
    generation: u64,
    sorted_x: bool,
    bounds: Option<[f64; 4]>,
}

impl SeriesBuffer {
    /// Creates a new buffer from owned `Vec<f64>` slices.
    ///
    /// If `x` and `y` have different lengths, operations clamp to `x.len().min(y.len())`.
    #[must_use]
    pub fn from_vecs(x: Vec<f64>, y: Vec<f64>) -> Self {
        Self::from_arcs(Arc::from(x), Arc::from(y))
    }

    /// Creates a new buffer from shared `Arc<[f64]>` slices.
    #[must_use]
    pub fn from_arcs(x: Arc<[f64]>, y: Arc<[f64]>) -> Self {
        let len = x.len().min(y.len());
        let sorted_x = is_non_decreasing(&x[..len]);
        let bounds = compute_finite_bounds(&x[..len], &y[..len]);
        Self {
            x,
            y,
            generation: super::next_generation(),
            sorted_x,
            bounds,
        }
    }

    /// Replaces the buffer's data and increments [`Self::generation`] so downstream caches invalidate.
    pub fn update(&mut self, x: Arc<[f64]>, y: Arc<[f64]>) {
        let len = x.len().min(y.len());
        self.sorted_x = is_non_decreasing(&x[..len]);
        self.bounds = compute_finite_bounds(&x[..len], &y[..len]);
        self.x = x;
        self.y = y;
        self.generation = super::next_generation();
    }

    /// Number of paired `(x, y)` points (`x.len().min(y.len())`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.x.len().min(self.y.len())
    }

    /// Returns `true` if the buffer has no paired points.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// X coordinates slice (clamped to [`Self::len`]).
    #[inline]
    #[must_use]
    pub fn x(&self) -> &[f64] {
        &self.x[..self.len()]
    }

    /// Y coordinates slice (clamped to [`Self::len`]).
    #[inline]
    #[must_use]
    pub fn y(&self) -> &[f64] {
        &self.y[..self.len()]
    }

    /// Shared handle to the underlying X slice.
    #[inline]
    #[must_use]
    pub fn x_arc(&self) -> &Arc<[f64]> {
        &self.x
    }

    /// Shared handle to the underlying Y slice.
    #[inline]
    #[must_use]
    pub fn y_arc(&self) -> &Arc<[f64]> {
        &self.y
    }

    /// Monotonic data generation counter, bumped on every [`Self::update`].
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether `x` is non-decreasing (`x[i] <= x[i + 1]` for all pairs, false if any `NaN`).
    #[inline]
    #[must_use]
    pub const fn is_sorted_x(&self) -> bool {
        self.sorted_x
    }

    /// Finite data bounds `[xmin, xmax, ymin, ymax]`, or `None` if no point is finite.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> Option<[f64; 4]> {
        self.bounds
    }
}

fn is_non_decreasing(xs: &[f64]) -> bool {
    xs.windows(2).all(|w| w[0].is_finite() && w[1].is_finite() && w[0] <= w[1])
}

/// Computes `[xmin, xmax, ymin, ymax]` over pairs where both `x` and `y` are finite.
#[must_use]
pub fn compute_finite_bounds(x: &[f64], y: &[f64]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
    for (&xv, &yv) in x.iter().zip(y) {
        if xv.is_finite() && yv.is_finite() {
            b = [b[0].min(xv), b[1].max(xv), b[2].min(yv), b[3].max(yv)];
        }
    }
    b[0].is_finite().then_some(b)
}
