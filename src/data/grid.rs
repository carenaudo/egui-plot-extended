use std::sync::Arc;

/// Retained, immutable-shareable 2D row-major matrix buffer for heatmaps and grids.
///
/// Values are stored in row-major order (`row * cols + col`). Invalid dimensions
/// (`cols == 0`, empty data, or length not divisible by `cols`) yield an empty buffer.
#[derive(Clone, Debug)]
pub struct GridBuffer {
    values: Arc<[f64]>,
    rows: usize,
    cols: usize,
    generation: u64,
    min_max: Option<(f64, f64)>,
}

impl GridBuffer {
    /// Creates a [`GridBuffer`] from an owned `Vec<f64>` and column count `cols`.
    #[must_use]
    pub fn from_vec(values: Vec<f64>, cols: usize) -> Self {
        Self::from_arc(Arc::from(values), cols)
    }

    /// Creates a [`GridBuffer`] from a shared `Arc<[f64]>` and column count `cols`.
    #[must_use]
    pub fn from_arc(values: Arc<[f64]>, cols: usize) -> Self {
        if cols == 0 || values.is_empty() || !values.len().is_multiple_of(cols) {
            return Self {
                values: Arc::from([]),
                rows: 0,
                cols: 0,
                generation: super::next_generation(),
                min_max: None,
            };
        }
        let rows = values.len() / cols;
        let min_max = finite_min_max(&values);
        Self {
            values,
            rows,
            cols,
            generation: super::next_generation(),
            min_max,
        }
    }

    /// Replaces the grid values and bumps [`Self::generation`] to invalidate cached textures.
    pub fn update(&mut self, values: Arc<[f64]>, cols: usize) {
        if cols == 0 || values.is_empty() || !values.len().is_multiple_of(cols) {
            self.values = Arc::from([]);
            self.rows = 0;
            self.cols = 0;
            self.min_max = None;
        } else {
            self.rows = values.len() / cols;
            self.cols = cols;
            self.min_max = finite_min_max(&values);
            self.values = values;
        }
        self.generation = super::next_generation();
    }

    /// Number of rows in the matrix.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns in the matrix.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Total cell count (`rows * cols`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Returns `true` when the matrix has zero cells.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Underlying row-major cell slice.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Shared handle to the underlying row-major cell slice.
    #[inline]
    #[must_use]
    pub fn values_arc(&self) -> &Arc<[f64]> {
        &self.values
    }

    /// Returns the cell value at `(row, col)` if in bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        if row < self.rows && col < self.cols {
            Some(self.values[row * self.cols + col])
        } else {
            None
        }
    }

    /// Monotonic generation counter, bumped on every [`Self::update`].
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Finite `(min, max)` across all cells, or `None` if no cell is finite.
    #[inline]
    #[must_use]
    pub const fn min_max(&self) -> Option<(f64, f64)> {
        self.min_max
    }
}

fn finite_min_max(values: &[f64]) -> Option<(f64, f64)> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            min = min.min(v);
            max = max.max(v);
        }
    }
    min.is_finite().then_some((min, max))
}
