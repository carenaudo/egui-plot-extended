/// Exact cache key combining data generation, view bounds, and viewport pixel dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewKey {
    /// Monotonic generation of the underlying data buffer.
    pub generation: u64,
    /// Bit-exact view bounds `[xmin, xmax, ymin, ymax]`.
    pub bounds: [u64; 4],
    /// Viewport pixel dimensions `[width, height]`.
    pub px: [u32; 2],
}

impl ViewKey {
    /// Builds a [`ViewKey`] from `generation`, `[xmin, xmax, ymin, ymax]`, and `[width, height]`.
    #[inline]
    #[must_use]
    pub const fn new(generation: u64, view: [f64; 4], px: [u32; 2]) -> Self {
        Self {
            generation,
            bounds: [
                canonical_f64_bits(view[0]),
                canonical_f64_bits(view[1]),
                canonical_f64_bits(view[2]),
                canonical_f64_bits(view[3]),
            ],
            px,
        }
    }
}

const fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Single-slot view-keyed cache that eliminates per-frame recomputation on idle or unchanged frames.
#[derive(Clone, Debug)]
pub struct PlotCache<T> {
    entry: Option<(ViewKey, T)>,
    hits: u64,
    misses: u64,
}

impl<T> Default for PlotCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> PlotCache<T> {
    /// Creates an empty [`PlotCache`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entry: None,
            hits: 0,
            misses: 0,
        }
    }

    /// Returns the cached value when `key` matches, or computes and stores a new value via `compute`.
    pub fn get_or_compute(&mut self, key: ViewKey, compute: impl FnOnce() -> T) -> &T {
        let hit = self.entry.as_ref().is_some_and(|(k, _)| *k == key);
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
            self.entry = Some((key, compute()));
        }
        &self.entry.as_ref().expect("cache entry populated").1
    }

    /// Clears the cached entry while preserving hit/miss statistics.
    pub fn invalidate(&mut self) {
        self.entry = None;
    }

    /// Total number of cache hits observed.
    #[inline]
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Total number of cache misses observed.
    #[inline]
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }
}
