use std::cmp::Ordering;

use crate::data::series::compute_finite_bounds;

/// Series with at most this many points bypass decimation and draw directly.
pub const DIRECT_POINTS: usize = 20_000;

/// Single OHLC (Open-High-Low-Close) bar used for financial LOD aggregation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct OhlcBar {
    /// X position (timestamp or bar index).
    pub x: f64,
    /// Opening price.
    pub open: f64,
    /// Highest price in the interval.
    pub high: f64,
    /// Lowest price in the interval.
    pub low: f64,
    /// Closing price.
    pub close: f64,
}

/// M4 decimation over `range`, bucketed by X position (`by_x == true`) or index:
/// keeps the first, lowest, highest, and last point of each bucket in data order.
fn m4(
    x: &[f64],
    y: &[f64],
    range: std::ops::Range<usize>,
    buckets: usize,
    by_x: bool,
    out: &mut Vec<[f64; 2]>,
) {
    let (lo, hi) = (range.start, range.end);
    if hi <= lo {
        return;
    }
    let buckets = buckets.max(1);
    if hi - lo <= 4 * buckets {
        out.extend((lo..hi).map(|i| [x[i], y[i]]));
        return;
    }
    let (x0, x1) = (x[lo], x[hi - 1]);
    let bucket_of = |i: usize| -> usize {
        if by_x && x1 > x0 {
            (((x[i] - x0) / (x1 - x0)) * buckets as f64)
                .clamp(0.0, (buckets - 1) as f64) as usize
        } else {
            (i - lo) * buckets / (hi - lo)
        }
    };
    let mut i = lo;
    while i < hi {
        let b = bucket_of(i);
        let start = i;
        let (mut imin, mut imax) = (i, i);
        let mut non_finite = None;
        while i < hi && bucket_of(i) == b {
            if !x[i].is_finite() || !y[i].is_finite() {
                if non_finite.is_none() {
                    non_finite = Some(i);
                }
            } else {
                if y[i] < y[imin] || !y[imin].is_finite() {
                    imin = i;
                }
                if y[i] > y[imax] || !y[imax].is_finite() {
                    imax = i;
                }
            }
            i += 1;
        }
        let last = i - 1;
        let mut idx = [start, imin, imax, last];
        idx.sort_unstable();
        let mut prev = usize::MAX;
        for k in idx {
            if k != prev {
                out.push([x[k], y[k]]);
                prev = k;
            }
        }
        // Preserve a gap marker if a bucket mixed finite extremes with a NaN/Inf break.
        if let Some(gap) = non_finite
            && !idx.contains(&gap)
        {
            out.push([x[gap], y[gap]]);
        }
    }
}

/// Decimates a polyline for an X view `[x_min, x_max]` drawn `px_width` pixels wide.
///
/// Inside `[x_min, x_max]`, up to 4 points per pixel column (M4) are retained so spikes and
/// troughs are never lost; outside the view, coarse samples keep auto-fit bounds intact.
#[must_use]
pub fn decimate_line(
    x: &[f64],
    y: &[f64],
    sorted: bool,
    x_min: f64,
    x_max: f64,
    px_width: usize,
) -> Vec<[f64; 2]> {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    if n <= DIRECT_POINTS {
        return x.iter().zip(y).map(|(&a, &b)| [a, b]).collect();
    }
    let px = px_width.clamp(64, 8192);
    let mut out = Vec::with_capacity(4 * px + 64);
    if !sorted || x_min.partial_cmp(&x_max) != Some(Ordering::Less) {
        m4(x, y, 0..n, px, false, &mut out);
        return out;
    }
    let i0 = x.partition_point(|&v| v < x_min).saturating_sub(1);
    let i1 = (x.partition_point(|&v| v <= x_max) + 1).min(n);
    let coarse = (px / 8).max(16);
    m4(x, y, 0..i0, coarse, true, &mut out);
    m4(x, y, i0..i1, px, true, &mut out);
    m4(x, y, i1..n, coarse, true, &mut out);
    out
}

/// Decimates a post-step (staircase) series while preserving vertical jumps.
///
/// Each bucket emits `[x_entry, y_entry]`, optional vertical envelope `[x_mid, y_min]` /
/// `[x_mid, y_max]` when `y_min..y_max` extends beyond the endpoints, and `[x_exit, y_exit]`,
/// avoiding the slanted artifacts of naive M4 on step functions.
#[must_use]
pub fn decimate_step(
    x: &[f64],
    y: &[f64],
    sorted: bool,
    x_min: f64,
    x_max: f64,
    px_width: usize,
) -> Vec<[f64; 2]> {
    let n = x.len().min(y.len());
    if n == 0 {
        return Vec::new();
    }
    if n <= DIRECT_POINTS {
        return expand_post_step(&x[..n], &y[..n]);
    }
    let px = px_width.clamp(64, 8192);
    if !sorted || x_min.partial_cmp(&x_max) != Some(Ordering::Less) {
        return decimate_step_range(&x[..n], &y[..n], 0..n, px, false);
    }
    let i0 = x[..n].partition_point(|&v| v < x_min).saturating_sub(1);
    let i1 = (x[..n].partition_point(|&v| v <= x_max) + 1).min(n);
    let coarse = (px / 8).max(16);
    let mut out = Vec::with_capacity(6 * px + 64);
    out.extend(decimate_step_range(&x[..n], &y[..n], 0..i0, coarse, true));
    out.extend(decimate_step_range(&x[..n], &y[..n], i0..i1, px, true));
    out.extend(decimate_step_range(&x[..n], &y[..n], i1..n, coarse, true));
    out
}

fn expand_post_step(x: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(x.len().saturating_mul(2));
    for i in 0..x.len() {
        if i > 0 && x[i].is_finite() && y[i - 1].is_finite() {
            out.push([x[i], y[i - 1]]);
        }
        out.push([x[i], y[i]]);
    }
    out
}

fn decimate_step_range(
    x: &[f64],
    y: &[f64],
    range: std::ops::Range<usize>,
    buckets: usize,
    by_x: bool,
) -> Vec<[f64; 2]> {
    let (lo, hi) = (range.start, range.end);
    if hi <= lo {
        return Vec::new();
    }
    let buckets = buckets.max(1);
    if hi - lo <= buckets {
        return expand_post_step(&x[lo..hi], &y[lo..hi]);
    }
    let (x0, x1) = (x[lo], x[hi - 1]);
    let bucket_of = |i: usize| -> usize {
        if by_x && x1 > x0 {
            (((x[i] - x0) / (x1 - x0)) * buckets as f64)
                .clamp(0.0, (buckets - 1) as f64) as usize
        } else {
            (i - lo) * buckets / (hi - lo)
        }
    };

    let mut out = Vec::with_capacity(buckets * 4);
    let mut i = lo;
    let mut prev_y: Option<f64> = None;
    while i < hi {
        let b = bucket_of(i);
        let start = i;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        let mut had_nan = false;
        while i < hi && bucket_of(i) == b {
            if x[i].is_finite() && y[i].is_finite() {
                ymin = ymin.min(y[i]);
                ymax = ymax.max(y[i]);
            } else {
                had_nan = true;
            }
            i += 1;
        }
        let last = i - 1;
        if had_nan && !ymin.is_finite() {
            out.push([x[start], f64::NAN]);
            prev_y = None;
            continue;
        }
        if let Some(py) = prev_y
            && py.is_finite()
        {
            out.push([x[start], py]);
        }
        out.push([x[start], y[start]]);
        if ymin.is_finite() && ymax.is_finite() && (ymin < y[start].min(y[last]) || ymax > y[start].max(y[last])) {
            let xmid = 0.5 * (x[start] + x[last]);
            out.push([xmid, ymin]);
            out.push([xmid, ymax]);
        }
        if last != start {
            out.push([x[last], y[last]]);
        }
        prev_y = y[last].is_finite().then_some(y[last]);
    }
    out
}

/// Decimates OHLC bars over `[x_min, x_max]` into at most `max_bars` merged bars while
/// preserving financial semantics (`open = first`, `high = max`, `low = min`, `close = last`).
#[must_use]
pub fn decimate_ohlc(bars: &[OhlcBar], x_min: f64, x_max: f64, max_bars: usize) -> Vec<OhlcBar> {
    if bars.is_empty() || max_bars == 0 {
        return Vec::new();
    }
    let (lo, hi) = if x_min < x_max {
        let i0 = bars.partition_point(|b| b.x < x_min).saturating_sub(1);
        let i1 = (bars.partition_point(|b| b.x <= x_max) + 1).min(bars.len());
        (i0, i1)
    } else {
        (0, bars.len())
    };
    let slice = &bars[lo..hi];
    if slice.len() <= max_bars {
        return slice.to_vec();
    }
    let chunk = slice.len().div_ceil(max_bars);
    let mut out = Vec::with_capacity(max_bars);
    for group in slice.chunks(chunk) {
        let first = group[0];
        let last = group[group.len() - 1];
        let mut high = first.high;
        let mut low = first.low;
        for b in group {
            if b.high.is_finite() {
                high = high.max(b.high);
            }
            if b.low.is_finite() {
                low = low.min(b.low);
            }
        }
        out.push(OhlcBar {
            x: 0.5 * (first.x + last.x),
            open: first.open,
            high,
            low,
            close: last.close,
        });
    }
    out
}

/// Decimates a scatter cloud to at most one point per occupied screen pixel cell inside
/// `view = [xmin, xmax, ymin, ymax]`, plus the global extreme points so auto-fit remains accurate.
#[must_use]
pub fn decimate_scatter(
    x: &[f64],
    y: &[f64],
    bounds: Option<[f64; 4]>,
    view: [f64; 4],
    px: [u32; 2],
) -> Vec<[f64; 2]> {
    let n = x.len().min(y.len());
    if n <= DIRECT_POINTS {
        return (0..n).map(|i| [x[i], y[i]]).collect();
    }
    let w = px[0].clamp(16, 8192) as usize;
    let h = px[1].clamp(16, 8192) as usize;
    let [x0, x1, y0, y1] = view;
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    if x1 > x0 && y1 > y0 {
        for i in 0..n {
            let (xv, yv) = (x[i], y[i]);
            if !(xv >= x0 && xv <= x1 && yv >= y0 && yv <= y1) {
                continue;
            }
            let cx = (((xv - x0) / (x1 - x0)) * (w - 1) as f64) as usize;
            let cy = (((yv - y0) / (y1 - y0)) * (h - 1) as f64) as usize;
            let cell = cy * w + cx;
            if !seen[cell] {
                seen[cell] = true;
                out.push([xv, yv]);
            }
        }
    }
    let resolved_bounds = bounds.or_else(|| compute_finite_bounds(&x[..n], &y[..n]));
    if let Some([bx0, bx1, by0, by1]) = resolved_bounds {
        out.extend([[bx0, by0], [bx1, by1]]);
    }
    out
}
