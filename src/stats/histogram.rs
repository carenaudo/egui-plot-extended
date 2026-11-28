use crate::stats::summary::quantile_sorted;

/// Automatic or explicit binning rule for [`compute_histogram`].
#[derive(Clone, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum BinRule {
    /// Freedman-Diaconis with Scott/Sturges fallback when `IQR == 0` (default).
    #[default]
    Auto,
    /// Freedman-Diaconis rule (`2 * IQR * n^(-1/3)`).
    FreedmanDiaconis,
    /// Scott's normal reference rule (`3.49 * std * n^(-1/3)`).
    Scott,
    /// Sturges' rule (`ceil(log2(n)) + 1`).
    Sturges,
    /// Rice rule (`ceil(2 * n^(1/3))`).
    Rice,
    /// Square-root rule (`ceil(sqrt(n))`).
    Sqrt,
    /// Fixed number of uniform-width bins.
    FixedCount(usize),
    /// Fixed uniform bin width.
    FixedWidth(f64),
    /// User-supplied strictly increasing bin edges (`edges.len() >= 2`).
    ExplicitEdges(Vec<f64>),
}

/// Normalization applied to 1D histogram bin counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum HistNorm {
    /// Raw observation counts (or summed weights) per bin.
    #[default]
    Count,
    /// Proportions summing to `1.0`.
    Probability,
    /// Probability density (`count / (total * bin_width)`), integrating to `1.0`.
    Density,
    /// Percentages summing to `100.0`.
    Percent,
}

/// Computed 1D histogram edges and heights.
#[derive(Clone, Debug, PartialEq)]
pub struct HistogramResult {
    /// Monotonically increasing bin edges (`len == heights.len() + 1`).
    pub edges: Vec<f64>,
    /// Normalized heights per bin.
    pub heights: Vec<f64>,
    /// Raw weighted counts per bin before normalization.
    pub raw_counts: Vec<f64>,
    /// Sum of finite weights (or finite observation count).
    pub total_weight: f64,
}

/// Computes a 1D histogram from `values` and optional `weights`.
#[must_use]
pub fn compute_histogram(
    values: &[f64],
    weights: Option<&[f64]>,
    rule: &BinRule,
    norm: HistNorm,
    cumulative: bool,
    log_bins: bool,
    max_bins: usize,
) -> HistogramResult {
    let cap = max_bins.max(1);
    let mut samples: Vec<(f64, f64)> = Vec::new();
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() || (log_bins && v <= 0.0) {
            continue;
        }
        let w = weights
            .and_then(|ws| ws.get(i).copied())
            .filter(|w| w.is_finite() && *w >= 0.0)
            .unwrap_or(1.0);
        samples.push((v, w));
    }

    if samples.is_empty() {
        return HistogramResult {
            edges: Vec::new(),
            heights: Vec::new(),
            raw_counts: Vec::new(),
            total_weight: 0.0,
        };
    }

    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let sorted_vals: Vec<f64> = samples.iter().map(|s| s.0).collect();
    let edges = build_edges(&sorted_vals, rule, log_bins, cap);
    if edges.len() < 2 {
        return HistogramResult {
            edges: Vec::new(),
            heights: Vec::new(),
            raw_counts: Vec::new(),
            total_weight: 0.0,
        };
    }

    let nb = edges.len() - 1;
    let mut raw_counts = vec![0.0_f64; nb];
    let mut total_weight = 0.0_f64;
    for &(v, w) in &samples {
        if v < edges[0] || v > edges[nb] {
            continue;
        }
        let bin = if (v - edges[nb]).abs() <= 1e-15 * edges[nb].abs().max(1.0) {
            nb - 1
        } else {
            edges.partition_point(|&e| e <= v).saturating_sub(1).min(nb - 1)
        };
        raw_counts[bin] += w;
        total_weight += w;
    }

    let mut heights = vec![0.0_f64; nb];
    if total_weight > 0.0 {
        for i in 0..nb {
            let width = (edges[i + 1] - edges[i]).max(1e-15);
            heights[i] = match norm {
                HistNorm::Count => raw_counts[i],
                HistNorm::Probability => raw_counts[i] / total_weight,
                HistNorm::Density => raw_counts[i] / (total_weight * width),
                HistNorm::Percent => 100.0 * raw_counts[i] / total_weight,
            };
        }
    }

    if cumulative {
        let mut acc = 0.0;
        for i in 0..nb {
            let width = edges[i + 1] - edges[i];
            if matches!(norm, HistNorm::Density) {
                acc += heights[i] * width;
            } else {
                acc += heights[i];
            }
            heights[i] = acc;
        }
    }

    HistogramResult {
        edges,
        heights,
        raw_counts,
        total_weight,
    }
}

fn build_edges(sorted: &[f64], rule: &BinRule, log_bins: bool, cap: usize) -> Vec<f64> {
    if let BinRule::ExplicitEdges(edges) = rule {
        let valid = edges.len() >= 2
            && edges.windows(2).all(|w| w[0].is_finite() && w[1].is_finite() && w[0] < w[1]);
        return if valid { edges.clone() } else { Vec::new() };
    }

    let min = sorted[0];
    let max = sorted[sorted.len() - 1];
    let (lo, hi) = if log_bins {
        (min.log10(), max.log10())
    } else {
        (min, max)
    };
    let (lo, hi) = if (hi - lo).abs() <= 1e-15 {
        (lo - 0.5, hi + 0.5)
    } else {
        (lo, hi)
    };

    let n = sorted.len() as f64;
    let span = hi - lo;
    let count = match *rule {
        BinRule::FixedCount(k) => k.clamp(1, cap),
        BinRule::FixedWidth(w) => {
            if w.is_finite() && w > 0.0 {
                (span / w).ceil().clamp(1.0, cap as f64) as usize
            } else {
                10
            }
        }
        BinRule::Sturges => (n.log2().ceil() + 1.0).clamp(1.0, cap as f64) as usize,
        BinRule::Rice => (2.0 * n.cbrt()).ceil().clamp(1.0, cap as f64) as usize,
        BinRule::Sqrt => n.sqrt().ceil().clamp(1.0, cap as f64) as usize,
        BinRule::Scott => scott_bins(sorted, lo, hi, log_bins, cap),
        BinRule::FreedmanDiaconis | BinRule::Auto => {
            let q1 = quantile_sorted(sorted, 0.25);
            let q3 = quantile_sorted(sorted, 0.75);
            let iqr = if log_bins {
                q3.log10() - q1.log10()
            } else {
                q3 - q1
            };
            if iqr > 0.0 {
                let bw = 2.0 * iqr * n.powf(-1.0 / 3.0);
                (span / bw).ceil().clamp(1.0, cap as f64) as usize
            } else if matches!(rule, BinRule::Auto) {
                scott_bins(sorted, lo, hi, log_bins, cap).max((n.log2().ceil() + 1.0) as usize)
            } else {
                (n.log2().ceil() + 1.0).clamp(1.0, cap as f64) as usize
            }
        }
        BinRule::ExplicitEdges(_) => unreachable!(),
    }
    .clamp(1, cap);

    (0..=count)
        .map(|i| {
            let t = i as f64 / count as f64;
            let coord = lo + t * span;
            if log_bins { 10.0_f64.powf(coord) } else { coord }
        })
        .collect()
}

fn scott_bins(sorted: &[f64], lo: f64, hi: f64, log_bins: bool, cap: usize) -> usize {
    let n = sorted.len() as f64;
    let mean = sorted
        .iter()
        .map(|&v| if log_bins { v.log10() } else { v })
        .sum::<f64>()
        / n;
    let var = sorted
        .iter()
        .map(|&v| {
            let u = if log_bins { v.log10() } else { v };
            (u - mean).powi(2)
        })
        .sum::<f64>()
        / n.max(1.0);
    let sd = var.sqrt();
    if sd > 0.0 {
        let bw = 3.49 * sd * n.powf(-1.0 / 3.0);
        ((hi - lo) / bw).ceil().clamp(1.0, cap as f64) as usize
    } else {
        (n.log2().ceil() + 1.0).clamp(1.0, cap as f64) as usize
    }
}

/// Reduction statistic for 2D histograms and hexbin plots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum BinStat {
    /// Count of points per bin (default).
    #[default]
    Count,
    /// Sum of `c` values per bin.
    Sum,
    /// Mean of `c` values per bin.
    Mean,
    /// Median of `c` values per bin.
    Median,
}

/// Computed 2D histogram matrix (`ny` rows by `nx` columns, row 0 = bottom `y_edges[0]..y_edges[1]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Hist2DResult {
    /// X bin edges (`nx + 1`).
    pub x_edges: Vec<f64>,
    /// Y bin edges (`ny + 1`).
    pub y_edges: Vec<f64>,
    /// Aggregated values (`ny * nx`, `f64::NAN` for empty bins when reducing `c`).
    pub values: Vec<f64>,
    /// Raw observation counts per cell (`ny * nx`).
    pub counts: Vec<u32>,
    /// Number of X bins.
    pub nx: usize,
    /// Number of Y bins.
    pub ny: usize,
}

/// Computes a 2D rectangular histogram (`ny * nx`) from `(x, y)` and optional value column `c`.
#[must_use]
pub fn compute_hist2d(
    x: &[f64],
    y: &[f64],
    c: Option<&[f64]>,
    bins: (usize, usize),
    stat: BinStat,
) -> Hist2DResult {
    let nx = bins.0.clamp(1, 2048);
    let ny = bins.1.clamp(1, 2048);
    let n = x.len().min(y.len());

    let (mut xmin, mut xmax, mut ymin, mut ymax) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        if x[i].is_finite() && y[i].is_finite() {
            xmin = xmin.min(x[i]);
            xmax = xmax.max(x[i]);
            ymin = ymin.min(y[i]);
            ymax = ymax.max(y[i]);
        }
    }
    if !xmin.is_finite() {
        return Hist2DResult {
            x_edges: Vec::new(),
            y_edges: Vec::new(),
            values: Vec::new(),
            counts: Vec::new(),
            nx: 0,
            ny: 0,
        };
    }
    if xmax <= xmin {
        xmin -= 0.5;
        xmax += 0.5;
    }
    if ymax <= ymin {
        ymin -= 0.5;
        ymax += 0.5;
    }

    let x_edges: Vec<f64> = (0..=nx)
        .map(|i| xmin + (xmax - xmin) * (i as f64 / nx as f64))
        .collect();
    let y_edges: Vec<f64> = (0..=ny)
        .map(|i| ymin + (ymax - ymin) * (i as f64 / ny as f64))
        .collect();

    let mut counts = vec![0_u32; nx * ny];
    let mut sums = vec![0.0_f64; nx * ny];
    let mut buckets: Vec<Vec<f64>> = if matches!(stat, BinStat::Median) {
        vec![Vec::new(); nx * ny]
    } else {
        Vec::new()
    };

    let inv_dx = nx as f64 / (xmax - xmin);
    let inv_dy = ny as f64 / (ymax - ymin);
    for i in 0..n {
        if !x[i].is_finite() || !y[i].is_finite() {
            continue;
        }
        let cx = (((x[i] - xmin) * inv_dx) as usize).min(nx - 1);
        let cy = (((y[i] - ymin) * inv_dy) as usize).min(ny - 1);
        let idx = cy * nx + cx;
        counts[idx] = counts[idx].saturating_add(1);
        if let Some(cs) = c
            && let Some(&cv) = cs.get(i)
            && cv.is_finite()
        {
            if matches!(stat, BinStat::Median) {
                buckets[idx].push(cv);
            } else {
                sums[idx] += cv;
            }
        }
    }

    let mut values = vec![f64::NAN; nx * ny];
    for idx in 0..(nx * ny) {
        let cnt = counts[idx];
        match stat {
            BinStat::Count => values[idx] = cnt as f64,
            BinStat::Sum if cnt > 0 => values[idx] = sums[idx],
            BinStat::Mean if cnt > 0 => values[idx] = sums[idx] / cnt as f64,
            BinStat::Median if !buckets[idx].is_empty() => {
                buckets[idx].sort_by(f64::total_cmp);
                values[idx] = quantile_sorted(&buckets[idx], 0.5);
            }
            _ => {}
        }
    }

    Hist2DResult {
        x_edges,
        y_edges,
        values,
        counts,
        nx,
        ny,
    }
}

/// Single populated hexagon cell in a [`HexbinResult`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HexBinCell {
    /// Center X coordinate in data space.
    pub cx: f64,
    /// Center Y coordinate in data space.
    pub cy: f64,
    /// Aggregated bin value.
    pub value: f64,
    /// Number of observations in this hexagon.
    pub count: u32,
}

/// Result of hexagonal 2D binning.
#[derive(Clone, Debug, PartialEq)]
pub struct HexbinResult {
    /// Populated hexagons meeting `min_cnt`.
    pub cells: Vec<HexBinCell>,
    /// Hexagon horizontal half-width (point-to-center radius in X).
    pub rx: f64,
    /// Hexagon vertical half-height (point-to-center radius in Y).
    pub ry: f64,
    /// Total `[xmin, xmax, ymin, ymax]` covered by all hexagon vertices.
    pub bounds: Option<[f64; 4]>,
}

/// Computes hexagonal binning (Matplotlib-style dual-lattice nearest-center assignment).
#[must_use]
pub fn compute_hexbin(
    x: &[f64],
    y: &[f64],
    c: Option<&[f64]>,
    grid_size: (usize, usize),
    stat: BinStat,
    min_cnt: u32,
) -> HexbinResult {
    let nx = grid_size.0.clamp(2, 512);
    let ny = grid_size.1.clamp(2, 512);
    let n = x.len().min(y.len());

    let (mut xmin, mut xmax, mut ymin, mut ymax) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        if x[i].is_finite() && y[i].is_finite() {
            xmin = xmin.min(x[i]);
            xmax = xmax.max(x[i]);
            ymin = ymin.min(y[i]);
            ymax = ymax.max(y[i]);
        }
    }
    if !xmin.is_finite() {
        return HexbinResult {
            cells: Vec::new(),
            rx: 0.0,
            ry: 0.0,
            bounds: None,
        };
    }
    if xmax <= xmin {
        xmin -= 0.5;
        xmax += 0.5;
    }
    if ymax <= ymin {
        ymin -= 0.5;
        ymax += 0.5;
    }

    let sx = (xmax - xmin) / nx as f64;
    let sy = (ymax - ymin) / ny as f64;
    let rx = sx / 3_f64.sqrt();
    let ry = sy / 1.5;

    let nx1 = nx + 1;
    let ny1 = ny + 1;
    let n_even = nx1 * ny1;
    let total_slots = 2 * n_even;
    let mut counts = vec![0_u32; total_slots];
    let mut sums = vec![0.0_f64; total_slots];
    let mut medians: Vec<Vec<f64>> = if matches!(stat, BinStat::Median) {
        vec![Vec::new(); total_slots]
    } else {
        Vec::new()
    };

    for i in 0..n {
        if !x[i].is_finite() || !y[i].is_finite() {
            continue;
        }
        let fx = (x[i] - xmin) / sx;
        let fy = (y[i] - ymin) / sy;

        let ix1 = (fx.round() as isize).clamp(0, nx as isize) as usize;
        let iy1 = (fy.round() as isize).clamp(0, ny as isize) as usize;
        let d1 = (fx - ix1 as f64).powi(2) + 3.0 * (fy - iy1 as f64).powi(2);

        let ix2 = ((fx - 0.5).round() as isize).clamp(0, nx as isize) as usize;
        let iy2 = ((fy - 0.5).round() as isize).clamp(0, ny as isize) as usize;
        let d2 = (fx - (ix2 as f64 + 0.5)).powi(2) + 3.0 * (fy - (iy2 as f64 + 0.5)).powi(2);

        let slot = if d1 <= d2 {
            iy1 * nx1 + ix1
        } else {
            n_even + iy2 * nx1 + ix2
        };
        counts[slot] = counts[slot].saturating_add(1);
        if let Some(cs) = c
            && let Some(&cv) = cs.get(i)
            && cv.is_finite()
        {
            if matches!(stat, BinStat::Median) {
                medians[slot].push(cv);
            } else {
                sums[slot] += cv;
            }
        }
    }

    let mut cells = Vec::new();
    let mut b = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
    let min_cnt = min_cnt.max(1);

    for slot in 0..total_slots {
        let cnt = counts[slot];
        if cnt < min_cnt {
            continue;
        }
        let (cx, cy) = if slot < n_even {
            let ix = slot % nx1;
            let iy = slot / nx1;
            (xmin + ix as f64 * sx, ymin + iy as f64 * sy)
        } else {
            let s = slot - n_even;
            let ix = s % nx1;
            let iy = s / nx1;
            (xmin + (ix as f64 + 0.5) * sx, ymin + (iy as f64 + 0.5) * sy)
        };
        let value = match stat {
            BinStat::Count => cnt as f64,
            BinStat::Sum => sums[slot],
            BinStat::Mean => sums[slot] / cnt as f64,
            BinStat::Median => {
                if medians[slot].is_empty() {
                    cnt as f64
                } else {
                    medians[slot].sort_by(f64::total_cmp);
                    quantile_sorted(&medians[slot], 0.5)
                }
            }
        };
        b = [
            b[0].min(cx - rx),
            b[1].max(cx + rx),
            b[2].min(cy - ry),
            b[3].max(cy + ry),
        ];
        cells.push(HexBinCell {
            cx,
            cy,
            value,
            count: cnt,
        });
    }

    HexbinResult {
        cells,
        rx,
        ry,
        bounds: b[0].is_finite().then_some(b),
    }
}
