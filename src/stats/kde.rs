use std::f64::consts::PI;

use crate::stats::fft::convolve_real_fft;
use crate::stats::summary::quantile_sorted;

/// Smoothing kernel for [`compute_kde_1d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum KdeKernel {
    /// Smooth Gaussian kernel (default).
    #[default]
    Gaussian,
    /// Compact Epanechnikov parabolic kernel.
    Epanechnikov,
    /// Compact triangular kernel.
    Triangular,
    /// Compact uniform boxcar kernel.
    Tophat,
}

impl KdeKernel {
    fn support_radius(self) -> f64 {
        match self {
            Self::Gaussian => 4.0,
            Self::Epanechnikov | Self::Triangular | Self::Tophat => 1.0,
        }
    }

    fn eval(self, u: f64) -> f64 {
        match self {
            Self::Gaussian => (-0.5 * u * u).exp() / (2.0 * PI).sqrt(),
            Self::Epanechnikov => {
                if u.abs() <= 1.0 {
                    0.75 * (1.0 - u * u)
                } else {
                    0.0
                }
            }
            Self::Triangular => {
                let a = u.abs();
                if a <= 1.0 { 1.0 - a } else { 0.0 }
            }
            Self::Tophat => {
                if u.abs() <= 1.0 {
                    0.5
                } else {
                    0.0
                }
            }
        }
    }
}

/// Bandwidth selection rule for KDE.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum BandwidthRule {
    /// Silverman's rule of thumb (`0.9 * min(std, IQR / 1.34) * n^(-1/5)`, default).
    #[default]
    Silverman,
    /// Scott's rule (`1.06 * std * n^(-1/5)`).
    Scott,
    /// Explicit positive bandwidth `h`.
    Manual(f64),
}

/// Evaluated 1D KDE curve.
#[derive(Clone, Debug, PartialEq)]
pub struct Kde1DResult {
    /// Evaluation grid X coordinates.
    pub x: Vec<f64>,
    /// Estimated density (or cumulative distribution if `cumulative == true`).
    pub density: Vec<f64>,
    /// Effective smoothing bandwidth `h`.
    pub bandwidth: f64,
}

/// Computes a 1D kernel density estimate using linear binning + FFT convolution (`O(N + M log M)`
/// for large datasets) or direct evaluation for small samples.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compute_kde_1d(
    values: &[f64],
    weights: Option<&[f64]>,
    kernel: KdeKernel,
    bw_rule: BandwidthRule,
    bw_adjust: f64,
    cut: f64,
    clip: Option<(f64, f64)>,
    cumulative: bool,
    grid_size: usize,
) -> Kde1DResult {
    let m = grid_size.clamp(32, 4096);

    // Collect finite values (only allocate weight pairs when weights are provided).
    let mut vals: Vec<f64> = Vec::new();
    let mut w_pts: Vec<(f64, f64)> = Vec::new();
    let mut raw_min = f64::INFINITY;
    let mut raw_max = f64::NEG_INFINITY;
    let mut sum_v = 0.0_f64;
    let mut sum_v2 = 0.0_f64;
    let mut total_w = 0.0_f64;

    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if let Some((c_lo, c_hi)) = clip
            && (v < c_lo || v > c_hi)
        {
            continue;
        }
        raw_min = raw_min.min(v);
        raw_max = raw_max.max(v);
        sum_v += v;
        sum_v2 += v * v;
        if let Some(ws) = weights {
            let w = ws
                .get(i)
                .copied()
                .filter(|w| w.is_finite() && *w >= 0.0)
                .unwrap_or(1.0);
            total_w += w;
            w_pts.push((v, w));
        } else {
            total_w += 1.0;
            vals.push(v);
        }
    }

    let n_pts = if weights.is_some() { w_pts.len() } else { vals.len() };
    if n_pts == 0 {
        return Kde1DResult {
            x: Vec::new(),
            density: Vec::new(),
            bandwidth: 0.0,
        };
    }

    let total_w = total_w.max(1e-15);
    let bw = resolve_bandwidth_fast(
        &mut vals,
        &w_pts,
        n_pts,
        sum_v,
        sum_v2,
        bw_rule,
        bw_adjust,
    );

    let pad = cut.max(0.0) * bw;
    let (xmin, xmax) = match clip {
        Some((c_lo, c_hi)) if c_hi > c_lo => (
            (raw_min - pad).max(c_lo),
            (raw_max + pad).min(c_hi),
        ),
        _ => (raw_min - pad, raw_max + pad),
    };
    let (xmin, xmax) = if xmax <= xmin {
        (xmin - bw, xmax + bw)
    } else {
        (xmin, xmax)
    };

    let dx = (xmax - xmin) / (m - 1) as f64;
    let x_grid: Vec<f64> = (0..m).map(|i| xmin + dx * i as f64).collect();

    let mut density = if n_pts >= 512 {
        // Linear binning + optional boundary reflection + FFT convolution.
        let mut binned = vec![0.0_f64; m];
        let mut accumulate = |val: f64, w: f64| {
            let pos = (val - xmin) / dx;
            if pos >= -1.0 && pos <= m as f64 {
                let lo = pos.floor() as isize;
                let frac = pos - lo as f64;
                if lo >= 0 && (lo as usize) < m {
                    binned[lo as usize] += w * (1.0 - frac);
                }
                if lo + 1 >= 0 && ((lo + 1) as usize) < m {
                    binned[(lo + 1) as usize] += w * frac;
                }
            }
        };

        let support = kernel.support_radius() * bw;
        if weights.is_some() {
            for &(v, w) in &w_pts {
                accumulate(v, w);
                if let Some((c_lo, c_hi)) = clip {
                    if v - c_lo <= support {
                        accumulate(2.0 * c_lo - v, w);
                    }
                    if c_hi - v <= support {
                        accumulate(2.0 * c_hi - v, w);
                    }
                }
            }
        } else {
            for &v in &vals {
                accumulate(v, 1.0);
                if let Some((c_lo, c_hi)) = clip {
                    if v - c_lo <= support {
                        accumulate(2.0 * c_lo - v, 1.0);
                    }
                    if c_hi - v <= support {
                        accumulate(2.0 * c_hi - v, 1.0);
                    }
                }
            }
        }

        let half_k = ((support / dx).ceil() as usize).clamp(1, m);
        let k_len = 2 * half_k + 1;
        let k_vals: Vec<f64> = (0..k_len)
            .map(|i| {
                let dist = (i as isize - half_k as isize) as f64 * dx;
                kernel.eval(dist / bw) / (bw * total_w)
            })
            .collect();
        convolve_real_fft(&binned, &k_vals)
    } else {
        let support = kernel.support_radius() * bw;
        let mut out = vec![0.0_f64; m];
        for (gi, &gx) in x_grid.iter().enumerate() {
            let mut sum = 0.0;
            if weights.is_some() {
                for &(v, w) in &w_pts {
                    sum += w * kernel.eval((gx - v) / bw);
                    if let Some((c_lo, c_hi)) = clip {
                        if v - c_lo <= support {
                            sum += w * kernel.eval((gx - (2.0 * c_lo - v)) / bw);
                        }
                        if c_hi - v <= support {
                            sum += w * kernel.eval((gx - (2.0 * c_hi - v)) / bw);
                        }
                    }
                }
            } else {
                for &v in &vals {
                    sum += kernel.eval((gx - v) / bw);
                    if let Some((c_lo, c_hi)) = clip {
                        if v - c_lo <= support {
                            sum += kernel.eval((gx - (2.0 * c_lo - v)) / bw);
                        }
                        if c_hi - v <= support {
                            sum += kernel.eval((gx - (2.0 * c_hi - v)) / bw);
                        }
                    }
                }
            }
            out[gi] = sum / (bw * total_w);
        }
        out
    };

    // Normalize numerical integral over [xmin, xmax] so reflected/clipped KDEs integrate cleanly.
    let area = trapezoidal_integral(&density, dx);
    if area > 1e-15 {
        let inv = 1.0 / area;
        for d in &mut density {
            *d *= inv;
        }
    }

    if cumulative {
        let mut cdf = vec![0.0_f64; m];
        for i in 1..m {
            cdf[i] = cdf[i - 1] + 0.5 * (density[i - 1] + density[i]) * dx;
        }
        if let Some(&last) = cdf.last()
            && last > 0.0
        {
            for v in &mut cdf {
                *v = (*v / last).clamp(0.0, 1.0);
            }
        }
        density = cdf;
    }

    Kde1DResult {
        x: x_grid,
        density,
        bandwidth: bw,
    }
}

fn resolve_bandwidth_fast(
    vals: &mut [f64],
    w_pts: &[(f64, f64)],
    n_pts: usize,
    sum_v: f64,
    sum_v2: f64,
    rule: BandwidthRule,
    adjust: f64,
) -> f64 {
    let adjust = adjust.max(0.05);
    let raw = match rule {
        BandwidthRule::Manual(h) if h.is_finite() && h > 0.0 => h,
        _ => {
            let n = n_pts as f64;
            let mean = sum_v / n;
            let var = (sum_v2 / n - mean * mean).max(0.0);
            let sd = var.sqrt();
            let sigma = match rule {
                BandwidthRule::Scott => sd,
                _ => {
                    let iqr = if !vals.is_empty() {
                        let k1 = n_pts / 4;
                        let k3 = (3 * n_pts) / 4;
                        let (_, q1, _) = vals.select_nth_unstable_by(k1, f64::total_cmp);
                        let q1 = *q1;
                        let (_, q3, _) = vals.select_nth_unstable_by(k3, f64::total_cmp);
                        *q3 - q1
                    } else {
                        let mut xs: Vec<f64> = w_pts.iter().map(|p| p.0).collect();
                        let k1 = n_pts / 4;
                        let k3 = (3 * n_pts) / 4;
                        let (_, q1, _) = xs.select_nth_unstable_by(k1, f64::total_cmp);
                        let q1 = *q1;
                        let (_, q3, _) = xs.select_nth_unstable_by(k3, f64::total_cmp);
                        *q3 - q1
                    };
                    if iqr > 0.0 { sd.min(iqr / 1.34) } else { sd }
                }
            };
            let factor = match rule {
                BandwidthRule::Scott => 1.06,
                _ => 0.9,
            };
            let h = factor * sigma * n.powf(-0.2);
            if h > 1e-12 { h } else { 1.0 }
        }
    };
    (raw * adjust).max(1e-9)
}

fn resolve_bandwidth(sorted: &[f64], rule: BandwidthRule, adjust: f64) -> f64 {
    let adjust = adjust.max(0.05);
    let raw = match rule {
        BandwidthRule::Manual(h) if h.is_finite() && h > 0.0 => h,
        _ => {
            let n = sorted.len() as f64;
            let mean = sorted.iter().sum::<f64>() / n;
            let var = sorted.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n.max(1.0);
            let sd = var.sqrt();
            let iqr = quantile_sorted(sorted, 0.75) - quantile_sorted(sorted, 0.25);
            let sigma = match rule {
                BandwidthRule::Scott => sd,
                _ => {
                    if iqr > 0.0 {
                        sd.min(iqr / 1.34)
                    } else {
                        sd
                    }
                }
            };
            let factor = match rule {
                BandwidthRule::Scott => 1.06,
                _ => 0.9,
            };
            let h = factor * sigma * n.powf(-0.2);
            if h > 1e-12 { h } else { 1.0 }
        }
    };
    (raw * adjust).max(1e-9)
}

fn trapezoidal_integral(y: &[f64], dx: f64) -> f64 {
    if y.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.5 * (y[0] + y[y.len() - 1]);
    for &v in &y[1..y.len() - 1] {
        sum += v;
    }
    sum * dx
}

/// Evaluated 2D Gaussian KDE grid (`ny` rows by `nx` columns).
#[derive(Clone, Debug, PartialEq)]
pub struct Kde2DResult {
    /// X grid coordinates (`nx`).
    pub x: Vec<f64>,
    /// Y grid coordinates (`ny`).
    pub y: Vec<f64>,
    /// Row-major density values (`ny * nx`).
    pub density: Vec<f64>,
    /// Column count.
    pub nx: usize,
    /// Row count.
    pub ny: usize,
}

/// Computes a 2D separable FFT Gaussian KDE over `(x, y)`.
#[must_use]
pub fn compute_kde_2d(
    x: &[f64],
    y: &[f64],
    grid_size: (usize, usize),
    bw_adjust: f64,
    cut: f64,
) -> Kde2DResult {
    let nx = grid_size.0.clamp(16, 512);
    let ny = grid_size.1.clamp(16, 512);
    let n = x.len().min(y.len());
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..n {
        if x[i].is_finite() && y[i].is_finite() {
            xs.push(x[i]);
            ys.push(y[i]);
        }
    }
    if xs.is_empty() {
        return Kde2DResult {
            x: Vec::new(),
            y: Vec::new(),
            density: Vec::new(),
            nx: 0,
            ny: 0,
        };
    }

    let mut xs_sorted = xs.clone();
    let mut ys_sorted = ys.clone();
    xs_sorted.sort_by(f64::total_cmp);
    ys_sorted.sort_by(f64::total_cmp);

    let hx = resolve_bandwidth(&xs_sorted, BandwidthRule::Scott, bw_adjust);
    let hy = resolve_bandwidth(&ys_sorted, BandwidthRule::Scott, bw_adjust);
    let cut = cut.max(0.5);

    let xmin = xs_sorted[0] - cut * hx;
    let xmax = xs_sorted[xs_sorted.len() - 1] + cut * hx;
    let ymin = ys_sorted[0] - cut * hy;
    let ymax = ys_sorted[ys_sorted.len() - 1] + cut * hy;

    let dx = ((xmax - xmin) / (nx - 1) as f64).max(1e-12);
    let dy = ((ymax - ymin) / (ny - 1) as f64).max(1e-12);
    let x_grid: Vec<f64> = (0..nx).map(|i| xmin + dx * i as f64).collect();
    let y_grid: Vec<f64> = (0..ny).map(|i| ymin + dy * i as f64).collect();

    // 2D bilinear binning.
    let mut grid = vec![0.0_f64; nx * ny];
    for (&xv, &yv) in xs.iter().zip(ys.iter()) {
        let px = ((xv - xmin) / dx).clamp(0.0, (nx - 1) as f64);
        let py = ((yv - ymin) / dy).clamp(0.0, (ny - 1) as f64);
        let x0 = (px.floor() as usize).min(nx - 2);
        let y0 = (py.floor() as usize).min(ny - 2);
        let fx = px - x0 as f64;
        let fy = py - y0 as f64;
        grid[y0 * nx + x0] += (1.0 - fx) * (1.0 - fy);
        grid[y0 * nx + x0 + 1] += fx * (1.0 - fy);
        grid[(y0 + 1) * nx + x0] += (1.0 - fx) * fy;
        grid[(y0 + 1) * nx + x0 + 1] += fx * fy;
    }

    // Separable Gaussian convolution along X, then Y.
    let kx_half = ((4.0 * hx / dx).ceil() as usize).clamp(1, nx);
    let kx: Vec<f64> = (0..(2 * kx_half + 1))
        .map(|i| {
            let d = (i as isize - kx_half as isize) as f64 * dx;
            KdeKernel::Gaussian.eval(d / hx) / hx
        })
        .collect();
    for r in 0..ny {
        let row = &grid[r * nx..(r + 1) * nx];
        let conv = convolve_real_fft(row, &kx);
        grid[r * nx..(r + 1) * nx].copy_from_slice(&conv);
    }

    let ky_half = ((4.0 * hy / dy).ceil() as usize).clamp(1, ny);
    let ky: Vec<f64> = (0..(2 * ky_half + 1))
        .map(|i| {
            let d = (i as isize - ky_half as isize) as f64 * dy;
            KdeKernel::Gaussian.eval(d / hy) / hy
        })
        .collect();
    let mut col_buf = vec![0.0_f64; ny];
    for c in 0..nx {
        for r in 0..ny {
            col_buf[r] = grid[r * nx + c];
        }
        let conv = convolve_real_fft(&col_buf, &ky);
        for r in 0..ny {
            grid[r * nx + c] = conv[r];
        }
    }

    let total_mass: f64 = grid.iter().sum::<f64>() * dx * dy;
    if total_mass > 1e-15 {
        let inv = 1.0 / total_mass;
        for v in &mut grid {
            *v *= inv;
        }
    }

    Kde2DResult {
        x: x_grid,
        y: y_grid,
        density: grid,
        nx,
        ny,
    }
}

/// Computes Seaborn-style highest-density-region (HDR) thresholds for given probability mass
/// levels in `(0.0, 1.0)` (e.g., `[0.1, 0.25, 0.5, 0.75, 0.9]`).
#[must_use]
pub fn hdr_thresholds(density: &[f64], mass_levels: &[f64]) -> Vec<f64> {
    let mut vals: Vec<f64> = density.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if vals.is_empty() {
        return Vec::new();
    }
    vals.sort_by(|a, b| b.total_cmp(a));
    let total: f64 = vals.iter().sum();
    if total <= 0.0 {
        return Vec::new();
    }
    let mut cdf = Vec::with_capacity(vals.len());
    let mut acc = 0.0;
    for &v in &vals {
        acc += v / total;
        cdf.push(acc);
    }

    let mut thresholds: Vec<f64> = mass_levels
        .iter()
        .filter(|m| m.is_finite() && **m > 0.0 && **m < 1.0)
        .map(|&m| {
            let idx = cdf.partition_point(|&c| c < m).min(vals.len() - 1);
            vals[idx]
        })
        .collect();
    thresholds.sort_by(f64::total_cmp);
    thresholds
}
