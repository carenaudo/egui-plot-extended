use crate::stats::summary::normal_inv_cdf;

/// Curve-fitting model for [`crate::items::RegPlot`] and [`crate::items::ResidualPlot`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum RegMethod {
    /// Ordinary least squares linear regression (`y = a + b*x`, default).
    #[default]
    Ols,
    /// Polynomial OLS regression of degree `d` (`1..=6`).
    Polynomial(usize),
    /// Iteratively reweighted least squares with Huber loss (`delta` in residual-MAD units).
    RobustHuber {
        /// Huber cutoff multiplier (typically `1.345`).
        delta: f64,
        /// Maximum IRLS iterations.
        max_iter: usize,
    },
    /// Binary logistic regression (`y in [0, 1]`).
    Logistic {
        /// Maximum Newton-IRLS iterations.
        max_iter: usize,
    },
    /// Locally weighted polynomial smoothing (LOESS / LOWESS).
    Loess {
        /// Neighborhood fraction in `(0.05, 1.0]` (default `0.66`).
        span: f64,
        /// Local polynomial degree (`1` linear, `2` quadratic).
        degree: usize,
    },
}

/// Fitted regression curve, optional confidence interval, and point residuals.
#[derive(Clone, Debug, PartialEq)]
pub struct RegFitResult {
    /// Sorted X coordinates where the fitted curve is evaluated.
    pub eval_x: Vec<f64>,
    /// Fitted curve Y values at `eval_x`.
    pub eval_y: Vec<f64>,
    /// Optional lower confidence bound at `eval_x`.
    pub ci_low: Option<Vec<f64>>,
    /// Optional upper confidence bound at `eval_x`.
    pub ci_high: Option<Vec<f64>>,
    /// Per-observation residuals `(x_i, y_i - y_hat_i)` for finite inputs.
    pub residuals: Vec<[f64; 2]>,
    /// Coefficient of determination `R^2` when defined (OLS / Polynomial).
    pub r_squared: Option<f64>,
}

/// Fits a regression model over finite `(x, y)` pairs and evaluates it on `eval_points` samples.
#[must_use]
pub fn fit_regression(
    x: &[f64],
    y: &[f64],
    method: RegMethod,
    eval_points: usize,
    ci_level: Option<f64>,
) -> Option<RegFitResult> {
    let n_raw = x.len().min(y.len());
    let mut pairs: Vec<(f64, f64)> = (0..n_raw)
        .filter_map(|i| {
            (x[i].is_finite() && y[i].is_finite()).then_some((x[i], y[i]))
        })
        .collect();
    if pairs.len() < 2 {
        return None;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let xmin = pairs[0].0;
    let xmax = pairs[pairs.len() - 1].0;
    if (xmax - xmin).abs() <= 1e-15 {
        return None;
    }
    let m = eval_points.clamp(16, 512);
    let eval_x: Vec<f64> = (0..m)
        .map(|i| xmin + (xmax - xmin) * (i as f64 / (m - 1) as f64))
        .collect();

    match method {
        RegMethod::Ols => fit_poly(&pairs, &eval_x, 1, ci_level, None),
        RegMethod::Polynomial(deg) => fit_poly(&pairs, &eval_x, deg.clamp(1, 6), ci_level, None),
        RegMethod::RobustHuber { delta, max_iter } => {
            fit_huber(&pairs, &eval_x, delta.max(0.1), max_iter.clamp(1, 100), ci_level)
        }
        RegMethod::Logistic { max_iter } => fit_logistic(&pairs, &eval_x, max_iter.clamp(1, 100), ci_level),
        RegMethod::Loess { span, degree } => {
            fit_loess(&pairs, &eval_x, span.clamp(0.05, 1.0), degree.clamp(1, 2))
        }
    }
}

fn fit_poly(
    pairs: &[(f64, f64)],
    eval_x: &[f64],
    deg: usize,
    ci_level: Option<f64>,
    weights: Option<&[f64]>,
) -> Option<RegFitResult> {
    let n = pairs.len();
    let p = deg + 1;
    if n <= p && deg > 1 {
        return fit_poly(pairs, eval_x, n.saturating_sub(1).max(1), ci_level, weights);
    }

    // Center and scale X to [-1, 1] for numerical stability.
    let xmin = pairs[0].0;
    let xmax = pairs[n - 1].0;
    let mid = 0.5 * (xmin + xmax);
    let half = (0.5 * (xmax - xmin)).max(1e-12);
    let scale_x = |v: f64| (v - mid) / half;

    let mut xtx = vec![vec![0.0_f64; p]; p];
    let mut xty = vec![0.0_f64; p];
    for (idx, &(xv, yv)) in pairs.iter().enumerate() {
        let w = weights.and_then(|ws| ws.get(idx).copied()).unwrap_or(1.0);
        let u = scale_x(xv);
        let mut powers = vec![1.0_f64; p];
        for j in 1..p {
            powers[j] = powers[j - 1] * u;
        }
        for r in 0..p {
            xty[r] += w * powers[r] * yv;
            for c in 0..p {
                xtx[r][c] += w * powers[r] * powers[c];
            }
        }
    }

    let inv_xtx = invert_matrix(&xtx)?;
    let beta: Vec<f64> = (0..p)
        .map(|r| (0..p).map(|c| inv_xtx[r][c] * xty[c]).sum())
        .collect();

    let eval_poly = |xv: f64| -> f64 {
        let u = scale_x(xv);
        let mut acc = 0.0;
        let mut pow = 1.0;
        for &b in &beta {
            acc += b * pow;
            pow *= u;
        }
        acc
    };

    let mut residuals = Vec::with_capacity(n);
    let mut rss = 0.0;
    let mean_y = pairs.iter().map(|q| q.1).sum::<f64>() / n as f64;
    let mut tss = 0.0;
    for &(xv, yv) in pairs {
        let r = yv - eval_poly(xv);
        residuals.push([xv, r]);
        rss += r * r;
        tss += (yv - mean_y).powi(2);
    }

    let eval_y: Vec<f64> = eval_x.iter().map(|&xv| eval_poly(xv)).collect();
    let (ci_low, ci_high) = if let Some(level) = ci_level
        && n > p
        && level > 0.0
        && level < 1.0
    {
        let s2 = rss / (n - p) as f64;
        let z = normal_inv_cdf(0.5 + 0.5 * level);
        let mut lo = Vec::with_capacity(eval_x.len());
        let mut hi = Vec::with_capacity(eval_x.len());
        for (&xv, &yhat) in eval_x.iter().zip(&eval_y) {
            let u = scale_x(xv);
            let mut phi = vec![1.0_f64; p];
            for j in 1..p {
                phi[j] = phi[j - 1] * u;
            }
            let mut quad = 0.0;
            for r in 0..p {
                for c in 0..p {
                    quad += phi[r] * inv_xtx[r][c] * phi[c];
                }
            }
            let se = (s2 * quad.max(0.0)).sqrt();
            lo.push(yhat - z * se);
            hi.push(yhat + z * se);
        }
        (Some(lo), Some(hi))
    } else {
        (None, None)
    };

    let r_squared = (tss > 1e-15).then(|| (1.0 - rss / tss).clamp(0.0, 1.0));
    Some(RegFitResult {
        eval_x: eval_x.to_vec(),
        eval_y,
        ci_low,
        ci_high,
        residuals,
        r_squared,
    })
}

fn fit_huber(
    pairs: &[(f64, f64)],
    eval_x: &[f64],
    delta: f64,
    max_iter: usize,
    ci_level: Option<f64>,
) -> Option<RegFitResult> {
    let mut weights = vec![1.0_f64; pairs.len()];
    let mut fit = fit_poly(pairs, eval_x, 1, ci_level, Some(&weights))?;

    for _ in 0..max_iter {
        let mut abs_res: Vec<f64> = fit.residuals.iter().map(|r| r[1].abs()).collect();
        abs_res.sort_by(f64::total_cmp);
        let mad = (abs_res[abs_res.len() / 2] / 0.6745).max(1e-9);
        let cutoff = delta * mad;
        for (i, r) in fit.residuals.iter().enumerate() {
            let a = r[1].abs();
            weights[i] = if a <= cutoff { 1.0 } else { cutoff / a };
        }
        fit = fit_poly(pairs, eval_x, 1, ci_level, Some(&weights))?;
    }
    Some(fit)
}

fn fit_logistic(
    pairs: &[(f64, f64)],
    eval_x: &[f64],
    max_iter: usize,
    ci_level: Option<f64>,
) -> Option<RegFitResult> {
    let n = pairs.len();
    let mid = 0.5 * (pairs[0].0 + pairs[n - 1].0);
    let half = (0.5 * (pairs[n - 1].0 - pairs[0].0)).max(1e-12);
    let scale_x = |v: f64| (v - mid) / half;

    let mut b0 = 0.0_f64;
    let mut b1 = 0.0_f64;
    let mut h00 = 1.0;
    let mut h01 = 0.0;
    let mut h11 = 1.0;

    for _ in 0..max_iter {
        let (mut g0, mut g1) = (0.0, 0.0);
        h00 = 1e-6;
        h01 = 0.0;
        h11 = 1e-6;
        for &(xv, yv) in pairs {
            let u = scale_x(xv);
            let y_clamped = yv.clamp(0.0, 1.0);
            let p = 1.0 / (1.0 + (-(b0 + b1 * u)).exp());
            let w = (p * (1.0 - p)).max(1e-6);
            g0 += y_clamped - p;
            g1 += (y_clamped - p) * u;
            h00 += w;
            h01 += w * u;
            h11 += w * u * u;
        }
        let det = h00 * h11 - h01 * h01;
        if det.abs() <= 1e-15 {
            break;
        }
        let d0 = (h11 * g0 - h01 * g1) / det;
        let d1 = (-h01 * g0 + h00 * g1) / det;
        b0 += d0;
        b1 += d1;
        if d0.abs() + d1.abs() < 1e-7 {
            break;
        }
    }

    let det = (h00 * h11 - h01 * h01).max(1e-12);
    let cov = [[h11 / det, -h01 / det], [-h01 / det, h00 / det]];

    let eval_y: Vec<f64> = eval_x
        .iter()
        .map(|&xv| 1.0 / (1.0 + (-(b0 + b1 * scale_x(xv))).exp()))
        .collect();

    let residuals: Vec<[f64; 2]> = pairs
        .iter()
        .map(|&(xv, yv)| {
            let p = 1.0 / (1.0 + (-(b0 + b1 * scale_x(xv))).exp());
            [xv, yv.clamp(0.0, 1.0) - p]
        })
        .collect();

    let (ci_low, ci_high) = if let Some(level) = ci_level
        && level > 0.0
        && level < 1.0
    {
        let z = normal_inv_cdf(0.5 + 0.5 * level);
        let mut lo = Vec::with_capacity(eval_x.len());
        let mut hi = Vec::with_capacity(eval_x.len());
        for &xv in eval_x {
            let u = scale_x(xv);
            let eta = b0 + b1 * u;
            let var = (cov[0][0] + 2.0 * u * cov[0][1] + u * u * cov[1][1]).max(0.0);
            let se = var.sqrt();
            lo.push(1.0 / (1.0 + (-(eta - z * se)).exp()));
            hi.push(1.0 / (1.0 + (-(eta + z * se)).exp()));
        }
        (Some(lo), Some(hi))
    } else {
        (None, None)
    };

    Some(RegFitResult {
        eval_x: eval_x.to_vec(),
        eval_y,
        ci_low,
        ci_high,
        residuals,
        r_squared: None,
    })
}

fn fit_loess(
    pairs: &[(f64, f64)],
    eval_x: &[f64],
    span: f64,
    degree: usize,
) -> Option<RegFitResult> {
    // Downsample sorted observations into weighted buckets if very large so LOESS stays sub-millisecond.
    let binned: Vec<(f64, f64, f64)> = if pairs.len() > 2_000 {
        let chunk = pairs.len().div_ceil(1_000);
        pairs
            .chunks(chunk)
            .map(|c| {
                let len = c.len() as f64;
                let sx = c.iter().map(|p| p.0).sum::<f64>() / len;
                let sy = c.iter().map(|p| p.1).sum::<f64>() / len;
                (sx, sy, len)
            })
            .collect()
    } else {
        pairs.iter().map(|&(x, y)| (x, y, 1.0)).collect()
    };

    let m = binned.len();
    let k = ((m as f64 * span).ceil() as usize).clamp(degree + 2, m);
    let eval_at = |xq: f64| -> f64 {
        let mut dists: Vec<(f64, usize)> = binned
            .iter()
            .enumerate()
            .map(|(i, &(xv, _, _))| ((xv - xq).abs(), i))
            .collect();
        dists.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        let max_d = dists[..k].iter().map(|d| d.0).fold(0.0_f64, f64::max).max(1e-12);

        let p = degree + 1;
        let mut xtx = vec![vec![0.0_f64; p]; p];
        let mut xty = vec![0.0_f64; p];
        for &(d, idx) in &dists[..k] {
            let u = (d / max_d).clamp(0.0, 1.0);
            let w = (1.0 - u * u * u).powi(3) * binned[idx].2;
            let dx = binned[idx].0 - xq;
            let yv = binned[idx].1;
            let mut basis = [1.0, dx, dx * dx];
            basis[0] = 1.0;
            for r in 0..p {
                xty[r] += w * basis[r] * yv;
                for c in 0..p {
                    xtx[r][c] += w * basis[r] * basis[c];
                }
            }
        }
        invert_matrix(&xtx)
            .map(|inv| (0..p).map(|c| inv[0][c] * xty[c]).sum())
            .unwrap_or_else(|| {
                let num: f64 = dists[..k].iter().map(|&(_, idx)| binned[idx].1 * binned[idx].2).sum();
                let den: f64 = dists[..k].iter().map(|&(_, idx)| binned[idx].2).sum();
                if den > 0.0 { num / den } else { 0.0 }
            })
    };

    let eval_y: Vec<f64> = eval_x.iter().map(|&xq| eval_at(xq)).collect();
    let residuals: Vec<[f64; 2]> = pairs
        .iter()
        .map(|&(xv, yv)| {
            // Linearly interpolate eval_y for O(N log M) residuals.
            let pos = eval_x.partition_point(|&e| e < xv);
            let yhat = if pos == 0 {
                eval_y[0]
            } else if pos >= eval_x.len() {
                eval_y[eval_y.len() - 1]
            } else {
                let x0 = eval_x[pos - 1];
                let x1 = eval_x[pos];
                let t = if x1 > x0 { (xv - x0) / (x1 - x0) } else { 0.0 };
                eval_y[pos - 1] * (1.0 - t) + eval_y[pos] * t
            };
            [xv, yv - yhat]
        })
        .collect();

    Some(RegFitResult {
        eval_x: eval_x.to_vec(),
        eval_y,
        ci_low: None,
        ci_high: None,
        residuals,
        r_squared: None,
    })
}

fn invert_matrix(mat: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = mat.len();
    let mut aug = vec![vec![0.0_f64; 2 * n]; n];
    for r in 0..n {
        for c in 0..n {
            aug[r][c] = mat[r][c];
        }
        aug[r][n + r] = 1.0;
    }

    for col in 0..n {
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                pivot = r;
            }
        }
        if best <= 1e-14 {
            return None;
        }
        if pivot != col {
            aug.swap(col, pivot);
        }
        let inv_diag = 1.0 / aug[col][col];
        for v in &mut aug[col] {
            *v *= inv_diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor.abs() > 0.0 {
                let pivot_row = aug[col].clone();
                for (dst, &src) in aug[r].iter_mut().zip(&pivot_row) {
                    *dst -= factor * src;
                }
            }
        }
    }

    Some(aug.into_iter().map(|row| row[n..].to_vec()).collect())
}
