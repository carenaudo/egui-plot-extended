use std::sync::Arc;

/// Linear-interpolated quantile on a pre-sorted finite slice (`q` in `[0.0, 1.0]`).
#[must_use]
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Five-number statistical box summary plus notches, mean, and outliers.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxSummary {
    /// First quartile (25th percentile).
    pub q1: f64,
    /// Median (50th percentile).
    pub median: f64,
    /// Third quartile (75th percentile).
    pub q3: f64,
    /// Lower whisker endpoint (minimum observation within `q1 - whis * IQR`).
    pub lower_whisker: f64,
    /// Upper whisker endpoint (maximum observation within `q3 + whis * IQR`).
    pub upper_whisker: f64,
    /// Lower median confidence notch (`median - 1.57 * IQR / sqrt(n)`).
    pub notch_low: f64,
    /// Upper median confidence notch (`median + 1.57 * IQR / sqrt(n)`).
    pub notch_high: f64,
    /// Arithmetic mean.
    pub mean: f64,
    /// Outlier values outside `[lower_whisker, upper_whisker]`.
    pub fliers: Vec<f64>,
    /// Sample count.
    pub n: usize,
}

fn select_quantile_pair(slice: &mut [f64], lo: usize, hi: usize) -> (f64, f64) {
    let v_lo = *slice.select_nth_unstable_by(lo, f64::total_cmp).1;
    let v_hi = if hi > lo && lo + 1 < slice.len() {
        slice[lo + 1..]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    } else {
        v_lo
    };
    (v_lo, v_hi)
}

#[inline]
fn quantile_params(n: usize, q: f64) -> (usize, usize, f64) {
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    (lo, hi, pos - lo as f64)
}

/// Computes quartiles, Tukey fences, notches, and fliers from raw `values`.
#[must_use]
pub fn compute_box_summary(values: &[f64], whis: f64) -> Option<BoxSummary> {
    let mut data: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let n = data.len();
    if n == 0 {
        return None;
    }
    let (q1, median, q3) = if n == 1 {
        let v = data[0];
        (v, v, v)
    } else {
        let (mlo, mhi, mfrac) = quantile_params(n, 0.5);
        let (v_mlo, v_mhi) = select_quantile_pair(&mut data, mlo, mhi);
        let median = v_mlo * (1.0 - mfrac) + v_mhi * mfrac;

        let (q1_lo, q1_hi, q1_frac) = quantile_params(n, 0.25);
        let q1 = if q1_hi <= mlo && mlo > 0 {
            let (a, b) = select_quantile_pair(&mut data[..=mlo], q1_lo, q1_hi);
            a * (1.0 - q1_frac) + b * q1_frac
        } else {
            let (a, b) = select_quantile_pair(&mut data, q1_lo, q1_hi);
            a * (1.0 - q1_frac) + b * q1_frac
        };

        let (q3_lo, q3_hi, q3_frac) = quantile_params(n, 0.75);
        let q3 = if q3_lo >= mlo {
            let (a, b) = select_quantile_pair(&mut data[mlo..], q3_lo - mlo, q3_hi - mlo);
            a * (1.0 - q3_frac) + b * q3_frac
        } else {
            let (a, b) = select_quantile_pair(&mut data, q3_lo, q3_hi);
            a * (1.0 - q3_frac) + b * q3_frac
        };

        (q1, median, q3)
    };

    let iqr = q3 - q1;
    let whis = whis.max(0.0);
    let lo_fence = q1 - whis * iqr;
    let hi_fence = q3 + whis * iqr;

    let mut lower_whisker = q1;
    let mut upper_whisker = q3;
    let mut fliers = Vec::new();
    let mut sum = 0.0;
    for &v in &data {
        sum += v;
        if v < lo_fence || v > hi_fence {
            fliers.push(v);
        } else {
            lower_whisker = lower_whisker.min(v);
            upper_whisker = upper_whisker.max(v);
        }
    }
    if fliers.len() > 1 {
        fliers.sort_by(f64::total_cmp);
    }
    let notch_half = 1.57 * iqr / (n as f64).sqrt();
    let mean = sum / n as f64;
    Some(BoxSummary {
        q1,
        median,
        q3,
        lower_whisker,
        upper_whisker,
        notch_low: median - notch_half,
        notch_high: median + notch_half,
        mean,
        fliers,
        n,
    })
}

/// Depth rule for letter-value ([`BoxenSummary`]) plots.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum BoxenDepthRule {
    /// Tukey depth stopping rule (`1 + floor(log2(n)) - 3`, minimum 1).
    Tukey,
    /// Stop when tail proportion falls below `p` (default `0.007`).
    Proportion(f64),
    /// Stop when letter-value standard error indicates overlap (`n / 2^k >= 8`, default).
    #[default]
    Trustworthy,
    /// Fixed number of nested letter-value levels.
    Fixed(usize),
}

/// Single nested letter-value quantile interval in [`BoxenSummary`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxenLevel {
    /// Lower letter value.
    pub low: f64,
    /// Upper letter value.
    pub high: f64,
    /// Nesting depth (`0` = quartiles, `1` = eighths, `2` = sixteenths, ...).
    pub depth: usize,
}

/// Letter-value summary for [`crate::items::BoxenPlot`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoxenSummary {
    /// Sample median.
    pub median: f64,
    /// Nested letter-value intervals ordered from outermost (smallest tail) or innermost.
    pub levels: Vec<BoxenLevel>,
    /// Remaining tail outliers beyond the outermost letter-value box.
    pub fliers: Vec<f64>,
}

/// Computes dyadic letter-value intervals (`1/4, 1/8, 1/16, ...`) for [`crate::items::BoxenPlot`].
#[must_use]
pub fn compute_boxen(values: &[f64], rule: BoxenDepthRule) -> Option<BoxenSummary> {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = quantile_sorted(&sorted, 0.5);

    let max_k = match rule {
        BoxenDepthRule::Tukey => ((n as f64).log2().floor() as isize - 2).clamp(1, 12) as usize,
        BoxenDepthRule::Proportion(p) => {
            let p = p.clamp(1e-5, 0.24);
            ((-p.log2()).ceil() as isize - 1).clamp(1, 12) as usize
        }
        BoxenDepthRule::Trustworthy => {
            let mut k = 1usize;
            while k < 12 && (n >> (k + 1)) >= 8 {
                k += 1;
            }
            k
        }
        BoxenDepthRule::Fixed(k) => k.clamp(1, 12),
    };

    let mut levels = Vec::with_capacity(max_k);
    for d in 0..max_k {
        let tail = 0.5 / (1_usize << (d + 1)) as f64;
        levels.push(BoxenLevel {
            low: quantile_sorted(&sorted, tail),
            high: quantile_sorted(&sorted, 1.0 - tail),
            depth: d,
        });
    }

    let (outer_lo, outer_hi) = levels
        .last()
        .map_or((median, median), |l| (l.low, l.high));
    let fliers = sorted
        .into_iter()
        .filter(|&v| v < outer_lo || v > outer_hi)
        .collect();

    Some(BoxenSummary {
        median,
        levels,
        fliers,
    })
}

/// Output scale for [`compute_ecdf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum EcdfStat {
    /// Fraction in `[0.0, 1.0]` (default).
    #[default]
    Proportion,
    /// Percentage in `[0.0, 100.0]`.
    Percent,
    /// Cumulative raw count/weight.
    Count,
}

/// Computed empirical cumulative distribution curve and optional DKW confidence band.
#[derive(Clone, Debug, PartialEq)]
pub struct EcdfResult {
    /// Sorted unique observation coordinates.
    pub x: Vec<f64>,
    /// ECDF values at each `x`.
    pub y: Vec<f64>,
    /// Optional lower Dvoretzky-Kiefer-Wolfowitz confidence bound.
    pub ci_low: Option<Vec<f64>>,
    /// Optional upper Dvoretzky-Kiefer-Wolfowitz confidence bound.
    pub ci_high: Option<Vec<f64>>,
}

/// Computes weighted/unweighted ECDF (or complementary `1 - F(x)`) and optional DKW CI band.
#[must_use]
pub fn compute_ecdf(
    values: &[f64],
    weights: Option<&[f64]>,
    stat: EcdfStat,
    complementary: bool,
    dkw_alpha: Option<f64>,
) -> EcdfResult {
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let w = weights
            .and_then(|ws| ws.get(i).copied())
            .filter(|w| w.is_finite() && *w >= 0.0)
            .unwrap_or(1.0);
        pairs.push((v, w));
    }
    if pairs.is_empty() {
        return EcdfResult {
            x: Vec::new(),
            y: Vec::new(),
            ci_low: None,
            ci_high: None,
        };
    }

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = pairs.iter().map(|p| p.1).sum::<f64>().max(1e-15);

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut acc = 0.0;
    let mut i = 0;
    while i < pairs.len() {
        let xv = pairs[i].0;
        while i < pairs.len() && pairs[i].0 == xv {
            acc += pairs[i].1;
            i += 1;
        }
        let prop = (acc / total_w).clamp(0.0, 1.0);
        let p = if complementary { 1.0 - prop } else { prop };
        let val = match stat {
            EcdfStat::Proportion => p,
            EcdfStat::Percent => p * 100.0,
            EcdfStat::Count => {
                if complementary {
                    total_w - acc
                } else {
                    acc
                }
            }
        };
        xs.push(xv);
        ys.push(val);
    }

    let (ci_low, ci_high) = if let Some(alpha) = dkw_alpha
        && alpha > 0.0
        && alpha < 1.0
    {
        let eps = ((2.0 / alpha).ln() / (2.0 * pairs.len() as f64)).sqrt();
        let scale = match stat {
            EcdfStat::Proportion => 1.0,
            EcdfStat::Percent => 100.0,
            EcdfStat::Count => total_w,
        };
        let mut lo = Vec::with_capacity(ys.len());
        let mut hi = Vec::with_capacity(ys.len());
        for &yv in &ys {
            let p = yv / scale;
            lo.push((p - eps).clamp(0.0, 1.0) * scale);
            hi.push((p + eps).clamp(0.0, 1.0) * scale);
        }
        (Some(lo), Some(hi))
    } else {
        (None, None)
    };

    EcdfResult {
        x: xs,
        y: ys,
        ci_low,
        ci_high,
    }
}

/// Computed Kaplan-Meier product-limit survival curve with Greenwood confidence bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct KaplanMeierResult {
    /// Event/time coordinates (starting at `0.0`).
    pub times: Vec<f64>,
    /// Survival probability `S(t)` in `[0.0, 1.0]`.
    pub survival: Vec<f64>,
    /// Lower Greenwood confidence interval.
    pub ci_low: Vec<f64>,
    /// Upper Greenwood confidence interval.
    pub ci_high: Vec<f64>,
    /// Times of right-censored observations.
    pub censored_times: Vec<f64>,
    /// Survival probability at each right-censored observation.
    pub censored_survival: Vec<f64>,
}

/// Computes the Kaplan-Meier survival function (`events[i] == true` for event, `false` for right-censored).
#[must_use]
pub fn compute_kaplan_meier(times: &[f64], events: &[bool], ci_z: f64) -> KaplanMeierResult {
    let n = times.len().min(events.len());
    let mut records: Vec<(f64, bool)> = (0..n)
        .filter_map(|i| times[i].is_finite().then_some((times[i].max(0.0), events[i])))
        .collect();
    if records.is_empty() {
        return KaplanMeierResult {
            times: Vec::new(),
            survival: Vec::new(),
            ci_low: Vec::new(),
            ci_high: Vec::new(),
            censored_times: Vec::new(),
            censored_survival: Vec::new(),
        };
    }
    records.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out_t = vec![0.0];
    let mut out_s = vec![1.0];
    let mut out_lo = vec![1.0];
    let mut out_hi = vec![1.0];
    let mut cen_t = Vec::new();
    let mut cen_s = Vec::new();

    let mut at_risk = records.len() as f64;
    let mut surv = 1.0_f64;
    let mut greenwood_sum = 0.0_f64;
    let mut i = 0;

    while i < records.len() {
        let t = records[i].0;
        let mut d = 0.0_f64;
        let mut c = 0.0_f64;
        while i < records.len() && records[i].0 == t {
            if records[i].1 {
                d += 1.0;
            } else {
                c += 1.0;
            }
            i += 1;
        }
        if d > 0.0 && at_risk > 0.0 {
            surv *= 1.0 - d / at_risk;
            if at_risk > d {
                greenwood_sum += d / (at_risk * (at_risk - d));
            }
            let se = surv * greenwood_sum.sqrt();
            out_t.push(t);
            out_s.push(surv);
            out_lo.push((surv - ci_z * se).clamp(0.0, 1.0));
            out_hi.push((surv + ci_z * se).clamp(0.0, 1.0));
        }
        if c > 0.0 {
            cen_t.push(t);
            cen_s.push(surv);
        }
        at_risk -= d + c;
    }

    KaplanMeierResult {
        times: out_t,
        survival: out_s,
        ci_low: out_lo,
        ci_high: out_hi,
        censored_times: cen_t,
        censored_survival: cen_s,
    }
}

/// Standard normal inverse CDF (`Phi^-1(p)`) via Peter Acklam's rational approximation (`|err| < 1.15e-9`).
#[must_use]
pub fn normal_inv_cdf(p: f64) -> f64 {
    if !p.is_finite() || p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Reference distribution for [`compute_qq`].
#[derive(Clone, Debug)]
pub enum QqDistribution {
    /// Standard normal `N(0, 1)`.
    Normal,
    /// Continuous uniform `U(0, 1)`.
    Uniform,
    /// Unit exponential `Exp(1)`.
    Exponential,
    /// Empirical quantiles from a second sample.
    TwoSample(Arc<[f64]>),
}

/// Reference line fitting method for [`compute_qq`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum QqLineFit {
    /// Passes through the 25th and 75th percentiles (default).
    #[default]
    Quartile,
    /// Ordinary least squares fit.
    LeastSquares,
    /// `y = x` identity line.
    Identity,
    /// No reference line.
    None,
}

/// Result of Q-Q diagnostic computation.
#[derive(Clone, Debug, PartialEq)]
pub struct QqResult {
    /// Theoretical (or second-sample) quantiles along X.
    pub theoretical: Vec<f64>,
    /// Sorted sample quantiles along Y.
    pub sample: Vec<f64>,
    /// Optional reference line `(slope, intercept)`.
    pub slope_intercept: Option<(f64, f64)>,
    /// Optional lower pointwise confidence envelope.
    pub ci_low: Option<Vec<f64>>,
    /// Optional upper pointwise confidence envelope.
    pub ci_high: Option<Vec<f64>>,
}

/// Computes Q-Q coordinates, reference line, and optional confidence envelope.
#[must_use]
pub fn compute_qq(
    sample: &[f64],
    dist: &QqDistribution,
    line_fit: QqLineFit,
    ci_level: Option<f64>,
) -> QqResult {
    let mut s: Vec<f64> = sample.iter().copied().filter(|v| v.is_finite()).collect();
    if s.is_empty() {
        return QqResult {
            theoretical: Vec::new(),
            sample: Vec::new(),
            slope_intercept: None,
            ci_low: None,
            ci_high: None,
        };
    }
    s.sort_by(f64::total_cmp);
    let n = s.len();

    let theo: Vec<f64> = match dist {
        QqDistribution::Normal => (0..n)
            .map(|i| normal_inv_cdf((i as f64 + 0.5) / n as f64))
            .collect(),
        QqDistribution::Uniform => (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect(),
        QqDistribution::Exponential => (0..n)
            .map(|i| -(1.0 - (i as f64 + 0.5) / n as f64).ln())
            .collect(),
        QqDistribution::TwoSample(other) => {
            let mut b: Vec<f64> = other.iter().copied().filter(|v| v.is_finite()).collect();
            if b.is_empty() {
                return QqResult {
                    theoretical: Vec::new(),
                    sample: Vec::new(),
                    slope_intercept: None,
                    ci_low: None,
                    ci_high: None,
                };
            }
            b.sort_by(f64::total_cmp);
            (0..n)
                .map(|i| quantile_sorted(&b, (i as f64 + 0.5) / n as f64))
                .collect()
        }
    };

    let slope_intercept = match line_fit {
        QqLineFit::None => None,
        QqLineFit::Identity => Some((1.0, 0.0)),
        QqLineFit::Quartile => {
            let x25 = quantile_sorted(&theo, 0.25);
            let x75 = quantile_sorted(&theo, 0.75);
            let y25 = quantile_sorted(&s, 0.25);
            let y75 = quantile_sorted(&s, 0.75);
            if (x75 - x25).abs() > 1e-12 {
                let slope = (y75 - y25) / (x75 - x25);
                let intercept = y25 - slope * x25;
                Some((slope, intercept))
            } else {
                None
            }
        }
        QqLineFit::LeastSquares => {
            let mx = theo.iter().sum::<f64>() / n as f64;
            let my = s.iter().sum::<f64>() / n as f64;
            let num: f64 = theo.iter().zip(&s).map(|(&x, &y)| (x - mx) * (y - my)).sum();
            let den: f64 = theo.iter().map(|&x| (x - mx).powi(2)).sum();
            (den > 1e-12).then(|| {
                let slope = num / den;
                (slope, my - slope * mx)
            })
        }
    };

    let (ci_low, ci_high) = if let Some(level) = ci_level
        && let Some((slope, intercept)) = slope_intercept
        && level > 0.0
        && level < 1.0
    {
        let z = normal_inv_cdf(0.5 + 0.5 * level);
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        for (i, &xt) in theo.iter().enumerate() {
            let p = (i as f64 + 0.5) / n as f64;
            let phi = (-(normal_inv_cdf(p).powi(2)) * 0.5).exp() / (2.0 * std::f64::consts::PI).sqrt();
            let se = slope.abs() * (p * (1.0 - p) / n as f64).sqrt() / phi.max(1e-6);
            let fit = slope * xt + intercept;
            lo.push(fit - z * se);
            hi.push(fit + z * se);
        }
        (Some(lo), Some(hi))
    } else {
        (None, None)
    };

    QqResult {
        theoretical: theo,
        sample: s,
        slope_intercept,
        ci_low,
        ci_high,
    }
}

/// Summary estimator for categorical bar and point plots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum BarEstimator {
    /// Sample arithmetic mean (default).
    #[default]
    Mean,
    /// Sample median.
    Median,
    /// Observation count.
    Count,
    /// Sum of finite observations.
    Sum,
}

/// Uncertainty interval method for categorical bar and point plots.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum BarError {
    /// No error bars.
    None,
    /// Sample standard deviation.
    StdDev,
    /// Standard error of the mean (default).
    #[default]
    StdErr,
    /// Deterministic percentile bootstrap confidence interval.
    BootstrapCi {
        /// Confidence level in `(0, 1)` (e.g. `0.95`).
        level: f64,
        /// Number of bootstrap resamples.
        n_boot: usize,
        /// Deterministic PRNG seed.
        seed: u64,
    },
}

/// Aggregated category estimate and asymmetric error magnitudes (`estimate - err_low`, `estimate + err_high`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CategoryStat {
    /// Point estimate.
    pub estimate: f64,
    /// Lower error magnitude (`>= 0`).
    pub err_low: f64,
    /// Upper error magnitude (`>= 0`).
    pub err_high: f64,
    /// Finite sample count.
    pub n: usize,
}

/// Computes point estimate and error bars for a categorical group.
#[must_use]
pub fn compute_category_stat(
    values: &[f64],
    estimator: BarEstimator,
    error: BarError,
) -> Option<CategoryStat> {
    if !matches!(estimator, BarEstimator::Median) && !matches!(error, BarError::BootstrapCi { .. }) {
        let mut n = 0usize;
        let mut sum = 0.0;
        for &v in values {
            if v.is_finite() {
                sum += v;
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        let mean = sum / n as f64;
        let estimate = match estimator {
            BarEstimator::Mean => mean,
            BarEstimator::Count => n as f64,
            BarEstimator::Sum => sum,
            BarEstimator::Median => unreachable!(),
        };
        let (err_low, err_high) = match error {
            BarError::None => (0.0, 0.0),
            BarError::StdDev | BarError::StdErr => {
                let d = if n > 1 {
                    let mut ss = 0.0;
                    for &v in values {
                        if v.is_finite() {
                            let diff = v - mean;
                            ss += diff * diff;
                        }
                    }
                    let sd = (ss / (n - 1) as f64).sqrt();
                    if matches!(error, BarError::StdErr) {
                        sd / (n as f64).sqrt()
                    } else {
                        sd
                    }
                } else {
                    0.0
                };
                (d, d)
            }
            BarError::BootstrapCi { .. } => unreachable!(),
        };
        return Some(CategoryStat {
            estimate,
            err_low,
            err_high,
            n,
        });
    }

    let mut vals: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return None;
    }
    let n = vals.len();
    let sum: f64 = vals.iter().sum();
    let mean = sum / n as f64;
    let estimate = match estimator {
        BarEstimator::Mean => mean,
        BarEstimator::Median => {
            vals.sort_by(f64::total_cmp);
            quantile_sorted(&vals, 0.5)
        }
        BarEstimator::Count => n as f64,
        BarEstimator::Sum => sum,
    };

    let (err_low, err_high) = match error {
        BarError::None => (0.0, 0.0),
        BarError::StdDev | BarError::StdErr => {
            let var = if n > 1 {
                vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64
            } else {
                0.0
            };
            let sd = var.sqrt();
            let d = if matches!(error, BarError::StdErr) {
                sd / (n as f64).sqrt()
            } else {
                sd
            };
            (d, d)
        }
        BarError::BootstrapCi {
            level,
            n_boot,
            seed,
        } => {
            let boots = n_boot.clamp(32, 4096);
            let mut rng = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
            let mut dist = Vec::with_capacity(boots);
            let mut scratch = vec![0.0_f64; n];
            for _ in 0..boots {
                let mut bsum = 0.0;
                for item in &mut scratch {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    let idx = ((rng.wrapping_mul(0x2545_F491_4F6C_DD1D)) as usize) % n;
                    let v = vals[idx];
                    *item = v;
                    bsum += v;
                }
                let est = match estimator {
                    BarEstimator::Mean => bsum / n as f64,
                    BarEstimator::Sum => bsum,
                    BarEstimator::Count => n as f64,
                    BarEstimator::Median => {
                        scratch.sort_by(f64::total_cmp);
                        quantile_sorted(&scratch, 0.5)
                    }
                };
                dist.push(est);
            }
            dist.sort_by(f64::total_cmp);
            let tail = 0.5 * (1.0 - level.clamp(0.01, 0.999));
            let lo = quantile_sorted(&dist, tail);
            let hi = quantile_sorted(&dist, 1.0 - tail);
            ((estimate - lo).max(0.0), (hi - estimate).max(0.0))
        }
    };

    Some(CategoryStat {
        estimate,
        err_low,
        err_high,
        n,
    })
}
