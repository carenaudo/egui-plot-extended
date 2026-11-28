use std::ops::RangeInclusive;

use egui_plot::{GridInput, GridMark, log_grid_spacer};

use crate::scales::AxisScale;

/// Builds an `egui_plot`-compatible grid spacer tailored to the given [`AxisScale`].
pub fn grid_spacer_for_scale(scale: AxisScale) -> Box<dyn Fn(GridInput) -> Vec<GridMark> + 'static> {
    match scale {
        AxisScale::Linear | AxisScale::Sqrt => log_grid_spacer(10),
        AxisScale::Log { base } => Box::new(move |input| log_marks(input, base)),
        AxisScale::SymLog { base, .. } => Box::new(move |input| symlog_marks(input, base)),
        AxisScale::Logit => Box::new(logit_marks),
        AxisScale::Categorical(labels) => Box::new(move |input| categorical_marks(input, labels.len())),
        AxisScale::DateTime => Box::new(datetime_marks),
    }
}

/// Builds an `egui_plot`-compatible tick formatter tailored to the given [`AxisScale`].
pub fn axis_formatter_for_scale(
    scale: AxisScale,
) -> impl Fn(GridMark, &RangeInclusive<f64>) -> String + 'static {
    move |mark, _range| scale.format_tick(mark.value, mark.step_size)
}

fn log_marks(input: GridInput, base: f64) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Vec::new();
    }
    let span = hi - lo;
    if span > 400.0 || !base.is_finite() || base <= 1.0 {
        return log_grid_spacer(10)(input);
    }
    let k0 = lo.floor() as i64;
    let k1 = hi.ceil() as i64;
    let mut marks = Vec::new();
    let stride = (((k1 - k0) as f64) / 24.0).ceil().max(1.0) as i64;

    for k in (k0..=k1).step_by(stride as usize) {
        let kf = k as f64;
        if kf >= lo && kf <= hi {
            marks.push(GridMark {
                value: kf,
                step_size: stride as f64,
            });
        }
        // Minor sub-decade lines when zoomed reasonably close
        if stride == 1 && (base - 10.0).abs() < 1e-6 && span <= 8.0 {
            for m in 2..=9 {
                let minor = kf + (m as f64).log10();
                if minor >= lo && minor <= hi {
                    marks.push(GridMark {
                        value: minor,
                        step_size: 0.1,
                    });
                }
            }
        }
    }
    marks
}

fn symlog_marks(input: GridInput, _base: f64) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    if !lo.is_finite() || !hi.is_finite() || hi <= lo || hi - lo > 400.0 {
        return log_grid_spacer(10)(input);
    }
    let mut marks = Vec::new();
    let k0 = lo.floor() as i64;
    let k1 = hi.ceil() as i64;
    let stride = (((k1 - k0) as f64) / 24.0).ceil().max(1.0) as i64;
    for k in (k0..=k1).step_by(stride as usize) {
        let v = k as f64;
        if v >= lo && v <= hi {
            marks.push(GridMark {
                value: v,
                step_size: stride as f64,
            });
        }
    }
    marks
}

fn logit_marks(input: GridInput) -> Vec<GridMark> {
    const PROB_TICKS: &[f64] = &[
        0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999,
    ];
    let (lo, hi) = input.bounds;
    let mut marks = Vec::new();
    for &p in PROB_TICKS {
        let v = (p / (1.0 - p)).ln();
        if v >= lo && v <= hi {
            marks.push(GridMark {
                value: v,
                step_size: 1.0,
            });
        }
    }
    marks
}

fn categorical_marks(input: GridInput, count: usize) -> Vec<GridMark> {
    if count == 0 {
        return Vec::new();
    }
    let (lo, hi) = input.bounds;
    let i0 = lo.ceil().max(0.0) as usize;
    let i1 = (hi.floor().max(0.0) as usize).min(count.saturating_sub(1));
    if i0 > i1 {
        return Vec::new();
    }
    (i0..=i1)
        .map(|i| GridMark {
            value: i as f64,
            step_size: 1.0,
        })
        .collect()
}

fn datetime_marks(input: GridInput) -> Vec<GridMark> {
    const STEPS: &[f64] = &[
        1.0,
        5.0,
        15.0,
        60.0,
        300.0,
        900.0,
        3600.0,
        21_600.0,
        86_400.0,
        7.0 * 86_400.0,
        30.0 * 86_400.0,
        365.0 * 86_400.0,
        5.0 * 365.0 * 86_400.0,
        10.0 * 365.0 * 86_400.0,
    ];
    let (lo, hi) = input.bounds;
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Vec::new();
    }
    let step = STEPS
        .iter()
        .copied()
        .find(|&s| s >= input.base_step_size && (hi - lo) / s <= 16.0)
        .unwrap_or_else(|| ((hi - lo) / 8.0).max(1.0));
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    if last - first > 256 {
        return Vec::new();
    }
    (first..=last)
        .map(|i| GridMark {
            value: i as f64 * step,
            step_size: step,
        })
        .collect()
}
