use std::sync::Arc;

/// Bidirectional axis coordinate transform between raw data space and `egui_plot`'s linear plot space.
///
/// Using [`AxisScale::transform_slice`] (or [`AxisScale::forward`]) to map coordinates before
/// passing series to `egui_plot` preserves smooth pan/zoom behavior in transformed space while
/// [`crate::scales::grid_spacer_for_scale`] and [`crate::scales::axis_formatter_for_scale`]
/// draw ticks and labels in original data units.
#[derive(Clone, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum AxisScale {
    /// Identity linear scale (`u = x`).
    #[default]
    Linear,
    /// Logarithmic scale (`u = log_base(x)` for `x > 0`).
    Log {
        /// Logarithm base (e.g., `10.0`, `2.0`, `std::f64::consts::E`).
        base: f64,
    },
    /// Symmetric logarithmic scale: linear inside `[-linthresh, linthresh]`, logarithmic outside.
    SymLog {
        /// Positive linear-to-logarithmic crossover threshold.
        linthresh: f64,
        /// Logarithm base outside the linear zone (default `10.0`).
        base: f64,
    },
    /// Logit scale `ln(p / (1 - p))` for probabilities `p` in `(0, 1)`.
    Logit,
    /// Square-root scale (`sign(x) * sqrt(|x|)`).
    Sqrt,
    /// Discrete categorical labels placed at integer indices `0, 1, ..., N - 1`.
    Categorical(Arc<[String]>),
    /// UTC timestamps expressed as Unix epoch seconds (`f64`).
    DateTime,
}

impl AxisScale {
    /// Base-10 logarithmic scale.
    #[must_use]
    pub const fn log10() -> Self {
        Self::Log { base: 10.0 }
    }

    /// Base-2 logarithmic scale.
    #[must_use]
    pub const fn log2() -> Self {
        Self::Log { base: 2.0 }
    }

    /// Natural logarithmic scale (`base = e`).
    #[must_use]
    pub const fn ln() -> Self {
        Self::Log {
            base: std::f64::consts::E,
        }
    }

    /// Symmetric log scale with base 10 and given positive `linthresh`.
    #[must_use]
    pub const fn symlog10(linthresh: f64) -> Self {
        Self::SymLog {
            linthresh,
            base: 10.0,
        }
    }

    /// Categorical scale from an iterator of label strings.
    #[must_use]
    pub fn categorical<I, S>(labels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let list: Vec<String> = labels.into_iter().map(Into::into).collect();
        Self::Categorical(Arc::from(list))
    }

    /// Maps a raw data value into linear plot space, returning `None` for out-of-domain
    /// or non-finite inputs (e.g., `data <= 0` on a [`AxisScale::Log`] axis).
    #[must_use]
    pub fn forward(&self, data: f64) -> Option<f64> {
        if !data.is_finite() {
            return None;
        }
        match self {
            Self::Linear | Self::Categorical(_) | Self::DateTime => Some(data),
            Self::Log { base } => {
                if data <= 0.0 || !base.is_finite() || *base <= 0.0 || (*base - 1.0).abs() < 1e-12 {
                    return None;
                }
                Some(data.log(*base))
            }
            Self::SymLog { linthresh, base } => {
                if !linthresh.is_finite()
                    || *linthresh <= 0.0
                    || !base.is_finite()
                    || *base <= 0.0
                    || (*base - 1.0).abs() < 1e-12
                {
                    return None;
                }
                if data.abs() <= *linthresh {
                    Some(data / *linthresh)
                } else {
                    Some(data.signum() * (1.0 + (data.abs() / *linthresh).log(*base)))
                }
            }
            Self::Logit => {
                if data <= 0.0 || data >= 1.0 {
                    return None;
                }
                Some((data / (1.0 - data)).ln())
            }
            Self::Sqrt => Some(data.signum() * data.abs().sqrt()),
        }
    }

    /// Maps a linear plot-space coordinate back to raw data units.
    #[must_use]
    pub fn inverse(&self, plot_coord: f64) -> f64 {
        if !plot_coord.is_finite() {
            return f64::NAN;
        }
        match self {
            Self::Linear | Self::Categorical(_) | Self::DateTime => plot_coord,
            Self::Log { base } => base.powf(plot_coord),
            Self::SymLog { linthresh, base } => {
                if plot_coord.abs() <= 1.0 {
                    plot_coord * *linthresh
                } else {
                    plot_coord.signum() * *linthresh * base.powf(plot_coord.abs() - 1.0)
                }
            }
            Self::Logit => 1.0 / (1.0 + (-plot_coord).exp()),
            Self::Sqrt => plot_coord.signum() * plot_coord * plot_coord,
        }
    }

    /// Transforms an entire data slice into plot space (`None` values become `f64::NAN` gaps).
    #[must_use]
    pub fn transform_slice(&self, data: &[f64]) -> Vec<f64> {
        data.iter()
            .map(|&v| self.forward(v).unwrap_or(f64::NAN))
            .collect()
    }

    /// Formats a tick mark given its plot-space coordinate and grid step size.
    #[must_use]
    pub fn format_tick(&self, plot_coord: f64, step_size: f64) -> String {
        match self {
            Self::Linear => format_compact(plot_coord, step_size),
            Self::Log { base } => {
                // Suppress crowded minor tick labels between major powers.
                if step_size < 0.5 && (plot_coord - plot_coord.round()).abs() > 1e-6 {
                    return String::new();
                }
                let raw = self.inverse(plot_coord);
                if (*base - 10.0).abs() < 1e-9 && (plot_coord - plot_coord.round()).abs() < 1e-6 {
                    let exp = plot_coord.round() as i32;
                    match exp {
                        -3..=4 => format_compact(raw, raw.abs() * 1e-4),
                        _ => format!("1e{exp}"),
                    }
                } else {
                    format_compact(raw, raw.abs() * 1e-3)
                }
            }
            Self::SymLog { linthresh, .. } => {
                if step_size < 0.5 && plot_coord.abs() > 1.0 && (plot_coord - plot_coord.round()).abs() > 1e-6 {
                    return String::new();
                }
                let raw = self.inverse(plot_coord);
                if raw.abs() < *linthresh * 1e-9 {
                    "0".to_owned()
                } else {
                    format_compact(raw, raw.abs() * 1e-3)
                }
            }
            Self::Logit => {
                let p = self.inverse(plot_coord);
                format_compact(p, (p * (1.0 - p)).min(0.01))
            }
            Self::Sqrt => {
                let raw = self.inverse(plot_coord);
                format_compact(raw, (2.0 * plot_coord.abs() * step_size).max(1e-6))
            }
            Self::Categorical(labels) => {
                let idx = plot_coord.round();
                if (plot_coord - idx).abs() > 1e-3 || idx < 0.0 {
                    return String::new();
                }
                labels.get(idx as usize).cloned().unwrap_or_default()
            }
            Self::DateTime => format_utc_datetime(plot_coord, step_size),
        }
    }

    /// Formats a cursor coordinate readout in data space.
    #[must_use]
    pub fn format_coordinate(&self, plot_coord: f64) -> String {
        match self {
            Self::Categorical(labels) => {
                let idx = plot_coord.round();
                if idx >= 0.0
                    && let Some(label) = labels.get(idx as usize)
                {
                    return label.clone();
                }
                format_compact(plot_coord, 0.01)
            }
            Self::DateTime => format_utc_datetime(plot_coord, 1.0),
            _ => {
                let raw = self.inverse(plot_coord);
                format_compact(raw, raw.abs().max(1.0) * 1e-4)
            }
        }
    }
}

pub(crate) fn format_compact(value: f64, step_hint: f64) -> String {
    if !value.is_finite() {
        return "NaN".to_owned();
    }
    if value == 0.0 {
        return "0".to_owned();
    }
    if value.abs() >= 1e6 || value.abs() < 1e-4 {
        return format!("{value:.3e}");
    }
    let decimals = if step_hint.is_finite() && step_hint > 0.0 {
        ((-step_hint.log10()).ceil() as isize).clamp(0, 6) as usize
    } else {
        3
    };
    let s = format!("{value:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        s
    }
}

/// Formats Unix epoch seconds into readable UTC calendar/clock strings based on tick spacing.
fn format_utc_datetime(epoch_secs: f64, step_secs: f64) -> String {
    if !epoch_secs.is_finite() {
        return String::new();
    }
    let total_secs = epoch_secs.round() as i64;
    let days = total_secs.div_euclid(86_400);
    let rem = total_secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);

    if step_secs >= 365.0 * 86_400.0 * 0.8 {
        format!("{year:04}")
    } else if step_secs >= 28.0 * 86_400.0 * 0.8 {
        format!("{year:04}-{month:02}")
    } else if step_secs >= 86_400.0 * 0.8 {
        format!("{year:04}-{month:02}-{day:02}")
    } else if step_secs >= 60.0 {
        format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}")
    } else {
        format!("{hour:02}:{min:02}:{sec:02}")
    }
}

/// Howard Hinnant's civil-from-days algorithm (proleptic Gregorian calendar, UTC).
const fn civil_from_days(days_since_unix_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_unix_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}
