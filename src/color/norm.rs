/// Value-to-`[0.0, 1.0]` normalization strategies for colormapped visualizations.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ColorNorm {
    /// Linear scaling between `[vmin, vmax]`.
    Linear {
        /// Minimum data value mapped to `0.0`.
        vmin: f64,
        /// Maximum data value mapped to `1.0`.
        vmax: f64,
    },
    /// Base-10 logarithmic scaling for strictly positive values in `[vmin, vmax]`.
    Log {
        /// Positive minimum value mapped to `0.0`.
        vmin: f64,
        /// Positive maximum value mapped to `1.0`.
        vmax: f64,
    },
    /// Symmetric logarithmic scaling: linear within `[-linthresh, linthresh]`, log outside.
    SymLog {
        /// Minimum value mapped to `0.0`.
        vmin: f64,
        /// Maximum value mapped to `1.0`.
        vmax: f64,
        /// Positive linear-to-log crossover threshold.
        linthresh: f64,
    },
    /// Diverging two-slope scaling centered at `vcenter` (mapped to `0.5`).
    TwoSlope {
        /// Minimum value mapped to `0.0`.
        vmin: f64,
        /// Center pivot mapped to `0.5`.
        vcenter: f64,
        /// Maximum value mapped to `1.0`.
        vmax: f64,
    },
    /// Discrete stepped intervals defined by monotonic bin `edges`.
    Boundary {
        /// Sorted bin edges (`edges.len() >= 2`).
        edges: Vec<f64>,
    },
}

impl ColorNorm {
    /// Maps a scalar `value` into `[0.0, 1.0]`, returning `None` if `value` is non-finite,
    /// invalid for the scale (e.g., `value <= 0` for [`ColorNorm::Log`]), or the norm bounds are degenerate.
    #[must_use]
    pub fn normalize(&self, value: f64) -> Option<f64> {
        if !value.is_finite() {
            return None;
        }
        match self {
            Self::Linear { vmin, vmax } => {
                if !(vmin.is_finite() && vmax.is_finite() && vmax > vmin) {
                    return None;
                }
                Some(((value - vmin) / (vmax - vmin)).clamp(0.0, 1.0))
            }
            Self::Log { vmin, vmax } => {
                if !(vmin.is_finite() && vmax.is_finite() && *vmin > 0.0 && vmax > vmin)
                    || value <= 0.0
                {
                    return None;
                }
                let lo = vmin.log10();
                let hi = vmax.log10();
                Some(((value.log10() - lo) / (hi - lo)).clamp(0.0, 1.0))
            }
            Self::SymLog {
                vmin,
                vmax,
                linthresh,
            } => {
                if !(vmin.is_finite()
                    && vmax.is_finite()
                    && linthresh.is_finite()
                    && *linthresh > 0.0
                    && vmax > vmin)
                {
                    return None;
                }
                let symlog = |x: f64| -> f64 {
                    if x.abs() <= *linthresh {
                        x / *linthresh
                    } else {
                        x.signum() * (1.0 + (x.abs() / *linthresh).log10())
                    }
                };
                let lo = symlog(*vmin);
                let hi = symlog(*vmax);
                if hi <= lo {
                    return None;
                }
                Some(((symlog(value) - lo) / (hi - lo)).clamp(0.0, 1.0))
            }
            Self::TwoSlope {
                vmin,
                vcenter,
                vmax,
            } => {
                if !(vmin.is_finite()
                    && vcenter.is_finite()
                    && vmax.is_finite()
                    && vmin < vcenter
                    && vcenter < vmax)
                {
                    return None;
                }
                let t = if value <= *vcenter {
                    0.5 * (value - vmin) / (vcenter - vmin)
                } else {
                    0.5 + 0.5 * (value - vcenter) / (vmax - vcenter)
                };
                Some(t.clamp(0.0, 1.0))
            }
            Self::Boundary { edges } => {
                if edges.len() < 2 || edges.windows(2).any(|w| !w[0].is_finite() || !w[1].is_finite() || w[0] >= w[1]) {
                    return None;
                }
                let bins = edges.len() - 1;
                if value <= edges[0] {
                    return Some(0.0);
                }
                if value >= edges[bins] {
                    return Some(1.0);
                }
                let idx = edges.partition_point(|&e| e <= value).saturating_sub(1).min(bins - 1);
                if bins == 1 {
                    Some(0.5)
                } else {
                    Some(idx as f64 / (bins - 1) as f64)
                }
            }
        }
    }

    /// Returns the `[min, max]` domain range of this normalizer.
    #[must_use]
    pub fn range(&self) -> Option<(f64, f64)> {
        match self {
            Self::Linear { vmin, vmax }
            | Self::Log { vmin, vmax }
            | Self::SymLog { vmin, vmax, .. }
            | Self::TwoSlope { vmin, vmax, .. } => Some((*vmin, *vmax)),
            Self::Boundary { edges } => Some((*edges.first()?, *edges.last()?)),
        }
    }
}
