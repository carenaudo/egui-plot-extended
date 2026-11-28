//! Signal-processing and control-engineering computation kernels (STFT, Bode, stability margins).

use std::f64::consts::PI;

use crate::data::GridBuffer;
use crate::stats::fft::fft_in_place;

/// Taper window applied to each STFT frame before the FFT.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum WindowFunction {
    /// Unweighted rectangular boxcar window.
    Rectangular,
    /// Raised-cosine Hann window (`0.5 - 0.5 cos(...)`, recommended default).
    #[default]
    Hann,
    /// Hamming window (`0.54 - 0.46 cos(...)`).
    Hamming,
    /// Three-term Blackman window (very low sidelobe leakage).
    Blackman,
}

impl WindowFunction {
    /// Generates `n` window coefficients.
    #[must_use]
    pub fn weights(self, n: usize) -> Vec<f64> {
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![1.0];
        }
        let denom = (n - 1) as f64;
        (0..n)
            .map(|i| {
                let phase = 2.0 * PI * (i as f64) / denom;
                match self {
                    Self::Rectangular => 1.0,
                    Self::Hann => 0.5 - 0.5 * phase.cos(),
                    Self::Hamming => 0.54 - 0.46 * phase.cos(),
                    Self::Blackman => 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos(),
                }
            })
            .collect()
    }
}

/// Output amplitude/power scale for [`compute_stft`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum StftScale {
    /// Decibels (`20 * log10(amplitude)` clamped at `db_floor`).
    #[default]
    Db,
    /// Linear squared amplitude power (`amplitude^2`).
    Power,
    /// Linear peak sinusoidal amplitude (`amplitude`).
    Magnitude,
}

/// Configuration for Short-Time Fourier Transform ([`compute_stft`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct StftConfig {
    /// Sampling rate in Hz.
    pub sample_rate: f64,
    /// FFT frame length (rounded up to the next power of two >= 4).
    pub nfft: usize,
    /// Hop size between consecutive STFT frames in samples.
    pub hop: usize,
    /// Frame window function.
    pub window: WindowFunction,
    /// Spectral value scale (`Db`, `Power`, or `Magnitude`).
    pub scale: StftScale,
    /// Minimum dB floor used when [`StftScale::Db`] is selected.
    pub db_floor: f64,
    /// Maximum output time columns (longer STFTs are max-pooled along time).
    pub max_time_bins: usize,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            sample_rate: 1_000.0,
            nfft: 256,
            hop: 64,
            window: WindowFunction::Hann,
            scale: StftScale::Db,
            db_floor: -100.0,
            max_time_bins: 1_024,
        }
    }
}

/// Computed STFT time-frequency matrix and coordinate axes.
#[derive(Clone, Debug)]
pub struct StftResult {
    /// Center time (seconds) of each column in `grid`.
    pub times: Vec<f64>,
    /// Frequency bin centers (Hz) of each row in `grid` (`0..=sample_rate/2`).
    pub freqs: Vec<f64>,
    /// Row-major `n_freqs x n_times` spectrogram matrix (row 0 = 0 Hz).
    pub grid: GridBuffer,
}

/// Computes the Short-Time Fourier Transform (one-sided real-signal spectrum) in pure Rust.
#[must_use]
pub fn compute_stft(signal: &[f64], config: &StftConfig) -> StftResult {
    let fs = if config.sample_rate.is_finite() && config.sample_rate > 0.0 {
        config.sample_rate
    } else {
        1.0
    };
    let nfft = config.nfft.max(4).next_power_of_two();
    let hop = config.hop.max(1);
    let n_freqs = nfft / 2 + 1;
    let freqs: Vec<f64> = (0..n_freqs)
        .map(|k| (k as f64) * fs / (nfft as f64))
        .collect();

    if signal.is_empty() {
        return StftResult {
            times: Vec::new(),
            freqs,
            grid: GridBuffer::from_vec(Vec::new(), 0),
        };
    }

    let window = config.window.weights(nfft);
    let win_sum: f64 = window.iter().copied().sum::<f64>().max(1e-12);
    let min_amp = 10.0_f64.powf(config.db_floor / 20.0);

    let frame_starts: Vec<usize> = if signal.len() <= nfft {
        vec![0]
    } else {
        (0..=(signal.len() - nfft)).step_by(hop).collect()
    };
    let n_frames = frame_starts.len();

    let raw_times: Vec<f64> = frame_starts
        .iter()
        .map(|&s| (s as f64 + 0.5 * nfft as f64) / fs)
        .collect();

    let mut cols_data = vec![0.0_f64; n_freqs * n_frames];
    let mut fft_buf = vec![(0.0_f64, 0.0_f64); nfft];

    for (t_idx, &start) in frame_starts.iter().enumerate() {
        for (i, slot) in fft_buf.iter_mut().enumerate() {
            let sample = signal.get(start + i).copied().unwrap_or(0.0);
            let clean = if sample.is_finite() { sample } else { 0.0 };
            *slot = (clean * window[i], 0.0);
        }
        fft_in_place(&mut fft_buf, false);

        for (k, &(re, im)) in fft_buf.iter().take(n_freqs).enumerate() {
            let two_sided = if k == 0 || k == n_freqs - 1 { 1.0 } else { 2.0 };
            let amp = two_sided * re.hypot(im) / win_sum;
            let val = match config.scale {
                StftScale::Magnitude => amp,
                StftScale::Power => amp * amp,
                StftScale::Db => 20.0 * amp.max(min_amp).log10(),
            };
            cols_data[k * n_frames + t_idx] = val;
        }
    }

    // Time-axis max-pooling if columns exceed `max_time_bins`.
    let max_cols = config.max_time_bins.max(1);
    if n_frames > max_cols {
        let target = max_cols;
        let mut pooled = vec![f64::NEG_INFINITY; n_freqs * target];
        let mut pooled_times = vec![0.0_f64; target];
        for b in 0..target {
            let i0 = (b * n_frames) / target;
            let i1 = (((b + 1) * n_frames) / target).max(i0 + 1).min(n_frames);
            pooled_times[b] = 0.5 * (raw_times[i0] + raw_times[i1 - 1]);
            for f in 0..n_freqs {
                let mut m = f64::NEG_INFINITY;
                for t in i0..i1 {
                    m = m.max(cols_data[f * n_frames + t]);
                }
                pooled[f * target + b] = m;
            }
        }
        StftResult {
            times: pooled_times,
            freqs,
            grid: GridBuffer::from_vec(pooled, target),
        }
    } else {
        StftResult {
            times: raw_times,
            freqs,
            grid: GridBuffer::from_vec(cols_data, n_frames),
        }
    }
}

/// Frequency axis unit for [`crate::items::BodePlot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum FreqUnit {
    /// Frequency in Hertz (cycles per second).
    Hz,
    /// Angular frequency in radians per second ($\omega = 2\pi f$).
    #[default]
    RadPerSec,
}

/// Extracted closed-loop gain and phase stability margins.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct StabilityMargins {
    /// Gain margin in dB (`-mag_db` at the `-180°` phase crossover).
    pub gain_margin_db: Option<f64>,
    /// Phase crossover frequency where phase crosses `-180°`.
    pub phase_crossover_freq: Option<f64>,
    /// Phase margin in degrees (`180° + phase_deg` at the `0 dB` gain crossover).
    pub phase_margin_deg: Option<f64>,
    /// Gain crossover frequency where magnitude crosses `0 dB`.
    pub gain_crossover_freq: Option<f64>,
}

/// Computed Bode magnitude (dB), phase (deg), and stability margins.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct BodeData {
    /// Positive frequencies aligned with `mag_db` and `phase_deg`.
    pub freqs: Vec<f64>,
    /// Magnitude in decibels (`20 * log10(|H|)`).
    pub mag_db: Vec<f64>,
    /// Phase in degrees (unwrapped when configured).
    pub phase_deg: Vec<f64>,
    /// Extracted gain and phase margins.
    pub margins: StabilityMargins,
}

/// Unwraps a degree-valued phase vector so step jumps stay within `[-180°, +180°]`.
#[must_use]
pub fn unwrap_phase_deg(phases: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(phases.len());
    let mut prev_raw: Option<f64> = None;
    let mut offset = 0.0_f64;
    for &p in phases {
        if !p.is_finite() {
            out.push(f64::NAN);
            continue;
        }
        if let Some(pr) = prev_raw {
            let mut diff = p - pr;
            while diff > 180.0 {
                diff -= 360.0;
                offset -= 360.0;
            }
            while diff < -180.0 {
                diff += 360.0;
                offset += 360.0;
            }
        }
        prev_raw = Some(p);
        out.push(p + offset);
    }
    out
}

/// Evaluates a rational SISO continuous-time transfer function $H(s) = N(s)/D(s)$ at $s = j\omega$.
///
/// Polynomial coefficients `num` and `den` are ordered from highest power of $s$ to constant term
/// (matching MATLAB/SciPy convention: `[b_m, ..., b_1, b_0]`).
#[must_use]
pub fn eval_transfer_function(num: &[f64], den: &[f64], freqs_rad: &[f64]) -> Vec<(f64, f64)> {
    freqs_rad
        .iter()
        .map(|&w| {
            let n = eval_poly_jw(num, w);
            let d = eval_poly_jw(den, w);
            let denom = d.0 * d.0 + d.1 * d.1;
            if denom <= 1e-30 {
                (f64::NAN, f64::NAN)
            } else {
                (
                    (n.0 * d.0 + n.1 * d.1) / denom,
                    (n.1 * d.0 - n.0 * d.1) / denom,
                )
            }
        })
        .collect()
}

fn eval_poly_jw(coeffs: &[f64], w: f64) -> (f64, f64) {
    let mut re = 0.0;
    let mut im = 0.0;
    for &c in coeffs {
        // (re + i*im) * (0 + i*w) + c = (-im * w + c) + i*(re * w)
        let next_re = -im * w + c;
        let next_im = re * w;
        re = next_re;
        im = next_im;
    }
    (re, im)
}

/// Computes Bode magnitude (dB), phase (degrees), and gain/phase margins from complex response samples `H(jω)`.
#[must_use]
pub fn compute_bode(
    freqs: &[f64],
    response: &[(f64, f64)],
    unwrap_phase: bool,
    db_floor: f64,
) -> BodeData {
    let n = freqs.len().min(response.len());
    let min_amp = 10.0_f64.powf(db_floor / 20.0);

    let mut clean_freqs = Vec::with_capacity(n);
    let mut mag_db = Vec::with_capacity(n);
    let mut raw_phase = Vec::with_capacity(n);

    for i in 0..n {
        let f = freqs[i];
        let (re, im) = response[i];
        if !(f.is_finite() && f > 0.0 && re.is_finite() && im.is_finite()) {
            continue;
        }
        clean_freqs.push(f);
        let mag = re.hypot(im).max(min_amp);
        mag_db.push(20.0 * mag.log10());
        let mut deg = im.atan2(re).to_degrees();
        if deg > 0.0 {
            deg -= 360.0;
        }
        raw_phase.push(deg);
    }

    let phase_deg = if unwrap_phase {
        unwrap_phase_deg(&raw_phase)
    } else {
        raw_phase
    };

    let margins = extract_margins(&clean_freqs, &mag_db, &phase_deg);
    BodeData {
        freqs: clean_freqs,
        mag_db,
        phase_deg,
        margins,
    }
}

fn extract_margins(freqs: &[f64], mag_db: &[f64], phase_deg: &[f64]) -> StabilityMargins {
    let mut margins = StabilityMargins::default();
    if freqs.len() < 2 {
        return margins;
    }

    // Gain crossover: 0 dB crossing -> Phase Margin = 180 + phase (mod 360 shifted near [-180, 180]).
    for i in 0..(freqs.len() - 1) {
        let m0 = mag_db[i];
        let m1 = mag_db[i + 1];
        if (m0 >= 0.0 && m1 <= 0.0) || (m0 <= 0.0 && m1 >= 0.0) {
            let denom = m1 - m0;
            let t = if denom.abs() > 1e-12 {
                ((0.0 - m0) / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let w_gc = freqs[i] * (freqs[i + 1] / freqs[i]).powf(t);
            let p_gc = phase_deg[i] + t * (phase_deg[i + 1] - phase_deg[i]);
            margins.gain_crossover_freq = Some(w_gc);
            margins.phase_margin_deg = Some(180.0 + p_gc);
            break;
        }
    }

    // Phase crossover: -180 deg crossing -> Gain Margin = -mag_db.
    for i in 0..(freqs.len() - 1) {
        let p0 = phase_deg[i] + 180.0;
        let p1 = phase_deg[i + 1] + 180.0;
        if (p0 >= 0.0 && p1 <= 0.0) || (p0 <= 0.0 && p1 >= 0.0) {
            let denom = p1 - p0;
            let t = if denom.abs() > 1e-12 {
                (-p0 / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let w_pc = freqs[i] * (freqs[i + 1] / freqs[i]).powf(t);
            let m_pc = mag_db[i] + t * (mag_db[i + 1] - mag_db[i]);
            margins.phase_crossover_freq = Some(w_pc);
            margins.gain_margin_db = Some(-m_pc);
            break;
        }
    }

    margins
}
