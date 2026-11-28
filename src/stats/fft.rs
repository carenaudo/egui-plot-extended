use std::f64::consts::PI;

/// Iterative in-place radix-2 Cooley-Tukey FFT on a power-of-two slice `(re, im)`.
pub(crate) fn fft_in_place(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        let (wlen_sin, wlen_cos) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut w_re, mut w_im) = (1.0, 0.0);
            for k in 0..half {
                let (u_re, u_im) = buf[start + k];
                let (v_re_raw, v_im_raw) = buf[start + k + half];
                let v_re = v_re_raw * w_re - v_im_raw * w_im;
                let v_im = v_re_raw * w_im + v_im_raw * w_re;
                buf[start + k] = (u_re + v_re, u_im + v_im);
                buf[start + k + half] = (u_re - v_re, u_im - v_im);
                let next_re = w_re * wlen_cos - w_im * wlen_sin;
                let next_im = w_re * wlen_sin + w_im * wlen_cos;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for (re, im) in buf.iter_mut() {
            *re *= inv_n;
            *im *= inv_n;
        }
    }
}

/// Linearly convolves `signal` with a centered `kernel_centered` via radix-2 FFT,
/// returning `signal.len()` samples aligned at `kernel_centered.len() / 2`.
pub(crate) fn convolve_real_fft(signal: &[f64], kernel_centered: &[f64]) -> Vec<f64> {
    let n = signal.len();
    let k = kernel_centered.len();
    if n == 0 || k == 0 {
        return vec![0.0; n];
    }
    let fft_len = (n + k - 1).next_power_of_two();
    let mut a = vec![(0.0, 0.0); fft_len];
    let mut b = vec![(0.0, 0.0); fft_len];
    for (i, &v) in signal.iter().enumerate() {
        a[i].0 = v;
    }
    for (i, &v) in kernel_centered.iter().enumerate() {
        b[i].0 = v;
    }
    fft_in_place(&mut a, false);
    fft_in_place(&mut b, false);
    for (ai, bi) in a.iter_mut().zip(b.iter()) {
        let re = ai.0 * bi.0 - ai.1 * bi.1;
        let im = ai.0 * bi.1 + ai.1 * bi.0;
        *ai = (re, im);
    }
    fft_in_place(&mut a, true);

    let offset = k / 2;
    (0..n).map(|i| a[i + offset].0.max(0.0)).collect()
}
