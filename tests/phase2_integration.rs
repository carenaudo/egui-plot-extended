//! Integration tests for `egui_plot_ext` Phase 2 statistical & distribution suite.

#![cfg(feature = "stats")]

use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, Pos2, RawInput, Rect, vec2};
use egui_plot::{Orientation, Plot};
use egui_plot_ext::prelude::*;
use egui_plot_ext::stats::{
    compute_box_summary, compute_boxen, compute_ecdf, compute_histogram, compute_kaplan_meier,
    compute_kde_1d, compute_kde_2d, fit_regression, hdr_thresholds, normal_inv_cdf,
};

fn run_headless(mut build: impl FnMut(&mut egui::Ui)) -> egui::FullOutput {
    let ctx = egui::Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 500.0))),
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, &mut build);
    out.textures_delta.clear();
    out
}

fn synthetic_normal_samples(n: usize) -> Vec<f64> {
    // Deterministic Box-Muller via xorshift64*
    let mut s = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_u = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        out.push((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos());
    }
    out
}

#[test]
fn histogram_rules_normalization_and_rendering() {
    let data = synthetic_normal_samples(2_000);
    for rule in [
        BinRule::Auto,
        BinRule::FreedmanDiaconis,
        BinRule::Scott,
        BinRule::Sturges,
        BinRule::Rice,
        BinRule::Sqrt,
        BinRule::FixedCount(20),
    ] {
        let res = compute_histogram(&data, None, &rule, HistNorm::Density, false, false, 10_000);
        assert!(!res.heights.is_empty());
        let integral: f64 = res
            .edges
            .windows(2)
            .zip(&res.heights)
            .map(|(w, &h)| (w[1] - w[0]) * h)
            .sum();
        assert!((integral - 1.0).abs() < 1e-9, "integral={integral}");
    }

    // IQR == 0 fallback must not panic or divide by zero
    let constant_heavy = vec![1.0; 100];
    let fb = compute_histogram(&constant_heavy, None, &BinRule::Auto, HistNorm::Count, false, false, 10_000);
    assert!(!fb.heights.is_empty());

    // Log bins
    let pos: Vec<f64> = (1..=100).map(|i| i as f64).collect();
    let lb = compute_histogram(&pos, None, &BinRule::FixedCount(10), HistNorm::Probability, false, true, 10_000);
    assert!((lb.heights.iter().sum::<f64>() - 1.0).abs() < 1e-9);

    let s1: Arc<[f64]> = Arc::from(data);
    let s2: Arc<[f64]> = Arc::from(synthetic_normal_samples(1_000));
    let out = run_headless(|ui| {
        Plot::new("hist-suite").show(ui, |plot_ui| {
            plot_ui.histogram(
                Histogram::new("A", Arc::clone(&s1))
                    .series("B", Arc::clone(&s2), Color32::LIGHT_RED)
                    .multiple(HistMultiple::Dodge)
                    .element(HistElement::Bars),
            );
            plot_ui.histogram(
                Histogram::new("step", Arc::clone(&s1))
                    .element(HistElement::Step)
                    .norm(HistNorm::Density),
            );
            plot_ui.histogram(
                Histogram::new("poly", Arc::clone(&s2))
                    .element(HistElement::Poly),
            );
        });
    });
    assert!(!out.shapes.is_empty());
}

#[test]
fn fft_kde_million_samples_reflection_and_ridgeline_render() {
    let big = synthetic_normal_samples(1_000_000);
    let t0 = Instant::now();
    let res = compute_kde_1d(
        &big,
        None,
        KdeKernel::Gaussian,
        BandwidthRule::Silverman,
        1.0,
        3.0,
        None,
        false,
        512,
    );
    let elapsed = t0.elapsed();
    assert!(elapsed < std::time::Duration::from_millis(800), "took {elapsed:?}");
    let dx = res.x[1] - res.x[0];
    let area: f64 = res.density.iter().sum::<f64>() * dx;
    assert!((area - 1.0).abs() < 0.05, "area={area}");

    // Reflection clipping keeps support inside [0.0, 5.0] and normalized
    let pos: Vec<f64> = (0..1_000).map(|i| (i as f64 / 1_000.0) * 5.0).collect();
    let clipped = compute_kde_1d(
        &pos,
        None,
        KdeKernel::Epanechnikov,
        BandwidthRule::Scott,
        1.0,
        2.0,
        Some((0.0, 5.0)),
        false,
        256,
    );
    assert!(*clipped.x.first().unwrap() >= 0.0 && *clipped.x.last().unwrap() <= 5.0);

    // 2D KDE + HDR thresholds
    let x2 = synthetic_normal_samples(1_500);
    let y2 = synthetic_normal_samples(1_500);
    let k2 = compute_kde_2d(&x2, &y2, (48, 48), 1.0, 2.5);
    let hdr = hdr_thresholds(&k2.density, &[0.25, 0.5, 0.75]);
    assert_eq!(hdr.len(), 3);
    assert!(hdr[0] <= hdr[1] && hdr[1] <= hdr[2]);

    let g1: Arc<[f64]> = Arc::from(pos);
    let g2: Arc<[f64]> = Arc::from(x2);
    let out = run_headless(|ui| {
        Plot::new("kde-ridge").show(ui, |plot_ui| {
            plot_ui.kde_plot(KdePlot::new("kde", Arc::clone(&g2)).clip((-3.0, 3.0)));
            plot_ui.ridgeline_plot(
                RidgelinePlot::new("ridges")
                    .group("G1", Arc::clone(&g1), Color32::LIGHT_BLUE)
                    .group("G2", Arc::clone(&g2), Color32::LIGHT_GREEN),
            );
        });
    });
    assert!(!out.shapes.is_empty());
}

#[cfg(feature = "colormaps")]
#[test]
fn bivariate_hist2d_hexbin_and_kde2d_render() {
    let x: Arc<[f64]> = Arc::from(synthetic_normal_samples(4_000));
    let y: Arc<[f64]> = Arc::from(synthetic_normal_samples(4_000));

    let out = run_headless(|ui| {
        Plot::new("bivariate").show(ui, |plot_ui| {
            plot_ui.histogram_2d(
                Histogram2D::new("h2d", Arc::clone(&x), Arc::clone(&y))
                    .bins((24, 24))
                    .colormap(Colormap::Viridis),
            );
            plot_ui.hexbin(
                Hexbin::new("hex", &x, &y, (16, 16))
                    .colormap(Colormap::Plasma)
                    .edge_stroke((0.5, Color32::BLACK)),
            );
            plot_ui.kde_2d(
                Kde2D::new("k2d", Arc::clone(&x), Arc::clone(&y))
                    .grid_size((40, 40))
                    .hdr_levels(vec![0.25, 0.5, 0.8]),
            );
        });
    });
    assert!(!out.shapes.is_empty());
}

#[test]
fn ecdf_kaplan_meier_and_qq_accuracy_and_render() {
    let vals: Arc<[f64]> = Arc::from([1.0, 2.0, 2.0, 4.0, 5.0]);
    let ecdf = compute_ecdf(&vals, None, EcdfStat::Proportion, false, Some(0.05));
    assert_eq!(ecdf.x, vec![1.0, 2.0, 4.0, 5.0]);
    assert_eq!(ecdf.y, vec![0.2, 0.6, 0.8, 1.0]);
    assert!(ecdf.ci_low.is_some() && ecdf.ci_high.is_some());

    // Exact Kaplan-Meier hand check:
    // t=2 (event, 5 at risk -> 4/5 = 0.8), t=4 (censored, 4 at risk -> 3 remain), t=6 (event, 3 at risk -> 0.8 * 2/3)
    let times: Arc<[f64]> = Arc::from([2.0, 4.0, 6.0, 8.0, 10.0]);
    let events: Arc<[bool]> = Arc::from([true, false, true, false, true]);
    let km = compute_kaplan_meier(&times, &events, 1.96);
    assert!((km.survival[1] - 0.8).abs() < 1e-12);
    assert!((km.survival[2] - (0.8 * 2.0 / 3.0)).abs() < 1e-12);
    assert_eq!(km.censored_times, vec![4.0, 8.0]);

    // Acklam normal_inv_cdf accuracy check
    for &p in &[0.001, 0.025, 0.25, 0.5, 0.75, 0.975, 0.999] {
        let z = normal_inv_cdf(p);
        let back = 0.5 * (1.0 + erf_approx(z / std::f64::consts::SQRT_2));
        assert!((back - p).abs() < 1e-6, "p={p} z={z} back={back}");
    }

    let sample: Arc<[f64]> = Arc::from(synthetic_normal_samples(300));
    let out = run_headless(|ui| {
        Plot::new("ecdf-km-qq").show(ui, |plot_ui| {
            plot_ui.ecdf_plot(EcdfPlot::new("ecdf", Arc::clone(&vals)).dkw_alpha(0.05));
            plot_ui.survival_plot(SurvivalPlot::new("km", Arc::clone(&times), Arc::clone(&events)));
            plot_ui.qq_plot(QqPlot::new("qq", Arc::clone(&sample)));
        });
    });
    assert!(!out.shapes.is_empty());
}

fn erf_approx(x: f64) -> f64 {
    let sign = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    sign * y
}

#[test]
fn categorical_box_bar_violin_raincloud_boxen_swarm_point_render() {
    let g1: Arc<[f64]> = Arc::from(vec![1.0, 2.0, 2.5, 3.0, 3.2, 3.5, 4.0, 12.0]);
    let g2: Arc<[f64]> = Arc::from(synthetic_normal_samples(200));

    let bsum = compute_box_summary(&g1, 1.5).unwrap();
    assert_eq!(bsum.fliers, vec![12.0]);

    let boxen = compute_boxen(&g2, BoxenDepthRule::Trustworthy).unwrap();
    assert!(boxen.levels.len() >= 3);

    // Swarm offset overlap guarantee: all placed points separated by >= 2 * r_px in screen space
    let swarm_vals = vec![1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.5, 1.51];
    let r_px = 4.0_f32;
    let sy = 50.0_f64;
    let sx = 100.0_f64;
    let offs = compute_swarm_offsets(&swarm_vals, r_px, sy, sx, 0.45);
    for i in 0..swarm_vals.len() {
        for j in (i + 1)..swarm_vals.len() {
            let dx = (offs[i] - offs[j]) * sx;
            let dy = (swarm_vals[i] - swarm_vals[j]) * sy;
            let dist = (dx * dx + dy * dy).sqrt();
            assert!(
                dist >= (2.0 * r_px as f64) - 0.05,
                "swarm overlap at ({i},{j}): dist={dist}"
            );
        }
    }

    let out = run_headless(|ui| {
        Plot::new("categorical").show(ui, |plot_ui| {
            plot_ui.box_plot_ext(
                BoxPlotExt::new("boxes")
                    .group(0.0, Arc::clone(&g1))
                    .group(1.0, Arc::clone(&g2))
                    .notch(true)
                    .show_mean(true),
            );
            plot_ui.bar_chart_ext(
                BarChartExt::new()
                    .estimator(BarEstimator::Mean)
                    .error(BarError::BootstrapCi {
                        level: 0.95,
                        n_boot: 100,
                        seed: 42,
                    })
                    .series("T1", Color32::LIGHT_BLUE, vec![(0.0, Arc::clone(&g1))])
                    .series("T2", Color32::LIGHT_RED, vec![(0.0, Arc::clone(&g2))]),
            );
            plot_ui.violin_plot(
                ViolinPlot::new("violins")
                    .split_group(
                        2.0,
                        Arc::clone(&g1),
                        Color32::LIGHT_BLUE,
                        Arc::clone(&g2),
                        Color32::GOLD,
                    )
                    .inner(ViolinInner::Quartiles),
            );
            plot_ui.raincloud_plot(
                RaincloudPlot::new("rain")
                    .orientation(Orientation::Horizontal)
                    .group(3.5, Arc::clone(&g2), Color32::LIGHT_GREEN),
            );
            plot_ui.boxen_plot(
                BoxenPlot::new("boxen").group(4.5, Arc::clone(&g2), Color32::LIGHT_BLUE),
            );
            plot_ui.swarm_plot(
                SwarmPlot::new("swarm")
                    .group(5.5, Arc::from(swarm_vals.clone()), Color32::from_rgb(240, 230, 140)),
            );
            plot_ui.point_plot(
                PointPlot::new()
                    .series("P", Color32::RED, vec![(0.0, Arc::clone(&g1)), (1.0, Arc::clone(&g2))]),
            );
        });
    });
    assert!(!out.shapes.is_empty());
}

#[test]
fn regression_models_recover_truth_and_render() {
    // 1. OLS linear recovery: y = 2*x + 1
    let x: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
    let y_lin: Vec<f64> = x.iter().map(|&v| 2.0 * v + 1.0).collect();
    let ols = fit_regression(&x, &y_lin, RegMethod::Ols, 50, Some(0.95)).unwrap();
    assert!((ols.eval_y[0] - 1.0).abs() < 1e-9);
    assert!((ols.eval_y[49] - (2.0 * 4.9 + 1.0)).abs() < 1e-9);
    assert!(ols.r_squared.unwrap() > 0.9999);

    // 2. Polynomial quadratic recovery: y = x^2 - 3*x + 2
    let y_quad: Vec<f64> = x.iter().map(|&v| v * v - 3.0 * v + 2.0).collect();
    let poly = fit_regression(&x, &y_quad, RegMethod::Polynomial(2), 50, None).unwrap();
    assert!((poly.eval_y[25] - (2.5 * 2.5 - 3.0 * 2.5 + 2.0)).abs() < 1e-6);

    // 3. Robust Huber resists extreme outlier
    let mut y_out = y_lin.clone();
    y_out[25] = 5_000.0;
    let huber = fit_regression(
        &x,
        &y_out,
        RegMethod::RobustHuber {
            delta: 1.345,
            max_iter: 20,
        },
        50,
        None,
    )
    .unwrap();
    assert!((huber.eval_y[25] - (2.0 * x[25] + 1.0)).abs() < 1.0);

    // 4. Logistic binary fit
    let y_bin: Vec<f64> = x.iter().map(|&v| if v > 2.5 { 1.0 } else { 0.0 }).collect();
    let logit = fit_regression(&x, &y_bin, RegMethod::Logistic { max_iter: 30 }, 50, Some(0.95)).unwrap();
    assert!(logit.eval_y[0] < 0.1 && logit.eval_y[49] > 0.9);

    // 5. LOESS smooth fit
    let loess = fit_regression(
        &x,
        &y_quad,
        RegMethod::Loess {
            span: 0.4,
            degree: 2,
        },
        50,
        None,
    )
    .unwrap();
    assert!((loess.eval_y[25] - y_quad[25]).abs() < 0.15);

    let ax: Arc<[f64]> = Arc::from(x);
    let ay: Arc<[f64]> = Arc::from(y_quad);
    let out = run_headless(|ui| {
        Plot::new("reg-resid").show(ui, |plot_ui| {
            plot_ui.reg_plot(
                RegPlot::new("poly", Arc::clone(&ax), Arc::clone(&ay))
                    .method(RegMethod::Polynomial(2))
                    .x_bins(Some(10)),
            );
            plot_ui.residual_plot(
                ResidualPlot::new("resid", Arc::clone(&ax), Arc::clone(&ay))
                    .standardized(true)
                    .lowess(true),
            );
        });
    });
    assert!(!out.shapes.is_empty());
}
