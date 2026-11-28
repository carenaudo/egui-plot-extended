//! Integration tests for `egui_plot_ext` Phase 0 primitives.

use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, Pos2, RawInput, Rect, vec2};
use egui_plot::{Line, LineStyle, Plot, PlotPoints};
use egui_plot_ext::data::{
    OhlcBar, PlotCache, SeriesBuffer, ViewKey, decimate_line, decimate_ohlc, decimate_scatter,
    decimate_step,
};
use egui_plot_ext::ext::PlotUiExt;
use egui_plot_ext::items::LineExt;

#[test]
fn side_by_side_egui_plot_line_and_line_ext_render_without_panic() {
    let n = 100_000;
    let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
    let mut y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
    // Inject NaN gaps that would otherwise trip naive finite clipping.
    y[25_000] = f64::NAN;
    y[75_000] = f64::INFINITY;

    let buf = SeriesBuffer::from_vecs(x, y);

    let ctx = egui::Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(640.0, 400.0))),
        ..Default::default()
    };

    let mut output = ctx.run_ui(input, |ui| {
        Plot::new("side-by-side").show(ui, |plot_ui| {
            // Original egui_plot::Line
            let baseline = PlotPoints::from_iter([[0.0, 0.0], [1000.0, 0.0]]);
            plot_ui.line(Line::new("baseline", baseline).color(Color32::GRAY));

            // Extended LineExt via PlotUiExt (zero-copy Arc clone of SeriesBuffer)
            let line_ext = LineExt::new("extended", buf.clone())
                .color(Color32::LIGHT_BLUE)
                .width(2.0)
                .style(LineStyle::Dashed { length: 8.0 });
            plot_ui.line_ext(line_ext);
        });
    });
    output.textures_delta.clear();
    assert!(!output.shapes.is_empty());
}

#[test]
fn million_point_decimation_keeps_spikes_and_stays_fast() {
    let n = 1_000_000;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut y: Vec<f64> = x.iter().map(|v| (v / 1000.0).sin()).collect();
    y[500_123] = 50.0;
    y[700_456] = -50.0;

    let start = Instant::now();
    let pts = decimate_line(&x, &y, true, 0.0, n as f64, 1000);
    let elapsed = start.elapsed();

    assert!(elapsed < std::time::Duration::from_millis(500), "took {elapsed:?}");
    assert!(pts.len() <= 4 * 1000 + 64, "got {} pts", pts.len());
    assert!(pts.iter().any(|p| p[1] == 50.0));
    assert!(pts.iter().any(|p| p[1] == -50.0));
}

#[test]
fn step_ohlc_and_scatter_lod_preserve_semantics() {
    // Step LOD on > DIRECT_POINTS preserves envelope and bounds
    let n = 30_000;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut y = vec![0.0; n];
    y[15_000] = 42.0;
    let step_pts = decimate_step(&x, &y, true, 0.0, n as f64, 400);
    assert!(step_pts.iter().any(|p| p[1] == 42.0));
    assert!(step_pts.len() < n);

    // OHLC LOD preserves open=first, high=max, low=min, close=last
    let bars: Vec<OhlcBar> = (0..100)
        .map(|i| OhlcBar {
            x: i as f64,
            open: 10.0 + i as f64,
            high: if i == 42 { 999.0 } else { 20.0 + i as f64 },
            low: if i == 17 { -50.0 } else { 5.0 + i as f64 },
            close: 12.0 + i as f64,
        })
        .collect();
    let merged = decimate_ohlc(&bars, 0.0, 99.0, 4);
    assert!(merged.len() <= 4);
    assert_eq!(merged[0].open, 10.0);
    assert!(merged.iter().any(|b| b.high == 999.0));
    assert!(merged.iter().any(|b| b.low == -50.0));
    assert_eq!(merged.last().unwrap().close, 111.0);

    // Scatter cell decimation keeps one per cell + bounds
    let sx: Vec<f64> = (0..30_000).map(|i| (i % 200) as f64).collect();
    let sy: Vec<f64> = (0..30_000).map(|i| (i / 200) as f64).collect();
    let spts = decimate_scatter(&sx, &sy, None, [0.0, 199.0, 0.0, 149.0], [50, 40]);
    assert!(spts.len() <= 50 * 40 + 2);
}

#[test]
fn plot_cache_hits_on_repeated_key_and_misses_on_update() {
    let mut buf = SeriesBuffer::from_vecs(vec![0.0, 1.0], vec![1.0, 2.0]);
    let mut cache: PlotCache<usize> = PlotCache::new();
    let key1 = ViewKey::new(buf.generation(), [0.0, 1.0, 0.0, 2.0], [800, 600]);
    assert_eq!(*cache.get_or_compute(key1, || 10), 10);
    assert_eq!(*cache.get_or_compute(key1, || 99), 10);
    assert_eq!((cache.hits(), cache.misses()), (1, 1));

    buf.update(Arc::from([0.0, 1.0]), Arc::from([1.0, 3.0]));
    let key2 = ViewKey::new(buf.generation(), [0.0, 1.0, 0.0, 3.0], [800, 600]);
    assert_eq!(*cache.get_or_compute(key2, || 20), 20);
    assert_eq!((cache.hits(), cache.misses()), (1, 2));
}

#[cfg(feature = "colormaps")]
#[test]
fn colormaps_norms_and_colorbar_widget_render() {
    use egui_plot_ext::color::{ColorNorm, Colorbar, ColorbarOrientation, Colormap};

    assert_eq!(Colormap::Viridis.sample(f64::NAN), Color32::TRANSPARENT);
    assert_ne!(Colormap::Viridis.sample(0.0), Colormap::Viridis.sample(1.0));
    assert_eq!(Colormap::Turbo.lut(16).len(), 16);

    let log_norm = ColorNorm::Log {
        vmin: 1.0,
        vmax: 100.0,
    };
    assert_eq!(log_norm.normalize(0.0), None);
    assert_eq!(log_norm.normalize(-5.0), None);
    assert!((log_norm.normalize(10.0).unwrap() - 0.5).abs() < 1e-12);

    let two_slope = ColorNorm::TwoSlope {
        vmin: -10.0,
        vcenter: 0.0,
        vmax: 20.0,
    };
    assert!((two_slope.normalize(0.0).unwrap() - 0.5).abs() < 1e-12);
    assert!((two_slope.normalize(10.0).unwrap() - 0.75).abs() < 1e-12);

    let ctx = egui::Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(400.0, 400.0))),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| {
        ui.add(Colorbar::new(Colormap::Viridis, 0.0, 100.0).title("Intensity"));
        ui.add(
            Colorbar::with_norm(Colormap::Coolwarm, two_slope.clone())
                .orientation(ColorbarOrientation::Horizontal)
                .length(180.0),
        );
    });
    output.textures_delta.clear();
    assert!(!output.shapes.is_empty());
}
