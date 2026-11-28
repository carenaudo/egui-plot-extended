//! Integration tests for `egui_plot_ext` Phase 1 scales, secondary axes, `*Ext` items, and derived 2D items.

use std::sync::Arc;
#[cfg(feature = "colormaps")]
use std::time::Instant;

use egui::{Color32, Pos2, RawInput, Rect, vec2};
#[cfg(feature = "colormaps")]
use egui::pos2;
use egui_plot::{MarkerShape, Orientation, Plot};
#[cfg(feature = "colormaps")]
use egui_plot::{PlotBounds, PlotPoint, PlotTransform};
use egui_plot_ext::prelude::*;
use egui_plot_ext::scales::{axis_formatter_for_scale, grid_spacer_for_scale};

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

#[test]
fn axis_scales_round_trip_and_format_ticks() {
    let scales = [
        (AxisScale::Linear, 42.5),
        (AxisScale::log10(), 1000.0),
        (AxisScale::log2(), 64.0),
        (AxisScale::ln(), 7.5),
        (AxisScale::symlog10(0.5), -25.0),
        (AxisScale::symlog10(0.5), 0.1),
        (AxisScale::Logit, 0.8),
        (AxisScale::Sqrt, 49.0),
        (AxisScale::DateTime, 1_700_000_000.0),
    ];

    for (scale, val) in scales {
        let u = scale.forward(val).expect("valid forward");
        let back = scale.inverse(u);
        assert!((back - val).abs() < 1e-6, "roundtrip failed for {scale:?}");
        let _ = scale.format_tick(u, 1.0);
        let _ = scale.format_coordinate(u);
    }

    assert_eq!(AxisScale::log10().forward(0.0), None);
    assert_eq!(AxisScale::log10().forward(-3.0), None);
    assert_eq!(AxisScale::Logit.forward(0.0), None);
    assert_eq!(AxisScale::Logit.forward(1.0), None);

    let cat = AxisScale::categorical(["Alpha", "Beta", "Gamma"]);
    assert_eq!(cat.format_tick(1.0, 1.0), "Beta");
    assert_eq!(cat.format_tick(1.3, 1.0), "");

    let dt = AxisScale::DateTime.format_tick(1_700_000_000.0, 86_400.0);
    assert!(dt.starts_with("2023-11-"));

    let spacer = grid_spacer_for_scale(AxisScale::log10());
    let marks = spacer(egui_plot::GridInput {
        bounds: (-1.0, 3.0),
        base_step_size: 0.05,
    });
    assert!(!marks.is_empty());
    let fmt = axis_formatter_for_scale(AxisScale::log10());
    assert!(!fmt(marks[0], &(-1.0..=3.0)).is_empty());
}

#[test]
fn secondary_axis_and_plot_ext_render() {
    let sec_y = SecondaryAxis::new((0.0, 100.0), (0.0, 1.0))
        .scale(AxisScale::Linear)
        .label("Ratio");
    assert!((sec_y.to_primary(0.5).unwrap() - 50.0).abs() < 1e-12);
    assert!((sec_y.from_primary(25.0) - 0.25).abs() < 1e-12);

    let x_raw = [1.0, 10.0, 100.0, 1000.0];
    let x_log = AxisScale::log10().transform_slice(&x_raw);
    let y_prim = [10.0, 35.0, 70.0, 95.0];
    let sec_series = sec_y.map_y_series(&x_log, &[0.1, 0.4, 0.7, 0.9]);

    let out = run_headless(|ui| {
        let plot = PlotExt::new("log_and_sec")
            .x_scale(AxisScale::log10())
            .y_scale(AxisScale::Linear)
            .x_label("Frequency [Hz]")
            .y_label("Amplitude")
            .secondary_y(sec_y.clone())
            .configure(|p| p.legend(Legend::default()));
        #[cfg(feature = "colormaps")]
        let plot = plot.colorbar(
            Colorbar::new(Colormap::Viridis, 0.0, 100.0).title("Temp"),
            ColorbarOrientation::Vertical,
        );
        plot.show(ui, |plot_ui| {
            plot_ui.line_ext(LineExt::from_vecs("primary", x_log.clone(), y_prim.to_vec()));
            plot_ui.line_ext(LineExt::new("secondary", sec_series.clone()).color(Color32::RED));
        });
    });
    assert!(!out.shapes.is_empty());
}

#[cfg(feature = "colormaps")]
#[test]
fn heatmap_ext_caches_texture_supports_o1_hover_and_culls_annotations() {
    let rows = 512;
    let cols = 512;
    let mut vals = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            vals[r * cols + c] = if r == 0 && c == 0 {
                f64::NAN
            } else {
                (r + c) as f64
            };
        }
    }
    let grid = GridBuffer::from_vec(vals, cols);
    assert_eq!(grid.get(10, 20), Some(30.0));

    let ctx = egui::Context::default();
    let input = || RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 500.0))),
        ..Default::default()
    };

    for frame in 0..2 {
        let t0 = Instant::now();
        let mut out = ctx.run_ui(input(), |ui| {
            Plot::new("heatmap-test").show(ui, |plot_ui| {
                plot_ui.heatmap_ext(
                    HeatmapExt::new("matrix", grid.clone())
                        .colormap(Colormap::Plasma)
                        .annotations(AnnotMode::Auto {
                            min_tile_px: vec2(24.0, 16.0),
                        })
                        .id("hm_512"),
                );
            });
        });
        out.textures_delta.clear();
        assert!(!out.shapes.is_empty());
        if frame == 1 {
            assert!(t0.elapsed() < std::time::Duration::from_millis(250));
        }
    }
    assert_eq!(HeatmapExt::texture_rebuilds(&ctx, "hm_512"), Some(1));

    // Verify O(1) find_closest arithmetic
    let hm = HeatmapExt::new("small", GridBuffer::from_vec(vec![1.0, 2.0, 3.0, 4.0], 2));
    let tf = PlotTransform::new(
        Rect::from_min_max(Pos2::ZERO, pos2(200.0, 200.0)),
        PlotBounds::from_min_max([0.0, 0.0], [2.0, 2.0]),
        false,
    );
    let pos = tf.position_from_point(&PlotPoint::new(1.5, 0.5));
    let closest = egui_plot::PlotItem::find_closest(&hm, pos, &tf).expect("tile hit");
    assert_eq!(closest.index, 1);
}

#[test]
fn points_ext_and_density_scatter_render() {
    let n = 50_000;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
    let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
    let buf = SeriesBuffer::from_vecs(x.clone(), y.clone());

    let out = run_headless(|ui| {
        Plot::new("points-ext").show(ui, |plot_ui| {
            plot_ui.points_ext(
                PointsExt::new("uniform", buf.clone())
                    .shape(MarkerShape::Diamond)
                    .radius(2.5),
            );
            let small = PointsExt::from_vecs("bubbles", vec![1.0, 2.0, 3.0], vec![0.2, 0.5, 0.8])
                .size_values(&[10.0, 40.0, 90.0], 2.0, 8.0)
                .shape(MarkerShape::Circle);
            #[cfg(feature = "colormaps")]
            let small = small.color_values(
                &[0.0, 0.5, 1.0],
                Colormap::Viridis,
                &ColorNorm::Linear {
                    vmin: 0.0,
                    vmax: 1.0,
                },
            );
            plot_ui.points_ext(small);

            #[cfg(feature = "colormaps")]
            plot_ui.density_scatter(
                DensityScatter::new("density", buf.clone())
                    .colormap(Colormap::Inferno)
                    .transfer(TransferFn::Log1p)
                    .id("ds_50k"),
            );
        });
    });
    assert!(!out.shapes.is_empty());
}

#[test]
fn polygon_ext_triangulates_concave_and_holed_shapes_with_exact_area() {
    use egui_plot_ext::items::triangulate_polygon;

    // L-shaped concave polygon: 2x2 square missing top-right 1x1 quadrant => area = 3.0
    let l_shape = vec![
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
    ];
    let (verts, idx) = triangulate_polygon(&l_shape, &[]);
    assert_eq!(idx.len(), (6 - 2) * 3);
    let area: f64 = idx
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            let a = verts[t[0] as usize];
            let b = verts[t[1] as usize];
            let c = verts[t[2] as usize];
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
        })
        .sum();
    assert!((area - 3.0).abs() < 1e-9, "got area {area}");

    // 4x4 outer square with 2x2 centered hole => area = 16 - 4 = 12.0
    let outer = vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
    let hole = vec![[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]];
    let (hverts, hidx) = triangulate_polygon(&outer, std::slice::from_ref(&hole));
    assert!(!hidx.is_empty());
    let harea: f64 = hidx
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            let a = hverts[t[0] as usize];
            let b = hverts[t[1] as usize];
            let c = hverts[t[2] as usize];
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
        })
        .sum();
    assert!((harea - 12.0).abs() < 1e-9, "got hole area {harea}");

    let out = run_headless(|ui| {
        Plot::new("poly-ext").show(ui, |plot_ui| {
            plot_ui.polygon_ext(
                PolygonExt::with_holes("donut_square", outer.clone(), vec![hole.clone()])
                    .fill_color(Color32::from_rgba_unmultiplied(40, 140, 220, 120)),
            );
        });
    });
    assert!(!out.shapes.is_empty());
}

#[test]
fn filled_area_step_stacked_confidence_errorbars_abline_and_rug_render() {
    let x: Arc<[f64]> = Arc::from([0.0, 1.0, 2.0, 3.0, 4.0]);
    let lo: Arc<[f64]> = Arc::from([0.5, 1.2, f64::NAN, 0.8, 0.2]);
    let hi: Arc<[f64]> = Arc::from([1.5, 0.4, f64::NAN, 1.8, 2.0]);
    let y1: Arc<[f64]> = Arc::from([1.0, 2.0, 1.5, 2.5, 3.0]);
    let y2: Arc<[f64]> = Arc::from([0.5, 1.0, 1.5, 1.0, 0.5]);

    let obs_x = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let obs_y = [1.0, 1.2, 0.8, 2.0, 2.4, 1.6, 1.5, 1.9, 1.1];

    let out = run_headless(|ui| {
        Plot::new("phase1-suite").show(ui, |plot_ui| {
            plot_ui.filled_area_ext(
                FilledAreaExt::new("crossing", Arc::clone(&x), Arc::clone(&lo), Arc::clone(&hi))
                    .fill_color(Color32::from_rgba_unmultiplied(0, 180, 100, 90))
                    .fill_below_color(Color32::from_rgba_unmultiplied(220, 60, 60, 90))
                    .orientation(Orientation::Vertical),
            );
            plot_ui.step_line(
                StepLine::new("steps", SeriesBuffer::from_arcs(Arc::clone(&x), Arc::clone(&y1)))
                    .step_where(StepWhere::Mid)
                    .fill_to(0.0),
            );
            plot_ui.stacked_area(
                StackedArea::new(Arc::clone(&x))
                    .baseline(StackBaseline::Normalized)
                    .layer("L1", Arc::clone(&y1), Color32::from_rgba_unmultiplied(50, 120, 200, 120))
                    .layer("L2", Arc::clone(&y2), Color32::from_rgba_unmultiplied(220, 130, 40, 120)),
            );
            plot_ui.confidence_line(
                ConfidenceLine::from_observations(
                    "mean_ci",
                    &obs_x,
                    &obs_y,
                    Estimator::Mean,
                    ErrorMethod::StdErr,
                )
                .color(Color32::LIGHT_GREEN),
            );
            for style in [
                ErrorBarStyle::Whisker,
                ErrorBarStyle::RangeBar,
                ErrorBarStyle::Crossbar,
                ErrorBarStyle::PointRange,
            ] {
                plot_ui.error_bars(
                    ErrorBars::new("err", SeriesBuffer::from_arcs(Arc::clone(&x), Arc::clone(&y1)))
                        .y_err(Arc::from([0.2, 0.3, 0.2, 0.4, 0.1]))
                        .x_err(Arc::from([0.1, 0.1, 0.1, 0.1, 0.1]))
                        .style(style),
                );
            }
            plot_ui.ab_line(AbLine::new("trend", 0.5, 0.25).color(Color32::YELLOW));
            plot_ui.rug_plot(RugPlot::new("rug", Arc::clone(&x)).side(RugSide::Bottom));
        });
    });
    assert!(!out.shapes.is_empty());
}
