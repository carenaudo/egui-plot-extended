//! Headless benchmark suite comparing `egui_plot_ext` against stock `egui_plot` (`0.38`)
//! on equivalent 2D items and measuring headless `800x500` PNG export times for cross-language
//! comparison.
//!
//! Run all benchmarks:
//! `cargo run --release --example bench_compare --features export-png,plot3d-wgpu`
//!
//! Options:
//! - `--mode egui-plot | export | plot3d | all` (default: `all`)
//! - `--dump-3d-verify` to write `benchmarks/out/verify_3d_{cpu,gpu}.png`
//! - `--json <path>` to write structured JSON results

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, Pos2, RawInput, Rect, vec2};
use egui_plot::{
    Arrows, Bar, BarChart, BoxElem, BoxPlot, BoxSpread, FilledArea, Heatmap, Line, Plot,
    PlotBounds, PlotPoint, PlotPoints, Points, Polygon,
};
use egui_plot_ext::plot3d::Camera3D;
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    EguiPlot,
    Export,
    Plot3d,
    All,
}

#[derive(Clone)]
struct FrameStats {
    cold_ms: f64,
    steady_median_ms: f64,
    steady_p95_ms: f64,
    pan_median_ms: f64,
    pan_p95_ms: f64,
    steady_shapes: usize,
    steady_triangles: usize,
    iters: usize,
}

struct EguiPlotPairResult {
    id: &'static str,
    description: &'static str,
    egui_plot: FrameStats,
    egui_plot_ext: FrameStats,
}

struct ExportResult {
    id: &'static str,
    description: &'static str,
    first_ms: f64,
    warm_median_ms: f64,
    warm_min_ms: f64,
    png_bytes: usize,
    iters: usize,
}

struct Plot3dCompareResult {
    id: &'static str,
    description: &'static str,
    tris_estimate: usize,
    cpu_rgba_ms: f64,
    gpu_rgba_ms: Option<f64>,
    cpu_png_ms: f64,
    gpu_png_ms: Option<f64>,
    used_gpu: bool,
    iters: usize,
}

fn percentile_ms(samples: &mut [f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(f64::total_cmp);
    let idx = ((samples.len() - 1) as f64 * q).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

fn synthetic_normal(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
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

fn run_headless_frame(
    ctx: &egui::Context,
    screen: Rect,
    plot_id: &str,
    bounds: Option<PlotBounds>,
    add_items: &mut dyn FnMut(&mut egui_plot::PlotUi<'_>),
) -> (f64, usize, usize) {
    let input = RawInput {
        screen_rect: Some(screen),
        ..Default::default()
    };
    let t0 = Instant::now();
    let mut output = ctx.run_ui(input, |ui| {
        Plot::new(plot_id).show(ui, |plot_ui| {
            if let Some(b) = bounds {
                plot_ui.set_plot_bounds(b);
            }
            add_items(plot_ui);
        });
    });
    output.textures_delta.clear();
    let shapes = output.shapes.len();
    let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
    let mut triangles = 0usize;
    for cp in &primitives {
        if let egui::epaint::Primitive::Mesh(mesh) = &cp.primitive {
            triangles += mesh.indices.len() / 3;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    black_box(primitives);
    (elapsed_ms, shapes, triangles)
}

fn measure_plot_item(
    plot_id: &str,
    base_bounds: PlotBounds,
    mut add_items: impl FnMut(&mut egui_plot::PlotUi<'_>),
) -> FrameStats {
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 600.0));
    let dx = (base_bounds.max()[0] - base_bounds.min()[0]).abs().max(1.0);
    let min_x = base_bounds.min()[0];
    let max_x = base_bounds.max()[0];
    let min_y = base_bounds.min()[1];
    let max_y = base_bounds.max()[1];

    // Steady-state measurement (fixed bounds, warmed context).
    let steady_ctx = egui::Context::default();
    let (cold_ms, steady_shapes, steady_triangles) =
        run_headless_frame(&steady_ctx, screen, plot_id, Some(base_bounds), &mut add_items);
    // Second prime so PlotMemory lock-in and PlotBounds are stable before timing.
    let (_, steady_shapes_2, steady_tris_2) =
        run_headless_frame(&steady_ctx, screen, plot_id, Some(base_bounds), &mut add_items);
    let steady_shapes = steady_shapes_2.max(steady_shapes);
    let steady_triangles = steady_tris_2.max(steady_triangles);

    let iters = if cold_ms > 180.0 {
        3
    } else if cold_ms > 40.0 {
        7
    } else {
        15
    };

    let mut steady_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let (ms, _, _) =
            run_headless_frame(&steady_ctx, screen, plot_id, Some(base_bounds), &mut add_items);
        steady_samples.push(ms);
    }

    // Pan/zoom measurement (bounds shifted each frame to trigger viewport updates).
    let pan_ctx = egui::Context::default();
    let _ = run_headless_frame(&pan_ctx, screen, plot_id, Some(base_bounds), &mut add_items);
    let mut pan_samples = Vec::with_capacity(iters);
    for i in 0..iters {
        let shift = dx * 0.0025 * (i as f64 + 1.0);
        let zoom = 1.0 + 0.01 * ((i % 3) as f64);
        let shifted = PlotBounds::from_min_max(
            [min_x + shift, min_y * zoom],
            [max_x * zoom + shift, max_y * zoom],
        );
        let (ms, _, _) =
            run_headless_frame(&pan_ctx, screen, plot_id, Some(shifted), &mut add_items);
        pan_samples.push(ms);
    }

    let mut steady_p95_buf = steady_samples.clone();
    let mut pan_p95_buf = pan_samples.clone();

    FrameStats {
        cold_ms,
        steady_median_ms: percentile_ms(&mut steady_samples, 0.5),
        steady_p95_ms: percentile_ms(&mut steady_p95_buf, 0.95),
        pan_median_ms: percentile_ms(&mut pan_samples, 0.5),
        pan_p95_ms: percentile_ms(&mut pan_p95_buf, 0.95),
        steady_shapes,
        steady_triangles,
        iters,
    }
}

fn bench_egui_plot_vs_ext() -> Vec<EguiPlotPairResult> {
    let mut out = Vec::new();

    // 1. Line 100k
    {
        let n = 100_000usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.001).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&v| (v * 0.7).sin() + 0.35 * (v * 7.3).cos())
            .collect();
        let pp: Vec<PlotPoint> = x.iter().zip(&y).map(|(&a, &b)| PlotPoint::new(a, b)).collect();
        let buf = SeriesBuffer::from_vecs(x, y);
        let bounds = PlotBounds::from_min_max([0.0, -1.6], [100.0, 1.6]);

        let stock = measure_plot_item("line_100k_stock", bounds, |plot_ui| {
            plot_ui.line(Line::new("stock", PlotPoints::Owned(pp.clone())));
        });
        let ext = measure_plot_item("line_100k_ext", bounds, |plot_ui| {
            plot_ui.line_ext(LineExt::new("ext", buf.clone()));
        });
        out.push(EguiPlotPairResult {
            id: "line_100k",
            description: "Polyline 100,000 points",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 2. Line 1M
    {
        let n = 1_000_000usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.0001).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&v| (v * 0.5).sin() + 0.4 * (v * 6.1).cos())
            .collect();
        let pp: Vec<PlotPoint> = x.iter().zip(&y).map(|(&a, &b)| PlotPoint::new(a, b)).collect();
        let buf = SeriesBuffer::from_vecs(x, y);
        let bounds = PlotBounds::from_min_max([0.0, -1.6], [100.0, 1.6]);

        let stock = measure_plot_item("line_1m_stock", bounds, |plot_ui| {
            plot_ui.line(Line::new("stock", PlotPoints::Owned(pp.clone())));
        });
        let ext = measure_plot_item("line_1m_ext", bounds, |plot_ui| {
            plot_ui.line_ext(LineExt::new("ext", buf.clone()));
        });
        out.push(EguiPlotPairResult {
            id: "line_1m",
            description: "Polyline 1,000,000 points",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 3. Points 100k
    {
        let n = 100_000usize;
        let x = synthetic_normal(n, 0x1111_2222_3333_4444);
        let y = synthetic_normal(n, 0x5555_6666_7777_8888);
        let pp: Vec<PlotPoint> = x.iter().zip(&y).map(|(&a, &b)| PlotPoint::new(a, b)).collect();
        let buf = SeriesBuffer::from_vecs(x, y);
        let bounds = PlotBounds::from_min_max([-4.0, -4.0], [4.0, 4.0]);

        let stock = measure_plot_item("points_100k_stock", bounds, |plot_ui| {
            plot_ui.points(Points::new("stock", PlotPoints::Owned(pp.clone())).radius(2.5));
        });
        let ext = measure_plot_item("points_100k_ext", bounds, |plot_ui| {
            plot_ui.points_ext(PointsExt::new("ext", buf.clone()).radius(2.5));
        });
        out.push(EguiPlotPairResult {
            id: "points_100k",
            description: "Scatter 100,000 markers",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 4. Heatmap 128x128
    {
        let side = 128usize;
        let vals: Vec<f64> = (0..side * side)
            .map(|idx| {
                let r = (idx / side) as f64 / side as f64;
                let c = (idx % side) as f64 / side as f64;
                (r * 9.0).sin() * (c * 9.0).cos()
            })
            .collect();
        let grid = GridBuffer::from_vec(vals.clone(), side);
        let bounds = PlotBounds::from_min_max([0.0, 0.0], [side as f64, side as f64]);

        let stock = measure_plot_item("heatmap_128_stock", bounds, |plot_ui| {
            plot_ui.heatmap(Heatmap::new(vals.clone(), side));
        });
        let ext = measure_plot_item("heatmap_128_ext", bounds, |plot_ui| {
            plot_ui.heatmap_ext(
                HeatmapExt::new("ext", grid.clone())
                    .extent(0.0, side as f64, 0.0, side as f64)
                    .annotations(AnnotMode::Never),
            );
        });
        out.push(EguiPlotPairResult {
            id: "heatmap_128",
            description: "Heatmap 128x128 (16,384 cells)",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 5. Heatmap 256x256
    {
        let side = 256usize;
        let vals: Vec<f64> = (0..side * side)
            .map(|idx| {
                let r = (idx / side) as f64 / side as f64;
                let c = (idx % side) as f64 / side as f64;
                (r * 10.0).sin() * (c * 10.0).cos()
            })
            .collect();
        let grid = GridBuffer::from_vec(vals.clone(), side);
        let bounds = PlotBounds::from_min_max([0.0, 0.0], [side as f64, side as f64]);

        let stock = measure_plot_item("heatmap_256_stock", bounds, |plot_ui| {
            plot_ui.heatmap(Heatmap::new(vals.clone(), side));
        });
        let ext = measure_plot_item("heatmap_256_ext", bounds, |plot_ui| {
            plot_ui.heatmap_ext(
                HeatmapExt::new("ext", grid.clone())
                    .extent(0.0, side as f64, 0.0, side as f64)
                    .annotations(AnnotMode::Never),
            );
        });
        out.push(EguiPlotPairResult {
            id: "heatmap_256",
            description: "Heatmap 256x256 (65,536 cells)",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 6. FilledArea 100k
    {
        let n = 100_000usize;
        let x: Arc<[f64]> = Arc::from((0..n).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
        let y_lo: Arc<[f64]> = Arc::from(x.iter().map(|&v| v.sin() - 0.3).collect::<Vec<_>>());
        let y_hi: Arc<[f64]> = Arc::from(x.iter().map(|&v| v.sin() + 0.3).collect::<Vec<_>>());
        let bounds = PlotBounds::from_min_max([0.0, -1.6], [100.0, 1.6]);

        let stock = measure_plot_item("filled_area_100k_stock", bounds, |plot_ui| {
            plot_ui.add(
                FilledArea::new("stock", &x, &y_lo, &y_hi)
                    .fill_color(Color32::from_rgba_unmultiplied(0, 114, 189, 80)),
            );
        });
        let ext = measure_plot_item("filled_area_100k_ext", bounds, |plot_ui| {
            plot_ui.filled_area_ext(
                FilledAreaExt::new("ext", Arc::clone(&x), Arc::clone(&y_lo), Arc::clone(&y_hi))
                    .fill_color(Color32::from_rgba_unmultiplied(0, 114, 189, 80)),
            );
        });
        out.push(EguiPlotPairResult {
            id: "filled_area_100k",
            description: "Filled band 100,000 points",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 7. Arrows 10k (100x100 vector field)
    {
        let side = 100usize;
        let mut origins = Vec::with_capacity(side * side);
        let mut tips = Vec::with_capacity(side * side);
        let (mut ax, mut ay, mut au, mut av) = (
            Vec::with_capacity(side * side),
            Vec::with_capacity(side * side),
            Vec::with_capacity(side * side),
            Vec::with_capacity(side * side),
        );
        for iy in 0..side {
            let y = -5.0 + 10.0 * (iy as f64 / (side - 1) as f64);
            for ix in 0..side {
                let x = -5.0 + 10.0 * (ix as f64 / (side - 1) as f64);
                let u = -y * 0.1;
                let v = x * 0.1;
                origins.push(PlotPoint::new(x, y));
                tips.push(PlotPoint::new(x + u, y + v));
                ax.push(x);
                ay.push(y);
                au.push(u);
                av.push(v);
            }
        }
        let bounds = PlotBounds::from_min_max([-6.0, -6.0], [6.0, 6.0]);

        let stock = measure_plot_item("arrows_10k_stock", bounds, |plot_ui| {
            plot_ui.arrows(Arrows::new(
                "stock",
                PlotPoints::Owned(origins.clone()),
                PlotPoints::Owned(tips.clone()),
            ));
        });
        let ext = measure_plot_item("arrows_10k_ext", bounds, |plot_ui| {
            plot_ui.arrows_ext(
                ArrowsExt::new("ext", ax.clone(), ay.clone(), au.clone(), av.clone())
                    .color_by_magnitude(Colormap::Viridis),
            );
        });
        out.push(EguiPlotPairResult {
            id: "arrows_10k",
            description: "Quiver field 10,000 arrows",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 8. Polygon 4k vertices
    {
        let n = 4_096usize;
        let pts_arr: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let th = std::f64::consts::TAU * (i as f64 / n as f64);
                [th.cos(), th.sin()]
            })
            .collect();
        let pp: Vec<PlotPoint> = pts_arr.iter().map(|&[a, b]| PlotPoint::new(a, b)).collect();
        let bounds = PlotBounds::from_min_max([-1.3, -1.3], [1.3, 1.3]);

        let stock = measure_plot_item("polygon_4k_stock", bounds, |plot_ui| {
            plot_ui.polygon(Polygon::new("stock", PlotPoints::Owned(pp.clone())));
        });
        let ext = measure_plot_item("polygon_4k_ext", bounds, |plot_ui| {
            plot_ui.polygon_ext(PolygonExt::new("ext", pts_arr.clone()));
        });
        out.push(EguiPlotPairResult {
            id: "polygon_4k",
            description: "Polygon 4,096 vertices",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 9. BoxPlot 8 categories x 5k samples (precomputed summary vs raw BoxPlotExt)
    {
        let groups: Vec<(f64, Arc<[f64]>)> = (0..8)
            .map(|g| {
                let raw: Vec<f64> = synthetic_normal(5_000, 0xCAFE_0000 + g as u64)
                    .into_iter()
                    .map(|v| v + g as f64 * 0.4)
                    .collect();
                (g as f64, Arc::from(raw))
            })
            .collect();
        let stock_elems: Vec<BoxElem> = groups
            .iter()
            .map(|(pos, vals)| {
                let mut sorted = vals.to_vec();
                sorted.sort_by(f64::total_cmp);
                let q1 = sorted[sorted.len() / 4];
                let med = sorted[sorted.len() / 2];
                let q3 = sorted[(sorted.len() * 3) / 4];
                let iqr = q3 - q1;
                BoxElem::new(
                    *pos,
                    BoxSpread::new(q1 - 1.5 * iqr, q1, med, q3, q3 + 1.5 * iqr),
                )
            })
            .collect();
        let bounds = PlotBounds::from_min_max([-1.0, -5.0], [8.0, 8.0]);

        let stock = measure_plot_item("boxplot_8_stock", bounds, |plot_ui| {
            plot_ui.box_plot(BoxPlot::new("stock", stock_elems.clone()));
        });
        let ext = measure_plot_item("boxplot_8_ext", bounds, |plot_ui| {
            let mut bx_ext = BoxPlotExt::new("ext");
            for (pos, vals) in &groups {
                bx_ext = bx_ext.group(*pos, Arc::clone(vals));
            }
            plot_ui.add(bx_ext);
        });
        out.push(EguiPlotPairResult {
            id: "boxplot_8x5k",
            description: "BoxPlot 8 groups (stock summary vs ext raw 5k/group)",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    // 10. BarChart 1k categories
    {
        let n = 1_000usize;
        let bars: Vec<Bar> = (0..n)
            .map(|i| Bar::new(i as f64, ((i as f64) * 0.05).sin().abs() + 0.1))
            .collect();
        let ext_groups: Vec<(f64, Arc<[f64]>)> = (0..n)
            .map(|i| (i as f64, Arc::from([((i as f64) * 0.05).sin().abs() + 0.1])))
            .collect();
        let bounds = PlotBounds::from_min_max([-1.0, 0.0], [n as f64, 1.3]);

        let stock = measure_plot_item("barchart_1k_stock", bounds, |plot_ui| {
            plot_ui.bar_chart(BarChart::new("stock", bars.clone()));
        });
        let ext = measure_plot_item("barchart_1k_ext", bounds, |plot_ui| {
            let cloned: Vec<(f64, Arc<[f64]>)> =
                ext_groups.iter().map(|(p, a)| (*p, Arc::clone(a))).collect();
            plot_ui.bar_chart_ext(
                BarChartExt::new().series("ext", Color32::from_rgb(0, 114, 189), cloned),
            );
        });
        out.push(EguiPlotPairResult {
            id: "barchart_1k",
            description: "BarChart 1,000 bars",
            egui_plot: stock,
            egui_plot_ext: ext,
        });
    }

    out
}

fn measure_export_workload(
    id: &'static str,
    description: &'static str,
    tmp_path: &PathBuf,
    mut build_png: impl FnMut() -> Vec<u8>,
) -> ExportResult {
    // Untimed warmup write before measuring steady export latency.
    let warm_bytes = build_png();
    fs::write(tmp_path, &warm_bytes).expect("write warmup png");
    let png_bytes = warm_bytes.len();

    let t0 = Instant::now();
    let probe_bytes = build_png();
    fs::write(tmp_path, &probe_bytes).expect("write probe png");
    let probe_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let iters = if probe_ms > 400.0 { 3 } else { 7 };
    let mut samples = Vec::with_capacity(iters);
    samples.push(probe_ms);
    for _ in 1..iters {
        let t = Instant::now();
        let bytes = build_png();
        fs::write(tmp_path, &bytes).expect("write benchmark png");
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
        black_box(bytes);
    }
    let warm_min_ms = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let warm_median_ms = percentile_ms(&mut samples, 0.5);

    ExportResult {
        id,
        description,
        first_ms: probe_ms,
        warm_median_ms,
        warm_min_ms,
        png_bytes,
        iters,
    }
}

fn bench_headless_exports() -> Vec<ExportResult> {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("benchmarks/out");
    let _ = fs::create_dir_all(&out_dir);
    let tmp_png = out_dir.join("_rust_tmp.png");
    let theme = PlotTheme::publication_light();
    let mut results = Vec::new();

    // 1. Line 100k
    {
        let n = 100_000usize;
        let x: Arc<[f64]> = Arc::from((0..n).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
        let y: Arc<[f64]> = Arc::from(
            x.iter()
                .map(|&v| (v * 0.7).sin() + 0.35 * (v * 7.3).cos())
                .collect::<Vec<_>>(),
        );
        let bounds = PlotBounds::from_min_max([0.0, -1.6], [100.0, 1.6]);
        results.push(measure_export_workload(
            "line_100k",
            "800x500 PNG Line 100k points",
            &tmp_png,
            || {
                let buf = SeriesBuffer::from_arcs(Arc::clone(&x), Arc::clone(&y));
                FigureExporter::new()
                    .size(800.0, 500.0)
                    .theme(theme.clone())
                    .bounds(bounds)
                    .title("Line 100k")
                    .xlabel("x")
                    .ylabel("y")
                    .item(LineExt::new("signal", buf).color(theme.color(0)).width(1.5))
                    .to_png(1.0)
                    .expect("png")
            },
        ));
    }

    // 2. Line 1M
    {
        let n = 1_000_000usize;
        let x: Arc<[f64]> = Arc::from((0..n).map(|i| i as f64 * 0.0001).collect::<Vec<_>>());
        let y: Arc<[f64]> = Arc::from(
            x.iter()
                .map(|&v| (v * 0.5).sin() + 0.4 * (v * 6.1).cos())
                .collect::<Vec<_>>(),
        );
        let bounds = PlotBounds::from_min_max([0.0, -1.6], [100.0, 1.6]);
        results.push(measure_export_workload(
            "line_1m",
            "800x500 PNG Line 1M points",
            &tmp_png,
            || {
                let buf = SeriesBuffer::from_arcs(Arc::clone(&x), Arc::clone(&y));
                FigureExporter::new()
                    .size(800.0, 500.0)
                    .theme(theme.clone())
                    .bounds(bounds)
                    .title("Line 1M")
                    .xlabel("x")
                    .ylabel("y")
                    .item(LineExt::new("signal", buf).color(theme.color(0)).width(1.5))
                    .to_png(1.0)
                    .expect("png")
            },
        ));
    }

    // 3. Scatter 100k
    {
        let n = 100_000usize;
        let x: Arc<[f64]> = Arc::from(synthetic_normal(n, 0x1111_2222_3333_4444));
        let y: Arc<[f64]> = Arc::from(synthetic_normal(n, 0x5555_6666_7777_8888));
        let bounds = PlotBounds::from_min_max([-4.0, -4.0], [4.0, 4.0]);
        results.push(measure_export_workload(
            "scatter_100k",
            "800x500 PNG Scatter 100k points",
            &tmp_png,
            || {
                let buf = SeriesBuffer::from_arcs(Arc::clone(&x), Arc::clone(&y));
                FigureExporter::new()
                    .size(800.0, 500.0)
                    .theme(theme.clone())
                    .bounds(bounds)
                    .title("Scatter 100k")
                    .xlabel("x")
                    .ylabel("y")
                    .item(
                        PointsExt::new("pts", buf)
                            .color(Color32::from_rgba_unmultiplied(0, 114, 189, 100))
                            .radius(1.8),
                    )
                    .to_png(1.0)
                    .expect("png")
            },
        ));
    }

    // 4. Heatmap 256x256
    {
        let side = 256usize;
        let vals: Arc<[f64]> = Arc::from(
            (0..side * side)
                .map(|idx| {
                    let r = (idx / side) as f64 / side as f64;
                    let c = (idx % side) as f64 / side as f64;
                    (r * 10.0).sin() * (c * 10.0).cos()
                })
                .collect::<Vec<_>>(),
        );
        let bounds = PlotBounds::from_min_max([0.0, 0.0], [side as f64, side as f64]);
        results.push(measure_export_workload(
            "heatmap_256",
            "800x500 PNG Heatmap 256x256",
            &tmp_png,
            || {
                let grid = GridBuffer::from_arc(Arc::clone(&vals), side);
                FigureExporter::new()
                    .size(800.0, 500.0)
                    .theme(theme.clone())
                    .bounds(bounds)
                    .title("Heatmap 256x256")
                    .colorbar(Colorbar::new(Colormap::Viridis, -1.0, 1.0))
                    .item(
                        HeatmapExt::new("hm", grid)
                            .extent(0.0, side as f64, 0.0, side as f64)
                            .colormap(Colormap::Viridis)
                            .annotations(AnnotMode::Never),
                    )
                    .to_png(1.0)
                    .expect("png")
            },
        ));
    }

    // 5. ContourF 128x128 (12 levels)
    {
        let side = 128usize;
        let xs: Vec<f64> = (0..side).map(|i| -3.0 + 6.0 * (i as f64 / (side - 1) as f64)).collect();
        let ys = xs.clone();
        let mut z = Vec::with_capacity(side * side);
        for &y in &ys {
            for &x in &xs {
                z.push((x * 1.4).sin() * (y * 1.2).cos() + 0.12 * (x * x - y * y));
            }
        }
        let zv: Arc<[f64]> = Arc::from(z);
        let bounds = PlotBounds::from_min_max([-3.0, -3.0], [3.0, 3.0]);
        results.push(measure_export_workload(
            "contourf_128",
            "800x500 PNG ContourF 128x128 (12 levels)",
            &tmp_png,
            || {
                let cf = ContourF::new(
                    "wave",
                    xs.clone(),
                    ys.clone(),
                    GridBuffer::from_arc(Arc::clone(&zv), side),
                    ContourLevels::Count(12),
                )
                .colormap(Colormap::Plasma);
                FigureExporter::new()
                    .size(800.0, 500.0)
                    .theme(theme.clone())
                    .bounds(bounds)
                    .title("ContourF 128x128")
                    .colorbar(cf.colorbar())
                    .item(cf)
                    .to_png(1.0)
                    .expect("png")
            },
        ));
    }

    // 6. Histogram + KDE 100k samples
    {
        let n = 100_000usize;
        let samples: Arc<[f64]> = Arc::from(synthetic_normal(n, 0xDEAD_BEEF_1234_5678));
        results.push(measure_export_workload(
            "hist_kde_100k",
            "800x500 PNG Histogram + KDE (100k samples)",
            &tmp_png,
            || {
                export_ui_to_png(800.0, 500.0, 1.0, &theme, |ui| {
                    PlotExt::new("hist_kde_bench")
                        .theme(theme.clone())
                        .x_label("Value")
                        .y_label("Density")
                        .show(ui, |plot_ui| {
                            plot_ui.histogram(
                                Histogram::new("Hist", Arc::clone(&samples))
                                    .bin_rule(BinRule::FixedCount(40))
                                    .norm(HistNorm::Density),
                            );
                            plot_ui.kde_plot(
                                KdePlot::new("KDE", Arc::clone(&samples)).color(theme.color(1)),
                            );
                        });
                })
                .expect("png")
            },
        ));
    }

    // 7. 3D Surface 80x80
    {
        let side = 80usize;
        let axis: Vec<f64> = (0..side)
            .map(|i| -3.0 + 6.0 * (i as f64 / (side - 1) as f64))
            .collect();
        let mut z = Vec::with_capacity(side * side);
        for &y in &axis {
            for &x in &axis {
                let r = (x * x + y * y).sqrt();
                z.push((r * 2.0).cos() * (-0.2 * r).exp());
            }
        }
        let zv: Arc<[f64]> = Arc::from(z);
        results.push(measure_export_workload(
            "surface3d_80",
            "800x500 PNG 3D Surface 80x80",
            &tmp_png,
            || {
                Plot3D::new("surf3d_bench")
                    .theme(theme.clone())
                    .title("Surface 80x80")
                    .surface(
                        SurfaceExt::new(
                            axis.clone(),
                            axis.clone(),
                            GridBuffer::from_arc(Arc::clone(&zv), side),
                        )
                        .colormap(Colormap::Plasma)
                        .shading(ShadingMode::Lit),
                    )
                    .to_png(800.0, 500.0, 1.0, Camera3D::default())
                    .expect("png")
            },
        ));
    }

    let _ = fs::remove_file(&tmp_png);
    results
}

fn make_surface_grid(side: usize) -> (Vec<f64>, Arc<[f64]>) {
    let axis: Vec<f64> = (0..side)
        .map(|i| -3.0 + 6.0 * (i as f64 / (side - 1).max(1) as f64))
        .collect();
    let mut z = Vec::with_capacity(side * side);
    for &y in &axis {
        for &x in &axis {
            let r = (x * x + y * y).sqrt();
            z.push((r * 2.0).cos() * (-0.2 * r).exp());
        }
    }
    (axis, Arc::from(z))
}

fn bench_plot3d_scene(
    id: &'static str,
    description: &'static str,
    tris_estimate: usize,
    cpu_plot: &Plot3D,
    gpu_available: bool,
) -> Plot3dCompareResult {
    let measure_rgba = |plot: &Plot3D, expect_gpu: bool| -> (f64, bool, usize) {
        let warm = plot.render_rgba([800, 500], Camera3D::default(), false);
        black_box(warm.pixels.len());
        let used_gpu = warm.used_gpu;
        if expect_gpu {
            assert!(used_gpu, "expected GPU execution for {id}");
        }
        let t0 = Instant::now();
        let probe = plot.render_rgba([800, 500], Camera3D::default().yaw(-0.64), false);
        black_box(probe.pixels.len());
        let probe_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let iters = if probe_ms > 250.0 { 5 } else { 11 };
        let mut samples = Vec::with_capacity(iters);
        samples.push(probe_ms);
        for i in 1..iters {
            let cam = Camera3D::default().yaw(-0.67 + (i as f64) * 0.03);
            let t = Instant::now();
            let frame = plot.render_rgba([800, 500], cam, false);
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
            black_box(frame.pixels.len());
        }
        (percentile_ms(&mut samples, 0.5), used_gpu, iters)
    };

    let measure_png = |plot: &Plot3D, iters: usize| -> f64 {
        let warm = plot
            .to_png(800.0, 500.0, 1.0, Camera3D::default())
            .expect("warmup 3d png");
        black_box(warm.len());
        let mut samples = Vec::with_capacity(iters);
        for i in 0..iters {
            let cam = Camera3D::default().yaw(-0.67 + (i as f64) * 0.03);
            let t = Instant::now();
            let bytes = plot.to_png(800.0, 500.0, 1.0, cam).expect("bench 3d png");
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
            black_box(bytes.len());
        }
        percentile_ms(&mut samples, 0.5)
    };

    let (cpu_rgba_ms, _, iters) = measure_rgba(cpu_plot, false);
    let cpu_png_ms = measure_png(cpu_plot, iters.min(7));

    #[cfg(feature = "plot3d-wgpu")]
    let (gpu_rgba_ms, gpu_png_ms, used_gpu) = if gpu_available {
        let gpu_plot = cpu_plot.clone().backend(RenderBackend3D::WgpuAuto);
        let (gr, used, g_iters) = measure_rgba(&gpu_plot, true);
        let gp = measure_png(&gpu_plot, g_iters.min(7));
        (Some(gr), Some(gp), used)
    } else {
        (None, None, false)
    };

    #[cfg(not(feature = "plot3d-wgpu"))]
    let (gpu_rgba_ms, gpu_png_ms, used_gpu) = {
        let _ = gpu_available;
        (None, None, false)
    };

    Plot3dCompareResult {
        id,
        description,
        tris_estimate,
        cpu_rgba_ms,
        gpu_rgba_ms,
        cpu_png_ms,
        gpu_png_ms,
        used_gpu,
        iters,
    }
}

fn bench_plot3d_cpu_vs_gpu() -> (Option<String>, Vec<Plot3dCompareResult>) {
    #[cfg(feature = "plot3d-wgpu")]
    let adapter_desc = Wgpu3DRenderer::cached_adapter_info()
        .ok()
        .map(|info| info.to_string());
    #[cfg(not(feature = "plot3d-wgpu"))]
    let adapter_desc: Option<String> = None;

    let gpu_available = adapter_desc.is_some();
    let theme = PlotTheme::publication_light();
    let mut out = Vec::new();

    for (id, desc, side) in [
        ("surface3d_80", "3D Surface 80x80 (Lit)", 80usize),
        ("surface3d_256", "3D Surface 256x256 (Lit)", 256usize),
        ("surface3d_512", "3D Surface 512x512 (Lit)", 512usize),
    ] {
        let (axis, zv) = make_surface_grid(side);
        let plot = Plot3D::new(id)
            .theme(theme.clone())
            .title(desc)
            .surface(
                SurfaceExt::new(axis.clone(), axis, GridBuffer::from_arc(zv, side))
                    .colormap(Colormap::Plasma)
                    .shading(ShadingMode::Lit)
                    .resolution_caps(side, side),
            );
        let tris = (side - 1) * (side - 1) * 2;
        out.push(bench_plot3d_scene(id, desc, tris, &plot, gpu_available));
    }

    // Scatter3D 20k points (8 tris per diamond marker in GPU vs rasterized dots on CPU)
    {
        let n = 20_000usize;
        let x: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 * 0.015;
                t.cos() * (1.0 + 0.35 * (t * 0.13).sin())
            })
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 * 0.015;
                t.sin() * (1.0 + 0.35 * (t * 0.13).sin())
            })
            .collect();
        let z: Vec<f64> = (0..n).map(|i| i as f64 * 0.0005).collect();
        let cvals: Vec<f64> = (0..n).map(|i| (i as f64 / n as f64) * 10.0).collect();
        let plot = Plot3D::new("scatter3d_20k")
            .theme(theme)
            .title("3D Scatter 20k points")
            .scatter(
                Scatter3D::from_vecs("pts", x, y, z)
                    .values(cvals)
                    .colormap(Colormap::Viridis)
                    .radius(2.0),
            );
        out.push(bench_plot3d_scene(
            "scatter3d_20k",
            "3D Scatter 20k points",
            n * 8,
            &plot,
            gpu_available,
        ));
    }

    (adapter_desc, out)
}

fn dump_plot3d_verification_pngs() {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("benchmarks/out");
    let _ = fs::create_dir_all(&out_dir);
    let side = 64usize;
    let (axis, zv) = make_surface_grid(side);
    let cpu_plot = Plot3D::new("verify_3d")
        .theme(PlotTheme::publication_light())
        .title("3D CPU vs GPU Verification")
        .surface(
            SurfaceExt::new(axis.clone(), axis, GridBuffer::from_arc(zv, side))
                .colormap(Colormap::Plasma)
                .shading(ShadingMode::SurfaceWithContours)
                .wireframe_overlay(true)
                .resolution_caps(64, 32),
        );
    let cpu_png = cpu_plot
        .to_png(800.0, 500.0, 1.0, Camera3D::default())
        .expect("cpu verify png");
    fs::write(out_dir.join("verify_3d_cpu.png"), cpu_png).expect("write verify_3d_cpu.png");

    #[cfg(feature = "plot3d-wgpu")]
    {
        let gpu_plot = cpu_plot.backend(RenderBackend3D::WgpuAuto);
        let check = gpu_plot.render_rgba([800, 500], Camera3D::default(), false);
        assert!(check.used_gpu, "expected GPU for verify_3d_gpu.png");
        let gpu_png = gpu_plot
            .to_png(800.0, 500.0, 1.0, Camera3D::default())
            .expect("gpu verify png");
        fs::write(out_dir.join("verify_3d_gpu.png"), gpu_png).expect("write verify_3d_gpu.png");
    }
    println!("Wrote verification PNGs to {}", out_dir.display());
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

fn format_json(
    pairs: &[EguiPlotPairResult],
    exports: &[ExportResult],
    plot3d_adapter: Option<&str>,
    plot3d: &[Plot3dCompareResult],
) -> String {
    let mut s = String::from("{\n");
    s.push_str(&format!(
        "  \"meta\": {{\"crate_version\": \"{}\", \"egui_version\": \"0.37\", \"egui_plot_version\": \"0.38\", \"os\": \"{}\", \"arch\": \"{}\"}},\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    ));
    s.push_str("  \"egui_plot_vs_ext\": [\n");
    for (i, p) in pairs.iter().enumerate() {
        let comma = if i + 1 < pairs.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"id\": \"{}\", \"description\": \"{}\", \
            \"egui_plot\": {{\"cold_ms\": {:.4}, \"steady_median_ms\": {:.4}, \"steady_p95_ms\": {:.4}, \"pan_median_ms\": {:.4}, \"pan_p95_ms\": {:.4}, \"shapes\": {}, \"triangles\": {}, \"iters\": {}}}, \
            \"egui_plot_ext\": {{\"cold_ms\": {:.4}, \"steady_median_ms\": {:.4}, \"steady_p95_ms\": {:.4}, \"pan_median_ms\": {:.4}, \"pan_p95_ms\": {:.4}, \"shapes\": {}, \"triangles\": {}, \"iters\": {}}}}}{}\n",
            p.id,
            json_escape(p.description),
            p.egui_plot.cold_ms,
            p.egui_plot.steady_median_ms,
            p.egui_plot.steady_p95_ms,
            p.egui_plot.pan_median_ms,
            p.egui_plot.pan_p95_ms,
            p.egui_plot.steady_shapes,
            p.egui_plot.steady_triangles,
            p.egui_plot.iters,
            p.egui_plot_ext.cold_ms,
            p.egui_plot_ext.steady_median_ms,
            p.egui_plot_ext.steady_p95_ms,
            p.egui_plot_ext.pan_median_ms,
            p.egui_plot_ext.pan_p95_ms,
            p.egui_plot_ext.steady_shapes,
            p.egui_plot_ext.steady_triangles,
            p.egui_plot_ext.iters,
            comma
        ));
    }
    s.push_str("  ],\n  \"export_png_800x500\": [\n");
    for (i, e) in exports.iter().enumerate() {
        let comma = if i + 1 < exports.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"id\": \"{}\", \"description\": \"{}\", \"first_ms\": {:.4}, \"warm_median_ms\": {:.4}, \"warm_min_ms\": {:.4}, \"png_bytes\": {}, \"iters\": {}}}{}\n",
            e.id,
            json_escape(e.description),
            e.first_ms,
            e.warm_median_ms,
            e.warm_min_ms,
            e.png_bytes,
            e.iters,
            comma
        ));
    }
    let adapter_json = match plot3d_adapter {
        Some(a) => format!("\"{}\"", json_escape(a)),
        None => "null".to_owned(),
    };
    s.push_str(&format!(
        "  ],\n  \"plot3d_adapter\": {adapter_json},\n  \"plot3d_cpu_vs_gpu\": [\n"
    ));
    for (i, r) in plot3d.iter().enumerate() {
        let comma = if i + 1 < plot3d.len() { "," } else { "" };
        let gpu_rgba_json = r
            .gpu_rgba_ms
            .map_or_else(|| "null".to_owned(), |v| format!("{v:.4}"));
        let gpu_png_json = r
            .gpu_png_ms
            .map_or_else(|| "null".to_owned(), |v| format!("{v:.4}"));
        s.push_str(&format!(
            "    {{\"id\": \"{}\", \"description\": \"{}\", \"tris_estimate\": {}, \"cpu_rgba_ms\": {:.4}, \"gpu_rgba_ms\": {}, \"cpu_png_ms\": {:.4}, \"gpu_png_ms\": {}, \"used_gpu\": {}, \"iters\": {}}}{}\n",
            r.id,
            json_escape(r.description),
            r.tris_estimate,
            r.cpu_rgba_ms,
            gpu_rgba_json,
            r.cpu_png_ms,
            gpu_png_json,
            r.used_gpu,
            r.iters,
            comma
        ));
    }
    s.push_str("  ]\n}\n");
    s
}

fn main() {
    let mut mode = BenchMode::All;
    let mut json_path: Option<PathBuf> = None;
    let mut dump_verify = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => {
                if let Some(val) = args.next() {
                    mode = match val.as_str() {
                        "egui-plot" => BenchMode::EguiPlot,
                        "export" => BenchMode::Export,
                        "plot3d" => BenchMode::Plot3d,
                        _ => BenchMode::All,
                    };
                }
            }
            "--dump-3d-verify" => {
                dump_verify = true;
            }
            "--json" => {
                if let Some(val) = args.next() {
                    json_path = Some(PathBuf::from(val));
                }
            }
            _ => {}
        }
    }

    if dump_verify {
        dump_plot3d_verification_pngs();
    }

    let pairs = if matches!(mode, BenchMode::EguiPlot | BenchMode::All) {
        let res = bench_egui_plot_vs_ext();
        println!(
            "\n=== egui_plot (0.38) vs egui_plot_ext (0.1.0) | 1000x600 headless egui+epaint ==="
        );
        println!(
            "{:<18} | {:>11} | {:>11} | {:>11} | {:>11} | {:>9} | {:>9}",
            "Case", "Stock Stdy", "Ext Stdy", "Stock Pan", "Ext Pan", "Stock Tri", "Ext Tri"
        );
        println!("{}", "-".repeat(94));
        for p in &res {
            println!(
                "{:<18} | {:>8.3} ms | {:>8.3} ms | {:>8.3} ms | {:>8.3} ms | {:>9} | {:>9}",
                p.id,
                p.egui_plot.steady_median_ms,
                p.egui_plot_ext.steady_median_ms,
                p.egui_plot.pan_median_ms,
                p.egui_plot_ext.pan_median_ms,
                p.egui_plot.steady_triangles,
                p.egui_plot_ext.steady_triangles,
            );
        }
        res
    } else {
        Vec::new()
    };

    let exports = if matches!(mode, BenchMode::Export | BenchMode::All) {
        let res = bench_headless_exports();
        println!("\n=== egui_plot_ext headless 800x500 PNG export ===");
        println!(
            "{:<18} | {:>11} | {:>11} | {:>11} | {:>10}",
            "Workload", "First", "Warm Med", "Warm Min", "PNG Bytes"
        );
        println!("{}", "-".repeat(72));
        for e in &res {
            println!(
                "{:<18} | {:>8.2} ms | {:>8.2} ms | {:>8.2} ms | {:>10}",
                e.id, e.first_ms, e.warm_median_ms, e.warm_min_ms, e.png_bytes
            );
        }
        res
    } else {
        Vec::new()
    };

    let run_plot3d = matches!(mode, BenchMode::Plot3d)
        || (matches!(mode, BenchMode::All) && cfg!(feature = "plot3d-wgpu"));
    let (plot3d_adapter, plot3d) = if run_plot3d {
        let (adapter, res) = bench_plot3d_cpu_vs_gpu();
        println!(
            "\n=== Plot3D CPU vs GPU (wgpu) | 800x500 headless | adapter: {} ===",
            adapter.as_deref().unwrap_or("CPU-only (no wgpu adapter / feature disabled)")
        );
        println!(
            "{:<15} | {:>9} | {:>11} | {:>11} | {:>11} | {:>11}",
            "Workload", "Tris", "CPU RGBA", "GPU RGBA", "CPU PNG", "GPU PNG"
        );
        println!("{}", "-".repeat(82));
        for r in &res {
            let gpu_r = r
                .gpu_rgba_ms
                .map_or_else(|| "   n/a".to_owned(), |v| format!("{v:>8.2} ms"));
            let gpu_p = r
                .gpu_png_ms
                .map_or_else(|| "   n/a".to_owned(), |v| format!("{v:>8.2} ms"));
            println!(
                "{:<15} | {:>9} | {:>8.2} ms | {:>11} | {:>8.2} ms | {:>11}",
                r.id, r.tris_estimate, r.cpu_rgba_ms, gpu_r, r.cpu_png_ms, gpu_p
            );
        }
        (adapter, res)
    } else {
        (None, Vec::new())
    };

    if let Some(path) = json_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(
            &path,
            format_json(&pairs, &exports, plot3d_adapter.as_deref(), &plot3d),
        )
        .expect("write json output");
        println!("\nWrote JSON results to {}", path.display());
    }
}
