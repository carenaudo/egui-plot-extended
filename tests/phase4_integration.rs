//! Integration tests for `egui_plot_ext` Phase 4 multi-plot figure engine (`Subplots`, `FacetGrid`, `JointGrid`, `PairGrid`, `StackedPlot`).

use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, Pos2, RawInput, Rect, vec2};
use egui_plot_ext::prelude::*;

fn run_headless(build: impl FnOnce(&mut egui::Ui)) -> egui::FullOutput {
    let ctx = egui::Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960.0, 680.0))),
        ..Default::default()
    };
    let mut build = Some(build);
    let mut out = ctx.run_ui(input, |ui| {
        if let Some(f) = build.take() {
            f(ui);
        }
    });
    out.textures_delta.clear();
    out
}

#[test]
fn subplots_gridspec_spanning_ratios_and_linked_axes_render() {
    let sp = Subplots::new("gs_test", 2, 3)
        .width_ratios(vec![2.0, 1.0, 1.0])
        .height_ratios(vec![1.0, 2.0])
        .spacing(vec2(10.0, 10.0))
        .share_x(ShareAxis::Cols)
        .share_y(ShareAxis::Rows)
        .title("GridSpec Demo")
        .x_label("Time (s)")
        .y_label("Amplitude");

    let cells = [
        GridCell::span(0, 0, 1, 2),
        GridCell::new(0, 2),
        GridCell::new(1, 0),
        GridCell::span(1, 1, 1, 2),
    ];
    let rect = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0));
    let slots = sp.compute_layout(rect, &cells);
    assert_eq!(slots.len(), 4);
    assert!(slots[0].rect.width() > slots[1].rect.width());
    assert!(slots[2].rect.height() > slots[0].rect.height());
    // Interior tick suppression when ShareAxis::Cols & Rows:
    assert!(!slots[0].show_x_ticks);
    assert!(slots[2].show_x_ticks);
    assert!(slots[0].show_y_ticks);
    assert!(!slots[1].show_y_ticks);

    let x: Arc<[f64]> = Arc::from((0..50).map(|i| i as f64 * 0.1).collect::<Vec<_>>());
    let y: Arc<[f64]> = Arc::from(x.iter().map(|&t| t.sin()).collect::<Vec<_>>());
    let buf = SeriesBuffer::from_arcs(x, y);

    run_headless(|ui| {
        sp.show_cells(ui, &cells, |ui, idx, _slot, plot| {
            let b = buf.clone();
            plot.show(ui, |plot_ui| {
                plot_ui.line_ext(LineExt::new(format!("s{idx}"), b));
            });
        });
    });

    run_headless(|ui| {
        Subplots::new("grid_2x2", 2, 2).show_grid(ui, |ui, r, c, plot| {
            let b = buf.clone();
            plot.show(ui, |plot_ui| {
                plot_ui.line_ext(LineExt::new(format!("{r}_{c}"), b));
            });
        });
    });
}

#[test]
fn facet_grid_partitioning_col_wrap_guard_and_render() {
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut hues = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..40 {
        rows.push(if i < 20 { "Day" } else { "Night" });
        cols.push(match i % 3 {
            0 => "Ctrl",
            1 => "Low",
            _ => "High",
        });
        hues.push(if i % 2 == 0 { "A" } else { "B" });
        xs.push(i as f64 * 0.25);
        ys.push((i as f64 * 0.2).sin());
    }

    let prepared = FacetGrid::new("fg_2x3", 40)
        .row_var("time", &rows)
        .col_var("dose", &cols)
        .hue_var("arm", &hues)
        .title("Faceted Experiment")
        .x_label("x")
        .y_label("y")
        .build()
        .unwrap();

    assert_eq!(prepared.rows(), 2);
    assert_eq!(prepared.cols(), 3);
    assert_eq!(prepared.buckets().len(), 6);
    assert_eq!(prepared.hue_levels().len(), 2);
    let total_obs: usize = prepared.buckets().iter().map(|b| b.indices.len()).sum();
    assert_eq!(total_obs, 40);

    run_headless(|ui| {
        prepared.show(ui, |plot_ui, slice| {
            for (gi, hg) in slice.hue_groups().iter().enumerate() {
                let gx = slice.gather_hue(&xs, gi);
                let gy = slice.gather_hue(&ys, gi);
                plot_ui.points_ext(
                    PointsExt::new(&hg.hue_key, SeriesBuffer::from_vecs(gx, gy))
                        .color(hg.color)
                        .radius(3.0)
                        .id(("fg_pt", slice.row_idx(), slice.col_idx(), gi)),
                );
            }
        });
    });

    // Test col_wrap mode & runaway-cardinality guard
    let wrapped = FacetGrid::new("fg_wrap", 40)
        .col_var("dose", &cols)
        .col_wrap(Some(2))
        .build()
        .unwrap();
    assert_eq!(wrapped.rows(), 2);
    assert_eq!(wrapped.cols(), 2);
    assert_eq!(wrapped.buckets().len(), 3);

    let many: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
    let err = FacetGrid::new("fg_err", 80)
        .col_var("too_many", &many)
        .build()
        .unwrap_err();
    assert_eq!(err, FacetError::TooManyFacets { count: 80, limit: DEFAULT_MAX_FACETS });
}

#[cfg(feature = "stats")]
#[test]
fn joint_grid_marginals_hue_and_all_kinds_render() {
    let n = 120usize;
    let x: Arc<[f64]> = Arc::from((0..n).map(|i| (i as f64) * 0.05).collect::<Vec<_>>());
    let y: Arc<[f64]> = Arc::from(
        x.iter()
            .enumerate()
            .map(|(i, &xv)| 0.8 * xv + ((i % 7) as f64 - 3.0) * 0.25)
            .collect::<Vec<_>>(),
    );
    let hue: Vec<String> = (0..n)
        .map(|i| if i % 2 == 0 { "G1" } else { "G2" }.to_owned())
        .collect();

    for (kind, mkind) in [
        (JointKind::Scatter, MarginalKind::HistKde),
        (JointKind::Reg, MarginalKind::Hist),
        (JointKind::Scatter, MarginalKind::Kde),
        (JointKind::Scatter, MarginalKind::Rug),
    ] {
        let jg = JointGrid::new("jg_basic", Arc::clone(&x), Arc::clone(&y))
            .hue(hue.clone())
            .kind(kind)
            .marginal_kind(mkind)
            .ratio(4.5)
            .title("Joint Plot");
        assert_eq!(jg.group_count(), 2);
        run_headless(|ui| jg.show(ui));
    }

    #[cfg(feature = "colormaps")]
    for kind in [JointKind::Hist2D, JointKind::Hex, JointKind::Kde2D] {
        let jg = JointGrid::new("jg_cmap", Arc::clone(&x), Arc::clone(&y))
            .kind(kind)
            .marginal_kind(MarginalKind::Kde)
            .colormap(Colormap::Viridis);
        run_headless(|ui| jg.show(ui));
    }
}

#[test]
fn pair_grid_corner_corr_and_6x6_50k_perf() {
    // 1. Validate dimension cap error
    let many_cols: Vec<(String, Arc<[f64]>)> = (0..15)
        .map(|d| (format!("v{d}"), Arc::from(vec![1.0, 2.0, 3.0])))
        .collect();
    let err = PairGrid::new("pg_cap", many_cols).build().err().unwrap();
    assert_eq!(
        err,
        PairGridError::TooManyDims {
            dims: 15,
            limit: DEFAULT_MAX_PAIR_DIMS
        }
    );

    // 2. 6x6 PairGrid over 50,000 rows + hue + Pearson correlation verification
    let n = 50_000usize;
    let c0: Vec<f64> = (0..n).map(|i| (i as f64) * 0.001).collect();
    let c1: Vec<f64> = c0.iter().map(|&v| 2.0 * v + 1.0).collect(); // corr(c0, c1) == +1.0
    let c2: Vec<f64> = c0.iter().map(|&v| -v).collect(); // corr(c0, c2) == -1.0
    let c3: Vec<f64> = c0.iter().map(|&v| v.sin()).collect();
    let c4: Vec<f64> = c0.iter().map(|&v| v.cos()).collect();
    let c5: Vec<f64> = (0..n).map(|i| ((i % 13) as f64) - 6.0).collect();
    let hue: Vec<String> = (0..n)
        .map(|i| if i % 2 == 0 { "Even" } else { "Odd" }.to_owned())
        .collect();

    let t_build = Instant::now();
    let pg = PairGrid::new(
        "pg_50k",
        vec![
            ("c0", Arc::from(c0)),
            ("c1", Arc::from(c1)),
            ("c2", Arc::from(c2)),
            ("c3", Arc::from(c3)),
            ("c4", Arc::from(c4)),
            ("c5", Arc::from(c5)),
        ],
    )
    .hue(hue)
    .upper_kind(PairOffDiagKind::CorrText)
    .build()
    .unwrap();
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;
    assert!(build_ms < 250.0, "pairgrid 50k build too slow: {build_ms:.2} ms");
    assert_eq!(pg.dims(), 6);
    assert!((pg.correlation(0, 1) - 1.0).abs() < 1e-10);
    assert!((pg.correlation(0, 2) + 1.0).abs() < 1e-10);
    assert!(pg.sampled_row_count() <= 2_000);

    let t_render = Instant::now();
    run_headless(|ui| pg.show(ui));
    assert!(t_render.elapsed().as_secs_f64() < 1.0);

    // 3. Corner mode check
    let corner = CornerPlot::new(
        "pg_corner",
        vec![
            ("x0", Arc::from(vec![0.0, 1.0, 2.0, 3.0])),
            ("x1", Arc::from(vec![1.0, 2.0, 4.0, 5.0])),
            ("x2", Arc::from(vec![3.0, 1.0, 2.0, 0.0])),
        ],
    )
    .corner(true)
    .build()
    .unwrap();
    run_headless(|ui| corner.show(ui));
}

#[test]
fn stacked_plot_shared_x_alternating_axes_and_render() {
    let x: Arc<[f64]> = Arc::from((0..2_000).map(|i| i as f64 * 0.01).collect::<Vec<_>>());
    let ch1: Arc<[f64]> = Arc::from(x.iter().map(|&t| t.sin()).collect::<Vec<_>>());
    let ch2: Arc<[f64]> = Arc::from(x.iter().map(|&t| (2.0 * t).cos() * 100.0).collect::<Vec<_>>());
    let ch3: Arc<[f64]> = Arc::from(x.iter().map(|&t| t * 0.1).collect::<Vec<_>>());

    let sp = StackedPlot::new("stack_demo", x)
        .channel("Voltage (V)", ch1)
        .add_channel(StackedChannel::new("Speed (RPM)", ch2).color(Color32::RED).stroke_width(2.0))
        .channel("Drift", ch3)
        .alternate_y_axes(true)
        .zero_gap(true)
        .x_label("Time (s)")
        .title("Multi-Channel Telemetry");

    assert_eq!(sp.len(), 3);
    assert!(!sp.is_empty());

    run_headless(|ui| sp.show(ui));
}
