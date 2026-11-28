//! Integration tests for `egui_plot_ext` Phase 5 non-cartesian, financial, multivariate, triangulation & structural plots.

use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, Pos2, RawInput, Rect, vec2};
use egui_plot::Plot;
#[cfg(feature = "triangulation")]
use egui_plot::PlotBounds;
use egui_plot_ext::prelude::*;

fn run_headless(build: impl FnOnce(&mut egui::Ui)) -> egui::FullOutput {
    let ctx = egui::Context::default();
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 620.0))),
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
fn polar_radar_pie_donut_and_ternary_render_and_project() {
    let p_east = polar_to_cartesian(2.0, 0.0, ThetaUnit::Degrees, ThetaZero::East, ThetaDirection::Ccw);
    assert!((p_east[0] - 2.0).abs() < 1e-12 && p_east[1].abs() < 1e-12);
    let p_north = polar_to_cartesian(2.0, 0.0, ThetaUnit::Degrees, ThetaZero::North, ThetaDirection::Cw);
    assert!(p_north[0].abs() < 1e-12 && (p_north[1] - 2.0).abs() < 1e-12);

    let polar = PolarPlot::new("polar_demo")
        .theta_unit(ThetaUnit::Degrees)
        .add_series(PolarSeries::Line {
            name: "Spiral".into(),
            r: vec![0.5, 1.0, 1.5, 2.0, 2.5],
            theta: vec![0.0, 60.0, 120.0, 240.0, 320.0],
            color: Color32::BLUE,
            width: 2.0,
            closed: false,
            fill_alpha: None,
        })
        .add_series(PolarSeries::SectorBar {
            name: "Wind".into(),
            r: vec![1.2, 2.1],
            theta: vec![45.0, 180.0],
            widths: vec![30.0, 45.0],
            color: Color32::from_rgba_unmultiplied(200, 80, 40, 140),
        });

    let radar = RadarPlot::new(
        "radar_demo",
        vec!["Speed", "Power", "Control", "Cost", "Efficiency"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    )
    .series("Model A", vec![8.0, 6.5, 9.0, 5.0, 8.5], Color32::from_rgb(0, 114, 189))
    .series("Model B", vec![6.0, 9.0, 6.5, 7.5, 7.0], Color32::from_rgb(217, 83, 25));

    let pie = PieChart::new(
        "pie_demo",
        vec!["Alpha", "Beta", "Gamma", "Tiny1", "Tiny2"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        vec![50.0, 30.0, 15.0, 3.0, 2.0],
    )
    .inner_radius(0.45)
    .min_slice_fraction(0.05);
    assert_eq!(pie.resolved_slices().last().unwrap().0, "Other");

    let cart = ternary_to_cartesian(0.25, 0.50, 0.25).unwrap();
    let back = cartesian_to_ternary(cart[0], cart[1]);
    assert!((back[0] - 0.25).abs() < 1e-12);
    assert!((back[1] - 0.50).abs() < 1e-12);
    assert!((back[2] - 0.25).abs() < 1e-12);
    assert!(ternary_to_cartesian(-0.1, 0.6, 0.5).is_none());

    let ternary = TernaryPlot::new("tern_demo", ["SiO2", "Al2O3", "CaO"])
        .add_series(TernarySeries::Points {
            name: "Samples".into(),
            a: vec![0.2, 0.5, 0.1],
            b: vec![0.5, 0.2, 0.3],
            c: vec![0.3, 0.3, 0.6],
            color: Color32::RED,
            radius: 4.0,
        });

    run_headless(|ui| {
        polar.show(ui);
        radar.show(ui);
        pie.show(ui);
        ternary.show(ui);
    });
}

#[test]
fn candlestick_100k_lod_waterfall_and_funnel_render() {
    let n = 100_000usize;
    let mut bars = Vec::with_capacity(n);
    let mut vol = Vec::with_capacity(n);
    let mut price = 100.0_f64;
    for i in 0..n {
        let delta = ((i % 17) as f64 - 8.0) * 0.05;
        let open = price;
        let close = (open + delta).max(1.0);
        let high = open.max(close) + 0.4;
        let low = open.min(close) - 0.35;
        bars.push(OhlcBar {
            x: i as f64,
            open,
            high,
            low,
            close,
        });
        vol.push(1_000.0 + (i % 50) as f64 * 25.0);
        price = close;
    }

    let bars_arc: Arc<[OhlcBar]> = Arc::from(bars);
    let vol_arc: Arc<[f64]> = Arc::from(vol);
    let candle = Candlestick::new("ohlc_100k", Arc::clone(&bars_arc))
        .style(CandlestickStyle::HollowCandle)
        .max_visible_bars(800);
    let dec = candle.decimate_visible(0.0, 99_999.0);
    assert!(dec.len() <= 800);
    assert_eq!(dec[0].open, bars_arc[0].open);
    assert_eq!(dec.last().unwrap().close, bars_arc.last().unwrap().close);

    let wf_steps = vec![
        WaterfallStep { label: "Start".into(), value: 100.0, measure: WaterfallMeasure::Absolute },
        WaterfallStep { label: "+Sales".into(), value: 45.0, measure: WaterfallMeasure::Relative },
        WaterfallStep { label: "-Cost".into(), value: -75.0, measure: WaterfallMeasure::Relative },
        WaterfallStep { label: "Net".into(), value: 0.0, measure: WaterfallMeasure::Total },
    ];
    let wf = WaterfallChart::new("bridge", &wf_steps);
    assert!((wf.bars()[2].y_start - 145.0).abs() < 1e-12);
    assert!((wf.bars()[2].y_end - 70.0).abs() < 1e-12);
    assert!((wf.bars()[3].y_end - 70.0).abs() < 1e-12);

    let funnel = FunnelChart::new(
        "funnel_demo",
        vec!["Visits", "Signups", "Active", "Paid"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        vec![10_000.0, 3_200.0, 1_100.0, 280.0],
    );

    let cv = CandlestickVolumePlot::new("cv_100k", bars_arc, vol_arc).gapless(true);
    let t0 = Instant::now();
    run_headless(|ui| {
        Plot::new("fin_plot").show(ui, |plot_ui| {
            plot_ui.candlestick(candle);
            plot_ui.waterfall(wf);
        });
        cv.show(ui);
        funnel.show(ui);
    });
    assert!(t0.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn parcoords_andrews_and_pca_biplot_accuracy_and_render() {
    let par = ParallelCoordinates::new(
        "pc_demo",
        vec![
            ("A", Arc::from(vec![0.0, 0.25, 0.5, 0.75, 1.0])),
            ("B", Arc::from(vec![10.0, 20.0, 30.0, 40.0, 50.0])),
            ("C", Arc::from(vec![5.0, 4.0, 3.0, 2.0, 1.0])),
        ],
    )
    .brush(0, Some((0.4, 1.0)))
    .hue(vec!["X".into(), "X".into(), "Y".into(), "Y".into(), "Y".into()]);

    let ctx = egui::Context::default();
    assert_eq!(par.brushed_count(&ctx), 3);

    let andrews = AndrewsPlot::new(
        "andrews_demo",
        vec![
            Arc::from(vec![1.0, 1.1, 5.0, 5.1]),
            Arc::from(vec![0.9, 1.2, 4.8, 5.2]),
            Arc::from(vec![1.0, 0.8, 5.1, 4.9]),
        ],
    )
    .hue(vec!["C1".into(), "C1".into(), "C2".into(), "C2".into()]);

    let curve = andrews_curve(&[1.0, 0.0, 0.0], &[0.0]);
    assert!((curve[0] - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);

    // Collinear data along (x1 = 2 * x0): PC1 should explain nearly 100% variance
    let obs = [
        [1.0_f64, 2.0, 0.1],
        [2.0, 4.0, -0.1],
        [3.0, 6.0, 0.05],
        [4.0, 8.0, -0.05],
        [5.0, 10.0, 0.02],
        [6.0, 12.0, -0.02],
        [7.0, 14.0, 0.01],
        [8.0, 16.0, -0.01],
    ];
    let slices: Vec<&[f64]> = obs.iter().map(|r| r.as_slice()).collect();
    let pca = compute_pca_2d(&slices, false).unwrap();
    assert!(pca.explained_variance[0] > 0.99);

    let biplot = Biplot::from_pca(
        "pca_demo",
        vec!["X".into(), "2X".into(), "Noise".into()],
        pca,
    )
    .groups(vec![
        "Low".into(),
        "Low".into(),
        "Low".into(),
        "Low".into(),
        "High".into(),
        "High".into(),
        "High".into(),
        "High".into(),
    ]);

    run_headless(|ui| {
        par.show(ui);
        Plot::new("multi_plot").show(ui, |plot_ui| {
            plot_ui.andrews_plot(andrews);
            plot_ui.biplot(biplot);
        });
    });
}

#[cfg(feature = "triangulation")]
#[test]
fn delaunay_voronoi_tricontour_and_tripcolor_render() {
    let pts = vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.5, 0.45],
        [0.5, 0.45], // deliberate duplicate to exercise deduplication
    ];
    let mesh = delaunay_triangulate(&pts);
    assert_eq!(mesh.points.len(), 5);
    assert_eq!(mesh.triangles.len(), 4);

    let clip = PlotBounds::from_min_max([-0.5, -0.5], [1.5, 1.5]);
    let vcells = compute_voronoi_cells(&pts, clip);
    assert_eq!(vcells.len(), 5);
    assert!(vcells.iter().all(|c| c.polygon.len() >= 3));

    let z = vec![0.0, 1.0, 2.0, 1.0, 1.5, 999.0];
    let tri_wire = TriPlot::from_points("tri_w", &pts).show_vertices(true);
    let tri_c = TriContour::from_points("tri_c", &pts, &z, ContourLevels::Count(5));
    assert!(tri_c.segment_count() > 0);
    let vor = VoronoiPlot::new("vor_demo", &pts, Some(clip));

    run_headless(|ui| {
        Plot::new("tri_plot_view").show(ui, |plot_ui| {
            plot_ui.tri_plot(tri_wire);
            plot_ui.tri_contour(tri_c);
            plot_ui.voronoi_plot(vor);
        });
    });

    #[cfg(feature = "colormaps")]
    {
        let tri_pc = TriPColor::from_points("tri_pc", &pts, &z).colormap(Colormap::Plasma);
        let tri_cf = TriContourF::from_points(
            "tri_cf",
            &pts,
            &z,
            ContourLevels::Count(5),
            ContourExtend::Both,
        )
        .colormap(Colormap::Viridis);
        run_headless(|ui| {
            Plot::new("tri_cmap_view").show(ui, |plot_ui| {
                plot_ui.tri_pcolor(tri_pc);
                plot_ui.tri_contourf(tri_cf);
            });
        });
    }
}

#[test]
fn treemap_mosaic_sankey_chord_and_network_render() {
    let nodes = vec![
        TreemapNode { label: "Root".into(), parent: None, value: 0.0, color_val: Some(0.5) },
        TreemapNode { label: "A".into(), parent: Some(0), value: 60.0, color_val: Some(0.2) },
        TreemapNode { label: "B".into(), parent: Some(0), value: 30.0, color_val: Some(0.6) },
        TreemapNode { label: "C".into(), parent: Some(0), value: 10.0, color_val: Some(0.9) },
    ];
    let tm_bounds = Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0));
    let layout = layout_treemap(&nodes, 0, tm_bounds, TreemapTiling::Squarified);
    let leaf_area: f32 = layout
        .iter()
        .filter(|r| r.depth == 1)
        .map(|r| r.rect.area())
        .sum();
    assert!(leaf_area > 0.0 && leaf_area <= tm_bounds.area());

    let treemap = Treemap::new("tm_demo", nodes).title("Squarified Treemap");
    let mosaic = MosaicPlot::new(
        "mos_demo",
        vec!["Pass".into(), "Fail".into()],
        vec!["Group1".into(), "Group2".into()],
        GridBuffer::from_vec(vec![40.0, 15.0, 10.0, 35.0], 2),
    );

    // Sankey DAG + cycle detection check
    let cyc_links = vec![
        SankeyLink { source: 0, target: 1, value: 5.0, color: None },
        SankeyLink { source: 1, target: 0, value: 3.0, color: None },
    ];
    assert_eq!(
        compute_sankey_layout(2, &cyc_links, false, 4).unwrap_err(),
        SankeyError::CycleDetected
    );
    assert!(compute_sankey_layout(2, &cyc_links, true, 4).is_ok());

    let dag_links = vec![
        SankeyLink { source: 0, target: 2, value: 40.0, color: None },
        SankeyLink { source: 1, target: 2, value: 25.0, color: None },
        SankeyLink { source: 2, target: 3, value: 45.0, color: None },
        SankeyLink { source: 2, target: 4, value: 20.0, color: None },
    ];
    let sankey = SankeyPlot::new(
        "sankey_demo",
        vec!["Coal", "Solar", "Grid", "Homes", "Industry"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        dag_links,
    );
    assert!(sankey.layout().is_ok());

    let chord = ChordPlot::new(
        "chord_demo",
        vec!["North".into(), "East".into(), "South".into()],
        GridBuffer::from_vec(vec![0.0, 12.0, 8.0, 12.0, 0.0, 5.0, 8.0, 5.0, 0.0], 3),
    );

    let net = NetworkPlot::new(
        "net_demo",
        vec![
            NetworkNode { label: "A".into(), pos: None, size: 10.0, color: None },
            NetworkNode { label: "B".into(), pos: None, size: 12.0, color: None },
            NetworkNode { label: "C".into(), pos: None, size: 8.0, color: None },
        ],
        vec![
            NetworkEdge { src: 0, dst: 1, weight: 2.0, directed: true, curvature: 0.25, color: None },
            NetworkEdge { src: 1, dst: 2, weight: 1.5, directed: false, curvature: 0.0, color: None },
        ],
        NetworkLayout::ForceDirected { iterations: 40 },
    );
    assert_eq!(net.positions().len(), 3);

    run_headless(|ui| {
        treemap.show(ui);
        mosaic.show(ui);
        sankey.show(ui);
        chord.show(ui);
        net.show(ui);
    });
}
