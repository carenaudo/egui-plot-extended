//! Multivariate, triangulation, and structural diagrams: `ParallelCoordinates`, `AndrewsPlot`,
//! `Biplot`, `TriPlot`, `TriPColor`, `TriContourF`, `VoronoiPlot`, `Treemap`, `MosaicPlot`,
//! `SankeyPlot`, `ChordPlot`, and `NetworkPlot`.

use std::sync::Arc;

use eframe::egui;
use egui_plot::PlotBounds;
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Multivariate,
    TriangulationAndVoronoi,
    TreemapAndMosaic,
    FlowAndGraphs,
}

struct App {
    tab: Tab,
}

impl Default for App {
    fn default() -> Self {
        Self {
            tab: Tab::Multivariate,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("multi_tabs").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(
                    &mut self.tab,
                    Tab::Multivariate,
                    "ParallelCoords, Andrews & Biplot",
                );
                ui.selectable_value(
                    &mut self.tab,
                    Tab::TriangulationAndVoronoi,
                    "TriContourF, TriPlot & VoronoiPlot",
                );
                ui.selectable_value(&mut self.tab, Tab::TreemapAndMosaic, "Treemap & MosaicPlot");
                ui.selectable_value(
                    &mut self.tab,
                    Tab::FlowAndGraphs,
                    "SankeyPlot, ChordPlot & NetworkPlot",
                );
            });
        });

        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Multivariate => show_multivariate(ui),
            Tab::TriangulationAndVoronoi => show_triangulation(ui),
            Tab::TreemapAndMosaic => show_treemap_mosaic(ui),
            Tab::FlowAndGraphs => show_flow_graphs(ui),
        });
    }
}

fn show_multivariate(ui: &mut egui::Ui) {
    let a: Arc<[f64]> = Arc::from([1.0, 2.0, 3.0, 6.0, 7.0, 8.0]);
    let b: Arc<[f64]> = Arc::from([2.1, 3.8, 5.9, 11.8, 14.2, 16.0]);
    let c: Arc<[f64]> = Arc::from([5.0, 4.2, 3.5, 2.1, 1.4, 0.8]);
    let hues = vec!["Alpha", "Alpha", "Alpha", "Beta", "Beta", "Beta"]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();

    let par = ParallelCoordinates::new(
        "parcoords_demo",
        vec![("Length", Arc::clone(&a)), ("Mass", Arc::clone(&b)), ("Drag", Arc::clone(&c))],
    )
    .hue(hues.clone());

    let andrews = AndrewsPlot::new("andrews_demo", vec![a, b, c]).hue(hues.clone());
    let obs = [
        [1.0_f64, 2.1, 5.0],
        [2.0, 3.8, 4.2],
        [3.0, 5.9, 3.5],
        [6.0, 11.8, 2.1],
        [7.0, 14.2, 1.4],
        [8.0, 16.0, 0.8],
    ];
    let slices: Vec<&[f64]> = obs.iter().map(|r| r.as_slice()).collect();
    let pca = compute_pca_2d(&slices, true).expect("valid PCA");
    let biplot = Biplot::from_pca(
        "PCA Biplot",
        vec!["Length".into(), "Mass".into(), "Drag".into()],
        pca,
    )
    .groups(hues);

    ui.columns(2, |cols| {
        cols[0].vertical(|ui| {
            ui.allocate_ui(egui::vec2(ui.available_width(), ui.available_height() * 0.5), |ui| {
                par.show(ui);
            });
            PlotExt::new("andrews_view").show(ui, |plot_ui| {
                plot_ui.andrews_plot(andrews);
            });
        });
        PlotExt::new("biplot_view")
            .theme(PlotTheme::publication_light())
            .show(&mut cols[1], |plot_ui| {
                plot_ui.biplot(biplot);
            });
    });
}

fn show_triangulation(ui: &mut egui::Ui) {
    let pts: Vec<[f64; 2]> = vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.5, 0.5],
        [0.25, 0.7],
        [0.75, 0.3],
    ];
    let z: Vec<f64> = pts
        .iter()
        .map(|&[x, y]| ((x - 0.5) * 4.0).cos() * ((y - 0.5) * 4.0).cos())
        .collect();
    let clip = PlotBounds::from_min_max([-0.2, -0.2], [1.2, 1.2]);

    ui.columns(2, |cols| {
        PlotExt::new("tricontourf_demo")
            .theme(PlotTheme::publication_light())
            .show(&mut cols[0], |plot_ui| {
                plot_ui.tri_contourf(
                    TriContourF::from_points(
                        "TriContourF",
                        &pts,
                        &z,
                        ContourLevels::Count(7),
                        ContourExtend::Both,
                    )
                    .colormap(Colormap::Viridis),
                );
                plot_ui.tri_plot(TriPlot::from_points("Delaunay Edges", &pts).show_vertices(true));
            });

        PlotExt::new("voronoi_demo")
            .theme(PlotTheme::classic_matlab())
            .show(&mut cols[1], |plot_ui| {
                plot_ui.tri_pcolor(
                    TriPColor::from_points("TriPColor", &pts, &z).colormap(Colormap::Plasma),
                );
                plot_ui.voronoi_plot(VoronoiPlot::new("Voronoi Cells", &pts, Some(clip)));
            });
    });
}

fn show_treemap_mosaic(ui: &mut egui::Ui) {
    let nodes = vec![
        TreemapNode { label: "Rust".into(), parent: None, value: 0.0, color_val: Some(0.5) },
        TreemapNode { label: "Plot2D".into(), parent: Some(0), value: 45.0, color_val: Some(0.2) },
        TreemapNode { label: "Stats".into(), parent: Some(0), value: 30.0, color_val: Some(0.55) },
        TreemapNode { label: "Plot3D".into(), parent: Some(0), value: 25.0, color_val: Some(0.85) },
    ];
    let tm = Treemap::new("treemap_demo", nodes).title("Squarified Treemap");
    let mosaic = MosaicPlot::new(
        "mosaic_demo",
        vec!["Pass".into(), "Warn".into()],
        vec!["CPU".into(), "WGPU".into()],
        GridBuffer::from_vec(vec![82.0, 18.0, 74.0, 26.0], 2),
    );
    ui.columns(2, |cols| {
        tm.show(&mut cols[0]);
        mosaic.show(&mut cols[1]);
    });
}

fn show_flow_graphs(ui: &mut egui::Ui) {
    let sankey = SankeyPlot::new(
        "sankey_demo",
        ["Solar", "Hydro", "Grid", "Residential", "Industrial"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        vec![
            SankeyLink { source: 0, target: 2, value: 42.0, color: None },
            SankeyLink { source: 1, target: 2, value: 33.0, color: None },
            SankeyLink { source: 2, target: 3, value: 48.0, color: None },
            SankeyLink { source: 2, target: 4, value: 27.0, color: None },
        ],
    );
    let chord = ChordPlot::new(
        "chord_demo",
        ["North", "East", "South", "West"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        GridBuffer::from_vec(
            vec![
                0.0, 12.0, 8.0, 5.0,
                12.0, 0.0, 14.0, 7.0,
                8.0, 14.0, 0.0, 9.0,
                5.0, 7.0, 9.0, 0.0,
            ],
            4,
        ),
    );
    let net = NetworkPlot::new(
        "network_demo",
        ["Core", "Cache", "Stats", "3D", "Export"]
            .into_iter()
            .map(|l| NetworkNode { label: l.into(), pos: None, size: 12.0, color: None })
            .collect(),
        vec![
            NetworkEdge { src: 0, dst: 1, weight: 2.0, directed: true, curvature: 0.15, color: None },
            NetworkEdge { src: 0, dst: 2, weight: 1.5, directed: true, curvature: -0.15, color: None },
            NetworkEdge { src: 1, dst: 3, weight: 1.5, directed: true, curvature: 0.1, color: None },
            NetworkEdge { src: 2, dst: 4, weight: 2.0, directed: true, curvature: 0.1, color: None },
        ],
        NetworkLayout::ForceDirected { iterations: 60 },
    );

    ui.columns(3, |cols| {
        sankey.show(&mut cols[0]);
        chord.show(&mut cols[1]);
        net.show(&mut cols[2]);
    });
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1160.0, 720.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "egui_plot_ext — Multivariate, Triangulation & Structural",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}
