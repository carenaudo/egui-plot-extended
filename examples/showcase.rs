//! Interactive showcase application covering every plot kind in `egui_plot_ext`.
//!
//! Run with: `cargo run --example showcase`

use std::sync::Arc;

use eframe::egui;
use egui::Color32;
use egui_plot::{Corner, Legend, Line, Orientation, PlotBounds, PlotPoints};
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Category {
    LiveAnimated,
    Core2D,
    StatisticalDistributions,
    StatisticalBivariateDiag,
    GridsFlowCluster,
    SignalControl,
    MultiPlotLayouts,
    NonCartesianFinancial,
    MultivariateTriangulation,
    HierarchyNetworks,
    Engine3D,
}

impl Category {
    const ALL: [Self; 11] = [
        Self::LiveAnimated,
        Self::Core2D,
        Self::StatisticalDistributions,
        Self::StatisticalBivariateDiag,
        Self::GridsFlowCluster,
        Self::SignalControl,
        Self::MultiPlotLayouts,
        Self::NonCartesianFinancial,
        Self::MultivariateTriangulation,
        Self::HierarchyNetworks,
        Self::Engine3D,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::LiveAnimated => "Live Motion (3D + Stream)",
            Self::Core2D => "Core 2D, Bands & Scales",
            Self::StatisticalDistributions => "Distributions & Categorical",
            Self::StatisticalBivariateDiag => "2D Density, Reg & Diagnostics",
            Self::GridsFlowCluster => "Grids, Fields & Clustering",
            Self::SignalControl => "Spectrogram, Bode & Nyquist",
            Self::MultiPlotLayouts => "Multi-Plot Layouts",
            Self::NonCartesianFinancial => "Polar, Pie, Ternary & OHLC",
            Self::MultivariateTriangulation => "Multivariate & Triangulation",
            Self::HierarchyNetworks => "Hierarchy & Flow Networks",
            Self::Engine3D => "3D Plots (All 10 Primitives)",
        }
    }

    fn subtabs(self) -> &'static [&'static str] {
        match self {
            Self::LiveAnimated => &["Live Stream + 3D Orbit"],
            Self::Core2D => &[
                "LineExt, PointsExt, StepLine, AbLine, Rug",
                "FilledAreaExt, StackedArea, Confidence, ErrorBars",
                "HeatmapExt, DensityScatter, PolygonExt",
                "Log / SymLog Scales & SecondaryAxis",
            ],
            Self::StatisticalDistributions => &[
                "Histogram, KdePlot, RidgelinePlot",
                "BoxPlotExt, ViolinPlot, RaincloudPlot, BoxenPlot",
                "SwarmPlot, BarChartExt, PointPlot",
            ],
            Self::StatisticalBivariateDiag => &[
                "Hexbin, Histogram2D, Kde2D",
                "RegPlot & ResidualPlot",
                "EcdfPlot, SurvivalPlot, QqPlot",
            ],
            Self::GridsFlowCluster => &[
                "Contour, ContourF & PColorMesh",
                "ArrowsExt, Barbs & StreamPlot",
                "Dendrogram & Clustermap",
            ],
            Self::SignalControl => &["STFT Spectrogram", "BodePlot & NyquistPlot"],
            Self::MultiPlotLayouts => &[
                "Subplots (GridSpec)",
                "FacetGrid",
                "JointGrid",
                "PairGrid & CornerPlot",
                "StackedPlot",
            ],
            Self::NonCartesianFinancial => &[
                "PolarPlot & RadarPlot",
                "PieChart (Donut) & TernaryPlot",
                "Candlestick & CandlestickVolumePlot",
                "WaterfallChart & FunnelChart",
            ],
            Self::MultivariateTriangulation => &[
                "ParallelCoordinates, AndrewsPlot, Biplot",
                "TriPlot, TriContour, TriContourF, TriPColor, VoronoiPlot",
            ],
            Self::HierarchyNetworks => &["Treemap & MosaicPlot", "SankeyPlot, ChordPlot, NetworkPlot"],
            Self::Engine3D => &[
                "SurfaceExt (surfc) & Wireframe3D",
                "Line3D, Scatter3D & Contour3D",
                "Isosurface, VolumeSlice & Mesh3D",
                "Bar3D & Quiver3D",
            ],
        }
    }
}

struct ShowcaseApp {
    category: Category,
    subtab: usize,
    preset: PlotThemePreset,
    animate: bool,
    phase: f64,
    camera3d: Camera3D,
    bars: Arc<[OhlcBar]>,
    volume: Arc<[f64]>,
    sample_a: Arc<[f64]>,
    sample_b: Arc<[f64]>,
    data_2d_x: Arc<[f64]>,
    data_2d_y: Arc<[f64]>,
}

fn synthetic_normal(n: usize, seed: u64, shift: f64, scale: f64) -> Vec<f64> {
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
        out.push(shift + scale * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos());
    }
    out
}

impl Default for ShowcaseApp {
    fn default() -> Self {
        let mut bars = Vec::with_capacity(240);
        let mut volume = Vec::with_capacity(240);
        let mut p = 100.0;
        for i in 0..240 {
            let d = ((i as f64 * 0.25).sin() + ((i % 9) as f64 - 4.0) * 0.16) * 0.65;
            let o = p;
            let c = (o + d).max(5.0);
            bars.push(OhlcBar {
                x: i as f64,
                open: o,
                high: o.max(c) + 0.55,
                low: o.min(c) - 0.5,
                close: c,
            });
            volume.push(1_200.0 + ((i * 29) % 800) as f64);
            p = c;
        }
        let x2 = synthetic_normal(1_800, 0xAAAA_BBBB_CCCC_DDDD, 0.0, 1.0);
        let noise = synthetic_normal(1_800, 0x1234_5678_9ABC_DEF0, 0.0, 0.65);
        let y2: Vec<f64> = x2.iter().zip(&noise).map(|(&x, &e)| 0.65 * x + e).collect();
        Self {
            category: Category::LiveAnimated,
            subtab: 0,
            preset: PlotThemePreset::PublicationLight,
            animate: true,
            phase: 0.0,
            camera3d: Camera3D::default(),
            bars: Arc::from(bars),
            volume: Arc::from(volume),
            sample_a: Arc::from(synthetic_normal(600, 0x1111_2222_3333_4444, 0.0, 1.0)),
            sample_b: Arc::from(synthetic_normal(600, 0x5555_6666_7777_8888, 1.5, 0.8)),
            data_2d_x: Arc::from(x2),
            data_2d_y: Arc::from(y2),
        }
    }
}

impl eframe::App for ShowcaseApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.animate {
            self.phase += 0.06;
            self.camera3d.yaw += 0.014;
            if self.category == Category::LiveAnimated || self.category == Category::Engine3D {
                ui.ctx().request_repaint();
            }
        }
        let theme = PlotTheme::from_preset(self.preset);

        egui::Panel::top("showcase_header").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("egui_plot_ext Showcase");
                ui.separator();
                ui.label("Theme:");
                for p in [
                    PlotThemePreset::PublicationLight,
                    PlotThemePreset::ClassicMatlab,
                    PlotThemePreset::SeabornDarkgrid,
                    PlotThemePreset::SeabornWhitegrid,
                    PlotThemePreset::DarkIde,
                ] {
                    ui.selectable_value(&mut self.preset, p, p.as_str());
                }
                ui.separator();
                ui.checkbox(&mut self.animate, "Animate Motion");
            });
            let tabs = self.category.subtabs();
            if tabs.len() > 1 {
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    for (idx, label) in tabs.iter().enumerate() {
                        ui.selectable_value(&mut self.subtab, idx, *label);
                    }
                });
            }
        });

        egui::Panel::left("showcase_nav")
            .resizable(true)
            .default_size(230.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                ui.strong("Plot Families");
                ui.separator();
                for cat in Category::ALL {
                    if ui.selectable_label(self.category == cat, cat.label()).clicked() {
                        self.category = cat;
                        self.subtab = 0;
                    }
                }
            });

        egui::CentralPanel::default().show(ui, |ui| match self.category {
            Category::LiveAnimated => self.show_live(ui, &theme),
            Category::Core2D => self.show_core2d(ui, &theme),
            Category::StatisticalDistributions => self.show_stat_distributions(ui, &theme),
            Category::StatisticalBivariateDiag => self.show_stat_bivariate_diag(ui, &theme),
            Category::GridsFlowCluster => self.show_grids_flow_cluster(ui, &theme),
            Category::SignalControl => self.show_signal_control(ui, &theme),
            Category::MultiPlotLayouts => self.show_layouts(ui, &theme),
            Category::NonCartesianFinancial => self.show_non_cart_fin(ui, &theme),
            Category::MultivariateTriangulation => self.show_multivariate_tri(ui, &theme),
            Category::HierarchyNetworks => self.show_hierarchy_networks(ui),
            Category::Engine3D => self.show_3d(ui, &theme),
        });
    }
}

impl ShowcaseApp {
    fn show_live(&mut self, ui: &mut egui::Ui, theme: &PlotTheme) {
        ui.columns(2, |cols| {
            let xs: Vec<f64> = (0..300).map(|i| i as f64 * 0.04).collect();
            let ys: Vec<f64> = xs
                .iter()
                .map(|&x| {
                    (x * 2.2 - self.phase).sin() * (-0.08 * x).exp()
                        + 0.3 * (x * 5.0 + self.phase).cos()
                })
                .collect();
            let upper: Vec<f64> = ys.iter().map(|&v| v + 0.25).collect();
            let lower: Vec<f64> = ys.iter().map(|&v| v - 0.25).collect();
            let sx: Vec<f64> = xs.iter().step_by(15).copied().collect();
            let sy: Vec<f64> = ys.iter().step_by(15).copied().collect();

            PlotExt::new("live_stream")
                .theme(theme.clone())
                .x_label("t (s)")
                .y_label("Amplitude")
                .configure(|p| p.legend(Legend::default()))
                .show(&mut cols[0], |plot_ui| {
                    plot_ui.filled_area_ext(
                        FilledAreaExt::new(
                            "Band",
                            Arc::from(xs.clone()),
                            Arc::from(lower),
                            Arc::from(upper),
                        )
                        .fill_color(Color32::from_rgba_unmultiplied(0, 114, 189, 55)),
                    );
                    plot_ui.line_ext(
                        LineExt::from_vecs("LineExt", xs, ys)
                            .color(theme.color(0))
                            .width(2.0),
                    );
                    plot_ui.step_line(
                        StepLine::new("Sampled StepLine", SeriesBuffer::from_vecs(sx, sy))
                            .color(theme.color(1))
                            .width(1.2),
                    );
                });

            let g: Vec<f64> = (-12..=12).map(|i| i as f64 * 0.25).collect();
            let mut z = Vec::with_capacity(g.len() * g.len());
            for &y in &g {
                for &x in &g {
                    let r = (x * x + y * y).sqrt();
                    z.push((r * 2.0 - self.phase * 0.8).cos() * (-0.2 * r).exp());
                }
            }
            Plot3D::new("live_orbit_3d")
                .theme(theme.clone())
                .title("Animated 3D Surface & Contours")
                .surface(
                    SurfaceExt::new(g.clone(), g, GridBuffer::from_vec(z, 25))
                        .colormap(Colormap::Plasma)
                        .shading(ShadingMode::SurfaceWithContours),
                )
                .show_with_camera(&mut cols[1], &mut self.camera3d);
        });
    }

    fn show_core2d(&self, ui: &mut egui::Ui, theme: &PlotTheme) {
        match self.subtab % 4 {
            0 => {
                let xs: Vec<f64> = (0..120).map(|i| i as f64 * 0.1).collect();
                let ys: Vec<f64> = xs.iter().map(|&x| (x * 0.8).sin() + 1.2).collect();
                let step_x: Vec<f64> = xs.iter().step_by(6).copied().collect();
                let step_y: Vec<f64> = xs.iter().step_by(6).map(|&x| (x * 0.5).cos() + 2.6).collect();
                let cvals: Vec<f64> = (0..step_x.len()).map(|i| i as f64 / step_x.len() as f64).collect();
                let sizes: Vec<f64> = (0..step_x.len()).map(|i| 20.0 + (i % 5) as f64 * 15.0).collect();

                PlotExt::new("showcase_core2d_0")
                    .theme(theme.clone())
                    .x_label("x")
                    .y_label("y")
                    .configure(|p| p.legend(Legend::default()))
                    .show(ui, |plot_ui| {
                        plot_ui.line(Line::new(
                            "egui_plot::Line ref",
                            PlotPoints::from_iter([[0.0, 1.2], [12.0, 1.2]]),
                        ));
                        plot_ui.line_ext(
                            LineExt::from_vecs("LineExt", xs, ys)
                                .color(theme.color(0))
                                .width(2.0),
                        );
                        plot_ui.step_line(
                            StepLine::new("StepLine", SeriesBuffer::from_vecs(step_x.clone(), step_y.clone()))
                                .step_where(StepWhere::Mid)
                                .color(theme.color(1)),
                        );
                        plot_ui.points_ext(
                            PointsExt::new("PointsExt (bubbles)", SeriesBuffer::from_vecs(step_x.clone(), step_y))
                                .size_values(&sizes, 3.0, 8.0)
                                .color_values(
                                    &cvals,
                                    Colormap::Plasma,
                                    &ColorNorm::Linear { vmin: 0.0, vmax: 1.0 },
                                ),
                        );
                        plot_ui.ab_line(AbLine::new("AbLine", 0.08, 0.7).color(theme.color(3)));
                        plot_ui.rug_plot(RugPlot::new("RugPlot", Arc::from(step_x)).side(RugSide::Bottom));
                    });
            }
            1 => {
                let x: Arc<[f64]> = Arc::from((0..80).map(|i| i as f64 * 0.1).collect::<Vec<_>>());
                let center: Arc<[f64]> = Arc::from(x.iter().map(|&v| (v * 0.8).sin() + 2.8).collect::<Vec<_>>());
                let lo: Arc<[f64]> = Arc::from(center.iter().map(|&v| v - 0.35).collect::<Vec<_>>());
                let hi: Arc<[f64]> = Arc::from(center.iter().map(|&v| v + 0.35).collect::<Vec<_>>());
                let l1: Arc<[f64]> = Arc::from(x.iter().map(|&v| 0.5 + 0.3 * v.sin().abs()).collect::<Vec<_>>());
                let l2: Arc<[f64]> = Arc::from(x.iter().map(|&v| 0.4 + 0.25 * v.cos().abs()).collect::<Vec<_>>());
                let ex: Vec<f64> = (0..10).map(|i| i as f64 * 0.8 + 0.4).collect();
                let ey: Vec<f64> = ex.iter().map(|&v| (v * 0.8).sin() + 2.8).collect();

                PlotExt::new("showcase_core2d_1")
                    .theme(theme.clone())
                    .x_label("x")
                    .y_label("y")
                    .configure(|p| p.legend(Legend::default()))
                    .show(ui, |plot_ui| {
                        plot_ui.stacked_area(
                            StackedArea::new(Arc::clone(&x))
                                .baseline(StackBaseline::Zero)
                                .layer("Stacked A", l1, theme.color(0))
                                .layer("Stacked B", l2, theme.color(1)),
                        );
                        plot_ui.filled_area_ext(
                            FilledAreaExt::new("FilledAreaExt", Arc::clone(&x), Arc::clone(&lo), Arc::clone(&hi))
                                .fill_color(Color32::from_rgba_unmultiplied(126, 47, 142, 45)),
                        );
                        plot_ui.confidence_line(
                            ConfidenceLine::from_precomputed("ConfidenceLine", x, center, lo, hi)
                                .color(theme.color(2)),
                        );
                        plot_ui.error_bars(
                            ErrorBars::new("ErrorBars", SeriesBuffer::from_vecs(ex, ey))
                                .y_err(Arc::from(vec![0.22; 10]))
                                .style(ErrorBarStyle::Whisker)
                                .color(theme.color(3)),
                        );
                    });
            }
            2 => {
                let outer = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 6.0], [5.5, 4.0], [0.0, 6.0]];
                let hole = vec![[2.5, 1.5], [4.5, 1.5], [4.5, 3.2], [2.5, 3.2]];
                let mut hm_vals = Vec::with_capacity(24 * 24);
                for r in 0..24 {
                    for c in 0..24 {
                        hm_vals.push((r as f64 * 0.3).sin() * (c as f64 * 0.3).cos());
                    }
                }
                ui.columns(2, |cols| {
                    PlotExt::new("showcase_hm")
                        .theme(theme.clone())
                        .colorbar(Colorbar::new(Colormap::Viridis, -1.0, 1.0), ColorbarOrientation::Vertical)
                        .show(&mut cols[0], |plot_ui| {
                            plot_ui.heatmap_ext(
                                HeatmapExt::new("HeatmapExt", GridBuffer::from_vec(hm_vals, 24))
                                    .extent(0.0, 10.0, 0.0, 6.0)
                                    .colormap(Colormap::Viridis)
                                    .annotations(AnnotMode::Never),
                            );
                            plot_ui.polygon_ext(
                                PolygonExt::with_holes("PolygonExt (holed)", outer, vec![hole])
                                    .fill_color(Color32::from_rgba_unmultiplied(255, 255, 255, 80))
                                    .stroke((2.0, Color32::WHITE)),
                            );
                        });
                    PlotExt::new("showcase_ds")
                        .theme(PlotTheme::dark_ide())
                        .x_label("X")
                        .y_label("Y")
                        .show(&mut cols[1], |plot_ui| {
                            plot_ui.density_scatter(
                                DensityScatter::new(
                                    "DensityScatter",
                                    SeriesBuffer::from_arcs(
                                        Arc::clone(&self.data_2d_x),
                                        Arc::clone(&self.data_2d_y),
                                    ),
                                )
                                .colormap(Colormap::Inferno)
                                .transfer(TransferFn::Log1p),
                            );
                        });
                });
            }
            _ => {
                let xs: Vec<f64> = (1..=100)
                    .map(|i| 10.0_f64.powf(-1.0 + 3.0 * (i as f64 / 100.0)))
                    .collect();
                let ys: Vec<f64> = xs.iter().map(|&x| (x * 0.4).powf(1.3)).collect();
                let sec: Vec<f64> = xs.iter().map(|&x| 20.0 - 0.1 * x).collect();
                PlotExt::new("showcase_log_secondary")
                    .theme(theme.clone())
                    .x_scale(AxisScale::log10())
                    .y_scale(AxisScale::SymLog {
                        linthresh: 1.0,
                        base: 10.0,
                    })
                    .x_label("Frequency (Log10)")
                    .y_label("Gain (SymLog)")
                    .secondary_y(SecondaryAxis::new((0.0, 20.0), (0.0, 25.0)).label("Phase / Aux"))
                    .configure(|p| p.legend(Legend::default()))
                    .show(ui, |plot_ui| {
                        plot_ui.line_ext(
                            LineExt::from_vecs("Log/SymLog curve", xs.clone(), ys).color(theme.color(0)),
                        );
                        plot_ui.line_ext(
                            LineExt::from_vecs("Secondary axis curve", xs, sec).color(theme.color(1)),
                        );
                    });
            }
        }
    }

    fn show_stat_distributions(&self, ui: &mut egui::Ui, theme: &PlotTheme) {
        match self.subtab % 3 {
            0 => ui.columns(2, |cols| {
                PlotExt::new("stat_hist_kde")
                    .theme(theme.clone())
                    .x_label("x")
                    .y_label("Density")
                    .configure(|p| p.legend(Legend::default()))
                    .show(&mut cols[0], |plot_ui| {
                        plot_ui.histogram(
                            Histogram::new("Group A", Arc::clone(&self.sample_a))
                                .series("Group B", Arc::clone(&self.sample_b), theme.color(1))
                                .norm(HistNorm::Density),
                        );
                        plot_ui.kde_plot(
                            KdePlot::new("KDE A", Arc::clone(&self.sample_a)).color(theme.color(0)),
                        );
                    });

                PlotExt::new("stat_ridgeline")
                    .theme(theme.clone())
                    .x_label("Value")
                    .y_label("Group")
                    .show(&mut cols[1], |plot_ui| {
                        plot_ui.ridgeline_plot(
                            RidgelinePlot::new("RidgelinePlot")
                                .group("Control", Arc::clone(&self.sample_a), theme.color(0))
                                .group("Treatment", Arc::clone(&self.sample_b), theme.color(1)),
                        );
                    });
            }),
            1 => {
                PlotExt::new("stat_box_violin_rain_boxen")
                    .theme(theme.clone())
                    .x_scale(AxisScale::categorical(["BoxPlotExt", "ViolinPlot", "Raincloud", "BoxenPlot"]))
                    .y_label("Value")
                    .show(ui, |plot_ui| {
                        plot_ui.box_plot_ext(
                            BoxPlotExt::new("BoxPlotExt")
                                .group(0.0, Arc::clone(&self.sample_a))
                                .notch(true)
                                .show_mean(true),
                        );
                        plot_ui.violin_plot(
                            ViolinPlot::new("ViolinPlot")
                                .split_group(
                                    1.0,
                                    Arc::clone(&self.sample_a),
                                    theme.color(0),
                                    Arc::clone(&self.sample_b),
                                    theme.color(1),
                                )
                                .inner(ViolinInner::Quartiles),
                        );
                        plot_ui.raincloud_plot(
                            RaincloudPlot::new("RaincloudPlot")
                                .orientation(Orientation::Vertical)
                                .group(2.0, Arc::clone(&self.sample_a), theme.color(2)),
                        );
                        plot_ui.boxen_plot(
                            BoxenPlot::new("BoxenPlot").group(3.0, Arc::clone(&self.sample_b), theme.color(3)),
                        );
                    });
            }
            _ => {
                let s0: Arc<[f64]> = Arc::from(&self.sample_a[..80]);
                let s1: Arc<[f64]> = Arc::from(&self.sample_b[..80]);
                ui.columns(2, |cols| {
                    PlotExt::new("stat_swarm_point")
                        .theme(theme.clone())
                        .x_scale(AxisScale::categorical(["Control", "Treatment"]))
                        .y_label("Value")
                        .show(&mut cols[0], |plot_ui| {
                            plot_ui.swarm_plot(
                                SwarmPlot::new("SwarmPlot")
                                    .group(0.0, Arc::clone(&s0), theme.color(0))
                                    .group(1.0, Arc::clone(&s1), theme.color(1)),
                            );
                            plot_ui.point_plot(
                                PointPlot::new()
                                    .series("Mean +- SE", Color32::BLACK, vec![(0.0, s0.clone()), (1.0, s1.clone())]),
                            );
                        });
                    PlotExt::new("stat_barchart_ext")
                        .theme(theme.clone())
                        .x_scale(AxisScale::categorical(["Baseline", "Optimized"]))
                        .y_label("Metric")
                        .configure(|p| p.legend(Legend::default()))
                        .show(&mut cols[1], |plot_ui| {
                            plot_ui.bar_chart_ext(
                                BarChartExt::new()
                                    .series("Arm A", theme.color(0), vec![(0.0, s0), (1.0, s1)])
                                    .series(
                                        "Arm B",
                                        theme.color(1),
                                        vec![
                                            (0.0, Arc::clone(&self.sample_a)),
                                            (1.0, Arc::clone(&self.sample_b)),
                                        ],
                                    ),
                            );
                        });
                });
            }
        }
    }

    fn show_stat_bivariate_diag(&self, ui: &mut egui::Ui, theme: &PlotTheme) {
        match self.subtab % 3 {
            0 => ui.columns(3, |cols| {
                PlotExt::new("biv_hexbin")
                    .theme(PlotTheme::dark_ide())
                    .x_label("X")
                    .y_label("Y")
                    .colorbar(Colorbar::new(Colormap::Plasma, 0.0, 28.0), ColorbarOrientation::Vertical)
                    .show(&mut cols[0], |plot_ui| {
                        plot_ui.hexbin(
                            Hexbin::new("Hexbin", &self.data_2d_x, &self.data_2d_y, (18, 18))
                                .colormap(Colormap::Plasma),
                        );
                    });
                PlotExt::new("biv_hist2d")
                    .theme(theme.clone())
                    .x_label("X")
                    .y_label("Y")
                    .show(&mut cols[1], |plot_ui| {
                        plot_ui.histogram_2d(
                            Histogram2D::new(
                                "Histogram2D",
                                Arc::clone(&self.data_2d_x),
                                Arc::clone(&self.data_2d_y),
                            )
                            .bins((24, 24))
                            .colormap(Colormap::Viridis),
                        );
                    });
                PlotExt::new("biv_kde2d")
                    .theme(PlotTheme::dark_ide())
                    .x_label("X")
                    .y_label("Y")
                    .show(&mut cols[2], |plot_ui| {
                        plot_ui.kde_2d(
                            Kde2D::new(
                                "Kde2D HDR",
                                Arc::clone(&self.data_2d_x),
                                Arc::clone(&self.data_2d_y),
                            )
                            .grid_size((44, 44))
                            .hdr_levels(vec![0.25, 0.5, 0.8]),
                        );
                    });
            }),
            1 => {
                let rx: Arc<[f64]> = Arc::from((0..60).map(|i| i as f64 * 0.1).collect::<Vec<_>>());
                let ry: Arc<[f64]> = Arc::from(
                    rx.iter()
                        .enumerate()
                        .map(|(i, &x)| 0.45 * x * x - 1.1 * x + 0.8 + self.sample_a[i] * 0.4)
                        .collect::<Vec<_>>(),
                );
                ui.columns(2, |cols| {
                    PlotExt::new("stat_regplot")
                        .theme(theme.clone())
                        .x_label("x")
                        .y_label("y")
                        .show(&mut cols[0], |plot_ui| {
                            plot_ui.reg_plot(
                                RegPlot::new("RegPlot (Poly 2)", Arc::clone(&rx), Arc::clone(&ry))
                                    .method(RegMethod::Polynomial(2)),
                            );
                        });
                    PlotExt::new("stat_resid")
                        .theme(theme.clone())
                        .x_label("x")
                        .y_label("Residual")
                        .show(&mut cols[1], |plot_ui| {
                            plot_ui.residual_plot(ResidualPlot::new("ResidualPlot", rx, ry).lowess(true));
                        });
                });
            }
            _ => {
                let times: Arc<[f64]> = Arc::from((1..=80).map(|i| i as f64 * 0.4).collect::<Vec<_>>());
                let events: Arc<[bool]> = Arc::from((1..=80).map(|i| i % 4 != 0).collect::<Vec<_>>());
                ui.columns(2, |cols| {
                    PlotExt::new("stat_ecdf_surv")
                        .theme(theme.clone())
                        .x_label("Value / Time")
                        .y_label("Proportion / Survival")
                        .configure(|p| p.legend(Legend::default()))
                        .show(&mut cols[0], |plot_ui| {
                            plot_ui.ecdf_plot(EcdfPlot::new("EcdfPlot", Arc::clone(&self.sample_a)));
                            plot_ui.survival_plot(SurvivalPlot::new("SurvivalPlot", times, events));
                        });
                    PlotExt::new("stat_qq")
                        .theme(theme.clone())
                        .x_label("Theoretical Quantiles")
                        .y_label("Sample Quantiles")
                        .show(&mut cols[1], |plot_ui| {
                            plot_ui.qq_plot(QqPlot::new("QqPlot", Arc::clone(&self.sample_a)));
                        });
                });
            }
        }
    }

    fn show_grids_flow_cluster(&self, ui: &mut egui::Ui, theme: &PlotTheme) {
        match self.subtab % 3 {
            0 => {
                let xs: Vec<f64> = (-12..=12).map(|i| i as f64 * 0.25).collect();
                let mut z = Vec::new();
                for &y in &xs {
                    for &x in &xs {
                        z.push((x * 1.1).sin() * (y * 1.1).cos() + 0.1 * (x * x - y * y));
                    }
                }
                let grid = GridBuffer::from_vec(z, xs.len());
                let cf = ContourF::new(
                    "ContourF",
                    xs.clone(),
                    xs.clone(),
                    grid.clone(),
                    ContourLevels::Count(10),
                )
                .extend(ContourExtend::Both)
                .colormap(Colormap::RdBu)
                .line_overlay(true, Some(ClabelConfig::default()));
                let c_line = Contour::new("Contour", &xs, &xs, &grid, ContourLevels::Count(8))
                    .colormap(Colormap::Plasma);

                ui.columns(2, |cols| {
                    PlotExt::new("grid_contourf")
                        .theme(theme.clone())
                        .colorbar(cf.colorbar(), ColorbarOrientation::Vertical)
                        .show(&mut cols[0], |plot_ui| {
                            plot_ui.contourf(cf);
                        });
                    let xe = vec![0.0, 1.0, 2.5, 4.5, 7.0, 10.0];
                    let ye = vec![0.0, 0.8, 2.0, 3.8, 6.0];
                    let pm = PColorMesh::rectilinear(
                        "PColorMesh",
                        xe,
                        ye,
                        GridBuffer::from_vec((0..20).map(|k| (k as f64 * 0.4).sin()).collect(), 5),
                    )
                    .colormap(Colormap::Viridis);
                    PlotExt::new("grid_contour_pcolor")
                        .theme(theme.clone())
                        .show(&mut cols[1], |plot_ui| {
                            plot_ui.pcolormesh(pm);
                            plot_ui.contour(c_line);
                        });
                });
            }
            1 => {
                let coords: Vec<f64> = (-5..=5).map(|i| i as f64).collect();
                let (mut qx, mut qy, mut qu, mut qv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for &y in &coords {
                    for &x in &coords {
                        qx.push(x);
                        qy.push(y);
                        qu.push(-y);
                        qv.push(x);
                    }
                }
                let u_grid = GridBuffer::from_vec(qu.clone(), coords.len());
                let v_grid = GridBuffer::from_vec(qv.clone(), coords.len());
                ui.columns(2, |cols| {
                    PlotExt::new("flow_quiver_barbs")
                        .theme(theme.clone())
                        .configure(|p| p.data_aspect(1.0))
                        .show(&mut cols[0], |plot_ui| {
                            plot_ui.arrows_ext(
                                ArrowsExt::new("ArrowsExt", qx, qy, qu, qv)
                                    .pivot(ArrowPivot::Mid)
                                    .color_by_magnitude(Colormap::Viridis)
                                    .quiver_key(QuiverKey {
                                        length: 4.0,
                                        label: "4 m/s".into(),
                                        corner: Corner::RightTop,
                                    }),
                            );
                            plot_ui.barbs(Barbs::new(
                                "Barbs",
                                vec![-4.0, 0.0, 4.0],
                                vec![-4.0, -4.0, -4.0],
                                vec![15.0, 25.0, 45.0],
                                vec![5.0, 10.0, -10.0],
                            ));
                        });
                    PlotExt::new("flow_streamplot")
                        .theme(PlotTheme::dark_ide())
                        .configure(|p| p.data_aspect(1.0))
                        .show(&mut cols[1], |plot_ui| {
                            plot_ui.stream_plot(
                                StreamPlot::new(
                                    "StreamPlot",
                                    &coords,
                                    &coords,
                                    &u_grid,
                                    &v_grid,
                                    StreamPlotConfig::default(),
                                )
                                .color_by_speed(Colormap::Plasma)
                                .linewidth_by_speed(true),
                            );
                        });
                });
            }
            _ => {
                let rows_data = [
                    [1.0, 1.2, 0.1, 0.2],
                    [1.1, 1.0, 0.2, 0.1],
                    [0.2, 0.1, 1.1, 1.3],
                    [0.1, 0.3, 1.0, 1.2],
                    [0.6, 0.5, 0.6, 0.5],
                ];
                let row_refs: Vec<&[f64]> = rows_data.iter().map(|r| r.as_slice()).collect();
                let tree = Arc::new(
                    agglomerative_cluster(&row_refs, DistanceMetric::Euclidean, LinkageMethod::Ward)
                        .expect("valid cluster tree"),
                );
                let flat: Vec<f64> = rows_data.iter().flatten().copied().collect();
                ui.columns(2, |cols| {
                    PlotExt::new("cluster_dendrogram")
                        .theme(theme.clone())
                        .show(&mut cols[0], |plot_ui| {
                            plot_ui.dendrogram(Dendrogram::new("Dendrogram", tree));
                        });
                    Clustermap::new("showcase_clustermap", GridBuffer::from_vec(flat, 4))
                        .row_labels(vec!["G1".into(), "G2".into(), "G3".into(), "G4".into(), "G5".into()])
                        .col_labels(vec!["F1".into(), "F2".into(), "F3".into(), "F4".into()])
                        .colormap(Colormap::Viridis)
                        .show(&mut cols[1]);
                });
            }
        }
    }

    fn show_signal_control(&self, ui: &mut egui::Ui, theme: &PlotTheme) {
        if self.subtab.is_multiple_of(2) {
            let sr = 1_000.0;
            let signal: Vec<f64> = (0..1_500)
                .map(|i| {
                    let t = i as f64 / sr;
                    (std::f64::consts::TAU * (40.0 + 110.0 * t) * t).sin()
                        + 0.6 * (std::f64::consts::TAU * 220.0 * t).sin()
                })
                .collect();
            let spec = Spectrogram::new(
                "Spectrogram",
                &signal,
                StftConfig {
                    sample_rate: sr,
                    ..Default::default()
                },
            );
            PlotExt::new("showcase_spec")
                .theme(theme.clone())
                .x_label("Time (s)")
                .y_label("Frequency (Hz)")
                .colorbar(Colorbar::new(Colormap::Magma, -60.0, 0.0).title("dB"), ColorbarOrientation::Vertical)
                .show(ui, |plot_ui| {
                    plot_ui.spectrogram(&spec);
                });
        } else {
            let freqs: Vec<f64> = (0..180)
                .map(|i| 10.0_f64.powf(-1.5 + 3.0 * (i as f64 / 179.0)))
                .collect();
            let bode = BodePlot::from_transfer_function("BodePlot", &[1.0], &[1.0, 3.0, 2.0, 0.0], &freqs);
            let nyq = NyquistPlot::from_transfer_function("NyquistPlot", &[1.0], &[1.0, 3.0, 2.0, 0.0], &freqs[15..]);
            ui.columns(2, |cols| {
                bode.show(&mut cols[0]);
                PlotExt::new("sc_nyq")
                    .theme(theme.clone())
                    .x_label("Re(H)")
                    .y_label("Im(H)")
                    .configure(|p| p.data_aspect(1.0).legend(Legend::default()))
                    .show(&mut cols[1], |plot_ui| {
                        plot_ui.nyquist_plot(nyq);
                    });
            });
        }
    }

    fn show_layouts(&self, ui: &mut egui::Ui, theme: &PlotTheme) {
        let n = 120usize;
        let x: Arc<[f64]> = Arc::from((0..n).map(|i| i as f64 * 0.05).collect::<Vec<_>>());
        let y: Arc<[f64]> = Arc::from(
            x.iter()
                .enumerate()
                .map(|(i, &v)| v * 0.7 + (i % 5) as f64 * 0.25)
                .collect::<Vec<_>>(),
        );
        let z: Arc<[f64]> = Arc::from(x.iter().map(|&v| (v * 2.0).sin() + 0.3 * v).collect::<Vec<_>>());
        let hue: Vec<String> = (0..n)
            .map(|i| if i % 2 == 0 { "Cohort A" } else { "Cohort B" }.to_owned())
            .collect();

        match self.subtab % 5 {
            0 => {
                let cells = [
                    GridCell::span(0, 0, 1, 2),
                    GridCell::new(0, 2),
                    GridCell::new(1, 0),
                    GridCell::span(1, 1, 1, 2),
                ];
                Subplots::new("showcase_subplots", 2, 3)
                    .width_ratios(vec![1.5, 1.0, 1.0])
                    .share_x(ShareAxis::Cols)
                    .title("Subplots (GridSpec spans)")
                    .show_cells(ui, &cells, |ui, idx, _slot, plot| {
                        let buf = SeriesBuffer::from_arcs(Arc::clone(&x), Arc::clone(&z));
                        plot.show(ui, |plot_ui| {
                            plot_ui.line_ext(LineExt::new(format!("Panel {idx}"), buf).color(theme.color(idx)));
                        });
                    });
            }
            1 => {
                let row_g: Vec<&str> = (0..n).map(|i| if i < 60 { "Split 1" } else { "Split 2" }).collect();
                let col_g: Vec<&str> = (0..n).map(|i| ["Low", "Med", "High"][i % 3]).collect();
                let hue_s: Vec<&str> = (0..n).map(|i| if i % 2 == 0 { "A" } else { "B" }).collect();
                let prepared = FacetGrid::new("showcase_facet", n)
                    .row_var("Row", &row_g)
                    .col_var("Col", &col_g)
                    .hue_var("Arm", &hue_s)
                    .title("FacetGrid (2x3)")
                    .build()
                    .expect("facet");
                prepared.show(ui, |plot_ui, slice| {
                    for (gi, hg) in slice.hue_groups().iter().enumerate() {
                        let gx = slice.gather_hue(&x, gi);
                        let gy = slice.gather_hue(&y, gi);
                        plot_ui.points_ext(
                            PointsExt::new(&hg.hue_key, SeriesBuffer::from_vecs(gx, gy))
                                .color(hg.color)
                                .radius(3.0)
                                .id(("sc_f", slice.row_idx(), slice.col_idx(), gi)),
                        );
                    }
                });
            }
            2 => {
                JointGrid::new("showcase_joint", x, y)
                    .hue(hue)
                    .kind(JointKind::Reg)
                    .marginal_kind(MarginalKind::HistKde)
                    .title("JointGrid with Marginal Hist+KDE & Regression")
                    .show(ui);
            }
            3 => ui.columns(2, |cols| {
                PairGrid::new(
                    "showcase_pairgrid",
                    vec![("X", Arc::clone(&x)), ("Y", Arc::clone(&y)), ("Z", Arc::clone(&z))],
                )
                .hue(hue.clone())
                .diag_kind(PairDiagKind::Kde)
                .lower_kind(PairOffDiagKind::Scatter)
                .upper_kind(PairOffDiagKind::Reg)
                .title("PairGrid")
                .build()
                .expect("pairgrid")
                .show(&mut cols[0]);

                CornerPlot::new("showcase_cornerplot", vec![("X", x), ("Y", y), ("Z", z)])
                    .hue(hue)
                    .corner(true)
                    .diag_kind(PairDiagKind::Hist)
                    .title("CornerPlot")
                    .build()
                    .expect("cornerplot")
                    .show(&mut cols[1]);
            }),
            _ => {
                StackedPlot::new("showcase_stacked", x)
                    .title("StackedPlot (Shared-X Stack)")
                    .x_label("Time (s)")
                    .channel("Velocity", y)
                    .channel("Signal", z)
                    .show(ui);
            }
        }
    }

    fn show_non_cart_fin(&self, ui: &mut egui::Ui, theme: &PlotTheme) {
        match self.subtab % 4 {
            0 => ui.columns(2, |cols| {
                let th: Vec<f64> = (0..=180).map(|i| i as f64 * 2.0).collect();
                let r: Vec<f64> = th.iter().map(|&d| 1.2 + (d.to_radians() * 3.0).cos() * 0.6).collect();
                PolarPlot::new("showcase_polar")
                    .theta_unit(ThetaUnit::Degrees)
                    .add_series(PolarSeries::Line {
                        name: "Polar Line".into(),
                        r,
                        theta: th,
                        color: theme.color(0),
                        width: 2.0,
                        closed: true,
                        fill_alpha: Some(0.18),
                    })
                    .add_series(PolarSeries::SectorBar {
                        name: "SectorBar".into(),
                        r: vec![1.5, 1.3, 1.8],
                        theta: vec![30.0, 150.0, 270.0],
                        widths: vec![30.0, 35.0, 35.0],
                        color: Color32::from_rgba_unmultiplied(217, 83, 25, 140),
                    })
                    .show(&mut cols[0]);

                RadarPlot::new(
                    "showcase_radar",
                    ["Metric A", "Metric B", "Metric C", "Metric D", "Metric E"]
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                )
                .series("Series 1", vec![9.5, 9.0, 8.6, 9.4, 9.8], theme.color(0))
                .series("Series 2", vec![6.5, 6.0, 7.2, 6.2, 8.0], theme.color(1))
                .show(&mut cols[1]);
            }),
            1 => ui.columns(2, |cols| {
                PieChart::new(
                    "showcase_pie",
                    ["A", "B", "C", "D"]
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    vec![42.0, 26.0, 19.0, 13.0],
                )
                .inner_radius(0.45)
                .show(&mut cols[0]);

                TernaryPlot::new("showcase_ternary", ["SiO2", "Al2O3", "CaO"])
                    .add_series(TernarySeries::Points {
                        name: "Samples".into(),
                        a: vec![0.6, 0.3, 0.25, 0.45],
                        b: vec![0.2, 0.5, 0.25, 0.3],
                        c: vec![0.2, 0.2, 0.5, 0.25],
                        color: theme.color(0),
                        radius: 5.5,
                    })
                    .show(&mut cols[1]);
            }),
            2 => ui.columns(2, |cols| {
                PlotExt::new("showcase_candle")
                    .theme(theme.clone())
                    .x_label("Bar")
                    .y_label("Price")
                    .show(&mut cols[0], |plot_ui| {
                        plot_ui.candlestick(
                            Candlestick::new("Candlestick (OHLC)", Arc::clone(&self.bars))
                                .style(CandlestickStyle::OhlcBar),
                        );
                    });
                CandlestickVolumePlot::new("showcase_ohlc_vol", Arc::clone(&self.bars), Arc::clone(&self.volume))
                    .gapless(true)
                    .show(&mut cols[1]);
            }),
            _ => ui.columns(2, |cols| {
                let steps = [
                    WaterfallStep { label: "Start".into(), value: 100.0, measure: WaterfallMeasure::Absolute },
                    WaterfallStep { label: "+Rev".into(), value: 45.0, measure: WaterfallMeasure::Relative },
                    WaterfallStep { label: "-Cost".into(), value: -28.0, measure: WaterfallMeasure::Relative },
                    WaterfallStep { label: "Net".into(), value: 0.0, measure: WaterfallMeasure::Total },
                ];
                PlotExt::new("showcase_waterfall")
                    .theme(theme.clone())
                    .y_label("Cumulative")
                    .show(&mut cols[0], |plot_ui| {
                        plot_ui.waterfall(WaterfallChart::new("WaterfallChart", &steps));
                    });
                FunnelChart::new(
                    "showcase_funnel",
                    ["Visit", "Trial", "Signup", "Paid"]
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    vec![1000.0, 620.0, 310.0, 145.0],
                )
                .show(&mut cols[1]);
            }),
        }
    }

    fn show_multivariate_tri(&self, ui: &mut egui::Ui, theme: &PlotTheme) {
        if self.subtab.is_multiple_of(2) {
            let a: Arc<[f64]> = Arc::from([1.0, 2.0, 3.0, 6.0, 7.0, 8.0]);
            let b: Arc<[f64]> = Arc::from([2.1, 3.8, 5.9, 11.8, 14.2, 16.0]);
            let c: Arc<[f64]> = Arc::from([5.0, 4.2, 3.5, 2.1, 1.4, 0.8]);
            let hues: Vec<String> = ["A", "A", "A", "B", "B", "B"].into_iter().map(str::to_owned).collect();
            let obs = [[1.0, 2.1, 5.0], [2.0, 3.8, 4.2], [3.0, 5.9, 3.5], [6.0, 11.8, 2.1], [7.0, 14.2, 1.4], [8.0, 16.0, 0.8]];
            let slices: Vec<&[f64]> = obs.iter().map(|r| r.as_slice()).collect();
            let pca = compute_pca_2d(&slices, true).expect("pca");

            ui.columns(2, |cols| {
                cols[0].vertical(|ui| {
                    ui.allocate_ui(egui::vec2(ui.available_width(), ui.available_height() * 0.5), |ui| {
                        ParallelCoordinates::new(
                            "sc_parcoords",
                            vec![("Len", Arc::clone(&a)), ("Mass", Arc::clone(&b)), ("Drag", Arc::clone(&c))],
                        )
                        .hue(hues.clone())
                        .show(ui);
                    });
                    PlotExt::new("sc_andrews").theme(theme.clone()).show(ui, |plot_ui| {
                        plot_ui.andrews_plot(AndrewsPlot::new("AndrewsPlot", vec![a, b, c]).hue(hues.clone()));
                    });
                });
                PlotExt::new("sc_biplot").theme(theme.clone()).show(&mut cols[1], |plot_ui| {
                    plot_ui.biplot(
                        Biplot::from_pca("Biplot", vec!["Len".into(), "Mass".into(), "Drag".into()], pca)
                            .groups(hues),
                    );
                });
            });
        } else {
            let pts: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.25, 0.72], [0.75, 0.28]];
            let z: Vec<f64> = pts
                .iter()
                .map(|&[x, y]| ((x - 0.5) * 4.0).cos() * ((y - 0.5) * 4.0).cos())
                .collect();
            let mesh = delaunay_triangulate(&pts);
            let clip = PlotBounds::from_min_max([-0.2, -0.2], [1.2, 1.2]);
            ui.columns(2, |cols| {
                PlotExt::new("sc_tricontourf").theme(theme.clone()).show(&mut cols[0], |plot_ui| {
                    plot_ui.tri_contourf(
                        TriContourF::from_points("TriContourF", &pts, &z, ContourLevels::Count(6), ContourExtend::Both)
                            .colormap(Colormap::Viridis),
                    );
                    plot_ui.tri_contour(TriContour::from_points("TriContour", &pts, &z, ContourLevels::Count(6)));
                    plot_ui.voronoi_plot(VoronoiPlot::new("VoronoiPlot", &pts, Some(clip)));
                });
                PlotExt::new("sc_tripcolor").theme(theme.clone()).show(&mut cols[1], |plot_ui| {
                    plot_ui.tri_pcolor(
                        TriPColor::from_points("TriPColor", &pts, &z).colormap(Colormap::Plasma),
                    );
                    plot_ui.tri_plot(TriPlot::new("TriPlot", mesh.points, mesh.triangles));
                });
            });
        }
    }

    fn show_hierarchy_networks(&self, ui: &mut egui::Ui) {
        if self.subtab.is_multiple_of(2) {
            ui.columns(2, |cols| {
                Treemap::new(
                    "sc_treemap",
                    vec![
                        TreemapNode { label: "Root".into(), parent: None, value: 0.0, color_val: Some(0.5) },
                        TreemapNode { label: "Core".into(), parent: Some(0), value: 42.0, color_val: Some(0.2) },
                        TreemapNode { label: "Stats".into(), parent: Some(0), value: 28.0, color_val: Some(0.45) },
                        TreemapNode { label: "3D".into(), parent: Some(0), value: 18.0, color_val: Some(0.7) },
                        TreemapNode { label: "Export".into(), parent: Some(0), value: 12.0, color_val: Some(0.9) },
                    ],
                )
                .show(&mut cols[0]);

                MosaicPlot::new(
                    "sc_mosaic",
                    vec!["Group A".into(), "Group B".into()],
                    vec!["Pass".into(), "Warn".into(), "Fail".into()],
                    GridBuffer::from_vec(vec![45.0, 12.0, 5.0, 22.0, 18.0, 14.0], 3),
                )
                .show(&mut cols[1]);
            });
        } else {
            ui.columns(3, |cols| {
                SankeyPlot::new(
                    "sc_sankey",
                    ["Input", "Filter", "Render", "SVG", "PNG"]
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    vec![
                        SankeyLink { source: 0, target: 1, value: 100.0, color: None },
                        SankeyLink { source: 1, target: 2, value: 75.0, color: None },
                        SankeyLink { source: 1, target: 3, value: 25.0, color: None },
                        SankeyLink { source: 2, target: 3, value: 35.0, color: None },
                        SankeyLink { source: 2, target: 4, value: 40.0, color: None },
                    ],
                )
                .show(&mut cols[0]);

                ChordPlot::new(
                    "sc_chord",
                    vec!["N1".into(), "N2".into(), "N3".into(), "N4".into()],
                    GridBuffer::from_vec(
                        vec![
                            0.0, 12.0, 5.0, 8.0,
                            12.0, 0.0, 9.0, 3.0,
                            5.0, 9.0, 0.0, 11.0,
                            8.0, 3.0, 11.0, 0.0,
                        ],
                        4,
                    ),
                )
                .show(&mut cols[1]);

                NetworkPlot::new(
                    "sc_network",
                    (0..6)
                        .map(|i| NetworkNode {
                            label: format!("V{i}"),
                            pos: None,
                            size: 8.0,
                            color: None,
                        })
                        .collect(),
                    vec![
                        NetworkEdge { src: 0, dst: 1, weight: 1.0, directed: false, curvature: 0.0, color: None },
                        NetworkEdge { src: 1, dst: 2, weight: 1.0, directed: false, curvature: 0.0, color: None },
                        NetworkEdge { src: 2, dst: 3, weight: 1.0, directed: false, curvature: 0.0, color: None },
                        NetworkEdge { src: 3, dst: 4, weight: 1.0, directed: false, curvature: 0.0, color: None },
                        NetworkEdge { src: 4, dst: 5, weight: 1.0, directed: false, curvature: 0.0, color: None },
                        NetworkEdge { src: 5, dst: 0, weight: 1.0, directed: false, curvature: 0.0, color: None },
                        NetworkEdge { src: 0, dst: 3, weight: 1.5, directed: true, curvature: 0.12, color: None },
                    ],
                    NetworkLayout::Circular,
                )
                .show(&mut cols[2]);
            });
        }
    }

    fn show_3d(&mut self, ui: &mut egui::Ui, theme: &PlotTheme) {
        let xs: Vec<f64> = (-12..=12).map(|i| i as f64 * 0.25).collect();
        let mut z = Vec::with_capacity(xs.len() * xs.len());
        for &y in &xs {
            for &x in &xs {
                let r = (x * x + y * y).sqrt();
                z.push((r * 1.9).cos() * (-0.2 * r).exp());
            }
        }
        let grid = GridBuffer::from_vec(z, 25);

        match self.subtab % 4 {
            0 => ui.columns(2, |cols| {
                Plot3D::new("sc_surface3d")
                    .theme(theme.clone())
                    .title("SurfaceExt (surfc)")
                    .surface(
                        SurfaceExt::new(xs.clone(), xs.clone(), grid.clone())
                            .colormap(Colormap::Viridis)
                            .shading(ShadingMode::SurfaceWithContours)
                            .wireframe_overlay(true),
                    )
                    .show_with_camera(&mut cols[0], &mut self.camera3d);

                Plot3D::new("sc_wireframe3d")
                    .theme(theme.clone())
                    .title("Wireframe3D")
                    .wireframe(Wireframe3D::new(xs.clone(), xs.clone(), grid).colormap(Colormap::Turbo))
                    .show_with_camera(&mut cols[1], &mut self.camera3d);
            }),
            1 => {
                let t: Vec<f64> = (0..180).map(|i| i as f64 * 0.08).collect();
                let hx: Vec<f64> = t.iter().map(|&v| v.cos() * 1.5).collect();
                let hy: Vec<f64> = t.iter().map(|&v| v.sin() * 1.5).collect();
                let hz: Vec<f64> = t.iter().map(|&v| -0.6 + v * 0.1).collect();
                ui.columns(2, |cols| {
                    Plot3D::new("sc_line_scatter3d")
                        .theme(theme.clone())
                        .title("Line3D & Scatter3D")
                        .line(Line3D::from_vecs("Helix", hx.clone(), hy.clone(), hz.clone()).color(theme.color(0)).width(2.0))
                        .scatter(
                            Scatter3D::from_vecs(
                                "Samples",
                                hx.into_iter().step_by(9).collect(),
                                hy.into_iter().step_by(9).collect(),
                                hz.into_iter().step_by(9).collect(),
                            )
                            .color(theme.color(1))
                            .radius(4.0),
                        )
                        .show_with_camera(&mut cols[0], &mut self.camera3d);

                    Plot3D::new("sc_contour3d")
                        .theme(theme.clone())
                        .title("Contour3D")
                        .contour3(Contour3D::new(xs.clone(), xs.clone(), grid).colormap(Colormap::Plasma))
                        .show_with_camera(&mut cols[1], &mut self.camera3d);
                });
            }
            2 => {
                let m = 16usize;
                let axis: Vec<f64> = (0..m).map(|i| -1.0 + 2.0 * (i as f64 / (m - 1) as f64)).collect();
                let mut vol = Vec::with_capacity(m * m * m);
                for &zv in &axis {
                    for &yv in &axis {
                        for &xv in &axis {
                            vol.push((xv * xv + yv * yv + zv * zv).sqrt());
                        }
                    }
                }
                let verts = vec![
                    [1.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, 1.2],
                    [0.0, 0.0, -1.2],
                ];
                let tris = vec![
                    [0, 2, 4],
                    [2, 1, 4],
                    [1, 3, 4],
                    [3, 0, 4],
                    [2, 0, 5],
                    [1, 2, 5],
                    [3, 1, 5],
                    [0, 3, 5],
                ];
                ui.columns(2, |cols| {
                    Plot3D::new("sc_iso_slice")
                        .theme(theme.clone())
                        .title("Isosurface & VolumeSlice")
                        .isosurface(Isosurface::new(&axis, &axis, &axis, &vol, 0.58).color(Color32::from_rgb(65, 165, 235)))
                        .volume_slice(VolumeSlice::new(axis.clone(), axis.clone(), axis, vol).z_slice(-0.5).colormap(Colormap::Inferno))
                        .show_with_camera(&mut cols[0], &mut self.camera3d);

                    Plot3D::new("sc_mesh3d")
                        .theme(theme.clone())
                        .title("Mesh3D (Indexed Octahedron)")
                        .mesh(Mesh3D::new(verts, tris).color(theme.color(2)).wireframe_overlay(true))
                        .show_with_camera(&mut cols[1], &mut self.camera3d);
                });
            }
            _ => {
                let bc: Vec<f64> = (0..6).map(|i| i as f64).collect();
                let bvals: Vec<f64> = (0..36)
                    .map(|k| (((k / 6) as f64 * 0.6).sin() + ((k % 6) as f64 * 0.6).cos() + 2.0) * 0.5)
                    .collect();
                let q = [-1.5, -0.5, 0.5, 1.5];
                let (mut qx, mut qy, mut qz, mut qu, mut qv, mut qw) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for &zv in &q[..3] {
                    for &yv in &q {
                        for &xv in &q {
                            qx.push(xv);
                            qy.push(yv);
                            qz.push(zv);
                            qu.push(-yv * 0.35);
                            qv.push(xv * 0.35);
                            qw.push(0.2);
                        }
                    }
                }
                ui.columns(2, |cols| {
                    Plot3D::new("sc_bar3d")
                        .theme(theme.clone())
                        .title("Bar3D")
                        .bar3(Bar3D::from_grid(&bc, &bc, &GridBuffer::from_vec(bvals, 6)).colormap(Colormap::Viridis))
                        .show_with_camera(&mut cols[0], &mut self.camera3d);

                    Plot3D::new("sc_quiver3d")
                        .theme(theme.clone())
                        .title("Quiver3D")
                        .quiver(Quiver3D::new(qx, qy, qz, qu, qv, qw).colormap(Colormap::Plasma))
                        .show_with_camera(&mut cols[1], &mut self.camera3d);
                });
            }
        }
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 780.0])
            .with_min_inner_size([720.0, 480.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "egui_plot_ext — Full Showcase",
        options,
        Box::new(|_cc| Ok(Box::new(ShowcaseApp::default()))),
    )
}
