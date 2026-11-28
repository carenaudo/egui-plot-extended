//! Statistical and distribution plots: Histogram, FFT-KDE, Ridgeline, Hexbin, Violin, Raincloud,
//! Boxen, BoxPlotExt, Swarm, BarChartExt, PointPlot, ECDF, Kaplan-Meier, QQ, RegPlot, and ResidualPlot.

use std::sync::Arc;

use eframe::egui;
use egui::Color32;
use egui_plot::{Legend, Orientation};
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    UnivariateKde,
    Categorical,
    Bivariate,
    RegressionAndSurvival,
}

struct App {
    tab: Tab,
    data_a: Arc<[f64]>,
    data_b: Arc<[f64]>,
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
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        out.push(shift + z * scale);
    }
    out
}

impl Default for App {
    fn default() -> Self {
        let a = synthetic_normal(1_200, 0x1234_5678_9ABC_DEF0, 0.0, 1.0);
        let b = synthetic_normal(1_200, 0xCAFE_BABE_1234_5678, 1.6, 0.75);
        let x2 = synthetic_normal(3_500, 0xAAAA_BBBB_CCCC_DDDD, 0.0, 1.0);
        let noise = synthetic_normal(3_500, 0x9999_8888_7777_6666, 0.0, 0.7);
        let y2: Vec<f64> = x2
            .iter()
            .zip(&noise)
            .map(|(&x, &e)| 0.65 * x + e)
            .collect();
        Self {
            tab: Tab::UnivariateKde,
            data_a: Arc::from(a),
            data_b: Arc::from(b),
            data_2d_x: Arc::from(x2),
            data_2d_y: Arc::from(y2),
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("stat_tabs").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.tab, Tab::UnivariateKde, "Hist, KDE & Ridgeline");
                ui.selectable_value(
                    &mut self.tab,
                    Tab::Categorical,
                    "Violin, Raincloud, Boxen, Swarm & Bar",
                );
                ui.selectable_value(&mut self.tab, Tab::Bivariate, "Hexbin, Hist2D & KDE2D");
                ui.selectable_value(
                    &mut self.tab,
                    Tab::RegressionAndSurvival,
                    "RegPlot, ECDF, Kaplan-Meier & QQ",
                );
            });
        });

        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::UnivariateKde => self.show_univariate(ui),
            Tab::Categorical => self.show_categorical(ui),
            Tab::Bivariate => self.show_bivariate(ui),
            Tab::RegressionAndSurvival => self.show_regression_survival(ui),
        });
    }
}

impl App {
    fn show_univariate(&self, ui: &mut egui::Ui) {
        ui.columns(2, |cols| {
            PlotExt::new("hist_kde")
                .theme(PlotTheme::seaborn_whitegrid())
                .x_label("Value")
                .y_label("Density")
                .configure(|p| p.legend(Legend::default()))
                .show(&mut cols[0], |plot_ui| {
                    plot_ui.histogram(
                        Histogram::new("Sample A", Arc::clone(&self.data_a))
                            .series("Sample B", Arc::clone(&self.data_b), Color32::from_rgb(217, 83, 25))
                            .norm(HistNorm::Density)
                            .multiple(HistMultiple::Layer),
                    );
                    plot_ui.kde_plot(
                        KdePlot::new("FFT-KDE A", Arc::clone(&self.data_a))
                            .color(Color32::from_rgb(0, 80, 160)),
                    );
                    plot_ui.kde_plot(
                        KdePlot::new("FFT-KDE B", Arc::clone(&self.data_b))
                            .color(Color32::from_rgb(170, 40, 10)),
                    );
                });

            PlotExt::new("ridgeline")
                .theme(PlotTheme::publication_light())
                .x_label("Value")
                .y_label("Group")
                .show(&mut cols[1], |plot_ui| {
                    plot_ui.ridgeline_plot(
                        RidgelinePlot::new("Ridgeline")
                            .group("Baseline", Arc::clone(&self.data_a), Color32::from_rgb(0, 114, 189))
                            .group("Shifted", Arc::clone(&self.data_b), Color32::from_rgb(217, 83, 25)),
                    );
                });
        });
    }

    fn show_categorical(&self, ui: &mut egui::Ui) {
        let g1: Arc<[f64]> = Arc::from(&self.data_a[..250]);
        let g2: Arc<[f64]> = Arc::from(&self.data_b[..250]);
        let swarm_vals: Arc<[f64]> = Arc::from(&self.data_a[..45]);

        PlotExt::new("categorical_suite")
            .theme(PlotTheme::seaborn_whitegrid())
            .x_scale(AxisScale::categorical([
                "Box", "Split Violin", "Raincloud", "Boxen", "Swarm", "Bar+CI",
            ]))
            .y_label("Measurement")
            .configure(|p| p.legend(Legend::default()))
            .show(ui, |plot_ui| {
                plot_ui.box_plot_ext(
                    BoxPlotExt::new("BoxPlotExt")
                        .group(0.0, Arc::clone(&g1))
                        .notch(true)
                        .show_mean(true),
                );
                plot_ui.violin_plot(
                    ViolinPlot::new("Split Violin")
                        .split_group(
                            1.0,
                            Arc::clone(&g1),
                            Color32::from_rgb(0, 114, 189),
                            Arc::clone(&g2),
                            Color32::from_rgb(237, 177, 32),
                        )
                        .inner(ViolinInner::Quartiles),
                );
                plot_ui.raincloud_plot(
                    RaincloudPlot::new("Raincloud")
                        .orientation(Orientation::Vertical)
                        .group(2.0, Arc::clone(&g1), Color32::from_rgb(119, 172, 48)),
                );
                plot_ui.boxen_plot(
                    BoxenPlot::new("BoxenPlot")
                        .group(3.0, Arc::clone(&g2), Color32::from_rgb(126, 47, 142)),
                );
                plot_ui.swarm_plot(
                    SwarmPlot::new("SwarmPlot").group(
                        4.0,
                        swarm_vals,
                        Color32::from_rgb(217, 83, 25),
                    ),
                );
                plot_ui.bar_chart_ext(
                    BarChartExt::new()
                        .estimator(BarEstimator::Mean)
                        .error(BarError::BootstrapCi {
                            level: 0.95,
                            n_boot: 100,
                            seed: 7,
                        })
                        .series("Mean", Color32::from_rgb(77, 190, 238), vec![(5.0, g2)]),
                );
            });
    }

    fn show_bivariate(&self, ui: &mut egui::Ui) {
        ui.columns(3, |cols| {
            PlotExt::new("hexbin_demo")
                .theme(PlotTheme::publication_light())
                .x_label("X")
                .y_label("Y")
                .colorbar(
                    Colorbar::new(Colormap::Plasma, 0.0, 120.0).title("Count"),
                    ColorbarOrientation::Vertical,
                )
                .show(&mut cols[0], |plot_ui| {
                    plot_ui.hexbin(
                        Hexbin::new("Hexbin", &self.data_2d_x, &self.data_2d_y, (20, 20))
                            .colormap(Colormap::Plasma)
                            .edge_stroke((0.5, Color32::from_rgba_unmultiplied(20, 20, 20, 120))),
                    );
                });

            PlotExt::new("hist2d_demo")
                .theme(PlotTheme::dark_ide())
                .x_label("X")
                .y_label("Y")
                .show(&mut cols[1], |plot_ui| {
                    plot_ui.histogram_2d(
                        Histogram2D::new(
                            "Hist2D",
                            Arc::clone(&self.data_2d_x),
                            Arc::clone(&self.data_2d_y),
                        )
                        .bins((24, 24))
                        .colormap(Colormap::Viridis),
                    );
                });

            PlotExt::new("kde2d_demo")
                .theme(PlotTheme::dark_ide())
                .x_label("X")
                .y_label("Y")
                .show(&mut cols[2], |plot_ui| {
                    plot_ui.kde_2d(
                        Kde2D::new(
                            "KDE 2D HDR",
                            Arc::clone(&self.data_2d_x),
                            Arc::clone(&self.data_2d_y),
                        )
                        .grid_size((44, 44))
                        .hdr_levels(vec![0.25, 0.5, 0.8]),
                    );
                });
        });
    }

    fn show_regression_survival(&self, ui: &mut egui::Ui) {
        let rx: Arc<[f64]> = Arc::from((0..60).map(|i| i as f64 * 0.1).collect::<Vec<_>>());
        let ry: Arc<[f64]> = Arc::from(
            rx.iter()
                .enumerate()
                .map(|(i, &x)| 0.4 * x * x - 1.2 * x + 1.0 + self.data_a[i] * 0.45)
                .collect::<Vec<_>>(),
        );
        let km_times: Arc<[f64]> = Arc::from([1.0, 2.5, 4.0, 5.5, 7.0, 9.0, 11.0, 14.0]);
        let km_events: Arc<[bool]> = Arc::from([true, false, true, true, false, true, true, false]);

        ui.columns(2, |cols| {
            PlotExt::new("reg_residual")
                .theme(PlotTheme::seaborn_whitegrid())
                .x_label("x")
                .y_label("y")
                .configure(|p| p.legend(Legend::default()))
                .show(&mut cols[0], |plot_ui| {
                    plot_ui.reg_plot(
                        RegPlot::new("Polynomial (deg=2)", Arc::clone(&rx), Arc::clone(&ry))
                            .method(RegMethod::Polynomial(2))
                            .x_bins(Some(12)),
                    );
                    plot_ui.residual_plot(
                        ResidualPlot::new("LOESS Residuals", Arc::clone(&rx), Arc::clone(&ry))
                            .lowess(true),
                    );
                });

            PlotExt::new("ecdf_km_qq")
                .theme(PlotTheme::publication_light())
                .x_label("Time / Quantile")
                .y_label("Probability / Residual")
                .configure(|p| p.legend(Legend::default()))
                .show(&mut cols[1], |plot_ui| {
                    plot_ui.ecdf_plot(
                        EcdfPlot::new("ECDF (DKW 95% CI)", Arc::clone(&km_times)).dkw_alpha(0.05),
                    );
                    plot_ui.survival_plot(SurvivalPlot::new("Kaplan-Meier", km_times, km_events));
                    plot_ui.qq_plot(QqPlot::new("Normal QQ", Arc::from(&self.data_a[..200])));
                });
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1120.0, 700.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "egui_plot_ext — Statistical & Distribution Suite",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}
