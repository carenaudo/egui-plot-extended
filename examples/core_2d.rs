//! Core 2D performance upgrades, axis scales, secondary axes, error bars, bands, and heatmaps.

use std::sync::Arc;

use eframe::egui;
use egui::{Color32, vec2};
use egui_plot::{Legend, Line, MarkerShape, PlotPoints};
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    LineAndPoints,
    BandsAndErrorBars,
    HeatmapAndDensity,
    ScalesAndSecondary,
}

struct App {
    tab: Tab,
}

impl Default for App {
    fn default() -> Self {
        Self {
            tab: Tab::LineAndPoints,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("core_2d_tabs").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.tab, Tab::LineAndPoints, "LineExt & PointsExt");
                ui.selectable_value(
                    &mut self.tab,
                    Tab::BandsAndErrorBars,
                    "Bands, Step, ErrorBars, PolygonExt",
                );
                ui.selectable_value(
                    &mut self.tab,
                    Tab::HeatmapAndDensity,
                    "HeatmapExt & DensityScatter",
                );
                ui.selectable_value(
                    &mut self.tab,
                    Tab::ScalesAndSecondary,
                    "Log/SymLog & SecondaryAxis",
                );
            });
        });

        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::LineAndPoints => show_line_and_points(ui),
            Tab::BandsAndErrorBars => show_bands_and_errors(ui),
            Tab::HeatmapAndDensity => show_heatmap_and_density(ui),
            Tab::ScalesAndSecondary => show_scales_and_secondary(ui),
        });
    }
}

fn show_line_and_points(ui: &mut egui::Ui) {
    let n = 40_000;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.001).collect();
    let ys: Vec<f64> = xs
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if i == n / 2 {
                f64::NAN
            } else {
                (x * 3.0).sin() + 0.35 * (x * 19.0).cos()
            }
        })
        .collect();
    let line_buf = SeriesBuffer::from_vecs(xs, ys);

    let bx = vec![4.0, 9.0, 14.0, 21.0, 28.0, 34.0];
    let by = vec![0.4, -0.7, 0.9, 0.2, -0.5, 0.8];
    let sizes = vec![15.0, 45.0, 95.0, 30.0, 75.0, 60.0];
    let cvals = vec![0.1, 0.8, 0.95, 0.3, 0.65, 0.5];

    PlotExt::new("line_points_demo")
        .theme(PlotTheme::seaborn_whitegrid())
        .x_label("t (s)")
        .y_label("Signal")
        .configure(|p| p.legend(Legend::default()))
        .show(ui, |plot_ui| {
            // Side-by-side baseline with original egui_plot::Line
            plot_ui.line(Line::new(
                "baseline (egui_plot::Line)",
                PlotPoints::from_iter([[0.0, 0.0], [40.0, 0.0]]),
            ));
            // M4 decimated + NaN-gap aware LineExt
            plot_ui.line_ext(
                LineExt::new("LineExt (40k pts, NaN-split)", line_buf)
                    .color(Color32::from_rgb(0, 114, 189))
                    .width(1.8),
            );
            // Variable size/color markers via PointsExt
            plot_ui.points_ext(
                PointsExt::from_vecs("bubbles", bx, by)
                    .size_values(&sizes, 4.0, 12.0)
                    .color_values(
                        &cvals,
                        Colormap::Viridis,
                        &ColorNorm::Linear {
                            vmin: 0.0,
                            vmax: 1.0,
                        },
                    )
                    .shape(MarkerShape::Diamond),
            );
            plot_ui.rug_plot(
                RugPlot::new("events", Arc::from([5.0, 11.5, 19.2, 26.4, 33.8]))
                    .side(RugSide::Bottom)
                    .color(Color32::DARK_GRAY),
            );
        });
}

fn show_bands_and_errors(ui: &mut egui::Ui) {
    let x: Arc<[f64]> = Arc::from([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let lo: Arc<[f64]> = Arc::from([0.4, 0.9, 1.3, 0.8, 0.6, 1.1]);
    let hi: Arc<[f64]> = Arc::from([1.2, 0.6, 2.1, 1.9, 1.4, 1.8]);
    let step_y: Arc<[f64]> = Arc::from([2.3, 2.8, 2.4, 3.0, 2.6, 3.2]);

    let obs_x = [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0];
    let obs_y = [1.5, 1.8, 1.2, 2.2, 2.6, 1.9, 1.7, 2.1, 1.5, 2.4, 2.8, 2.1];

    let outer = vec![[3.5, 0.2], [4.9, 0.2], [4.9, 1.3], [3.5, 1.3]];
    let hole = vec![[3.9, 0.45], [4.5, 0.45], [4.5, 1.05], [3.9, 1.05]];

    PlotExt::new("bands_errors_demo")
        .theme(PlotTheme::publication_light())
        .x_label("Step / X")
        .y_label("Value")
        .configure(|p| p.legend(Legend::default()))
        .show(ui, |plot_ui| {
            plot_ui.filled_area_ext(
                FilledAreaExt::new("crossing band", Arc::clone(&x), lo, hi)
                    .fill_color(Color32::from_rgba_unmultiplied(40, 170, 110, 95))
                    .fill_below_color(Color32::from_rgba_unmultiplied(215, 70, 70, 95)),
            );
            plot_ui.step_line(
                StepLine::new("StepLine (Mid)", SeriesBuffer::from_arcs(Arc::clone(&x), step_y))
                    .step_where(StepWhere::Mid)
                    .color(Color32::from_rgb(0, 114, 189))
                    .fill_to(2.0),
            );
            plot_ui.confidence_line(
                ConfidenceLine::from_observations(
                    "Mean +/- SE",
                    &obs_x,
                    &obs_y,
                    Estimator::Mean,
                    ErrorMethod::StdErr,
                )
                .color(Color32::from_rgb(148, 103, 189)),
            );
            plot_ui.error_bars(
                ErrorBars::new(
                    "Whisker Err",
                    SeriesBuffer::from_vecs(vec![0.5, 1.5, 2.5], vec![3.5, 3.8, 3.3]),
                )
                .y_err(Arc::from([0.25, 0.35, 0.2]))
                .style(ErrorBarStyle::Whisker)
                .color(Color32::from_rgb(217, 83, 25)),
            );
            plot_ui.polygon_ext(
                PolygonExt::with_holes("PolygonExt w/ Hole", outer, vec![hole])
                    .fill_color(Color32::from_rgba_unmultiplied(50, 140, 220, 120)),
            );
            plot_ui.ab_line(
                AbLine::new("AbLine (0.3x + 0.8)", 0.3, 0.8).color(Color32::from_rgb(200, 140, 0)),
            );
        });
}

fn show_heatmap_and_density(ui: &mut egui::Ui) {
    let rows = 18;
    let cols = 24;
    let mut vals = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let fx = (c as f64 - 11.5) * 0.25;
            let fy = (r as f64 - 8.5) * 0.25;
            vals.push((-0.15 * (fx * fx + fy * fy)).exp() * (fx.cos() + fy.sin()));
        }
    }
    let grid = GridBuffer::from_vec(vals, cols);

    ui.columns(2, |cols_ui| {
        PlotExt::new("heatmap_left")
            .theme(PlotTheme::publication_light())
            .x_label("Col")
            .y_label("Row")
            .colorbar(
                Colorbar::new(Colormap::Plasma, -1.5, 1.5).title("Intensity"),
                ColorbarOrientation::Vertical,
            )
            .show(&mut cols_ui[0], |plot_ui| {
                plot_ui.heatmap_ext(
                    HeatmapExt::new("HeatmapExt", grid.clone())
                        .colormap(Colormap::Plasma)
                        .annotations(AnnotMode::Auto {
                            min_tile_px: vec2(28.0, 18.0),
                        })
                        .id("core2d_hm"),
                );
            });

        let n = 60_000;
        let dx: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 * 0.013;
                t.cos() * (1.0 + 0.3 * (t * 0.17).sin())
            })
            .collect();
        let dy: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 * 0.013;
                (t * 2.0).sin() + 0.25 * (i as f64 * 0.07).cos()
            })
            .collect();
        PlotExt::new("density_right")
            .theme(PlotTheme::dark_ide())
            .x_label("X")
            .y_label("Y")
            .show(&mut cols_ui[1], |plot_ui| {
                plot_ui.density_scatter(
                    DensityScatter::new("60k pts DensityScatter", SeriesBuffer::from_vecs(dx, dy))
                        .colormap(Colormap::Inferno)
                        .transfer(TransferFn::Log1p)
                        .id("core2d_ds"),
                );
            });
    });
}

fn show_scales_and_secondary(ui: &mut egui::Ui) {
    let freqs = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0];
    let x_log = AxisScale::log10().transform_slice(&freqs);
    let gain_db = [0.0, -0.5, -2.5, -9.0, -20.0, -31.0, -42.0, -54.0];
    let phase_norm = [0.95, 0.85, 0.68, 0.48, 0.30, 0.18, 0.10, 0.05];

    let sec = SecondaryAxis::new((-60.0, 5.0), (0.0, 1.0)).label("Normalized Phase");
    let phase_mapped = sec.map_y_series(&x_log, &phase_norm);

    PlotExt::new("log_sec_demo")
        .theme(PlotTheme::classic_matlab())
        .x_scale(AxisScale::log10())
        .x_label("Frequency (Hz)")
        .y_label("Magnitude (dB)")
        .secondary_y(sec)
        .configure(|p| p.legend(Legend::default()))
        .show(ui, |plot_ui| {
            plot_ui.line_ext(
                LineExt::from_vecs("Gain (dB)", x_log.clone(), gain_db.to_vec())
                    .color(Color32::from_rgb(0, 114, 189))
                    .width(2.0),
            );
            plot_ui.line_ext(
                LineExt::new("Phase (secondary Y)", phase_mapped)
                    .color(Color32::from_rgb(217, 83, 25))
                    .width(2.0),
            );
        });
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1080.0, 680.0])
            .with_min_inner_size([640.0, 420.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "egui_plot_ext — Core 2D Examples",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}
