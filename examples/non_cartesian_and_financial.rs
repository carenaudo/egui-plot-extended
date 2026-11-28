//! Non-Cartesian and financial plots: `PolarPlot`, `RadarPlot`, `PieChart`, `TernaryPlot`,
//! `Candlestick`, `WaterfallChart`, and `FunnelChart`.

use std::sync::Arc;

use eframe::egui;
use egui::Color32;
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    PolarAndRadar,
    PieAndTernary,
    CandlestickAndVolume,
    WaterfallAndFunnel,
}

struct App {
    tab: Tab,
    bars: Arc<[OhlcBar]>,
    volume: Arc<[f64]>,
}

impl Default for App {
    fn default() -> Self {
        let n = 400usize;
        let mut bars = Vec::with_capacity(n);
        let mut volume = Vec::with_capacity(n);
        let mut price = 100.0;
        for i in 0..n {
            let delta = ((i as f64 * 0.27).sin() + ((i % 7) as f64 - 3.0) * 0.2) * 0.7;
            let open = price;
            let close = (open + delta).max(5.0);
            let high = open.max(close) + 0.65;
            let low = open.min(close) - 0.55;
            bars.push(OhlcBar {
                x: i as f64,
                open,
                high,
                low,
                close,
            });
            volume.push(1_000.0 + ((i * 37) % 900) as f64);
            price = close;
        }
        Self {
            tab: Tab::PolarAndRadar,
            bars: Arc::from(bars),
            volume: Arc::from(volume),
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("non_cart_tabs").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.tab, Tab::PolarAndRadar, "PolarPlot & RadarPlot");
                ui.selectable_value(
                    &mut self.tab,
                    Tab::PieAndTernary,
                    "PieChart (Donut) & TernaryPlot",
                );
                ui.selectable_value(
                    &mut self.tab,
                    Tab::CandlestickAndVolume,
                    "Candlestick & Volume",
                );
                ui.selectable_value(
                    &mut self.tab,
                    Tab::WaterfallAndFunnel,
                    "WaterfallChart & FunnelChart",
                );
            });
        });

        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::PolarAndRadar => show_polar_radar(ui),
            Tab::PieAndTernary => show_pie_ternary(ui),
            Tab::CandlestickAndVolume => self.show_candlestick(ui),
            Tab::WaterfallAndFunnel => show_waterfall_funnel(ui),
        });
    }
}

fn show_polar_radar(ui: &mut egui::Ui) {
    let thetas: Vec<f64> = (0..=180).map(|i| i as f64 * 2.0).collect();
    let spiral_r: Vec<f64> = thetas
        .iter()
        .map(|&d| 1.2 + (d.to_radians() * 3.0).cos() * 0.6)
        .collect();

    ui.columns(2, |cols| {
        PolarPlot::new("polar_example")
            .theta_unit(ThetaUnit::Degrees)
            .add_series(PolarSeries::Line {
                name: "Rose".into(),
                r: spiral_r,
                theta: thetas,
                color: Color32::from_rgb(0, 114, 189),
                width: 2.0,
                closed: true,
                fill_alpha: Some(0.18),
            })
            .add_series(PolarSeries::SectorBar {
                name: "Directional".into(),
                r: vec![1.6, 1.3, 1.9],
                theta: vec![30.0, 145.0, 270.0],
                widths: vec![30.0, 35.0, 40.0],
                color: Color32::from_rgba_unmultiplied(217, 83, 25, 130),
            })
            .show(&mut cols[0]);

        RadarPlot::new(
            "radar_example",
            ["Speed", "Accuracy", "Throughput", "Memory", "Stability"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        )
        .series("CPU", vec![7.5, 9.5, 6.8, 9.0, 9.2], Color32::from_rgb(0, 114, 189))
        .series("GPU", vec![9.5, 9.0, 9.8, 7.2, 8.6], Color32::from_rgb(119, 172, 48))
        .show(&mut cols[1]);
    });
}

fn show_pie_ternary(ui: &mut egui::Ui) {
    ui.columns(2, |cols| {
        PieChart::new(
            "donut_example",
            ["Compute", "I/O", "Layout", "Tessellation", "Idle"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            vec![42.0, 24.0, 18.0, 11.0, 5.0],
        )
        .inner_radius(0.45)
        .show(&mut cols[0]);

        TernaryPlot::new("ternary_example", ["SiO2", "Al2O3", "CaO"])
            .add_series(TernarySeries::Points {
                name: "Samples".into(),
                a: vec![0.6, 0.25, 0.15, 0.45, 0.3],
                b: vec![0.2, 0.55, 0.30, 0.35, 0.4],
                c: vec![0.2, 0.20, 0.55, 0.20, 0.3],
                color: Color32::from_rgb(217, 83, 25),
                radius: 5.0,
            })
            .show(&mut cols[1]);
    });
}

impl App {
    fn show_candlestick(&self, ui: &mut egui::Ui) {
        CandlestickVolumePlot::new("cv_example", Arc::clone(&self.bars), Arc::clone(&self.volume))
            .gapless(true)
            .show(ui);
    }
}

fn show_waterfall_funnel(ui: &mut egui::Ui) {
    let steps = vec![
        WaterfallStep { label: "Start".into(), value: 120.0, measure: WaterfallMeasure::Absolute },
        WaterfallStep { label: "+Product".into(), value: 58.0, measure: WaterfallMeasure::Relative },
        WaterfallStep { label: "-Ops".into(), value: -42.0, measure: WaterfallMeasure::Relative },
        WaterfallStep { label: "+Services".into(), value: 31.0, measure: WaterfallMeasure::Relative },
        WaterfallStep { label: "Total".into(), value: 0.0, measure: WaterfallMeasure::Total },
    ];
    let wf = WaterfallChart::new("wf_example", &steps);
    let funnel = FunnelChart::new(
        "funnel_example",
        ["Visitors", "Signups", "Evaluators", "Customers"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        vec![12_000.0, 4_200.0, 1_450.0, 480.0],
    );

    ui.columns(2, |cols| {
        PlotExt::new("waterfall_panel")
            .x_scale(AxisScale::categorical([
                "Start", "+Product", "-Ops", "+Services", "Total",
            ]))
            .y_label("USD (k)")
            .show(&mut cols[0], |plot_ui| {
                plot_ui.waterfall(wf);
            });
        funnel.show(&mut cols[1]);
    });
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1100.0, 680.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "egui_plot_ext — Non-Cartesian & Financial Plots",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}
