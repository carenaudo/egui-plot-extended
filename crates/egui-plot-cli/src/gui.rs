//! Optional interactive `eframe` desktop preview window (`gui` feature).

use std::io::{self, BufReader, BufWriter};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;

use egui::ViewportBuilder;
use egui_plot_ext::plot3d::Camera3D;
use egui_plot_ext::prelude::*;

use crate::render::{render_figure_ui, save_figure};
use crate::script::ScriptSession;
use crate::spec::{FigureSpec, PanelSpec};

struct EplotApp {
    spec: FigureSpec,
    export_path: String,
    status: String,
    camera_3d: Option<Camera3D>,
    live_rx: Option<Receiver<FigureSpec>>,
    ctx_slot: Option<Arc<Mutex<Option<egui::Context>>>>,
}

impl EplotApp {
    fn new(
        spec: FigureSpec,
        live_rx: Option<Receiver<FigureSpec>>,
        ctx_slot: Option<Arc<Mutex<Option<egui::Context>>>>,
    ) -> Self {
        let camera_3d = camera_from_spec(&spec);
        Self {
            spec,
            export_path: "plot.png".to_owned(),
            status: String::new(),
            camera_3d,
            live_rx,
            ctx_slot,
        }
    }
}

fn camera_from_spec(spec: &FigureSpec) -> Option<Camera3D> {
    match spec.panels.first() {
        Some(PanelSpec::Panel3D(p3)) if spec.panels.len() == 1 => Some(
            Camera3D::default()
                .yaw(p3.yaw)
                .pitch(p3.pitch)
                .zoom(p3.zoom)
                .projection(if p3.perspective {
                    Projection3D::Perspective { fov_y_deg: 42.0 }
                } else {
                    Projection3D::Orthographic
                }),
        ),
        _ => None,
    }
}

impl eframe::App for EplotApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if let Some(slot) = &self.ctx_slot {
            let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(ui.ctx().clone());
            }
        }
        if let Some(rx) = &self.live_rx {
            let mut updated = false;
            while let Ok(next_spec) = rx.try_recv() {
                let was_3d = self.camera_3d.is_some();
                let next_cam = camera_from_spec(&next_spec);
                self.spec = next_spec;
                if was_3d != next_cam.is_some() {
                    self.camera_3d = next_cam;
                }
                updated = true;
            }
            if updated {
                self.status = "Updated from stdin".to_owned();
            }
        }

        egui::Panel::top("eplot_toolbar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong("eplot");
                ui.separator();
                ui.label("Theme:");
                for preset in [
                    PlotThemePreset::PublicationLight,
                    PlotThemePreset::ClassicMatlab,
                    PlotThemePreset::SeabornWhitegrid,
                    PlotThemePreset::SeabornDarkgrid,
                    PlotThemePreset::DarkIde,
                ] {
                    let selected = PlotThemePreset::from_name(&self.spec.theme) == Some(preset);
                    if ui.selectable_label(selected, preset.as_str()).clicked() {
                        self.spec.theme = preset.as_str().to_owned();
                    }
                }
                if let Some(cam) = self.camera_3d.as_mut()
                    && ui.button("Reset View").clicked()
                {
                    cam.reset();
                }
                ui.separator();
                ui.add(
                    egui::TextEdit::singleline(&mut self.export_path)
                        .desired_width(140.0)
                        .hint_text("out.png / out.svg"),
                );
                if ui.button("Save").clicked() {
                    let mut export_spec = self.spec.clone();
                    if let (Some(cam), Some(PanelSpec::Panel3D(p3))) =
                        (self.camera_3d, export_spec.panels.first_mut())
                    {
                        p3.yaw = cam.yaw;
                        p3.pitch = cam.pitch;
                        p3.zoom = cam.zoom;
                    }
                    match save_figure(&export_spec, std::path::Path::new(&self.export_path)) {
                        Ok(()) => self.status = format!("Saved {}", self.export_path),
                        Err(e) => self.status = format!("Save error: {e}"),
                    }
                }
                if !self.status.is_empty() {
                    ui.label(&self.status);
                }
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            render_figure_ui(ui, &self.spec, self.camera_3d.as_mut());
        });
    }
}

/// Opens an interactive `eframe` window displaying `spec`.
pub fn open_interactive_window(spec: FigureSpec) -> Result<(), String> {
    let title = spec
        .title
        .clone()
        .unwrap_or_else(|| "eplot (egui_plot_ext)".to_owned());
    let w = (spec.width + 32.0).clamp(420.0, 1600.0);
    let h = (spec.height + 64.0).clamp(320.0, 1100.0);
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default().with_inner_size([w, h]),
        ..Default::default()
    };
    eframe::run_native(
        &title,
        options,
        Box::new(|_cc| Ok(Box::new(EplotApp::new(spec, None, None)))),
    )
    .map_err(|e| format!("GUI window error: {e}"))
}

/// Opens an interactive `eframe` window that live-updates from `stdin` via [`ScriptSession::run_serve`].
pub fn open_live_server_window() -> Result<(), String> {
    let (tx, rx) = mpsc::channel::<FigureSpec>();
    let ctx_slot: Arc<Mutex<Option<egui::Context>>> = Arc::new(Mutex::new(None));
    let worker_ctx = Arc::clone(&ctx_slot);

    thread::spawn(move || {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = BufReader::new(stdin.lock());
        let mut writer = BufWriter::new(stdout.lock());
        let mut session = ScriptSession::new();
        let _ = session.run_serve(&mut reader, &mut writer, |spec| {
            let _ = tx.send(spec.clone());
            if let Ok(guard) = worker_ctx.lock()
                && let Some(ctx) = guard.as_ref()
            {
                ctx.request_repaint();
            }
        });
    });

    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default().with_inner_size([860.0, 580.0]),
        ..Default::default()
    };
    eframe::run_native(
        "eplot live server",
        options,
        Box::new(move |_cc| {
            Ok(Box::new(EplotApp::new(
                FigureSpec::default(),
                Some(rx),
                Some(ctx_slot),
            )))
        }),
    )
    .map_err(|e| format!("live server GUI error: {e}"))
}
