//! Interactive 3D plotting showcase (`Plot3D`): `SurfaceExt` (`surfc`), `Wireframe3D`,
//! `Isosurface` (Marching Tetrahedra), `VolumeSlice`, `Bar3D`, `Quiver3D`, `Line3D`, and `Scatter3D`.

use eframe::egui;
use egui::Color32;
use egui_plot_ext::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scene {
    SurfcAndHelix,
    IsosurfaceAndSlice,
    Bar3D,
    QuiverAndContour3,
}

struct App {
    scene: Scene,
    camera: Camera3D,
    auto_orbit: bool,
    perspective: bool,
    surface: SurfaceExt,
    wireframe: Wireframe3D,
    helix: Line3D,
    pts: Scatter3D,
    isosurface: Isosurface,
    volume_slice: VolumeSlice,
    bars: Bar3D,
    quiver: Quiver3D,
    contour3: Contour3D,
}

impl Default for App {
    fn default() -> Self {
        let n = 48usize;
        let xs: Vec<f64> = (0..n).map(|i| -3.0 + 6.0 * (i as f64 / (n - 1) as f64)).collect();
        let ys = xs.clone();
        let mut zv = Vec::with_capacity(n * n);
        for &y in &ys {
            for &x in &xs {
                let r = (x * x + y * y).sqrt();
                zv.push((r * 2.0).cos() * (-0.22 * r).exp());
            }
        }
        let grid = GridBuffer::from_vec(zv, n);
        let surface = SurfaceExt::new(xs.clone(), ys.clone(), grid.clone())
            .colormap(Colormap::Plasma)
            .shading(ShadingMode::SurfaceWithContours)
            .wireframe_overlay(true);
        let wireframe = Wireframe3D::new(xs.clone(), ys.clone(), grid.clone()).colormap(Colormap::Turbo);
        let contour3 = Contour3D::new(xs.clone(), ys.clone(), grid).colormap(Colormap::Viridis);

        let t: Vec<f64> = (0..180).map(|i| i as f64 * 0.08).collect();
        let hx: Vec<f64> = t.iter().map(|&v| v.cos() * 1.4).collect();
        let hy: Vec<f64> = t.iter().map(|&v| v.sin() * 1.4).collect();
        let hz: Vec<f64> = t.iter().map(|&v| -0.6 + v * 0.11).collect();
        let helix = Line3D::from_vecs("Helix", hx.clone(), hy.clone(), hz.clone())
            .color(Color32::from_rgb(0, 114, 189))
            .width(2.0);
        let pts = Scatter3D::from_vecs(
            "Samples",
            hx.into_iter().step_by(9).collect(),
            hy.into_iter().step_by(9).collect(),
            hz.into_iter().step_by(9).collect(),
        )
        .color(Color32::from_rgb(217, 83, 25))
        .radius(3.5);

        // Marching Tetrahedra Isosurface + VolumeSlice of 3D Gaussian-sphere field
        let m = 18usize;
        let axis: Vec<f64> = (0..m).map(|i| -1.0 + 2.0 * (i as f64 / (m - 1) as f64)).collect();
        let mut vol = Vec::with_capacity(m * m * m);
        for &z in &axis {
            for &y in &axis {
                for &x in &axis {
                    vol.push((x * x + y * y + z * z).sqrt());
                }
            }
        }
        let isosurface =
            Isosurface::new(&axis, &axis, &axis, &vol, 0.58).color(Color32::from_rgb(65, 165, 235));
        let volume_slice = VolumeSlice::new(axis.clone(), axis.clone(), axis, vol)
            .z_slice(-0.5)
            .colormap(Colormap::Inferno);

        // Bar3D over a 6x6 matrix
        let bcoord: Vec<f64> = (0..6).map(|i| i as f64).collect();
        let mut bvals = Vec::with_capacity(36);
        for r in 0..6 {
            for c in 0..6 {
                bvals.push(((r as f64 * 0.6).sin() + (c as f64 * 0.6).cos() + 2.0) * 0.5);
            }
        }
        let bars = Bar3D::from_grid(&bcoord, &bcoord, &GridBuffer::from_vec(bvals, 6))
            .colormap(Colormap::Viridis);

        // Quiver3D swirling vector field
        let qgrid = [-1.5, -0.5, 0.5, 1.5];
        let (mut qx, mut qy, mut qz, mut qu, mut qv, mut qw) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &z in &qgrid[..3] {
            for &y in &qgrid {
                for &x in &qgrid {
                    qx.push(x);
                    qy.push(y);
                    qz.push(z);
                    qu.push(-y * 0.25);
                    qv.push(x * 0.25);
                    qw.push(0.22);
                }
            }
        }
        let quiver = Quiver3D::new(qx, qy, qz, qu, qv, qw).colormap(Colormap::Turbo);

        Self {
            scene: Scene::SurfcAndHelix,
            camera: Camera3D::default(),
            auto_orbit: true,
            perspective: false,
            surface,
            wireframe,
            helix,
            pts,
            isosurface,
            volume_slice,
            bars,
            quiver,
            contour3,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.auto_orbit {
            self.camera.yaw += 0.015;
            ui.ctx().request_repaint();
        }
        self.camera.projection = if self.perspective {
            Projection3D::Perspective { fov_y_deg: 40.0 }
        } else {
            Projection3D::Orthographic
        };

        egui::Panel::top("plot3d_controls").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.scene, Scene::SurfcAndHelix, "Surface + Contours + Helix");
                ui.selectable_value(&mut self.scene, Scene::IsosurfaceAndSlice, "Isosurface + VolumeSlice");
                ui.selectable_value(&mut self.scene, Scene::Bar3D, "Bar3D");
                ui.selectable_value(&mut self.scene, Scene::QuiverAndContour3, "Quiver3D + Contour3D");
                ui.separator();
                ui.checkbox(&mut self.auto_orbit, "Auto Orbit");
                ui.checkbox(&mut self.perspective, "Perspective");
                if ui.button("Reset Camera").clicked() {
                    self.camera.reset();
                }
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            let mut plot = Plot3D::new("plot3d_showcase").theme(PlotTheme::publication_light());
            plot = match self.scene {
                Scene::SurfcAndHelix => plot
                    .title("Damped Cosine Surface (surfc) + Helix")
                    .surface(self.surface.clone())
                    .line(self.helix.clone())
                    .scatter(self.pts.clone()),
                Scene::IsosurfaceAndSlice => plot
                    .title("Marching Tetrahedra Isosurface + Floor Slice")
                    .isosurface(self.isosurface.clone())
                    .volume_slice(self.volume_slice.clone()),
                Scene::Bar3D => plot
                    .title("Solid Lit Bar3D Grid")
                    .bar3(self.bars.clone()),
                Scene::QuiverAndContour3 => plot
                    .title("Quiver3D Flow + Stacked Contour3D + Wireframe3D")
                    .wireframe(self.wireframe.clone())
                    .contour3(self.contour3.clone())
                    .quiver(self.quiver.clone()),
            };
            plot.show_with_camera(ui, &mut self.camera);
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1020.0, 720.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "egui_plot_ext — Interactive 3D Engine",
        options,
        Box::new(|_cc| Ok(Box::new(App::default()))),
    )
}
