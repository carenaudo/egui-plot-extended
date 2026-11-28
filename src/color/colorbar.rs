use egui::{Color32, Mesh, Pos2, Rect, Response, Sense, TextStyle, TextWrapMode, Ui, Vec2, Widget, WidgetText, pos2};

use crate::color::{ColorNorm, Colormap};

/// Layout orientation for [`Colorbar`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ColorbarOrientation {
    /// Upright bar with lowest value at bottom and highest at top.
    #[default]
    Vertical,
    /// Horizontal bar with lowest value at left and highest at right.
    Horizontal,
}

/// Companion colorbar widget displaying a [`Colormap`] gradient and numeric tick labels.
#[derive(Clone, Debug)]
pub struct Colorbar {
    colormap: Colormap,
    norm: ColorNorm,
    orientation: ColorbarOrientation,
    thickness: f32,
    length: Option<f32>,
    title: Option<String>,
    steps: usize,
    tick_count: usize,
}

impl Colorbar {
    /// Creates a vertical colorbar over `[vmin, vmax]` with a linear [`ColorNorm`].
    #[must_use]
    pub fn new(colormap: Colormap, vmin: f64, vmax: f64) -> Self {
        Self::with_norm(colormap, ColorNorm::Linear { vmin, vmax })
    }

    /// Creates a vertical colorbar with an explicit [`ColorNorm`].
    #[must_use]
    pub fn with_norm(colormap: Colormap, norm: ColorNorm) -> Self {
        Self {
            colormap,
            norm,
            orientation: ColorbarOrientation::Vertical,
            thickness: 16.0,
            length: None,
            title: None,
            steps: 64,
            tick_count: 5,
        }
    }

    /// Sets vertical or horizontal layout orientation.
    #[must_use]
    pub const fn orientation(mut self, orientation: ColorbarOrientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Sets the gradient bar thickness in UI points (width when vertical, height when horizontal).
    #[must_use]
    pub const fn thickness(mut self, thickness: f32) -> Self {
        self.thickness = thickness.max(4.0);
        self
    }

    /// Sets an explicit gradient bar length in UI points; defaults to available space.
    #[must_use]
    pub const fn length(mut self, length: f32) -> Self {
        self.length = Some(length.max(24.0));
        self
    }

    /// Sets an optional title displayed alongside the colorbar.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Sets the number of evenly spaced ticks shown along the bar (`>= 2` recommended).
    #[must_use]
    pub const fn tick_count(mut self, count: usize) -> Self {
        self.tick_count = count;
        self
    }

    /// Sets the number of gradient segments in the rendered mesh.
    #[must_use]
    pub fn steps(mut self, steps: usize) -> Self {
        self.steps = steps.max(2);
        self
    }

    /// Returns a reference to the colorbar's [`Colormap`].
    #[must_use]
    pub const fn colormap(&self) -> &Colormap {
        &self.colormap
    }

    /// Returns a reference to the colorbar's [`ColorNorm`].
    #[must_use]
    pub const fn norm(&self) -> &ColorNorm {
        &self.norm
    }

    /// Returns the layout orientation (`Vertical` or `Horizontal`).
    #[must_use]
    pub const fn get_orientation(&self) -> ColorbarOrientation {
        self.orientation
    }

    /// Returns the optional title string.
    #[must_use]
    pub fn title_text(&self) -> Option<&str> {
        self.title.as_deref()
    }

    /// Returns the number of configured ticks.
    #[must_use]
    pub const fn get_tick_count(&self) -> usize {
        self.tick_count
    }

    /// Returns the number of gradient segments.
    #[must_use]
    pub const fn get_steps(&self) -> usize {
        self.steps
    }

    /// Formats a colorbar tick label cleanly for display or export.
    #[must_use]
    pub fn format_tick_value(v: f64) -> String {
        Self::format_tick(v)
    }

    fn format_tick(v: f64) -> String {
        if v == 0.0 {
            return "0".to_owned();
        }
        if v.abs() >= 1e5 || v.abs() < 1e-3 {
            format!("{v:.2e}")
        } else {
            format!("{v:.3}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_owned()
        }
    }
}

impl Widget for Colorbar {
    fn ui(self, ui: &mut Ui) -> Response {
        let avail = ui.available_size();
        let label_band = match self.orientation {
            ColorbarOrientation::Vertical => 56.0,
            ColorbarOrientation::Horizontal => 26.0,
        };
        let title_band = if self.title.is_some() { 18.0 } else { 0.0 };

        let desired = match self.orientation {
            ColorbarOrientation::Vertical => {
                let h = self.length.unwrap_or_else(|| avail.y.clamp(80.0, 480.0));
                Vec2::new(self.thickness + label_band + title_band, h)
            }
            ColorbarOrientation::Horizontal => {
                let w = self.length.unwrap_or_else(|| avail.x.clamp(80.0, 480.0));
                Vec2::new(w, self.thickness + label_band + title_band)
            }
        };

        let (rect, response) = ui.allocate_exact_size(desired, Sense::hover());
        if !ui.is_rect_visible(rect) {
            return response;
        }

        let bar_rect = match self.orientation {
            ColorbarOrientation::Vertical => Rect::from_min_size(
                rect.min + Vec2::new(0.0, 6.0),
                Vec2::new(self.thickness, (rect.height() - 12.0).max(8.0)),
            ),
            ColorbarOrientation::Horizontal => Rect::from_min_size(
                rect.min + Vec2::new(6.0, 0.0),
                Vec2::new((rect.width() - 12.0).max(8.0), self.thickness),
            ),
        };

        let mut mesh = Mesh::default();
        let n = self.steps.max(2);
        mesh.reserve_vertices((n + 1) * 2);
        mesh.reserve_triangles(n * 2);

        for i in 0..=n {
            let t = i as f64 / n as f64;
            let color = self.colormap.sample(t);
            let (p0, p1) = match self.orientation {
                ColorbarOrientation::Vertical => {
                    let y = egui::lerp(bar_rect.bottom()..=bar_rect.top(), t as f32);
                    (pos2(bar_rect.left(), y), pos2(bar_rect.right(), y))
                }
                ColorbarOrientation::Horizontal => {
                    let x = egui::lerp(bar_rect.left()..=bar_rect.right(), t as f32);
                    (pos2(x, bar_rect.top()), pos2(x, bar_rect.bottom()))
                }
            };
            let base = mesh.vertices.len() as u32;
            mesh.colored_vertex(p0, color);
            mesh.colored_vertex(p1, color);
            if i < n {
                mesh.add_triangle(base, base + 1, base + 2);
                mesh.add_triangle(base + 1, base + 3, base + 2);
            }
        }

        let painter = ui.painter();
        painter.add(mesh);
        painter.rect_stroke(
            bar_rect,
            0.0,
            ui.visuals().widgets.noninteractive.bg_stroke,
            egui::StrokeKind::Outside,
        );

        let text_color = ui.visuals().text_color();
        let tick_color = ui.visuals().widgets.noninteractive.fg_stroke.color;
        if let Some((vmin, vmax)) = self.norm.range()
            && self.tick_count >= 2
            && vmax > vmin
        {
            for i in 0..self.tick_count {
                let t = i as f64 / (self.tick_count - 1) as f64;
                let value = vmin + (vmax - vmin) * t;
                let label = Self::format_tick(value);
                let galley = WidgetText::from(label).color(text_color).into_galley(
                    ui,
                    Some(TextWrapMode::Extend),
                    f32::INFINITY,
                    TextStyle::Small,
                );
                match self.orientation {
                    ColorbarOrientation::Vertical => {
                        let y = egui::lerp(bar_rect.bottom()..=bar_rect.top(), t as f32);
                        painter.line_segment(
                            [pos2(bar_rect.right(), y), pos2(bar_rect.right() + 3.0, y)],
                            (1.0, tick_color),
                        );
                        let pos = Pos2::new(bar_rect.right() + 5.0, y - galley.size().y * 0.5);
                        painter.galley(pos, galley, Color32::WHITE);
                    }
                    ColorbarOrientation::Horizontal => {
                        let x = egui::lerp(bar_rect.left()..=bar_rect.right(), t as f32);
                        painter.line_segment(
                            [pos2(x, bar_rect.bottom()), pos2(x, bar_rect.bottom() + 3.0)],
                            (1.0, tick_color),
                        );
                        let pos = Pos2::new(x - galley.size().x * 0.5, bar_rect.bottom() + 5.0);
                        painter.galley(pos, galley, Color32::WHITE);
                    }
                }
            }
        }

        if let Some(title) = self.title {
            let galley = WidgetText::from(title).color(text_color).into_galley(
                ui,
                Some(TextWrapMode::Extend),
                f32::INFINITY,
                TextStyle::Small,
            );
            let pos = match self.orientation {
                ColorbarOrientation::Vertical => pos2(
                    bar_rect.right() + label_band,
                    bar_rect.center().y - galley.size().y * 0.5,
                ),
                ColorbarOrientation::Horizontal => pos2(
                    bar_rect.center().x - galley.size().x * 0.5,
                    bar_rect.bottom() + label_band,
                ),
            };
            painter.galley(pos, galley, Color32::WHITE);
        }

        response
    }
}
