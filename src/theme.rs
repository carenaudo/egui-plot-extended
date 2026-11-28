//! Plot theme presets and styling utilities for [`crate::PlotExt`] and unified export.

use egui::{Color32, Stroke};

/// Built-in publication and IDE plot theme presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum PlotThemePreset {
    /// Clean white paper theme tuned for scientific papers and LaTeX figures.
    #[default]
    PublicationLight,
    /// Classic MATLAB / Octave look with crisp black axes and MATLAB 7-color cycle.
    ClassicMatlab,
    /// Seaborn `darkgrid` style with soft gray panel background and white gridlines.
    SeabornDarkgrid,
    /// Seaborn `whitegrid` style with white panel background and subtle light-gray gridlines.
    SeabornWhitegrid,
    /// High-contrast dark theme suited for dark IDE / desktop workspaces.
    DarkIde,
}

impl PlotThemePreset {
    /// Resolves a preset by canonical name or short alias (case-insensitive).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let norm = name.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "publication_light" | "publication" | "light" | "paper" => {
                Some(Self::PublicationLight)
            }
            "classic_matlab" | "matlab" | "octave" => Some(Self::ClassicMatlab),
            "seaborn_darkgrid" | "darkgrid" => Some(Self::SeabornDarkgrid),
            "seaborn_whitegrid" | "whitegrid" => Some(Self::SeabornWhitegrid),
            "dark_ide" | "dark" | "ide" | "night" => Some(Self::DarkIde),
            _ => None,
        }
    }

    /// Canonical identifier string for this preset.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PublicationLight => "publication_light",
            Self::ClassicMatlab => "classic_matlab",
            Self::SeabornDarkgrid => "seaborn_darkgrid",
            Self::SeabornWhitegrid => "seaborn_whitegrid",
            Self::DarkIde => "dark_ide",
        }
    }
}

/// Complete visual styling configuration applied to interactive plots and SVG/PNG exports.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct PlotTheme {
    /// Human-readable theme name.
    pub name: String,
    /// Whether this theme targets dark UI surfaces.
    pub is_dark: bool,
    /// Outer figure canvas background color.
    pub background: Color32,
    /// Inner plotting area face color.
    pub plot_background: Color32,
    /// Primary axis spine & tick mark color.
    pub axis_color: Color32,
    /// Major gridline color.
    pub grid_color: Color32,
    /// Minor gridline color.
    pub minor_grid_color: Color32,
    /// Title, axis label, and tick label text color.
    pub text_color: Color32,
    /// Legend background fill color.
    pub legend_background: Color32,
    /// Legend box outline color.
    pub legend_border: Color32,
    /// Ordered qualitative series color cycle.
    pub palette: Vec<Color32>,
    /// Whether major gridlines are shown.
    pub show_grid: bool,
    /// Whether full four-sided plot box borders are drawn.
    pub show_box: bool,
    /// Plot title font size in UI points.
    pub title_font_size: f32,
    /// Axis label font size in UI points.
    pub label_font_size: f32,
    /// Tick label font size in UI points.
    pub tick_font_size: f32,
    /// Default stroke width for plotted lines.
    pub line_width: f32,
}

impl Default for PlotTheme {
    fn default() -> Self {
        Self::publication_light()
    }
}

fn tab10_colors() -> Vec<Color32> {
    vec![
        Color32::from_rgb(31, 119, 180),
        Color32::from_rgb(255, 127, 14),
        Color32::from_rgb(44, 160, 44),
        Color32::from_rgb(214, 39, 40),
        Color32::from_rgb(148, 103, 189),
        Color32::from_rgb(140, 86, 75),
        Color32::from_rgb(227, 119, 194),
        Color32::from_rgb(127, 127, 127),
        Color32::from_rgb(188, 189, 34),
        Color32::from_rgb(23, 190, 207),
    ]
}

fn matlab_colors() -> Vec<Color32> {
    vec![
        Color32::from_rgb(0, 114, 189),
        Color32::from_rgb(217, 83, 25),
        Color32::from_rgb(237, 177, 32),
        Color32::from_rgb(126, 47, 142),
        Color32::from_rgb(119, 172, 48),
        Color32::from_rgb(77, 190, 238),
        Color32::from_rgb(162, 20, 47),
    ]
}

impl PlotTheme {
    /// Builds a [`PlotTheme`] from a [`PlotThemePreset`].
    #[must_use]
    pub fn from_preset(preset: PlotThemePreset) -> Self {
        match preset {
            PlotThemePreset::PublicationLight => Self::publication_light(),
            PlotThemePreset::ClassicMatlab => Self::classic_matlab(),
            PlotThemePreset::SeabornDarkgrid => Self::seaborn_darkgrid(),
            PlotThemePreset::SeabornWhitegrid => Self::seaborn_whitegrid(),
            PlotThemePreset::DarkIde => Self::dark_ide(),
        }
    }

    /// Clean white-paper scientific publication theme (`Tab10` palette).
    #[must_use]
    pub fn publication_light() -> Self {
        Self {
            name: "Publication Light".to_owned(),
            is_dark: false,
            background: Color32::WHITE,
            plot_background: Color32::WHITE,
            axis_color: Color32::from_rgb(38, 38, 38),
            grid_color: Color32::from_rgb(228, 230, 235),
            minor_grid_color: Color32::from_rgb(242, 244, 247),
            text_color: Color32::from_rgb(24, 24, 28),
            legend_background: Color32::from_rgba_unmultiplied(255, 255, 255, 235),
            legend_border: Color32::from_rgb(200, 204, 212),
            palette: tab10_colors(),
            show_grid: true,
            show_box: true,
            title_font_size: 15.0,
            label_font_size: 12.5,
            tick_font_size: 10.5,
            line_width: 1.75,
        }
    }

    /// Classic MATLAB / Octave light figure theme.
    #[must_use]
    pub fn classic_matlab() -> Self {
        Self {
            name: "Classic MATLAB".to_owned(),
            is_dark: false,
            background: Color32::from_rgb(248, 250, 253),
            plot_background: Color32::WHITE,
            axis_color: Color32::from_rgb(38, 54, 71),
            grid_color: Color32::from_rgb(220, 224, 230),
            minor_grid_color: Color32::from_rgb(238, 241, 245),
            text_color: Color32::from_rgb(38, 54, 71),
            legend_background: Color32::from_rgba_unmultiplied(255, 255, 255, 240),
            legend_border: Color32::from_rgb(147, 160, 174),
            palette: matlab_colors(),
            show_grid: true,
            show_box: true,
            title_font_size: 15.0,
            label_font_size: 12.0,
            tick_font_size: 10.5,
            line_width: 1.5,
        }
    }

    /// Seaborn `darkgrid` style with tinted panel face and crisp white gridlines.
    #[must_use]
    pub fn seaborn_darkgrid() -> Self {
        Self {
            name: "Seaborn Darkgrid".to_owned(),
            is_dark: false,
            background: Color32::WHITE,
            plot_background: Color32::from_rgb(234, 234, 242),
            axis_color: Color32::from_rgb(190, 192, 204),
            grid_color: Color32::WHITE,
            minor_grid_color: Color32::from_rgb(244, 244, 248),
            text_color: Color32::from_rgb(38, 38, 44),
            legend_background: Color32::from_rgba_unmultiplied(255, 255, 255, 235),
            legend_border: Color32::from_rgb(208, 210, 220),
            palette: tab10_colors(),
            show_grid: true,
            show_box: false,
            title_font_size: 15.0,
            label_font_size: 12.5,
            tick_font_size: 10.5,
            line_width: 1.8,
        }
    }

    /// Seaborn `whitegrid` style with clean white panel face and soft gray gridlines.
    #[must_use]
    pub fn seaborn_whitegrid() -> Self {
        Self {
            name: "Seaborn Whitegrid".to_owned(),
            is_dark: false,
            background: Color32::WHITE,
            plot_background: Color32::WHITE,
            axis_color: Color32::from_rgb(204, 204, 204),
            grid_color: Color32::from_rgb(218, 220, 226),
            minor_grid_color: Color32::from_rgb(238, 240, 244),
            text_color: Color32::from_rgb(40, 40, 44),
            legend_background: Color32::from_rgba_unmultiplied(255, 255, 255, 238),
            legend_border: Color32::from_rgb(204, 204, 210),
            palette: tab10_colors(),
            show_grid: true,
            show_box: false,
            title_font_size: 15.0,
            label_font_size: 12.5,
            tick_font_size: 10.5,
            line_width: 1.75,
        }
    }

    /// Dark theme tuned for dark IDE / desktop workflows.
    #[must_use]
    pub fn dark_ide() -> Self {
        Self {
            name: "Dark IDE".to_owned(),
            is_dark: true,
            background: Color32::from_rgb(22, 25, 31),
            plot_background: Color32::from_rgb(29, 33, 41),
            axis_color: Color32::from_rgb(138, 148, 166),
            grid_color: Color32::from_rgb(52, 58, 70),
            minor_grid_color: Color32::from_rgb(39, 44, 54),
            text_color: Color32::from_rgb(226, 232, 240),
            legend_background: Color32::from_rgba_unmultiplied(33, 38, 48, 236),
            legend_border: Color32::from_rgb(76, 86, 106),
            palette: vec![
                Color32::from_rgb(86, 180, 233),
                Color32::from_rgb(255, 159, 67),
                Color32::from_rgb(85, 216, 130),
                Color32::from_rgb(245, 108, 128),
                Color32::from_rgb(186, 148, 246),
                Color32::from_rgb(240, 210, 88),
                Color32::from_rgb(72, 219, 251),
            ],
            show_grid: true,
            show_box: true,
            title_font_size: 15.0,
            label_font_size: 12.5,
            tick_font_size: 10.5,
            line_width: 1.75,
        }
    }

    /// Returns the series palette color at `index`, wrapping cyclically.
    #[must_use]
    pub fn color(&self, index: usize) -> Color32 {
        if self.palette.is_empty() {
            Color32::from_rgb(0, 114, 189)
        } else {
            self.palette[index % self.palette.len()]
        }
    }

    /// Applies this theme to an [`egui::Ui`] scope (scoped styling for interactive widgets).
    pub fn apply_to_egui(&self, ui: &mut egui::Ui) {
        let mut visuals = if self.is_dark {
            egui::Visuals::dark()
        } else {
            egui::Visuals::light()
        };
        visuals.panel_fill = self.background;
        visuals.window_fill = self.legend_background;
        visuals.extreme_bg_color = self.plot_background;
        visuals.faint_bg_color = self.grid_color;
        visuals.override_text_color = Some(self.text_color);
        visuals.widgets.noninteractive.bg_fill = self.plot_background;
        visuals.widgets.noninteractive.weak_bg_fill = self.plot_background;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, self.axis_color);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, self.text_color);
        visuals.window_stroke = Stroke::new(1.0, self.legend_border);
        *ui.visuals_mut() = visuals;
    }

    /// Applies this theme globally to a headless or standalone [`egui::Context`].
    pub fn apply_to_ctx(&self, ctx: &egui::Context) {
        let mut visuals = if self.is_dark {
            egui::Visuals::dark()
        } else {
            egui::Visuals::light()
        };
        visuals.panel_fill = self.background;
        visuals.window_fill = self.legend_background;
        visuals.extreme_bg_color = self.plot_background;
        visuals.faint_bg_color = self.grid_color;
        visuals.override_text_color = Some(self.text_color);
        visuals.widgets.noninteractive.bg_fill = self.plot_background;
        visuals.widgets.noninteractive.weak_bg_fill = self.plot_background;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, self.axis_color);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, self.text_color);
        visuals.window_stroke = Stroke::new(1.0, self.legend_border);
        ctx.set_visuals(visuals);
    }
}
