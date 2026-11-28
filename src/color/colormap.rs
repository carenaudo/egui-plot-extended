use egui::Color32;

/// Default 7-color categorical line cycle (MATLAB palette).
pub const PALETTE_MATLAB: [Color32; 7] = [
    Color32::from_rgb(0, 114, 189),
    Color32::from_rgb(217, 83, 25),
    Color32::from_rgb(237, 177, 32),
    Color32::from_rgb(126, 47, 142),
    Color32::from_rgb(119, 172, 48),
    Color32::from_rgb(77, 190, 238),
    Color32::from_rgb(162, 20, 47),
];

/// Classic Matplotlib / Tableau 10 categorical palette.
pub const PALETTE_TAB10: [Color32; 10] = [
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
];

const VIRIDIS_STOPS: &[[u8; 3]] = &[
    [68, 1, 84],
    [72, 40, 120],
    [62, 74, 137],
    [49, 104, 142],
    [38, 130, 142],
    [31, 158, 137],
    [53, 183, 121],
    [109, 205, 89],
    [180, 222, 44],
    [253, 231, 37],
];

const PLASMA_STOPS: &[[u8; 3]] = &[
    [13, 8, 135],
    [75, 3, 161],
    [125, 3, 168],
    [168, 34, 150],
    [203, 70, 121],
    [229, 107, 93],
    [248, 148, 65],
    [253, 195, 40],
    [240, 249, 33],
];

const INFERNO_STOPS: &[[u8; 3]] = &[
    [0, 0, 4],
    [31, 12, 72],
    [85, 15, 109],
    [136, 34, 106],
    [186, 54, 85],
    [227, 89, 51],
    [249, 140, 10],
    [249, 201, 50],
    [252, 255, 164],
];

const MAGMA_STOPS: &[[u8; 3]] = &[
    [0, 0, 4],
    [28, 16, 68],
    [79, 18, 123],
    [129, 37, 129],
    [181, 54, 122],
    [229, 80, 100],
    [251, 135, 97],
    [254, 194, 135],
    [252, 253, 191],
];

const CIVIDIS_STOPS: &[[u8; 3]] = &[
    [0, 32, 76],
    [34, 59, 108],
    [68, 86, 114],
    [100, 112, 116],
    [133, 138, 116],
    [168, 165, 111],
    [206, 192, 99],
    [247, 222, 78],
    [253, 231, 55],
];

const TURBO_STOPS: &[[u8; 3]] = &[
    [48, 18, 59],
    [65, 69, 171],
    [70, 117, 237],
    [57, 162, 252],
    [27, 207, 212],
    [40, 234, 141],
    [114, 254, 94],
    [185, 246, 53],
    [238, 208, 58],
    [253, 149, 43],
    [239, 83, 18],
    [196, 37, 3],
    [122, 4, 3],
];

const COOLWARM_STOPS: &[[u8; 3]] = &[
    [59, 76, 192],
    [98, 130, 234],
    [141, 176, 254],
    [184, 208, 249],
    [221, 221, 221],
    [245, 196, 173],
    [244, 154, 123],
    [222, 96, 77],
    [180, 4, 38],
];

const RDBU_STOPS: &[[u8; 3]] = &[
    [103, 0, 31],
    [178, 24, 43],
    [214, 96, 77],
    [244, 165, 130],
    [247, 247, 247],
    [146, 197, 222],
    [67, 147, 195],
    [33, 102, 172],
    [5, 48, 97],
];

const GRAYSCALE_STOPS: &[[u8; 3]] = &[[0, 0, 0], [255, 255, 255]];

/// Scientific continuous colormaps with smooth piecewise-linear RGB sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum Colormap {
    /// Perceptually uniform sequential (default).
    #[default]
    Viridis,
    /// Perceptually uniform sequential (purple-orange-yellow).
    Plasma,
    /// Perceptually uniform sequential (black-red-yellow).
    Inferno,
    /// Perceptually uniform sequential (black-purple-cream).
    Magma,
    /// Colorblind-safe sequential (blue-slate-yellow).
    Cividis,
    /// High-contrast rainbow-like improved jet replacement.
    Turbo,
    /// Diverging blue-white-red colormap.
    Coolwarm,
    /// Diverging red-white-blue ColorBrewer palette.
    RdBu,
    /// Linear black-to-white luminance ramp.
    Grayscale,
    /// User-supplied static RGB control stops (sampled uniformly over `[0, 1]`).
    #[cfg_attr(feature = "serde", serde(skip))]
    Custom(&'static [[u8; 3]]),
}

impl Colormap {
    /// Returns the evenly spaced RGB control stops defining this colormap.
    #[must_use]
    pub const fn stops(self) -> &'static [[u8; 3]] {
        match self {
            Self::Viridis => VIRIDIS_STOPS,
            Self::Plasma => PLASMA_STOPS,
            Self::Inferno => INFERNO_STOPS,
            Self::Magma => MAGMA_STOPS,
            Self::Cividis => CIVIDIS_STOPS,
            Self::Turbo => TURBO_STOPS,
            Self::Coolwarm => COOLWARM_STOPS,
            Self::RdBu => RDBU_STOPS,
            Self::Grayscale => GRAYSCALE_STOPS,
            Self::Custom(stops) => stops,
        }
    }

    /// Samples the colormap at normalized position `t` in `[0.0, 1.0]`.
    ///
    /// Non-finite inputs return `Color32::TRANSPARENT`; finite values outside `[0, 1]` clamp.
    #[must_use]
    pub fn sample(self, t: f64) -> Color32 {
        self.sample_or(t, Color32::TRANSPARENT)
    }

    /// Samples the colormap at `t` in `[0.0, 1.0]`, returning `nan_color` for non-finite inputs.
    #[must_use]
    pub fn sample_or(self, t: f64, nan_color: Color32) -> Color32 {
        if !t.is_finite() {
            return nan_color;
        }
        let stops = self.stops();
        if stops.is_empty() {
            return nan_color;
        }
        if stops.len() == 1 {
            let [r, g, b] = stops[0];
            return Color32::from_rgb(r, g, b);
        }
        let t = t.clamp(0.0, 1.0);
        let scaled = t * (stops.len() - 1) as f64;
        let idx = (scaled.floor() as usize).min(stops.len() - 2);
        let frac = scaled - idx as f64;
        let a = stops[idx];
        let b = stops[idx + 1];
        let lerp = |u: u8, v: u8| -> u8 {
            (u as f64 + (v as f64 - u as f64) * frac).round() as u8
        };
        Color32::from_rgb(lerp(a[0], b[0]), lerp(a[1], b[1]), lerp(a[2], b[2]))
    }

    /// Builds a `resolution`-entry lookup table for fast hot-loop color mapping.
    #[must_use]
    pub fn lut(self, resolution: usize) -> Vec<Color32> {
        if resolution == 0 {
            return Vec::new();
        }
        if resolution == 1 {
            return vec![self.sample(0.5)];
        }
        (0..resolution)
            .map(|i| self.sample(i as f64 / (resolution - 1) as f64))
            .collect()
    }
}
