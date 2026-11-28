//! Multi-plot figure layout engines (Seaborn figure-level and MATLAB `tiledlayout`/`stackedplot` parity).

/// Data-driven multi-panel faceting by row, column, and hue variables (`FacetGrid`).
pub mod facet_grid;
/// Bivariate joint plot with synchronized top and right marginal distributions (`JointGrid`).
#[cfg(feature = "stats")]
pub mod joint_grid;
/// $D \times D$ pairwise scatterplot/correlation matrix (`PairGrid` / `CornerPlot`).
pub mod pair_grid;
/// Synchronized vertically stacked multi-channel time-series plots (`StackedPlot`).
pub mod stacked_plot;
/// Flexible `GridSpec`-style multi-subplot layout manager (`Subplots`).
pub mod subplots;

pub use facet_grid::{
    DEFAULT_MAX_FACETS, FacetBucket, FacetError, FacetGrid, FacetHueGroup, FacetSlice,
    PreparedFacetGrid,
};
#[cfg(feature = "stats")]
pub use joint_grid::{JointGrid, JointKind, MarginalKind};
pub use pair_grid::{
    CornerPlot, DEFAULT_MAX_PAIR_DIMS, PairColumn, PairDiagKind, PairGrid, PairGridError,
    PairOffDiagKind, PreparedPairGrid,
};
pub use stacked_plot::{StackedChannel, StackedPlot};
pub use subplots::{GridCell, ShareAxis, SubplotSlot, Subplots};
