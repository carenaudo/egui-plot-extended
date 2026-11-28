//! Pure-Rust statistical computation engine (histograms, FFT-KDE, quantiles, survival, regression, clustering).

/// Agglomerative hierarchical clustering and optimal leaf ordering.
pub mod cluster;
pub(crate) mod fft;
/// 1D/2D histograms and hexagonal binning.
pub mod histogram;
/// FFT-accelerated 1D and 2D kernel density estimation.
pub mod kde;
/// Regression smoothers (OLS, polynomial, Huber robust, logistic, LOESS).
pub mod regression;
/// Quantiles, box/boxen summaries, ECDF, Kaplan-Meier survival, Q-Q, and bootstrap CIs.
pub mod summary;

pub use cluster::{
    ClusterError, ClusterScale, ClusterTree, DistanceMetric, LinkageMethod, LinkageStep,
    agglomerative_cluster, agglomerative_cluster_with_limit,
};

pub use histogram::{
    BinRule, BinStat, HexBinCell, HexbinResult, Hist2DResult, HistNorm, HistogramResult,
    compute_hexbin, compute_hist2d, compute_histogram,
};
pub use kde::{
    BandwidthRule, Kde1DResult, Kde2DResult, KdeKernel, compute_kde_1d, compute_kde_2d,
    hdr_thresholds,
};
pub use regression::{RegFitResult, RegMethod, fit_regression};
pub use summary::{
    BarError, BarEstimator, BoxSummary, BoxenDepthRule, BoxenLevel, BoxenSummary, CategoryStat,
    EcdfResult, EcdfStat, KaplanMeierResult, QqDistribution, QqLineFit, QqResult, compute_box_summary,
    compute_boxen, compute_category_stat, compute_ecdf, compute_kaplan_meier, compute_qq,
    normal_inv_cdf, quantile_sorted,
};
