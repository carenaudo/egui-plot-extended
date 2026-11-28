use core::fmt;

/// Pairwise dissimilarity metric used for hierarchical clustering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum DistanceMetric {
    /// Euclidean ($L_2$) distance between observation vectors.
    #[default]
    Euclidean,
    /// Manhattan ($L_1$) distance between observation vectors.
    Manhattan,
    /// Cosine distance `1 - cos(u, v)` clamped to `[0.0, 2.0]`.
    Cosine,
    /// Pearson correlation distance `1 - corr(u, v)` clamped to `[0.0, 2.0]`.
    Correlation,
}

/// Agglomerative linkage criterion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum LinkageMethod {
    /// Single-linkage (minimum pairwise distance).
    Single,
    /// Complete-linkage (maximum pairwise distance).
    Complete,
    /// Unweighted Pair Group Method with Arithmetic Mean (UPGMA / average linkage).
    Average,
    /// Ward minimum-variance linkage (recommended for Euclidean inputs).
    #[default]
    Ward,
}

/// Axis standardization mode for [`crate::items::Clustermap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum ClusterScale {
    /// Use raw matrix values without scaling.
    #[default]
    None,
    /// Scale each row independently (`z_score` or `[0, 1]` min-max).
    Rows,
    /// Scale each column independently (`z_score` or `[0, 1]` min-max).
    Cols,
}

/// Errors returned by [`agglomerative_cluster`] and [`agglomerative_cluster_with_limit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClusterError {
    /// Input had zero observations.
    EmptyInput,
    /// Observation count exceeded the safety cap `limit`.
    TooManyItems {
        /// Number of rows/columns passed.
        count: usize,
        /// Configured cap before opting into a higher limit.
        limit: usize,
    },
}

impl fmt::Display for ClusterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "cannot cluster empty input"),
            Self::TooManyItems { count, limit } => {
                write!(
                    f,
                    "clustering {count} items exceeds safety limit {limit}; pass explicit limit to override"
                )
            }
        }
    }
}

impl std::error::Error for ClusterError {}

/// One merge event in an agglomerative [`ClusterTree`].
///
/// Cluster indices `< n_leaves` refer to original leaf items; indices `>= n_leaves`
/// refer to earlier merge step `idx - n_leaves`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct LinkageStep {
    /// Left child cluster id.
    pub left: usize,
    /// Right child cluster id.
    pub right: usize,
    /// Inter-cluster linkage distance at this merge.
    pub distance: f64,
    /// Total number of leaves in the resulting cluster.
    pub size: usize,
}

/// Complete hierarchical clustering dendrogram tree and ordered leaf permutation.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct ClusterTree {
    /// Total leaf count `N`.
    pub n_leaves: usize,
    /// `N.saturating_sub(1)` merge steps in non-decreasing height order (monotonic for Ward/Average/Single/Complete).
    pub steps: Vec<LinkageStep>,
    /// Ordered permutation of original leaf indices `0..N` minimizing adjacent boundary distances.
    pub leaf_order: Vec<usize>,
    /// Maximum merge distance across all steps (`0.0` if `n_leaves <= 1`).
    pub max_distance: f64,
}

/// Default soft limit for automatic clustering (`2,500` items).
pub const DEFAULT_CLUSTER_LIMIT: usize = 2_500;

/// Performs agglomerative hierarchical clustering on `rows` with the default safety limit ([`DEFAULT_CLUSTER_LIMIT`]).
pub fn agglomerative_cluster(
    rows: &[&[f64]],
    metric: DistanceMetric,
    linkage: LinkageMethod,
) -> Result<ClusterTree, ClusterError> {
    agglomerative_cluster_with_limit(rows, metric, linkage, DEFAULT_CLUSTER_LIMIT)
}

/// Performs agglomerative hierarchical clustering on `rows` with an explicit item count cap `max_items`.
///
/// Runs in $O(N^2)$ time using Lance-Williams updates and active-cluster nearest-neighbor caching,
/// followed by bottom-up subtree flip optimization for `leaf_order`.
pub fn agglomerative_cluster_with_limit(
    rows: &[&[f64]],
    metric: DistanceMetric,
    linkage: LinkageMethod,
    max_items: usize,
) -> Result<ClusterTree, ClusterError> {
    let n = rows.len();
    if n == 0 {
        return Err(ClusterError::EmptyInput);
    }
    if n > max_items {
        return Err(ClusterError::TooManyItems {
            count: n,
            limit: max_items,
        });
    }
    if n == 1 {
        return Ok(ClusterTree {
            n_leaves: 1,
            steps: Vec::new(),
            leaf_order: vec![0],
            max_distance: 0.0,
        });
    }

    // Store initial pairwise distances in an active N x N matrix plus a preserved leaf matrix for leaf ordering.
    let mut leaf_dist = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = pairwise_distance(rows[i], rows[j], metric);
            leaf_dist[i * n + j] = d;
            leaf_dist[j * n + i] = d;
        }
    }

    let total_clusters = 2 * n - 1;
    let mut active = vec![false; total_clusters];
    let mut size = vec![0usize; total_clusters];
    for i in 0..n {
        active[i] = true;
        size[i] = 1;
    }

    // Only keep active cluster distances in an indexed table up to n slots mapped by slot_of_cluster?
    // Even simpler and cache-friendly: reuse slot `a` (the lower index among merged `a` and `b`) in `dist[0..n*n]`!
    let mut dist = leaf_dist.clone();
    let mut slot_cluster: Vec<usize> = (0..n).collect();

    // Precompute nearest neighbor per slot.
    let mut nn_slot = vec![0usize; n];
    let mut nn_dist = vec![f64::INFINITY; n];
    for i in 0..n {
        recompute_nn(i, n, &slot_cluster, &active, &dist, &mut nn_slot, &mut nn_dist);
    }

    let mut steps = Vec::with_capacity(n - 1);
    let mut max_distance = 0.0_f64;

    for step_idx in 0..(n - 1) {
        // Find global minimum pair across active slots using cached nearest neighbors.
        let mut best_sa = usize::MAX;
        let mut best_sb = usize::MAX;
        let mut best_d = f64::INFINITY;
        for sa in 0..n {
            let ca = slot_cluster[sa];
            if !active[ca] {
                continue;
            }
            if nn_dist[sa] < best_d {
                best_d = nn_dist[sa];
                best_sa = sa;
                best_sb = nn_slot[sa];
            }
        }
        if best_sa == usize::MAX || best_sb == usize::MAX {
            break;
        }
        if best_sa > best_sb {
            core::mem::swap(&mut best_sa, &mut best_sb);
        }

        let ca = slot_cluster[best_sa];
        let cb = slot_cluster[best_sb];
        let na = size[ca] as f64;
        let nb = size[cb] as f64;
        let dab = dist[best_sa * n + best_sb];

        let new_id = n + step_idx;
        let new_size = size[ca] + size[cb];
        active[ca] = false;
        active[cb] = false;
        active[new_id] = true;
        size[new_id] = new_size;

        // Place new cluster into `best_sa` slot; `best_sb` stays dead.
        slot_cluster[best_sa] = new_id;

        max_distance = max_distance.max(dab);
        steps.push(LinkageStep {
            left: ca,
            right: cb,
            distance: dab,
            size: new_size,
        });

        for sk in 0..n {
            let ck = slot_cluster[sk];
            if !active[ck] || sk == best_sa {
                continue;
            }
            let d_ak = dist[best_sa * n + sk];
            let d_bk = dist[best_sb * n + sk];
            let nk = size[ck] as f64;
            let d_new = match linkage {
                LinkageMethod::Single => d_ak.min(d_bk),
                LinkageMethod::Complete => d_ak.max(d_bk),
                LinkageMethod::Average => (na * d_ak + nb * d_bk) / (na + nb),
                LinkageMethod::Ward => {
                    let denom = na + nb + nk;
                    let sq = ((na + nk) * d_ak * d_ak + (nb + nk) * d_bk * d_bk - nk * dab * dab)
                        / denom.max(1.0);
                    sq.max(0.0).sqrt()
                }
            };
            dist[best_sa * n + sk] = d_new;
            dist[sk * n + best_sa] = d_new;
        }

        // Update NN caches for active slots affected by merge of `ca` and `cb`.
        for sk in 0..n {
            let ck = slot_cluster[sk];
            if !active[ck] {
                continue;
            }
            if sk == best_sa || nn_slot[sk] == best_sa || nn_slot[sk] == best_sb {
                recompute_nn(sk, n, &slot_cluster, &active, &dist, &mut nn_slot, &mut nn_dist);
            } else {
                let d = dist[sk * n + best_sa];
                if d < nn_dist[sk] {
                    nn_dist[sk] = d;
                    nn_slot[sk] = best_sa;
                }
            }
        }
    }

    let leaf_order = compute_optimal_leaf_order(n, &steps, &leaf_dist);

    Ok(ClusterTree {
        n_leaves: n,
        steps,
        leaf_order,
        max_distance,
    })
}

fn recompute_nn(
    s: usize,
    n: usize,
    slot_cluster: &[usize],
    active: &[bool],
    dist: &[f64],
    nn_slot: &mut [usize],
    nn_dist: &mut [f64],
) {
    let mut best_j = s;
    let mut best_d = f64::INFINITY;
    let row = &dist[s * n..(s + 1) * n];
    for j in 0..n {
        if j != s && active[slot_cluster[j]] && row[j] < best_d {
            best_d = row[j];
            best_j = j;
        }
    }
    nn_slot[s] = best_j;
    nn_dist[s] = best_d;
}

/// Fast bottom-up leaf-ordering heuristic: at each merge `(left, right)`, chooses whether to
/// flip the left and/or right leaf list to minimize the leaf distance across the inner seam.
fn compute_optimal_leaf_order(n: usize, steps: &[LinkageStep], leaf_dist: &[f64]) -> Vec<usize> {
    let mut lists: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    lists.resize(n + steps.len(), Vec::new());

    for (idx, step) in steps.iter().enumerate() {
        let mut left = core::mem::take(&mut lists[step.left]);
        let mut right = core::mem::take(&mut lists[step.right]);

        if !left.is_empty() && !right.is_empty() {
            let l_first = left[0];
            let l_last = *left.last().unwrap();
            let r_first = right[0];
            let r_last = *right.last().unwrap();

            // 4 combinations of (flip_left, flip_right): boundary pair placed adjacent is (left_end, right_start).
            let c00 = leaf_dist[l_last * n + r_first]; // no flip
            let c01 = leaf_dist[l_last * n + r_last]; // flip right
            let c10 = leaf_dist[l_first * n + r_first]; // flip left
            let c11 = leaf_dist[l_first * n + r_last]; // flip both

            let best = c00.min(c01).min(c10).min(c11);
            if (best - c01).abs() < 1e-15 && c01 < c00 {
                right.reverse();
            } else if (best - c10).abs() < 1e-15 && c10 < c00 {
                left.reverse();
            } else if (best - c11).abs() < 1e-15 && c11 < c00 {
                left.reverse();
                right.reverse();
            }
        }

        left.extend(right);
        lists[n + idx] = left;
    }

    lists.pop().unwrap_or_default()
}

fn pairwise_distance(a: &[f64], b: &[f64], metric: DistanceMetric) -> f64 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    match metric {
        DistanceMetric::Euclidean => {
            let mut sum_sq = 0.0;
            let mut count = 0usize;
            for i in 0..len {
                let (x, y) = (a[i], b[i]);
                if x.is_finite() && y.is_finite() {
                    let d = x - y;
                    sum_sq += d * d;
                    count += 1;
                }
            }
            if count == 0 {
                0.0
            } else {
                (sum_sq * (len as f64 / count as f64)).sqrt()
            }
        }
        DistanceMetric::Manhattan => {
            let mut sum = 0.0;
            let mut count = 0usize;
            for i in 0..len {
                let (x, y) = (a[i], b[i]);
                if x.is_finite() && y.is_finite() {
                    sum += (x - y).abs();
                    count += 1;
                }
            }
            if count == 0 {
                0.0
            } else {
                sum * (len as f64 / count as f64)
            }
        }
        DistanceMetric::Cosine => {
            let mut dot = 0.0;
            let mut na = 0.0;
            let mut nb = 0.0;
            for i in 0..len {
                let (x, y) = (a[i], b[i]);
                if x.is_finite() && y.is_finite() {
                    dot += x * y;
                    na += x * x;
                    nb += y * y;
                }
            }
            let denom = (na * nb).sqrt();
            if denom <= 1e-15 {
                0.0
            } else {
                (1.0 - dot / denom).clamp(0.0, 2.0)
            }
        }
        DistanceMetric::Correlation => {
            let mut sum_a = 0.0;
            let mut sum_b = 0.0;
            let mut count = 0usize;
            for i in 0..len {
                let (x, y) = (a[i], b[i]);
                if x.is_finite() && y.is_finite() {
                    sum_a += x;
                    sum_b += y;
                    count += 1;
                }
            }
            if count == 0 {
                return 0.0;
            }
            let ma = sum_a / count as f64;
            let mb = sum_b / count as f64;
            let mut cov = 0.0;
            let mut va = 0.0;
            let mut vb = 0.0;
            for i in 0..len {
                let (x, y) = (a[i], b[i]);
                if x.is_finite() && y.is_finite() {
                    let da = x - ma;
                    let db = y - mb;
                    cov += da * db;
                    va += da * da;
                    vb += db * db;
                }
            }
            let denom = (va * vb).sqrt();
            if denom <= 1e-15 {
                0.0
            } else {
                (1.0 - cov / denom).clamp(0.0, 2.0)
            }
        }
    }
}
