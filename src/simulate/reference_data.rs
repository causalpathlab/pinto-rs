//! Reference data for `pinto sim new --reference-data`: a real data set's
//! expression in place of the planted genes.
//!
//! data-beans fits the reference data ([`fit_global_copula`]): each gene's
//! count distribution in each of its cell groups as a Poisson mixture
//! (Kiefer and Wolfowitz 1956; fitted by EM as in Laird 1978), each gene's
//! coupling to the cells' library-size coordinate, and a low-rank Gaussian
//! copula of the highly variable genes' latent correlation beyond depth
//! (Sklar 1959; scDesign2, Sun et al. 2021; scDesign3, Song et al. 2023).
//! pinto draws the counts in its own loop, on its keyed streams (`rng.rs`),
//! so the simulator without reference data is untouched and every draw
//! keeps its key.
//!
//! The planted cell states take the reference data's cell groups, largest
//! first (the donor-only state, when there is one, the next; never the pool
//! data-beans fits the labels of fewer than 100 cells in): state `c`'s mean
//! count of gene `g` is its cell group's, `m[c,g]`. A spot's expected count
//! is the exponential of terms on the log-mean scale:
//!
//! ```text
//! log μ[g,i] = a[g] + D[g,d] + S[g,s] + E[g,i] + ln Σ_c w[i,c] · exp(T[g,c] + X[g,c,d])
//! T[g,c] = s_T · (ln m[c,g] − a[g])           a[g] = Σ_c π[c] · ln m[c,g]
//! z[g,i] = ρ[c*,g] · zd[i] + √(1 − ρ[c*,g]²) · e[g,i]
//! e[g,i] = L[h(g)] · η[i] + σ[h(g)] · ε[g,i]     (ε[g,i] for a gene outside the copula)
//! y[g,i] = F⁻¹_{c*,g}(Φ(z[g,i]); counts scaled by μ[g,i] / m[c*,g])
//! ```
//!
//! `c*` is the spot's dominant state, `π` the states' shares of the spots,
//! `E` noise drawn iid N(0, 1) per spot and gene (the part of the noise
//! the mixtures do not carry, below), `F_{c,g}` the cell
//! group's count distribution of the gene (a Poisson of mean `μ` where the
//! group never shows it), `zd` the spot's depth coordinate, `L` the
//! copula's loadings and `σ` each gene's own part: depth and the copula set
//! each count's quantile, the noise its mean beside them.
//!
//! Every term is drawn, then rescaled so its variance over the spots, alone,
//! is exactly its share of `V` (`target_shares`: summing to 1 with every
//! nuisance term on; an off term's share passes to no other), pooled over
//! [`pve_genes`] at their weights, as the manifest's
//! `realized_pve_expressed_genes` reads it ([`super::reference_scaling`]).
//! `V` is the reference cells' total log-mean variance, fixed whatever the
//! shares ([`LogMeanVariance`]): between states, the variance over the spots
//! of a gene's log mixture mean ([`cell_type_log_count_variance`]); within,
//! each state's `ln(1 + cv²)` of its mixture's rates
//! ([`within_type_log_mean_variance`]). At `pve_type` the between share
//! `T / V`, the type scale `s_T` is 1 and a spot of one state draws its
//! cell group's means.
//!
//! The noise's share of `V` is carried first by each state's own mixture,
//! the empirical spread of its rates: where `pve_noise · V` is less than
//! the within-type part, every mixture is tempered by data-beans
//! ([`mixture_keeping`]) to keep that fraction of its `ln(1 + cv²)`, and
//! `E` is 0; where it is more, the mixtures stay as fitted and `E` takes
//! the rest. The within-type spread is counted once, and at the
//! reference's own shares with no nuisance the counts are the reference's.

use data_beans::sim::copula::groups::{MIN_GROUP_CELLS, SMALL_LABELS};
use data_beans::sim::copula::mixture::{PoissonMixture, Prepared as CountDistribution};
use data_beans::sim::copula::reference::SparseRef;
use data_beans::sim::copula::{fit_global_copula, GlobalCopulaArgs, GlobalCopulaFit, GroupSpec};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// The fit's settings: data-beans' defaults for its own reference-data
/// simulators (`ReferenceFitArgs`).
const HIGHLY_VARIABLE_GENES: usize = 2000;
const COPULA_RANK: usize = 100;
/// The least share of each copula gene's latent variance kept as its own.
const COPULA_GENE_VARIANCE_FLOOR: f32 = 1e-3;
/// The least share of cells a gene must be detected in to join the copula.
const COPULA_MIN_DETECTION: f32 = 0.005;

/// Reference data as both simulators fit it: data-beans' fit, the data
/// set's cell count and content fingerprint, and the cell groups a cell
/// state or identity bin may take (all but the pool of small labels).
pub struct FittedReferenceData {
    pub fit: GlobalCopulaFit,
    pub n_cells: usize,
    pub content_fingerprint: String,
    pub usable_cell_groups: Vec<usize>,
}

/// Open the reference data at `path` as pinto opens data files and fit it
/// in the cell groups `labels` names (one per cell, or `cell<TAB>label`
/// lines), else in `n_cell_groups` k-means groups.
pub fn fit_reference_data(
    path: &str,
    labels: Option<&str>,
    n_cell_groups: usize,
) -> anyhow::Result<FittedReferenceData> {
    if let Some(labels) = labels {
        check_text_labels(labels)?;
    }
    let data = data_beans::convert::try_open_or_convert(path)?;
    fit_opened(&data, path, labels, n_cell_groups)
}

/// The labels are read as text by the copula fit: a cell and a label per
/// line, tab- or comma-separated, or one label per cell in the data's order.
/// A file that is not text (a parquet labels table) is refused here, by
/// name, rather than read as empty.
fn check_text_labels(path: &str) -> anyhow::Result<()> {
    use std::io::Read;
    // the head of the file is enough to tell text from binary
    let mut head = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(1 << 16).read_to_end(&mut head))
        .map_err(|e| anyhow::anyhow!("labels {path}: {e}"))?;
    let text = match std::str::from_utf8(&head) {
        Ok(text) => text,
        // a character cut at the head's end is still text
        Err(e) if e.error_len().is_none() => std::str::from_utf8(&head[..e.valid_up_to()])?,
        Err(_) => "",
    };
    let first = text.lines().find(|l| !l.trim().is_empty());
    anyhow::ensure!(
        first.is_some(),
        "labels {path}: not a text table. Reference-data labels are read as a cell and a \
         label per line (cell<TAB>label), or one label per cell in the data's order; a \
         parquet labels table is read by --cell-types, not here"
    );
    Ok(())
}

/// [`fit_reference_data`] on the reference data `data`, opened from `path`.
fn fit_opened(
    data: &SparseRef,
    path: &str,
    labels: Option<&str>,
    n_cell_groups: usize,
) -> anyhow::Result<FittedReferenceData> {
    let n_cells = data
        .num_columns()
        .ok_or_else(|| anyhow::anyhow!("--reference-data {path}: its cell count is not stored"))?;
    let fit = fit_global_copula(&GlobalCopulaArgs {
        sc: data,
        n_hvg: HIGHLY_VARIABLE_GENES,
        copula_rank: COPULA_RANK,
        regularization: COPULA_GENE_VARIANCE_FLOOR,
        hvg_min_detection: COPULA_MIN_DETECTION,
        groups: match labels {
            Some(l) => GroupSpec::Labels(l.into()),
            None => GroupSpec::Cluster(n_cell_groups),
        },
    })?;
    // the pooled small labels are no one cell type
    let usable_cell_groups = (0..fit.groups.len())
        .filter(|&k| fit.groups[k].name != SMALL_LABELS)
        .collect();
    let content_fingerprint = content_fingerprint(&fit.gene_names, n_cells, &fit.mu_hat);
    Ok(FittedReferenceData {
        fit,
        n_cells,
        content_fingerprint,
        usable_cell_groups,
    })
}

/// A gene's copula latent at a cell or spot of copula factors `factors`
/// and own draw `own`: `L[h] · η + σ[h] · ε` for the gene's copula row `h`
/// of `loadings` and `gene_sd`, `ε` for a gene outside the copula.
pub fn copula_latent(
    loadings: &DMatrix<f32>,
    gene_sd: &DVector<f32>,
    row: Option<usize>,
    factors: &[f64],
    own: f64,
) -> f64 {
    match row {
        Some(h) => {
            let from_factors: f64 = factors
                .iter()
                .enumerate()
                .map(|(k, f)| f64::from(loadings[(h, k)]) * f)
                .sum();
            from_factors + f64::from(gene_sd[h]) * own
        }
        None => own,
    }
}

/// A count at quantile `u` of a cell group's count distribution of a gene
/// of mean count `group_mean`, its counts scaled to mean `mean`;
/// `poisson(u, mean)` where the group never shows the gene.
pub fn count_at_quantile(
    distribution: &CountDistribution,
    group_mean: f64,
    u: f64,
    mean: f64,
    poisson: impl Fn(f64, f64) -> f64,
) -> f64 {
    if group_mean > 0.0 {
        f64::from(distribution.inverse_cdf(u, mean / group_mean))
    } else {
        poisson(u, mean)
    }
}

/// Cell groups the reference data is fitted in without labels, at least.
pub const MIN_CELL_GROUPS: usize = 8;

/// The k-means groups to ask next of `n_cells` reference cells, `asked`
/// of which kept `kept` of [`MIN_GROUP_CELLS`] cells or more (the smaller
/// join their nearest), for `n_states` planted cell states: as many more as
/// were missing, while that many could all keep [`MIN_GROUP_CELLS`] cells;
/// `None` when `kept` suffices or no more are worth asking.
pub fn more_cell_groups(
    asked: usize,
    kept: usize,
    n_states: usize,
    n_cells: usize,
) -> Option<usize> {
    if kept >= n_states {
        return None;
    }
    let next = asked + n_states - kept;
    (next * MIN_GROUP_CELLS <= n_cells).then_some(next)
}

/// Refits of the reference data asking more k-means groups, at most: each
/// is a whole copula fit.
const MAX_CELL_GROUP_REFITS: usize = 3;

/// [`fit_reference_data`] in the cell groups `labels` names, else in
/// `max(MIN_CELL_GROUPS, n_states)` k-means groups, refitted asking
/// [`more_cell_groups`] while fewer than `n_states` are left, at most
/// [`MAX_CELL_GROUP_REFITS`] times. Labels are fitted once: their groups are
/// the user's.
fn fit_enough_cell_groups(
    path: &str,
    labels: Option<&str>,
    n_states: usize,
) -> anyhow::Result<FittedReferenceData> {
    let data = data_beans::convert::try_open_or_convert(path)?;
    let mut asked = MIN_CELL_GROUPS.max(n_states);
    let mut fitted = fit_opened(&data, path, labels, asked)?;
    if labels.is_some() {
        return Ok(fitted);
    }
    for _ in 0..MAX_CELL_GROUP_REFITS {
        let kept = fitted.usable_cell_groups.len();
        let Some(next) = more_cell_groups(asked, kept, n_states, fitted.n_cells) else {
            break;
        };
        log::info!(
            "--reference-data {path}: {kept} of {asked} k-means groups kept {MIN_GROUP_CELLS} \
             cells or more, for {n_states} planted cell states; asking {next}"
        );
        asked = next;
        fitted = fit_opened(&data, path, labels, asked)?;
    }
    Ok(fitted)
}

/// The parameters reference data replaces: refused beside it, by name.
pub const PARAMS_REFERENCE_DATA_REPLACES: [&str; 10] = [
    "n_genes",
    "log_mean",
    "log_mean_sd",
    "dispersion",
    "dispersion_sd",
    "depth_sd",
    "patch_cosine",
    "log_rate_var",
    "copula_rank",
    "copula_strength",
];

/// Reference data, fitted, for the cell states it backs.
pub struct ReferenceData {
    pub gene_names: Vec<Box<str>>,
    pub n_cells: usize,
    /// Each cell group's name and share of the reference data's cells.
    pub cell_groups: Vec<(String, f64)>,
    /// Each planted cell state's cell group.
    pub cell_group_of_state: Vec<usize>,
    /// `mean_count_by_state[c][g]`: state `c`'s mean count of gene `g`.
    pub mean_count_by_state: Vec<Vec<f64>>,
    /// `floored_mean_count_by_state[c][g]`: that mean floored at the
    /// detection limit of state `c`'s cell group (half a count over its
    /// cells, [`detection_limit`]): a gene its cells never show is below
    /// that, not at 0. Its log is the cell-type term of the log mean.
    pub floored_mean_count_by_state: Vec<Vec<f64>>,
    /// `count_distribution_by_state[c][g]`: its count distribution.
    pub count_distribution_by_state: Vec<Vec<CountDistribution>>,
    /// `depth_coupling_by_state[c][g]`: gene `g`'s latent correlation with
    /// depth in state `c`'s cell group.
    pub depth_coupling_by_state: Vec<Vec<f64>>,
    /// Gene `g`'s row of the copula, when it is in it.
    pub copula_row_of_gene: Vec<Option<u32>>,
    /// The copula's loadings (copula genes × rank) and each copula gene's
    /// own standard deviation.
    pub copula_loadings: DMatrix<f32>,
    pub copula_gene_sd: DVector<f32>,
    /// Genes detected in at least one cell; the rest are never drawn.
    pub detected: Vec<bool>,
    /// Every gene's mean count over all the cells, and the extra-Poisson
    /// variance of its counts (`cv²` of its mixture's rates: the NB
    /// dispersion of the same variance).
    pub pooled_mean_count: Vec<f64>,
    pub pooled_extra_poisson_variance: Vec<f64>,
    /// `V`, the reference cells' total log-mean variance every term is a
    /// share of, and the genes and weights it, the scaling and the realized
    /// PVE are read over ([`pve_genes`]).
    pub log_mean_variance: LogMeanVariance,
    /// The share of its own log-mean spread, `ln(1 + cv²)`, each state's
    /// mixture keeps ([`mixture_keeping`]): the noise's share of `V` over
    /// the reference's within-type part, at most 1; how many mixtures could
    /// not come down to it; and per gene, the log-mean variance within
    /// states its kept mixtures carry, at the states' shares of the spots.
    pub mixture_spread_kept: f64,
    pub mixtures_at_floor: usize,
    pub mixture_log_mean_variance: Vec<f64>,
    /// `a[g]`: gene `g`'s floored log mean count, averaged over the states
    /// at their shares of the spots; the type term is relative to it.
    pub log_mean_level: Vec<f64>,
    pub pve_genes: Vec<(usize, f64)>,
    /// A hash of the reference data's content (genes, cells, every gene's
    /// mean count).
    pub content_fingerprint: String,
}

impl ReferenceData {
    /// Fit the reference data at `path` (opened as pinto opens data files)
    /// in the cell groups `labels` names (one per cell, or `cell<TAB>label`
    /// lines), else in `max(MIN_CELL_GROUPS, n states)` k-means groups or
    /// more ([`fit_enough_cell_groups`]), for
    /// states holding shares `spot_share_by_state` of the spots, whose
    /// mixtures are `spot_mixtures` (per section, per spot), each state's
    /// mixtures keeping `noise_share` of `V` of their spread
    /// ([`Self::mixture_spread_kept`]).
    pub fn fit(
        path: &str,
        labels: Option<&str>,
        spot_share_by_state: &[f64],
        spot_mixtures: &[Vec<Vec<f64>>],
        noise_share: f64,
    ) -> anyhow::Result<Self> {
        let n_states = spot_share_by_state.len();
        let FittedReferenceData {
            fit,
            n_cells,
            content_fingerprint,
            usable_cell_groups: mut largest_first,
        } = fit_enough_cell_groups(path, labels, n_states)?;
        largest_first.sort_by(|&a, &b| {
            fit.groups[b]
                .share
                .total_cmp(&fit.groups[a].share)
                .then(a.cmp(&b))
        });
        let (groups, fate, remedy) = match labels {
            Some(_) => (
                "labels",
                "are pooled, and the pool backs no state",
                "--reference-data-labels with more groups",
            ),
            None => (
                "k-means groups",
                "join their nearest, even with more groups asked",
                "--reference-data-labels",
            ),
        };
        anyhow::ensure!(
            largest_first.len() >= n_states,
            "--reference-data {path}: {} cell group(s) for {n_states} planted cell states \
             ({groups} of fewer than {MIN_GROUP_CELLS} cells {fate}); give {remedy}, or a \
             scenario with fewer states",
            largest_first.len(),
        );
        let cell_group_of_state: Vec<usize> = largest_first[..n_states].to_vec();
        let floor_by_state: Vec<f64> = cell_group_of_state
            .iter()
            .map(|&k| detection_limit(fit.groups[k].share, n_cells))
            .collect();
        let n_genes = fit.n_genes;
        let mean_count_by_state: Vec<Vec<f64>> = cell_group_of_state
            .iter()
            .map(|&k| fit.groups[k].marginals.iter().map(|m| m.mean()).collect())
            .collect();
        let floored_mean_count_by_state: Vec<Vec<f64>> = mean_count_by_state
            .iter()
            .zip(&floor_by_state)
            .map(|(means, &floor)| means.iter().map(|m| m.max(floor)).collect())
            .collect();
        let depth_coupling_by_state = cell_group_of_state
            .iter()
            .map(|&k| {
                fit.groups[k]
                    .depth_rho
                    .iter()
                    .map(|&r| f64::from(r))
                    .collect()
            })
            .collect();
        let mut detected = vec![false; n_genes];
        for &g in &fit.active_genes {
            detected[g] = true;
        }
        let pooled_mean_count: Vec<f64> = fit.marginals.iter().map(|m| m.mean()).collect();
        let pooled_extra_poisson_variance = fit.marginals.iter().map(|m| m.rate_cv2()).collect();
        let pve_genes = pve_genes(&floored_mean_count_by_state, spot_share_by_state, &detected);
        let rate_cv2_by_state: Vec<Vec<f64>> = cell_group_of_state
            .iter()
            .map(|&k| {
                fit.groups[k]
                    .marginals
                    .iter()
                    .map(PoissonMixture::rate_cv2)
                    .collect()
            })
            .collect();
        let log_mean_variance = LogMeanVariance {
            between_type: cell_type_log_count_variance(
                &floored_mean_count_by_state,
                spot_mixtures,
                &pve_genes,
            ),
            within_type: within_type_log_mean_variance(
                &rate_cv2_by_state,
                spot_share_by_state,
                &pve_genes,
            ),
        };
        // each state's mixtures keep the noise's share of `V`, or all of
        // their own spread when that is less
        let within = log_mean_variance.within_type;
        let mixture_spread_kept = if within > 0.0 {
            (noise_share * log_mean_variance.total() / within).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let kept: Vec<Vec<(PoissonMixture, bool)>> = cell_group_of_state
            .iter()
            .map(|&k| {
                fit.groups[k]
                    .marginals
                    .par_iter()
                    .enumerate()
                    .map(|(g, m)| {
                        if detected[g] {
                            mixture_keeping(m, mixture_spread_kept)
                        } else {
                            (m.clone(), true)
                        }
                    })
                    .collect()
            })
            .collect();
        let mixtures_at_floor = kept.iter().flatten().filter(|(_, ok)| !ok).count();
        if mixtures_at_floor > 0 {
            log::warn!(
                "--reference-data {path}: {mixtures_at_floor} state-gene mixture(s) keep more \
                 than the noise's share of their spread, their zeros alone exceeding it"
            );
        }
        let count_distribution_by_state: Vec<Vec<CountDistribution>> = kept
            .iter()
            .map(|by_gene| by_gene.iter().map(|(m, _)| m.prepare()).collect())
            .collect();
        let kept_rate_cv2_by_state: Vec<Vec<f64>> = kept
            .iter()
            .map(|by_gene| by_gene.iter().map(|(m, _)| m.rate_cv2()).collect())
            .collect();
        let mixture_log_mean_variance: Vec<f64> = (0..n_genes)
            .map(|g| {
                within_type_log_mean_variance(
                    &kept_rate_cv2_by_state,
                    spot_share_by_state,
                    &[(g, 1.0)],
                )
            })
            .collect();
        let log_mean_level = (0..n_genes)
            .map(|g| {
                floored_mean_count_by_state
                    .iter()
                    .zip(spot_share_by_state)
                    .map(|(m, share)| share * m[g].ln())
                    .sum()
            })
            .collect();
        Ok(Self {
            gene_names: fit.gene_names,
            n_cells,
            cell_groups: fit
                .groups
                .iter()
                .map(|g| (g.name.clone(), g.share))
                .collect(),
            cell_group_of_state,
            mean_count_by_state,
            floored_mean_count_by_state,
            count_distribution_by_state,
            depth_coupling_by_state,
            copula_row_of_gene: fit.hvg_pos,
            copula_loadings: fit.copula.factor,
            copula_gene_sd: fit.copula.ridge_sd,
            detected,
            pooled_mean_count,
            pooled_extra_poisson_variance,
            log_mean_variance,
            mixture_spread_kept,
            mixtures_at_floor,
            mixture_log_mean_variance,
            log_mean_level,
            pve_genes,
            content_fingerprint,
        })
    }

    pub fn n_genes(&self) -> usize {
        self.gene_names.len()
    }

    /// Each state's marker genes: the `k` detected genes whose mean count in
    /// that state most exceeds their mean over the other states (log ratio,
    /// counts floored at a thousandth), each gene one state's alone, as the
    /// planted programs are sets of genes.
    pub fn marker_genes_by_state(&self, k: usize) -> Vec<Vec<f64>> {
        let means = &self.mean_count_by_state;
        let n_states = means.len();
        let floor = 1e-3;
        let mut program = vec![vec![0.0; self.n_genes()]; n_states];
        let mut taken = vec![false; self.n_genes()];
        let ranked: Vec<Vec<usize>> = (0..n_states)
            .map(|c| {
                let log_ratio: Vec<f64> = (0..self.n_genes())
                    .map(|g| {
                        let others: f64 = (0..n_states)
                            .filter(|&o| o != c)
                            .map(|o| means[o][g])
                            .sum::<f64>()
                            / (n_states - 1).max(1) as f64;
                        (means[c][g].max(floor) / others.max(floor)).ln()
                    })
                    .collect();
                let mut genes: Vec<usize> = (0..self.n_genes())
                    .filter(|&g| self.detected[g] && means[c][g] > 0.0 && log_ratio[g] > 0.0)
                    .collect();
                genes.sort_by(|&a, &b| log_ratio[b].total_cmp(&log_ratio[a]).then(a.cmp(&b)));
                genes
            })
            .collect();
        // round robin, so no state takes another's best
        for _ in 0..k {
            for (c, genes) in ranked.iter().enumerate() {
                if let Some(g) = genes.iter().copied().find(|&g| !taken[g]) {
                    program[c][g] = 1.0;
                    taken[g] = true;
                }
            }
        }
        program
    }
}

/// `mixture` tempered by data-beans ([`PoissonMixture::leaving_room_for`])
/// so its log-mean spread, `ln(1 + cv²)` of its rates, is `keep` of its
/// own, its mean unchanged; itself at `keep` 1 or more. `false` where its
/// zeros alone hold more than that, the rates then all one.
pub fn mixture_keeping(mixture: &PoissonMixture, keep: f64) -> (PoissonMixture, bool) {
    if keep >= 1.0 {
        return (mixture.clone(), true);
    }
    let room = (1.0 + mixture.rate_cv2()).powf(1.0 - keep.max(0.0));
    mixture.leaving_room_for(room)
}

/// `V`, the reference cells' total log-mean variance, in its two parts,
/// each averaged over [`pve_genes`] at their weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogMeanVariance {
    /// `T`: between states ([`cell_type_log_count_variance`]).
    pub between_type: f64,
    /// Within states ([`within_type_log_mean_variance`]).
    pub within_type: f64,
}

impl LogMeanVariance {
    /// `V`: the two parts summed.
    pub fn total(&self) -> f64 {
        self.between_type + self.within_type
    }
}

/// The variance of the reference cells' log mean within their states:
/// state `c`'s `ln(1 + cv²[c,g])`, `cv²` of its mixture's rates (the log
/// variance of a log-normal of that `cv²`, finite where a rate is 0), at
/// the states' shares of the spots, averaged over `genes` at their weights.
pub fn within_type_log_mean_variance(
    rate_cv2_by_state: &[Vec<f64>],
    spot_share_by_state: &[f64],
    genes: &[(usize, f64)],
) -> f64 {
    let (weighted, total) = genes.iter().fold((0.0, 0.0), |(s, t), &(g, weight)| {
        let within: f64 = rate_cv2_by_state
            .iter()
            .zip(spot_share_by_state)
            .map(|(cv2, share)| share * cv2[g].ln_1p())
            .sum();
        (s + weight * within, t + weight)
    });
    if total > 0.0 {
        weighted / total
    } else {
        0.0
    }
}

/// The least mean count a cell group of `share` of `n_cells` cells can
/// tell from zero: half a count over its cells.
pub fn detection_limit(share: f64, n_cells: usize) -> f64 {
    0.5 / (share * n_cells as f64).max(1.0)
}

/// Genes the nuisance is scaled on and its realized PVE read over: the
/// [`PVE_GENES`] detected genes of the largest mean count at the states'
/// shares of the spots, each with that mean count as its weight.
pub const PVE_GENES: usize = 2000;

/// The [`PVE_GENES`] genes and their weights, by decreasing weight.
pub fn pve_genes(
    floored_mean_count_by_state: &[Vec<f64>],
    spot_share_by_state: &[f64],
    detected: &[bool],
) -> Vec<(usize, f64)> {
    let mut genes: Vec<(usize, f64)> = (0..detected.len())
        .filter(|&g| detected[g])
        .map(|g| {
            let weight: f64 = floored_mean_count_by_state
                .iter()
                .zip(spot_share_by_state)
                .map(|(m, share)| share * m[g])
                .sum();
            (g, weight)
        })
        .collect();
    genes.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    genes.truncate(PVE_GENES);
    genes
}

/// `T`: the variance over spots of a gene's log mixture mean count,
/// `ln Σ_c w[i,c] m[c,g]` with each state's mean floored at its detection
/// limit (`floored_mean_count_by_state`), averaged over `genes` at their
/// weights ([`pve_genes`]): what the realized PVE measures the cell-type
/// term by, so the nuisance's shares of it are its targets in expectation.
pub fn cell_type_log_count_variance(
    floored_mean_count_by_state: &[Vec<f64>],
    spot_mixtures: &[Vec<Vec<f64>>],
    genes: &[(usize, f64)],
) -> f64 {
    use rayon::prelude::*;
    let spots: Vec<&Vec<f64>> = spot_mixtures.iter().flatten().collect();
    let (weighted_variance, total_weight) = genes
        .par_iter()
        .map(|&(g, weight)| {
            let log_means: Vec<f64> = spots
                .iter()
                .map(|mixture| {
                    mixture
                        .iter()
                        .zip(floored_mean_count_by_state)
                        .map(|(w, m)| w * m[g])
                        .sum::<f64>()
                        .ln()
                })
                .collect();
            (weight * super::field::mean_sd(&log_means).1.powi(2), weight)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    if total_weight > 0.0 {
        weighted_variance / total_weight
    } else {
        0.0
    }
}

/// FNV-1a over the genes' names, the cell count and every gene's mean count:
/// the data set's identity, which a record can carry without its path.
pub fn content_fingerprint(gene_names: &[Box<str>], n_cells: usize, mean_counts: &[f32]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for name in gene_names {
        eat(name.as_bytes());
        eat(&[0]);
    }
    eat(&(n_cells as u64).to_le_bytes());
    for m in mean_counts {
        eat(&m.to_le_bytes());
    }
    format!("{h:016x}")
}

#[cfg(test)]
#[path = "tests/reference_data.rs"]
mod tests;
