//! Reference data for `pinto lra simulate --reference-data`: the program
//! genes' counts drawn with a real data set's count distributions and
//! gene-gene correlation, around the tissue's own mean counts.
//!
//! data-beans fits the reference data ([`fit_global_copula`]): each gene's
//! count distribution in each cell group as a Poisson mixture, and a
//! low-rank Gaussian copula of its highly variable genes. Each identity bin
//! of the tissue takes the cell group whose mean counts over the program
//! genes correlate best with the bin's (Pearson, on `ln(1 + mean)`). A
//! program gene the reference data has is then drawn per receiver `i` in
//! bin `b` as
//!
//! ```text
//! m[i,g] = sf[i] · μ[b,g] · lift[i] · e^{θ_i}       (the tissue's mean, as without reference data)
//! z[i,g] = L[h(g)] · η[i] + σ[h(g)] · ε[i,g]         (ε[i,g] for a gene outside the copula)
//! y[i,g] = F⁻¹_{k(b),g}(Φ(z[i,g]); counts scaled by m[i,g] / m_ref[k(b),g])
//! ```
//!
//! in place of the Poisson log-normal draw: the mean is the tissue's, the
//! shape around it (extra-Poisson spread, zeros) and the genes'
//! co-variation the reference data's. Both potential outcomes read the one
//! `z[i,g]`, so they differ by the effect alone. A gene the reference data
//! does not have keeps the Poisson log-normal draw.
//!
//! The shares of a program gene's log-mean variance beyond the cell type
//! (`effect_pve`, `response_field_pve`, and the noise they leave) are of
//! `V`, the reference cells' log-mean variance within their cell groups
//! ([`ReferenceProgramGenes::log_mean_variance_within`]), not of 1: the
//! effect explains `effect_pve · V`, and the noise is each group's own
//! mixture, tempered by data-beans to keep the noise's share of its
//! log-mean spread ([`mixture_keeping`]), as in `pinto sim new
//! --reference-data`: the within-group spread is counted once. Log-mean
//! noise, iid per receiver and gene and rescaled within identity bins,
//! takes the noise only where `V` is 0, the mixtures then having no
//! spread to carry it. The effect is one coefficient on every program gene,
//! so a gene the reference data lacks takes its shares of the same `V`; a
//! reference whose groups show no spread beyond Poisson (`V` = 0) leaves
//! them shares of 1, and says so.

use crate::simulate::reference_data::{
    copula_latent, count_at_quantile, fit_reference_data, mixture_keeping,
    within_type_log_mean_variance, FittedReferenceData, MIN_CELL_GROUPS,
};
use crate::util::common::HashMap;
use data_beans::sim::copula::mixture::{PoissonMixture, Prepared as CountDistribution};
use nalgebra::{DMatrix, DVector};

/// The reference data, fitted, kept for the program genes alone.
pub struct ReferenceProgramGenes {
    /// Each identity bin's cell group.
    pub cell_group_of_bin: Vec<usize>,
    /// Each cell group's name and share of the reference data's cells.
    pub cell_groups: Vec<(String, f64)>,
    pub n_cells: usize,
    /// A hash of the reference data's content (genes, cells, every gene's
    /// mean count).
    pub content_fingerprint: String,
    /// Each kept gene's position here, by the tissue's name for it.
    position_of_gene: HashMap<Box<str>, usize>,
    /// `mean_count[k][j]`, `mixture[k][j]`: kept gene `j`'s mean count and
    /// count distribution, a Poisson mixture, in cell group `k`.
    mean_count: Vec<Vec<f64>>,
    mixture: Vec<Vec<PoissonMixture>>,
    /// Kept gene `j`'s row of the copula, when it is in it, and the copula's
    /// loadings (copula genes × rank) and each copula gene's own standard
    /// deviation.
    copula_row: Vec<Option<usize>>,
    copula_loadings: DMatrix<f32>,
    copula_gene_sd: DVector<f32>,
    /// `V`: the reference cells' log-mean variance within their cell
    /// groups, each group's `ln(1 + cv²)` of its mixture's rates
    /// ([`crate::simulate::reference_data::within_type_log_mean_variance`]),
    /// averaged over the kept genes at their mean counts and over the
    /// receivers, each at its bin's cell group.
    pub log_mean_variance_within: f64,
}

impl ReferenceProgramGenes {
    /// Fit the reference data at `path` (opened as pinto opens data) in the
    /// cell groups `labels` names, else [`MIN_CELL_GROUPS`] k-means groups,
    /// keeping the tissue's program genes `genes` it has, and match each of
    /// the tissue's identity bins, of `receivers_by_bin` receivers each, to a
    /// cell group by `bin_mean_counts` (bins × `genes`, row-major).
    pub fn fit(
        path: &str,
        labels: Option<&str>,
        genes: &[Box<str>],
        bin_mean_counts: &[f64],
        receivers_by_bin: &[usize],
    ) -> anyhow::Result<Self> {
        let n_bins = receivers_by_bin.len();
        let FittedReferenceData {
            fit,
            n_cells,
            content_fingerprint,
            usable_cell_groups: cell_groups_used,
        } = fit_reference_data(path, labels, MIN_CELL_GROUPS)?;
        // the tissue's program genes the reference data has, by exact name:
        // (the tissue's position, the reference data's)
        let reference_gene_by_name: HashMap<&str, usize> = fit
            .gene_names
            .iter()
            .enumerate()
            .map(|(g, n)| (n.as_ref(), g))
            .collect();
        let kept: Vec<(usize, usize)> = genes
            .iter()
            .enumerate()
            .filter_map(|(t, n)| reference_gene_by_name.get(n.as_ref()).map(|&r| (t, r)))
            .collect();
        anyhow::ensure!(
            !kept.is_empty(),
            "--reference-data {path}: none of the {} program genes is among its {} genes, by \
             name",
            genes.len(),
            fit.n_genes
        );
        anyhow::ensure!(
            !cell_groups_used.is_empty(),
            "--reference-data {path}: no cell group to use"
        );
        let mean_count: Vec<Vec<f64>> = cell_groups_used
            .iter()
            .map(|&k| {
                kept.iter()
                    .map(|&(_, r)| fit.groups[k].marginals[r].mean())
                    .collect()
            })
            .collect();
        let mixture: Vec<Vec<PoissonMixture>> = cell_groups_used
            .iter()
            .map(|&k| {
                kept.iter()
                    .map(|&(_, r)| fit.groups[k].marginals[r].clone())
                    .collect()
            })
            .collect();
        let copula_row = kept
            .iter()
            .map(|&(_, r)| fit.hvg_pos[r].map(|h| h as usize))
            .collect();
        let bin_profiles: Vec<Vec<f64>> = (0..n_bins)
            .map(|b| {
                kept.iter()
                    .map(|&(t, _)| bin_mean_counts[b * genes.len() + t].ln_1p())
                    .collect()
            })
            .collect();
        let cell_group_profiles: Vec<Vec<f64>> = mean_count
            .iter()
            .map(|m| m.iter().map(|x| x.ln_1p()).collect())
            .collect();
        if kept.len() < 2 {
            log::warn!(
                "--reference-data {path}: {} program gene(s) to match the identity bins by; \
                 each takes the nearest cell group",
                kept.len()
            );
        }
        let cell_group_of_bin: Vec<usize> = bin_profiles
            .iter()
            .map(|profile| most_correlated_profile(profile, &cell_group_profiles))
            .collect();
        let receiver_share_by_bin = super::calibrate::bin_shares(receivers_by_bin);
        let log_mean_variance_within = within_bins(
            &cell_group_of_bin,
            &receiver_share_by_bin,
            &mean_count,
            &mixture,
        );
        if log_mean_variance_within <= 0.0 {
            log::warn!(
                "--reference-data {path}: its cell groups show no log-mean spread beyond \
                 Poisson over the program genes; effect_pve and the field stay shares of 1"
            );
        }
        let position_of_gene = kept
            .iter()
            .enumerate()
            .map(|(j, &(t, _))| (genes[t].clone(), j))
            .collect();
        Ok(Self {
            cell_group_of_bin,
            cell_groups: cell_groups_used
                .iter()
                .map(|&k| (fit.groups[k].name.clone(), fit.groups[k].share))
                .collect(),
            n_cells,
            content_fingerprint,
            position_of_gene,
            mean_count,
            mixture,
            copula_row,
            copula_loadings: fit.copula.factor,
            copula_gene_sd: fit.copula.ridge_sd,
            log_mean_variance_within,
        })
    }

    /// What a record says of it: its size and a fingerprint of its content
    /// (never its path), its cell groups, each identity bin's, how many
    /// program genes it draws, and the `V` their shares are of.
    pub fn provenance(&self) -> serde_json::Value {
        serde_json::json!({
            "n_cells": self.n_cells,
            "content_fingerprint": self.content_fingerprint,
            "cell_groups": self.cell_groups.iter()
                .map(|(name, share)| serde_json::json!({"cell_group": name, "share": share}))
                .collect::<Vec<_>>(),
            "cell_group_of_bin": self.cell_group_of_bin.iter()
                .map(|&k| &self.cell_groups[k].0)
                .collect::<Vec<_>>(),
            "program_genes_drawn": self.position_of_gene.len(),
            "log_mean_variance_within": self.log_mean_variance_within,
        })
    }

    /// The position here of the tissue gene named `name`, if the reference
    /// data has it.
    pub fn gene_position(&self, name: &str) -> Option<usize> {
        self.position_of_gene.get(name).copied()
    }

    /// Whether kept gene `j` is in the copula.
    pub fn in_copula(&self, j: usize) -> bool {
        self.copula_row[j].is_some()
    }

    /// The copula's rank: how many factors a receiver draws.
    pub fn copula_rank(&self) -> usize {
        self.copula_loadings.ncols()
    }

    /// Gene `j`'s copula latent at a receiver of copula factors `factors`
    /// and own draw `own` ([`copula_latent`]).
    pub fn copula_latent(&self, j: usize, factors: &[f64], own: f64) -> f64 {
        copula_latent(
            &self.copula_loadings,
            &self.copula_gene_sd,
            self.copula_row[j],
            factors,
            own,
        )
    }

    /// [`Self::log_mean_variance_within`] with each bin's cell group at
    /// `bin_shares` rather than its share of the receivers: `composition=off`'s,
    /// whose receivers take their counts' shape from groups drawn at the
    /// competent receivers' shares.
    pub fn log_mean_variance_at(&self, bin_shares: &[f64]) -> f64 {
        within_bins(
            &self.cell_group_of_bin,
            bin_shares,
            &self.mean_count,
            &self.mixture,
        )
    }

    /// Each cell group's count distributions, its mixtures keeping `keep`
    /// of their log-mean spread ([`mixture_keeping`]).
    pub fn count_distributions_keeping(&self, keep: f64) -> CountDistributions {
        CountDistributions(
            self.mixture
                .iter()
                .map(|by_gene| {
                    by_gene
                        .iter()
                        .map(|m| mixture_keeping(m, keep).0.prepare())
                        .collect()
                })
                .collect(),
        )
    }

    /// Gene `j`'s count at quantile `u` in bin `b`'s cell group, of count
    /// distributions `distributions` ([`Self::count_distributions_keeping`]),
    /// its counts scaled to mean `mean`; `poisson(u, mean)` where the group
    /// never shows the gene.
    pub fn count_at_quantile(
        &self,
        distributions: &CountDistributions,
        b: usize,
        j: usize,
        u: f64,
        mean: f64,
        poisson: impl Fn(f64, f64) -> f64,
    ) -> f64 {
        let k = self.cell_group_of_bin[b];
        count_at_quantile(
            &distributions.0[k][j],
            self.mean_count[k][j],
            u,
            mean,
            poisson,
        )
    }
}

/// A run's count distributions of the kept genes, per cell group.
pub struct CountDistributions(Vec<Vec<CountDistribution>>);

/// The log-mean variance within cell groups of `mixture` (per group, per
/// kept gene): each bin's group, at the bin's share of the receivers, its
/// genes weighted by their mean count there, as `pinto sim new` weights
/// its genes by mean count, so barely detected genes of huge cv² do not
/// set it.
fn within_bins(
    cell_group_of_bin: &[usize],
    receiver_share_by_bin: &[f64],
    mean_count: &[Vec<f64>],
    mixture: &[Vec<PoissonMixture>],
) -> f64 {
    cell_group_of_bin
        .iter()
        .zip(receiver_share_by_bin)
        .map(|(&k, &share)| {
            let by_mean: Vec<(usize, f64)> = mean_count[k].iter().copied().enumerate().collect();
            let rate_cv2: Vec<f64> = mixture[k].iter().map(PoissonMixture::rate_cv2).collect();
            share * within_type_log_mean_variance(&[rate_cv2], &[1.0], &by_mean)
        })
        .sum()
}

/// The position of the profile in `candidates` most correlated with
/// `profile` (Pearson; the first on ties); where no correlation is defined
/// (fewer than two genes, or a profile that does not vary), the nearest
/// (Euclidean).
pub fn most_correlated_profile(profile: &[f64], candidates: &[Vec<f64>]) -> usize {
    let correlation = |other: &[f64]| {
        let n = profile.len() as f64;
        let mean_a = profile.iter().sum::<f64>() / n;
        let mean_b = other.iter().sum::<f64>() / n;
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (a, b) in profile.iter().zip(other) {
            ab += (a - mean_a) * (b - mean_b);
            aa += (a - mean_a).powi(2);
            bb += (b - mean_b).powi(2);
        }
        if aa > 0.0 && bb > 0.0 {
            ab / (aa * bb).sqrt()
        } else {
            f64::NEG_INFINITY
        }
    };
    let mut best = (0, f64::NEG_INFINITY);
    for (k, other) in candidates.iter().enumerate() {
        let r = correlation(other);
        if r > best.1 {
            best = (k, r);
        }
    }
    if best.1 > f64::NEG_INFINITY {
        return best.0;
    }
    let distance = |other: &[f64]| -> f64 {
        profile
            .iter()
            .zip(other)
            .map(|(a, b)| (a - b).powi(2))
            .sum()
    };
    let mut nearest = (0, f64::INFINITY);
    for (k, other) in candidates.iter().enumerate() {
        let d = distance(other);
        if d < nearest.1 {
            nearest = (k, d);
        }
    }
    nearest.0
}

#[cfg(test)]
#[path = "../tests/simulate_reference_data.rs"]
mod tests;
