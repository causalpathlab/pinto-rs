//! Counts from expected counts, through a low-rank Gaussian copula.
//!
//! ```text
//! z[g,i] = √ρ f[k(g), i] + √(1 − ρ) ε[g,i]          f, ε ~ N(0, 1)
//! y[g,i] = F⁻¹(Φ(z[g,i]); μ[g,i], dispersion[g])     F negative binomial
//! ```
//!
//! A Gaussian copula joins per-gene marginals (Sklar 1959, "Fonctions de
//! répartition à n dimensions et leurs marges", Publ. Inst. Statist. Univ.
//! Paris 8:229-231), as scDesign3 does for single-cell and spatial data
//! (Song et al. 2023, doi:10.1038/s41587-023-01772-1). Each gene loads on
//! one of `copula_rank` factors at `√ρ`, `ρ = copula_strength`, program
//! genes on their state's factor, so co-expression follows the planted
//! modules; this is the low-rank-plus-ridge form of data-beans-sim's
//! reference copula, with the loadings planted rather than fitted. `f` and
//! `ε` come from keyed streams (`rng.rs`), so a spot gets the same uniform
//! in every scenario and a run with `nuisance_off` is its exact
//! counterfactual.
//!
//! The NB quantile is the exact inverse CDF, legume-numeric's, which no
//! method under test calls.

use super::params::SimParams;
use super::rng::{rng, Stream};
use legume_numeric::continuous_distribution::{
    ContinuousDistributionSymmetricAboutZero, StandardNormalDistribution,
};
use legume_numeric::count_quantile::negative_binomial_exact_quantile;
use rand_distr::{Distribution, StandardNormal};

/// Standard normal CDF.
pub fn phi(z: f64) -> f64 {
    StandardNormalDistribution.cumulative_probability(z)
}

/// Smallest `y` with `P(Y ≤ y) ≥ u` for the negative binomial of mean `μ`
/// and variance `μ + δμ²` (Poisson when `δ = 0`): legume-numeric's exact
/// quantile, `u` held within `[1e-12, 1 − 1e-12]`. A mean it refuses is 0
/// when not a number; a negative binomial it refuses (a dispersion so
/// large its upper quantiles pass `2^53`) draws the Poisson of that mean
/// instead; a Poisson it refuses saturates at `u32::MAX`.
pub fn nb_quantile(u: f64, mu: f64, dispersion: f64) -> u32 {
    let size = if dispersion > 0.0 {
        1.0 / dispersion
    } else {
        f64::INFINITY
    };
    match negative_binomial_exact_quantile(u, mu, size) {
        Ok(y) => u32::try_from(y).unwrap_or(u32::MAX),
        Err(_) if mu.is_nan() || mu <= 0.0 => 0,
        Err(_) if size.is_finite() => nb_quantile(u, mu, 0.0),
        Err(_) => u32::MAX,
    }
}

/// The copula's factors over one section's spots.
pub struct Latent {
    /// `factor[i * rank + k]`
    factor: Vec<f64>,
    rank: usize,
    n: usize,
    load: f64,
    unique: f64,
    seed: u64,
    section: usize,
}

impl Latent {
    pub fn new(p: &SimParams, s: usize, n: usize) -> Self {
        let mut r = rng(p.seed, Stream::Factor, &[s]);
        Self {
            factor: (0..n * p.copula_rank)
                .map(|_| StandardNormal.sample(&mut r))
                .collect(),
            rank: p.copula_rank,
            n,
            load: p.copula_strength.sqrt(),
            unique: (1.0 - p.copula_strength).sqrt(),
            seed: p.seed,
            section: s,
        }
    }

    /// The latent normal of gene `g`, loading on `factor`, over the spots.
    pub fn gene(&self, g: usize, factor: usize) -> Vec<f64> {
        let mut r = rng(self.seed, Stream::Unique, &[self.section, g]);
        (0..self.n)
            .map(|i| {
                let e: f64 = StandardNormal.sample(&mut r);
                self.load * self.factor[i * self.rank + factor] + self.unique * e
            })
            .collect()
    }
}
