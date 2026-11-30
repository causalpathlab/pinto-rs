//! `pinto sim new --reference-data`'s second round of scaling: after every
//! term is drawn, each is rescaled so its variance over the spots, alone, is
//! exactly its share of `V` ([`super::reference_data::LogMeanVariance::total`]),
//! averaged over the reference's [`super::reference_data::pve_genes`] at
//! their weights: `pve_type` and `pve_noise`, and each nuisance term's share
//! while it is on ([`SimParams::nuisance_terms`]). An off term's share does
//! not pass to the others, so a run with `nuisance_off` keeps the type and
//! noise terms of the run with it on, its exact counterfactual. The shares
//! then hold as drawn, not in expectation.
//!
//! One factor per term multiplies its scale until it settles, each term on
//! its own. The donor, section and noise terms add on the log scale, so one round sets them; the
//! type and donor-by-cell-type terms sit inside a spot's mixture of states,
//! nearly but not exactly linear in their scale, and take a few rounds. A
//! term with no variance to scale (nothing it varies across, or switched
//! off) gets scale 0. The noise's part its mixtures carry
//! ([`super::reference_data::ReferenceData::mixture_log_mean_variance`]) is
//! fixed; the log-mean noise is scaled to the rest, 0 when there is none.
//!
//! [`SimParams::nuisance_terms`]: super::params::SimParams::nuisance_terms

use super::expression::Term;
use super::sim::Sim;

/// Rounds of rescaling at most, and the relative change in a scale below
/// which a term has settled.
const MAX_ROUNDS: usize = 50;
const SETTLED: f64 = 1e-10;

impl Sim {
    /// Rescale each term to its share of `V` over the reference's genes; a
    /// simulation without reference data is left as it is.
    pub(super) fn rescale_terms_to_shares(&mut self) {
        let Some(r) = &self.reference_data else {
            return;
        };
        let (genes, weight): (Vec<usize>, Vec<f64>) = r.pve_genes.iter().copied().unzip();
        let target = self
            .target_shares()
            .map(|share| share * self.p.log_rate_var);
        // mixtures tempered to the noise's share (or as near as their zeros
        // allow) leave the log-mean noise nothing
        let tempered = r.mixture_spread_kept < 1.0;
        // a term settled is left alone, so its scale is its own and not the
        // round the others settle in
        let mut settled = [false; 5];
        for _ in 0..MAX_ROUNDS {
            let (alone, _, mixture) = self.term_variances_over(&genes, &weight);
            for (k, (&have, &want)) in alone.iter().zip(&target).enumerate() {
                if settled[k] {
                    continue;
                }
                // the noise's part the mixtures carry, which no scale moves
                let fixed = if k == Term::Noise as usize {
                    mixture
                } else {
                    0.0
                };
                let have = have - fixed;
                let want = if k == Term::Noise as usize && tempered {
                    0.0
                } else {
                    (want - fixed).max(0.0)
                };
                let factor = if have > 0.0 {
                    (want / have).sqrt()
                } else {
                    0.0
                };
                self.scale_term(k, factor);
                settled[k] = have == 0.0 || (factor - 1.0).abs() < SETTLED;
            }
            if settled.iter().all(|&s| s) {
                return;
            }
        }
        log::warn!(
            "sim new --reference-data: the terms' scales did not settle in {MAX_ROUNDS} rounds; \
             the realized PVE may be off its targets"
        );
    }

    /// Each term's share of `V`, in [`Term`] order: `pve_type`, each
    /// nuisance term's while it is on (else 0), and `pve_noise`.
    pub(super) fn target_shares(&self) -> [f64; 5] {
        let p = &self.p;
        let mut share = [p.pve_type, 0.0, 0.0, 0.0, p.pve_noise()];
        for (k, (_, set, off)) in p.nuisance_terms().into_iter().enumerate() {
            if off.is_none() {
                share[k + 1] = set;
            }
        }
        share
    }

    /// Multiply term `k`'s scale ([`Term`] order) by `factor`.
    fn scale_term(&mut self, k: usize, factor: f64) {
        let sc = &mut self.scaling;
        let term = [
            Term::Type,
            Term::Donor,
            Term::Inter,
            Term::Section,
            Term::Noise,
        ][k];
        match term {
            Term::Type => sc.ty.iter_mut().for_each(|t| t.1 *= factor),
            Term::Donor => sc.donor *= factor,
            Term::Inter => sc.inter *= factor,
            Term::Section => sc.section *= factor,
            Term::Noise => sc.noise *= factor,
        }
    }
}
