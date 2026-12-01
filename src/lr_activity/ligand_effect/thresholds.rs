//! One pair across exposure thresholds: each estimand fitted at each, then
//! averaged by its own evidence.

use super::averaging::{abf_average, abf_summary};
use super::curve::curve_taus;
use super::dose::Exposure;
use super::effects::{combine_scopes, effects_on, LevelEffects, ScopeEffects, Sensitivity};
use super::fits::{Reads, Rows, ThresholdFits};
use super::inference::Estimate;
use super::jackknife::{EstimatorJackknife, Replicates, ESTIMATORS};
use super::options::EffectOpts;
use super::response::Response;
use super::timing;
use rayon::prelude::*;
use std::borrow::Cow;

/// One threshold fitted: its `tau`, the effect there, that effect's cluster
/// sums, and the outcome regression's effect there (same weighting and
/// competence), what the thresholds table writes beside.
pub struct ThresholdPoint {
    pub tau: f64,
    pub effect: Estimate,
    pub sums: Vec<f64>,
    pub outcome: Estimate,
}

/// Every estimand of a pair averaged over its exposure thresholds
/// ([`over_thresholds`]).
pub struct ThresholdAverage {
    pub scopes: Vec<ScopeEffects>,
    /// Each threshold fitted, the headline first: its first weighting's
    /// effect at the middle competence threshold, what a curve reads.
    pub points: Vec<ThresholdPoint>,
    /// The main fit's arm weights under the first weighting, one per point of
    /// `points`; empty unless [`super::options::EffectOpts::keep_arm_weights`].
    pub arm_weights: Vec<Vec<f64>>,
    /// The effect of `points` in every scope, not only the pooled one: what
    /// a scope's truth is averaged over thresholds by.
    pub scope_points: Vec<Vec<Estimate>>,
    /// Each scope's tile jackknife of every estimator's average
    /// ([`super::jackknife::EstimatorJackknife`]); empty without
    /// [`Rows::jackknife`].
    pub jackknife: Vec<EstimatorJackknife>,
}

/// One pair as the fits read it: its exposure, its response under each
/// weighting of its program, its competence levels and the options.
#[derive(Clone, Copy)]
pub struct PairFit<'a> {
    pub ex: &'a Exposure,
    pub responses: &'a [Response],
    pub levels: &'a [Vec<bool>],
    pub opts: &'a EffectOpts,
}

/// The thresholds a pair is read at beyond the headline: none without
/// [`super::options::EffectOpts::curve`], else [`super::curve::curve_taus`] on
/// the rows competent at some level.
pub fn thresholds(ex: &Exposure, levels: &[Vec<bool>], opts: &EffectOpts) -> Vec<(f64, f64)> {
    if !opts.curve {
        return Vec::new();
    }
    let eligible: Vec<bool> = (0..ex.dose.len())
        .map(|i| levels.iter().any(|c| c[i]))
        .collect();
    curve_taus(&ex.dose, ex.tau, &eligible, opts.min_arm)
}

/// Every estimand of a pair over the headline threshold and `taus`: the fits at
/// each, the estimands combined over competence thresholds and program
/// weightings by Rubin's rules, then averaged over the exposure thresholds by
/// their posterior weights, estimand by estimand
/// ([`super::averaging::abf_average`]), so the control is averaged by its own
/// evidence and not by the program's.
///
/// A fixed [`super::options::EffectOpts::threshold`] is not averaged: its
/// estimate is the headline, and `taus` only the curve. A headline threshold
/// with no estimate ends the pair: the other thresholds are not fitted. `sens`
/// runs at the headline threshold alone.
pub fn over_thresholds(
    rows: Rows<'_>,
    fit: &PairFit<'_>,
    taus: &[(f64, f64)],
    sens: Sensitivity,
) -> anyhow::Result<ThresholdAverage> {
    let PairFit {
        ex,
        responses,
        levels,
        opts,
    } = *fit;
    let mid = levels.len() / 2;
    let read = read_grid(rows, ex, taus, levels, opts);
    let grid: Vec<f64> = read.iter().map(|x| x.tau).collect();
    let mut at_tau: Vec<Vec<ScopeEffects>> = Vec::with_capacity(grid.len());
    let mut reps_at_tau: Vec<Vec<Replicates>> = Vec::with_capacity(grid.len());
    let mut points = Vec::with_capacity(grid.len());
    let mut arm_weights = Vec::new();
    let mut scope_points = Vec::with_capacity(grid.len());
    for (g, exposure) in read.iter().enumerate() {
        let (clock, tau) = (std::time::Instant::now(), exposure.tau);
        let sens = if g == 0 { sens } else { Sensitivity::NONE };
        let fits = timing::time(timing::MAIN, || {
            ThresholdFits::new(rows, exposure, levels, opts)
        })?
        .with_steps(rows, sens.steps, opts)?;
        if g == 0 && !fits.runs_competent() {
            timing::all_skipped();
        }
        let per_response: Vec<_> = responses
            .par_iter()
            .map(|r| effects_on(rows, &fits, r, sens, opts))
            .collect::<anyhow::Result<_>>()?;
        let mut per_weighting = Vec::with_capacity(responses.len());
        let mut reps_per_weighting = Vec::with_capacity(responses.len());
        for (w, per_c) in per_response.into_iter().enumerate() {
            if w == 0 {
                let head = &per_c.levels[mid];
                points.push(ThresholdPoint {
                    tau,
                    effect: head.scopes[0].competent,
                    sums: head.pooled_sums.clone(),
                    outcome: head.scopes[0].outcome,
                });
                scope_points.push(head.scopes.iter().map(|s| s.competent).collect());
                if opts.keep_arm_weights {
                    arm_weights.push(per_c.arm_weight);
                }
            }
            let (scopes, reps) = combine_levels(per_c.levels, mid);
            per_weighting.push(scopes);
            reps_per_weighting.push(reps);
        }
        reps_at_tau.push(combine_replicates(&per_weighting, &reps_per_weighting));
        at_tau.push(combine_scopes(&per_weighting));
        if g > 0 {
            timing::add(timing::THRESHOLDS, clock);
        }
    }
    let averaged = if opts.threshold.is_some() {
        1
    } else {
        at_tau.len()
    };
    let scopes = average_scopes(&at_tau[..averaged], &grid, opts.abf_prior_scale);
    let jackknife = jackknife_scopes(
        &at_tau[..averaged],
        &reps_at_tau[..averaged],
        opts.abf_prior_scale,
    );
    Ok(ThresholdAverage {
        scopes,
        points,
        arm_weights,
        scope_points,
        jackknife,
    })
}

/// The exposures a pair is read at: the headline `ex` first, then each curve
/// threshold of `taus` ([`threshold_grid`]), the latter only when the
/// headline has an estimate: without one there is nothing to average or to
/// put a curve on. What [`over_thresholds`] reads, and what a ligand's
/// propensities are fitted for beforehand ([`super::ligand_propensities`]).
pub(super) fn read_grid<'e>(
    rows: Rows<'_>,
    ex: &'e Exposure,
    taus: &[(f64, f64)],
    levels: &[Vec<bool>],
    opts: &EffectOpts,
) -> Vec<Cow<'e, Exposure>> {
    let mut read = vec![Cow::Borrowed(ex)];
    if Reads::of(rows, ex, levels, opts).competent {
        let grid = threshold_grid(ex, taus);
        read.extend(grid[1..].iter().map(|&tau| Cow::Owned(ex.at(tau))));
    }
    read
}

/// The thresholds to fit: the headline first; a curve threshold equal to it is
/// read off its fits.
fn threshold_grid(ex: &Exposure, taus: &[(f64, f64)]) -> Vec<f64> {
    let mut grid: Vec<f64> = vec![ex.tau];
    grid.extend(taus.iter().map(|t| t.0).filter(|&t| t != ex.tau));
    grid
}

/// One weighting's estimands combined over the competence thresholds, with the
/// counts of the level `mid`, the one that decides whether a pair is estimable,
/// and their jackknife replicates combined alike.
fn combine_levels(levels: Vec<LevelEffects>, mid: usize) -> (Vec<ScopeEffects>, Vec<Replicates>) {
    let (scopes, reps): (Vec<Vec<ScopeEffects>>, Vec<Vec<Replicates>>) =
        levels.into_iter().map(|l| (l.scopes, l.replicates)).unzip();
    let mut combined = combine_scopes(&scopes);
    for (c, m) in combined.iter_mut().zip(&scopes[mid]) {
        c.competent.n = m.competent.n;
        c.competent.n_treated = m.competent.n_treated;
    }
    (combined, combine_replicates(&scopes, &reps))
}

/// Each scope's replicates of analyses `per` (estimates `scopes`) combined
/// as Rubin's rules combine their estimates ([`Replicates::combine`]); none
/// when an analysis has none.
fn combine_replicates(scopes: &[Vec<ScopeEffects>], per: &[Vec<Replicates>]) -> Vec<Replicates> {
    let Some(first) = scopes.first() else {
        return Vec::new();
    };
    if per.iter().any(|r| r.len() != first.len()) {
        return Vec::new();
    }
    (0..first.len())
        .map(|s| {
            let parts: Vec<(ScopeEffects, Replicates)> = scopes
                .iter()
                .zip(per)
                .map(|(e, r)| (e[s], r[s].clone()))
                .collect();
            Replicates::combine(&parts)
        })
        .collect()
}

/// Each scope's tile jackknife of every estimator's average over the
/// thresholds `at_tau` ([`EstimatorJackknife::of_average`]) from their
/// replicates `reps`; none without replicates.
fn jackknife_scopes(
    at_tau: &[Vec<ScopeEffects>],
    reps: &[Vec<Replicates>],
    prior_scale: f64,
) -> Vec<EstimatorJackknife> {
    if reps.iter().any(|r| r.len() != at_tau[0].len()) {
        return Vec::new();
    }
    (0..at_tau[0].len())
        .map(|s| {
            let se_df = std::array::from_fn(|j| {
                let parts: Vec<Estimate> = at_tau.iter().map(|a| ESTIMATORS[j](&a[s])).collect();
                let r: Vec<&[f64]> = reps.iter().map(|r| r[s].0[j].as_slice()).collect();
                EstimatorJackknife::of_average(&parts, &r, prior_scale)
            });
            EstimatorJackknife {
                se_df,
                replicates: reps[0][s].0[0].len(),
            }
        })
        .collect()
}

/// Each scope's estimands averaged over the thresholds `at_tau` by their own
/// evidence; the near-determined share is the headline threshold's, and `grid`
/// names the thresholds in the evidence summary.
fn average_scopes(
    at_tau: &[Vec<ScopeEffects>],
    grid: &[f64],
    prior_scale: f64,
) -> Vec<ScopeEffects> {
    (0..at_tau[0].len())
        .map(|s| {
            let parts: Vec<ScopeEffects> = at_tau.iter().map(|a| a[s]).collect();
            let competent: Vec<Estimate> = parts.iter().map(|p| p.competent).collect();
            ScopeEffects {
                near_determined: parts[0].near_determined,
                abf: abf_summary(&competent, grid, prior_scale),
                ..ScopeEffects::zip_with(&parts, |p| abf_average(p, prior_scale))
            }
        })
        .collect()
}

/// `b`'s weights on `a`'s genes (0 where `b` leaves a gene out), when
/// `b`'s genes are a subsequence of `a`'s; `None` otherwise.
pub(super) fn aligned(a: &[(f64, &[(u32, f32)])], b: &[(f64, &[(u32, f32)])]) -> Option<Vec<f64>> {
    let mut j = 0;
    let w = a
        .iter()
        .map(|(_, nz)| match b.get(j) {
            Some(&(w, g)) if std::ptr::eq(g, *nz) => {
                j += 1;
                w
            }
            _ => 0.0,
        })
        .collect();
    (j == b.len()).then_some(w)
}
