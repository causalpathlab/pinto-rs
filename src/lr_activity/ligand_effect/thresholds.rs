//! One pair across exposure thresholds: each estimand fitted at each, then
//! averaged by its own evidence.

use super::averaging::{abf_average, abf_summary};
use super::curve::curve_taus;
use super::dose::{choose_threshold, receiver_doses, Exposure};
use super::effects::{combine_scopes, effects_on, LevelEffects, ScopeEffects, Sensitivity};
use super::fits::{Reads, Rows, ThresholdFits};
use super::inference::Estimate;
use super::jackknife::{slot, EstimatorJackknife, Replicates, ESTIMATORS};
use super::options::EffectOpts;
use super::response::Response;
use super::timing;
use rayon::prelude::*;
use std::borrow::Cow;

/// One threshold fitted, as one analysis: the first program weighting at
/// the middle competence threshold. Its `tau`, the doubly robust effect
/// there with its cluster-robust SE, that effect's cluster sums, and the
/// outcome regression's effect there (same weighting and competence, its SE
/// and df its delete-one-tile jackknife's), what the thresholds table
/// writes beside. Not combined over competence thresholds or weightings,
/// not averaged over thresholds and the effect not jackknifed, as the main
/// table's `effect_dr` is.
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
    /// Each threshold fitted, the pair's own first: its first weighting's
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

/// The receivers a pair's arms are counted on, per row: the rows of the
/// pooled scope (`rows.scope_rows[0]`, a stratum's own receivers under a
/// link community or cell-type stratum) competent at the middle competence
/// threshold (`levels[levels.len() / 2]`), the rows [`Reads::of`] guards.
/// The pair's own threshold, the curve's thresholds and the curve's
/// `quantile` are all read on them.
pub(super) fn arm_receivers(rows: Rows<'_>, levels: &[Vec<bool>]) -> Vec<bool> {
    let Some(middle) = levels.get(levels.len() / 2) else {
        return Vec::new();
    };
    let mut arm = vec![false; middle.len()];
    for &i in &rows.scope_rows[0] {
        arm[i as usize] = middle[i as usize];
    }
    arm
}

/// The pair's own exposure: the ligand's exposure `ex` read at the
/// threshold [`choose_threshold`] picks over the doses of the pair's
/// [`arm_receivers`], so the rule and the arm guard ([`Reads::of`]) count
/// the same receivers: where the rule picks τ = 0 the guard passes it.
/// `ex` itself when its threshold is that one.
pub fn pair_exposure<'e>(
    rows: Rows<'_>,
    ex: &'e Exposure,
    levels: &[Vec<bool>],
    opts: &EffectOpts,
) -> Cow<'e, Exposure> {
    let arm = arm_receivers(rows, levels);
    let tau = choose_threshold(&receiver_doses(&ex.dose, Some(&arm)), opts);
    if tau.to_bits() == ex.tau.to_bits() {
        Cow::Borrowed(ex)
    } else {
        Cow::Owned(ex.at(tau))
    }
}

/// The thresholds a pair is read at beyond its own: none without
/// [`super::options::EffectOpts::curve`], else [`super::curve::curve_taus`]
/// on the pair's [`arm_receivers`], `ex` being its own exposure
/// ([`pair_exposure`]).
pub fn thresholds(
    rows: Rows<'_>,
    ex: &Exposure,
    levels: &[Vec<bool>],
    opts: &EffectOpts,
) -> Vec<(f64, f64)> {
    if !opts.curve {
        return Vec::new();
    }
    let arm = arm_receivers(rows, levels);
    curve_taus(
        &ex.dose,
        ex.tau,
        &arm,
        opts.min_arm,
        opts.curve_quantiles.as_slice(),
    )
}

/// Every estimand of a pair over its own threshold and `taus`: the fits at
/// each, the estimands combined over competence thresholds and program
/// weightings by Rubin's rules, then averaged over the exposure thresholds by
/// their posterior weights, estimand by estimand
/// ([`super::averaging::abf_average`]), so the control is averaged by its own
/// evidence and not by the program's.
///
/// The pair's own exposure is `fit.ex` ([`pair_exposure`]), and
/// `taus` its curve thresholds ([`thresholds`]). A fixed
/// [`super::options::EffectOpts::threshold`] is not averaged: its
/// estimate is at its own threshold, and `taus` only the curve. An own threshold
/// with no estimate ends the pair: the other thresholds are not fitted. The
/// threshold rule counts the receivers the arm guard counts, so its
/// rejection is never one of counting other receivers. `sens`
/// runs at the pair's own threshold alone.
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

/// The exposures a pair is read at: its own `ex` first, then each curve
/// threshold of `taus` ([`threshold_grid`]), the latter only when the
/// own has an estimate: without one there is nothing to average or to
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

/// The thresholds to fit: the pair's own first; a curve threshold equal to it is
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
                let parts: Vec<Estimate> = at_tau.iter().map(|a| ESTIMATORS[j].1(&a[s])).collect();
                let r: Vec<(&[f64], &[bool])> = reps
                    .iter()
                    .map(|r| (r[s].values[j].as_slice(), r[s].carrying[j].as_slice()))
                    .collect();
                EstimatorJackknife::of_average(&parts, &r, prior_scale)
            });
            // the tiles deleted: the scope's, which every estimator of its
            // own rows shares (the contrast with the rest deletes the
            // tissue's), at any threshold where some estimator has them
            let replicates = (reps.iter())
                .flat_map(|r| r[s].values[slot::COMPETENT_EFFECT].iter().map(Vec::len))
                .max()
                .unwrap_or(0);
            EstimatorJackknife { se_df, replicates }
        })
        .collect()
}

/// Each scope's estimands averaged over the thresholds `at_tau` by their own
/// evidence; `grid` names the thresholds in the evidence summary.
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
