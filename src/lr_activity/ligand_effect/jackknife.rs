//! Delete-one-tile jackknife of a scope's estimates.
//!
//! The clustered variance of [`super::overlap::subset_estimate`] is that of
//! the influence function, with the cross-fitted nuisances (propensity and
//! outcome models) taken as known. On a scope inside a few tiles, a region
//! of one donor say, those models' own error is not small, and it is shared
//! by every receiver of a held-out fold: on `pinto sim new`
//! donor-confounded-donor-only-cell-type a region's null z had an SD near
//! 1.4. Deleting each tile in turn counts that error (Efron & Stein 1981,
//! Ann Stat 9:586; a delete-one-cluster jackknife, as in MacKinnon, Nielsen
//! & Webb 2023, J Econometrics 232:272).
//!
//! Every line's estimators read the [`EstimatorJackknife`]: one pass of the
//! full fits, each tile left out of the averages, the propensity's
//! coefficients moved by its infinitesimal jackknife and the outcome
//! ridge's by its exact leave-tile-out solve, so "no refit" means no full
//! refit, not fits taken as known. A region row's effect and contrasts
//! take its SE as a floor under their clustered SE, never narrowing it
//! ([`EstimatorJackknife::apply`]). On that scenario's one-donor region an
//! earlier region-only pass, the fits held without the propensity's and
//! the outcome ridge's coefficient moves, cut the nulls rejected from
//! 10.5% to 7.6% at a small loss of power (0.84 to 0.79); the floor that
//! replaced it, which adds those moves, has not been simulated yet.
//!
//! `--region-jackknife refit` adds, on region rows, the jackknife that
//! refits every nuisance model without each tile of the region's sections
//! ([`region_refit_jackknife`]): the clustered SE times its ratio is a
//! third candidate for the largest ([`EstimatorJackknife::apply`]).
//! It is conservative on regions in few tiles (0% of nulls rejected there,
//! power 0.13 at effect PVE 0.02), at one refit per tile. Each replicate is
//! the pair at its own threshold, without the sensitivity fits; its
//! fits are exact, but cheap: the outcome ridge is solved on the full Grams
//! less the tile's ([`super::crossfit::Design::leaving_out`]), and each
//! fold's logistic propensity is fitted afresh on the rows kept, as every
//! propensity is ([`super::batched_propensity`]). Replicates are
//! independent and run in parallel.

use super::averaging::{abf_average, abf_weights};
use super::effects::{complement, ScopeEffects, Sensitivity};
use super::fits::Rows;
use super::inference::{jackknife_sd, Estimate};
pub use super::thresholds::PairFit;
use super::thresholds::{over_thresholds, ThresholdAverage};
use super::timing;
use super::tissue::Tissue;
use crate::lr_activity::args::RegionJackknife;
use crate::util::common::*;

/// What the tile jackknife did to one table line's SEs.
///
/// `competent` and `versus_rest` are the reported SE of `effect_dr` and of
/// `effect_dr_vs_rest` over their SE before any tile jackknife (Rubin's
/// rules over the competence and weighting choices and the threshold
/// mixture, every fit taken as known): above 1 where the jackknife widened
/// it, below where it narrowed it. On every line alike; NaN where either SE
/// is not finite, or where the jackknife did not run.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Jackknife {
    pub competent: f64,
    pub versus_rest: f64,
    /// Tiles deleted, one replicate each: those of the sections the line's
    /// stratum lies in ([`scope_tiles`]).
    pub replicates: usize,
    /// Per estimator of [`ESTIMATORS`]: it had an SE, but its jackknife had
    /// none (deleting some tile left it undefined), so its SE is reported
    /// NaN rather than one that leaves the nuisance fits' error out; on a
    /// region line under `--region-jackknife refit`, the refitting
    /// jackknife's too ([`RefitJackknife`]).
    #[serde(default)]
    pub without_se: [bool; 6],
}

impl Jackknife {
    pub const NONE: Self = Self {
        competent: f64::NAN,
        versus_rest: f64::NAN,
        replicates: 0,
        without_se: [false; 6],
    };
}

/// The refitting jackknife's SE over the clustered SE at the pair's own
/// threshold, for the competent effect, its contrast with the incompetent
/// receivers and its contrast with the rest; NaN where it could not be
/// computed (no estimate at that threshold, fewer than two tiles, or a
/// replicate without one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefitJackknife {
    pub competent: f64,
    pub contrast: f64,
    pub versus_rest: f64,
    /// Tiles deleted, one refit each.
    pub replicates: usize,
}

impl RefitJackknife {
    /// No ratio computed.
    pub const NONE: Self = Self {
        competent: f64::NAN,
        contrast: f64::NAN,
        versus_rest: f64::NAN,
        replicates: 0,
    };

    /// The ratio of estimator `j` of [`ESTIMATORS`] (one of
    /// [`slot::FLOORED_ON_REGIONS`]).
    fn ratio(&self, j: usize) -> f64 {
        match j {
            slot::DR => self.competent,
            slot::CONTRAST => self.contrast,
            slot::VS_REST => self.versus_rest,
            _ => f64::NAN,
        }
    }
}

/// How a table line's estimators take their jackknife
/// ([`EstimatorJackknife::apply`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineJackknife {
    /// Every estimator takes the jackknife's SE, up or down.
    Replace,
    /// A region line: the effect and its two contrasts
    /// ([`slot::FLOORED_ON_REGIONS`]) keep their clustered SE where it is
    /// larger.
    RegionFloor,
    /// A region line under `--region-jackknife refit`: as
    /// [`LineJackknife::RegionFloor`], the clustered SE times the refitting
    /// jackknife's ratio a third candidate; an estimator whose ratio it
    /// could not give has no SE.
    RegionRefit(RefitJackknife),
}

/// How each scope of `rows` takes its jackknife: `region(k)` says whether
/// scope `k` is a region line, which `--region-jackknife refit` refits
/// ([`region_refit_jackknife`]).
fn line_jackknives(
    rows: Rows<'_>,
    tissue: &Tissue,
    fit: &PairFit<'_>,
    region: impl Fn(usize) -> bool,
) -> anyhow::Result<Vec<LineJackknife>> {
    (0..rows.scope_rows.len())
        .map(|k| {
            if !region(k) {
                return Ok(LineJackknife::Replace);
            }
            if fit.opts.region_jackknife != RegionJackknife::Refit {
                return Ok(LineJackknife::RegionFloor);
            }
            timing::time(timing::JACKKNIFE, || {
                region_refit_jackknife(rows, tissue, &rows.scope_rows[k], fit)
            })
            .map(LineJackknife::RegionRefit)
        })
        .collect()
}

/// A pair's estimands over its own threshold and `taus` on `rows`
/// ([`over_thresholds`], with the sensitivity fits `sens`), every scope's
/// estimators read on the tile jackknife ([`EstimatorJackknife::apply`]),
/// `region(k)` saying which scopes are region lines; with each scope's
/// record of it. What `lra` writes and its simulation reads alike.
pub fn over_thresholds_jackknifed(
    rows: Rows<'_>,
    tissue: &Tissue,
    fit: &PairFit<'_>,
    (taus, sens): (&[(f64, f64)], Sensitivity),
    region: impl Fn(usize) -> bool,
) -> anyhow::Result<(ThresholdAverage, Vec<Jackknife>)> {
    let tiles = scope_tiles(tissue, rows);
    let jack_rows = Rows {
        jackknife: Some(&tiles),
        ..rows
    };
    let mut avg = over_thresholds(jack_rows, fit, taus, sens)?;
    let lines = line_jackknives(rows, tissue, fit, region)?;
    let mut records = vec![Jackknife::NONE; avg.scopes.len()];
    for (k, (e, j)) in avg.scopes.iter_mut().zip(&avg.jackknife).enumerate() {
        records[k] = j.apply(e, lines[k]);
    }
    Ok((avg, records))
}

/// The delete-one-tile jackknife that refits the nuisance models without
/// each tile (`--region-jackknife refit`), of the region with rows `inside`
/// (ascending), on the tissue `rows` reads.
///
/// The tiles deleted are those of the sections the region lies in
/// ([`tiles_of`]): tiles of other sections reach the region's estimate only
/// through the shared slopes of the nuisance models, a small part. So the
/// contrast with the rest is refitted over those tiles alone, while its
/// clustered SE, the ratio's denominator, counts every tile of the tissue:
/// its ratio is an underestimate where the rest lies mostly in other
/// sections, and widens it less. The [`EstimatorJackknife`] floor beneath
/// it deletes every tile of the tissue for that contrast.
pub fn region_refit_jackknife(
    rows: Rows<'_>,
    tissue: &Tissue,
    inside: &[u32],
    fit: &PairFit<'_>,
) -> anyhow::Result<RefitJackknife> {
    let pooled = &rows.scope_rows[0];
    let at_own_threshold = |r: Rows<'_>| over_thresholds(r, fit, &[], Sensitivity::NONE);
    let tiles = tiles_of(tissue, rows, inside);
    if tiles.len() < 2 {
        return Ok(RefitJackknife::NONE);
    }
    let sr = vec![pooled.clone(), inside.to_vec()];
    let full_fit = at_own_threshold(Rows {
        steps: &[],
        scope_rows: &sr,
        share: None,
        jackknife: None,
        ..rows
    })?;
    let full = full_fit.scopes[1];
    if !full.competent.theta.is_finite() {
        return Ok(RefitJackknife::NONE);
    }
    let reps: Vec<[f64; 3]> = tiles
        .par_iter()
        .map(|out| {
            let sr = vec![complement(pooled, out), complement(inside, out)];
            let out: Vec<usize> = out.iter().map(|&i| i as usize).collect();
            let cf = rows.cf.leaving_out(&out);
            let design = rows.design.leaving_out(rows.cf, &out);
            let r = Rows {
                design: &design,
                steps: &[],
                cf: &cf,
                scope_rows: &sr,
                share: None,
                jackknife: None,
                type_modifiers: rows.type_modifiers,
            };
            at_own_threshold(r).map(|a| {
                let e = a.scopes[1];
                [e.competent.theta, e.effect.theta, e.versus_rest.theta]
            })
        })
        .collect::<anyhow::Result<_>>()?;
    // Every tile moves the refitted nuisances, so every one counts.
    let column = |k: usize| -> Vec<f64> { reps.iter().map(|r| r[k]).collect() };
    Ok(RefitJackknife {
        competent: jackknife_se(&column(0)) / full.competent.se,
        contrast: jackknife_se(&column(1)) / full.effect.se,
        versus_rest: jackknife_se(&column(2)) / full.versus_rest.se,
        replicates: tiles.len(),
    })
}

/// The rows of each tile of the sections `inside` lies in, ascending, one
/// list per tile.
fn tiles_of(tissue: &Tissue, rows: Rows<'_>, inside: &[u32]) -> Vec<Vec<u32>> {
    let sections: HashSet<u32> = inside.iter().map(|&i| tissue.section[i as usize]).collect();
    let mut by_tile: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
    for &i in &rows.scope_rows[0] {
        if sections.contains(&tissue.section[i as usize]) {
            by_tile
                .entry(rows.cf.cluster[i as usize])
                .or_default()
                .push(i);
        }
    }
    by_tile.into_values().collect()
}

/// The estimates the tile jackknife gives an SE, each with its table
/// column, in the order of [`Replicates`] ([`slot`]): the doubly robust
/// competent effect, overlap weights alone, the outcome regression, the
/// unadjusted difference, and the doubly robust effect's contrasts, with
/// the incompetent receivers and with the rest of the tissue.
pub const ESTIMATORS: [(&str, EstimateOf); 6] = [
    ("effect_dr", |e| e.competent),
    ("effect_ipw", |e| e.ipw),
    ("effect_outcome", |e| e.outcome),
    ("effect_unadj", |e| e.unadj),
    ("effect_dr_contrast", |e| e.effect),
    ("effect_dr_vs_rest", |e| e.versus_rest),
];

/// How an estimator is read off a scope's estimands.
pub type EstimateOf = fn(&ScopeEffects) -> Estimate;

/// Each estimator's place in [`ESTIMATORS`], [`Replicates`] and
/// [`Jackknife::without_se`].
pub mod slot {
    pub const DR: usize = 0;
    pub const IPW: usize = 1;
    pub const OUTCOME: usize = 2;
    pub const UNADJ: usize = 3;
    pub const CONTRAST: usize = 4;
    pub const VS_REST: usize = 5;
    /// The competent effect's estimators, read on the line's own rows; the
    /// contrasts after them read other receivers too.
    pub const COMPETENT_EFFECT: std::ops::Range<usize> = DR..CONTRAST;
    /// Those a region line floors at their clustered SE (and refits): the
    /// doubly robust effect and its two contrasts.
    pub const FLOORED_ON_REGIONS: [usize; 3] = [DR, CONTRAST, VS_REST];
}

/// Each estimator's ([`ESTIMATORS`]) delete-one-tile replicates of one
/// scope, one per tile of the scope's sections ([`scope_tiles`]; the
/// contrast with the rest, one per tile of the tissue), as one analysis (a
/// threshold, a competence level, a weighting) or their combination reads
/// them; empty when not computed.
#[derive(Clone, Debug, Default)]
pub struct Replicates {
    /// Per estimator, per tile: the estimate with the tile deleted.
    pub values: [Vec<f64>; 6],
    /// Per estimator, per tile: whether the tile holds rows the estimate is
    /// made of (its scope's competent receivers; for a contrast, either
    /// side's). The other tiles move it only through the nuisance fits and
    /// are no clusters of it ([`super::inference::jackknife_sd`]).
    pub carrying: [Vec<bool>; 6],
}

impl Replicates {
    /// Rubin's mean over `parts`' analyses, replicate by replicate: each
    /// estimator's replicates averaged over the analyses whose estimate
    /// enters its mean ([`super::inference::usable`]), as its estimate is;
    /// a tile carries the mean where it carries any of them.
    pub fn combine(parts: &[(ScopeEffects, Replicates)]) -> Self {
        let mut out = Self::default();
        for j in 0..ESTIMATORS.len() {
            let ok: Vec<&Replicates> = parts
                .iter()
                .filter(|(e, _)| super::inference::usable(&ESTIMATORS[j].1(e)))
                .map(|(_, r)| r)
                .collect();
            let g = ok.iter().map(|r| r.values[j].len()).max().unwrap_or(0);
            let aligned = |r: &&Replicates| r.values[j].len() == g && r.carrying[j].len() == g;
            if ok.is_empty() || !ok.iter().all(aligned) {
                continue;
            }
            out.values[j] = (0..g)
                .map(|c| ok.iter().map(|r| r.values[j][c]).sum::<f64>() / ok.len() as f64)
                .collect();
            out.carrying[j] = (0..g)
                .map(|c| ok.iter().any(|r| r.carrying[j][c]))
                .collect();
        }
        out
    }
}

/// The tiles each scope's replicates delete: those of the sections the
/// scope lies in, ascending. Tiles of other sections reach a scope's
/// estimate only through the nuisance fits' shared coefficients (the
/// propensity's and the outcome ridge's), a small part their deletion would
/// add and that is left out. The pooled scope's list (the first) is every
/// tile of the tissue, which the contrast with the rest deletes.
pub fn scope_tiles(tissue: &Tissue, rows: Rows<'_>) -> Vec<Vec<u32>> {
    rows.scope_rows
        .iter()
        .map(|inside| {
            let sections: HashSet<u32> =
                inside.iter().map(|&i| tissue.section[i as usize]).collect();
            let tiles: std::collections::BTreeSet<u32> = rows.scope_rows[0]
                .iter()
                .filter(|&&i| sections.contains(&tissue.section[i as usize]))
                .map(|&i| rows.cf.cluster[i as usize])
                .collect();
            tiles.into_iter().collect()
        })
        .collect()
}

/// Each estimator's delete-one-tile jackknife SE and degrees of freedom, of
/// the whole estimate as reported: averaged over exposure thresholds; NaN
/// where it was not computed.
///
/// The jackknife holds the nuisance fits of the full data and leaves each
/// tile out of the averages ([`Replicates`], read from per-tile sums in the
/// one pass of the fits). A replicate is the scope less one tile carried
/// through everything the estimate is made of
/// ([`super::thresholds::over_thresholds`]): each exposure threshold's
/// estimate, Rubin's mean over the competence and programme-weighting
/// choices, and the threshold average, its approximate-Bayes-factor weights
/// recomputed from the replicate's estimates and the full data's SEs.
///
/// With `θ̂` the full estimate and `d_g = θ̂₍₋g₎ − θ̂` each tile's shift,
/// `SE² = (C − 1)/C Σ_{g carrying} d_g² + Σ_{g elsewhere} d_g²` and the t
/// reference's df is `C_eff − 1` over the carrying tiles
/// ([`super::inference::jackknife_sd`]), as the clustered SE has it
/// ([`super::inference::tile_deletion_sd`]): `C` counts the tiles holding
/// the scope's rows (a contrast's, either side's), not every tile of its
/// sections, so the scale and the df follow the data, not how many empty
/// tiles its sections hold. A tile holding none of its rows adds its
/// nuisance moves alone. The tiles deleted are those of the sections the
/// scope lies in ([`scope_tiles`]); the contrast with the rest deletes
/// every tile of the tissue, the rest's too.
///
/// This SE is the jackknife's alone: neither Rubin's between-choice term
/// nor the threshold mixture's spread is added to it. Every replicate
/// recomputes every choice and every threshold and its weight, so the
/// jackknife is the sampling SE of the averaged estimate as reported; those
/// terms describe disagreement between choices on the same data, which is
/// not sampling error and would count part of it twice.
///
/// Holding the fits fixed leaves out the error of the outcome model's
/// coefficients, which is the outcome regression's sampling error, so its
/// replicates move them by the tile's exact leave-out ridge solve
/// ([`super::overlap::OutcomeInfluence`]); the same replicates give it its
/// SE at each threshold ([`Replicates`]), which weighs its thresholds. The
/// propensity's coefficients move too, by its infinitesimal jackknife
/// ([`super::propensity_influence`]), in the augmented, overlap-weight and
/// outcome replicates and the contrasts: the overlap-weighted estimand is
/// not orthogonal in the propensity where the effect varies. The augmented
/// estimate is first-order insensitive to the outcome model, and the
/// unadjusted difference has no fit to move: its replicates are read
/// whether or not the fits ran.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EstimatorJackknife {
    /// `(se, df)` of each of [`ESTIMATORS`].
    pub se_df: [(f64, f64); 6],
    /// Tiles deleted, one replicate each.
    pub replicates: usize,
}

impl EstimatorJackknife {
    /// The jackknife of the average over thresholds `parts` (each
    /// threshold's estimate of one estimator, the ones averaged) from each
    /// threshold's replicates `reps` of it and the tiles carrying them.
    ///
    /// Every replicate averages the thresholds the full estimate gives weight
    /// to ([`abf_weights`]), so the two stay on the same set: a replicate
    /// missing at one of them (deleting the tile left that threshold's
    /// estimate undefined) is no estimate, and the jackknife is NaN rather
    /// than one replicate averaging fewer thresholds, a jump made by the
    /// reweighting and not by sampling.
    pub fn of_average(
        parts: &[Estimate],
        reps: &[(&[f64], &[bool])],
        prior_scale: f64,
    ) -> (f64, f64) {
        let nan = (f64::NAN, f64::NAN);
        if reps.len() != parts.len() {
            return nan;
        }
        let weighted: Vec<usize> = abf_weights(parts, prior_scale)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        // only the weighted thresholds' replicates are read: one without an
        // estimate at any choice has none, and stays out as its estimate does
        let Some(g) = weighted.first().map(|&k| reps[k].0.len()) else {
            return nan;
        };
        if g < 2
            || weighted
                .iter()
                .any(|&k| reps[k].0.len() != g || reps[k].1.len() != g)
        {
            return nan;
        }
        let full = abf_average(parts, prior_scale).theta;
        // a threshold outside the full average stays outside each
        // replicate's, whatever its replicate reads
        let mut at: Vec<Estimate> = parts
            .iter()
            .map(|e| Estimate {
                theta: f64::NAN,
                ..*e
            })
            .collect();
        let averaged: Option<Vec<f64>> = (0..g)
            .map(|c| {
                for &k in &weighted {
                    at[k].theta = reps[k].0[c];
                }
                (weighted.iter().all(|&k| at[k].theta.is_finite()))
                    .then(|| abf_average(&at, prior_scale).theta)
            })
            .collect();
        let Some(averaged) = averaged else {
            return nan;
        };
        let carrying: Vec<bool> = (0..g)
            .map(|c| weighted.iter().any(|&k| reps[k].1[c]))
            .collect();
        jackknife_sd(&averaged, full, &carrying)
    }

    /// `e` with each estimator's SE and df its jackknife's, and the record of
    /// what changed. Where an estimate had an SE but its jackknife has none
    /// (deleting some tile left it undefined), its SE and df are NaN: the
    /// SE it had leaves the nuisance fits' error out, and is not reported
    /// in place of one that counts it.
    ///
    /// How each estimator takes it is the line's ([`LineJackknife`]). On
    /// a region line the effect and its two contrasts take the largest of
    /// their clustered SE, this jackknife's and, under
    /// `--region-jackknife refit`, the clustered SE times the refitting
    /// jackknife's ratio, with the smaller of this jackknife's df and theirs:
    /// a region in few tiles is where the fits' error is largest and the
    /// jackknife's own noise too, so none narrows another. A refit that could
    /// not give one of those ratios leaves that estimator without an SE,
    /// recorded as for this jackknife. Every other estimator, and every
    /// estimator of the other lines, takes this jackknife's SE up or down.
    pub fn apply(&self, e: &mut ScopeEffects, line: LineJackknife) -> Jackknife {
        let before = (e.competent.se, e.versus_rest.se);
        let mut without_se = [false; 6];
        let fields: [&mut Estimate; 6] = [
            &mut e.competent,
            &mut e.ipw,
            &mut e.outcome,
            &mut e.unadj,
            &mut e.effect,
            &mut e.versus_rest,
        ];
        for (j, x) in fields.into_iter().enumerate() {
            if !(x.theta.is_finite() && x.se.is_finite()) {
                continue;
            }
            let (se, df) = self.se_df[j];
            // the clustered SE's multiple among the candidates: 1 on a
            // region line, the refit's ratio under the refits
            let floor = match line {
                LineJackknife::Replace => None,
                _ if !slot::FLOORED_ON_REGIONS.contains(&j) => None,
                LineJackknife::RegionFloor => Some(1.0),
                LineJackknife::RegionRefit(refit) => Some(refit.ratio(j)),
            };
            match floor {
                _ if !(se.is_finite() && df > 0.0) => {
                    (x.se, x.df) = (f64::NAN, f64::NAN);
                    without_se[j] = true;
                }
                None => (x.se, x.df) = (se, df),
                Some(r) if !r.is_finite() => {
                    (x.se, x.df) = (f64::NAN, f64::NAN);
                    without_se[j] = true;
                }
                // a ratio below 1 leaves the clustered SE as it is
                Some(r) => (x.se, x.df) = (x.se.max(se).max(x.se * r), x.df.min(df)),
            }
        }
        Jackknife {
            competent: e.competent.se / before.0,
            versus_rest: e.versus_rest.se / before.1,
            replicates: self.replicates,
            without_se,
        }
    }
}
