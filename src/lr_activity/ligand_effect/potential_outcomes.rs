//! One pair's potential outcomes per receiver, as lra's own fits give them:
//! what the viewer draws of a pair beside its classes and exposure.
//!
//! At an exposure threshold (the viewer's: the one lra's average over
//! thresholds leans on most, `tau_top`), with competence at the middle of
//! the grid (what the counts and the map read), the pair's main fit is made as
//! the estimate makes it ([`super::fits::fit_main`]): the cross-fitted
//! propensity `e` and outcome model, whose predictions without and with the
//! exposure are `m₀` and `m₁`, on the program as given (the weighting the
//! threshold curve reads; the estimate averages it with a specificity
//! weighting): one fit drawn whole. Per receptor-competent receiver, then,
//! by estimator:
//!
//! | estimator | `Y(0)` | `Y(1)` |
//! |---|---|---|
//! | outcome regression | pooled `m₀` | pooled `m₁` |
//! | inverse-probability terms (`ipw`) | `(1 − T) y / (1 − e)` | `T y / e` |
//! | doubly robust (AIPW) | `m₀ + (1 − T)(y − m₀) / (1 − e)` | `m₁ + T (y − m₁) / e` |
//!
//! The estimate reads each receiver's `m₀` and `m₁` from the fold model
//! that held it out; what is drawn of the outcome model (its `Y(0)` and
//! `Y(1)`, and the individual effect) reads them averaged over every fold's
//! model (pooled), so the folds' small differences, which are noise, draw
//! no tiles. The doubly robust and IPW terms keep the held-out ones.
//!
//! `Y(1) − Y(0)` is the receiver's effect on the response's log scale; for
//! the doubly robust estimator it is the AIPW pseudo-outcome, whose
//! overlap-weighted mean is the doubly robust effect at that threshold for
//! one competence level and weighting (the middle and the plain); the
//! table's `effect_dr` combines those choices by Rubin's rules and averages
//! the thresholds. The
//! outcome model is linear, and its exposure effect adds a term per
//! competence indicator (one per level of the grid, nested) and, with named
//! cell types, a term per receiver cell type but the most common
//! ([`super::tissue::Tissue::type_modifiers`]), with no competence × type
//! term. Its pooled `m₁ − m₀` is therefore one value per competence class
//! (the highest level a receiver is competent at, or none) and receiver
//! cell type: within one receiver type, or without named types, one value
//! per competence class.
//!
//! The individual effect is a responder's (exposed, receptor-competent)
//! response observed less the outcome model's had it been unexposed,
//! `y − m₀` (pooled): its treatment effect, the treatment its exposure to
//! the ligand. It is `m₁ − m₀` plus the responder's own residual `y − m₁`,
//! so one responder's value carries its noise. Averaged over the
//! responders it is the outcome regression's effect on the exposed plus
//! their mean residual: near the table's `effect_outcome` when the model
//! fits and the effect is homogeneous, not equal to it, and not the doubly
//! robust estimate, which weights each arm's residuals by `1 − e` and `e`.
//!
//! The `ipw` terms are inverse-probability (Horvitz–Thompson) terms, one
//! receiver at a time; their overlap-weighted mean is not the table's
//! `effect_ipw`, which is the Hájek overlap-weighted contrast (the exposed
//! weighted `1 − e`, the unexposed `e`, the weights normalized within each
//! arm, [`super::association::arm_contrast`]).
//!
//! Where lra reports no estimate at the threshold (its guard: arms,
//! overlap or effective size too thin), none is read. Nothing is called:
//! every number is continuous.

use super::dose::{receiver_doses, Exposure};
use super::dose_response::{DoseInputs, DoseOpts, DoseResponse, DoseScale};
use super::estimate::competence_levels;
use super::fits::{fit_main, Fit, Rows, ThresholdFits};
use super::frame::table_threshold;
use super::overlap::subset_estimate;
use super::pipeline::prepare;
use super::response::Response;
use super::thresholds::arm_receivers;
use super::{RunInputs, Settings};
use crate::lr_activity::args::LraInputArgs;
use crate::lr_activity::input::{
    link_community_of_contacts, load_contacts, Contacts as RunContacts,
};
use crate::lr_activity::ligand_effect::output::Estimator;
use crate::util::metadata::LraOptions;

/// One pair's reads per receiver row, at one exposure threshold.
pub struct ReceiverOutcomes {
    /// Each row's cell, by name.
    pub cell: Vec<Box<str>>,
    pub threshold: f64,
    /// The link community its exposure runs through (`--link-community`);
    /// `None` for the whole tissue's links.
    pub link_community: Option<i64>,
    /// The cell-type stratum it was fitted within; `None` for any other
    /// table.
    pub cell_type_stratum: Option<crate::util::metadata::CellTypeStratumNames>,
    /// Contact exposure, and whether it is above the threshold.
    pub exposure: Vec<f64>,
    pub exposed: Vec<bool>,
    /// Receptor-competent, at the middle of the competence grid.
    pub competent: Vec<bool>,
    /// The response observed.
    pub observed: Vec<f64>,
    /// The outcome model's predictions without and with the exposure, and
    /// the propensity: cross-fitted, NaN for a row no fold holds out.
    pub m0: Vec<f64>,
    pub m1: Vec<f64>,
    pub propensity: Vec<f64>,
    /// `m₀` and `m₁` averaged over every fold's outcome model: one value
    /// per receiver whichever fold holds it out, what is drawn of the
    /// outcome model.
    pub pooled_m0: Vec<f64>,
    pub pooled_m1: Vec<f64>,
    /// Each row's tile, the unit its standard errors cluster by.
    pub cluster: Vec<u32>,
    /// Each row's cell type, by its code in `cell_type_names`; `None`
    /// without named cell types.
    pub cell_type: Option<Vec<u32>>,
    pub cell_type_names: Vec<Box<str>>,
    /// The share of the arm receivers' positive doses at or below the
    /// threshold.
    pub quantile: f64,
}

impl ReceiverOutcomes {
    /// How many receivers are competent and fitted: those with potential
    /// outcomes.
    pub fn n_fitted(&self) -> usize {
        (0..self.cell.len())
            .filter(|&i| self.competent[i] && self.propensity[i].is_finite())
            .count()
    }

    /// Each row's `Y(0)` and `Y(1)` by `estimator` (the module's table);
    /// NaN for a receiver that is not competent or not fitted.
    pub fn potential(&self, estimator: Estimator) -> (Vec<f64>, Vec<f64>) {
        (0..self.observed.len())
            .map(|i| {
                let (m0, m1, e) = (self.m0[i], self.m1[i], self.propensity[i]);
                if !self.competent[i] || !(m0.is_finite() && m1.is_finite() && e.is_finite()) {
                    return (f64::NAN, f64::NAN);
                }
                let (y, t) = (self.observed[i], self.exposed[i]);
                let (treated, untreated) = (f64::from(u8::from(t)), f64::from(u8::from(!t)));
                match estimator {
                    Estimator::Outcome => (self.pooled_m0[i], self.pooled_m1[i]),
                    Estimator::Ipw => (untreated * y / (1.0 - e), treated * y / e),
                    Estimator::Dr => (
                        m0 + untreated * (y - m0) / (1.0 - e),
                        m1 + treated * (y - m1) / e,
                    ),
                }
            })
            .unzip()
    }

    /// Each responder's individual effect: its response observed less the
    /// pooled outcome model's had it been unexposed, `y − m₀`; NaN for a
    /// receiver that is not exposed, not competent or not fitted.
    pub fn individual(&self) -> Vec<f64> {
        (0..self.observed.len())
            .map(|i| {
                let (m0, m1, y) = (self.pooled_m0[i], self.pooled_m1[i], self.observed[i]);
                let fitted = self.propensity[i].is_finite() && m0.is_finite() && m1.is_finite();
                // responders alone: exposed and competent
                if self.competent[i] && fitted && self.exposed[i] {
                    y - m0
                } else {
                    f64::NAN
                }
            })
            .collect()
    }
}

/// Where a pair's potential outcomes are read: the estimate's own
/// threshold, a given τ (read back as [`table_threshold`] reads a table's),
/// or a quantile of the arm receivers' positive doses (0: any ligand on a
/// neighbour).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThresholdAt {
    Own,
    Tau(f64),
    Quantile(f64),
}

/// The pair `inp` names alone (its `--only`), on the tissue lra builds,
/// at `threshold` (a table's τ, read back as [`table_threshold`] reads it;
/// the estimate's own choice without one).
#[cfg(test)]
pub fn receiver_outcomes(
    inp: &RunInputs<'_>,
    threshold: Option<f64>,
    identity_excluded: &[String],
) -> anyhow::Result<ReceiverOutcomes> {
    let at = threshold.map_or(ThresholdAt::Own, ThresholdAt::Tau);
    let mut read = receiver_outcomes_at(inp, &[at], identity_excluded)?;
    read.pop()
        .expect("one threshold asked")
        .map_err(anyhow::Error::msg)
}

/// [`receiver_outcomes`] at each of `at`, the tissue built once; a
/// threshold lra has no estimate at gives why, in its place.
pub fn receiver_outcomes_at(
    inp: &RunInputs<'_>,
    at: &[ThresholdAt],
    identity_excluded: &[String],
) -> anyhow::Result<Vec<Result<ReceiverOutcomes, String>>> {
    with_pair(inp, identity_excluded, |cx| {
        Ok(at
            .iter()
            .map(|&a| cx.outcomes_at(a).map_err(|e| format!("{e:#}")))
            .collect())
    })
}

/// How a pair's receivers are cut into dose groups for the viewer.
#[derive(Clone, Debug, PartialEq)]
pub enum DoseCutoffs {
    /// `groups` groups, cut where the response, less the outcome model's
    /// prediction without exposure, differs most between them
    /// ([`super::propensity_curves::best_cutoffs`]), among τ = 0 and the `grid`
    /// quantiles of the positive doses. Chosen from the data it draws: the
    /// drawing is descriptive.
    Search { groups: usize, grid: Vec<f64> },
    /// At these quantiles of the positive doses (0: any ligand on a
    /// neighbour), fixed in advance.
    Quantiles(Vec<f64>),
}

/// The default grid a cutoff search chooses among: tenths.
pub const SEARCH_GRID: [f64; 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

/// One pair's receivers in dose groups, read for the viewer: each row's
/// group (0 the lowest dose), its score (the mean over the cutoffs of its
/// cross-fitted propensity of a dose above each, the propensity itself for
/// two groups), and per group the outcome model's prediction.
pub struct DoseGroupOutcomes {
    /// The cutoffs τ, increasing, and each one's share of the positive
    /// doses at or below it.
    pub cutoffs: Vec<f64>,
    pub quantiles: Vec<f64>,
    /// Whether the cutoffs were searched for on these data.
    pub searched: bool,
    /// Receptor-competent at the middle of the competence grid, and fitted.
    pub fitted: Vec<bool>,
    pub group: Vec<u8>,
    pub observed: Vec<f64>,
    pub score: Vec<f64>,
    /// Per group: the held-out and the pooled predictions.
    pub m: Vec<Vec<f64>>,
    pub pooled_m: Vec<Vec<f64>>,
    pub cluster: Vec<u32>,
    pub cell_type: Option<Vec<u32>>,
    pub cell_type_names: Vec<Box<str>>,
}

/// [`DoseGroupOutcomes`] of the pair `inp` names alone.
pub fn dose_group_outcomes(
    inp: &RunInputs<'_>,
    cutoffs: &DoseCutoffs,
    identity_excluded: &[String],
) -> anyhow::Result<DoseGroupOutcomes> {
    with_pair(inp, identity_excluded, |cx| cx.dose_groups(cutoffs))
}

/// Knots of the outcome model's dose spline, as quantiles of the dosed
/// receivers' doses on the drawn scale.
const DOSE_KNOTS: [f64; 4] = [0.2, 0.4, 0.6, 0.8];

/// The doubly robust dose response of the pair `inp` names alone
/// ([`super::dose_response`]), its doses on `scale`.
pub fn pair_dose_response(
    inp: &RunInputs<'_>,
    scale: DoseScale,
    opts: &DoseOpts,
    identity_excluded: &[String],
) -> anyhow::Result<DoseResponse> {
    with_pair(inp, identity_excluded, |cx| cx.dose_response(scale, opts))
}

/// One pair on the tissue lra builds, ready to be fitted at any threshold.
struct PairContext<'a> {
    inp: &'a RunInputs<'a>,
    tissue: &'a super::tissue::Tissue,
    pair: &'a super::pairs::Pair,
    opts: &'a super::options::EffectOpts,
    built: Exposure,
    levels: Vec<Vec<bool>>,
    doses: Vec<f64>,
    /// The arm receivers' positive doses, sorted.
    positive: Vec<f64>,
    r: Response,
    competent_rows: Vec<u32>,
    cells: Vec<Box<str>>,
}

/// `f` on the pair `inp` names alone (its `--only`), its tissue as a table
/// fitted within a stratum was.
fn with_pair<R>(
    inp: &RunInputs<'_>,
    identity_excluded: &[String],
    f: impl FnOnce(&PairContext<'_>) -> anyhow::Result<R>,
) -> anyhow::Result<R> {
    let mut prep = prepare(inp)?;
    // a by-cell-type table's stratum, as it was fitted within
    if let Some(stratum) = inp.settings.cell_type_stratum {
        super::cell_type_strata::enter_cell_type_stratum(&mut prep.tissue, stratum)?;
    }
    let prep = prep;
    // the receivers' identity as the table's: the genes it left out, when
    // the table records them
    if !identity_excluded.is_empty() {
        let mut recorded = identity_excluded.to_vec();
        recorded.sort_unstable();
        anyhow::ensure!(
            recorded == prep.identity_excluded,
            "the receivers' identity leaves out other genes than the table's (the \
             reference or the --lr-pairs and --targets files changed since): run pinto \
             lra again to draw its potential outcomes"
        );
    }
    let [p] = prep.pairs.as_slice() else {
        anyhow::bail!(
            "{} pairs: the potential outcomes are one pair's",
            prep.pairs.len()
        );
    };
    let tissue = &prep.tissue;
    // every fold's outcome model also predicts every receiver, for the
    // pooled predictions drawn
    let mut pooled = prep.eopts;
    pooled.nuisance.pooled_predictions = true;
    let (lig, rec) = (prep.ligand_counts(p), prep.receptor_counts(p));
    // the program as given, the weighting the curve reads (the estimate
    // averages it with a specificity weighting; one fit is drawn whole)
    let (plain, _) = prep.program_weightings(p);
    let built = Exposure::build(tissue, &lig, &pooled);
    let levels = competence_levels(tissue, &rec, &pooled);
    // the threshold read over the receivers the arms count, as the
    // estimate reads its own threshold ([`super::thresholds::pair_exposure`])
    let arm = arm_receivers(Rows::cells(tissue), &levels);
    let doses = receiver_doses(&built.dose, Some(&arm)).into_owned();
    let mut positive: Vec<f64> = built
        .dose
        .iter()
        .zip(&arm)
        .filter(|&(&d, &a)| a && d > 0.0)
        .map(|(&d, _)| d)
        .collect();
    positive.sort_by(f64::total_cmp);
    let r = Response::build(tissue, &plain);
    let middle = &levels[levels.len() / 2];
    let competent_rows: Vec<u32> = tissue.scope_rows[0]
        .iter()
        .copied()
        .filter(|&i| middle[i as usize])
        .collect();
    let names = inp.data.column_names()?;
    let cells: Vec<Box<str>> = tissue.cell.iter().map(|&c| names[c].clone()).collect();
    f(&PairContext {
        inp,
        tissue,
        pair: p,
        opts: &pooled,
        built,
        levels,
        doses,
        positive,
        r,
        competent_rows,
        cells,
    })
}

impl PairContext<'_> {
    /// The threshold `at` names.
    fn tau(&self, at: ThresholdAt) -> anyhow::Result<f64> {
        Ok(match at {
            ThresholdAt::Own => table_threshold(&self.doses, None),
            ThresholdAt::Tau(t) => table_threshold(&self.doses, Some(t)),
            ThresholdAt::Quantile(q) => {
                anyhow::ensure!((0.0..1.0).contains(&q), "quantile {q}: give one in [0, 1)");
                if q == 0.0 {
                    0.0
                } else {
                    crate::util::common::quantile_sorted(&self.positive, q).ok_or_else(|| {
                        anyhow::anyhow!("no receiver has the ligand on a neighbour")
                    })?
                }
            }
        })
    }

    /// The share of the arm receivers' positive doses at or below `tau`.
    fn quantile_of(&self, tau: f64) -> f64 {
        match self.positive.len() {
            0 => f64::NAN,
            n => self.positive.partition_point(|&v| v <= tau) as f64 / n as f64,
        }
    }

    /// The pair's main fit at `ex`, refused where lra has no estimate.
    fn fit(&self, ex: &Exposure) -> anyhow::Result<super::overlap::OverlapTerms> {
        self.fit_on(&self.threshold_fits(ex)?)
    }

    /// The pair's fits at `ex` (its propensity among them), refused where
    /// the competent receivers leave an arm too thin to fit.
    fn threshold_fits<'e>(&'e self, ex: &'e Exposure) -> anyhow::Result<ThresholdFits<'e>> {
        let p = self.pair;
        let fits = ThresholdFits::new(Rows::cells(self.tissue), ex, &self.levels, self.opts)?;
        anyhow::ensure!(
            fits.runs_competent(),
            "{}:{} at τ {}: the competent receivers leave an arm too thin to fit, \
             and lra has no estimate there",
            p.ligand,
            p.receptor,
            ex.tau
        );
        Ok(fits)
    }

    /// The pair's main fit on `fits`, refused where lra has no estimate.
    fn fit_on(&self, fits: &ThresholdFits<'_>) -> anyhow::Result<super::overlap::OverlapTerms> {
        let (tissue, p, opts, ex) = (self.tissue, self.pair, self.opts, fits.exposure);
        let terms = fit_main(
            tissue.design.view(),
            &tissue.cf,
            fits,
            &self.r,
            Fit::Main,
            None,
            opts,
        )?;
        // where lra would report no estimate (arms, overlap or effective size
        // too thin), none is drawn either
        let (estimate, _) = opts.guard(subset_estimate(
            &terms,
            &ex.t,
            &self.competent_rows,
            &tissue.cf,
        ));
        anyhow::ensure!(
            estimate.theta.is_finite(),
            "{}:{} at τ {}: lra has no estimate there (too few exposed or unexposed \
             competent receivers, or too little overlap: {:.3} mean e(1 − e), {:.0} \
             effective receivers)",
            p.ligand,
            p.receptor,
            ex.tau,
            estimate.mean_h,
            estimate.ess
        );
        Ok(terms)
    }

    /// The outcome model's columns beside the design, as lra's main fit
    /// has them: the pair's own, spillover and bleed.
    fn outcome_columns<'f>(&'f self, fits: &'f ThresholdFits<'_>) -> Vec<&'f [f64]> {
        let mut extra = super::fits::pair_columns(fits);
        extra.push(&self.r.spill);
        extra.push(&self.r.bleed);
        extra
    }

    /// The cutoffs `how` asks for, increasing.
    fn cutoffs(&self, how: &DoseCutoffs) -> anyhow::Result<Vec<f64>> {
        let mut taus = match how {
            DoseCutoffs::Quantiles(qs) => {
                anyhow::ensure!(!qs.is_empty(), "no cutoffs: give at least one quantile");
                qs.iter()
                    .map(|&q| self.tau(ThresholdAt::Quantile(q)))
                    .collect::<anyhow::Result<Vec<f64>>>()?
            }
            DoseCutoffs::Search { groups, grid } => {
                anyhow::ensure!(*groups >= 2, "{groups} dose groups: give at least two");
                // the candidates, and the response less the model's
                // prediction without exposure, binned between them
                let mut cand = vec![0.0];
                for &q in grid {
                    cand.push(self.tau(ThresholdAt::Quantile(q))?);
                }
                cand.sort_by(f64::total_cmp);
                cand.dedup();
                let base = self.fit(&self.built.at(0.0))?.predicted.m0;
                let mut bins = vec![(0.0, 0.0); cand.len() + 1];
                for &i in &self.competent_rows {
                    let i = i as usize;
                    if base[i].is_finite() {
                        let d = self.built.dose[i];
                        let b = cand.partition_point(|&c| c < d);
                        bins[b].0 += 1.0;
                        bins[b].1 += self.r.y[i] - base[i];
                    }
                }
                let cuts = super::propensity_curves::best_cutoffs(
                    &bins,
                    *groups,
                    self.opts.min_arm as f64,
                )
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} dose groups of at least {} receivers each: too few receivers",
                        groups,
                        self.opts.min_arm
                    )
                })?;
                // a cut before bin b puts doses above cand[b − 1] in the next group
                cuts.iter().map(|&b| cand[b - 1]).collect()
            }
        };
        taus.sort_by(f64::total_cmp);
        taus.dedup();
        Ok(taus)
    }

    /// The nuisances of [`super::dose_response`] from lra's fits: the outcome
    /// model on the design, the pair's columns, spillover and bleed, and a
    /// linear spline in dose (any dose, the dose, and hinges at
    /// [`DOSE_KNOTS`]); and the chance of any dose and the dose's density
    /// among dosed receivers, both refit on lra's summaries of each
    /// receiver ([`super::overlap::summary_nuisances`]: its no-dose
    /// prediction, lra's propensity at τ = 0, competence, cell type).
    /// Every one cross-fitted on lra's folds; the curve read over the
    /// competent receivers.
    fn dose_response(&self, scale: DoseScale, opts: &DoseOpts) -> anyhow::Result<DoseResponse> {
        let tissue = self.tissue;
        let x: Vec<f64> = self.built.dose.iter().map(|&d| scale.apply(d)).collect();
        let dosed: Vec<bool> = self.built.dose.iter().map(|&d| d > 0.0).collect();
        let mut on: Vec<f64> = self
            .competent_rows
            .iter()
            .map(|&i| x[i as usize])
            .filter(|&v| v > 0.0)
            .collect();
        anyhow::ensure!(
            on.len() >= opts.fewest_dosed(),
            "{} dosed receivers, fewer than the {} a curve needs",
            on.len(),
            opts.fewest_dosed()
        );
        on.sort_by(f64::total_cmp);
        let knots: Vec<f64> = DOSE_KNOTS
            .iter()
            .map(|&q| crate::util::common::quantile_sorted(&on, q).expect("two or more dosed"))
            .collect();
        // the dose's basis: 0 at no dose
        let basis_at = |v: f64| -> Vec<f64> {
            if v <= 0.0 {
                return vec![0.0; knots.len() + 2];
            }
            let mut b = vec![1.0, v];
            b.extend(knots.iter().map(|&k| (v - k).max(0.0)));
            b
        };
        let rows_basis: Vec<Vec<f64>> = x.iter().map(|&v| basis_at(v)).collect();
        let basis: Vec<Vec<f64>> = (0..knots.len() + 2)
            .map(|c| rows_basis.iter().map(|b| b[c]).collect())
            .collect();
        let basis_cols: Vec<&[f64]> = basis.iter().map(Vec::as_slice).collect();

        let ex0 = self.built.at(0.0);
        let fits = self.threshold_fits(&ex0)?;
        let p_dosed = self.fit_on(&fits)?.predicted.propensity;
        let extra = self.outcome_columns(&fits);
        let ridge = self.opts.nuisance.ridge;
        let (base, coef) = super::overlap::dose_outcomes(
            tissue.design.view(),
            &tissue.cf,
            &self.r.y,
            &extra,
            &basis_cols,
            ridge,
        )?;
        let mut competent = vec![false; dosed.len()];
        for &i in &self.competent_rows {
            competent[i as usize] = true;
        }
        let (p_dosed, dose_mean, dose_sd) = super::overlap::summary_nuisances(
            &super::overlap::Summaries {
                m0: &base,
                p_dosed: &p_dosed,
                cell_type: tissue.cell_type.as_deref(),
                competent: &competent,
            },
            &tissue.cf,
            &dosed,
            &x,
            ridge,
        )?;

        // the competent receivers held out by a fold
        let rows: Vec<usize> = self
            .competent_rows
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| {
                let f = tissue.cf.fold[i];
                f != super::crossfit::LEFT_OUT && coef[f as usize].is_some()
            })
            .collect();
        let coef_of = |i: usize| {
            coef[tissue.cf.fold[i] as usize]
                .as_deref()
                .expect("a fitted fold")
        };
        let dot = |b: &[f64], c: &[f64]| b.iter().zip(c).map(|(u, v)| u * v).sum::<f64>();
        let mu_own: Vec<f64> = rows
            .iter()
            .map(|&i| base[i] + dot(&rows_basis[i], coef_of(i)))
            .collect();
        let mu_zero: Vec<f64> = rows.iter().map(|&i| base[i]).collect();
        // the model at any dose: each receiver's fold's coefficients
        let fold: Vec<usize> = rows.iter().map(|&i| tissue.cf.fold[i] as usize).collect();
        let coefs: Vec<Vec<f64>> = coef.iter().map(|c| c.clone().unwrap_or_default()).collect();
        let pick = |v: &[f64]| rows.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let (xs, ys) = (pick(&x), pick(&self.r.y));
        let (ps, means, sds) = (pick(&p_dosed), pick(&dose_mean), pick(&dose_sd));
        let cluster: Vec<u32> = rows.iter().map(|&i| tissue.cf.cluster[i]).collect();
        super::dose_response::dose_response(
            &DoseInputs {
                x: &xs,
                y: &ys,
                mu_own: &mu_own,
                mu_zero: &mu_zero,
                model: super::dose_response::OutcomeTerms {
                    fold: &fold,
                    coef: &coefs,
                    basis: &basis_at,
                },
                p_dosed: &ps,
                dose_mean: &means,
                dose_sd: &sds,
                cluster: &cluster,
            },
            opts,
        )
    }

    fn dose_groups(&self, how: &DoseCutoffs) -> anyhow::Result<DoseGroupOutcomes> {
        let taus = self.cutoffs(how)?;
        let tissue = self.tissue;
        let n = tissue.cell.len();
        // the propensity of a dose above each cutoff, and its indicator
        let mut above: Vec<Vec<f64>> = Vec::with_capacity(taus.len());
        let mut steps: Vec<Vec<f64>> = Vec::with_capacity(taus.len());
        let exposures: Vec<Exposure> = taus.iter().map(|&tau| self.built.at(tau)).collect();
        // the lowest cutoff's fits also give the outcome model its columns
        let fits = self.threshold_fits(&exposures[0])?;
        for (k, ex) in exposures.iter().enumerate() {
            let terms = match k {
                0 => self.fit_on(&fits)?,
                _ => self.fit(ex)?,
            };
            above.push(terms.predicted.propensity);
            steps.push(super::fits::indicator(&ex.t));
        }
        let extra = self.outcome_columns(&fits);
        let step_cols: Vec<&[f64]> = steps.iter().map(Vec::as_slice).collect();
        let (m, pooled_m) = super::overlap::group_outcomes(
            tissue.design.view(),
            &tissue.cf,
            &self.r.y,
            &extra,
            &step_cols,
            self.opts.nuisance.ridge,
        )?;
        let mut score = vec![f64::NAN; n];
        for i in 0..n {
            // cumulative: a dose above a higher cutoff is no likelier than
            // above a lower one
            let mut c = Vec::with_capacity(taus.len());
            let mut last = 1.0f64;
            for e in &above {
                let v = e[i].min(last);
                c.push(v);
                last = v;
            }
            if c.iter().any(|v| !v.is_finite()) {
                continue;
            }
            score[i] = c.iter().sum::<f64>() / c.len() as f64;
        }
        let middle = &self.levels[self.levels.len() / 2];
        let fitted: Vec<bool> = (0..n)
            .map(|i| middle[i] && score[i].is_finite() && m.iter().all(|g| g[i].is_finite()))
            .collect();
        let group: Vec<u8> = (0..n)
            .map(|i| steps.iter().filter(|s| s[i] > 0.5).count() as u8)
            .collect();
        Ok(DoseGroupOutcomes {
            quantiles: taus.iter().map(|&t| self.quantile_of(t)).collect(),
            cutoffs: taus,
            searched: matches!(how, DoseCutoffs::Search { .. }),
            fitted,
            group,
            observed: self.r.y.clone(),
            score,
            m,
            pooled_m,
            cluster: tissue.cf.cluster.clone(),
            cell_type: tissue.cell_type.clone(),
            cell_type_names: tissue.cell_type_names.clone(),
        })
    }

    fn outcomes_at(&self, at: ThresholdAt) -> anyhow::Result<ReceiverOutcomes> {
        let ex = self.built.at(self.tau(at)?);
        let predicted = self.fit(&ex)?.predicted;
        let tissue = self.tissue;
        Ok(ReceiverOutcomes {
            cell: self.cells.clone(),
            threshold: ex.tau,
            link_community: self.inp.settings.link_community,
            cell_type_stratum: self.inp.settings.cell_type_stratum.cloned(),
            exposure: ex.dose.clone(),
            exposed: ex.t.clone(),
            competent: self.levels[self.levels.len() / 2].clone(),
            observed: self.r.y.clone(),
            m0: predicted.m0,
            m1: predicted.m1,
            propensity: predicted.propensity,
            pooled_m0: predicted.pooled_m0,
            pooled_m1: predicted.pooled_m1,
            cluster: tissue.cf.cluster.clone(),
            cell_type: tissue.cell_type.clone(),
            cell_type_names: tissue.cell_type_names.clone(),
            quantile: self.quantile_of(ex.tau),
        })
    }
}

/// [`receiver_outcomes`] of `pair` (`LIGAND:RECEPTOR`) on the run at
/// `manifest`, as a table made with `options` reads it; its data and
/// contacts `loaded` already as those options read them, else read here.
pub fn receiver_outcomes_of_run(
    manifest: &std::path::Path,
    options: &LraOptions,
    pair: &str,
    threshold: Option<f64>,
    loaded: Option<&RunContacts>,
) -> anyhow::Result<ReceiverOutcomes> {
    let at = threshold.map_or(ThresholdAt::Own, ThresholdAt::Tau);
    receiver_outcomes_of_run_at(manifest, options, pair, &[at], loaded)?
        .pop()
        .expect("one threshold asked")
        .map_err(anyhow::Error::msg)
}

/// [`receiver_outcomes_of_run`] at each of `at` ([`receiver_outcomes_at`]).
pub fn receiver_outcomes_of_run_at(
    manifest: &std::path::Path,
    options: &LraOptions,
    pair: &str,
    at: &[ThresholdAt],
    loaded: Option<&RunContacts>,
) -> anyhow::Result<Vec<Result<ReceiverOutcomes, String>>> {
    with_run_pair(manifest, options, pair, loaded, |inp| {
        receiver_outcomes_at(inp, at, &options.identity_excluded)
    })
}

/// [`dose_group_outcomes`] of `pair` on the run at `manifest`, as a table
/// made with `options` reads it; its contacts `loaded` already
/// ([`load_run_contacts`]), else read here.
pub fn dose_group_outcomes_of_run(
    manifest: &std::path::Path,
    options: &LraOptions,
    pair: &str,
    cutoffs: &DoseCutoffs,
    loaded: Option<&RunContacts>,
) -> anyhow::Result<DoseGroupOutcomes> {
    with_run_pair(manifest, options, pair, loaded, |inp| {
        dose_group_outcomes(inp, cutoffs, &options.identity_excluded)
    })
}

/// [`pair_dose_response`] of `pair` on the run at `manifest`, as a table
/// made with `options` reads it; its contacts `loaded` already
/// ([`load_run_contacts`]), else read here.
pub fn dose_response_of_run(
    manifest: &std::path::Path,
    options: &LraOptions,
    pair: &str,
    scale: DoseScale,
    opts: &DoseOpts,
    loaded: Option<&RunContacts>,
) -> anyhow::Result<DoseResponse> {
    with_run_pair(manifest, options, pair, loaded, |inp| {
        pair_dose_response(inp, scale, opts, &options.identity_excluded)
    })
}

/// The run's contacts, data and labels as a table made with `options`
/// reads them, read once to refit several pairs or scopes on: scopes whose
/// options share their cell types share these, and a regions file one of
/// them reads (one made without regions reads none).
pub fn load_run_contacts(
    manifest: &std::path::Path,
    options: &LraOptions,
) -> anyhow::Result<RunContacts> {
    load_contacts(&run_input(manifest, options)?)
}

/// The input a refit reads the run at `manifest` with, as a table made
/// with `options` read it; refused when a file it was made with is gone.
fn run_input(
    manifest: &std::path::Path,
    options: &LraOptions,
) -> anyhow::Result<crate::lr_activity::input::LraInput> {
    // every file the table was made with, as it was: the refit adjusts for
    // what they hold
    let files = options.lr_pairs.iter().chain(&options.targets);
    for f in files.chain(&options.cell_types).chain(&options.region) {
        anyhow::ensure!(
            std::path::Path::new(f).is_file(),
            "{f}: the file the lra table was made with is not there; run pinto lra \
             again to draw its potential outcomes"
        );
    }
    LraInputArgs {
        from: Some(manifest.to_string_lossy().into()),
        knn_spatial: 5,
        seed: options.seed,
        cell_types: options.cell_types.as_deref().map(Into::into),
        region: options.region.as_deref().map(Into::into),
        ..Default::default()
    }
    .resolve()
}

/// `f` on the inputs that fit `pair` alone on the run at `manifest`, as a
/// table made with `options` reads it; its data and contacts `loaded`
/// already as those options read them, else read here.
fn with_run_pair<R>(
    manifest: &std::path::Path,
    options: &LraOptions,
    pair: &str,
    loaded: Option<&RunContacts>,
    f: impl FnOnce(&RunInputs<'_>) -> anyhow::Result<R>,
) -> anyhow::Result<R> {
    let input = run_input(manifest, options)?;
    let read_here;
    let contacts = match loaded {
        Some(c) => c,
        None => {
            read_here = load_contacts(&input)?;
            &read_here
        }
    };
    let link_community_of_pair = options
        .link_community
        .map(|_| link_community_of_contacts(&input, contacts))
        .transpose()?;
    // the options as the table recorded them: a value lra no longer takes
    // is refused, never read as a default
    let recorded = |what: &str, value: &str| {
        anyhow::anyhow!("{what} {value:?}: the lra table records a value this pinto does not take; run pinto lra again")
    };
    let species = clap::ValueEnum::from_str(&options.species, true)
        .map_err(|_| recorded("species", &options.species))?;
    let region_jackknife = clap::ValueEnum::from_str(&options.region_jackknife, true)
        .map_err(|_| recorded("region jackknife", &options.region_jackknife))?;
    let targets: Vec<Box<str>> = options.targets.iter().map(|t| t.as_str().into()).collect();
    let only = [Box::<str>::from(pair)];
    let settings = Settings {
        out: "",
        manifest,
        from_run: true,
        lr_pairs: options.lr_pairs.as_deref(),
        targets: &targets,
        species,
        seed: options.seed,
        only: &only,
        shard: None,
        link_community: options.link_community,
        min_receivers: super::link_community_scope::FITTED_MIN_RECEIVERS,
        cell_types: input.cell_types.as_deref(),
        region: input.region.as_deref(),
        plant_region: None,
        plant_link_communities: None,
        plant_cell_types: None,
        cell_type_stratum: options.cell_type_stratum.as_ref(),
        effect_sign_mix: 0.0,
        simulate_export: None,
        reference_data: None,
        reference_data_labels: None,
        region_jackknife,
        abf_prior_scale: options.abf_prior_scale,
        curve_quantiles: super::options::CurveQuantiles::new(&options.curve_quantiles)
            .map_err(|e| recorded("curve quantiles", &e))?,
        // the tiles the table was fitted on, so the refit's folds are its
        tile_width: options.tile_width,
        null_permutations: 0,
        propensity_coefficients: false,
        // the refit draws the potential outcomes alone, no field method
        field_methods: Default::default(),
        memory_budget: None,
    };
    f(&RunInputs {
        settings,
        data: &contacts.data,
        axis: &contacts.axis,
        pairs: &contacts.pairs,
        cell_section: &contacts.cell_section,
        coords: &contacts.coords,
        cell_type: contacts
            .cell_type
            .as_ref()
            .map(|(c, n)| (c.as_slice(), n.as_slice())),
        region: contacts
            .region
            .as_ref()
            .map(|(c, n)| (c.as_slice(), n.as_slice())),
        link_community_of_pair: link_community_of_pair.as_deref(),
    })
}
