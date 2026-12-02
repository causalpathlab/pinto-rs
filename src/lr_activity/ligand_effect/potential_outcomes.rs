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

/// The pair `inp` names alone (its `--only`), on the tissue lra builds,
/// at `threshold` (a table's τ, read back as [`table_threshold`] reads it;
/// the estimate's own choice without one).
pub fn receiver_outcomes(
    inp: &RunInputs<'_>,
    threshold: Option<f64>,
    identity_excluded: &[String],
) -> anyhow::Result<ReceiverOutcomes> {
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
    let opts = &pooled;
    let (lig, rec) = (prep.ligand_counts(p), prep.receptor_counts(p));
    // the program as given, the weighting the curve reads (the estimate
    // averages it with a specificity weighting; one fit is drawn whole)
    let (plain, _) = prep.program_weightings(p);
    let built = Exposure::build(tissue, &lig, opts);
    let levels = competence_levels(tissue, &rec, opts);
    // the threshold read over the receivers the arms count, as the
    // estimate reads its own threshold ([`super::thresholds::pair_exposure`])
    let arm = arm_receivers(Rows::cells(tissue), &levels);
    let doses = receiver_doses(&built.dose, Some(&arm));
    let ex = built.at(table_threshold(&doses, threshold));
    let r = &Response::build(tissue, &plain);
    let fits = ThresholdFits::new(Rows::cells(tissue), &ex, &levels, opts)?;
    anyhow::ensure!(
        fits.runs_competent(),
        "{}:{} at τ {}: the competent receivers leave an arm too thin to fit, \
         and lra has no estimate there",
        p.ligand,
        p.receptor,
        ex.tau
    );
    let middle = &levels[levels.len() / 2];
    let competent_rows: Vec<u32> = tissue.scope_rows[0]
        .iter()
        .copied()
        .filter(|&i| middle[i as usize])
        .collect();
    let terms = fit_main(
        tissue.design.view(),
        &tissue.cf,
        &fits,
        r,
        Fit::Main,
        None,
        opts,
    )?;
    // where lra would report no estimate (arms, overlap or effective size
    // too thin), none is drawn either
    let (estimate, _) = opts.guard(subset_estimate(&terms, &ex.t, &competent_rows, &tissue.cf));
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
    let predicted = terms.predicted;
    let names = inp.data.column_names()?;
    Ok(ReceiverOutcomes {
        cell: tissue.cell.iter().map(|&c| names[c].clone()).collect(),
        threshold: ex.tau,
        link_community: inp.settings.link_community,
        cell_type_stratum: inp.settings.cell_type_stratum.cloned(),
        exposure: ex.dose.clone(),
        exposed: ex.t.clone(),
        competent: middle.clone(),
        observed: r.y.clone(),
        m0: predicted.m0,
        m1: predicted.m1,
        propensity: predicted.propensity,
        pooled_m0: predicted.pooled_m0,
        pooled_m1: predicted.pooled_m1,
    })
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
    let input = LraInputArgs {
        from: Some(manifest.to_string_lossy().into()),
        knn_spatial: 5,
        seed: options.seed,
        cell_types: options.cell_types.as_deref().map(Into::into),
        region: options.region.as_deref().map(Into::into),
        ..Default::default()
    }
    .resolve()?;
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
        reference_data: None,
        reference_data_labels: None,
        region_jackknife,
        abf_prior_scale: options.abf_prior_scale,
        // the tiles the table was fitted on, so the refit's folds are its
        tile_width: options.tile_width,
        null_permutations: 0,
        memory_budget: None,
    };
    receiver_outcomes(
        &RunInputs {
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
        },
        threshold,
        &options.identity_excluded,
    )
}
