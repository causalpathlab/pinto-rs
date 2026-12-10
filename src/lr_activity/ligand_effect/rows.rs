//! One row of the `lra` tables, in memory: a pair and section with its estimates.

use super::effects::ScopeEffects;
use super::field_methods::{FieldMethodResults, FieldMethodsForm};
use super::inference::Estimate;
use super::jackknife::Jackknife;
use super::link_community_scope::StratumKind;
use super::tissue::{Scope, ALL_SECTIONS};

/// The `stratum_kind` of a table line: what the line's stratum is, by its
/// levels, outer first, comma separated: the run's stratum, then the
/// line's scope within it.
///
/// - The run's stratum (`run_stratum`; `None`, the whole tissue, adds no
///   level): a link community, `link_community`; one receiving cell type
///   over any sending type, `receiver_type`; a sending type -> receiving
///   type pair, `type_pair`.
/// - The line's scope: the run's pooled line (`section` `all`) adds no
///   level; a section's line `section`, a region's (`region:<name>`)
///   `region`, a receiving cell type's (`type:<name>`) `receiver_type`.
///
/// The whole tissue's pooled line, with no level, is `whole`. So the whole
/// tissue's lines are `whole`, `section`, `region` and `receiver_type`; a
/// link community's `link_community`, `link_community,section`,
/// `link_community,region` and `link_community,receiver_type`; a receiving
/// type's stratum's `receiver_type`, `receiver_type,section` and
/// `receiver_type,region`; a type pair's `type_pair`, `type_pair,section`
/// and `type_pair,region` (a cell-type stratum has no `type:` lines). The
/// whole tissue's `type:B` line and the `* -> B` stratum's pooled line are
/// both `receiver_type`: the same receivers in two fits (the shared one,
/// with per-type effect modifiers, and B's own), told apart in the
/// collected table by `sender_type` and `receiver_type` (`*`, `*` for the
/// whole tissue).
pub fn stratum_kind(run_stratum: Option<StratumKind>, scope: Scope) -> Box<str> {
    let run_level = run_stratum.map(|s| match s {
        StratumKind::LinkCommunity(_) => "link_community",
        StratumKind::CellTypes(t) if t.sender.is_none() => "receiver_type",
        StratumKind::CellTypes(_) => "type_pair",
    });
    let scope_level = match scope {
        Scope::All => None,
        Scope::Section(_) => Some("section"),
        Scope::Region(_) => Some("region"),
        Scope::CellType(_) => Some("receiver_type"),
    };
    let levels: Vec<&str> = run_level.into_iter().chain(scope_level).collect();
    if levels.is_empty() {
        "whole".into()
    } else {
        levels.join(",").into()
    }
}

/// One output row: a pair in one section, or pooled.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct EffectRow {
    pub section: Box<str>,
    /// What the line's stratum is ([`stratum_kind`]): `whole`, `section`,
    /// `link_community,region`, ….
    pub stratum_kind: Box<str>,
    pub ligand: Box<str>,
    pub receptor: Box<str>,
    pub n_targets: usize,
    pub n_removed: usize,
    pub n_receivers: usize,
    pub n_competent: usize,
    pub n_exposed: usize,
    /// The exposure threshold τ the pair used.
    pub threshold: f64,
    /// The correlation of the response and `log1p` contact ligand over
    /// competent receivers ([`super::association::marginal_correlation`]), combined
    /// over weightings.
    pub marginal_cor: Estimate,
    /// The estimands; the step and no-spill estimates are NaN on
    /// per-section rows.
    pub effects: ScopeEffects,
    /// The threshold–response curve (pooled row only; empty elsewhere).
    pub curve: Vec<CurvePoint>,
    /// The field methods' results, estimated on this table line's stratum as
    /// lra's estimators are ([`super::field_methods`]): CellPhoneDB,
    /// SpatialDM, NICHES and the co-expression log odds, reading the
    /// receptor as their published tools do; `NONE` unless the run read it
    /// ([`super::field_methods::FieldMethodsRead`]).
    pub field_methods: FieldMethodResults,
    /// The same methods reading the receivers' response in the receptor's
    /// place, on the receivers that can respond: the adapted methods
    /// ([`super::field_methods::field_method_forms`]);
    /// `NONE` unless the run read it.
    pub field_methods_response: FieldMethodResults,
    /// What the delete-one-tile jackknife did to `effects`' SEs, on every
    /// line alike ([`Jackknife`]): `effect_dr`'s and `effect_dr_vs_rest`'s
    /// reported SE over their SE before it, the tiles deleted, and which
    /// estimators it left without an SE.
    pub jackknife: Jackknife,
    // From here on filled in by `report`, once every pair is in.
    /// The co-expression log odds' local fdr among the stratum's pairs (its
    /// p in [`Self::field_methods`]) under the null fitted to their bulk,
    /// signal above the null only ([`super::report::report`]); NaN in a
    /// stratum too small to fit.
    pub coexpression_lfdr: f64,
    /// The same of the response form's co-expression log odds (its p in
    /// [`Self::field_methods_response`]).
    pub coexpression_resp_lfdr: f64,
    /// Which estimators of the competent effect have no estimate and why,
    /// and which estimators the tile jackknife left without an SE, each
    /// warning naming the columns it is about ([`super::report::report`]).
    pub warnings: String,
}

impl EffectRow {
    /// The field methods in `form`.
    pub fn field_methods_in(&self, form: FieldMethodsForm) -> &FieldMethodResults {
        match form {
            FieldMethodsForm::Receptor => &self.field_methods,
            FieldMethodsForm::Response => &self.field_methods_response,
        }
    }

    /// The co-expression log odds' local fdr in `form`.
    pub fn coexpression_lfdr_in(&self, form: FieldMethodsForm) -> f64 {
        match form {
            FieldMethodsForm::Receptor => self.coexpression_lfdr,
            FieldMethodsForm::Response => self.coexpression_resp_lfdr,
        }
    }

    /// Set the co-expression log odds' local fdr in `form` to `lfdr`.
    pub fn set_coexpression_lfdr(&mut self, form: FieldMethodsForm, lfdr: f64) {
        match form {
            FieldMethodsForm::Receptor => self.coexpression_lfdr = lfdr,
            FieldMethodsForm::Response => self.coexpression_resp_lfdr = lfdr,
        }
    }

    /// A row holding the estimands and the field methods, the rest blank
    /// for the estimate to fill: the whole tissue's pooled line until it
    /// sets the line's section and stratum kind.
    pub fn pending(effects: ScopeEffects, field_methods: FieldMethodResults) -> Self {
        Self {
            section: ALL_SECTIONS.into(),
            stratum_kind: stratum_kind(None, Scope::All),
            ligand: "".into(),
            receptor: "".into(),
            n_targets: 0,
            n_removed: 0,
            n_receivers: 0,
            n_competent: 0,
            n_exposed: 0,
            threshold: f64::NAN,
            marginal_cor: Estimate::nan(0, 0),
            effects,
            curve: Vec::new(),
            field_methods,
            field_methods_response: FieldMethodResults::NONE,
            jackknife: Jackknife::NONE,
            coexpression_lfdr: f64::NAN,
            coexpression_resp_lfdr: f64::NAN,
            warnings: String::new(),
        }
    }
}

/// One point of the threshold–response curve: the competent effect (pooled)
/// at exposure threshold `tau`, `quantile` being the share of the positive
/// doses of the pair's receivers its arms are counted on (the stratum's
/// receivers competent at the middle competence threshold) at or below it;
/// the pointwise 95% interval and the simultaneous band.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug)]
pub struct CurvePoint {
    pub tau: f64,
    pub quantile: f64,
    /// The doubly robust effect of one analysis at `tau`: the first program
    /// weighting at the middle competence threshold, with its cluster-robust
    /// SE; not combined over competence thresholds or weightings, not
    /// averaged over thresholds and not widened by the tile jackknife, so
    /// not the main table's `effect_dr` even at its threshold
    /// ([`super::thresholds::ThresholdPoint`]).
    pub effect: Estimate,
    pub lo: f64,
    pub hi: f64,
    pub band_lo: f64,
    pub band_hi: f64,
    /// The outcome regression's effect at the same threshold, same analysis;
    /// its SE and df are its delete-one-tile jackknife's (the outcome
    /// coefficients moved by each tile's leave-out solve, with the
    /// propensity's moves where they apply), as on every regular and
    /// simulated lra row.
    #[serde(default = "Estimate::missing")]
    pub outcome: Estimate,
}

impl CurvePoint {
    /// The point with its pointwise interval and a band of half-width
    /// `band_crit` × SE, never narrower than the pointwise interval; the
    /// outcome regression's effect beside.
    pub fn new(
        (tau, quantile): (f64, f64),
        (effect, outcome): (Estimate, Estimate),
        band_crit: f64,
    ) -> Self {
        let c = effect.crit();
        let b = if band_crit.is_finite() {
            band_crit.max(c)
        } else {
            c
        };
        let (t, se) = (effect.theta, effect.se);
        let (lo, hi) = effect.interval();
        Self {
            tau,
            quantile,
            effect,
            lo,
            hi,
            band_lo: t - b * se,
            band_hi: t + b * se,
            outcome,
        }
    }
}

/// An estimate read as a % change, `100 (e^θ − 1)`, with its 95% interval
/// (the t reference's on the log scale it is estimated on, the signed mean
/// `log1p` program) mapped through the same function, which keeps it above
/// −100% and exact under the monotone map. The % change is of
/// the response as estimated, a weighted mean of `log1p(count / sf)`:
/// `e^θ` is the ratio, exposed over unexposed, of the program genes'
/// weighted geometric means of `1 + count / sf` (with signed weights, of
/// the up genes' over the down genes'). It is not a change of the counts
/// themselves, and the `1 +` pulls it toward 0 for sparse genes.
#[derive(Clone, Copy, Debug)]
pub struct Moments {
    pub pct: f64,
    pub pct_lo: f64,
    pub pct_hi: f64,
}

impl Moments {
    pub fn of(e: &Estimate) -> Self {
        let (lo, hi) = e.interval();
        Self {
            pct: percent_change(e.theta),
            pct_lo: percent_change(lo),
            pct_hi: percent_change(hi),
        }
    }
}

/// A log rate ratio `x` as a percent change, `100 (e^x − 1)` ([`Moments`]).
pub fn percent_change(x: f64) -> f64 {
    100.0 * x.exp_m1()
}
