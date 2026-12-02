//! One ligand-receptor pair: exposure, response, and every estimand.
//!
//! | Column | Estimand |
//! |---|---|
//! | `cellphonedb_score`, `spatialdm_moran_i`, `niches_contact_score`, `coexpression_log_odds` | the field methods on the same stratum (association; [`super::field_methods`]), each with its method's `cellphonedb_se`, `_df`, `_p` (`spatialdm_`, `niches_`, `coexpression_` likewise) |
//! | `marginal_cor` | Pearson correlation of the response and `log1p` contact ligand over competent receivers, on its own scale (association) |
//! | `effect_unadj` | the unadjusted difference: mean response of the exposed minus mean response of the unexposed, over competent receivers, every receiver weighted 1 and nothing adjusted for (association) |
//! | `effect_ipw` | the competent effect by overlap weights alone, no outcome model; with `_se`, `_lo`, `_hi`, `_df`, `_p` |
//! | `effect_outcome` | the competent effect by the outcome regression alone, averaged under the overlap weights, no residual correction; with `_se`, `_lo`, `_hi`, `_df`, `_p` |
//! | `effect_dr` | the competent effect, **the headline**: both combined, doubly robust, overlap-weighted effect where the receptor is expressed, averaged over exposure thresholds |
//! | `effect_dr_log10_bf`, `tau_top`, `tau_top_weight` | the evidence for an effect at any threshold against none, and the threshold the average leans on most |
//! | `effect_dr_incompetent` | the incompetent effect: the same where it is not; a negative control, ≈ 0 |
//! | `effect_dr_contrast` | the contrast: competent effect − incompetent effect at each threshold, averaged over thresholds by its own weights (so not the difference of the two averaged columns); a contrast between cell types, not only between receptor states (below) |
//! | `effect_dr_{section,spatial,identity}` | the competent effect under nested adjustment sets (pooled row only) |
//! | `effect_dr_nospill` | the competent effect without the neighbour-response and bleed covariates (pooled row only) |
//!
//! Competence is read from identity bins, so competent and incompetent
//! receivers are different cell types by construction: the contrast conflates the
//! receptor with everything else that differs between those types (their
//! baseline responsiveness, their neighbours, their exposure). So the
//! contrast alone is no finding, and the headline stays the competent effect.
//! It is reported beside the headline, with its p: an effect that does not
//! exceed the incompetent one is not specific to the receptor, though two
//! responsive cell types can show that too.
//!
//! Every estimator's SE (`effect_dr`, `effect_ipw`, `effect_outcome`,
//! `effect_unadj`) is its no-refit delete-one-tile jackknife SE
//! ([`super::jackknife::EstimatorJackknife`]) on every row; a region row's
//! headline keeps the region jackknife ([`super::jackknife::jackknife`]).
//!
//! `effect_unadj`, `effect_ipw` and `effect_outcome` are averaged over thresholds as
//! the headline is, each by its own evidence, and read for comparison. The sensitivity fits below (the nested adjustment sets
//! and the no-spill fit) read the headline threshold alone, so a gap between
//! them and `effect_dr` can come from the threshold as well as the
//! adjustment.
//!
//! The sequential adjustment refits the competent effect adjusting for (a) section only,
//! (b) + spatial smooth, (c) + cell identity (receiver and neighbour
//! identity, cell type when given); `effect_dr` is the full set,
//! adding depth. Read left to right with `effect_unadj`, it shows how much of an
//! apparent effect each confounder group explains. The pair's own columns
//! (own ligand, spillover, bleed, niche ligand, competence) are in every
//! step.
//!
//! Exposure `T = 1{Σ_contacts ligand / size factor > τ}`. Response
//! `Y = Σ_g w_g log1p(x_g / size factor) / Σ_g |w_g|` over the pair's
//! program. Extra confounders for the pair:
//!
//! - the receiver's own ligand (bleed on the exposure side);
//! - the contact-neighbour mean response, and the neighbours' expected
//!   program counts on the receiver's own scale
//!   ([`super::response::program_columns`]): bleed on the response side, what
//!   a neighbour's transcripts add to the receiver's measurement. Bleed is a
//!   sum over contacts divided by the receiver's size factor, so it grows with
//!   the contact count, which also drives exposure, and shrinks with the
//!   receiver's depth; a neighbour mean sees neither. It is built from the
//!   neighbours' identity bins and depths rather than their observed counts,
//!   which carry their own response to shared senders;
//! - the mean ligand of second-order neighbours (contacts of contacts), a
//!   proxy of a niche that drives both ligand and response at a few contact
//!   lengths, finer than the spatial smooth can follow. Under contact-only
//!   signalling it is no exposure itself;
//! - competence.
//!
//! The two response-side columns enter the outcome model; the propensity is
//! the ligand's, one per threshold, shared by its pairs and every response
//! ([`super::fits::ThresholdFits`]).
//!
//! Neighbours share senders with the receiver, so their response is partly
//! downstream of the same exposure and adjusting for it can attenuate a
//! real effect; `effect_dr_nospill` drops both response-side bleed
//! columns as a sensitivity check. One fit serves the pooled row and one
//! row per section: a section's estimate is the same estimator summed over
//! that section's receivers.
//!
//! Inference across pairs ([`super::report::report`]) runs once every pair is in: see
//! there for the p-values, co-expression's local fdr and the warnings.
//!
//! **Choices averaged, not asked for.** Where the analysis has a choice
//! with no right answer it makes each and averages the estimates by
//! Rubin's rules ([`super::averaging::combine`]), so the spread between
//! the choices widens the interval instead of a setting picking one:
//!
//! - competence, the share of an identity bin that must detect the receptor,
//!   over [`super::options::COMPETENCE_GRID`]. Competence is a property of
//!   identity bins (cell types), not of single receivers, so the competent
//!   effect compares exposed with unexposed receivers among the cell types that
//!   carry the receptor; the grid moves the line between "carries" and "does
//!   not";
//! - the program's weighting ([`PairData::reweighted`]).
//!
//! **The exposure threshold** is averaged too, differently. Each threshold is a
//! model of how exposure acts, with its own fits, and the estimates are averaged
//! by their posterior weights under an approximate Bayes factor
//! ([`super::averaging::abf_average`]), not by Rubin's rules: thresholds are not
//! exchangeable draws, and which one the data favour is itself of interest. Each
//! estimand has its own weights. The weights read the estimates they average, so
//! the average leans toward large z-scores; the comparison with the
//! negative control, averaged the same way, guards against that.
//!
//! **Threshold–response curve.** The headline τ is chosen per pair
//! ([`super::dose::choose_threshold`]). Beside it, the competent effect
//! (pooled) at τ = 0 and at the quartiles of the positive exposures
//! ([`super::curve::curve_taus`]) with pointwise intervals and a simultaneous
//! 95% band ([`super::curve::sup_t_crit`]): how the effect grows with dose, and
//! whether the headline rests on one threshold.
//!
//! **Reading an effect** ([`super::rows::Moments`]): θ is a difference in the signed
//! mean `log1p` program, read as a mean with SD (= SE) and 95% interval,
//! and as a % change `100 (e^θ − 1)` with the delta-method SD
//! `100 e^θ SE` and the interval's endpoints mapped the same way: a ratio
//! of weighted geometric means of `1 + count / sf`, not of the counts
//! ([`super::rows::Moments`]).
//!
//! **By receiver cell type**: with named cell types
//! ([`super::tissue::Tissue::with_cell_type_names`]) each pair also gets
//! one row per type, `section` = `type:<name>`: the estimands among that
//! type's receivers, from the pooled fit.

use super::association::marginal_correlation;
use super::averaging::combine;
use super::curve::threshold_curve;
use super::dose::{eta_squared, Exposure};
use super::effects::{ScopeEffects, Sensitivity};
use super::field_methods::{field_method_results, PairExpression, Stratum, TypeLabels};
use super::fits::{indicator, LigandShare, Rows};
use super::jackknife::{jackknife, scope_tiles, Jackknife, PairFit};
use super::options::EffectOpts;
use super::response::{genes_and_weights, Response, Targets};
use super::rows::{CurvePoint, EffectRow};
use super::thresholds::{aligned, over_thresholds, thresholds};
use super::timing;
use super::tissue::{Scope, Tissue};
use legume_numeric::matrix::rand_util::mix_seed;

/// A pair's raw data on the tissue's rows.
pub struct PairData<'a> {
    pub ligand: &'a str,
    pub receptor: &'a str,
    pub ligand_counts: &'a [f64],
    pub receptor_counts: &'a [f64],
    /// `(weight, non-zero counts by row)` for each program gene.
    pub targets: &'a [(f64, &'a [(u32, f32)])],
    /// The program reweighted (hub targets down-weighted by
    /// specificity), averaged with `targets`; `None` for `targets` alone.
    pub reweighted: Option<&'a Targets<'a>>,
    pub n_removed: usize,
}

/// Rows for the pooled tissue, each section and each named receiver cell
/// type. p-values, local fdrs and warnings
/// are left empty for [`super::report::report`], which needs every pair.
///
/// With [`PairData::reweighted`], the two weightings of the program are
/// combined ([`super::thresholds::over_thresholds`]); the curve
/// describes the pair, not the weighting, and is read under `targets`.
/// Counts, co-expression, the marginal correlation and the diagnostics read
/// competence at the middle threshold of the grid.
///
/// The pair is one of its ligand's, and its propensities are its ligand's,
/// from `share`: fitted once for all of the ligand's pairs ([`LigandShare`]). `sensitivity` names the sensitivity fits run beside the headline:
/// all of them for a real pair, none for a null draw, which reports only the
/// headline and the outcome regression.
pub fn estimate_pair_shared(
    tissue: &Tissue,
    pair: &PairData<'_>,
    opts: &EffectOpts,
    share: &LigandShare,
    sensitivity: Sensitivity,
) -> anyhow::Result<Vec<EffectRow>> {
    let rows = Rows::cells(tissue).shared(share);
    estimate_on(rows, tissue, pair, opts, sensitivity)
}

/// [`estimate_pair_shared`] with every propensity fitted for the pair alone,
/// not taken from its ligand's share: the reference the shared fits are
/// tested against.
#[cfg(test)]
pub fn estimate_pair(
    tissue: &Tissue,
    pair: &PairData<'_>,
    opts: &EffectOpts,
) -> anyhow::Result<Vec<EffectRow>> {
    estimate_on(Rows::cells(tissue), tissue, pair, opts, Sensitivity::ALL)
}

fn estimate_on(
    rows: Rows<'_>,
    tissue: &Tissue,
    pair: &PairData<'_>,
    opts: &EffectOpts,
    sensitivity: Sensitivity,
) -> anyhow::Result<Vec<EffectRow>> {
    let ex = timing::time(timing::FRAME, || {
        Exposure::build(tissue, pair.ligand_counts, opts)
    });
    let comps = competence_levels(tissue, pair.receptor_counts, opts);
    let taus = thresholds(&ex, &comps, opts);
    let responses = timing::time(timing::FRAME, || pair_responses(tissue, pair));
    let fit = PairFit {
        ex: &ex,
        responses: &responses,
        levels: &comps,
        opts,
    };
    // Every row's estimators read on the tile jackknife, its replicates
    // summed in the same pass of the fits; a region row's headline keeps its
    // own, below.
    let tiles = scope_tiles(tissue, rows);
    let jack_rows = Rows {
        jackknife: Some(&tiles),
        ..rows
    };
    let mut eff = over_thresholds(jack_rows, &fit, &taus, sensitivity)?;
    for ((e, j), (_, scope)) in eff
        .scopes
        .iter_mut()
        .zip(&eff.jackknife)
        .zip(&tissue.scopes)
    {
        j.apply(e, !matches!(scope, Scope::Region(_)));
    }
    let mut jacks = vec![Jackknife::NONE; tissue.scopes.len()];
    for (k, (_, scope)) in tissue.scopes.iter().enumerate() {
        let e = &mut eff.scopes[k];
        // every region row, whatever its p: its SE is widened wherever the
        // jackknife finds more error, not only where a 5% call could turn
        if matches!(scope, Scope::Region(_)) {
            jacks[k] = timing::time(timing::JACKKNIFE, || {
                jackknife(rows, tissue, &tissue.scope_rows[k], &fit)
            })?;
            jacks[k].widen(e);
        }
    }
    let mut curve = Some(threshold_curve(
        tissue.cf.n_clusters(),
        &taus,
        &eff.points,
        mix_seed(opts.seed, 0xc0_ffee),
    ));
    let reads = PairReads::new(
        tissue,
        None,
        pair,
        (&ex, &responses),
        &comps[comps.len() / 2],
    );
    let mut rows = Vec::with_capacity(tissue.scopes.len());
    let scopes = tissue.scopes.iter().zip(&tissue.scope_rows);
    for ((((label, scope), inside_rows), e), jack) in scopes.zip(eff.scopes).zip(jacks) {
        let curve = if *scope == Scope::All {
            curve.take().unwrap_or_default()
        } else {
            Vec::new()
        };
        rows.push(EffectRow {
            jackknife: jack,
            ..reads.row(label, receiver_type_of(scope), inside_rows, e, curve)
        });
    }
    Ok(rows)
}

/// The pair's response per weighting of its program: one joint build when the
/// reweighted program lies on the same genes, else one build each.
/// Each receiver's receptor competence at each level of the grid, from
/// its `receptor_counts`. Under `--link-community` a row outside the
/// community is never a competent receiver: it is out of every fold and
/// scope already, and so out of the curve's threshold grid too.
pub(super) fn competence_levels(
    tissue: &Tissue,
    receptor_counts: &[f64],
    opts: &EffectOpts,
) -> Vec<Vec<bool>> {
    let detected: Vec<bool> = receptor_counts.iter().map(|&r| r > 0.0).collect();
    let mut levels =
        super::contacts::competence_grid(&tissue.identity_bin, &detected, opts.competences);
    if let Some(inside_of_row) = tissue.rows_in_community() {
        for level in &mut levels {
            for (competent, &inside) in level.iter_mut().zip(inside_of_row) {
                *competent &= inside;
            }
        }
    }
    levels
}

fn pair_responses(tissue: &Tissue, pair: &PairData<'_>) -> Vec<Response> {
    match pair.reweighted.and_then(|b| aligned(pair.targets, b)) {
        Some(wb) => {
            let (genes, wa) = genes_and_weights(pair.targets);
            Response::build_many(tissue, &genes, &[wa, wb])
        }
        None => std::iter::once(pair.targets)
            .chain(pair.reweighted)
            .map(|p| Response::build(tissue, p))
            .collect(),
    }
}

/// What every table line of one pair reads: the pair, its exposure and
/// responses, and the stratum's contacts and cell types every method is
/// estimated with.
struct PairReads<'a> {
    tissue: &'a Tissue,
    /// The contacts the exposure is summed over: the tissue's, or a link
    /// community's or cell-type stratum's own.
    exposure_contacts: &'a super::contacts::Contacts,
    /// A cell-type stratum's (sender, receiver) type codes, the sender
    /// `None` for any; `None` otherwise ([`Stratum`]).
    sender_receiver_type_pair: Option<(Option<u32>, u32)>,
    /// The pair's ligand and receptor as the field methods read them.
    expression: PairExpression,
    /// The cell types the CellPhoneDB test reads.
    cell_types: TypeLabels<'a>,
    pair: &'a PairData<'a>,
    ex: &'a Exposure,
    responses: &'a [Response],
    log_dose: Vec<f64>,
    /// Competence at the middle threshold of the grid.
    competent: &'a [bool],
}

impl<'a> PairReads<'a> {
    /// What every line of `pair` reads, with its exposure `ex` and its
    /// `responses`, on the stratum `community` (the tissue's own, or the
    /// community it has entered, for `None`), `competent` its competent
    /// receivers.
    fn new(
        tissue: &'a Tissue,
        community: Option<&'a super::link_community_scope::CommunityScope>,
        pair: &'a PairData<'a>,
        (ex, responses): (&'a Exposure, &'a [Response]),
        competent: &'a [bool],
    ) -> Self {
        let community = community.or(tissue.community.as_ref());
        Self {
            tissue,
            exposure_contacts: community
                .map_or(tissue.exposure_contacts(), |c| &c.exposure_contacts),
            sender_receiver_type_pair: community.and_then(|c| c.sender_receiver_type_pair),
            expression: PairExpression::new(tissue, pair.ligand_counts, pair.receptor_counts),
            cell_types: TypeLabels::of(tissue),
            pair,
            ex,
            responses,
            log_dose: ex.dose.iter().map(|d| d.ln_1p()).collect(),
            competent,
        }
    }

    /// The table line of the stratum whose receivers are `inside_rows` (all
    /// of type `receiver_type` on a receiver type's line), every method
    /// estimated on it, its local fdrs left empty.
    fn row(
        &self,
        label: &str,
        receiver_type: Option<u32>,
        inside_rows: &[u32],
        e: ScopeEffects,
        curve: Vec<CurvePoint>,
    ) -> EffectRow {
        let (tissue, pair, ex) = (self.tissue, self.pair, self.ex);
        let comp: Vec<u32> = inside_rows
            .iter()
            .copied()
            .filter(|&i| self.competent[i as usize])
            .collect();
        let stratum = Stratum {
            receiver_rows: inside_rows,
            exposure_contacts: self.exposure_contacts,
            // a cell-type stratum's own pair, else the line's receiver type
            sender_receiver_type_pair: self
                .sender_receiver_type_pair
                .or(receiver_type.map(|t| (None, t))),
        };
        let field_methods =
            field_method_results(tissue, &stratum, &self.expression, &self.cell_types);
        let marginal_cor = combine(
            &self
                .responses
                .iter()
                .map(|r| marginal_correlation(&r.y, &self.log_dose, &comp, &tissue.cf))
                .collect::<Vec<_>>(),
        );
        // How far neighbour identity explains the exposure, at the threshold
        // the average leans on.
        let eta2 = eta_squared(
            &tissue.neighbour_bin,
            &indicator(&ex.leaned_on(e.abf)),
            inside_rows,
        );
        EffectRow {
            section: label.into(),
            ligand: pair.ligand.into(),
            receptor: pair.receptor.into(),
            n_targets: pair.targets.len(),
            n_removed: pair.n_removed,
            n_receivers: inside_rows.len(),
            n_competent: comp.len(),
            n_exposed: inside_rows.iter().filter(|&&i| ex.t[i as usize]).count(),
            threshold: ex.tau,
            marginal_cor,
            n_competent_bins: self.identity_bins(inside_rows, true),
            n_incompetent_bins: self.identity_bins(inside_rows, false),
            curve,
            ..EffectRow::pending(e, field_methods, eta2)
        }
    }

    /// How many identity bins the rows on this `side` of competence fall in.
    fn identity_bins(&self, inside_rows: &[u32], side: bool) -> usize {
        let set: std::collections::HashSet<usize> = inside_rows
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| self.competent[i] == side)
            .map(|i| self.tissue.identity_bin[i])
            .collect();
        set.len()
    }
}

/// The row regular `lra` writes for one stratum of a pair ([`PairReads::row`]):
/// the pair read on the stratum `(scope, inside_rows)`: its receivers' rows
/// `inside_rows`, and its scope (the tissue's own contacts for `None`), with its exposure `ex` (through the
/// stratum's links), its responses, its
/// competent receivers `competent` and the stratum's fitted effects `e`, as
/// the stratum's pooled (`all`) row; its p-values and local fdrs left for
/// [`super::report::report`]. What `lra simulate` reports per stratum, so
/// its rows are regular `lra` rows.
pub(super) fn stratum_row(
    tissue: &Tissue,
    (scope, inside_rows): (Option<&super::link_community_scope::CommunityScope>, &[u32]),
    pair: &PairData<'_>,
    ex: &Exposure,
    responses: &[Response],
    competent: &[bool],
    e: ScopeEffects,
) -> EffectRow {
    PairReads::new(tissue, scope, pair, (ex, responses), competent).row(
        super::tissue::ALL_SECTIONS,
        None,
        inside_rows,
        e,
        Vec::new(),
    )
}

/// The receiver cell type of a scope's line: its type for a receiver type's
/// line (`type:X`), else none.
fn receiver_type_of(scope: &Scope) -> Option<u32> {
    match *scope {
        Scope::CellType(t) => Some(t),
        Scope::All | Scope::Section(_) | Scope::Region(_) => None,
    }
}
