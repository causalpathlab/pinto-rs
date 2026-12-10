//! One ligand-receptor pair: exposure, response, and every estimand.
//!
//! | Column | Estimand |
//! |---|---|
//! | `cellphonedb_score`, `spatialdm_moran_i`, `niches_contact_score`, `coexpression_log_odds` | the field methods on the same stratum's cells (co-expression of ligand and receptor, not an effect; [`super::field_methods`]), each with its method's `cellphonedb_se`, `_df`, `_p` (`spatialdm_`, `niches_`, `coexpression_` likewise): CellPhoneDB's mean and permutation p (a line other than a type pair's: its pair of smallest p, uncorrected), SpatialDM's global Moran's I and z-score p, NICHES's neighbourhood-to-cell value averaged over the receivers (no p), pinto's co-expression log odds; only `coexpression_` has an SE |
//! | `cellphonedb_resp_score`, `spatialdm_resp_moran_i`, `niches_resp_contact_score`, `coexpression_resp_log_odds` | the same methods reading the receivers' response (the program's own weighting) in the receptor's place, on the receivers that can respond (lra's competent ones) and their senders: adapted methods, not the published ones (`--field-methods-read response`, the default; [`super::field_methods::field_method_forms`]), each with its `_resp_se`, `_resp_df`, `_resp_p`; ligand in contact with the program, not an effect, confounded as `effect_unadj` is |
//! | `marginal_cor` | Pearson correlation of the response and `log1p` contact ligand over competent receivers, on its own scale (association) |
//! | `effect_unadj` | the unadjusted difference: mean response of the exposed minus mean response of the unexposed, over competent receivers, every receiver weighted 1 and nothing adjusted for (association) |
//! | `effect_ipw` | the competent effect by overlap weights alone, no outcome model: the Hájek overlap-weighted contrast (exposed weighted `1 − e`, unexposed `e`, normalized within each arm), the overlap population's (ATO) effect as `effect_dr`'s, despite its name not inverse-probability weighting; consistent if the propensity is right; with `_se`, `_lo`, `_hi`, `_df`, `_p` |
//! | `effect_outcome` | the competent effect by the outcome regression alone, averaged under the overlap weights, no residual correction; consistent if the outcome model is right; with `_se`, `_lo`, `_hi`, `_df`, `_p` |
//! | `effect_dr` | the competent effect doubly robust: both combined, the augmented overlap-weighted effect where the receptor is expressed, consistent if either the outcome model or the propensity is right; the negative control and contrasts below are its |
//! | `tau_top`, `tau_top_weight` | the threshold the average over thresholds leans on most, and its weight |
//! | `effect_dr_incompetent` | the incompetent effect: the same where it is not; a negative control, ≈ 0 |
//! | `effect_dr_contrast` | the contrast: competent effect − incompetent effect at each threshold, averaged over thresholds by its own weights (so not the difference of the two averaged columns); a contrast between cell types, not only between receptor states (below) |
//! | `effect_dr_{section,spatial,identity}` | the competent effect under nested adjustment sets (pooled row only) |
//! | `effect_dr_nospill` | the competent effect without the neighbour-response and bleed covariates (pooled row only) |
//!
//! Competence is read from identity bins, so competent and incompetent
//! receivers are different cell types by construction: the contrast conflates the
//! receptor with everything else that differs between those types (their
//! baseline responsiveness, their neighbours, their exposure). So the
//! contrast alone is no finding of a receptor effect. It is reported beside
//! the competent effect, with its p: an effect that does not exceed the
//! incompetent one is not specific to the receptor, though two responsive
//! cell types can show that too.
//!
//! Every estimator is reported side by side, none above another, every one
//! averaged over the exposure thresholds, and the reader chooses.
//!
//! Every estimator's SE (`effect_dr`, `effect_ipw`, `effect_outcome`,
//! `effect_unadj`, and the contrasts) is its delete-one-tile jackknife SE
//! ([`super::jackknife::EstimatorJackknife`]) on every row. "No refit"
//! means no full refit: every replicate carries the propensity's
//! infinitesimal-jackknife shift and the outcome ridge's exact
//! leave-tile-out coefficient shift. Where an estimate had an SE but some
//! tile deletion leaves its jackknife undefined, its SE is NaN and the row's
//! warnings say so. A region row's `effect_dr`, `effect_dr_contrast` and
//! `effect_dr_vs_rest` take the larger of that SE and their clustered one,
//! and under `--region-jackknife refit` are widened further by the
//! refitting jackknife ([`super::jackknife::region_refit_jackknife`]).
//!
//! `effect_unadj`, `effect_ipw` and `effect_outcome` are averaged over
//! thresholds as `effect_dr` is, each by its own evidence. The sensitivity
//! fits below (the nested adjustment sets and the no-spill fit) read the
//! pair's own threshold alone, so a gap between them and `effect_dr` can
//! come from the threshold as well as the adjustment.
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
//! **Threshold–response curve.** The pair's own τ (`exposure_threshold`) is
//! chosen per pair over the
//! doses of the receivers its arms are counted on, the stratum's receivers
//! competent at the middle competence threshold
//! ([`super::thresholds::pair_exposure`]). Beside it, the competent effect
//! (pooled) at τ = 0 and at the quartiles of those receivers' positive doses
//! ([`super::curve::curve_taus`]) with pointwise intervals and a simultaneous
//! 95% band ([`super::curve::sup_t_crit`]), each point one analysis (the
//! plain program at the middle competence threshold): how the effect grows
//! with dose, and whether the average over thresholds rests on one.
//!
//! **Reading an effect**: θ is a difference in the signed mean `log1p`
//! program, written with its SE, df, p and 95% interval (`_lo`, `_hi`);
//! a reader shows it as a % change `100 (e^θ − 1)`, the interval's
//! endpoints mapped the same way: a ratio of weighted geometric means of
//! `1 + count / sf`, not of the counts ([`super::rows::Moments`]).
//!
//! **By receiver cell type**: with named cell types
//! ([`super::tissue::Tissue::with_cell_type_names`]) each pair also gets
//! one row per type, `section` = `type:<name>`: the estimands among that
//! type's receivers, from the pooled fit.

use super::association::marginal_correlation;
use super::averaging::combine;
use super::curve::threshold_curve;
use super::dose::Exposure;
use super::effects::{ScopeEffects, Sensitivity};
use super::field_methods::{
    field_method_forms, FieldMethodResults, PairExpression, PairMethodInputs, Stratum,
    StratumInputs, SubunitCounts, TypeLabels,
};
use super::fits::{LigandShare, Rows};
use super::inference::Estimate;
use super::jackknife::{over_thresholds_jackknifed, PairFit};
use super::link_community_scope::StratumKind;
use super::options::EffectOpts;
use super::response::{genes_and_weights, Response, Targets};
use super::rows::{stratum_kind, CurvePoint, EffectRow};
use super::thresholds::{aligned, pair_exposure, thresholds};
use super::timing;
use super::tissue::{Scope, Tissue};
use legume_numeric::matrix::rand_util::{mix_seed, name_seed};

/// A pair's raw data on the tissue's rows.
pub struct PairData<'a> {
    pub ligand: &'a str,
    pub receptor: &'a str,
    pub ligand_counts: &'a [f64],
    pub receptor_counts: &'a [f64],
    /// A complex ligand's or receptor's subunits' counts, which the field
    /// methods read each.
    pub subunits: SubunitCounts<'a>,
    /// The seed of the field methods' shuffles: the pair's own under the
    /// run's seed ([`field_method_seed`]), a simulated run's its own so its
    /// replicates draw apart.
    pub shuffle_seed: u64,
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
/// from `share`: fitted once for all of the ligand's pairs ([`LigandShare`]).
/// `lines` says what the lines are for, and so what each carries
/// ([`LinesFor`]).
pub fn estimate_pair_shared(
    tissue: &Tissue,
    pair: &PairData<'_>,
    opts: &EffectOpts,
    share: &LigandShare,
    lines: LinesFor,
) -> anyhow::Result<Vec<EffectRow>> {
    let rows = Rows::cells(tissue).shared(share);
    estimate_on(rows, tissue, pair, opts, lines)
}

/// What a pair's table lines are estimated for, which decides what each
/// line carries ([`estimate_pair_shared`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinesFor {
    /// The contact-effect table: every method on every line, the
    /// sensitivity fits (the nested adjustment sets and the no-spill fit)
    /// on the pooled line, and the pooled line's threshold–response curve
    /// with its simultaneous band.
    ContactEffectTable,
    /// One null draw of `--null-permutations`: lra's estimators alone, each
    /// with its delete-one-tile jackknife SE as on the table, of which the
    /// null table holds two ([`super::null_draws::NULL_ESTIMATORS`]). No
    /// sensitivity fit, field method, `marginal_cor` or curve is read: the
    /// field methods are [`FieldMethodResults::NONE`], `marginal_cor` NaN
    /// and the curve empty.
    NullDraw,
}

impl LinesFor {
    /// The sensitivity fits run beside the main fit: all of them for the
    /// contact-effect table, none for a null draw.
    pub fn sensitivity(self) -> Sensitivity {
        match self {
            LinesFor::ContactEffectTable => Sensitivity::ALL,
            LinesFor::NullDraw => Sensitivity::NONE,
        }
    }

    /// Whether each line carries the methods beside lra's estimators (the
    /// field methods and `marginal_cor`) and the pooled line
    /// its threshold–response curve: the contact-effect table's lines alone.
    pub fn every_method(self) -> bool {
        self == LinesFor::ContactEffectTable
    }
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
    estimate_on(
        Rows::cells(tissue),
        tissue,
        pair,
        opts,
        LinesFor::ContactEffectTable,
    )
}

fn estimate_on(
    rows: Rows<'_>,
    tissue: &Tissue,
    pair: &PairData<'_>,
    opts: &EffectOpts,
    lines: LinesFor,
) -> anyhow::Result<Vec<EffectRow>> {
    let ligand_exposure = timing::time(timing::FRAME, || {
        Exposure::build(tissue, pair.ligand_counts, opts)
    });
    let comps = competence_levels(tissue, pair.receptor_counts, opts);
    let ex = pair_exposure(rows, &ligand_exposure, &comps, opts);
    let ex: &Exposure = &ex;
    let taus = thresholds(rows, ex, &comps, opts);
    let responses = timing::time(timing::FRAME, || pair_responses(tissue, pair));
    let fit = PairFit {
        ex,
        responses: &responses,
        levels: &comps,
        opts,
    };
    // Every row's estimators read on the tile jackknife, its replicates
    // summed in the same pass of the fits; every region row, whatever its
    // p, takes it as a floor (and the refits, when asked for).
    let (eff, jacks) =
        over_thresholds_jackknifed(rows, tissue, &fit, (&taus, lines.sensitivity()), |k| {
            matches!(tissue.scopes[k].1, Scope::Region(_))
        })?;
    let mut curve = lines.every_method().then(|| {
        threshold_curve(
            tissue.cf.n_clusters(),
            &taus,
            &eff.points,
            mix_seed(opts.seed, 0xc0_ffee),
        )
    });
    let reads = PairReads::new(
        tissue,
        None,
        pair,
        (ex, &responses),
        &comps[comps.len() / 2],
        lines,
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
            ..reads.row((label, *scope), inside_rows, e, curve)
        });
    }
    Ok(rows)
}

/// Each receiver's receptor competence at each level of the grid
/// ([`super::contacts::competence`]): competent when, among the tissue's
/// rows in its identity bin (every section; under `--link-community` rows
/// outside the community too), the share whose `receptor_counts` are
/// positive reaches the level. Under `--link-community` a row outside the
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

/// The pair's response per weighting of its program: one joint build when the
/// reweighted program lies on the same genes, else one build each.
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
/// competent receivers, and, for lines that carry them, what the methods
/// beside lra's estimators read (the stratum's contacts and cell types, the
/// responses).
struct PairReads<'a> {
    tissue: &'a Tissue,
    /// What the run's stratum is: `None` for the whole tissue
    /// ([`super::rows::stratum_kind`]).
    run_stratum: Option<StratumKind>,
    pair: &'a PairData<'a>,
    ex: &'a Exposure,
    /// Competence at the middle threshold of the grid.
    competent: &'a [bool],
    /// What the methods beside lra's estimators read; `None` for lines that
    /// carry lra's estimators alone ([`LinesFor::NullDraw`]).
    beside: Option<BesideEstimatorsInputs<'a>>,
}

/// What the methods a line carries beside lra's estimators read (the field
/// methods and `marginal_cor`), once per pair.
struct BesideEstimatorsInputs<'a> {
    /// The contacts the exposure is summed over: the tissue's, or a link
    /// community's or cell-type stratum's own.
    exposure_contacts: &'a super::contacts::Contacts,
    /// A cell-type stratum's (sender, receiver) type codes, the sender
    /// `None` for any; `None` otherwise ([`Stratum`]).
    sender_receiver_type_pair: Option<(Option<u32>, u32)>,
    /// The pair's ligand and receptor as the field methods read them (the
    /// response form reads the response in the receptor's place,
    /// [`Self::response_read`]).
    expression: PairExpression,
    /// The cell types CellPhoneDB reads as clusters, the seed of its
    /// shuffles (the pair's own, [`field_method_seed`]) and SpatialDM's
    /// kernel for the pair.
    method_inputs: PairMethodInputs<'a>,
    /// The pair's responses, one per weighting of its program, and
    /// `log1p` of each receiver's dose: what `marginal_cor` correlates.
    responses: &'a [Response],
    log_dose: Vec<f64>,
}

impl<'a> PairReads<'a> {
    /// What every line of `pair` reads, with its exposure `ex` and its
    /// `responses`, on the stratum `community` (the tissue's own, or the
    /// community it has entered, for `None`), `competent` its competent
    /// receivers; the methods beside lra's estimators' inputs only for
    /// `lines` that carry them ([`LinesFor::every_method`]).
    fn new(
        tissue: &'a Tissue,
        community: Option<&'a super::link_community_scope::CommunityScope>,
        pair: &'a PairData<'a>,
        (ex, responses): (&'a Exposure, &'a [Response]),
        competent: &'a [bool],
        lines: LinesFor,
    ) -> Self {
        let community = community.or(tissue.community.as_ref());
        let beside = lines.every_method().then(|| {
            let expression = PairExpression::new(
                tissue,
                (pair.ligand_counts, pair.receptor_counts),
                pair.subunits,
            );
            BesideEstimatorsInputs {
                exposure_contacts: community
                    .map_or(tissue.exposure_contacts(), |c| &c.exposure_contacts),
                sender_receiver_type_pair: community.and_then(
                    super::link_community_scope::CommunityScope::sender_receiver_type_pair,
                ),
                expression,
                method_inputs: PairMethodInputs {
                    labels: TypeLabels::of(tissue),
                    seed: pair.shuffle_seed,
                    kernel: tissue.field_methods.kernel(pair.ligand, pair.receptor),
                },
                responses,
                log_dose: ex.dose.iter().map(|d| d.ln_1p()).collect(),
            }
        });
        Self {
            tissue,
            run_stratum: community.map(|c| c.kind),
            pair,
            ex,
            competent,
            beside,
        }
    }

    /// The competent receivers among `inside_rows`.
    fn competent_of(&self, inside_rows: &[u32]) -> Vec<u32> {
        (inside_rows.iter().copied())
            .filter(|&i| self.competent[i as usize])
            .collect()
    }

    /// The table line of scope `scope`, labelled `label`, whose receivers
    /// are `inside_rows` (all of one type on a receiving type's line), every
    /// method [`LinesFor`] asks for estimated on it, its local fdrs left
    /// empty; its `stratum_kind` named by the run's stratum and the scope
    /// ([`super::rows::stratum_kind`]).
    fn row(
        &self,
        (label, scope): (&str, Scope),
        inside_rows: &[u32],
        e: ScopeEffects,
        curve: Vec<CurvePoint>,
    ) -> EffectRow {
        let (pair, ex) = (self.pair, self.ex);
        let comp = self.competent_of(inside_rows);
        let (field_methods, field_methods_response, marginal_cor) = match &self.beside {
            Some(beside) => beside.methods(self, receiver_type_of(&scope), inside_rows, &comp),
            None => (
                FieldMethodResults::NONE,
                FieldMethodResults::NONE,
                Estimate::nan(0, 0),
            ),
        };
        EffectRow {
            section: label.into(),
            stratum_kind: stratum_kind(self.run_stratum, scope),
            ligand: pair.ligand.into(),
            receptor: pair.receptor.into(),
            n_targets: pair.targets.len(),
            n_removed: pair.n_removed,
            n_receivers: inside_rows.len(),
            n_competent: comp.len(),
            n_exposed: inside_rows.iter().filter(|&&i| ex.t[i as usize]).count(),
            threshold: ex.tau,
            marginal_cor,
            curve,
            field_methods_response,
            ..EffectRow::pending(e, field_methods)
        }
    }
}

impl BesideEstimatorsInputs<'_> {
    /// The response the field methods' response form reads, the program's
    /// own weighting (`responses[0]`); `None` where the run does not read
    /// that form ([`super::field_methods::FieldMethodsRead`]). It is read on
    /// the receivers that can respond ([`field_method_forms`]).
    fn response_read(&self, tissue: &Tissue) -> Option<&[f64]> {
        (tissue.field_methods.read.response).then(|| &*self.responses[0].y)
    }

    /// The stratum whose receivers are `inside_rows`, all of type
    /// `receiver_type` on a receiver type's line.
    fn stratum<'s>(&'s self, receiver_type: Option<u32>, inside_rows: &'s [u32]) -> Stratum<'s> {
        Stratum {
            receiver_rows: inside_rows,
            exposure_contacts: self.exposure_contacts,
            // a cell-type stratum's own pair, else the line's receiver type
            sender_receiver_type_pair: self
                .sender_receiver_type_pair
                .or(receiver_type.map(|t| (None, t))),
        }
    }

    /// The methods a line of `pair` carries beside lra's estimators, on the
    /// stratum whose receivers are `inside_rows` (all of type
    /// `receiver_type` on a receiver type's line; `comp` the competent
    /// ones): the field methods on the receptor and on the response, each
    /// `NONE` where the run does not read it, and `marginal_cor` (combined
    /// over the program's weightings).
    fn methods(
        &self,
        pair: &PairReads<'_>,
        receiver_type: Option<u32>,
        inside_rows: &[u32],
        comp: &[u32],
    ) -> (FieldMethodResults, FieldMethodResults, Estimate) {
        let tissue = pair.tissue;
        let stratum = self.stratum(receiver_type, inside_rows);
        let inputs = &self.method_inputs;
        let (field_methods, field_methods_response) = field_method_forms(
            tissue,
            &stratum,
            &self.expression,
            (
                tissue.field_methods.read.receptor,
                self.response_read(tissue).map(|y| (y, comp)),
            ),
            inputs,
        );
        let marginal_cor = combine(
            &self
                .responses
                .iter()
                .map(|r| marginal_correlation(&r.y, &self.log_dose, comp, &tissue.cf))
                .collect::<Vec<_>>(),
        );
        (field_methods, field_methods_response, marginal_cor)
    }
}

/// The seed of a pair's field-method shuffles under the run's `seed`: its
/// names' ([`name_seed`]), so a pair draws the same shuffles whatever else
/// a run holds and in whatever order its pairs run.
pub(super) fn field_method_seed(seed: u64, ligand: &str, receptor: &str) -> u64 {
    name_seed(seed, &format!("{ligand}\0{receptor}"))
}

/// The row regular `lra` writes for one stratum of a pair ([`PairReads::row`]):
/// the pair read on the stratum `(line, stratum, inside_rows)`: its line's
/// `section` label and scope (`all`, [`Scope::All`], for a stratum's pooled
/// row; `region:<name>`, [`Scope::Region`], for a region's row of the
/// pooled fit), the stratum (the tissue's own contacts for `None`), and its
/// receivers' rows `inside_rows`, with its exposure `ex` (through the
/// stratum's links), its responses, its competent receivers `competent` and
/// the stratum's fitted effects with their tile-jackknife record
/// `(e, jackknife)`, as [`estimate_pair_shared`] attaches each line's; its
/// p-values and local fdrs left for [`super::report::report`]. What
/// `lra simulate` reports per stratum, so its rows are regular `lra` rows.
/// What its field methods read is handed to `inputs`, when given, with the
/// row (`lra simulate --export`).
pub(super) fn stratum_row(
    tissue: &Tissue,
    (line, stratum, inside_rows): (
        (&str, Scope),
        Option<&super::link_community_scope::CommunityScope>,
        &[u32],
    ),
    pair: &PairData<'_>,
    (ex, responses): (&Exposure, &[Response]),
    competent: &[bool],
    (e, jackknife): (ScopeEffects, super::jackknife::Jackknife),
    inputs: Option<InputsSink<'_>>,
) -> EffectRow {
    let reads = PairReads::new(
        tissue,
        stratum,
        pair,
        (ex, responses),
        competent,
        LinesFor::ContactEffectTable,
    );
    let row = EffectRow {
        jackknife,
        ..reads.row(line, inside_rows, e, Vec::new())
    };
    if let (Some(sink), Some(b)) = (inputs, reads.beside.as_ref()) {
        let stratum = b.stratum(receiver_type_of(&line.1), inside_rows);
        let comp = reads.competent_of(inside_rows);
        let expression = (
            &b.expression,
            b.response_read(tissue).map(|y| (y, &comp[..])),
        );
        sink(
            &StratumInputs::new(tissue, &stratum, expression, &b.method_inputs),
            &row,
        );
    }
    row
}

/// Where [`stratum_row`] hands what a stratum's field methods read, with
/// its row.
pub(super) type InputsSink<'s> = &'s mut dyn FnMut(&StratumInputs<'_>, &EffectRow);

/// The receiver cell type of a scope's line: its type for a receiver type's
/// line (`type:X`), else none.
fn receiver_type_of(scope: &Scope) -> Option<u32> {
    match *scope {
        Scope::CellType(t) => Some(t),
        Scope::All | Scope::Section(_) | Scope::Region(_) => None,
    }
}
