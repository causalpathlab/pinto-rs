//! Writing the `lra` and `lra-simulate` tables.

use super::columns::Columns;
use crate::lr_activity::ligand_effect::field_methods::{FieldMethodsRead, METHOD_COLUMNS};
use crate::lr_activity::ligand_effect::null_draws::NullRow;
use crate::lr_activity::ligand_effect::propensity_coefficients::{
    PropensityCoefficients, PropensityFit,
};
use crate::lr_activity::ligand_effect::rows::{CurvePoint, EffectRow};
use crate::lr_activity::ligand_effect::simulate::{GroupKind, SimRow, StratumRead};

/// The `q_scope` of a table of every pair. The column (named when tables
/// carried BH q-values) names the pairs co-expression's local fdr is fitted
/// over.
pub const Q_SCOPE_ALL: &str = "all pairs";

/// Refused: a contact-effect table made before 0.17.16, with BH q-values
/// and verdicts (it has `effect_dr_q`, or `effect_q` before 0.17.5), read
/// by its column names: its q is not an lfdr, and it lacks the p-values the
/// viewer reads. The caller names the table.
/// `coexpression_lfdr` as tables before 0.17.44 named it, when the columns were
/// renamed and every method given the same four.
pub const COEXPRESSION_LFDR_BEFORE_0_17_44: &str = "coexpr_lfdr";

pub fn refuse_q_value_columns<'a>(mut names: impl Iterator<Item = &'a str>) -> anyhow::Result<()> {
    anyhow::ensure!(
        !names.any(|n| n == "effect_dr_q" || n == "effect_q"),
        "made by a pinto lra before 0.17.16, which reported BH q-values and \
         verdicts; rerun pinto lra (to a new --out, or with this table removed)"
    );
    Ok(())
}

/// `{out}.lra.parquet`: one row per pair and section (`all` for the pooled
/// row). `stratum_kind`, right after `section`, says what the line's
/// stratum is, outer level first, comma separated
/// ([`crate::lr_activity::ligand_effect::rows::stratum_kind`]): on the whole
/// tissue `whole` (the pooled line), `section`, `region`, `receiver_type`
/// (a `type:<name>` line); on a link community `link_community`,
/// `link_community,section`, `link_community,region`,
/// `link_community,receiver_type`; on a cell-type stratum of one receiving
/// type over any sender `receiver_type`, `receiver_type,section`,
/// `receiver_type,region`; on a sending -> receiving type pair `type_pair`,
/// `type_pair,section`, `type_pair,region`. Each run's table carries it,
/// and so do the tables collected from them, merged shards' tables, the
/// null draws' ([`write_null`]) and `lra simulate`'s by-stratum table
/// ([`write_sim_strata`]).
/// `q_scope` says which pairs co-expression's local fdr was fitted over:
/// [`Q_SCOPE_ALL`], or a `--only` subset. Every line carries every field
/// method estimated on its stratum ([`field_method_columns`]).
///
/// Every method is written alike ([`Columns::method`]): its statistic,
/// `_se`, `_df` and `_p`. lra's estimators (`effect_dr`, `effect_outcome`,
/// `effect_ipw`, `effect_unadj`, `effect_dr_contrast`, `effect_dr_vs_rest`)
/// carry their delete-one-tile jackknife SE
/// ([`crate::lr_activity::ligand_effect::jackknife::EstimatorJackknife`])
/// where every replicate is estimable, else NaN, flagged in `warnings`; on
/// a region row `effect_dr`, `effect_dr_contrast` and `effect_dr_vs_rest`
/// take the larger of it and their clustered SE, widened further under
/// `--region-jackknife refit`. `jackknife_ratio` and
/// `jackknife_vs_rest_ratio` are `effect_dr_se` and `effect_dr_vs_rest_se`
/// over their SE before the jackknife (Rubin's rules and the threshold
/// mixture, fits taken as known), on every line; `jackknife_tiles` the tiles
/// it deleted. `effect_dr_incompetent` keeps its clustered SE;
/// `marginal_cor` its tile-clustered SE
/// ([`crate::lr_activity::ligand_effect::association::marginal_correlation`]),
/// each with a two-sided p on the t reference with its df. `effect_ipw` is
/// the Hájek overlap-weighted contrast (exposed weighted `1 − e`, unexposed
/// `e`, normalized within each arm): the overlap population's (ATO) effect,
/// not inverse-probability weighting despite its name.
///
/// `warnings` names, by column, each estimator of the competent effect
/// without an estimate and why, and each estimator the tile jackknife left
/// without an SE ([`crate::lr_activity::ligand_effect::report::report`]).
pub fn write_effects(
    path: &str,
    rows: &[EffectRow],
    q_scope: &str,
    read: FieldMethodsRead,
) -> anyhow::Result<()> {
    let mut c = Columns::new(rows);
    effect_columns(&mut c, read);
    c.s("q_scope", |_| q_scope);
    c.write(path)
}

/// A table row that carries an effect row ([`effect_columns`]).
pub(super) trait CarriesEffect {
    fn effect(&self) -> &EffectRow;
}

impl CarriesEffect for EffectRow {
    fn effect(&self) -> &EffectRow {
        self
    }
}

/// The columns of an effect row, as [`write_effects`] writes them; with
/// every field method's after them in each form `read`
/// ([`field_method_columns`]).
pub(super) fn effect_columns<'r, T: CarriesEffect>(c: &mut Columns<'r, T>, read: FieldMethodsRead) {
    c.s("section", |x| &x.effect().section)
        .s("stratum_kind", |x| &x.effect().stratum_kind)
        .s("ligand", |x| &x.effect().ligand)
        .s("receptor", |x| &x.effect().receptor)
        .i("n_targets", |x| x.effect().n_targets)
        .i("n_targets_removed", |x| x.effect().n_removed)
        .i("n_receivers", |x| x.effect().n_receivers)
        .i("n_competent", |x| x.effect().n_competent)
        .i("n_exposed", |x| x.effect().n_exposed)
        .f("exposure_threshold", |x| x.effect().threshold)
        .method("marginal_cor", |x| x.effect().marginal_cor)
        .method("effect_unadj", |x| x.effect().effects.unadj)
        .method("effect_ipw", |x| x.effect().effects.ipw)
        .method("effect_outcome", |x| x.effect().effects.outcome)
        .method("effect_dr", |x| x.effect().effects.competent);
    for form in read.forms() {
        c.f(&form.column("coexpression_lfdr"), move |x| {
            x.effect().coexpression_lfdr_in(form)
        });
    }
    c.est("effect_dr_section", |x| x.effect().effects.steps[0])
        .est("effect_dr_spatial", |x| x.effect().effects.steps[1])
        .est("effect_dr_identity", |x| x.effect().effects.steps[2])
        .est("effect_dr_nospill", |x| x.effect().effects.nospill)
        .method("effect_dr_incompetent", |x| x.effect().effects.incompetent)
        .method("effect_dr_contrast", |x| x.effect().effects.effect)
        .method("effect_dr_vs_rest", |x| x.effect().effects.versus_rest)
        .f("jackknife_ratio", |x| x.effect().jackknife.competent)
        .f("jackknife_vs_rest_ratio", |x| {
            x.effect().jackknife.versus_rest
        })
        .i("jackknife_tiles", |x| x.effect().jackknife.replicates)
        .f("tau_top", |x| x.effect().effects.abf.top_tau)
        .f("tau_top_weight", |x| x.effect().effects.abf.top_weight)
        .s("warnings", |x| &x.effect().warnings)
        .f("effect_dr_lo", |x| {
            x.effect().effects.competent.interval().0
        })
        .f("effect_dr_hi", |x| {
            x.effect().effects.competent.interval().1
        })
        .f("effect_ipw_lo", |x| x.effect().effects.ipw.interval().0)
        .f("effect_ipw_hi", |x| x.effect().effects.ipw.interval().1)
        .f("effect_outcome_lo", |x| {
            x.effect().effects.outcome.interval().0
        })
        .f("effect_outcome_hi", |x| {
            x.effect().effects.outcome.interval().1
        });
    field_method_columns(c, read, |x| x.effect());
}

/// Every field method's columns, read off each line's results by `of`
/// ([`crate::lr_activity::ligand_effect::field_methods`]): each method's
/// statistic, standard error, its degrees of freedom and its one-sided p,
/// in f64 so a small p keeps its digits for a `-log10 p`; and the cluster
/// pairs CellPhoneDB tested. Every method has the same four columns, so
/// one long-form melt reads them all; a method without a sampling SE has
/// its `_se` and `_df` NaN by definition, on every line, not a failure to
/// compute them. Each reads the line's stratum's cells (its receivers and
/// their senders) as its whole input: in the published form the ligand and
/// receptor alone, never the response; in the response form (the `_resp`
/// columns) the ligand and the response in the receptor's place.
/// - `cellphonedb_score`, `cellphonedb_p`: CellPhoneDB's mean
///   `(m_L(A) + m_R(B)) / 2` and its permutation p (1000 shuffles of the
///   cell-type labels; no +1, so it can be 0), detection over 10% in each
///   cluster, as CellPhoneDB 5 computes them. On a sender type → receiver
///   type line, its own pair: CellPhoneDB's result. On any other line,
///   pinto's reduction: the pair of smallest p among those it holds (the
///   larger mean among equal p), uncorrected, so not a calibrated p for
///   the line; `cellphonedb_type_pairs_tested` counts the pairs that
///   passed the detection rule (p = 1 where none did). NaN without cell
///   types;
/// - `spatialdm_moran_i`, `spatialdm_p`: SpatialDM's global bivariate
///   Moran's I and its z-score p (SpatialDM 0.3.1, `method='z-score'`),
///   its kernel and length scale as the manifest records them
///   (`field_methods`);
/// - `niches_contact_score` (`niches_p` NaN by definition): NICHES's
///   neighbourhood-to-cell value (receptor times the mean ligand over
///   the receiver's 4 mutual nearest neighbours and itself), averaged
///   over the line's receivers, the average pinto's; NICHES has no test;
/// - `coexpression_log_odds`, `coexpression_se`, `coexpression_df`,
///   `coexpression_p`: pinto's own, the Jeffreys log odds of ligand
///   detected in the sender and receptor in the receiver over the
///   contacts, its SE tile-clustered, its p on t; the one field method
///   with a sampling SE.
///
/// Each in the forms `read`: reading the receptor, the published methods,
/// under these names; reading the response, the adapted methods, under the
/// same names with `_resp` after the method's ([`FieldMethodsForm::column`](crate::lr_activity::ligand_effect::field_methods::FieldMethodsForm::column):
/// `cellphonedb_resp_score`, `cellphonedb_resp_se`, ...).
pub(super) fn field_method_columns<'r, T>(
    c: &mut Columns<'r, T>,
    read: FieldMethodsRead,
    of: fn(&T) -> &EffectRow,
) {
    for form in read.forms() {
        for (method, statistic, pick) in METHOD_COLUMNS {
            c.method_result((&form.method(method), &form.column(statistic)), move |x| {
                pick(of(x).field_methods_in(form))
            });
        }
        c.i(&form.column("cellphonedb_type_pairs_tested"), move |x| {
            of(x).field_methods_in(form).cellphonedb_type_pairs_tested
        });
    }
}

/// `{table}.null.parquet` ([`super::null_beside`]): one row per pair,
/// section, null draw and estimator, with the estimate under that draw,
/// its jackknife SE, df and two-sided p. `section` and `stratum_kind` are
/// those of the table line it is the null of. `estimator` names it as
/// [`crate::lr_activity::ligand_effect::null_draws::NULL_ESTIMATORS`] does:
/// `dr` is the table's `effect_dr`, `outcome` its `effect_outcome`.
pub fn write_null(path: &str, rows: &[NullRow]) -> anyhow::Result<()> {
    let mut c = Columns::new(rows);
    c.s("section", |r| &r.section)
        .s("stratum_kind", |r| &r.stratum_kind)
        .s("ligand", |r| &r.ligand)
        .s("receptor", |r| &r.receptor)
        .s("null", |r| &r.null)
        .i("draw", |r| r.draw as usize)
        .s("estimator", |r| &r.estimator)
        .f("estimate", |r| r.estimate.theta)
        .f("se", |r| r.estimate.se)
        .f("df", |r| r.estimate.df)
        .d("p", |r| r.estimate.p());
    c.write(path)
}

/// `{out}.lra.thresholds.parquet`: each pair's pooled effect at each
/// exposure threshold, one row per pair and threshold: `tau` and its
/// `quantile` (the share of the positive doses of the stratum's receivers
/// competent at the middle competence threshold at or below `tau`), the
/// outcome regression's effect (`effect_outcome`, its SE, df, p and
/// pointwise 95% interval; SE and df its delete-one-tile jackknife's) and
/// the doubly robust one (`effect_dr`, its cluster-robust SE, df, p and
/// pointwise interval, and the simultaneous 95% band over the pair's
/// thresholds, `band_lo`, `band_hi`).
///
/// Each point is one analysis: the plain program at the middle competence
/// threshold ([`crate::lr_activity::ligand_effect::rows::CurvePoint`]), not combined over
/// competence thresholds or program weightings, not averaged over
/// thresholds and its `effect_dr` not widened by the tile jackknife. The
/// columns are named as the contact-effect table's, but the row at its
/// `exposure_threshold` is not its `effect_dr`: that one combines every
/// analysis, averages over these thresholds and is jackknifed.
pub fn write_thresholds(path: &str, rows: &[EffectRow]) -> anyhow::Result<()> {
    let pts: Vec<(&EffectRow, &CurvePoint)> = rows
        .iter()
        .flat_map(|r| r.curve.iter().map(move |p| (r, p)))
        .collect();
    // the p columns doubles, as the contact-effect table's: a float would
    // round a p below its smallest to 0
    Columns::new(&pts)
        .s("ligand", |(r, _)| &r.ligand)
        .s("receptor", |(r, _)| &r.receptor)
        .f("tau", |(_, p)| p.tau)
        .f("quantile", |(_, p)| p.quantile)
        .f("effect_outcome", |(_, p)| p.outcome.theta)
        .f("effect_outcome_se", |(_, p)| p.outcome.se)
        .f("effect_outcome_df", |(_, p)| p.outcome.df)
        .d("effect_outcome_p", |(_, p)| p.outcome.p())
        .f("effect_outcome_lo", |(_, p)| p.outcome.interval().0)
        .f("effect_outcome_hi", |(_, p)| p.outcome.interval().1)
        .f("effect_dr", |(_, p)| p.effect.theta)
        .f("effect_dr_se", |(_, p)| p.effect.se)
        .f("effect_dr_df", |(_, p)| p.effect.df)
        .d("effect_dr_p", |(_, p)| p.effect.p())
        .f("effect_dr_lo", |(_, p)| p.lo)
        .f("effect_dr_hi", |(_, p)| p.hi)
        .f("band_lo", |(_, p)| p.band_lo)
        .f("band_hi", |(_, p)| p.band_hi)
        .write(path)
}

/// Columns of `{out}.lra-simulate.parquet` that `read_sim_runs` reads
/// back, shared by the writer and the reader.
pub(super) mod sim_cols {
    pub const EFFECT_PVE: &str = "effect_pve";
    pub const LIGAND_FIELD_PVE: &str = "ligand_field_pve";
    pub const RESPONSE_FIELD_PVE: &str = "response_field_pve";
    pub const SCALE: &str = "confound_scale";
    pub const CONFOUNDER: &str = "confounder";
    pub const SHAPE: &str = "confound_shape";
    /// `keep` or `off` ([`crate::lr_activity::ligand_effect::simulate::Composition`]);
    /// a table without it was made before the key, every run `keep`.
    pub const COMPOSITION: &str = "composition";
    /// The receptor effect's PVE and whose receptor competence was read
    /// from (`pre` or `reread`); a table without them was made before the
    /// keys, every run 0 and `pre`.
    pub const RECEPTOR_EFFECT_PVE: &str = "receptor_effect_pve";
    pub const COMPETENCE: &str = "competence";
    pub const HETEROGENEOUS: &str = "heterogeneous";
    pub const MARKER: &str = "marker";
    pub const REP: &str = "rep";
    pub const ESTIMABLE: &str = "estimable";
    pub const DOSE_RESPONSE: &str = "dose_response";
    pub const DOSE_MIDPOINT: &str = "dose_midpoint";
    pub const DOSE_ORDER: &str = "dose_order";
    /// The region code the effect was planted in; NaN where it was planted
    /// everywhere. Read when present, so older tables still read.
    pub const REGION: &str = "region";
    /// The planted region's name (`--plant-region`); empty where the effect
    /// was planted everywhere.
    pub const PLANTED_REGION: &str = "planted_region";
}

/// `{out}.lra-simulate.parquet`: one row per pair and scenario run. `truth` is
/// the contrast the estimate targets and `truth_exposed` the mean effect among
/// the truly exposed ([`super::super::simulate::SimRow`]); `estimable`
/// is 0 where the estimate was not reported. The field methods
/// ([`field_method_columns`]) come with their statistics and p, as do the
/// estimators (`effect_dr_p`, `marginal_cor_p`, `effect_unadj_p`,
/// `effect_ipw_p`, `effect_outcome_p`: doubles, computed in f64, so a p
/// below a float's smallest value is kept for a `-log10 p`). Numbers only:
/// no call is made.
///
/// Every estimator and field-method column, `truth` and `truth_exposed`
/// are the whole tissue's: its line of the by-stratum table
/// ([`write_sim_strata`]), the pooled row of regular `lra`, under the same
/// column names. The rest of that line (the nested adjustment sets'
/// `effect_dr_section`, `_spatial`, `_identity`, the no-spill fit, the
/// tile jackknife's record) is on that line alone. With a planted region, the
/// `region_*` columns are the planted region's line of the by-stratum
/// table (`section` `region:<name>`), against that region's truths:
/// `region_truth`, `region_truth_exposed`; `region_estimate`, `region_se`,
/// `region_df`, `region_p` its `effect_dr`; `region_vs_rest`,
/// `region_vs_rest_se`, `region_vs_rest_p` its `effect_dr_vs_rest`;
/// `region_jackknife_ratio`, `region_jackknife_vs_rest_ratio` its
/// `jackknife_ratio`, `jackknife_vs_rest_ratio`. Every other method on the
/// planted region (the field methods among them) is on that line alone.
/// `planted` names the region every run's effect was planted in, if one.
pub fn write_sim(
    path: &str,
    rows: &[SimRow],
    planted: Option<&str>,
    read: FieldMethodsRead,
) -> anyhow::Result<()> {
    sim_columns(rows, planted, read).write(path)
}

/// A single-scenario call's table: [`write_sim`]'s columns, then `planted`
/// (0/1), the row's label, one per row. A sweep scores each row by its p
/// columns; a row not estimable has NaN scores. Each column is read on the
/// stratum [`write_sim`] says: every method on the whole tissue, and with a
/// planted region lra's `effect_dr` on it in `region_estimate`,
/// `region_se`, `region_df` and `region_p`; every method on the planted
/// region is on its line of the by-stratum table ([`write_sim_strata`]).
pub fn write_sim_scored(
    path: &str,
    rows: &[SimRow],
    region: Option<&str>,
    planted: &[bool],
    read: FieldMethodsRead,
) -> anyhow::Result<()> {
    anyhow::ensure!(planted.len() == rows.len(), "a label per row");
    let label: Vec<usize> = planted.iter().map(|&p| usize::from(p)).collect();
    let mut c = sim_columns(rows, region, read);
    c.v("planted", label);
    c.write(path)
}

/// A simulated `lra` run: its call's planted scenario, described, and its
/// replicate ([`lra_run_of`]).
pub type LraRun = (String, usize);

/// The `lra` run a simulated pair's reads belong to in the by-stratum table
/// ([`write_sim_strata`]), where each stratum's p-values and local fdr are
/// filled over one run's pairs: its call's planted scenario (a null pair's
/// reads as its planted pairs',
/// [`crate::lr_activity::ligand_effect::simulate::Scenario::planted_pairs_scenario`])
/// and its replicate.
pub fn lra_run_of(sim: &SimRow) -> LraRun {
    let scenario = super::scenarios::describe(&sim.scenario.planted_pairs_scenario(), None);
    (scenario, sim.scenario.rep)
}

/// One run's read on one stratum, as its row of the long table
/// ([`write_sim_strata`]).
struct StratumRow<'r> {
    run: usize,
    sim: &'r SimRow,
    read: &'r StratumRead,
    /// The stratum: its `link_community` and `receiver_type`, as regular
    /// stratified `lra`'s long tables key them (`sender_type` is any).
    keys: [String; 2],
    planted: Option<bool>,
    /// The read's row with its p-values and local fdr filled.
    effect: EffectRow,
}

impl CarriesEffect for StratumRow<'_> {
    fn effect(&self) -> &EffectRow {
        &self.effect
    }
}

/// `{out}.lra-simulate.by-stratum.parquet`: every run read on every stratum,
/// one row per run and stratum, the whole tissue first, then the planted
/// region when there is one, then each link community, then each receiving
/// cell type (by its name in `names`). A row is the row regular stratified
/// `lra` writes for the stratum, keyed as regular `lra`'s long tables are
/// (`link_community`, `all` when the stratum is not one; `sender_type` and
/// `receiver_type`, `*` for any; the whole tissue and the planted region
/// both `all`, `*`, `*`, told apart by `section`: `all` and
/// `region:<name>`, as `lra --region` writes a region's row). Its
/// `stratum_kind`, after `section` as on every lra table, is `whole` for
/// the whole tissue, `region` for the planted region, `link_community` for a
/// link community and `receiver_type` for a receiving cell type
/// ([`crate::lr_activity::ligand_effect::rows::stratum_kind`]). Its local
/// fdr is fitted over the pairs of one `lra`
/// run on that stratum and section
/// ([`crate::lr_activity::ligand_effect::report::report`]): those of one
/// scenario and replicate, a single-scenario call's planted and null pairs
/// together
/// ([`crate::lr_activity::ligand_effect::simulate::Scenario::planted_pairs_scenario`]),
/// as one `lra` run over all of them would. The run's columns come before
/// it (`run`, numbering the runs as the simulation table's rows;
/// `effect_pve`, `rep`, and `planted` where the call labels its pairs),
/// then its truths: `causal` and `role`
/// ([`crate::lr_activity::ligand_effect::simulate::StratumRead::causal`]),
/// `reached_share`, `sign`, `truth`, `truth_exposed`. The path written.
pub fn write_sim_strata(
    out: &str,
    (rows, planted): (&[SimRow], Option<&[bool]>),
    names: &[(i64, String)],
    read: FieldMethodsRead,
) -> anyhow::Result<String> {
    use crate::lr_activity::ligand_effect::{report::report, INTERNALS};
    let name = |code: i64| {
        names
            .iter()
            .find(|(c, _)| *c == code)
            .map_or_else(|| code.to_string(), |(_, n)| n.clone())
    };
    use crate::lr_activity::ligand_effect::simulate::{GroupKind, StratumKey};
    let any = || GroupKind::CellType.stratum_column().1.to_string();
    let all = || GroupKind::LinkCommunity.stratum_column().1.to_string();
    // each run's reads, keyed by stratum as regular lra keys its long tables
    let keyed: Vec<(usize, &SimRow, &StratumRead, [String; 2])> = (rows.iter().enumerate())
        .flat_map(|(run, sim)| sim.strata.iter().map(move |g| (run, sim, g)))
        .map(|(run, sim, g)| {
            let keys = match g.stratum {
                StratumKey::Whole | StratumKey::PlantedRegion(_) => [all(), any()],
                StratumKey::LinkCommunity(k) => [k.to_string(), any()],
                StratumKey::CellType(c) => [all(), name(c)],
            };
            (run, sim, g, keys)
        })
        .collect();
    // p-values and local fdr per stratum and replicate of one call's
    // scenario, over its pairs, planted and null alike: what one stratified
    // `lra` run fills its stratum's table with, `report` taking each section
    // (the whole tissue's `all`, a region's) apart as it does there
    let mut families: std::collections::BTreeMap<(&[String; 2], LraRun), Vec<usize>> =
        Default::default();
    for (i, (_, sim, _, keys)) in keyed.iter().enumerate() {
        families.entry((keys, lra_run_of(sim))).or_default().push(i);
    }
    let mut effects: Vec<Option<EffectRow>> = vec![None; keyed.len()];
    for idx in families.values() {
        let mut family: Vec<EffectRow> = idx.iter().map(|&i| keyed[i].2.row.clone()).collect();
        report(&mut family, INTERNALS.min_arm);
        for (&i, e) in idx.iter().zip(family) {
            effects[i] = Some(e);
        }
    }
    let reads: Vec<StratumRow<'_>> = keyed
        .into_iter()
        .zip(effects)
        .map(|((run, sim, read, keys), effect)| {
            let effect = effect.expect("every read is in a family");
            StratumRow {
                run,
                sim,
                read,
                keys,
                planted: planted.map(|p| p[run]),
                effect,
            }
        })
        .collect();
    let path = super::lra_simulate_by_stratum_path(out);
    let mut c = Columns::new(&reads);
    c.i("run", |x| x.run)
        .f(sim_cols::EFFECT_PVE, |x| x.sim.scenario.effect_pve)
        .i(sim_cols::REP, |x| x.sim.scenario.rep);
    if planted.is_some() {
        c.i("planted", |x| usize::from(x.planted == Some(true)));
    }
    c.text("link_community", |x| x.keys[0].clone())
        .text("sender_type", |_| {
            GroupKind::CellType.stratum_column().1.to_string()
        })
        .text("receiver_type", |x| x.keys[1].clone())
        .i("causal", |x| usize::from(x.read.causal()))
        .text("role", |x| x.read.role().name().to_string())
        .f("reached_share", |x| x.read.reached_share)
        .f("sign", |x| x.read.sign)
        .f("truth", |x| x.read.truth)
        .f("truth_exposed", |x| x.read.truth_exposed);
    effect_columns(&mut c, read);
    c.write(&path)?;
    Ok(path)
}

/// The columns of [`write_sim`].
fn sim_columns<'r>(
    rows: &'r [SimRow],
    planted: Option<&'r str>,
    read: FieldMethodsRead,
) -> Columns<'r, SimRow> {
    use sim_cols::*;
    let mut c = Columns::new(rows);
    c.s("ligand", |r| &r.ligand)
        .s("receptor", |r| &r.receptor)
        .f(EFFECT_PVE, |r| r.scenario.effect_pve)
        .f(LIGAND_FIELD_PVE, |r| r.scenario.ligand_field_pve)
        .f(RESPONSE_FIELD_PVE, |r| r.scenario.response_field_pve)
        .f(SCALE, |r| r.scenario.scale)
        .s(CONFOUNDER, |r| r.scenario.confounder.label())
        .s(SHAPE, |r| r.scenario.shape.label())
        .s(COMPOSITION, |r| r.scenario.composition.label())
        .f(RECEPTOR_EFFECT_PVE, |r| r.scenario.receptor_effect_pve)
        .s(COMPETENCE, |r| r.scenario.competence.label())
        .i(HETEROGENEOUS, |r| r.scenario.heterogeneous as usize)
        .i(MARKER, |r| r.scenario.marker as usize)
        .i(REP, |r| r.scenario.rep)
        .f("truth", |r| r.truth())
        .f("truth_exposed", |r| r.truth_exposed())
        .i(ESTIMABLE, |r| r.estimable() as usize)
        .method("effect_dr", |r| r.estimate())
        .method("marginal_cor", |r| r.marginal_cor())
        .method("effect_unadj", |r| r.unadj())
        .method("effect_ipw", |r| r.ipw())
        .f("effect_ipw_lo", |r| r.ipw().interval().0)
        .f("effect_ipw_hi", |r| r.ipw().interval().1)
        .method("effect_outcome", |r| r.outcome())
        .method("effect_dr_incompetent", |r| r.incompetent())
        .method("effect_dr_contrast", |r| r.contrast())
        .i(DOSE_RESPONSE, |r| r.scenario.dose_response as usize)
        .f(DOSE_MIDPOINT, |r| r.scenario.dose_midpoint)
        .i(DOSE_ORDER, |r| r.scenario.dose_order as usize)
        .f("misclassified", |r| r.misclassified)
        .f("seconds", |r| r.seconds);
    // the whole tissue's field methods, as its line of the by-stratum table
    field_method_columns(&mut c, read, |r| &r.whole().row);
    // the planted region's line of the by-stratum table, NaN without one
    let g = |f: fn(&StratumRead) -> f64| move |r: &SimRow| r.planted_region().map_or(f64::NAN, f);
    c.f(REGION, |r| r.scenario.region.map_or(f64::NAN, f64::from))
        .s(PLANTED_REGION, |_| planted.unwrap_or_default())
        .f("region_truth", g(|x| x.truth))
        .f("region_truth_exposed", g(|x| x.truth_exposed))
        .f("region_estimate", g(|x| x.estimate().theta))
        .f("region_se", g(|x| x.estimate().se))
        .f("region_df", g(|x| x.estimate().df))
        .d("region_p", g(|x| x.estimate().p()))
        .f("region_jackknife_ratio", g(|x| x.row.jackknife.competent))
        .f(
            "region_jackknife_vs_rest_ratio",
            g(|x| x.row.jackknife.versus_rest),
        )
        .f("region_vs_rest", g(|x| x.row.effects.versus_rest.theta))
        .f("region_vs_rest_se", g(|x| x.row.effects.versus_rest.se))
        .d("region_vs_rest_p", g(|x| x.row.effects.versus_rest.p()));
    c.text("causal_link_communities", |r| {
        let ids: Vec<String> = r
            .causal_link_communities
            .iter()
            .map(i64::to_string)
            .collect();
        ids.join(",")
    })
    .i("link_communities_read", |r| {
        GroupKind::LinkCommunity.reads(r).count()
    });
    c
}

/// `{table}.propensity.parquet` (`--propensity-coefficients`): one row per
/// coefficient of every ligand's propensity fit on the full design, in the
/// fits' order ([`PropensityCoefficients`]): `ligand`, the exposure
/// threshold `tau`, `own_threshold` (1 where a pair of the ligand reads its
/// effect at `tau`), `fold`, the column's `group` and `index` within it, and
/// the `coefficient` on the standardized scale.
pub fn write_propensity(path: &str, p: &PropensityCoefficients) -> anyhow::Result<()> {
    let rows: Vec<(&PropensityFit, usize)> = p
        .fits
        .iter()
        .flat_map(|f| (0..f.coef.len()).map(move |c| (f, c)))
        .collect();
    Columns::new(&rows)
        .s("ligand", |(f, _)| &f.ligand)
        .f("tau", |(f, _)| f.tau)
        .i("own_threshold", |(f, _)| usize::from(f.own_threshold))
        .i("fold", |(f, _)| f.fold)
        .s("group", |&(_, c)| &p.columns[c].0)
        .i("index", |&(_, c)| p.columns[c].1)
        .d("coefficient", |&(f, c)| f.coef[c])
        .write(path)
}
