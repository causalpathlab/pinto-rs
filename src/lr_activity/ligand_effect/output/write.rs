//! Writing the `lra` and `lra-simulate` tables.

use super::columns::Columns;
use crate::lr_activity::ligand_effect::field_methods::{FieldMethodResults, MethodResult};
use crate::lr_activity::ligand_effect::null_draws::NullRow;
use crate::lr_activity::ligand_effect::rows::{CurvePoint, EffectRow, Moments};
use crate::lr_activity::ligand_effect::simulate::{GroupKind, RegionRead, SimRow, StratumRead};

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
/// row). The headline's [`super::super::rows::Moments`] are computed here.
/// `q_scope` says which pairs co-expression's local fdr was fitted over:
/// [`Q_SCOPE_ALL`], or a `--only` subset. Every line carries every field
/// method estimated on its stratum ([`field_method_columns`]).
///
/// Every method is written alike ([`Columns::method`]): its statistic,
/// `_se`, `_df` and `_p`. lra's estimators (`effect_dr`, `effect_outcome`,
/// `effect_ipw`, `effect_unadj`) carry their delete-one-tile jackknife SE
/// ([`crate::lr_activity::ligand_effect::jackknife::EstimatorJackknife`]),
/// `marginal_cor` its tile-clustered SE
/// ([`crate::lr_activity::ligand_effect::association::marginal_correlation`]),
/// each with a two-sided p on the t reference with its df.
pub fn write_effects(path: &str, rows: &[EffectRow], q_scope: &str) -> anyhow::Result<()> {
    let moments: Vec<(&EffectRow, Moments)> = rows
        .iter()
        .map(|r| (r, Moments::of(&r.effects.competent)))
        .collect();
    let mut c = Columns::new(&moments);
    effect_columns(&mut c);
    c.s("q_scope", |_| q_scope);
    c.write(path)
}

/// A table row that carries an effect row ([`effect_columns`]).
pub(super) trait CarriesEffect {
    fn effect(&self) -> &EffectRow;
    fn moments(&self) -> &Moments;
}

impl CarriesEffect for (&EffectRow, Moments) {
    fn effect(&self) -> &EffectRow {
        self.0
    }
    fn moments(&self) -> &Moments {
        &self.1
    }
}

/// The columns of an effect row, as [`write_effects`] writes them; with
/// every field method's after them ([`field_method_columns`]).
pub(super) fn effect_columns<'r, T: CarriesEffect>(c: &mut Columns<'r, T>) {
    c.s("section", |x| &x.effect().section)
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
        .method("effect_dr", |x| x.effect().effects.competent)
        .f("coexpression_lfdr", |x| x.effect().coexpression_lfdr)
        .f("coexpression_lfdr_theoretical_null", |x| {
            x.effect().coexpression_lfdr_theoretical_null
        })
        .i("n_pairs_same_ligand", |x| x.effect().n_pairs_same_ligand)
        .est("effect_dr_section", |x| x.effect().effects.steps[0])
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
        .f("effect_dr_log10_bf", |x| x.effect().effects.abf.log10_bf)
        .f("tau_top", |x| x.effect().effects.abf.top_tau)
        .f("tau_top_weight", |x| x.effect().effects.abf.top_weight)
        .f("mean_overlap", |x| x.effect().effects.competent.mean_h)
        .f("overlap_ess", |x| x.effect().effects.competent.ess)
        .f("near_determined_share", |x| {
            x.effect().effects.near_determined
        })
        .f("exposure_eta2", |x| x.effect().exposure_eta2)
        .i("n_competent_bins", |x| x.effect().n_competent_bins)
        .i("n_incompetent_bins", |x| x.effect().n_incompetent_bins)
        .s("warnings", |x| &x.effect().warnings)
        .f("effect_dr_lo", |x| x.moments().lo)
        .f("effect_dr_hi", |x| x.moments().hi)
        .f("effect_dr_pct", |x| x.moments().pct)
        .f("effect_dr_pct_sd", |x| x.moments().pct_sd)
        .f("effect_dr_pct_lo", |x| x.moments().pct_lo)
        .f("effect_dr_pct_hi", |x| x.moments().pct_hi)
        .f("effect_ipw_lo", |x| x.effect().effects.ipw.interval().0)
        .f("effect_ipw_hi", |x| x.effect().effects.ipw.interval().1)
        .f("effect_outcome_lo", |x| {
            x.effect().effects.outcome.interval().0
        })
        .f("effect_outcome_hi", |x| {
            x.effect().effects.outcome.interval().1
        });
    field_method_columns(c, |x| &x.effect().field_methods);
}

/// Every field method's columns, read off each line's results by `of`
/// ([`crate::lr_activity::ligand_effect::field_methods`]): each method's
/// statistic, standard error and its degrees of freedom (NaN for a method
/// without them) and its one-sided p, in f64 so a small p keeps its
/// digits for a `-log10 p`; and the CellPhoneDB test's type pairs tested.
/// - `cellphonedb_score`, `cellphonedb_se`, `cellphonedb_df`, `cellphonedb_p`:
///   the CellPhoneDB/CellChat cell-type test;
/// - `spatialdm_moran_i`, `spatialdm_se`, `spatialdm_df`, `spatialdm_p`:
///   SpatialDM's bivariate Moran's I;
/// - `niches_contact_score`, `niches_se`, `niches_df`, `niches_p`: the
///   NICHES/COMMOT contact co-expression score;
/// - `coexpression_log_odds`, `coexpression_se`, `coexpression_df`,
///   `coexpression_p`: the co-expression Jeffreys log odds.
pub(super) fn field_method_columns<'r, T>(
    c: &mut Columns<'r, T>,
    of: fn(&T) -> &FieldMethodResults,
) {
    type Pick = fn(&FieldMethodResults) -> MethodResult;
    let methods: [(&str, &str, Pick); 4] = [
        ("cellphonedb", "cellphonedb_score", |f| {
            f.cellphonedb_celltype_test
        }),
        ("spatialdm", "spatialdm_moran_i", |f| {
            f.spatialdm_bivariate_moran
        }),
        ("niches", "niches_contact_score", |f| f.niches_contact_score),
        ("coexpression", "coexpression_log_odds", |f| {
            f.coexpression_log_odds
        }),
    ];
    for (method, statistic, pick) in methods {
        c.method_result((method, statistic), move |x| pick(of(x)));
    }
    c.i("cellphonedb_type_pairs_tested", move |x| {
        of(x).cellphonedb_type_pairs_tested
    });
}

/// `{table}.null.parquet` ([`super::null_beside`]): one row per pair,
/// section, null draw and estimator, with the estimate under that draw.
pub fn write_null(path: &str, rows: &[NullRow]) -> anyhow::Result<()> {
    let mut c = Columns::new(rows);
    c.s("section", |r| &r.section)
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
/// exposure threshold, one row per pair and threshold: `tau` (`quantile` of
/// the positive exposures), the outcome regression's effect (`effect_outcome`,
/// its SE, df, p and pointwise 95% interval; the SE takes the fits as known)
/// and the doubly robust one (`effect_dr`, the same, and the simultaneous
/// 95% band over the pair's thresholds, `band_lo`, `band_hi`), the columns
/// named as the contact-effect table's.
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
/// `planted` names the region every run's effect was planted in, if one.
pub fn write_sim(path: &str, rows: &[SimRow], planted: Option<&str>) -> anyhow::Result<()> {
    sim_columns(rows, planted).write(path)
}

/// A single-scenario call's table: [`write_sim`]'s columns, then `planted`
/// (0/1), the row's label, one per row. A sweep scores each row by its p
/// columns; a row not estimable has NaN scores. The scores are the
/// pooled row's: with a planted region, its row's are `region_estimate` and
/// `region_se`.
pub fn write_sim_scored(
    path: &str,
    rows: &[SimRow],
    region: Option<&str>,
    planted: &[bool],
) -> anyhow::Result<()> {
    anyhow::ensure!(planted.len() == rows.len(), "a label per row");
    let label: Vec<usize> = planted.iter().map(|&p| usize::from(p)).collect();
    let mut c = sim_columns(rows, region);
    c.v("planted", label);
    c.write(path)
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
    moments: Moments,
}

impl CarriesEffect for StratumRow<'_> {
    fn effect(&self) -> &EffectRow {
        &self.effect
    }
    fn moments(&self) -> &Moments {
        &self.moments
    }
}

/// `{out}.lra-simulate.by-stratum.parquet`: every run read on every stratum,
/// one row per run and stratum, the whole tissue first, then each link
/// community, then each receiving cell type (by its name in `names`). A row
/// is the row regular stratified `lra` writes for the stratum (its p-values
/// and local fdrs over the pairs of one scenario in that stratum, as one
/// `lra` run fills them), keyed as regular
/// `lra`'s long tables are (`link_community`, `all` when the stratum is not
/// one; `sender_type` and `receiver_type`, `*` for any), with the run's
/// columns before it (`run`, numbering the runs as the simulation table's
/// rows; `effect_pve`, `rep`, and `planted` where the call labels its
/// pairs) and its truths: `causal` and `role`
/// ([`crate::lr_activity::ligand_effect::simulate::StratumRead::causal`]),
/// `reached_share`, `sign`, `truth`, `truth_exposed`. The path written.
pub fn write_sim_strata(
    out: &str,
    (rows, planted): (&[SimRow], Option<&[bool]>),
    names: &[(i64, String)],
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
                StratumKey::Whole => [all(), any()],
                StratumKey::LinkCommunity(k) => [k.to_string(), any()],
                StratumKey::CellType(c) => [all(), name(c)],
            };
            (run, sim, g, keys)
        })
        .collect();
    // p-values and local fdrs per stratum and scenario replicate, over its
    // pairs: what one stratified `lra` run fills its stratum's table with
    let mut families: std::collections::BTreeMap<(&[String; 2], String, usize), Vec<usize>> =
        Default::default();
    for (i, (_, sim, _, keys)) in keyed.iter().enumerate() {
        let scenario = super::scenarios::describe(&sim.scenario, None);
        families
            .entry((keys, scenario, sim.scenario.rep))
            .or_default()
            .push(i);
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
                moments: Moments::of(&effect.effects.competent),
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
    effect_columns(&mut c);
    c.write(&path)?;
    Ok(path)
}

/// The columns of [`write_sim`].
fn sim_columns<'r>(rows: &'r [SimRow], planted: Option<&'r str>) -> Columns<'r, SimRow> {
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
        .est("estimate_section", |r| r.steps()[0])
        .est("estimate_spatial", |r| r.steps()[1])
        .est("estimate_identity", |r| r.steps()[2])
        .method("effect_dr_contrast", |r| r.contrast())
        .i(DOSE_RESPONSE, |r| r.scenario.dose_response as usize)
        .f(DOSE_MIDPOINT, |r| r.scenario.dose_midpoint)
        .i(DOSE_ORDER, |r| r.scenario.dose_order as usize)
        .f("mean_overlap", |r| r.estimate().mean_h)
        .f("misclassified", |r| r.misclassified)
        .f("seconds", |r| r.seconds);
    // the whole tissue's field methods, as its line of the by-stratum table
    field_method_columns(&mut c, |r| &r.whole().row.field_methods);
    let g = |f: fn(&RegionRead) -> f64| move |r: &SimRow| r.region.as_ref().map_or(f64::NAN, f);
    c.f(REGION, |r| r.scenario.region.map_or(f64::NAN, f64::from))
        .s(PLANTED_REGION, |_| planted.unwrap_or_default())
        .f("region_truth", g(|x| x.truth))
        .f("region_truth_exposed", g(|x| x.truth_exposed))
        .f("region_estimate", g(|x| x.estimate.theta))
        .f("region_se", g(|x| x.estimate.se))
        .f("region_df", g(|x| x.estimate.df))
        .d("region_p", g(|x| x.estimate.p()))
        .f("region_jackknife_ratio", g(|x| x.jackknife.competent))
        .f(
            "region_jackknife_vs_rest_ratio",
            g(|x| x.jackknife.versus_rest),
        )
        .f("region_vs_rest", g(|x| x.versus_rest.theta))
        .f("region_vs_rest_se", g(|x| x.versus_rest.se))
        .d("region_vs_rest_p", g(|x| x.versus_rest.p()));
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
