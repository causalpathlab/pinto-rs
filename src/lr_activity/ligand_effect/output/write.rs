//! Writing the `lra` and `lra-simulate` tables.

use super::columns::Columns;
use crate::lr_activity::ligand_effect::baselines::{Baselines, CellTypeTest, TypeLabels, TypePair};
use crate::lr_activity::ligand_effect::inference::Estimate;
use crate::lr_activity::ligand_effect::null_draws::NullRow;
use crate::lr_activity::ligand_effect::rows::{CurvePoint, EffectRow, Moments};
use crate::lr_activity::ligand_effect::simulate::{GroupRead, RegionRead, SimRow, COMPARED};

/// The `q_scope` of a table of every pair. The column (named when tables
/// carried BH q-values) names the pairs co-expression's local fdr is fitted
/// over.
pub const Q_SCOPE_ALL: &str = "all pairs";

/// Refused: a contact-effect table made before 0.17.16, with BH q-values
/// and verdicts (it has `effect_dr_q`, or `effect_q` before 0.17.5), read
/// by its column names: its q is not an lfdr, and it lacks the p-values the
/// viewer reads. The caller names the table.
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
/// [`Q_SCOPE_ALL`], or a `--only` subset. With `marginal`
/// (`--marginal-baselines`) the co-expression baselines follow, before
/// `q_scope`: `celltype_score`, `celltype_p`, `celltype_tested`, `moran_i`,
/// `moran_p`, `contact_score` and `contact_p`, NaN (and `celltype_tested` 0) on every
/// row but a pair's pooled one.
///
/// Every estimator's SE is its delete-one-tile jackknife SE
/// ([`crate::lr_activity::ligand_effect::jackknife::EstimatorJackknife`]):
/// `effect_dr_se`, `effect_ipw_se`, `effect_outcome_se` and
/// `effect_unadj_se`, each with its `_df` and two-sided `_p` on the t
/// reference (the headline's are `effect_dr_df` and `effect_dr_p`).
pub fn write_effects(
    path: &str,
    rows: &[EffectRow],
    q_scope: &str,
    marginal: bool,
) -> anyhow::Result<()> {
    let moments: Vec<(&EffectRow, Moments)> = rows
        .iter()
        .map(|r| (r, Moments::of(&r.effects.competent)))
        .collect();
    let mut c = Columns::new(&moments);
    effect_columns(&mut c, marginal);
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
/// `marginal`, the co-expression baselines after them.
pub(super) fn effect_columns<'r, T: CarriesEffect>(c: &mut Columns<'r, T>, marginal: bool) {
    c.s("section", |x| &x.effect().section)
        .s("ligand", |x| &x.effect().ligand)
        .s("receptor", |x| &x.effect().receptor)
        .i("n_targets", |x| x.effect().n_targets)
        .i("n_targets_removed", |x| x.effect().n_removed)
        .i("n_receivers", |x| x.effect().n_receivers)
        .i("n_competent", |x| x.effect().n_competent)
        .i("n_exposed", |x| x.effect().n_exposed)
        .f("exposure_threshold", |x| x.effect().threshold)
        .f("coexpr_log_or", |x| x.effect().coexpr_log_or)
        .f("coexpr_se", |x| x.effect().coexpr_se)
        .est("marginal_cor", |x| x.effect().marginal_cor)
        .est("effect_unadj", |x| x.effect().effects.unadj)
        .est_interval("effect_ipw", |x| x.effect().effects.ipw)
        .f("effect_outcome", |x| x.effect().effects.outcome.theta)
        .est("effect_dr", |x| x.effect().effects.competent)
        .f("effect_dr_df", |x| x.effect().effects.competent.df)
        .f("effect_dr_p", |x| x.effect().effect_dr_p)
        .f("coexpr_p", |x| x.effect().coexpr_p)
        .f("coexpr_lfdr", |x| x.effect().coexpr_lfdr)
        .f("coexpr_lfdr_theoretical_null", |x| {
            x.effect().coexpr_lfdr_theoretical_null
        })
        .i("n_pairs_same_ligand", |x| x.effect().n_pairs_same_ligand)
        .est("effect_dr_section", |x| x.effect().effects.steps[0])
        .est("effect_dr_spatial", |x| x.effect().effects.steps[1])
        .est("effect_dr_identity", |x| x.effect().effects.steps[2])
        .est("effect_dr_nospill", |x| x.effect().effects.nospill)
        .est("effect_dr_incompetent", |x| x.effect().effects.incompetent)
        .f("effect_dr_incompetent_df", |x| {
            x.effect().effects.incompetent.df
        })
        .f("effect_dr_incompetent_p", |x| {
            x.effect().effects.incompetent.p()
        })
        .est("effect_dr_contrast", |x| x.effect().effects.effect)
        .f("effect_dr_contrast_df", |x| x.effect().effects.effect.df)
        .f("effect_dr_contrast_p", |x| x.effect().effects.effect.p())
        .est("effect_dr_vs_rest", |x| x.effect().effects.versus_rest)
        .f("effect_dr_vs_rest_df", |x| {
            x.effect().effects.versus_rest.df
        })
        .f("effect_dr_vs_rest_p", |x| {
            x.effect().effects.versus_rest.p()
        })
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
        .f("effect_unadj_df", |x| x.effect().effects.unadj.df)
        .d("effect_unadj_p", |x| x.effect().effects.unadj.p())
        .f("effect_ipw_df", |x| x.effect().effects.ipw.df)
        .d("effect_ipw_p", |x| x.effect().effects.ipw.p())
        .f("effect_outcome_se", |x| x.effect().effects.outcome.se)
        .f("effect_outcome_df", |x| x.effect().effects.outcome.df)
        .d("effect_outcome_p", |x| x.effect().effects.outcome.p())
        .f("effect_outcome_lo", |x| {
            x.effect().effects.outcome.interval().0
        })
        .f("effect_outcome_hi", |x| {
            x.effect().effects.outcome.interval().1
        });
    if marginal {
        let b = |f: fn(&Baselines) -> f64| {
            move |x: &T| x.effect().marginal.as_ref().map_or(f64::NAN, f)
        };
        c.f("celltype_score", b(|x| x.celltype_score))
            .f("celltype_p", b(|x| x.celltype_p))
            .i("celltype_tested", |x| {
                x.effect().marginal.map_or(0, |x| x.celltype_tested)
            })
            .f("moran_i", b(|x| x.moran_i))
            .f("moran_p", b(|x| x.moran_p))
            .f("contact_score", b(|x| x.contact_score))
            .f("contact_p", b(|x| x.contact_p));
    }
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

/// One row of `{out}.lra.celltype.parquet`: a pair's tested sender type ×
/// receiver type, named.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct CelltypeRow {
    pub ligand: Box<str>,
    pub receptor: Box<str>,
    pub sender_type: Box<str>,
    pub receiver_type: Box<str>,
    pub stat: TypePair,
    pub q: f64,
    pub permutations: usize,
    /// [`super::super::baselines::TypeSource::name`]; a shard file keeps the
    /// source once instead.
    #[serde(skip)]
    pub labels: &'static str,
}

/// The rows of one pair's cell-type test, its types named by `labels`.
pub fn celltype_rows(
    ligand: &str,
    receptor: &str,
    test: &CellTypeTest,
    labels: &TypeLabels,
) -> Vec<CelltypeRow> {
    test.pairs
        .iter()
        .zip(test.q())
        .map(|(t, q)| CelltypeRow {
            ligand: ligand.into(),
            receptor: receptor.into(),
            sender_type: labels.names[t.sender as usize].clone(),
            receiver_type: labels.names[t.receiver as usize].clone(),
            stat: *t,
            q,
            permutations: test.permutations,
            labels: labels.source.name(),
        })
        .collect()
}

/// `{out}.lra.celltype.parquet` (`--marginal-baselines`): one row per pair
/// and tested sender type × receiver type. CellChat's score
/// (`mean_ligand_sender × mean_receptor_receiver`, `log1p` of the
/// depth-normalized counts), its one-sided permutation `p`, its BH `q`
/// within the pair's tested type pairs, the detection shares that let it be
/// tested, the permutations run, and where the types came from (`labels`:
/// `cell-types` or `identity-bins`).
pub fn write_celltype(path: &str, rows: &[CelltypeRow]) -> anyhow::Result<()> {
    let mut c = Columns::new(rows);
    c.s("ligand", |r| &r.ligand)
        .s("receptor", |r| &r.receptor)
        .s("sender_type", |r| &r.sender_type)
        .s("receiver_type", |r| &r.receiver_type)
        .i("n_sender", |r| r.stat.n_sender)
        .i("n_receiver", |r| r.stat.n_receiver)
        .f("mean_ligand_sender", |r| r.stat.mean_ligand)
        .f("mean_receptor_receiver", |r| r.stat.mean_receptor)
        .f("ligand_detected_sender", |r| r.stat.ligand_detected)
        .f("receptor_detected_receiver", |r| r.stat.receptor_detected)
        .f("score", |r| r.stat.score)
        .f("p", |r| r.stat.p)
        .f("q", |r| r.q)
        .i("permutations", |r| r.permutations)
        .s("labels", |r| r.labels);
    c.write(path)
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

    /// `{method}_reject`.
    pub fn reject(method: &str) -> String {
        format!("{method}_reject")
    }
}

/// `{out}.lra-simulate.parquet`: one row per pair and scenario run. `truth` is
/// the contrast the estimate targets and `truth_exposed` the mean effect among
/// the truly exposed ([`super::super::simulate::SimRow`]); `estimable`
/// is 0 where the estimate was not reported. The co-expression baselines
/// ([`super::super::baselines`]) come with their p and a 0/1 `_reject` at 5%,
/// as have the other methods of [`super::super::simulate::COMPARED`].
/// `planted` names the region every run's effect was planted in, if one.
pub fn write_sim(path: &str, rows: &[SimRow], planted: Option<&str>) -> anyhow::Result<()> {
    sim_columns(rows, planted).write(path)
}

/// A single-scenario call's table: [`write_sim`]'s columns, then what a
/// sweep scores each row by. `planted` (0/1) is the row's label, one per
/// row; `effect_dr_p` is the headline's two-sided p on the t reference
/// ([`crate::lr_activity::ligand_effect::inference::Estimate::p`]);
/// `marginal_cor_p`, `effect_unadj_p`, `effect_ipw_p` and `effect_outcome_p`
/// the same for the other methods. These five are doubles, computed in f64, so a p below a
/// float's smallest value is kept, not written as 0 for a sweep's `-log10 p`
/// to turn infinite. A row not estimable has NaN scores. The scores are the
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
    c.v("planted", label)
        .d("effect_dr_p", |r| r.estimate.p())
        .d("marginal_cor_p", |r| r.marginal_cor.p())
        .d("effect_unadj_p", |r| r.unadj.p())
        .d("effect_ipw_p", |r| r.ipw.p())
        .d("effect_outcome_p", |r| r.outcome.p());
    c.write(path)
}

/// One run's read on one stratum, as its row of the long table
/// ([`write_sim_strata`]).
struct StratumRow<'r> {
    run: usize,
    sim: &'r SimRow,
    read: &'r GroupRead,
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
/// ([`crate::lr_activity::ligand_effect::simulate::GroupRead::causal`]),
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
    use crate::lr_activity::ligand_effect::simulate::GroupKind;
    let any = || GroupKind::CellType.stratum_column().1.to_string();
    let all = || GroupKind::LinkCommunity.stratum_column().1.to_string();
    // each run's reads, keyed by stratum
    let mut keyed: Vec<(usize, &SimRow, &GroupRead, [String; 2])> = Vec::new();
    for (run, sim) in rows.iter().enumerate() {
        keyed.push((run, sim, &sim.whole, [all(), any()]));
        for g in &sim.link_communities {
            keyed.push((run, sim, g, [g.group.to_string(), any()]));
        }
        for g in &sim.cell_types {
            keyed.push((run, sim, g, [all(), name(g.group)]));
        }
    }
    // p-values and local fdrs per stratum and scenario replicate, over its
    // pairs: what one stratified `lra` run fills its stratum's table with
    let mut families: std::collections::BTreeMap<(&[String; 2], String, usize), Vec<usize>> =
        Default::default();
    for (i, (_, sim, _, keys)) in keyed.iter().enumerate() {
        let scenario = super::compare::describe(&sim.scenario, None);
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
    effect_columns(&mut c, false);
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
        .f("truth", |r| r.truth)
        .f("truth_exposed", |r| r.truth_exposed)
        .i(ESTIMABLE, |r| r.estimable() as usize)
        .f("effect_dr", |r| r.estimate.theta)
        .f("effect_dr_se", |r| r.estimate.se)
        .f("effect_dr_df", |r| r.estimate.df)
        .est("marginal_cor", |r| r.marginal_cor)
        .est("effect_unadj", |r| r.unadj)
        .est_interval("effect_ipw", |r| r.ipw)
        .f("effect_outcome", |r| r.outcome.theta)
        .est("effect_dr_incompetent", |r| r.incompetent)
        .est("estimate_section", |r| r.steps[0])
        .est("estimate_spatial", |r| r.steps[1])
        .est("estimate_identity", |r| r.steps[2])
        .est("effect_dr_contrast", |r| r.contrast)
        .i(DOSE_RESPONSE, |r| r.scenario.dose_response as usize)
        .f(DOSE_MIDPOINT, |r| r.scenario.dose_midpoint)
        .i(DOSE_ORDER, |r| r.scenario.dose_order as usize)
        .f("mean_overlap", |r| r.estimate.mean_h)
        .f("misclassified", |r| r.misclassified)
        .i("celltype_tested", |r| r.baselines.celltype_tested);
    let b = |f: fn(&Baselines) -> f64| move |r: &SimRow| f(&r.baselines);
    c.f("celltype_score", b(|x| x.celltype_score))
        .f("celltype_p", b(|x| x.celltype_p))
        .f("moran_i", b(|x| x.moran_i))
        .f("moran_p", b(|x| x.moran_p))
        .f("contact_score", b(|x| x.contact_score))
        .f("contact_p", b(|x| x.contact_p))
        .f("coexpr_log_or", b(|x| x.coexpr_log_or))
        .f("coexpr_se", b(|x| x.coexpr_se))
        .f("coexpr_p", b(|x| x.coexpr_p))
        .f("seconds", |r| r.seconds)
        .f("baseline_seconds", |r| r.baseline_seconds);
    let g = |f: fn(&RegionRead) -> f64| move |r: &SimRow| r.region.as_ref().map_or(f64::NAN, f);
    c.f(REGION, |r| r.scenario.region.map_or(f64::NAN, f64::from))
        .s(PLANTED_REGION, |_| planted.unwrap_or_default())
        .f("region_truth", g(|x| x.truth))
        .f("region_truth_exposed", g(|x| x.truth_exposed))
        .f("region_estimate", g(|x| x.estimate.theta))
        .f("region_se", g(|x| x.estimate.se))
        .f("region_df", g(|x| x.estimate.df))
        .f("region_reject", g(|x| rejected(x.estimate)))
        .f("region_jackknife_ratio", g(|x| x.jackknife.competent))
        .f(
            "region_jackknife_vs_rest_ratio",
            g(|x| x.jackknife.versus_rest),
        )
        .f("region_vs_rest", g(|x| x.versus_rest.theta))
        .f("region_vs_rest_se", g(|x| x.versus_rest.se))
        .f("region_vs_rest_reject", g(|x| rejected(x.versus_rest)));
    for (k, m) in COMPARED.iter().enumerate() {
        c.i(&reject(m), |r| r.rejections()[k] as usize);
    }
    c.f("effect_unadj_df", |r| r.unadj.df)
        .f("effect_ipw_df", |r| r.ipw.df)
        .f("effect_outcome_se", |r| r.outcome.se)
        .f("effect_outcome_df", |r| r.outcome.df);
    c.text("causal_link_communities", |r| {
        let ids: Vec<String> = r
            .causal_link_communities
            .iter()
            .map(i64::to_string)
            .collect();
        ids.join(",")
    })
    .i("link_communities_read", |r| r.link_communities.len());
    c
}

/// 1 where `e` rejects at 5%, else 0.
fn rejected(e: Estimate) -> f64 {
    f64::from(u8::from(e.rejects()))
}
