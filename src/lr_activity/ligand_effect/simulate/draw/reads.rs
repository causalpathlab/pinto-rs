//! How a run is read: the pooled fit's estimands on its scopes, the run on
//! each link community and receiver cell type as stratified `lra` fits
//! them, and the truths each read is held against, from the run's
//! potential outcomes.

use super::*;
use crate::lr_activity::ligand_effect::link_community_scope::StratumKind;

/// `effect` contrasted between the seen arms `t` over the competent receivers,
/// each arm's mean under `weight`. An empty arm has no contrast.
pub fn seen_contrast(effect: &[f64], t: &[bool], comp: &[bool], weight: &[f64]) -> f64 {
    let (mut num, mut den) = ([0.0; 2], [0.0; 2]);
    for i in (0..effect.len()).filter(|&i| comp[i]) {
        let arm = t[i] as usize;
        num[arm] += weight[i] * effect[i];
        den[arm] += weight[i];
    }
    if den[0] > 0.0 && den[1] > 0.0 {
        num[1] / den[1] - num[0] / den[0]
    } else {
        f64::NAN
    }
}

/// A pair's estimands over the exposure thresholds on `rows`, as `lra` reads
/// them: at the curve's thresholds unless one is fixed (no curve read then),
/// with every sensitivity fit regular `lra` runs on the pooled scope (the
/// nested adjustment steps and the no-spill fit, [`Sensitivity::ALL`]),
/// every scope's estimators on the tile jackknife
/// ([`over_thresholds_jackknifed`]), every scope after the pooled one a
/// region row (refitted too under `--region-jackknife refit`, as `lra`
/// refits every region row: the benchmark measures the row as `lra`
/// reports it); with each scope's record of it.
pub(super) fn read_rows(
    tissue: &Tissue,
    rows: Rows<'_>,
    fit: &PairFit<'_>,
) -> anyhow::Result<(ThresholdAverage, Vec<Jackknife>)> {
    let opts = fit.opts;
    let taus = if opts.threshold.is_none() {
        thresholds(rows, fit.ex, fit.levels, opts)
    } else {
        Vec::new()
    };
    over_thresholds_jackknifed(rows, tissue, fit, (&taus, Sensitivity::ALL), |k| k > 0)
}

/// A run's potential outcomes, true exposure and seen dose, per receiver:
/// what its truths are read from.
#[derive(Clone, Copy)]
pub(super) struct Outcomes<'a> {
    pub(super) y1: &'a [f64],
    pub(super) y0: &'a [f64],
    pub(super) t_star: &'a [bool],
    pub(super) dose: &'a [f64],
}

/// [`SimRow::truth`] and [`SimRow::truth_exposed`] of scope `scope` of
/// `avg`, whose competent receivers are `comp`.
pub(super) fn effect_truths(
    o: &Outcomes<'_>,
    comp: &[bool],
    avg: &ThresholdAverage,
    opts: &EffectOpts,
    scope: usize,
) -> (f64, f64) {
    let Outcomes {
        y1,
        y0,
        t_star,
        dose,
    } = *o;
    let averaged = if opts.threshold.is_some() {
        1
    } else {
        avg.points.len()
    };
    let realized: Vec<f64> = (0..y1.len())
        .map(|i| if t_star[i] { y1[i] - y0[i] } else { 0.0 })
        .collect();
    let parts: Vec<_> = avg.scope_points[..averaged]
        .iter()
        .map(|p| p[scope])
        .collect();
    let weights = abf_weights(&parts, opts.abf_prior_scale);
    let truth = if weights.is_empty() {
        f64::NAN
    } else {
        weights
            .iter()
            .map(|&(k, w)| {
                let t = exposed(dose, avg.points[k].tau);
                w * seen_contrast(&realized, &t, comp, &avg.arm_weights[k])
            })
            .sum()
    };
    let among: Vec<bool> = (0..y1.len()).map(|i| comp[i] && t_star[i]).collect();
    (truth, sample_effect(y1, y0, &among))
}

/// What a run's group reads share: the run, its drawn ligand counts, the
/// exposure the pooled fit saw, its competent receivers and response, its
/// outcomes, and whether each receiver truly responds to the planted
/// effect.
pub(super) struct GroupReads<'a> {
    pub(super) run: &'a Run<'a>,
    pub(super) counts: &'a [f64],
    pub(super) pooled: &'a Exposure,
    pub(super) comp: &'a [bool],
    pub(super) response: &'a Response,
    pub(super) outcomes: &'a Outcomes<'a>,
    pub(super) affected: &'a [bool],
}

impl GroupReads<'_> {
    /// The run on every link community it reads and every receiver cell
    /// type of `shared`, whichever kind the effect was planted in.
    pub(super) fn every(&self, shared: &SimShared<'_>) -> (Vec<StratumRead>, Vec<StratumRead>) {
        // a group carries the lra effect's sign only where the program's
        // effect is planted, not the receptor's alone
        let effect = self.run.scen.effect_pve > 0.0;
        let link_communities = shared.communities.map_or_else(Vec::new, |c| {
            let causal = match &self.run.planted {
                Planted::LinkCommunities { causal, .. } => causal.as_slice(),
                _ => &[],
            };
            let views = c
                .read(causal)
                .into_iter()
                .map(|k| (k, &c.communities[k].view));
            self.read(views, effect && c.plant.is_some())
        });
        let cell_types = shared.cell_types.map_or_else(Vec::new, |c| {
            let views = c.types.iter().enumerate().map(|(k, t)| (k, &t.view));
            self.read(views, effect && c.max_causal.is_some())
        });
        (link_communities, cell_types)
    }

    /// The run on each group of `views` (its index among its kind's, and
    /// its view) ([`Self::read_one`]): its sign the planted one when the
    /// effect was planted in groups of this kind (`plants`), else none.
    fn read<'v>(
        &self,
        views: impl Iterator<Item = (usize, &'v CommunityView)>,
        plants: bool,
    ) -> Vec<StratumRead> {
        let run = self.run;
        views
            .map(|(k, view)| {
                let sign = if plants {
                    run.planted.sign_of(k, &run.signs)
                } else {
                    0.0
                };
                self.read_one(view, sign)
            })
            .collect()
    }

    /// The run on `view` as `--link-community` reads it, or `lra` a
    /// cell-type stratum: the exposure seen through its links, its
    /// competent receivers alone, its pooled row ([`read_rows`]), against
    /// the truths of its own arms, with the share of those receivers the
    /// effect reaches. `sign` is the effect's planted in it, 0 where none
    /// was. A fit that fails is a read without an estimate, as `lra` reports
    /// a pair it cannot fit: the run keeps its other reads.
    fn read_one(&self, view: &CommunityView, sign: f64) -> StratumRead {
        let run = self.run;
        let (tissue, opts) = (run.tissue, run.opts);
        let inside = &view.community.in_community;
        let ligand_exposure = self
            .pooled
            .through(tissue, &view.community, self.counts, opts);
        let comp: Vec<bool> = self
            .comp
            .iter()
            .zip(inside)
            .map(|(&c, &i)| c && i)
            .collect();
        let rows = Rows {
            scope_rows: std::slice::from_ref(&view.parts.scope_rows[0]),
            ..view.rows()
        };
        let levels = std::slice::from_ref(&comp);
        let exposure: &Exposure = &pair_exposure(rows, &ligand_exposure, levels, opts);
        let fit = PairFit {
            ex: exposure,
            responses: std::slice::from_ref(self.response),
            levels,
            opts,
        };
        let read = read_rows(tissue, rows, &fit).map(|(avg, records)| {
            let outcomes = Outcomes {
                dose: &exposure.dose,
                ..*self.outcomes
            };
            let (truth, truth_exposed) = effect_truths(&outcomes, &comp, &avg, opts, 0);
            (truth, truth_exposed, (avg.scopes[0], records[0]))
        });
        let (truth, truth_exposed, fitted) = read.unwrap_or_else(|e| {
            log::warn!(
                "{}-{} on {}: {e:#}",
                run.base.ligand,
                run.base.receptor,
                view.community.name
            );
            (f64::NAN, f64::NAN, (ScopeEffects::none(), Jackknife::NONE))
        });
        StratumRead {
            stratum: stratum_key(view.community.kind),
            sign,
            truth,
            truth_exposed,
            reached_share: reached_share(&comp, self.affected),
            row: run_row(
                run,
                (
                    (ALL_SECTIONS, Scope::All),
                    Some(&view.community),
                    &view.parts.scope_rows[0],
                ),
                self.counts,
                exposure,
                self.response,
                &comp,
                fitted,
            ),
        }
    }
}

/// The by-stratum row's key of a group: its link community, or its
/// receiving cell type's code.
fn stratum_key(kind: StratumKind) -> StratumKey {
    match kind {
        StratumKind::LinkCommunity(k) => StratumKey::LinkCommunity(k),
        StratumKind::CellTypes(s) => StratumKey::CellType(i64::from(s.receiver)),
    }
}

/// The share of a group's competent receivers (`comp`) that truly respond
/// to the planted effect (`affected`); 0 for a group without any.
pub(super) fn reached_share(comp: &[bool], affected: &[bool]) -> f64 {
    let (mut among, mut reached) = (0usize, 0usize);
    for i in (0..comp.len()).filter(|&i| comp[i]) {
        among += 1;
        reached += usize::from(affected[i]);
    }
    if among == 0 {
        0.0
    } else {
        reached as f64 / among as f64
    }
}

/// The row regular `lra` writes for `run` on one stratum
/// ([`stratum_row`]): its pair on the drawn ligand counts `counts` and the
/// real receptor, read on the stratum `(line, stratum, inside_rows)` (the
/// line's label and scope, the stratum, its receivers) with its exposure
/// `ex`, the run's `response`, its competent receivers `comp` and its
/// fitted effects with their tile-jackknife record `fitted`. The program is
/// the run's drawn response, so its targets are counted from the run's
/// program genes.
pub(super) fn run_row(
    run: &Run<'_>,
    (line, stratum, inside_rows): (
        (&str, Scope),
        Option<&crate::lr_activity::ligand_effect::link_community_scope::CommunityScope>,
        &[u32],
    ),
    counts: &[f64],
    ex: &Exposure,
    response: &Response,
    comp: &[bool],
    fitted: (ScopeEffects, Jackknife),
) -> EffectRow {
    let base = run.base;
    let pair = PairData {
        ligand: base.ligand,
        receptor: base.receptor,
        ligand_counts: counts,
        receptor_counts: run.receptor_counts(),
        // the simulated ligand is one gene; the receptor is the real one,
        // or lifted under a receptor effect
        subunits: crate::lr_activity::ligand_effect::field_methods::SubunitCounts {
            ligand: None,
            receptor: run.receptor_subunits(),
        },
        // each run its own shuffles, as its own draws
        shuffle_seed: mix_seed(run.seed, 6),
        targets: &[],
        reweighted: None,
        n_removed: 0,
    };
    let at = super::super::export::ExportRun {
        ligand: base.ligand,
        receptor: base.receptor,
        scenario: run.scen,
        seed: run.seed,
    };
    // a group's stratum by its name, else by its line's
    let name = stratum.map_or(line.0, |c| &*c.name);
    let mut write = run.export.map(|export| {
        move |inputs: &StratumInputs<'_>, row: &EffectRow| {
            export.stratum(&at, name, inputs, row);
        }
    });
    let row = stratum_row(
        run.tissue,
        (line, stratum, inside_rows),
        &pair,
        (ex, std::slice::from_ref(response)),
        comp,
        fitted,
        write.as_mut().map(|w| w as InputsSink<'_>),
    );
    EffectRow {
        n_targets: base.target_weights.len(),
        ..row
    }
}
