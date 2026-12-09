//! `lra-simulate`'s single-scenario mode: one scenario, its effect planted on
//! some pairs and withheld on as many others under the same hidden field, in
//! one call that a sweep scores by AUROC and AUPRC (one call per point and
//! seed, many calls at once).

use super::{
    benchmark_pairs, fit_reference_program_genes, planted_region, prepare, real_gene_confounder,
    PairSim, Progress,
};
use crate::lr_activity::ligand_effect::memory::{pair_memory, pair_workers, run_bounded};
use crate::lr_activity::ligand_effect::options::{self, EffectOpts};
use crate::lr_activity::ligand_effect::simulate::{
    self, ConfounderKind, PairAssignment, Scenario, ScenarioKeys, SimRow, SimShared, SingleScenario,
};
use crate::lr_activity::ligand_effect::{output, reference, shard, RunInputs, LOG_TARGET};
use crate::util::common::*;
use crate::util::metadata::FieldMethodsRecord;
use anyhow::Context;
use legume_numeric::matrix::rand_util::mix_seed;
use serde_json::json;
use std::path::Path;

/// Mixed into `--seed` for the call's hidden field: no abundance rank
/// reaches it, so the field's stream is apart from every pair's.
const FIELD_SALT: u64 = u64::MAX;

/// Mixed into `--seed` for the random pair draw ([`random_labels`]), apart
/// from the field's stream and every pair's.
const DRAW_SALT: u64 = u64::MAX - 1;

/// Planted and null pairs by abundance rank: the top `planted + null` of the
/// `available` ranks, the fewer label (null when the counts are equal)
/// spread evenly among the more, at rank `⌊(k + ½) m / few⌋` for its `k`-th
/// pair of `few` over `m` ranks, as Bresenham's line algorithm spreads its
/// steps (Bresenham 1965, IBM Systems Journal 4(1):25-30). Both labels then
/// have the same mean abundance rank to within one, whatever the counts:
/// ligand abundance sorts them no further. Equal counts alternate, even
/// ranks planted. With fewer ranks than asked, each label keeps its asked
/// share, at least one of each while two ranks are left.
pub fn interleaved_ranks(available: usize, planted: usize, null: usize) -> Vec<(usize, bool)> {
    let (m, n1) = label_shares(available, planted, null);
    let n0 = m - n1;
    let (few, label) = if n1 < n0 { (n1, true) } else { (n0, false) };
    let mut planted_at = vec![!label; m];
    for k in 0..few {
        planted_at[(2 * k + 1) * m / (2 * few)] = label;
    }
    planted_at.into_iter().enumerate().collect()
}

/// The pairs a call labels of the `available` and how many of them are
/// planted: all `planted + null` asked while there are as many, else each
/// label its asked share, at least one of each while two are left.
fn label_shares(available: usize, planted: usize, null: usize) -> (usize, usize) {
    let asked = planted + null;
    let m = asked.min(available);
    let n1 = match m {
        0 | 1 => m,
        _ if m == asked => planted,
        _ => ((2 * m * planted + asked) / (2 * asked)).clamp(1, m - 1),
    };
    (m, n1)
}

/// Planted and null pairs drawn at random from the `available` ranks: the
/// ranks ordered by `mix_seed(draw_seed, rank)`, the first `planted` of the
/// order planted and the next `null` null (with fewer ranks than asked, each
/// label keeps its share as [`interleaved_ranks`] keeps it), returned in rank
/// order. A function of `draw_seed` and the ranks alone, so every shard of a
/// call draws the same pairs.
pub fn random_labels(
    available: usize,
    planted: usize,
    null: usize,
    draw_seed: u64,
) -> Vec<(usize, bool)> {
    let (m, n1) = label_shares(available, planted, null);
    let mut order: Vec<usize> = (0..available).collect();
    order.sort_by_cached_key(|&r| (mix_seed(draw_seed, r as u64), r));
    let mut drawn: Vec<(usize, bool)> = order
        .into_iter()
        .take(m)
        .enumerate()
        .map(|(k, r)| (r, k < n1))
        .collect();
    drawn.sort_unstable();
    drawn
}

/// Remove an earlier single-scenario call's table and sidecar under `out`:
/// its sidecar would mark the next call complete before it is, and its
/// table would pass for the next call's should that one fail.
pub fn clear_single_outputs(out: &str) -> anyhow::Result<()> {
    let earlier = [
        output::lra_simulate_sidecar_path(out),
        output::lra_simulate_path(out),
        output::lra_simulate_by_stratum_path(out),
    ];
    for path in &earlier {
        crate::util::staging::remove_file_if_present(path)
            .with_context(|| format!("removing the earlier {path}"))?;
    }
    Ok(())
}

/// A benchmarked pair of the call.
struct Labelled {
    /// Its abundance rank among the pairs fit to benchmark
    /// ([`benchmark_pairs`]).
    rank: usize,
    /// Its index in the run's pairs.
    pair: usize,
    planted: bool,
    /// `mix_seed(--seed, rank)`: what its draws start from, the scenario's
    /// `rep` mixed in as the built-in grid does ([`simulate::simulate`]).
    seed: u64,
}

/// One scenario ([`SingleScenario`]) on the run: the `planted` pairs carry
/// its effect, the `null` pairs none, every pair the same hidden field, drawn
/// once from `--seed` and `rep`, the labels interleaved by abundance rank
/// ([`interleaved_ranks`]). Pairs run at once as memory allows
/// ([`run_bounded`]), each from its own seed, so a pair's rows, given its
/// rank and label, are the same whatever else the call holds and however
/// many threads run it; the one exception is `realgene`, whose gene is the
/// most abundant one outside the call's pairs and so can change with how
/// many pairs it asks for. Earlier outputs under `out` are removed first
/// ([`clear_single_outputs`]), as the command does before reading data. It
/// writes `{out}.lra-simulate.parquet` ([`output::write_sim_scored`]), then,
/// last and atomically, `{out}.lra-simulate.json`, and records nothing in
/// the run's manifest.
pub fn run_simulate_one(
    inp: &RunInputs<'_>,
    one: &SingleScenario,
    shard: Option<shard::Shard>,
) -> anyhow::Result<()> {
    let a = &inp.settings;
    // a shard leaves a merged call's outputs alone: only the merge writes them
    if shard.is_none() {
        clear_single_outputs(a.out)?;
    }
    let prep = prepare(inp)?;
    let tissue = &prep.tissue;
    // The benchmark plants on one competence threshold.
    let eopts = &EffectOpts {
        competences: &options::BENCHMARK_COMPETENCE,
        ..prep.eopts
    };
    let region = planted_region(tissue, a.plant_region)?;
    let communities = super::sim_communities(inp, &prep)?;
    let cell_types = super::sim_cell_types(inp, &prep)?;
    let scen = Scenario {
        region,
        ..one.scenario
    };
    // a random draw is from every pair fit to benchmark, the ranks from the top
    let draw_seed = (one.assignment == PairAssignment::Random)
        .then(|| mix_seed(mix_seed(a.seed, DRAW_SALT), scen.rep as u64));
    let wanted = match draw_seed {
        Some(_) => usize::MAX,
        None => one.planted + one.null,
    };
    let order = benchmark_pairs(&prep, eopts, wanted, region)?;
    if draw_seed.is_some() {
        info!(
            target: LOG_TARGET,
            "Drawing the pairs at random of {} with receivers to benchmark on",
            order.len()
        );
    }
    let labels = match draw_seed {
        Some(s) => random_labels(order.len(), one.planted, one.null, s),
        None => interleaved_ranks(order.len(), one.planted, one.null),
    };
    let labelled: Vec<Labelled> = labels
        .into_iter()
        .map(|(rank, planted)| Labelled {
            rank,
            pair: order[rank],
            planted,
            seed: mix_seed(a.seed, rank as u64),
        })
        .collect();
    let n1 = labelled.iter().filter(|l| l.planted).count();
    let n0 = labelled.len() - n1;
    anyhow::ensure!(
        n0 >= 1,
        "only {} pair can be benchmarked; a call needs a planted and a null pair",
        order.len()
    );
    if (n1, n0) != (one.planted, one.null) {
        warn!(
            target: LOG_TARGET,
            "{n1} planted and {n0} null pairs of the {} and {} asked: no more pairs have the \
             receivers to benchmark on",
            one.planted,
            one.null
        );
    }
    if n1 + n0 < 20 {
        warn!(
            target: LOG_TARGET,
            "{n1} planted and {n0} null pairs: AUROC and AUPRC over fewer than 20 rows are coarse"
        );
    }
    let benchmarked: Vec<usize> = labelled.iter().map(|l| l.pair).collect();
    // The real gene is needed only where a field is drawn from it.
    let field_used = scen.ligand_field_pve != 0.0 || scen.response_field_pve != 0.0;
    let confounder = if field_used && scen.confounder == ConfounderKind::RealGene {
        let (g, counts) = real_gene_confounder(&prep, &benchmarked).ok_or_else(|| {
            anyhow::anyhow!(
                "confounder=realgene: no gene outside the call's {} pairs is left to play the \
                 real-gene confounder; ask for fewer pairs (--pairs, --null-pairs) or another \
                 confounder",
                benchmarked.len()
            )
        })?;
        let name = inp.axis.feature_names()[g].clone();
        info!(target: LOG_TARGET, "Real-gene confounder: {name}");
        Some((name, counts))
    } else {
        None
    };
    let gene = confounder.as_ref().map(|(_, c)| c.as_slice());
    let field_seed = mix_seed(mix_seed(a.seed, FIELD_SALT), scen.rep as u64);
    let field = simulate::confounding(tissue, gene, &[], &scen, field_seed)?;

    info!(
        target: LOG_TARGET,
        "Simulating one scenario on {n1} planted and {n0} null pairs..."
    );
    let reference_data = fit_reference_program_genes(&prep, a, &benchmarked)?;
    let mine: Vec<usize> = match shard {
        Some(s) => {
            let pair_of_run: Vec<usize> = labelled.iter().map(|l| l.pair).collect();
            let groups: Vec<Vec<usize>> = (0..labelled.len()).map(|j| vec![j]).collect();
            super::sim_shard_runs(&prep, eopts, &pair_of_run, &groups, s)
        }
        None => (0..labelled.len()).collect(),
    };
    let reference = prep
        .reference_record
        .as_deref()
        .map(|p| -> anyhow::Result<_> {
            Ok(json!({
                "path": crate::lr_activity::recorded(p),
                "sha256": reference::sha256_file(p)?,
            }))
        })
        .transpose()?;
    // the sidecar but for its pairs and table, which the finish fills in
    let record = json!({
        "command": "lra-simulate",
        "mode": "single-scenario",
        "version": env!("CARGO_PKG_VERSION"),
        "seed": a.seed,
        "rep": scen.rep,
        "scenario": ScenarioKeys::from(&scen),
        "plant_region": a.plant_region,
        "plant_link_communities": simulate::PlantLinkCommunities::asked(a.plant_link_communities, a.min_receivers),
        "link_communities": communities.as_ref().map(|c| {
            c.communities
                .iter()
                .filter_map(simulate::SimCommunity::link_community)
                .collect::<Vec<i64>>()
        }),
        "plant_cell_types": super::planted_groups(a)["plant_cell_types"],
        "cell_types": cell_types.as_ref().map(|c| simulate::SimCellTypes::names(Some(c))),
        // recorded only when asked, so an earlier call's sidecar still matches
        "effect_sign_mix": (a.effect_sign_mix > 0.0).then_some(a.effect_sign_mix),
        "reference_data": reference_data.as_ref().map(|r| r.provenance()),
        "planted": n1,
        "null": n0,
        "asked": {"planted": one.planted, "null": one.null},
        "assignment": crate::util::cli::value_name(&one.assignment),
        "assignment_rule": one.assignment.rule(),
        "eligible_pairs": order.len(),
        "draw_seed": draw_seed,
        "seeds": "pair: mix_seed(seed, rank), rep mixed in per run; hidden field: \
                  mix_seed(mix_seed(seed, 2^64 - 1), rep), one for every pair; random pair \
                  draw: draw_seed = mix_seed(mix_seed(seed, 2^64 - 2), rep)",
        "field_sha256": simulate::field_sha256(&field),
        "real_gene_confounder": confounder.as_ref().map(|(n, _)| &**n),
        "reference": reference,
        "options": super::recorded_options(a, &prep),
    });
    let finish = shard::SimFinish::One {
        plant_region: a.plant_region.map(str::to_string),
        record: serde_json::to_string(&record)?,
        cell_types: simulate::SimCellTypes::names(cell_types.as_ref()),
    };
    // every run of the call, for the run key: its shards' and its export's
    let described: Vec<String> = labelled
        .iter()
        .map(|l| {
            let p = &prep.pairs[l.pair];
            format!("{}:{}:{}:{}", p.ligand, p.receptor, l.planted, l.seed)
        })
        .collect();
    let described = format!("{scen:?} {described:?}");
    let run_key = shard::sim_run_key(&prep.tissue_key, &finish, &described);
    let export = super::sim_export(inp, &prep, &run_key)?;
    let pb = Progress::new(mine.len(), "benchmark runs");
    // Each run holds about a pair's worth of vectors, and its pair's counts.
    // and the receivers' copula factors under reference data
    let factors = reference_data.as_ref().map_or(0, |r| r.copula_rank());
    let per_run = pair_memory(50 + 2 + factors, tissue);
    let workers = pair_workers(per_run, tissue, prep.memory_budget);
    let runs: Vec<anyhow::Result<shard::SimRun>> = run_bounded(&mine, workers, |&j| {
        let l = &labelled[j];
        let p = &prep.pairs[l.pair];
        let pair = PairSim::new(&prep, eopts, p, reference_data.as_ref());
        let base = pair.base(p, gene);
        let shared = SimShared {
            producers: simulate::calibrate_producers(tissue, base.ligand_counts),
            gene_fields: &[],
            field: Some(&field),
            reference_data: reference_data.as_ref(),
            communities: communities.as_ref(),
            cell_types: cell_types.as_ref(),
            effect_sign_mix: a.effect_sign_mix,
            export: export.as_ref(),
        };
        let s = if l.planted {
            scen
        } else {
            Scenario {
                effect_pve: 0.0,
                noise_effect_pve: Some(scen.effect_pve),
                ..scen
            }
        };
        let r = simulate::simulate(tissue, &base, &shared, &s, eopts, l.seed)
            .with_context(|| format!("{}-{}", p.ligand, p.receptor))
            .map(|row| {
                let label = if l.planted { "planted" } else { "null" };
                super::run_done(p, label, row.seconds);
                shard::SimRun {
                    index: j,
                    row: Some(row),
                    rank: l.rank,
                    planted: l.planted,
                    seed: l.seed,
                }
            });
        pb.inc();
        vec![r]
    });
    pb.finish();
    let runs = runs.into_iter().collect::<anyhow::Result<Vec<_>>>()?;
    let export = export.map(simulate::Export::finish).transpose()?;

    if let Some(s) = shard {
        return super::write_sim_shard(a.out, s, run_key, finish, export, labelled.len(), runs);
    }
    super::finish_sim(a.out, &finish, runs, export.as_ref())
}

/// A single-scenario call's end, every run in (`runs`, in order): the
/// scored table, `{out}.lra-simulate.parquet`
/// ([`output::write_sim_scored`]), then last and atomically the sidecar,
/// `record` with the pairs and the table filled in.
pub(super) fn finish_one(
    out: &str,
    (plant_region, cell_types): (Option<&str>, &[(i64, String)]),
    record: &str,
    runs: Vec<shard::SimRun>,
) -> anyhow::Result<()> {
    let table = output::lra_simulate_path(out);
    let sidecar = output::lra_simulate_sidecar_path(out);
    // an earlier call's sidecar would mark this one complete before it is
    clear_single_outputs(out)?;
    let mut record: serde_json::Value = serde_json::from_str(record)?;
    // the forms the field methods read: the columns the tables hold
    let options: crate::util::metadata::LraOptions =
        serde_json::from_value(record["options"].clone())?;
    let read = FieldMethodsRecord::read_of(options.field_methods.as_ref());
    let planted: Vec<bool> = runs.iter().map(|r| r.planted).collect();
    let mut rows: Vec<SimRow> = Vec::with_capacity(runs.len());
    let mut pairs: Vec<serde_json::Value> = Vec::with_capacity(runs.len());
    for run in runs {
        let mut r = run
            .row
            .ok_or_else(|| anyhow::anyhow!("a single-scenario run without its row"))?;
        // Wall times differ from call to call: the sidecar keeps them, so the
        // table is the same bytes for the same call.
        let s = r.seconds;
        r.seconds = f64::NAN;
        pairs.push(json!({
            "ligand": &*r.ligand,
            "receptor": &*r.receptor,
            "rank": run.rank,
            "planted": run.planted,
            "seed": run.seed,
            "estimable": r.estimable(),
            "field_sha256": r.field_sha256.as_deref(),
            "seconds": s,
        }));
        rows.push(r);
    }
    output::write_sim_scored(&table, &rows, plant_region, &planted, read)?;
    let strata = output::write_sim_strata(out, (&rows[..], Some(&planted[..])), cell_types, read)?;
    record["strata_table"] = crate::lr_activity::recorded(Path::new(&strata)).into();
    let (n1, n0) = (record["planted"].clone(), record["null"].clone());
    record["pairs"] = pairs.into();
    record["table"] = crate::lr_activity::recorded(Path::new(&table)).into();
    // Read back from the written table: the sidecar can only follow it.
    record["table_sha256"] = reference::sha256_file(Path::new(&table))?.into();
    let mut text = serde_json::to_string_pretty(&record)?;
    text.push('\n');
    reference::write_atomic(Path::new(&sidecar), text.as_bytes())?;
    let shown = crate::util::staging::final_str;
    crate::util::staging::say(format!(
        "lra-simulate: wrote {n1} planted and {n0} null runs to {}, then {}",
        shown(&table),
        shown(&sidecar)
    ));
    Ok(())
}
