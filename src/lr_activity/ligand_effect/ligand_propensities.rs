//! Every propensity a set of ligands' pairs will read, fitted together
//! before the pairs run.
//!
//! A pair's propensity is its ligand's: the exposure at a threshold on the
//! design, own ligand and niche ([`super::fits::LigandShare`]). Which
//! thresholds a ligand needs depends on its pairs (each pair's headline and
//! curve thresholds, [`super::thresholds`]), so they are collected from the
//! pairs first, by the same reads the pairs make, and then every ligand's
//! every threshold on the stratum's design, and every adjustment step's at
//! the headline, is fitted in one batched solve per design
//! ([`super::batched_propensity`]). A threshold no pair turns out to read
//! costs one fit too many; one a pair reads that was not collected is fitted
//! on first use, as before.

use super::batched_propensity::{fit_tasks, Task};
use super::dose::Exposure;
use super::effects::Sensitivity;
use super::estimate::competence_levels;
use super::fits::{LigandShare, Reads, Rows};
use super::overlap::Propensity;
use super::pairs::Pair;
use super::pipeline::Prepared;
use super::regression::standardize;
use super::thresholds::{threshold_grid, thresholds};
use rayon::prelude::*;

/// Thresholds read, each with its exposure of every row.
type Exposures = Vec<(f64, Vec<bool>)>;

/// One ligand's exposure side and the thresholds its pairs read.
struct LigandNeeds {
    /// Own ligand and niche, standardized: the propensity's own columns.
    cols: [Vec<f64>; 2],
    /// Each threshold read (headline or curve) with its exposure.
    main: Exposures,
    /// The headline thresholds the adjustment steps are read at.
    steps: Exposures,
}

/// What the pairs `group` (indices into `prep.pairs`, one ligand) read:
/// every threshold of every pair whose fits run, and with `sensitivity`'s
/// steps each pair's headline.
fn needs(prep: &Prepared, group: &[usize], sensitivity: Sensitivity) -> LigandNeeds {
    let (tissue, opts) = (&prep.tissue, &prep.eopts);
    let lig = prep.ligand_counts(&prep.pairs[group[0]]);
    let ex = Exposure::build(tissue, &lig, opts);
    let cols = [standardize(&ex.own), standardize(&ex.niche)];
    let rows = Rows::cells(tissue);
    let (mut main, mut steps): (Exposures, Exposures) = (Vec::new(), Vec::new());
    let add = |list: &mut Exposures, x: &Exposure| {
        if !list.iter().any(|(tau, _)| tau.to_bits() == x.tau.to_bits()) {
            list.push((x.tau, x.t.clone()));
        }
    };
    for &k in group {
        let pair: &Pair = &prep.pairs[k];
        let levels = competence_levels(tissue, &prep.receptor_counts(pair), opts);
        let reads = |x: &Exposure| opts.fit_thin || Reads::of(rows, x, &levels, opts).competent;
        // A headline with no estimate ends the pair: nothing else is read.
        if !reads(&ex) {
            continue;
        }
        add(&mut main, &ex);
        if sensitivity.steps {
            add(&mut steps, &ex);
        }
        for &tau in threshold_grid(&ex, &thresholds(&ex, &levels, opts))
            .iter()
            .skip(1)
        {
            let at = ex.at(tau);
            if reads(&at) {
                add(&mut main, &at);
            }
        }
    }
    LigandNeeds { cols, main, steps }
}

/// One share per group of `groups` (each a ligand's pairs), holding every
/// propensity its pairs will read, all fitted together: per design (the
/// full one, then each adjustment step's), one batched solve over every
/// ligand's thresholds.
pub(super) fn ligand_shares(
    prep: &Prepared,
    groups: &[&Vec<usize>],
    sensitivity: Sensitivity,
) -> anyhow::Result<Vec<LigandShare>> {
    let (tissue, opts) = (&prep.tissue, &prep.eopts);
    let clock = std::time::Instant::now();
    let needs: Vec<LigandNeeds> = groups
        .par_iter()
        .map(|g| needs(prep, g, sensitivity))
        .collect();
    let read = clock.elapsed().as_secs_f64();
    let shares: Vec<LigandShare> = groups.iter().map(|_| LigandShare::default()).collect();
    let fill = |design: super::crossfit::DesignView<'_>,
                step: Option<usize>,
                pick: &dyn Fn(&LigandNeeds) -> &Exposures|
     -> anyhow::Result<()> {
        let mut owners = Vec::new();
        let mut tasks = Vec::new();
        for (g, need) in needs.iter().enumerate() {
            for (tau, t) in pick(need) {
                owners.push((g, *tau));
                tasks.push(Task {
                    t,
                    cols: need.cols.iter().map(|c| c.as_slice()).collect(),
                });
            }
        }
        if tasks.is_empty() {
            return Ok(());
        }
        let fitted = super::timing::time(super::timing::LOGISTIC, || {
            fit_tasks(
                design,
                &tissue.cf,
                &tasks,
                opts.nuisance.ridge,
                prep.memory_budget,
            )
        })?;
        for ((g, tau), f) in owners.into_iter().zip(fitted) {
            shares[g].insert(tau, step, Propensity::of(f));
        }
        Ok(())
    };
    // The full design and every step's, side by side: each solve is over
    // few blocks when the ligands are few.
    let designs: Vec<(super::crossfit::DesignView<'_>, Option<usize>)> =
        std::iter::once((tissue.design.view(), None))
            .chain(
                tissue
                    .steps
                    .iter()
                    .enumerate()
                    .filter(|_| sensitivity.steps)
                    .map(|(k, s)| (s.design.view(&tissue.design), Some(k))),
            )
            .collect();
    designs
        .into_par_iter()
        .try_for_each(|(view, step)| match step {
            None => fill(view, None, &|n| &n.main),
            Some(_) => fill(view, step, &|n| &n.steps),
        })?;
    log::info!(
        "Propensities of {} ligands: their pairs' thresholds read in {read:.1}s, fitted in {:.1}s",
        groups.len(),
        clock.elapsed().as_secs_f64() - read
    );
    Ok(shares)
}
