//! Every propensity a set of ligands' pairs will read, fitted together
//! before the pairs run.
//!
//! A pair's propensity is its ligand's: the exposure at a threshold on the
//! design, own ligand and niche ([`super::fits::LigandShare`]). Which
//! thresholds a ligand needs depends on its pairs: each pair reads the
//! exposures [`read_grid`] gives it, and fits a propensity at each one its
//! competent receivers can serve ([`Reads::runs`]), at the headline on every
//! adjustment step's design too. Those are collected from the pairs by the
//! same functions the pairs read them with, and then every ligand's every
//! exposure is fitted in one batched solve per design
//! ([`super::batched_propensity`]).

use super::batched_propensity::{fit_tasks, Task};
use super::crossfit::DesignView;
use super::dose::Exposure;
use super::effects::Sensitivity;
use super::estimate::competence_levels;
use super::fits::{ligand_cols, LigandShare, Reads, Rows};
use super::pipeline::Prepared;
use super::thresholds::{read_grid, thresholds};
use rayon::prelude::*;
use std::borrow::Cow;

/// One ligand's own propensity columns and the exposures its pairs fit a
/// propensity at, the headline first (the adjustment steps' too).
struct LigandNeeds {
    cols: Vec<Vec<f64>>,
    exposures: Vec<Exposure>,
}

/// What the pairs `group` (indices into `prep.pairs`, one ligand) read, the
/// ligand's counts being `counts` (its own, or a null draw's).
fn needs(prep: &Prepared, group: &[usize], counts: &[f64]) -> LigandNeeds {
    let (tissue, opts) = (&prep.tissue, &prep.eopts);
    let ex = Exposure::build(tissue, counts, opts);
    let rows = Rows::cells(tissue);
    let mut exposures: Vec<Exposure> = Vec::new();
    for &k in group {
        let levels = competence_levels(tissue, &prep.receptor_counts(&prep.pairs[k]), opts);
        let taus = thresholds(&ex, &levels, opts);
        for x in read_grid(rows, &ex, &taus, &levels, opts) {
            let fitted = Reads::of(rows, &x, &levels, opts).runs(opts.fit_thin);
            let known = exposures.iter().any(|e| e.tau.to_bits() == x.tau.to_bits());
            if fitted && !known {
                exposures.push(Cow::into_owned(x));
            }
        }
    }
    // the headline first: the one the adjustment steps are read at
    exposures.sort_by_key(|x| x.tau.to_bits() != ex.tau.to_bits());
    LigandNeeds {
        cols: ligand_cols(&ex),
        exposures,
    }
}

/// One share per group of `groups` (each a ligand's pairs, its counts in
/// `counts`), holding every propensity its pairs will read, all fitted
/// together: per design (the full one, and with `sensitivity`'s steps each
/// adjustment step's at the headline), one batched solve over every
/// ligand, the designs side by side, splitting the memory budget.
pub(super) fn ligand_shares(
    prep: &Prepared,
    groups: &[&Vec<usize>],
    counts: &[Vec<f64>],
    sensitivity: Sensitivity,
) -> anyhow::Result<Vec<LigandShare>> {
    let tissue = &prep.tissue;
    let needs: Vec<LigandNeeds> = groups
        .par_iter()
        .zip(counts)
        .map(|(g, c)| needs(prep, g, c))
        .collect();
    let shares: Vec<LigandShare> = groups.iter().map(|_| LigandShare::default()).collect();
    let steps: Vec<(DesignView<'_>, usize)> = match sensitivity.steps {
        true => (tissue.steps.iter().enumerate())
            .map(|(k, s)| (s.design.view(&tissue.design), k))
            .collect(),
        false => Vec::new(),
    };
    let budget = super::memory::pair_memory_budget(prep.memory_budget) / (1 + steps.len());
    let fill = |design: DesignView<'_>, step: Option<usize>| -> anyhow::Result<()> {
        // every exposure on the full design; the headline on a step's
        let read = |n: &LigandNeeds| match step {
            None => n.exposures.len(),
            Some(_) => n.exposures.len().min(1),
        };
        let mut owners = Vec::new();
        let mut tasks = Vec::new();
        for (g, need) in needs.iter().enumerate() {
            for x in &need.exposures[..read(need)] {
                owners.push((g, x.tau));
                tasks.push(Task {
                    t: &x.t,
                    cols: need.cols.iter().map(Vec::as_slice).collect(),
                });
            }
        }
        let fitted = fit_tasks(
            design,
            &tissue.cf,
            &tasks,
            prep.eopts.nuisance.ridge,
            Some(budget),
        )?;
        for ((g, tau), p) in owners.into_iter().zip(fitted) {
            shares[g].insert(tau, step, p);
        }
        Ok(())
    };
    super::timing::time(super::timing::LOGISTIC, || {
        let main = std::iter::once((tissue.design.view(), None));
        let all: Vec<(DesignView<'_>, Option<usize>)> = main
            .chain(steps.iter().map(|&(v, k)| (v, Some(k))))
            .collect();
        all.into_par_iter()
            .try_for_each(|(view, step)| fill(view, step))
    })?;
    Ok(shares)
}
