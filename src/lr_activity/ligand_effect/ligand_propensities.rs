//! Every propensity a set of ligands' pairs will read, fitted together
//! before the pairs run.
//!
//! A pair's propensity is its ligand's: the exposure at a threshold on the
//! design, own ligand and niche ([`super::fits::LigandShare`]). Which
//! thresholds a ligand needs depends on its pairs: each pair reads the
//! exposures [`read_grid`] gives it, and fits a propensity at each one its
//! competent receivers can serve ([`Reads::runs`]), at its own threshold on every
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
use super::thresholds::{pair_exposure, read_grid, thresholds};
use rayon::prelude::*;
use std::borrow::Cow;

/// One ligand's own propensity columns and the exposures its pairs fit a
/// propensity at: each pair's own threshold first (the ones the adjustment steps
/// are read at, `own_thresholds` of them), then the curves' thresholds.
struct LigandNeeds {
    cols: Vec<Vec<f64>>,
    exposures: Vec<ExposedAt>,
    own_thresholds: usize,
}

/// What a propensity fit reads of an exposure: its threshold and who is
/// exposed at it.
struct ExposedAt {
    tau: f64,
    t: Vec<bool>,
}

/// What the pairs `group` (indices into `prep.pairs`, one ligand) read, the
/// ligand's counts being `counts` (its own, or a null draw's): each pair's
/// own exposure ([`pair_exposure`], its threshold read over its own
/// competent receivers) and the curve's exposures beside it.
fn needs(prep: &Prepared, group: &[usize], counts: &[f64]) -> LigandNeeds {
    let (tissue, opts) = (&prep.tissue, &prep.eopts);
    let ligand_exposure = Exposure::build(tissue, counts, opts);
    let rows = Rows::cells(tissue);
    let mut exposures: Vec<ExposedAt> = Vec::new();
    let mut own_taus: Vec<u64> = Vec::new();
    for &k in group {
        let levels = competence_levels(tissue, &prep.receptor_counts(&prep.pairs[k]), opts);
        let ex = pair_exposure(rows, &ligand_exposure, &levels, opts);
        let taus = thresholds(rows, &ex, &levels, opts);
        for (g, x) in read_grid(rows, &ex, &taus, &levels, opts)
            .into_iter()
            .enumerate()
        {
            let fitted = Reads::of(rows, &x, &levels, opts).runs(opts.fit_thin);
            let x_tau = x.tau;
            if g == 0 && fitted && !own_taus.contains(&x_tau.to_bits()) {
                own_taus.push(x_tau.to_bits());
            }
            let known = exposures.iter().any(|e| e.tau.to_bits() == x_tau.to_bits());
            if fitted && !known {
                let t = match x {
                    Cow::Owned(x) => x.t,
                    Cow::Borrowed(x) => x.t.clone(),
                };
                exposures.push(ExposedAt { tau: x_tau, t });
            }
        }
    }
    // the pairs' own thresholds first: the ones the adjustment steps are read at
    exposures.sort_by_key(|x| !own_taus.contains(&x.tau.to_bits()));
    LigandNeeds {
        cols: ligand_cols(&ligand_exposure),
        exposures,
        own_thresholds: own_taus.len(),
    }
}

/// One share per group of `groups` (each a ligand's pairs, its counts in
/// `counts`), holding every propensity its pairs will read, all fitted
/// together: per design (the full one, and with `sensitivity`'s steps each
/// adjustment step's at the pairs' own thresholds), one batched solve over every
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
    let shares: Vec<LigandShare> = needs
        .iter()
        .map(|n| {
            LigandShare::with_own_thresholds(n.exposures[..n.own_thresholds].iter().map(|x| x.tau))
        })
        .collect();
    let steps: Vec<(DesignView<'_>, usize)> = match sensitivity.steps {
        true => (tissue.steps.iter().enumerate())
            .map(|(k, s)| (s.design.view(&tissue.design), k))
            .collect(),
        false => Vec::new(),
    };
    let budget = super::memory::pair_memory_budget(prep.memory_budget) / (1 + steps.len());
    let fill = |design: DesignView<'_>, step: Option<usize>| -> anyhow::Result<()> {
        // every exposure on the full design; the pairs' own thresholds on a step's
        let read = |n: &LigandNeeds| match step {
            None => n.exposures.len(),
            Some(_) => n.own_thresholds,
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
