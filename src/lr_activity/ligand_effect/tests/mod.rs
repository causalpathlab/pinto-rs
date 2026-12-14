mod adjustment;
mod averaging;
mod batched_propensity;
mod benchmark;
mod cell_type_strata;
mod clusters;
mod combining;
mod covariates;
mod curve_quantiles;
#[cfg(feature = "view")]
mod dose_response;
mod exposure_thresholds;
mod field_methods;
mod field_methods_reference;
mod interface;
mod link_community;
mod marginal_run;
mod memory;
mod null_draws;
mod only;
mod overlap;
mod pairs;
mod planted_cell_type;
mod planted_community;
#[cfg(feature = "view")]
mod potential_outcomes;
mod propensity_coefficients;
#[cfg(feature = "view")]
mod propensity_curves;
mod propensity_influence;
#[cfg(feature = "view")]
mod receivers;
mod regions;
mod reporting;
mod simulate;
mod single_scenario;
mod stratified;
mod stratum_kind;
mod targets;
mod tile_jackknife;

// * Shared helpers

use super::crossfit::{CrossFit, DesignView};
use super::dose::Exposure;
use super::effects::{effects_on, Effects, Sensitivity};
use super::estimate::estimate_pair;
use super::fits::{Rows, ThresholdFits};
use super::options::EffectOpts;
use super::overlap::{overlap_terms_with, propensity, NuisanceOpts, OverlapTerms, PairInputs};
use super::regression::standardize;
use super::response::Response;
use super::simulate::{calibrate_producers, Scenario, SimBase, SimRow, SimShared};
use super::tissue::Tissue;
use crate::lr_activity::input::UNASSIGNED;

/// [`crate::lr_activity::ligand_effect::effects::effects_on`] with the
/// threshold's propensities fitted for it.
pub(super) fn fitted_effects(
    rows: Rows<'_>,
    x: &Exposure,
    r: &Response,
    levels: &[Vec<bool>],
    sens: Sensitivity,
    opts: &EffectOpts,
) -> anyhow::Result<Effects> {
    let fits = ThresholdFits::new(rows, x, levels, opts)?.with_steps(rows, sens.steps, opts)?;
    effects_on(rows, &fits, r, sens, opts)
}

/// One benchmark run, the pair's shared ingredients computed for it alone.
pub(super) fn run_sim(
    tissue: &Tissue,
    base: &SimBase<'_>,
    scen: &Scenario,
    opts: &EffectOpts,
    seed: u64,
) -> anyhow::Result<SimRow> {
    run_sim_with(tissue, base, scen, opts, seed, None)
}

/// [`run_sim`], the program genes drawn with `reference_data` when given.
pub(super) fn run_sim_with(
    tissue: &Tissue,
    base: &SimBase<'_>,
    scen: &Scenario,
    opts: &EffectOpts,
    seed: u64,
    reference_data: Option<&super::simulate::reference_data::ReferenceProgramGenes>,
) -> anyhow::Result<SimRow> {
    let shared = SimShared {
        producers: calibrate_producers(tissue, base.ligand_counts),
        gene_fields: &[],
        field: None,
        reference_data,
        communities: None,
        cell_types: None,
        effect_sign_mix: 0.0,
        export: None,
    };
    super::simulate::simulate(tissue, base, &shared, scen, opts, seed)
}

/// Cross-fit both nuisances on a (possibly nested) design and return the
/// per-row estimator pieces, `pair.extra` given on the raw scale. The
/// estimator itself fits the propensity once for every fit that shares it
/// (`propensity`, `overlap_terms_with`).
pub(super) fn overlap_terms(
    design: DesignView<'_>,
    cf: &CrossFit,
    pair: &PairInputs<'_>,
    opts: &NuisanceOpts,
) -> anyhow::Result<OverlapTerms> {
    let extra: Vec<Vec<f64>> = pair.extra.iter().map(|c| standardize(c)).collect();
    let extra: Vec<&[f64]> = extra.iter().map(|c| c.as_slice()).collect();
    let pair = PairInputs {
        extra: &extra,
        ..*pair
    };
    let e = propensity(design, cf, pair.t, &extra, opts)?.e;
    overlap_terms_with(design, cf, &pair, &e, opts, false)
}

/// Cell coordinates and contacts.
pub(super) type Lattice = (Vec<Option<(f32, f32)>>, Vec<(usize, usize)>);

/// A `side` by `side` grid of cells 10 apart, cell `i` in column `i % side`
/// and row `i / side`, and its four-neighbour contacts `(i, i + 1)` and
/// `(i, i + side)`, leaving out those where `cut` holds.
pub(super) fn lattice_cut(side: usize, cut: impl Fn(usize, usize) -> bool) -> Lattice {
    let n = side * side;
    let coords = (0..n)
        .map(|i| Some(((i % side) as f32 * 10.0, (i / side) as f32 * 10.0)))
        .collect();
    let mut pairs = Vec::new();
    for i in 0..n {
        if i % side + 1 < side && !cut(i, i + 1) {
            pairs.push((i, i + 1));
        }
        if i / side + 1 < side && !cut(i, i + side) {
            pairs.push((i, i + side));
        }
    }
    (coords, pairs)
}

/// [`lattice_cut`] with every contact kept.
pub(super) fn lattice(side: usize) -> Lattice {
    lattice_cut(side, |_, _| false)
}

/// The contacts of `copies` [`lattice`]s numbered one after another, none
/// between them.
pub(super) fn lattice_contacts(side: usize, copies: usize) -> Vec<(usize, usize)> {
    let (_, pairs) = lattice(side);
    let per = side * side;
    (0..copies)
        .flat_map(|s| pairs.iter().map(move |&(i, j)| (i + s * per, j + s * per)))
        .collect()
}

/// Three named cell types and the unassigned.
pub(super) fn type_names() -> Vec<Box<str>> {
    ["CT1", "CT2", "CT3", UNASSIGNED].map(Into::into).to_vec()
}

/// The rows where `mask` holds, ascending.
/// An estimate `theta` with SE `se` and `df` degrees of freedom, of 100
/// receivers, 40 exposed.
pub(super) fn est(
    theta: f64,
    se: f64,
    df: f64,
) -> crate::lr_activity::ligand_effect::inference::Estimate {
    crate::lr_activity::ligand_effect::inference::Estimate {
        theta,
        se,
        n: 100,
        n_treated: 40,
        mean_h: 0.2,
        ess: 80.0,
        df,
    }
}

pub(super) fn rows_of(mask: &[bool]) -> Vec<u32> {
    (0..mask.len() as u32)
        .filter(|&i| mask[i as usize])
        .collect()
}

/// A `pinto lra` run's manifest in `dir`, recording nothing yet.
pub(super) fn manifest_in(dir: &std::path::Path) -> std::path::PathBuf {
    let manifest = dir.join("run.pinto.json");
    crate::util::metadata::PintoMetadata {
        command: "lra".into(),
        ..Default::default()
    }
    .write(&manifest)
    .unwrap();
    manifest
}

/// `{out}.lra.parquet`, the marginal run's contact-effect table.
pub(super) fn lra_path(out: &str) -> String {
    super::link_community_scope::table_and_thresholds_paths(out, &[], None).0
}

use crate::lr_activity::ligand_effect::simulate::{GroupKind, StratumKey, StratumRead};

/// A run's reads on its receiver cell types.
fn type_reads(r: &SimRow) -> Vec<&StratumRead> {
    GroupKind::CellType.reads(r).collect()
}

/// A run's reads on its link communities.
fn community_reads(r: &SimRow) -> Vec<&StratumRead> {
    GroupKind::LinkCommunity.reads(r).collect()
}

/// A group read's link community or cell type code.
fn code(r: &StratumRead) -> i64 {
    match r.stratum {
        StratumKey::LinkCommunity(k) | StratumKey::CellType(k) => k,
        StratumKey::Whole | StratumKey::PlantedRegion(_) => {
            panic!("the whole tissue and the planted region are no group")
        }
    }
}
