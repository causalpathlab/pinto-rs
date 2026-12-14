//! Effect of neighbour ligand on receivers (`pinto lra`, the default
//! `--method contact-effect`; `pinto lra simulate` benchmarks it).
//!
//! Co-expression scores ask whether a ligand and its receptor are detected
//! together across contacts. This asks what happens to a receiver's
//! response program when its contact neighbours carry the ligand, among
//! receivers comparable in everything else that could drive both: region,
//! section, cell identity, neighbour composition, depth and segmentation
//! bleed. The two answers disagree when co-location is confounded, and the
//! output puts them side by side.
//!
//! **Estimands** (per pair; pooled and per section). With `T` = contact
//! neighbours carry ligand above a threshold, `Y` = the receiver's signed
//! target program, `C` = the receiver's identity expresses the receptor:
//!
//! - `effect_dr`, the competent effect doubly robust (augmented overlap
//!   weighting), consistent if either the outcome model or the propensity
//!   is right: the controls and contrasts below are its;
//! - `effect_outcome`, the same effect by the outcome regression alone, the
//!   overlap-weighted `m₁ − m₀` in receptor-competent receivers, consistent
//!   if the outcome model is right;
//! - `effect_dr_incompetent`, the incompetent effect: the same in incompetent
//!   receivers (≈ 0 is a negative control);
//! - `effect_dr_contrast`, the contrast: competent effect − incompetent effect.
//!   Competence is read from identity bins, so competent and incompetent
//!   receivers are different cell types by construction and the contrast
//!   conflates the receptor with cell type; it says whether the effect is
//!   specific to receptor-carrying receivers;
//! - beside them: the field methods ([`field_methods`]: CellPhoneDB's
//!   mean and permutation p, SpatialDM's global Moran's I, NICHES's
//!   neighbourhood-to-cell value, pinto's co-expression log odds) on the
//!   same stratum's cells; `marginal_cor`, the correlation of response and contact
//!   ligand; `effect_unadj`, the exposed minus unexposed difference in mean
//!   response; `effect_ipw`, the competent effect by overlap weights alone,
//!   `effect_dr`'s other half, consistent if the propensity is right (the
//!   Hájek overlap-weighted contrast, the overlap population's effect, not
//!   inverse-probability weighting despite its name). `effect_ipw` and
//!   `effect_outcome` carry an SE, df, p and 95% interval. Each is averaged
//!   over the thresholds by its own evidence, so leans to its own largest z
//!   and its p is not the t reference's; the negative controls, averaged
//!   the same way, guard the doubly robust effect alone, and
//!   `effect_outcome` can target a different contrast when exposure is
//!   misclassified.
//!   Every estimator's SE is its delete-one-tile jackknife
//!   ([`jackknife::EstimatorJackknife`]): no full refit, the propensity
//!   and outcome coefficients moved per tile; NaN where a tile deletion
//!   leaves it undefined, as the warnings say.
//!
//! lra reports every estimator side by side, none above another, and the
//! reader chooses. Where one has to be read first, the run summary,
//! `run_lra` and the viewer read [`output::Estimator::default`] (the outcome
//! regression) unless the reader chooses another, and each says which it
//! reads; the warnings name every estimator they are about.
//!
//! **Across pairs** ([`report::report`]): nothing is judged. The causal
//! statistics (the competent effect, the effect in receptor-negative
//! receivers, their contrast) are reported as estimate, SE, df and
//! two-sided p: the effect's and the contrast's SE from the tile
//! jackknife, the receptor-negative effect's the clustered one. Co-expression, a
//! baseline, also gets Efron's local fdr ([`crate::util::local_fdr`])
//! within the pooled rows and within each section.
//!
//! "Effect" is a contrast of two stochastic interventions: each receiver's
//! dose drawn from its own plausible doses above versus below the
//! threshold. Identification rests on (1) a receiver depending on its
//! neighbours only through `T`, (2) no unmeasured confounding given the
//! confounders, (3) overlap, which the overlap weights make a matter of
//! target population rather than of variance, and (4) consistency in that
//! stochastic sense. The negative control probes (2).
//!
//! Layout:
//!
//! - the commands: [`pipeline`] runs them from input to tables, [`pairs`]
//!   and [`only`] pick the pairs from the [`mod@reference`] and [`targets`] reads
//!   the programs, [`genes`] reads the needed genes sparsely, [`memory`]
//!   says how many pairs run at once;
//! - the tissue: [`contacts`], [`folds`], [`confounders`] and [`receivers`]
//!   build [`tissue::Tissue`];
//! - one pair: [`estimate`] assembles it from [`dose`] and [`response`],
//!   [`thresholds`] fits each exposure threshold, [`fits`] holds the nuisance
//!   fits there, [`effects`] reads every estimand from them, [`curve`] adds
//!   the threshold-response curve, under the [`options`] asked for, into
//!   [`rows`];
//! - the estimator: [`overlap`], [`crossfit`] and [`regression`] estimate,
//!   [`jackknife`] gives every estimator its tile-jackknife SE and widens a
//!   region row's by the nuisance error,
//!   [`association`] reads the unadjusted comparisons, [`inference`] and
//!   [`averaging`] read and combine the estimates;
//! - across pairs: [`report`] adds the p-values, co-expression's local fdr
//!   and the warnings;
//! - around them: [`field_methods`] are the accepted field methods it is
//!   compared with on every table line, [`simulate`] benchmarks the estimator on this tissue with a planted
//!   effect, [`output`] writes and reads the tables, and [`timing`] sums the
//!   time per stage for the run log; `frame` puts one pair on a run's
//!   receivers for `pinto view`.

mod association;
mod averaging;
mod batched_propensity;
pub mod cell_type_strata;
mod confounders;
mod contacts;
mod crossfit;
mod curve;
mod dose;
#[cfg(feature = "view")]
pub mod dose_response;
mod effects;
mod estimate;
pub(crate) mod field_methods;
mod fits;
mod folds;
#[cfg(feature = "view")]
pub mod frame;
mod genes;
pub mod inference;
mod jackknife;
mod ligand_propensities;
#[cfg(feature = "view")]
pub mod link_cell_types;
pub mod link_community_scope;
mod memory;
mod null_draws;
pub mod only;
mod options;
pub mod output;
mod overlap;
mod pairs;
pub mod pipeline;
#[cfg(feature = "view")]
pub mod potential_outcomes;
mod propensity_coefficients;
#[cfg(feature = "view")]
pub mod propensity_curves;
mod propensity_influence;
mod receivers;
mod reference;
mod regression;
mod report;
mod response;
mod rows;
pub mod shard;
pub mod simulate;
pub mod stratified;
mod targets;
mod thresholds;
mod timing;
mod tissue;

#[cfg(test)]
mod tests;

pub use field_methods::FieldMethodOptions;
pub use options::{CurveQuantiles, ABF_PRIOR_SCALE, CURVE_QUANTILES};

/// Most quantiles `--curve-quantiles` takes, for the MCP schema.
#[cfg(feature = "view")]
pub const fn options_max_curve_quantiles() -> usize {
    options::MAX_CURVE_QUANTILES
}

use crate::lr_activity::args::{ReferenceSpecies, RegionJackknife};
use crate::util::cli::value_name;
use crate::util::common::*;
use crate::util::feature_axis::FeatureAxis;
use std::path::Path;

/// The target of the commands' log lines, whichever file they come from.
const LOG_TARGET: &str = module_path!();

/// The choices of the contact-effect analysis, each recorded in the
/// manifest (`outputs.lra.settings`) beside the table it made. All are
/// fixed but `abf_prior_scale` and `tile`, which `--abf-prior-scale` and
/// `--tile-width` set; the manifest records the values the run used.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Internals {
    /// Shares of a receiver identity bin detecting the receptor for its
    /// receivers to count as competent; the estimate averages over them.
    pub competence_grid: [f64; 3],
    /// The single competence threshold `lra-simulate` plants on.
    pub benchmark_competence: f64,
    /// Prior SD in multiples of the upper-median standard error, weighing
    /// the exposure thresholds: `--abf-prior-scale`, recorded as the run
    /// used it ([`options::ABF_PRIOR_SCALE`] by default).
    pub abf_prior_scale: f64,
    /// Fewest exposed and fewest unexposed receivers of a reported subgroup.
    pub min_arm: usize,
    /// Smallest effective sample size of a subgroup's overlap weights.
    pub min_ess: f64,
    /// Smallest mean overlap weight `e(1 − e)` of a subgroup.
    pub min_overlap: f64,
    /// Dimension of the receiver identity projection, and its bins (2^bits).
    pub identity_dim: usize,
    pub identity_bits: usize,
    /// Fewest measured genes in a pair's response program.
    pub min_targets: usize,
    /// Length scales of the regional confounder smooth, in contact lengths.
    pub scales: [f64; 2],
    /// Tile width for cross-fitting folds and variance clusters, in contact
    /// lengths: `--tile-width`, recorded as the run asked for it
    /// ([`TILE_WIDTH`] by default).
    pub tile: f64,
    pub folds: usize,
}

pub const INTERNALS: Internals = Internals {
    competence_grid: options::COMPETENCE_GRID,
    benchmark_competence: options::BENCHMARK_COMPETENCE[0],
    abf_prior_scale: options::ABF_PRIOR_SCALE,
    min_arm: 20,
    min_ess: 30.0,
    min_overlap: 0.01,
    identity_dim: 10,
    identity_bits: 6,
    min_targets: 5,
    scales: [8.0, 32.0],
    tile: TILE_WIDTH,
    folds: 5,
};

/// `--tile-width`'s default: the side of the square tiles each section is
/// cut into, in contact lengths, before a small tissue narrows them.
pub const TILE_WIDTH: f64 = 25.0;

/// The narrowest tiles, in contact lengths: below that they stop separating
/// neighbourhoods and the variance clusters stop meaning anything, so
/// `--tile-width` takes no less and a small tissue narrows them no further.
pub const MIN_TILE_WIDTH: f64 = 3.0;

/// What the user chose, and where the run records itself.
#[derive(Clone)]
pub struct Settings<'a> {
    pub out: &'a str,
    /// The manifest the outputs are recorded in, and whether it is the
    /// `--from` run's.
    pub manifest: &'a Path,
    pub from_run: bool,
    pub lr_pairs: Option<&'a str>,
    pub targets: &'a [Box<str>],
    pub species: ReferenceSpecies,
    pub seed: u64,
    /// `--only`: the pairs to estimate; empty for every pair.
    pub only: &'a [Box<str>],
    /// `--cell-types` and `--region`, as given, for the record.
    pub cell_types: Option<&'a str>,
    pub region: Option<&'a str>,
    /// `lra-simulate --plant-region`: the region label the benchmark plants
    /// its effects in; `None` for everywhere, and always for `lra`.
    pub plant_region: Option<&'a str>,
    /// `lra-simulate --causal-link-communities` (with `--planted-link-share`
    /// and `--read-link-communities`): each planted pair acts through a few
    /// link communities' links; `None` for every contact, and always for
    /// `lra`.
    pub plant_link_communities: Option<simulate::PlantLinkCommunities>,
    /// `lra-simulate --causal-cell-types M`: each planted pair acts in 1 to
    /// M receiver cell types, every run read on every type; `None` for no
    /// cell type, and always for `lra`.
    pub plant_cell_types: Option<usize>,
    /// Under cell-type stratification, the stratum this run fits
    /// ([`cell_type_strata`]): its tables are named by its tag and not
    /// recorded as the run's own; `None` for every other run.
    pub cell_type_stratum: Option<&'a crate::util::metadata::CellTypeStratumNames>,
    /// `lra-simulate --effect-sign-mix`: the share of groups an effect is
    /// planted in where it is negative; 0 for `lra`.
    pub effect_sign_mix: f64,
    /// `lra simulate --export`: where each run's field-method inputs are
    /// written ([`simulate::Export`]); `None` for `lra`.
    pub simulate_export: Option<&'a str>,
    /// `lra simulate --reference-data` (and `--reference-data-labels`): the
    /// data set the program genes are drawn with; `None` draws them Poisson
    /// log-normal, and always for `lra`.
    pub reference_data: Option<&'a str>,
    pub reference_data_labels: Option<&'a str>,
    /// `--region-jackknife`.
    pub region_jackknife: RegionJackknife,
    /// `--abf-prior-scale` ([`options::ABF_PRIOR_SCALE`] by default).
    pub abf_prior_scale: f64,
    /// `--curve-quantiles` ([`options::CURVE_QUANTILES`] by default).
    pub curve_quantiles: options::CurveQuantiles,
    /// `--tile-width` ([`TILE_WIDTH`] by default).
    pub tile_width: f64,
    /// `--null-permutations`: permutation draws of each ligand, estimated
    /// again into the null table ([`null_draws`]); 0 for none, and always
    /// for `lra-simulate`.
    pub null_permutations: u32,
    /// `--propensity-coefficients`: write every ligand's propensity
    /// coefficients beside the table ([`propensity_coefficients`]); always
    /// off for `lra-simulate`.
    pub propensity_coefficients: bool,
    /// `--spatialdm-l`, `--spatialdm-categories` and `--spatialdm-spots`
    /// ([`field_methods::FieldMethodOptions`]).
    pub field_methods: field_methods::FieldMethodOptions<'a>,
    /// `--shard`: estimate only this shard's ligands and write their rows
    /// for `pinto lra merge` ([`shard`]); `None` for the whole run.
    pub shard: Option<shard::Shard>,
    /// `--link-community`: the stage-1 link community the exposure runs
    /// through, with `--min-receivers` ([`link_community_scope`]); `None`
    /// for the marginal run.
    pub link_community: Option<i64>,
    pub min_receivers: usize,
    /// The bytes `PINTO_MEMORY_BUDGET` sets, read once at the start
    /// ([`crate::util::memory::budget_var`]); `None` sizes the pairs at once
    /// by half the memory available then ([`memory::pair_memory_budget`]).
    pub memory_budget: Option<usize>,
}

impl Settings<'_> {
    /// What decides the pairs and the receivers' identity, as the manifest
    /// records it beside the table ([`crate::util::metadata::LraOptions`]).
    pub fn options(&self) -> crate::util::metadata::LraOptions {
        let abs = |p: &str| crate::lr_activity::recorded(Path::new(p));
        crate::util::metadata::LraOptions {
            lr_pairs: self.lr_pairs.map(abs),
            targets: self.targets.iter().map(|t| abs(t)).collect(),
            species: value_name(&self.species),
            seed: self.seed,
            identity_excluded: Vec::new(),
            cell_types: self.cell_types.map(abs),
            region: self.region.map(abs),
            region_jackknife: value_name(&self.region_jackknife),
            abf_prior_scale: self.abf_prior_scale,
            curve_quantiles: self.curve_quantiles.as_slice().to_vec(),
            tile_width: self.tile_width,
            null_permutations: (self.null_permutations > 0).then_some(self.null_permutations),
            propensity_coefficients: self.propensity_coefficients,
            link_community: self.link_community,
            cell_type_stratum: self.cell_type_stratum.cloned(),
            // filled in by the run, which knows the length scale it used
            field_methods: None,
        }
    }

    fn choices(&self) -> PairChoices<'_> {
        PairChoices {
            species: self.species,
            lr_pairs: self.lr_pairs,
            targets: self.targets,
        }
    }
}

/// What decides which pairs there are: the reference's species and the
/// user's pair and program files on top of it.
pub struct PairChoices<'a> {
    pub species: ReferenceSpecies,
    pub lr_pairs: Option<&'a str>,
    pub targets: &'a [Box<str>],
}

/// What the lra front end hands over.
pub struct RunInputs<'a> {
    pub settings: Settings<'a>,
    pub data: &'a SparseIoVec,
    pub axis: &'a FeatureAxis,
    /// Spatial contacts as data columns, and each cell's section label.
    pub pairs: &'a [(usize, usize)],
    pub cell_section: &'a [Box<str>],
    pub coords: &'a [Option<(f32, f32)>],
    /// Cell-type code per data column and the types' names, when known.
    pub cell_type: Option<(&'a [u32], &'a [Box<str>])>,
    /// Region code per data column and the regions' names, when given
    /// (`--region`): adjusted for within each section, and a row per region.
    pub region: Option<(&'a [u32], &'a [Box<str>])>,
    /// Each contact's link community (`--link-community`, from the run's
    /// link_community table), aligned with `pairs`.
    pub link_community_of_pair: Option<&'a [i64]>,
}
