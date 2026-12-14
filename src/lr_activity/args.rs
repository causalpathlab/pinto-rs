//! CLI arguments for `pinto lra` and `pinto lra simulate`.

use clap::{Args, Parser, ValueEnum, ValueHint};

/// `--seed`'s default.
pub const DEFAULT_SEED: u64 = crate::util::common::DEFAULT_SEED;

// * Input

/// Where lra reads its cells, expression and spatial contacts: a prior run's
/// manifest (`--from`), or data files with coordinates. Shared by `lra` and
/// `lra-simulate`.
//
// Deliberately NOT the shared `SrtInputArgs`: lra fits nothing, so the QC,
// coarsening and batch-correction options that struct carries would all
// parse and do nothing here. lra declares exactly what it consumes.
#[derive(Args, Debug, Clone, Default)]
pub struct LraInputArgs {
    #[arg(
        value_delimiter(','),
        help_heading = "Input",
        help = "Expression data files (.zarr or .h5); read from --from when left out",
        long_help = "Spatial gene expression data files, comma separated (.zarr or .h5).\n\
                     Each file is a genes-by-cells sparse matrix; several files are\n\
                     concatenated over cells. With --from they are read from the\n\
                     manifest when left out; given here, they win."
    )]
    pub data_files: Vec<Box<str>>,

    #[arg(
        long,
        short = 'f',
        value_name = "PINTO_JSON",
        value_hint = ValueHint::FilePath,
        help_heading = "Input",
        help = "A prior pinto run's .pinto.json (lc, cage, dsvd, ...)",
        long_help = "A prior pinto run's manifest ({prefix}.pinto.json) from lc, cage,\n\
                     dsvd or any run that wrote cell pairs. Its data files, coordinates\n\
                     and spatial contacts are reused; relative paths in it are read\n\
                     against the manifest's own directory. --method coexpression-test\n\
                     and coexpression-scores also need its link communities (a `pinto\n\
                     fit lc` run); contact-effect does not, and its table's co-expression\n\
                     log odds (coexpression_*) need none.\n\
                     Without --out the results go next to the run: {prefix}.lra.*."
    )]
    pub from: Option<Box<str>>,

    #[arg(
        long = "coord",
        short = 'c',
        value_delimiter(','),
        help_heading = "Input",
        help = "Coordinate files, one per data file (without --from)",
        long_help = "Spatial coordinate files, one per data file, comma separated, when\n\
                     reading data files directly instead of --from. The first column\n\
                     names the cells; the next two are x and y. Spatial contacts are\n\
                     the -k nearest neighbours of each cell, within its batch."
    )]
    pub coord_files: Vec<Box<str>>,

    #[arg(
        long = "coord-column-names",
        value_delimiter(','),
        help_heading = "Input",
        hide = true,
        help = "Column names of the coordinates in the coordinate files"
    )]
    pub coord_column_names: Vec<Box<str>>,

    #[arg(
        long,
        short = 'b',
        value_delimiter(','),
        help_heading = "Input",
        help = "Batch (section) label files, one per data file (without --from)"
    )]
    pub batch_files: Option<Vec<Box<str>>>,

    #[arg(
        long = "cell-types",
        value_name = "FILE",
        value_hint = ValueHint::FilePath,
        help_heading = "Input",
        help = "Cell types per cell (cell, cell_type), in place of the run's lupin round",
        long_help = "Cell-type labels, one row per cell: a table (TSV, CSV or parquet) with a\n\
                     `cell` column naming the data's cells and a `cell_type` (or `label`)\n\
                     column; without those names, the first two columns. They stand in for\n\
                     the --from run's newest lupin round: confounder columns for the\n\
                     receiver's type and its neighbours' types, and a row per type. Cells\n\
                     it leaves out are `unassigned`: a level of the adjustment but no\n\
                     type, so it gets no row and no stratum, its cells counted in the\n\
                     pooled, section and region rows."
    )]
    pub cell_types: Option<Box<str>>,

    #[arg(
        long,
        value_name = "FILE",
        value_hint = ValueHint::FilePath,
        help_heading = "Input",
        help = "Region per cell (cell, region): adjusted for within each section, and a row per region",
        long_help = "Region labels, one row per cell: a table (TSV, CSV or parquet) with a\n\
                     `cell` column and a `region` (or `label`) column; without those names,\n\
                     the first two columns. Each region gets an indicator per section among\n\
                     the confounders (the smooth fields cannot follow a sharp region edge),\n\
                     and each pair a row per region, `section` = `region:<name>`, its local fdr\n\
                     fitted within that region. Cells it leaves out are `unassigned`,\n\
                     which gets no row."
    )]
    pub region: Option<Box<str>>,

    #[arg(
        long,
        value_enum,
        default_value_t = RegionJackknife::NoRefit,
        help_heading = "Input",
        help = "How a region row's SE is widened by the tile jackknife",
        long_help = "Every row's estimators carry the delete-one-tile jackknife SE over the\n\
                     tiles of its sections: no full refit, each tile left out of the averages\n\
                     with the propensity's and the outcome model's coefficients moved by the\n\
                     tile's influence. On every --region row, effect_dr, effect_dr_contrast\n\
                     and effect_dr_vs_rest keep their clustered SE where it is larger, never\n\
                     narrowed; effect_ipw, effect_outcome and effect_unadj carry the jackknife\n\
                     SE as on every other row.\n\
                     no-refit (default): that alone.\n\
                     refit: on region rows, each tile of the region's sections is also\n\
                     deleted with every nuisance model refitted without it, and the effect\n\
                     and its two contrasts are widened by that jackknife's ratio to the\n\
                     clustered SE (never narrowed); its contrast with the rest is refitted\n\
                     over those tiles alone. Conservative, at a large cost in power and one\n\
                     refit per tile of every region row.\n\
                     Neither removes confounding finer than the spatial smooth follows: a\n\
                     hidden field at that scale, driving both ligand and response inside a\n\
                     region, biases its row as it biases the pooled one."
    )]
    pub region_jackknife: RegionJackknife,

    #[arg(
        long,
        default_value_t = crate::lr_activity::ligand_effect::ABF_PRIOR_SCALE,
        value_parser = positive_number,
        help_heading = "Input",
        help = "Prior SD of an effect, in SEs, weighing the exposure thresholds",
        long_help = "The prior SD of an effect, in multiples of the upper-median SE of a\n\
                     pair's estimates over the exposure thresholds, in the approximate\n\
                     Bayes factors that weigh those thresholds in each estimator's average.\n\
                     Smaller = smoother weights across thresholds; larger leans the average\n\
                     harder on the threshold of largest z."
    )]
    pub abf_prior_scale: f64,

    #[arg(
        long,
        value_name = "Q,Q,...",
        default_value = "0.25,0.5,0.75",
        value_parser = curve_quantiles,
        help_heading = "Input",
        help = "Quantiles of the positive exposures the threshold curve visits, and the estimate averages over",
        long_help = "The exposure thresholds each pair is read at beside τ = 0 and its\n\
                     own threshold, as quantiles in (0, 1) of its arm receivers' positive\n\
                     exposures: the threshold-response curve's points, and the thresholds\n\
                     the estimate averages over. Other quantiles change the estimates,\n\
                     not only the curve; each costs about one more fit per pair. Shards\n\
                     run with other quantiles do not merge."
    )]
    pub curve_quantiles: crate::lr_activity::ligand_effect::CurveQuantiles,

    #[arg(
        long,
        default_value_t = crate::lr_activity::ligand_effect::TILE_WIDTH,
        value_parser = tile_width,
        help_heading = "Input",
        help = "Side of the tiles lra cross-fits and clusters by, in contact lengths",
        long_help = "The side of the square tiles each section is cut into, in contact\n\
                     lengths (default 25): the nuisance models are cross-fitted on whole\n\
                     tiles dealt to folds, the standard errors cluster by tile and the\n\
                     jackknife deletes one tile at a time. A tissue too small for 8 tiles\n\
                     in each fold narrows them, decided on the whole tissue: a link\n\
                     community or cell-type stratum keeps those tiles and can hold fewer\n\
                     in a fold (the log warns; each row's _df follows the tiles it rests\n\
                     on). Narrower tiles give more clusters and\n\
                     tighter SEs, but tiles narrower than the residuals' spatial\n\
                     correlation leave SEs too small; check with `pinto lra simulate`,\n\
                     passing the same width (it does not read the run's). At least 3."
    )]
    pub tile_width: f64,

    #[arg(
        long,
        value_name = "LENGTH",
        value_parser = positive_number,
        help_heading = "Field methods",
        help = "Length scale l of SpatialDM's kernel, in coordinate units [default: the median contact length]",
        long_help = "The length scale l of SpatialDM's radial basis kernel exp(-d²/2l²), in\n\
                     the coordinates' units. By default the median length of the run's\n\
                     spatial contacts, recorded in the manifest (SpatialDM itself asks for\n\
                     l by hand). Only the spatialdm_* columns read it."
    )]
    pub spatialdm_l: Option<f64>,

    #[arg(
        long,
        value_name = "FILE",
        value_hint = ValueHint::FilePath,
        help_heading = "Field methods",
        help = "CellChatDB category per pair (ligand, receptor, category), choosing SpatialDM's kernel",
        long_help = "A table (TSV or CSV) of ligand, receptor and annotation (CellChatDB's\n\
                     category), the ligand and receptor named as in lra's table. As in\n\
                     SpatialDM, a \"Secreted Signaling\" pair reads its secreted kernel\n\
                     (186 nearest cells, weights under 0.1 cut) and any other category\n\
                     (\"Cell-Cell Contact\", \"ECM-Receptor\", ...) its contact kernel\n\
                     (each cell's 6 nearest). A pair not in the table, and every pair\n\
                     without one, is read as secreted; the manifest counts them."
    )]
    pub spatialdm_categories: Option<Box<str>>,

    #[arg(
        long,
        help_heading = "Field methods",
        help = "SpatialDM as for spots: a cell's own ligand and receptor count (single_cell=False)",
        long_help = "SpatialDM's weights keep their diagonal at 1, so a spot's own ligand\n\
                     and receptor count as signalling: SpatialDM's default, made for spot\n\
                     data. Without it pinto runs SpatialDM with single_cell=True (diagonal\n\
                     0), as SpatialDM advises for single cells."
    )]
    pub spatialdm_spots: bool,

    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        default_value = "response",
        value_name = "FORMS",
        help_heading = "Field methods",
        help = "What the field methods read on the receiving side: response (adapted methods), receptor (as published), or response,receptor",
        long_help = "response: each field method reads the receiver's response program in\n\
                     the receptor's place, an adapted method (CellPhoneDB-style score on\n\
                     the target program, and so on), in its own columns: cellphonedb_resp_*,\n\
                     spatialdm_resp_*, niches_resp_*, coexpression_resp_*. It tests whether\n\
                     ligand in contact goes with the receivers' program, which a confounder\n\
                     such as cell-type composition produces too; lra's estimators adjust\n\
                     for it. It reads the receivers lra reads, those that can respond\n\
                     (lra's competence), and the cells in contact with them. CellPhoneDB,\n\
                     SpatialDM and co-expression read the response shifted by its least\n\
                     value on those cells, detected above its median over the receivers;\n\
                     NICHES reads it as it is.\n\
                     receptor: the methods as their published tools run them, on the\n\
                     receptor (cellphonedb_*, spatialdm_*, niches_*, coexpression_*): they\n\
                     score co-expression of ligand and receptor.\n\
                     response,receptor writes both. Recorded in the manifest."
    )]
    pub field_methods_read: Vec<FieldMethodsForm>,

    #[arg(
        long = "knn-spatial",
        short = 'k',
        default_value_t = 5,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..),
        help_heading = "Input",
        help = "Spatial contacts per cell when building them from coordinates"
    )]
    pub knn_spatial: usize,

    #[arg(long, default_value_t = DEFAULT_SEED, help = crate::util::common::SEED_HELP)]
    pub seed: u64,
}

impl LraInputArgs {
    /// `--spatialdm-l`, `--spatialdm-categories` and `--spatialdm-spots`.
    pub fn field_method_options(
        &self,
    ) -> crate::lr_activity::ligand_effect::FieldMethodOptions<'_> {
        crate::lr_activity::ligand_effect::FieldMethodOptions {
            spatialdm_l: self.spatialdm_l,
            spatialdm_categories: self.spatialdm_categories.as_deref(),
            spatialdm_spots: self.spatialdm_spots,
            read: crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::of(
                &self.field_methods_read,
            ),
        }
    }
}

pub use crate::lr_activity::ligand_effect::field_methods::FieldMethodsForm;

// * lra

/// What `pinto lra` computes.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LraMethod {
    /// Effect of neighbouring ligand on the receiver's response program
    #[default]
    ContactEffect,
    /// Permutation test of ligand-receptor co-expression per link community
    CoexpressionTest,
    /// Descriptive co-expression scores per batch and link community, no test
    CoexpressionScores,
}

#[derive(Parser, Debug, Clone)]
pub struct SrtLrActivityArgs {
    #[command(flatten)]
    pub input: LraInputArgs,

    #[arg(
        long,
        short,
        help = "Output prefix [default with --from: the run's prefix]",
        long_help = "Output prefix (e.g. results/my_run). With --from it defaults to the\n\
                     run's own prefix, so the table lands beside the run as\n\
                     {prefix}.lra.parquet."
    )]
    pub out: Option<Box<str>>,

    #[arg(
        long,
        value_enum,
        default_value_t = LraMethod::ContactEffect,
        help = "What to compute"
    )]
    pub method: LraMethod,

    #[arg(
        long,
        value_hint = ValueHint::FilePath,
        help = "Ligand-receptor pairs (two-column TSV/CSV), added to the reference",
        long_help = "Ligand-receptor pair file, one pair per line: ligand gene, receptor\n\
                     gene, separated by tab, comma or whitespace. contact-effect adds\n\
                     them to the reference pairs; --method coexpression-test and\n\
                     coexpression-scores test only these and require the file. Pairs naming a gene missing from the\n\
                     data are dropped with a warning."
    )]
    pub lr_pairs: Option<Box<str>>,

    #[arg(
        long,
        value_delimiter(','),
        value_name = "PAIRS",
        help = "Estimate only these pairs: LIGAND:RECEPTOR or a bare LIGAND, comma separated",
        long_help = "Estimate only these pairs (contact-effect), comma separated: LIGAND:RECEPTOR,\n\
                     a complex joining its subunits with `_` (L2:R1_R2), or a\n\
                     bare LIGAND for all of its pairs. Matched on genes, case aside, among\n\
                     the reference pairs and --lr-pairs; an entry no pair answers is an\n\
                     error naming the nearest. The subset goes to\n\
                     {out}.lra.only-<tag>.parquet (and .thresholds.parquet), never over the\n\
                     full table, and is recorded apart in the manifest (outputs.lra.subsets).\n\
                     Its local fdrs are fitted within the subset only (column q_scope).\n\
                     The receivers and each pair's estimate are those of the full run."
    )]
    pub only: Vec<Box<str>>,

    #[arg(
        long,
        value_name = "I/N",
        conflicts_with = "only",
        help = "Estimate shard I (0-based) of N of the pairs, for `pinto lra merge`",
        long_help = "Estimate only shard I of N of the pairs (contact-effect), I from 0 to\n\
                     N-1, as one task of a job array (I = $SLURM_ARRAY_TASK_ID with\n\
                     --array=0-<N-1>). The ligands are dealt to the shards whole, the same\n\
                     way every time, and each pair comes out as the whole run estimates it.\n\
                     A shard writes {out}.lra.shard-I-of-N.cbor, its pairs before the\n\
                     local fdrs, and no table; `pinto lra merge` reads all N and writes the\n\
                     tables of the whole run, its local fdrs over every pair. Every shard\n\
                     takes the same flags but --shard and --out."
    )]
    pub shard: Option<crate::lr_activity::ligand_effect::shard::Shard>,

    #[arg(
        long,
        value_name = "K",
        requires = "from",
        help = "Estimate through the contacts of one link community of the --from run",
        long_help = "Estimate through the contacts of link community K of the --from run\n\
                     (its link_community.parquet; `pinto lra link-communities` lists them).\n\
                     A receiver's exposure counts only the neighbours it reaches through\n\
                     community-K links, and only the receivers with at least one such\n\
                     link are fitted and reported: a cell without one is out of scope,\n\
                     never an unexposed control. Confounders, spillover and competence\n\
                     keep the full contact graph. Stage 1 clusters links by the expression\n\
                     at both ends, which can include the ligand, receptor and targets: the\n\
                     community selects receivers and links by that, so its rows are the\n\
                     contact effect among its links, not an unconfounded effect on the\n\
                     tissue's receivers (`pinto lra simulate --causal-link-communities`\n\
                     checks the fits on fixed communities). The table goes to\n\
                     {out}.lra.link-community-K.parquet (its thresholds table\n\
                     beside it), recorded apart in the manifest (outputs.lra.subsets),\n\
                     its local fdrs fitted within the community. One job per community\n\
                     (a job array); `pinto lra merge` collects them with the marginal\n\
                     table."
    )]
    pub link_community: Option<i64>,

    #[arg(
        long,
        conflicts_with = "link_community",
        help = "Estimate on the whole tissue alone, not also by link community and cell type",
        long_help = "Estimate on the whole tissue alone. By default a contact-effect run\n\
                     estimates on the whole tissue, then stratified by what its input has,\n\
                     each stratum fitted on its own, its tables written and recorded as its\n\
                     own run's, one with fewer than --min-receivers receivers left out (the\n\
                     log says which):\n\
                     - link communities, when its --from run has them: through each in turn,\n\
                       as --link-community K would (receivers and links selected by\n\
                       expression-clustered membership, so not unconfounded subgroups),\n\
                       collected into {out}.lra.by-link-community.parquet with a\n\
                       link_community column (`all` for the whole tissue), as\n\
                       `pinto lra merge` collects them; a run whose link-community table\n\
                       cannot be read estimates the whole tissue alone;\n\
                     - cell types, when they are named (--cell-types, or the --from run's\n\
                       lupin round): within each receiving type (its cells the receivers,\n\
                       their dose through every contact) and each sending -> receiving type\n\
                       pair with a contact (the receiving type's cells touching the sending\n\
                       type, their dose through those contacts alone), every estimator its\n\
                       own with its SE, collected into {out}.lra.by-cell-type.parquet with\n\
                       sender_type and receiver_type columns (`*`: any). A stratum has no\n\
                       type: rows; the whole tissue's type:B row (the shared fit, with\n\
                       per-type effect modifiers) is not the * -> B stratum's all row (B's\n\
                       own fit).\n\
                     A full run first removes an earlier run's collected tables.\n\
                     Both, side by side, when the input has both. A run with --link-community,\n\
                     --shard or --only estimates the one scope it names."
    )]
    pub marginal_only: bool,

    #[arg(
        long,
        value_name = "N",
        default_value_t = crate::lr_activity::ligand_effect::link_community_scope::MIN_RECEIVERS,
        hide = true,
        help = "Fewest receivers of a link community or cell-type stratum to fit it",
        long_help = "Fewest receivers of a link community (cells with at least one link\n\
                     in it) or cell-type stratum to fit it: --link-community refuses a\n\
                     smaller one with a message, a stratified run leaves it out. Each\n\
                     receiver is a row of the fits, which need exposed and unexposed\n\
                     receivers both. A stratum keeps the tissue's confounder columns\n\
                     (about 160 at the defaults) and its ridge penalty, which is absolute,\n\
                     not scaled by the rows: near this many receivers the nuisance fits\n\
                     have about as many columns as training rows and are noisy."
    )]
    pub min_receivers: usize,

    #[arg(
        long,
        value_delimiter(','),
        value_hint = ValueHint::FilePath,
        help = "Response programs (TSV or GMT), added to the reference",
        long_help = "Response program files, comma separated, added to the reference.\n\
                     TSV/CSV: a header with `receptor` and/or `ligand`, `target`, optional\n\
                     `weight` (signed). GMT: set names are a receptor, a ligand, or\n\
                     `ligand_receptor`. A name with `_` that the pair list uses whole for\n\
                     a ligand or receptor (a complex, R1_R2) keys that gene;\n\
                     otherwise it splits at the `_` that names a listed pair, else at\n\
                     the first `_`."
    )]
    pub targets: Vec<Box<str>>,

    #[arg(
        long,
        value_enum,
        default_value_t = ReferenceSpecies::Auto,
        help = "Species of the reference; auto reads it from the gene-name case"
    )]
    pub species: ReferenceSpecies,

    #[arg(
        long,
        value_name = "K",
        default_value_t = 0,
        help = "Also estimate every pair under K permutation draws of its ligand (a null table)",
        long_help = "Also estimate every pair (contact-effect) again under K draws of its\n\
                     ligand shuffled within each identity bin x spatial tile, and write\n\
                     each draw's two estimates to {table}.null.parquet beside the table,\n\
                     recorded in the manifest as outputs.lra.null: one row per pair,\n\
                     section, draw and estimator, `estimator` dr (the doubly robust\n\
                     effect, the table's effect_dr) or outcome (the outcome regression,\n\
                     its effect_outcome), each with estimate, se, df and p as the table\n\
                     has them. A comparison for the reader, not a verdict: lra reads\n\
                     nothing from it. Each draw costs about one more run's fits; the\n\
                     field methods, marginal_cor, the sensitivity fits and the\n\
                     threshold-response curve are not read on a draw. Off (0)\n\
                     by default."
    )]
    pub null_permutations: u32,

    #[arg(
        long,
        help = "Also write every ligand's propensity coefficients beside the table",
        long_help = "Also write the coefficients of every ligand's propensity of exposure\n\
                     to {table}.propensity.parquet beside the table: one row per ligand,\n\
                     exposure threshold `tau`, fold and design column. `own_threshold` is\n\
                     1 where a pair of the ligand reads its effect at `tau` (0 for a point\n\
                     of the threshold-response curve alone); `group` names the column's\n\
                     confounder group (intercept, section, smooth@<scale>, identity,\n\
                     neighbour identity, cell type, neighbour cell type, region, depth,\n\
                     contact count) or the ligand's own column (own ligand, ligand niche,\n\
                     and under a link community its own contact count, stratum contact\n\
                     count), `index` the column within it. `coefficient` is the fold's\n\
                     logistic ridge coefficient on the standardized scale: the change in\n\
                     log-odds of exposure per standard deviation of the column, given\n\
                     the others. The full design's fits only, not the adjustment steps'.\n\
                     With --shard, each shard keeps its own and `pinto lra merge` writes\n\
                     the table. Off by default."
    )]
    pub propensity_coefficients: bool,

    // * The link-community co-expression methods (--method coexpression-test,
    // coexpression-scores)
    #[arg(
        long,
        default_value_t = 1000,
        help_heading = "Link-community co-expression methods",
        help = "Sample permutations for the null (coexpression-test)"
    )]
    pub n_permutations: usize,

    #[arg(
        long,
        default_value_t = 50.0,
        help_heading = "Link-community co-expression methods",
        help = "Minimum total count of a ligand or receptor gene for its pair to be scored"
    )]
    pub min_gene_count: f32,
}

/// The delete-one-tile jackknife of region rows ([`SrtLrActivityArgs`]'s
/// `--region-jackknife`).
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RegionJackknife {
    /// Region rows also refit the nuisance models without each tile
    Refit,
    /// No full refit: the estimator jackknife alone, the nuisance fits' coefficients moved by each tile's influence
    #[default]
    NoRefit,
}

/// Species of the contact-effect reference.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceSpecies {
    Auto,
    Human,
    Mouse,
}

// * lra-simulate

#[derive(Parser, Debug, Clone)]
#[command(group(
    clap::ArgGroup::new("planted_groups")
        .args(["causal_link_communities", "causal_cell_types"])
        .multiple(false)
))]
pub struct LraSimulateArgs {
    #[command(flatten)]
    pub input: LraInputArgs,

    #[arg(
        long,
        short,
        help = "Output prefix [default with --from: the run's prefix]"
    )]
    pub out: Option<Box<str>>,

    #[arg(
        long,
        value_hint = ValueHint::FilePath,
        help = "Ligand-receptor pairs (two-column TSV/CSV), added to the reference",
        long_help = "Ligand-receptor pair file, as `pinto lra --lr-pairs` takes it, added\n\
                     to the reference pairs the benchmark picks from. Needed for data\n\
                     whose gene names no reference knows (a simulation's GENE1, ...)."
    )]
    pub lr_pairs: Option<Box<str>>,

    #[arg(
        long,
        value_delimiter(','),
        value_hint = ValueHint::FilePath,
        help = "Response programs (TSV or GMT), added to the reference",
        long_help = "Response program files, as `pinto lra --targets` takes them: the\n\
                     programs the benchmark's responses are drawn on."
    )]
    pub targets: Vec<Box<str>>,

    #[arg(
        long,
        value_name = "REGION",
        help = "Plant the effect only on receivers in this --region label",
        long_help = "Plant every scenario's effect only on receivers in this region (a\n\
                     label of the --region table), and read the run on that region's row\n\
                     as well as the pooled one: its line in\n\
                     {out}.lra-simulate.by-stratum.parquet (section region:<name>) holds\n\
                     every method lra reports on a region's row, with the region's\n\
                     truths; the region_* columns of {out}.lra-simulate.parquet repeat\n\
                     its truths, lra's effect on it and its contrast with the rest, and\n\
                     their jackknife ratios. The hidden\n\
                     confounders still act everywhere. Needs --region."
    )]
    pub plant_region: Option<Box<str>>,

    #[arg(
        long,
        value_name = "M",
        requires = "from",
        conflicts_with = "plant_region",
        value_parser = clap::value_parser!(u32).range(1..),
        help = "Plant each pair's effect through 1 to M of the run's link communities",
        long_help = "Plant each pair's effect only through the links of a few link

                     communities of the --from run: each planted pair draws 1 to M

                     communities to plant in, among those with --min-receivers receivers. Through each,

                     a receiver's true dose sums only the producers it reaches through that

                     community's links (a share of them, --planted-link-share); only the

                     planted communities' receivers respond, a receiver exposed through two

                     taking both. Each community's term is standardized among its own

                     receivers and one coefficient gives the effect PVE in all, so effect,

                     field and noise share the unit variance. Each run is read on the whole

                     tissue and on every community as stratified `pinto lra` reads them,\n\
                     and on every receiver cell type too when the input names them, each\n\
                     against the truth of its own arms, into\n\
                     {out}.lra-simulate.by-stratum.parquet (a row per run and stratum):\n\
                     the row stratified lra writes, with its truths. A group is\n\
                     causal for a run when the effect was planted in it, at least one of its\n\
                     competent receivers truly responds (reached_share > 0), and the effect\n\
                     is identifiable there: its truth, the effect contrasted between the arms\n\
                     the estimator sees, is defined, nonzero and of the planted sign (heavy\n\
                     misclassification can flip it); a planted, reached group failing this\n\
                     reads as reached. A run with no effect drawn reaches no group: each\n\
                     reads as untouched."
    )]
    pub causal_link_communities: Option<u32>,

    #[arg(
        long,
        value_name = "SHARE",
        default_value_t = 1.0,
        requires = "causal_link_communities",
        help = "Share of a causal community's links that carry the ligand",
        long_help = "Share of a causal community's links that carry the ligand, in (0, 1],

                     drawn once per call from --seed: a sparser interaction than the

                     community itself. The estimator never sees which links carry it."
    )]
    pub planted_link_share: f64,

    #[arg(
        long,
        value_name = "N",
        requires = "causal_link_communities",
        help = "Read each run on the N largest link communities (and its causal ones)",
        long_help = "Read each run on the N largest link communities, and on its causal

                     ones whatever their size; by default on every community with

                     --min-receivers receivers. Each read is a fit of its own."
    )]
    pub read_link_communities: Option<usize>,

    #[arg(
        long,
        value_name = "N",
        default_value_t = crate::lr_activity::ligand_effect::link_community_scope::MIN_RECEIVERS,
        requires = "planted_groups",
        hide = true,
        help = "Fewest receivers of a link community or cell type to plant in or read it \
                (with --causal-link-communities or --causal-cell-types)"
    )]
    pub min_receivers: usize,

    #[arg(
        long,
        value_name = "M",
        conflicts_with_all = ["plant_region", "causal_link_communities"],
        value_parser = clap::value_parser!(u32).range(1..),
        help = "Plant each pair's effect in 1 to M receiver cell types",
        long_help = "Plant each pair's effect in 1 to M receiver cell types, drawn per run\n\
                     among the named types (--cell-types, else the --from run's lupin round)\n\
                     with --min-receivers receivers: a planted type's receivers respond to\n\
                     their dose through every contact, its effect standardized among them.\n\
                     Every run is read on every type within its stratum,\n\
                     as stratified `pinto lra` fits it (its cells with a contact alone fitted),\n\
                     and on every link community too when the --from run has them, each\n\
                     against the truth of its own arms, into\n\
                     {out}.lra-simulate.by-stratum.parquet (a row per run and stratum):\n\
                     the row stratified lra writes, with its truths. A group is\n\
                     causal for a run when the effect was planted in it, at least one of its\n\
                     competent receivers truly responds (reached_share > 0), and the effect\n\
                     is identifiable there: its truth, the effect contrasted between the arms\n\
                     the estimator sees, is defined, nonzero and of the planted sign (heavy\n\
                     misclassification can flip it); a planted, reached group failing this\n\
                     reads as reached. A run with no effect drawn reaches no group: each\n\
                     reads as untouched."
    )]
    pub causal_cell_types: Option<u32>,

    #[arg(
        long,
        value_name = "SHARE",
        default_value_t = 0.0,
        requires = "planted_groups",
        help = "Share of the causal groups where the planted effect is negative",
        long_help = "Share, in [0, 1], of the causal groups (cell types or link communities)\n\
                     where the planted effect is negative: each draws its effect's sign per\n\
                     run, negative with this probability, recorded in each read's `sign`.\n\
                     This is the effect's sign per group, not the program genes' signs (their\n\
                     weights). 0.5 plants a heterogeneous effect that shows as a sign split\n\
                     by group. Needs --causal-cell-types or --causal-link-communities.",
        value_parser = parse_share
    )]
    pub effect_sign_mix: f64,

    #[arg(
        long,
        value_name = "FILE",
        value_hint = ValueHint::FilePath,
        help = "Reference data (a real data set) to draw the program genes with",
        long_help = "Reference data: a real data set, genes by cells (.zarr.zip, .zarr or\n\
                     .h5, opened as the fits open data; convert an AnnData file first:\n\
                     data-beans from-h5ad x.h5ad -o x), the kind `pinto sim new\n\
                     --reference-data` takes; not the ligand-receptor reference. data-beans\n\
                     fits each gene's count distribution in each of its cell groups and a\n\
                     Gaussian copula of its highly variable genes; each identity bin takes\n\
                     the cell group its program genes' mean counts correlate with best, and\n\
                     a program gene the data set has is drawn from that group's count\n\
                     distribution around the tissue's own mean count, correlated with the\n\
                     other program genes as in the data set, in place of the Poisson\n\
                     log-normal draw. effect_pve, response_field_pve and the noise they leave\n\
                     are then shares of V, the data set's log-mean variance within its cell\n\
                     groups (recorded), not of 1; the noise is each group's own spread, its\n\
                     mixture tempered by data-beans to keep the noise's share of it. The\n\
                     record names the data set by size and a fingerprint of its content."
    )]
    pub reference_data: Option<Box<str>>,

    #[arg(
        long,
        value_name = "FILE",
        requires = "reference_data",
        help = "Cell labels to group the reference data by (else k-means): a text table, cell<TAB>label per line"
    )]
    pub reference_data_labels: Option<Box<str>>,

    #[arg(
        long,
        value_enum,
        default_value_t = ReferenceSpecies::Auto,
        help = "Species of the reference; auto reads it from the gene-name case"
    )]
    pub species: ReferenceSpecies,

    #[arg(
        long,
        help_heading = "Single scenario",
        help = "Run one scenario on planted and null pairs, not the built-in grid",
        long_help = "Run one scenario, not the built-in grid: its effect planted on\n\
                     --pairs pairs and withheld (effect 0) on --null-pairs others, all\n\
                     under the same hidden field, so the one call can be scored by\n\
                     AUROC and AUPRC. --set, --pairs or --null-pairs select it too.\n\
                     Needs -o. Writes {out}.lra-simulate.parquet with a planted label\n\
                     and each method's p, then {out}.lra-simulate.json (the resolved\n\
                     scenario, the pairs and their seeds), whose presence marks the\n\
                     call complete. The run's manifest is not written to."
    )]
    pub one: bool,

    #[arg(
        long,
        value_name = "I/N",
        help = "Run shard I (0-based) of N of the runs, for `pinto lra merge`",
        long_help = "Run only shard I of N of the call's runs (the built-in grid's, or\n\
                     --one's pairs), I from 0 to N-1, as one task of a job array (I =\n\
                     $SLURM_ARRAY_TASK_ID with --array=0-<N-1>). The runs are dealt by\n\
                     their pairs' competent receivers, the same way every time, and each\n\
                     comes out as the whole call runs it. A shard writes\n\
                     {out}.lra-simulate.shard-I-of-N.cbor and no table; `pinto lra merge`\n\
                     reads all N and writes the call's tables. Every shard takes the same\n\
                     flags but --shard and --out."
    )]
    pub shard: Option<crate::lr_activity::ligand_effect::shard::Shard>,

    #[arg(
        long = "set",
        value_name = "KEY=VALUE",
        help_heading = "Single scenario",
        help = "Set a key of the single scenario (repeatable); keys are the table's columns",
        long_help = "Set a key of the single scenario, KEY=VALUE, repeatable; the keys are\n\
                     the {out}.lra-simulate.parquet columns that record them:\n\
                     effect_pve, ligand_field_pve, response_field_pve (signed),\n\
                     confound_scale, confounder (fourier, bumps or realgene),\n\
                     confound_shape (linear or quadratic), composition (keep or off),\n\
                     receptor_effect_pve, competence (pre or reread), heterogeneous,\n\
                     marker, dose_response (true/false or 1/0), dose_midpoint,\n\
                     dose_order and rep. Unset keys are no effect and no hidden field,\n\
                     composition kept: the program's baseline follows the cell type,\n\
                     which confounds the unadjusted difference; off pools it over the\n\
                     competent receivers. receptor_effect_pve lifts the receptor with\n\
                     exposure, on the program's variance scale, for the field methods'\n\
                     receptor form to find (it needs --field-methods-read receptor);\n\
                     competence reread has lra read competence from the lifted receptor\n\
                     (it needs receptor_effect_pve). A point out of range is refused\n\
                     before any data is read."
    )]
    pub set: Vec<String>,

    #[arg(
        long,
        value_name = "N",
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..),
        help_heading = "Single scenario",
        help = "Pairs the single scenario's effect is planted on [default: 10]"
    )]
    pub pairs: Option<usize>,

    #[arg(
        long,
        value_name = "N",
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..),
        help_heading = "Single scenario",
        help = "Further pairs the single scenario withholds its effect from [default: 10]"
    )]
    pub null_pairs: Option<usize>,

    #[arg(
        long,
        value_enum,
        value_name = "RULE",
        help_heading = "Single scenario",
        help = "How the single scenario chooses its planted and null pairs \
                [default: interleaved-rank]",
        long_help = "How the single scenario chooses its planted and null pairs, among the\n\
                     pairs with the receivers to benchmark on (one per ligand).\n\
                     interleaved-rank (the default): the top --pairs + --null-pairs by\n\
                     ligand abundance, the labels interleaved by rank, the same pairs for\n\
                     every --seed and rep. random: --pairs + --null-pairs of them drawn\n\
                     at random from --seed and the scenario's rep, the first --pairs\n\
                     drawn planted, so each replicate benchmarks other pairs; every\n\
                     shard of a call draws the same ones. Needs the single scenario."
    )]
    pub pair_assignment: Option<crate::lr_activity::ligand_effect::simulate::PairAssignment>,

    #[arg(
        long,
        value_name = "DIR",
        help_heading = "Field methods",
        help = "Write what each run's field methods read, and pinto's results, to DIR",
        long_help = "Write what each run's field methods read, on each stratum it is read on,\n\
                     and pinto's results to DIR, so CellPhoneDB, SpatialDM and NICHES\n\
                     themselves can be run on the same inputs: cells.tsv (each cell's\n\
                     section, coordinates, cell type and size factor), settings.json (the\n\
                     call's run key and the field methods' settings), and\n\
                     per run run-<seed>/ with run.json, expression.tsv (each ligand and\n\
                     receptor subunit as log1p(x / sf), and the response the response\n\
                     form reads), members.tsv (per stratum and form, the receivers and\n\
                     senders its methods read; the response form's receivers those that\n\
                     can respond) and strata.tsv (pinto's result of each method per\n\
                     stratum in each form read, under the table's column names, with the\n\
                     response's floor and detection threshold), then, once every run is in (by\n\
                     pinto lra merge for a sharded call), export.json naming the call.\n\
                     DIR must be empty or hold an export of the same tissue, options,\n\
                     scenarios and pairs (the call's shards', or an earlier attempt's,\n\
                     which is written over). For small scenarios: every run writes its\n\
                     expression over every cell."
    )]
    pub export: Option<Box<str>>,
}

/// Whether `--one`, `--set`, `--pairs` or `--null-pairs` select the
/// single-scenario mode: any of them given. The one rule, for the command
/// line and the MCP tool alike.
pub fn selects_single(
    one: bool,
    set: &[String],
    pairs: Option<usize>,
    null_pairs: Option<usize>,
) -> bool {
    one || !set.is_empty() || pairs.is_some() || null_pairs.is_some()
}

impl LraSimulateArgs {
    /// The single scenario these flags ask for, checked; `None` for the
    /// built-in grid.
    pub fn single(
        &self,
    ) -> anyhow::Result<Option<crate::lr_activity::ligand_effect::simulate::SingleScenario>> {
        use crate::lr_activity::ligand_effect::simulate::SingleScenario;
        if !selects_single(self.one, &self.set, self.pairs, self.null_pairs) {
            anyhow::ensure!(
                self.pair_assignment.is_none(),
                "--pair-assignment chooses the single scenario's pairs: give it with --one \
                 (or --set, --pairs, --null-pairs)"
            );
            return Ok(None);
        }
        let mut one = SingleScenario::new(
            &self.set,
            self.pairs.unwrap_or(SingleScenario::PAIRS),
            self.null_pairs.unwrap_or(SingleScenario::PAIRS),
        )?;
        (one.scenario).check_reads(
            crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::of(
                &self.input.field_methods_read,
            ),
        )?;
        one.assignment = self.pair_assignment.unwrap_or_default();
        Ok(Some(one))
    }
}

/// `--curve-quantiles`: comma-separated quantiles in (0, 1).
fn curve_quantiles(s: &str) -> Result<crate::lr_activity::ligand_effect::CurveQuantiles, String> {
    let qs = s
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>().map_err(|_| format!("{t:?}: a number")))
        .collect::<Result<Vec<f64>, String>>()?;
    crate::lr_activity::ligand_effect::CurveQuantiles::new(&qs)
}

/// A positive, finite number: `--abf-prior-scale`, and `pinto view`'s
/// `--bandwidth`.
pub(crate) fn positive_number(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(format!("{s:?}: a positive number")),
    }
}

/// `--tile-width`: a number of contact lengths no less than
/// [`crate::lr_activity::ligand_effect::MIN_TILE_WIDTH`].
fn tile_width(s: &str) -> Result<f64, String> {
    let floor = crate::lr_activity::ligand_effect::MIN_TILE_WIDTH;
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() && v >= floor => Ok(v),
        _ => Err(format!(
            "{s:?}: a width of at least {floor} contact lengths"
        )),
    }
}

/// `pinto lra merge`.
#[derive(clap::Args, Debug)]
pub struct LraMergeArgs {
    #[arg(
        required = true,
        value_hint = ValueHint::FilePath,
        help = "Every shard file of one run, or the effect tables to collect",
        long_help = "Every shard file of one run ({out}.lra[.link-community-K].shard-I-of-N.cbor),\n\
                     in any order: their tables are written as a run without --shard\n\
                     writes them. Or effect tables (.parquet): the marginal table\n\
                     ({prefix}.lra.parquet) and the --link-community tables\n\
                     ({prefix}.lra.link-community-K.parquet), collected into\n\
                     {out}.lra.by-link-community.parquet with a link_community column\n\
                     (`all` for the marginal rows); each keeps its own local fdrs."
    )]
    pub shards: Vec<String>,

    #[arg(
        short,
        long,
        help = "Output prefix: the tables a run without --shard writes, {out}.lra.parquet \
                and the rest"
    )]
    pub out: Box<str>,
}

/// `pinto lra link-communities`.
#[derive(clap::Args, Debug)]
pub struct LraLinkCommunitiesArgs {
    #[arg(
        long,
        short = 'f',
        value_name = "PINTO_JSON",
        value_hint = ValueHint::FilePath,
        help = "A prior pinto run's .pinto.json with link communities (lc, cage, dsvd)"
    )]
    pub from: Box<str>,

    #[arg(
        long,
        value_name = "N",
        default_value_t = crate::lr_activity::ligand_effect::link_community_scope::MIN_RECEIVERS,
        help = "Fewest receivers for --link-community to fit a community (the `fitted` column)"
    )]
    pub min_receivers: usize,
}

/// A share in [0, 1].
fn parse_share(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|e| format!("{s}: {e}"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{s}: a share, in [0, 1]"))
    }
}
