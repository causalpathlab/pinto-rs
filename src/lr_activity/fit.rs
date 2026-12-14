//! Pseudobulk + propensity-stratified sample-permutation LR activity test.
//!
//! Cells are collapsed into pseudobulk samples = (batch × propensity-bin),
//! where the propensity bin is the sign-LSH binary-sort code from an
//! SVD'd random projection of gene expression (within-batch centred).
//! Each cell carries soft membership over the link communities (the
//! fraction of its within-community edge instances falling in each), and
//! per (community, sample) we accumulate membership-weighted gene sums for
//! the LR genes, giving one pseudobulk profile per sample per community.
//! Strata ARE link communities: every within-community edge is enumerated
//! in both orientations, so every statistic here is symmetric in the pair
//! and no endpoint plays a privileged role ([`super::orientation`] says
//! why).
//!
//! Per-(community, sample) gene rates are estimated as `Gamma(num + a0,
//! denom + b0)` posteriors with a `Gamma(1, 1)` prior, calibrated via
//! `legume_numeric::param::dmatrix_gamma::GammaMatrix`. The variational log mean
//! `E[log λ] = ψ(a) − log(b)` (rather than `log1p(num/denom)`) is the
//! input to the test: a sample with `num = 0` and small `denom` lands
//! well above one with `num = 0` and large `denom`, breaking the
//! zero-count tie pile-up. NB-Fisher-info gene weights are baked into
//! these log-mean matrices once at the collapse boundary.
//!
//! For each (batch, community, LR pair) the statistic is a **weighted
//! covariance** between the pseudobulk log-mean of L and of R across
//! samples (sample weight = the membership mass behind the sample).
//! Covariance (rather than correlation) preserves L-R magnitude
//! information so pairs separate cleanly under restandardization.
//!
//! The null is sample-level permutation of L within propensity-stratified
//! buckets — shuffles are restricted to samples sharing the top
//! [`SHUFFLE_STRATIFY_DIM`] bits of the propensity code, so the cell-type
//! marginal is preserved across permutations. Per shuffle, a *fresh*
//! log-posterior sample (delta method: `Normal(ψ(a) − log(b), ψ'(a))`) is
//! drawn and used as the per-permutation log expression for both genes.
//! The same draw is shared across all pairs in a given shuffle so
//! cross-pair dependence (and the WY guarantee) is preserved; sparse
//! pseudobulks correctly contribute a wider null than dense ones.
//!
//! Inference layers (per stratum):
//! - `p_empirical` / `p_z` — per-pair permutation diagnostics.
//! - `z_re` / `p_re` — Efron-Tibshirani restandardization: `(stat_obs - μ) / σ`
//!   with `(μ, σ)` = robust (median, 1.4826·MAD) of `stat_obs` across pairs.
//!   Two-sided p; sign restriction (active LR ⇒ positive `z_re`) applied at
//!   the reporting layer. Strata with MAD ≤ 1e-4 are flagged uncalibrated.
//! - `fwer_wy` — Westfall-Young single-step minP (FWER); same shuffle σ_k
//!   applied to every pair so cross-pair dependence is preserved.

use super::{lra_outputs, recorded};
use crate::lr_activity::args::{LraMethod, LraSimulateArgs, SrtLrActivityArgs};
use crate::lr_activity::input::{load_contacts, record_manifest, LraInput};
use crate::lr_activity::io::*;
use crate::lr_activity::orientation::CommunityStrata;
use crate::lr_activity::outputs::{
    pvalue_histogram, write_lr_activity, write_lr_activity_json, LrActivityRow, StratumEntry,
};
use crate::util::common::*;
use crate::util::feature_axis::FeatureAxis;
use data_beans::alg::gene_weighting::fisher_weights_from_stats;
use data_beans::alg::random_projection::{binary_sort_columns, RandProjOps};
use legume_numeric::matrix::common_io::mkdir_parent;
use legume_numeric::matrix::membership::GeneIndexResolver;
use pseudobulk::{assign_samples, collapse_pseudobulk, load_edges, stratum_present};
use score::{score_pairs_for_stratum, ScoreInputs, StratumJob};

mod pseudobulk;
mod score;
pub(crate) use pseudobulk::{derive_cell_batch_labels, load_expr_data};
#[cfg(test)]
pub(crate) use score::{restandardization_scale, testable_weighted_cov, weighted_cov};

/// Pseudo-batch label written when no per-edge batch is on file.
pub const BATCH_LABEL_ALL: &str = "all";
/// Pseudo-batch label for pooled-across-batches rows emitted alongside per-batch rows.
pub const BATCH_LABEL_META: &str = "pooled";

/// Refuse a batch label of `what` that is one lra keeps for itself
/// ([`BATCH_LABEL_ALL`], [`BATCH_LABEL_META`]): its cells would be taken
/// for cells of no batch, or its rows for the pooled ones.
pub fn refuse_reserved_batches<'a>(
    labels: impl IntoIterator<Item = &'a str>,
    what: &str,
) -> anyhow::Result<()> {
    for label in labels {
        anyhow::ensure!(
            label != BATCH_LABEL_ALL && label != BATCH_LABEL_META,
            "{what}: batch {label} has a name lra keeps for its own rows \
             ({BATCH_LABEL_ALL}, {BATCH_LABEL_META}); rename its data file or relabel the batch"
        );
    }
    Ok(())
}

/// Don't compute a statistic when the stratum has fewer than this many
/// samples — correlation + permutation are too noisy below this.
const MIN_SAMPLES_PER_STRATUM: usize = 4;

/// Random-projection axes for binning cells by propensity.
const PROPENSITY_DIM: usize = 10;

/// Top propensity bits the shuffle is stratified by.
pub(super) const SHUFFLE_STRATIFY_DIM: usize = 4;

/// Communities with fewer edges than this are skipped: too sparse to
/// calibrate.
const MIN_EDGES_PER_COMMUNITY: usize = 100;

/// The delimiter of compound gene row names (`ENSG..._SYMBOL`).
const GENE_DELIMITER: char = '_';

/// The flags only `--method contact-effect` takes, refused with a
/// link-community co-expression method (`--method coexpression-test`,
/// `coexpression-scores`) before any data is read.
pub(crate) fn check_method_flags(args: &SrtLrActivityArgs) -> anyhow::Result<()> {
    if args.method == LraMethod::ContactEffect {
        return Ok(());
    }
    anyhow::ensure!(
        args.only.is_empty(),
        "--only applies to --method contact-effect; --method coexpression-test and \
         coexpression-scores test the pairs of --lr-pairs"
    );
    anyhow::ensure!(
        args.shard.is_none(),
        "--shard applies to --method contact-effect"
    );
    anyhow::ensure!(
        args.input.region.is_none() && args.input.cell_types.is_none(),
        "--region and --cell-types apply to --method contact-effect; --method \
         coexpression-test and coexpression-scores stratify by the run's link communities"
    );
    anyhow::ensure!(
        args.link_community.is_none() && !args.marginal_only,
        "--link-community and --marginal-only apply to --method contact-effect; --method \
         coexpression-test and coexpression-scores already report each link community"
    );
    anyhow::ensure!(
        args.null_permutations == 0,
        "--null-permutations applies to --method contact-effect"
    );
    Ok(())
}

pub fn fit_srt_lr_activity(args: &SrtLrActivityArgs) -> anyhow::Result<()> {
    check_method_flags(args)?;
    let input = args.input.resolve()?;
    let out = input.out(args.out.as_deref())?;
    mkdir_parent(&out)?;
    if args.method == LraMethod::ContactEffect {
        return contact_effect(args, &input, &out);
    }
    let lc_prefix = input.lc_prefix()?;
    let lc_prefix = lc_prefix.as_str();
    // The `--from` run's manifest, which every method records into.
    let manifest = input
        .run
        .as_ref()
        .expect("lc_prefix checked")
        .manifest
        .as_path();
    let edge_scores_only = args.method == LraMethod::CoexpressionScores;

    /////////////////////////////////////////////////
    // 1. Load expression + resolve gene index map //
    /////////////////////////////////////////////////
    info!("Loading expression data...");
    let data_vec = load_expr_data(&input.data_files)?;

    let row_names = data_vec.row_names()?;
    let cell_names = data_vec.column_names()?;
    let n_cells = data_vec.num_columns();

    // Ligand and receptor names name GENES, so they are resolved against the
    // gene axis. Against raw row names they cannot resolve at all on a
    // splice-channelized matrix: the resolver aliases on [`GENE_DELIMITER`]
    // (`_`) and never on `/`, so `GENE1` does not reach
    // `GENE1/count/spliced` and every pair is dropped.
    let feature_axis = FeatureAxis::resolve_or_identity(&row_names)?;
    let gene_names: Vec<Box<str>> = feature_axis.feature_names().to_vec();
    let n_genes = feature_axis.n_features();
    if feature_axis.is_channelized() {
        info!(
            "Feature axis: {} rows carry splice channels over {} genes; a \
             ligand or receptor is scored on its gene, both tracks summed",
            row_names.len(),
            n_genes
        );
    }

    let gene_resolver = GeneIndexResolver::build(&gene_names, Some(GENE_DELIMITER), false);
    if gene_resolver.alias_collisions() > 0 {
        warn!(
            "{} gene-name aliases are shared by more than one row (duplicated \
             symbols, most likely); an LR pair naming one resolves to a single \
             arbitrary row. Name genes by their full row name to disambiguate.",
            gene_resolver.alias_collisions()
        );
    }
    let cell_to_col: HashMap<Box<str>, usize> = cell_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    //////////////////////////////////////
    // 2. Parse LR pairs, resolve genes //
    //////////////////////////////////////
    let lr_pairs_file = args.lr_pairs.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "--lr-pairs is required by --method coexpression-test and coexpression-scores"
        )
    })?;
    info!("Reading LR pairs from {}...", lr_pairs_file);
    let raw_pairs = read_lr_pairs(lr_pairs_file)?;
    let mut resolved_pairs: Vec<(Box<str>, Box<str>, usize, usize)> = Vec::new();
    let mut missing = 0usize;
    for (l, r) in raw_pairs {
        match (gene_resolver.resolve(&l), gene_resolver.resolve(&r)) {
            (Some(li), Some(ri)) => resolved_pairs.push((l, r, li, ri)),
            _ => missing += 1,
        }
    }
    if missing > 0 {
        // warn, not info: at the default log level an info line is invisible,
        // and a pairs file in the wrong naming convention would silently run
        // on whatever fraction happened to match.
        warn!(
            "Skipped {} of {} LR pairs with unresolved gene names; \
             check the pair file's naming against the matrix row names \
             (compound names like ENSG..._SYMBOL are matched by their parts)",
            missing,
            missing + resolved_pairs.len()
        );
    }
    anyhow::ensure!(
        !resolved_pairs.is_empty(),
        "no LR pairs resolved against expression row names"
    );
    info!("Resolved {} LR pairs", resolved_pairs.len());

    let (anchor_edges, edges) = load_edges(lc_prefix, &cell_to_col)?;

    // Over the anchor list: a community that exists only on expression pairs
    // still has to be a valid stratum label.
    let n_communities = (anchor_edges.iter().map(|e| e.2).max().unwrap_or(0) as usize) + 1;

    // One stratum per link community; edges bridging two communities sit
    // out (see `orientation`).
    let strata_map = CommunityStrata::from_edge_modes(&anchor_edges, &edges, n_cells);
    let n_strata_total = strata_map.n_strata();
    info!(
        "{} cells, {} edges, {} communities -> {} within-community strata",
        n_cells,
        edges.len(),
        n_communities,
        n_strata_total,
    );

    // Sparse-stratum filter: strata with too few edges can't calibrate (most
    // pseudobulk samples will be empty / have constant L or R, collapsing
    // stat_obs to 0 and breaking restandardization).
    let active_strata: HashSet<u32> = (0..n_strata_total as u32)
        .filter(|&s| strata_map.edges_in(s as usize) >= MIN_EDGES_PER_COMMUNITY)
        .collect();
    let n_skipped = n_strata_total - active_strata.len();
    if n_skipped > 0 {
        info!(
            "Skipping {n_skipped} sparse strata (< {MIN_EDGES_PER_COMMUNITY} edge instances each)"
        );
    }

    ////////////////////////////////////////////////
    // 4. Per-gene total counts (filter LR pairs) //
    ////////////////////////////////////////////////
    // One pass, two consumers. `sum()` on the gene-axis statistics IS the
    // per-gene total the count filter needs, and the same statistics give the
    // NB precisions further down, so a separate totals pass would be a second
    // full read of the matrix for a number already in hand.
    info!("Computing per-gene statistics...");
    let (_, gene_stats) = feature_axis.running_stats(&data_vec, "NB-Fisher")?;
    let gene_sum: Vec<f32> = gene_stats.sum().to_vec();
    let fisher_all = fisher_weights_from_stats(&gene_stats, n_cells);
    let pre_filter_n = resolved_pairs.len();
    let real_pairs: Vec<(Box<str>, Box<str>, usize, usize)> = resolved_pairs
        .into_iter()
        .filter(|(_, _, li, ri)| {
            gene_sum[*li] >= args.min_gene_count && gene_sum[*ri] >= args.min_gene_count
        })
        .collect();
    if pre_filter_n - real_pairs.len() > 0 {
        info!(
            "Dropped {} LR pairs whose L or R has < {} total counts",
            pre_filter_n - real_pairs.len(),
            args.min_gene_count
        );
    }
    anyhow::ensure!(
        !real_pairs.is_empty(),
        "no LR pairs survive --min-gene-count={}",
        args.min_gene_count
    );

    //////////////////////////////////////////////////
    // 8. Read just the LR-gene rows (dense, small) //
    //////////////////////////////////////////////////
    let mut lr_genes: Vec<usize> = Vec::new();
    let mut gene_to_local: HashMap<usize, usize> = HashMap::default();
    for &(_, _, li, ri) in &real_pairs {
        for g in [li, ri] {
            if let std::collections::hash_map::Entry::Vacant(e) = gene_to_local.entry(g) {
                e.insert(lr_genes.len());
                lr_genes.push(g);
            }
        }
    }
    // `lr_genes` are gene ids; the backend is read by row, so expand each gene
    // to the rows carrying it and fold them back afterwards. On a matrix
    // without channels this is the identity and the read is unchanged.
    let mut rows_to_read: Vec<usize> = Vec::with_capacity(lr_genes.len());
    let mut row_owner: Vec<usize> = Vec::with_capacity(lr_genes.len());
    for r in 0..row_names.len() {
        if let Some(&local) = gene_to_local.get(&feature_axis.feature_of_row(r)) {
            rows_to_read.push(r);
            row_owner.push(local);
        }
    }
    info!(
        "Reading {} rows for {} LR genes from backend...",
        rows_to_read.len(),
        lr_genes.len()
    );
    let x_rows = data_vec.read_rows_dmatrix(rows_to_read.iter().copied())?;
    // Column-outer and parallel, because `DMatrix` is column-major: a row-outer
    // walk strides by `nrows` and takes a cache miss per element.
    let x_lr = build_columns_par(lr_genes.len(), n_cells, |col, dst| {
        let src = x_rows.column(col);
        for (r, &local) in row_owner.iter().enumerate() {
            dst[local] += src[r];
        }
    });

    ///////////////////////////////////////////////////////////
    // Descriptive mode: per-batch edge scores, then done.   //
    ///////////////////////////////////////////////////////////
    if edge_scores_only {
        use crate::lr_activity::edge_scores::*;

        let distinct: HashSet<&str> = edges.iter().filter_map(|e| e.3.as_deref()).collect();
        // A label set that is entirely numeric is the fingerprint of a
        // coord_pairs table from before batch labels were exported as
        // strings: the numbers are a spatial offset, not identities, and a
        // score matrix keyed by them cannot be joined to anything.
        if !distinct.is_empty() && distinct.iter().all(|b| b.parse::<f64>().is_ok()) {
            warn!(
                "batch labels {:?} are all numeric; this looks like a run from \
                 before batch labels were exported. The scores will be keyed by \
                 a meaningless offset; re-run `pinto fit lc` to get identifiable \
                 batch labels.",
                distinct
            );
        }

        info!("Computing per-cell log1p depth...");
        let log_depth = per_cell_log1p_depth(&data_vec)?;

        info!(
            "Scoring {} LR pairs on the edges of {} strata...",
            real_pairs.len(),
            strata_map.n_strata()
        );
        let (score_rows, n_straddling) = compute_edge_scores(&EdgeScoresInput {
            edges: &edges,
            strata: &strata_map,
            pairs: &real_pairs,
            gene_to_local: &gene_to_local,
            x_lr: &x_lr,
            log_depth: &log_depth,
        });
        if n_straddling > 0 {
            info!(
                "Dropped {} straddling edges (endpoint batch labels differ); \
                 a contact belonging to no single batch scores in none",
                n_straddling
            );
        }
        let n_unmeasurable = score_rows.iter().filter(|r| r.log_or.is_nan()).count();
        if n_unmeasurable > 0 {
            info!(
                "{} of {} rows are prior dominated (no co-detection observed, \
                 none expected): log_or and log_or_se are NaN there, not zero",
                n_unmeasurable,
                score_rows.len()
            );
        }
        let out_path = lra_outputs(LraMethod::CoexpressionScores, &out, &[]).remove(0);
        write_edge_scores(&out_path.to_string_lossy(), &score_rows)?;
        info!(
            "Wrote {} score rows to {}",
            score_rows.len(),
            crate::util::staging::final_path(&out_path).display()
        );

        // Back-fill the upstream manifest, the way the test path does for
        // its JSON sidecar, so a downstream reader can find this table
        // from the prefix alone rather than guessing the name.
        let table = recorded(&out_path);
        crate::util::metadata::PintoMetadata::backfill_output(manifest, |o| {
            o.lr_scores = Some(table)
        });
        return Ok(());
    }

    //////////////////////////////////////////
    // 5. Cell→community soft membership    //
    //////////////////////////////////////////
    info!("Building cell→community soft membership...");
    let p_member = strata_map.memberships(&edges, n_cells);

    ////////////////////////////////////////////////////
    // 6. Per-cell batch label (modal incident batch) //
    ////////////////////////////////////////////////////
    let cell_batch = derive_cell_batch_labels(&edges, n_cells);

    ///////////////////////////////////////////////////
    // 7. Random projection + propensity binary-sort //
    ///////////////////////////////////////////////////
    info!("Random projection (dim {PROPENSITY_DIM}) + propensity binary-sort...");
    let proj =
        data_vec.project_columns_with_batch_correction(PROPENSITY_DIM, None, Some(&cell_batch))?;
    let propbin = binary_sort_columns(&proj.proj, PROPENSITY_DIM)?;
    let (sample_id_per_cell, sample_batch_label, sample_propbin) =
        assign_samples(&cell_batch, &propbin);
    let n_samples = sample_batch_label.len();
    info!(
        "{} pseudobulk samples across {} batches",
        n_samples,
        sample_batch_label
            .iter()
            .map(|b| b.as_ref())
            .collect::<HashSet<_>>()
            .len()
    );

    // Fisher weight is multiplicative on pb_mean *before* log1p — without
    // the non-linear log step it would cancel out of any correlation /
    // covariance and have no effect.
    // Per GENE, off the statistics computed above. A Fisher weight is a
    // function of abundance and mean and is not additive, so no arithmetic on
    // two rows' weights gives the pooled gene's weight.
    let fisher_lr: Vec<f32> = lr_genes.iter().map(|&g| fisher_all[g]).collect();
    info!(
        "Fisher w (LR genes): min={:.3e}, mean={:.3e}, max={:.3e}",
        fisher_lr.iter().cloned().fold(f32::INFINITY, f32::min),
        fisher_lr.iter().sum::<f32>() / (fisher_lr.len().max(1) as f32),
        fisher_lr.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
    );

    /////////////////////////////////////////////////////////
    // 9. Collapse into per-(community, sample) pseudobulk //
    /////////////////////////////////////////////////////////
    info!(
        "Collapsing into pseudobulk: {} strata × {} samples × {} LR genes...",
        n_strata_total,
        n_samples,
        lr_genes.len()
    );
    let mut collapse = collapse_pseudobulk(
        &x_lr,
        &sample_id_per_cell,
        &p_member,
        n_strata_total,
        n_samples,
        &active_strata,
    );

    // Bake Fisher weights into log-mean matrices once (per-gene row scale).
    // Under weighted_cov, per-gene scalars on each side stack as `w_L · w_R`
    // on stat_obs; precomputing here saves an n_pairs × n_samples mul per
    // stratum.
    for &c in &active_strata {
        apply_feature_weights(&mut collapse.log_mean[c as usize], &fisher_lr);
    }

    ////////////////////////////////////////////////////
    // 10. Per-stratum scoring (per-batch and pooled) //
    ////////////////////////////////////////////////////
    let mut rows: Vec<LrActivityRow> = Vec::new();
    let mut strata: Vec<StratumEntry> = Vec::new();

    let mut unique_batches: Vec<Box<str>> = sample_batch_label
        .iter()
        .cloned()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    unique_batches.sort();

    let n_real_batches = unique_batches
        .iter()
        .filter(|b| b.as_ref() != BATCH_LABEL_ALL)
        .count();

    let base_seed = args.input.seed;

    let mut plan: Vec<StratumJob> = Vec::new();
    for batch_label in &unique_batches {
        let samples_in_batch: Vec<usize> = (0..n_samples)
            .filter(|&s| sample_batch_label[s].as_ref() == batch_label.as_ref())
            .collect();
        if samples_in_batch.len() < MIN_SAMPLES_PER_STRATUM {
            continue;
        }
        for stratum in 0..(n_strata_total as u32) {
            if !active_strata.contains(&stratum) {
                continue;
            }
            if !stratum_present(&collapse, stratum as usize, &samples_in_batch) {
                continue;
            }
            plan.push(StratumJob {
                batch_label: batch_label.clone(),
                stratum,
                samples: samples_in_batch.clone(),
                pooled: false,
            });
        }
    }
    if n_real_batches > 1 {
        let all_samples: Vec<usize> = (0..n_samples).collect();
        let meta_label: Box<str> = BATCH_LABEL_META.into();
        for stratum in 0..(n_strata_total as u32) {
            if !active_strata.contains(&stratum) {
                continue;
            }
            if !stratum_present(&collapse, stratum as usize, &all_samples) {
                continue;
            }
            plan.push(StratumJob {
                batch_label: meta_label.clone(),
                stratum,
                samples: all_samples.clone(),
                pooled: true,
            });
        }
    }

    let n_strata = plan.len();
    info!(
        "Scoring {} strata × {} LR pairs ({} permutations each)...",
        n_strata,
        real_pairs.len(),
        args.n_permutations
    );

    // Sequential deliberately. `score_pairs_for_stratum` parallelises over
    // permutations and, measured on a full-database run, already holds ~83%
    // of all cores; a second parallel axis here would chase the remainder
    // while multiplying the in-flight posterior draws, which are what set
    // peak memory.
    let score_inputs = ScoreInputs {
        real_pairs: &real_pairs,
        gene_to_local: &gene_to_local,
        gene_names: &gene_names,
        collapse: &collapse,
        fisher_lr: &fisher_lr,
        strata_map: &strata_map,
        sample_batch_label: &sample_batch_label,
        sample_propbin: &sample_propbin,
        n_perm: args.n_permutations,
    };
    let pb = new_progress_bar(n_strata as u64).with_message("strata");
    for (k, job) in plan.into_iter().enumerate() {
        let (batch_label, stratum, is_meta) = (&job.batch_label, job.stratum, job.pooled);
        let stratum_id = strata.len();
        strata.push(stratum_entry(
            batch_label,
            stratum as usize,
            &strata_map,
            &edges,
            &cell_names,
            if is_meta {
                None
            } else {
                Some(batch_label.as_ref())
            },
        ));
        let seed = if is_meta {
            base_seed
                .wrapping_add(0xDEAD_BEEF)
                .wrapping_add(stratum as u64)
        } else {
            base_seed.wrapping_add(stratum as u64 * 1_000_003)
        };
        let t0 = std::time::Instant::now();
        let mut br = score_pairs_for_stratum(&score_inputs, &job, seed, stratum_id);
        info!(
            "  [{}/{}] batch={} stratum={} n_samples={} → {} rows ({:.1}s)",
            k + 1,
            n_strata,
            batch_label,
            strata_map.label(stratum as usize),
            job.samples.len(),
            br.len(),
            t0.elapsed().as_secs_f32()
        );
        rows.append(&mut br);
        pb.inc(1);
    }
    pb.finish_and_clear();

    if log::log_enabled!(log::Level::Info) {
        eprintln!();
        eprintln!("{}", pvalue_histogram(&rows, 50));
        eprintln!();
    }

    //////////////////////
    // 11. Write output //
    //////////////////////
    let [out_path, json_path]: [std::path::PathBuf; 2] =
        lra_outputs(LraMethod::CoexpressionTest, &out, &[])
            .try_into()
            .expect("a table and its sidecar");
    let (out_path, json_path) = (
        out_path.to_string_lossy().into_owned(),
        json_path.to_string_lossy().into_owned(),
    );
    info!(
        "Writing {} rows to {}",
        rows.len(),
        crate::util::staging::final_str(&out_path)
    );
    write_lr_activity(&out_path, &rows)?;

    let upstream_meta_path = manifest.to_string_lossy().into_owned();
    let upstream_meta = crate::util::metadata::PintoMetadata::read(manifest).ok();
    write_lr_activity_json(
        &json_path,
        lc_prefix,
        upstream_meta.as_ref().map(|_| upstream_meta_path.as_str()),
        &rows,
        &strata,
    )?;
    info!("Wrote {}", crate::util::staging::final_str(&json_path));

    let json = recorded(std::path::Path::new(&json_path));
    crate::util::metadata::PintoMetadata::backfill_output(manifest, |o| o.lr_activity = Some(json));

    Ok(())
}

/// `pinto lra --method contact-effect`: expression, coordinates and spatial
/// contacts, from the `--from` run or built from the coordinates given.
fn contact_effect(args: &SrtLrActivityArgs, input: &LraInput, out: &str) -> anyhow::Result<()> {
    use crate::lr_activity::ligand_effect::pipeline::run;
    use crate::lr_activity::ligand_effect::{RunInputs, Settings};
    let memory_budget = crate::util::memory::budget_var()?;
    let contacts = load_contacts(input)?;
    let stratify = stratifies(args, input);
    let read = (args.link_community.is_some() || stratify)
        .then(|| crate::lr_activity::input::link_community_of_contacts(input, &contacts));
    // by default, a link-community table that cannot be read leaves the whole
    // tissue, said so, rather than no table at all
    let link_community_of_pair = match read {
        Some(Err(e)) if stratify => {
            log::warn!(
                "Estimating on the whole tissue alone: the run's link communities could not \
                 be read ({e:#}); --marginal-only says so without trying"
            );
            None
        }
        read => read.transpose()?,
    };
    let stratify = stratify && link_community_of_pair.is_some();
    let manifest = record_manifest(input, out, &contacts)?;
    let inputs = RunInputs {
        settings: Settings {
            out,
            manifest: &manifest,
            from_run: input.run.is_some(),
            lr_pairs: args.lr_pairs.as_deref(),
            targets: &args.targets,
            species: args.species,
            seed: args.input.seed,
            only: &args.only,
            shard: args.shard,
            link_community: args.link_community,
            min_receivers: args.min_receivers,
            cell_types: input.cell_types.as_deref(),
            region: input.region.as_deref(),
            plant_region: None,
            plant_link_communities: None,
            plant_cell_types: None,
            cell_type_stratum: None,
            effect_sign_mix: 0.0,
            simulate_export: None,
            reference_data: None,
            reference_data_labels: None,
            region_jackknife: args.input.region_jackknife,
            abf_prior_scale: args.input.abf_prior_scale,
            curve_quantiles: args.input.curve_quantiles,
            tile_width: args.input.tile_width,
            null_permutations: args.null_permutations,
            propensity_coefficients: args.propensity_coefficients,
            field_methods: args.input.field_method_options(),
            memory_budget,
        },
        data: &contacts.data,
        axis: &contacts.axis,
        pairs: &contacts.pairs,
        cell_section: &contacts.cell_section,
        coords: &contacts.coords,
        cell_type: contacts
            .cell_type
            .as_ref()
            .map(|(c, n)| (c.as_slice(), n.as_slice())),
        region: contacts
            .region
            .as_ref()
            .map(|(c, n)| (c.as_slice(), n.as_slice())),
        link_community_of_pair: link_community_of_pair.as_deref(),
    };
    let by_cell_type = !one_scope(args) && names_cell_types(contacts.cell_type.as_ref());
    // a full run's collected tables are its own or none: an older run's
    // never stands beside it, also when this one estimates the whole tissue
    // alone (--marginal-only, or link communities it cannot read)
    if args.link_community.is_none() && args.shard.is_none() && args.only.is_empty() {
        crate::lr_activity::ligand_effect::stratified::remove_earlier_collected_tables(out)?;
    }
    if stratify || by_cell_type {
        crate::lr_activity::ligand_effect::stratified::run_strata(&inputs, stratify, by_cell_type)
            .map(drop)
    } else {
        run(&inputs)
    }
}

/// Whether a contact-effect run estimates through each link community as well
/// as on the whole tissue: by default, when its `--from` run has link
/// communities, unless `--marginal-only` or a single scope is asked
/// (`--link-community`, `--shard`, `--only`).
fn stratifies(args: &SrtLrActivityArgs, input: &LraInput) -> bool {
    let records = input
        .run
        .as_ref()
        .is_some_and(|run| run.meta.link_community().is_some());
    crate::lr_activity::stratifies_by_default(records, one_scope(args))
}

/// Whether a contact-effect run estimates one scope alone, never stratified:
/// `--marginal-only`, or a single scope asked (`--link-community`, `--shard`,
/// `--only`).
fn one_scope(args: &SrtLrActivityArgs) -> bool {
    args.marginal_only
        || args.link_community.is_some()
        || args.shard.is_some()
        || !args.only.is_empty()
}

/// Whether the run's cell types (codes and names) name one type or more, so
/// a stratified run estimates within each
/// ([`crate::lr_activity::ligand_effect::cell_type_strata`]).
fn names_cell_types<C>(cell_type: Option<&(C, Vec<Box<str>>)>) -> bool {
    cell_type.is_some_and(|(_, names)| {
        names
            .iter()
            .any(|n| &**n != crate::lr_activity::input::UNASSIGNED)
    })
}

/// Whether output prefixes `a` and `b`, their folders made, name the same
/// files: the same folder through any symbolic link or `..` and the same
/// name, or a file of `b`'s that `a` reaches as well (its name in another
/// case, on a file system that ignores case).
fn same_prefix(a: &str, b: &str) -> bool {
    let resolved = |p: &str| -> Option<std::path::PathBuf> {
        let path = std::path::absolute(p).ok()?;
        Some(
            std::fs::canonicalize(path.parent()?)
                .ok()?
                .join(path.file_name()?),
        )
    };
    let file = |p: &str, suffix: &str| std::fs::canonicalize(format!("{p}{suffix}")).ok();
    resolved(a).is_some_and(|r| resolved(b) == Some(r))
        || [".pinto.json", ".lra-simulate.parquet"]
            .iter()
            .any(|s| file(a, s).is_some_and(|f| file(b, s) == Some(f)))
}

/// `pinto lra simulate`: the contact-effect analysis's power and
/// calibration check on this tissue.
pub fn fit_lra_simulate(args: &LraSimulateArgs) -> anyhow::Result<()> {
    use crate::lr_activity::ligand_effect::pipeline::{
        clear_single_outputs, run_simulate, run_simulate_one,
    };
    use crate::lr_activity::ligand_effect::{RunInputs, Settings};
    // A single scenario is checked before any data is read, and needs its
    // own prefix: calls run side by side would all write the run's.
    let single = args.single()?;
    anyhow::ensure!(
        single.is_none() || args.out.is_some(),
        "a single scenario (--one, --set, --pairs, --null-pairs) needs --out: calls side by \
         side would all write {{prefix}}.lra-simulate.parquet"
    );
    let memory_budget = crate::util::memory::budget_var()?;
    let input = args.input.resolve()?;
    let out = input.out(args.out.as_deref())?;
    mkdir_parent(&out)?;
    if single.is_some() {
        // the outputs' final names, which a staged `out` stands for
        let at_final = crate::util::staging::final_str(&out);
        if let Some(run) = &input.run {
            anyhow::ensure!(
                !same_prefix(&at_final, &run.prefix),
                "--out {at_final} is the --from run's prefix, whose {{prefix}}.lra-simulate.parquet is \
                 the built-in grid's; give a single scenario a prefix of its own"
            );
        }
        // Before any data is read, so a call that fails there leaves no
        // earlier call's outputs to pass for its own. A staged call clears
        // nothing at the final names: its outputs replace the earlier
        // call's when it is done, the sidecar taken away first. A shard
        // clears nothing: only the merge writes the call's outputs.
        if args.shard.is_none() {
            clear_single_outputs(&out)?;
        }
    }
    // A shard clears its own earlier shard file, at its final name, so a
    // shard file is always of its latest attempt finished: else the merge
    // would record as complete an `--export` this attempt is rewriting.
    if let Some(s) = args.shard {
        let at_final = crate::util::staging::final_str(&out);
        crate::util::staging::remove_file_if_present(
            crate::lr_activity::ligand_effect::shard::sim_path(&at_final, s),
        )?;
    }
    let contacts = load_contacts(&input)?;
    // planted through link communities, they must be read; planted in cell
    // types, each run is also read on them when the run has them, as
    // stratified `lra` would
    let records = input
        .run
        .as_ref()
        .is_some_and(|run| run.meta.link_community().is_some());
    let read_too = args.causal_cell_types.is_some() && records;
    let link_community_of_pair = match (args.causal_link_communities, read_too) {
        (Some(_), _) => Some(crate::lr_activity::input::link_community_of_contacts(
            &input, &contacts,
        )?),
        (None, true) => crate::lr_activity::input::link_community_of_contacts(&input, &contacts)
            .map_err(|e| log::warn!("Not reading link communities: {e:#}"))
            .ok(),
        (None, false) => None,
    };
    // A single scenario writes its own sidecar and records nothing in a
    // manifest, so it is handed none.
    let manifest = match single {
        Some(_) => std::path::PathBuf::new(),
        None => record_manifest(&input, &out, &contacts)?,
    };
    let inputs = RunInputs {
        settings: Settings {
            out: &out,
            manifest: &manifest,
            from_run: input.run.is_some(),
            lr_pairs: args.lr_pairs.as_deref(),
            targets: &args.targets,
            species: args.species,
            seed: args.input.seed,
            only: &[],
            shard: None,
            link_community: None,
            min_receivers: args.min_receivers,
            cell_types: input.cell_types.as_deref(),
            region: input.region.as_deref(),
            plant_region: args.plant_region.as_deref(),
            plant_link_communities: args.causal_link_communities.map(|max_causal| {
                crate::lr_activity::ligand_effect::simulate::PlantLinkCommunities {
                    max_causal: max_causal as usize,
                    link_share: args.planted_link_share,
                    read_cap: args.read_link_communities,
                }
            }),
            plant_cell_types: args.causal_cell_types.map(|m| m as usize),
            cell_type_stratum: None,
            effect_sign_mix: args.effect_sign_mix,
            simulate_export: args.export.as_deref(),
            reference_data: args.reference_data.as_deref(),
            reference_data_labels: args.reference_data_labels.as_deref(),
            region_jackknife: args.input.region_jackknife,
            abf_prior_scale: args.input.abf_prior_scale,
            curve_quantiles: args.input.curve_quantiles,
            tile_width: args.input.tile_width,
            null_permutations: 0,
            propensity_coefficients: false,
            field_methods: args.input.field_method_options(),
            memory_budget,
        },
        data: &contacts.data,
        axis: &contacts.axis,
        pairs: &contacts.pairs,
        cell_section: &contacts.cell_section,
        coords: &contacts.coords,
        cell_type: contacts
            .cell_type
            .as_ref()
            .map(|(c, n)| (c.as_slice(), n.as_slice())),
        region: contacts
            .region
            .as_ref()
            .map(|(c, n)| (c.as_slice(), n.as_slice())),
        link_community_of_pair: link_community_of_pair.as_deref(),
    };
    match &single {
        Some(one) => run_simulate_one(&inputs, one, args.shard),
        None => run_simulate(&inputs, args.shard),
    }
}

pub(super) fn stratum_entry(
    batch_label: &str,
    stratum: usize,
    strata_map: &CommunityStrata,
    edges: &[(usize, usize, u32, Option<Box<str>>)],
    cell_names: &[Box<str>],
    batch_filter: Option<&str>,
) -> StratumEntry {
    let name_of = |c: usize| {
        cell_names
            .get(c)
            .cloned()
            .unwrap_or_else(|| format!("cell_{c}").into_boxed_str())
    };
    // Each edge appears once per orientation in the stratum; keep the
    // un-flipped instances so the sidecar lists every participating pair
    // exactly once, with no direction claimed.
    let edges_named: Vec<(Box<str>, Box<str>)> = strata_map
        .oriented(stratum)
        .iter()
        .filter(|&&(_, flipped)| !flipped)
        .filter(|&&(e, _)| {
            let b = &edges[e as usize].3;
            match batch_filter {
                // Edges left unbatched (no `batch` column in coord_pairs)
                // are matched by the synthetic `BATCH_LABEL_ALL` stratum
                // — `derive_cell_batch_labels` already gave those cells
                // that label, so the per-edge filter has to agree.
                Some(bf) => match b.as_ref().map(|s| s.as_ref()) {
                    Some(eb) => eb == bf,
                    None => bf == BATCH_LABEL_ALL,
                },
                None => true,
            }
        })
        .map(|&(e, _)| {
            let (i, j, _, _) = edges[e as usize];
            (name_of(i), name_of(j))
        })
        .collect();
    StratumEntry {
        batch: Box::from(batch_label),
        community: strata_map.community(stratum) as i32,
        edges: edges_named,
    }
}
