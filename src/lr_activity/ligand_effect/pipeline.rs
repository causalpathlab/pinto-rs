//! The commands from input to tables: `pinto lra` and `pinto lra simulate`.

use super::estimate::field_method_seed;
use super::estimate::{estimate_pair_shared, LinesFor, PairData};
use super::field_methods::SubunitCounts;
use super::fits::LigandShare;
use super::genes::GeneStore;
use super::ligand_propensities::ligand_shares;
use super::memory::{ligand_chunks, ligand_memory, pair_memory, pair_workers, run_bounded};
use super::null_draws::NullRow;
use super::options::EffectOpts;
use super::overlap::NuisanceOpts;
use super::pairs::{pair_genes, reference_pairs, scarcest_subunit, signalling_genes, Pair};
use super::propensity_coefficients::{self, PropensityCoefficients};
use super::shard::{self, TableRecord};
use super::simulate::{self, default_grid, simulate, SimBase, SimShared};
use super::tissue::{identity_bins, Tissue, TissueInputs, TissueOpts};
use super::{
    contacts, only, options, output, receivers, report, rows, timing, Internals, RunInputs,
    Settings, INTERNALS, LOG_TARGET,
};
use crate::lr_activity::args::RegionJackknife;
use crate::util::common::*;
use data_beans::utilities::name_matching::GeneIndex;
use std::path::Path;

mod null;
mod single;

pub use single::{clear_single_outputs, run_simulate_one};
#[cfg(test)]
pub(super) use single::{interleaved_ranks, random_labels};

/// The shared progress bar over the long stages. Where no bar can draw (the
/// log of a background job, a pipe) each twentieth of the way is logged too.
struct Progress {
    bar: indicatif::ProgressBar,
    done: std::sync::atomic::AtomicU64,
}

impl Progress {
    fn new(total: usize, what: &'static str) -> Self {
        Self {
            bar: new_progress_bar(total as u64).with_message(what),
            done: 0.into(),
        }
    }

    fn inc(&self) {
        self.bar.inc(1);
        let done = 1 + self.done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let total = self.bar.length().unwrap_or(done).max(1);
        if self.bar.is_hidden() && done * 20 / total > (done - 1) * 20 / total {
            // Not through the log, whose default level would hide it.
            let elapsed = self.bar.elapsed().as_secs_f64();
            // The rate so far, which for runs of like cost is the honest guess.
            let left = elapsed * total.saturating_sub(done) as f64 / done as f64;
            eprintln!(
                "{done}/{total} {} ({elapsed:.0}s, about {left:.0}s left)",
                self.bar.message(),
            );
        }
    }

    fn finish(&self) {
        self.bar.finish_and_clear();
    }
}

/// Everything both the analysis and the benchmark start from.
pub(super) struct Prepared {
    pub(super) tissue: Tissue,
    pub(super) pairs: Vec<Pair>,
    /// What the field methods used over every pair of the run, a shard's
    /// too, for the manifest.
    field_methods: crate::util::metadata::FieldMethodsRecord,
    /// Pairs the full analysis would estimate, of which `pairs` are kept.
    n_all: usize,
    /// Each kept pair's place among those `n_all`, and with `--shard` the
    /// names of all `n_all` (ligand, receptor), for the run key.
    index_in_all: Vec<usize>,
    all_names: Vec<(Box<str>, Box<str>)>,
    /// [`shard::tissue_key`], for a shard's run key.
    tissue_key: String,
    store: GeneStore,
    local: HashMap<usize, usize>,
    pub(super) eopts: EffectOpts,
    reference_record: Option<std::path::PathBuf>,
    /// The genes the receivers' identity leaves out, by name, sorted.
    pub(super) identity_excluded: Vec<String>,
    /// [`Settings::memory_budget`].
    pub(super) memory_budget: Option<usize>,
    /// Every gene's name, by the index the pairs hold.
    gene_names: Vec<Box<str>>,
}

/// A pair's program targets, each with its weight and its counts.
pub(super) type Program<'a> = Vec<(f64, &'a [(u32, f32)])>;

impl Prepared {
    /// Two weightings of `p`'s program, as given and with hub targets
    /// down-weighted by specificity: the estimate averages them by Rubin's
    /// rules, so the spread between them widens the interval instead of a
    /// switch picking one.
    pub(super) fn program_weightings(&self, p: &Pair) -> (Program<'_>, Program<'_>) {
        let weighting = |spec: bool| -> Program<'_> {
            p.targets
                .iter()
                .map(|(g, w, s)| {
                    let w = if spec { w * s } else { *w };
                    (w, self.store.nonzeros(self.local[g]))
                })
                .filter(|(w, _)| *w != 0.0)
                .collect()
        };
        (weighting(false), weighting(true))
    }

    /// `p` as the estimate reads it: on the ligand counts `lig` (its own,
    /// or a null draw's), its receptor counts `rec`, and its two program
    /// weightings ([`Prepared::program_weightings`]), the second read when
    /// it keeps enough targets; a complex's subunits' counts `subunits`.
    pub(super) fn pair_data<'a>(
        &self,
        p: &'a Pair,
        (lig, rec): (&'a [f64], &'a [f64]),
        subunits: SubunitCounts<'a>,
        (plain, specific): (&'a Program<'_>, &'a Program<'_>),
    ) -> PairData<'a> {
        PairData {
            ligand: &p.ligand,
            receptor: &p.receptor,
            ligand_counts: lig,
            receptor_counts: rec,
            subunits,
            shuffle_seed: field_method_seed(self.eopts.seed, &p.ligand, &p.receptor),
            targets: plain,
            reweighted: (specific.len() >= INTERNALS.min_targets).then_some(specific.as_slice()),
            n_removed: p.n_removed,
        }
    }

    pub(super) fn ligand_counts(&self, p: &Pair) -> Vec<f64> {
        self.complex_counts(&p.ligand_genes)
    }

    pub(super) fn receptor_counts(&self, p: &Pair) -> Vec<f64> {
        self.complex_counts(&p.receptor_genes)
    }

    /// Each subunit's counts of a complex, `None` for a single gene.
    pub(super) fn subunit_counts(&self, genes: &[usize]) -> Option<Vec<Vec<f64>>> {
        let n = self.tissue.n();
        (genes.len() > 1).then(|| {
            genes
                .iter()
                .map(|g| self.store.dense(self.local[g], n))
                .collect()
        })
    }

    /// A complex is present to the extent its scarcest subunit is.
    fn complex_counts(&self, genes: &[usize]) -> Vec<f64> {
        let n = self.tissue.n();
        if let [g] = genes {
            return self.store.dense(self.local[g], n);
        }
        let cols: Vec<Vec<f64>> = genes
            .iter()
            .map(|g| self.store.dense(self.local[g], n))
            .collect();
        scarcest_subunit(&cols)
    }
}

/// Which pairs to estimate: all of them or those `--only` names (a shard's
/// are chosen once the receivers are read, [`keep_shard`]).
fn pairs_kept(
    a: &Settings<'_>,
    all: &[Pair],
    gene_names: &[Box<str>],
    index: &GeneIndex,
) -> anyhow::Result<Vec<bool>> {
    if a.only.is_empty() {
        return Ok(vec![true; all.len()]);
    }
    let wanted = only::parse(a.only)?;
    let keep = only::select(&wanted, all, gene_names, index)?;
    info!(
        target: LOG_TARGET,
        "--only: {} of {} pairs ({})",
        keep.iter().filter(|&&k| k).count(),
        all.len(),
        wanted
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(keep)
}

/// The tissue the receivers live in, at the fixed scales and folds.
fn build_tissue(
    inp: &RunInputs<'_>,
    identity: &Mat,
    identity_bin: &[usize],
    log1p_depth: &[f32],
) -> anyhow::Result<Tissue> {
    let k = INTERNALS;
    let community_pairs = super::link_community_scope::community_pairs_of_run(inp)?;
    let topts = TissueOpts {
        scales: k.scales.to_vec(),
        tile: inp.settings.tile_width,
        folds: k.folds,
        seed: inp.settings.seed,
        ..TissueOpts::default()
    };
    let mut tissue = Tissue::build(
        &TissueInputs {
            coords: inp.coords,
            section: inp.cell_section,
            pairs: inp.pairs,
            identity,
            identity_bin,
            log1p_depth,
            cell_type: inp.cell_type.map(|(codes, _)| codes),
            region: inp.region,
            link_community: community_pairs.as_ref(),
        },
        &topts,
    )?
    .with_cell_type_names(inp.cell_type.map_or_else(Vec::new, |(_, n)| n.to_vec()));
    tissue
        .field_methods
        .configure(&inp.settings.field_methods)?;
    (tissue.field_methods).keep_geometry_within(super::memory::pair_memory_budget(
        inp.settings.memory_budget,
    ));
    Ok(tissue)
}

/// The run's options as the manifest records them: the genes left out of
/// the identity, so the viewer draws the receivers as they were without
/// the files that decided them, and what the field methods used.
pub(super) fn recorded_options(
    a: &Settings<'_>,
    prep: &Prepared,
) -> crate::util::metadata::LraOptions {
    crate::util::metadata::LraOptions {
        identity_excluded: prep.identity_excluded.clone(),
        field_methods: Some(prep.field_methods.clone()),
        ..a.options()
    }
}

/// The estimator's options: the fixed settings and the run's seed.
fn effect_opts(
    seed: u64,
    region_jackknife: RegionJackknife,
    abf_prior_scale: f64,
    curve_quantiles: options::CurveQuantiles,
) -> EffectOpts {
    let k = INTERNALS;
    EffectOpts {
        curve_quantiles,
        keep_arm_weights: false,
        threshold: None,
        min_overlap: k.min_overlap,
        abf_prior_scale,
        seed,
        competences: &options::COMPETENCE_GRID,
        curve: true,
        nuisance: NuisanceOpts::default(),
        min_arm: k.min_arm,
        min_ess: k.min_ess,
        fit_thin: false,
        region_jackknife,
    }
}

pub(super) fn prepare(inp: &RunInputs<'_>) -> anyhow::Result<Prepared> {
    let a = &inp.settings;
    let gene_names = inp.axis.feature_names().to_vec();
    let index = GeneIndex::build(&gene_names);
    let (all, record) = reference_pairs(&a.choices(), &gene_names, &index)?;
    let excluded = signalling_genes(&all);
    let mut identity_excluded: Vec<String> = excluded
        .iter()
        .map(|&g| gene_names[g].to_string())
        .collect();
    identity_excluded.sort_unstable();
    let n_all = all.len();
    let keep = pairs_kept(a, &all, &gene_names, &index)?;
    let index_in_all: Vec<usize> = (0..n_all).filter(|&k| keep[k]).collect();
    let all_names = match a.shard {
        Some(_) => all
            .iter()
            .map(|p| (p.ligand.clone(), p.receptor.clone()))
            .collect(),
        None => Vec::new(),
    };
    let pairs: Vec<Pair> = all
        .into_iter()
        .zip(keep)
        .filter_map(|(p, k)| k.then_some(p))
        .collect();

    let (receivers, row_of_cell) = receivers::receiver_rows(inp.coords, inp.pairs);
    let needed = pair_genes(&pairs);
    let local: HashMap<usize, usize> = needed.iter().enumerate().map(|(k, &g)| (g, k)).collect();
    info!(
        target: LOG_TARGET,
        "Reading {} genes (ligands, receptors, targets) sparsely over {} receivers...",
        needed.len(),
        receivers.len()
    );
    let (store, log1p_depth) = GeneStore::read(inp.data, inp.axis, &needed, &row_of_cell)?;

    let (identity, identity_bin) = identity_bins(inp.data, inp.axis, &excluded, inp.cell_section)?;
    let tissue = build_tissue(inp, &identity, &identity_bin, &log1p_depth)?;
    debug_assert_eq!(tissue.cell, receivers);
    let field_methods = (tissue.field_methods).record(
        &a.field_methods,
        pairs.iter().map(|p| (&*p.ligand, &*p.receptor)),
    );
    let mut prep = Prepared {
        field_methods,
        tissue,
        pairs,
        n_all,
        index_in_all,
        all_names,
        tissue_key: shard::tissue_key(
            inp.data.num_columns(),
            &gene_names,
            inp.pairs,
            inp.coords,
            inp.cell_section,
        ),
        store,
        local,
        eopts: effect_opts(
            a.seed,
            a.region_jackknife,
            a.abf_prior_scale,
            a.curve_quantiles,
        ),
        reference_record: Some(record),
        identity_excluded,
        memory_budget: a.memory_budget,
        gene_names,
    };
    if let Some(s) = a.shard {
        keep_shard(&mut prep, s);
    }
    Ok(prep)
}

/// `--shard`: keep the pairs dealt to shard `s` ([`shard::deal`]), each
/// weighed by its competent receivers (one at least): the fits run over
/// them, and a pair with none ends at once.
fn keep_shard(prep: &mut Prepared, s: shard::Shard) {
    let weight: Vec<f64> = prep
        .pairs
        .par_iter()
        .map(|p| {
            let competent =
                competent_receivers(&prep.tissue, &prep.receptor_counts(p), &prep.eopts);
            competent.iter().filter(|&&c| c).count().max(1) as f64
        })
        .collect();
    let of = shard::deal(&ligand_groups(&prep.pairs), &weight, s.count);
    let keep: Vec<bool> = of.iter().map(|&k| k == s.index).collect();
    let mine: f64 = (0..weight.len())
        .filter(|&k| keep[k])
        .map(|k| weight[k])
        .sum();
    info!(
        target: LOG_TARGET,
        "--shard {s}: {} of {} pairs, {:.1}% of the competent receivers to fit on",
        keep.iter().filter(|&&k| k).count(),
        prep.pairs.len(),
        100.0 * mine / weight.iter().sum::<f64>().max(1.0)
    );
    let pairs = std::mem::take(&mut prep.pairs);
    prep.index_in_all = (0..pairs.len()).filter(|&k| keep[k]).collect();
    prep.pairs = pairs
        .into_iter()
        .zip(keep)
        .filter_map(|(p, k)| k.then_some(p))
        .collect();
}

/// Record lra's outputs and the settings in the run's manifest, each path
/// absolute ([`crate::lr_activity::recorded`]): the fixed ones, with the
/// `--abf-prior-scale` and `--tile-width` the run used.
pub(super) fn record(
    manifest: &Path,
    (abf_prior_scale, tile): (f64, f64),
    set: impl FnOnce(&mut crate::util::metadata::LraFiles) + Send + 'static,
) -> anyhow::Result<()> {
    let settings = Internals {
        abf_prior_scale,
        tile,
        ..INTERNALS
    };
    crate::util::metadata::PintoMetadata::backfill(manifest, move |m| {
        set(&mut m.outputs.lra);
        m.outputs.lra.settings = serde_json::to_value(settings).ok();
    });
    Ok(())
}

/// How many ligands to estimate at once, each its pairs one after another.
/// A live pair holds a few dozen receiver-length vectors, and its ligand the
/// propensities fitted beforehand ([`super::ligand_propensities`]), which
/// bounds how many run at once ([`super::memory::pair_workers`]): a pair's
/// passes over the rows are memory-bound, and more of them at once slow
/// each other down. Beside the pair's own vectors, a threshold's fits
/// ([`super::fits::ThresholdFits`]) hold per competence threshold an effect
/// modifier and a pair column, and own ligand, niche and the main and three
/// step propensities.
fn ligands_at_once(prep: &Prepared, ligands: usize) -> usize {
    let (tissue, eopts) = (&prep.tissue, &prep.eopts);
    let nc = eopts.competences.len();
    let threshold_fits = 2 * nc + 2 + 1 + 3;
    let own = super::fits::ligand_col_count(tissue);
    let per_ligand = ligand_memory(
        34 + threshold_fits,
        own,
        tissue,
        prep.eopts.curve_quantiles.as_slice().len(),
    );
    pair_workers(per_ligand, tissue, prep.memory_budget).min(ligands)
}

/// Each pair of `groups` (each a ligand's pairs) estimated on its ligand's
/// counts `counts` (the real ones, or a null draw's), the ligands in chunks
/// ([`ligand_chunks`]): every propensity a chunk's pairs will read is
/// fitted first, all its ligands together ([`ligand_shares`]), then its
/// pairs run, one ligand's after another on one worker, ligands side by
/// side, and `after_chunk` reads the chunk's ligands before their shares
/// are dropped. Each pair's index with its rows.
fn estimate_in_chunks(
    prep: &Prepared,
    groups: &[Vec<usize>],
    counts: impl Fn(&[usize]) -> Vec<f64> + Sync,
    lines: LinesFor,
    pb: &Progress,
    mut after_chunk: impl FnMut(&[LigandWork<'_>]) -> anyhow::Result<()>,
) -> anyhow::Result<Vec<(usize, Vec<rows::EffectRow>)>> {
    let concurrent = ligands_at_once(prep, groups.len());
    let mut by_pair = Vec::with_capacity(prep.pairs.len());
    let curve = prep.eopts.curve_quantiles.as_slice().len();
    for chunk in ligand_chunks(groups, &prep.tissue, prep.memory_budget, curve) {
        let chunk: Vec<&Vec<usize>> = chunk.iter().collect();
        let lig: Vec<Vec<f64>> = chunk.par_iter().map(|g| counts(g)).collect();
        let shares = ligand_shares(prep, &chunk, &lig, lines.sensitivity())?;
        let work: Vec<LigandWork<'_>> = (chunk.into_iter().zip(&lig).zip(&shares))
            .map(|((group, lig), share)| LigandWork { group, lig, share })
            .collect();
        by_pair.extend(run_bounded(
            &work,
            concurrent,
            |&LigandWork { group, lig, share }| {
                group
                    .iter()
                    .map(|&k| {
                        let out = estimate_one(prep, &prep.pairs[k], lig, share, lines);
                        pb.inc();
                        (k, out)
                    })
                    .collect()
            },
        ));
        after_chunk(&work)?;
    }
    Ok(by_pair)
}

/// One ligand of a chunk as its worker reads it: its pairs, its counts and
/// its share of propensities.
struct LigandWork<'a> {
    group: &'a Vec<usize>,
    lig: &'a [f64],
    share: &'a LigandShare,
}

/// The pairs grouped by ligand (its genes, so a complex is one ligand), each
/// group in pair order.
fn ligand_groups(pairs: &[Pair]) -> Vec<Vec<usize>> {
    use crate::util::ablation::{dense_ids, group};
    group(&dense_ids(pairs.iter().map(|p| p.ligand_genes.as_slice())))
}

/// The ligand names of the pairs `group` (indices into `pairs`, one
/// ligand's), each once, in pair order: pairs naming one gene by other
/// names share its propensities.
pub(super) fn ligand_names<'p>(pairs: &'p [Pair], group: &[usize]) -> Vec<&'p str> {
    let mut names: Vec<&str> = Vec::new();
    for &k in group {
        let name = &*pairs[k].ligand;
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

/// One pair's rows on the ligand counts `lig` (its own, or a null draw's),
/// its propensities its ligand's, from `share`, each carrying what `lines`
/// asks for ([`LinesFor`]); a pair that fails is warned about and has none.
fn estimate_one(
    prep: &Prepared,
    p: &Pair,
    lig: &[f64],
    share: &LigandShare,
    lines: LinesFor,
) -> Vec<rows::EffectRow> {
    let rec = prep.receptor_counts(p);
    let (plain, specific) = prep.program_weightings(p);
    // the field methods read a complex's subunits, on the lines that carry them
    let parts = |genes: &[usize]| {
        lines
            .every_method()
            .then(|| prep.subunit_counts(genes))
            .flatten()
    };
    let (lig_parts, rec_parts) = (parts(&p.ligand_genes), parts(&p.receptor_genes));
    let subunits = SubunitCounts {
        ligand: lig_parts.as_deref(),
        receptor: rec_parts.as_deref(),
    };
    let data = prep.pair_data(p, (lig, &rec), subunits, (&plain, &specific));
    estimate_pair_shared(&prep.tissue, &data, &prep.eopts, share, lines).unwrap_or_else(|e| {
        warn!(target: LOG_TARGET, "{}-{}: {e}", p.ligand, p.receptor);
        Vec::new()
    })
}

/// Each pair's rows, in pair order. The ligands go in chunks
/// ([`ligand_chunks`]): every propensity a chunk's pairs will read is
/// fitted first, all ligands together ([`super::ligand_propensities`]), then
/// the pairs run, one ligand's after another on one worker, ligands side by
/// side. With `coefficients`, every ligand's propensity fits on the full
/// design beside them ([`PropensityCoefficients`]).
fn estimate_pairs(
    prep: &Prepared,
    coefficients: bool,
) -> anyhow::Result<(Vec<Vec<rows::EffectRow>>, Option<PropensityCoefficients>)> {
    let pb = Progress::new(prep.pairs.len(), "ligand-receptor pairs");
    // Largest first, so a ligand with many pairs does not start last and
    // set the finishing time; the rows are put back in pair order below.
    let mut groups = ligand_groups(&prep.pairs);
    groups.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let concurrent = ligands_at_once(prep, groups.len());
    if concurrent > 1 {
        info!(target: LOG_TARGET, "Estimating up to {concurrent} ligands at a time");
    }
    let t_pairs = std::time::Instant::now();
    let real = |group: &[usize]| prep.ligand_counts(&prep.pairs[group[0]]);
    let mut propensity = coefficients.then(|| {
        let tissue = &prep.tissue;
        PropensityCoefficients::new(propensity_coefficients::columns(
            &tissue.groups,
            &super::fits::ligand_col_names(tissue),
        ))
    });
    // after the pairs, so a fit one of them made on first use is kept too
    let keep = |work: &[LigandWork<'_>]| {
        if let Some(c) = propensity.as_mut() {
            for w in work {
                for ligand in ligand_names(&prep.pairs, w.group) {
                    c.add(ligand, w.share)?;
                }
            }
        }
        Ok(())
    };
    let mut by_pair =
        estimate_in_chunks(prep, &groups, real, LinesFor::ContactEffectTable, &pb, keep)?;
    by_pair.sort_by_key(|(k, _)| *k);
    let rows: Vec<Vec<rows::EffectRow>> = by_pair.into_iter().map(|(_, r)| r).collect();
    pb.finish();
    info!(
        target: LOG_TARGET,
        "Estimated {} pairs in {:.0}s ({concurrent} at a time). Thread time: {}",
        prep.pairs.len(),
        t_pairs.elapsed().as_secs_f64(),
        timing::summary()
    );
    Ok((rows, propensity.map(PropensityCoefficients::settled)))
}

/// What the run's tables are recorded with ([`shard::TableRecord`]).
fn table_record(a: &Settings<'_>, prep: &Prepared) -> TableRecord {
    TableRecord {
        // absolute, so a merge run from another folder finds it
        manifest: std::path::absolute(a.manifest).unwrap_or_else(|_| a.manifest.to_path_buf()),
        from_run: a.from_run,
        abf_prior_scale: a.abf_prior_scale,
        options: recorded_options(a, prep),
        reference_record: prep.reference_record.clone(),
        n_all: prep.n_all,
        tissue: prep.tissue_key.clone(),
        cell_type_stratum: a.cell_type_stratum.cloned(),
    }
}

/// Record the tables in the manifest: a `--only` run (`only`, of `n_pairs`
/// pairs) as a subset beside the full table, any other as the full table
/// with its reference.
fn record_tables(
    record: &TableRecord,
    only: &[Box<str>],
    n_pairs: usize,
    path: &str,
    thresholds_path: &str,
    null: Option<&str>,
) -> anyhow::Result<()> {
    let recorded = |p: &str| crate::lr_activity::recorded(Path::new(p));
    let options = record.options.clone();
    let (table, thresholds) = (recorded(path), recorded(thresholds_path));
    let null = null.map(recorded);
    if only.is_empty() && options.link_community.is_none() && options.cell_type_stratum.is_none() {
        let reference = record
            .reference_record
            .as_deref()
            .map(crate::lr_activity::recorded);
        self::record(
            &record.manifest,
            (record.abf_prior_scale, record.options.tile_width),
            |o| {
                o.table = Some(table);
                o.thresholds = Some(thresholds);
                o.null = null;
                o.record_options(options);
                o.reference = reference;
            },
        )
    } else {
        let entry = crate::util::metadata::LraSubset {
            only: only::canonical(only),
            pairs: n_pairs,
            of: record.n_all,
            table,
            thresholds,
            null,
            options: Some(options),
        };
        self::record(
            &record.manifest,
            (record.abf_prior_scale, record.options.tile_width),
            |o| o.record_subset(entry),
        )
    }
}

/// Write the effect and thresholds tables of `rows` (`n_pairs` pairs) under
/// `out` and record them; the effect table's path and the local fdrs'
/// scope.
fn write_tables(
    out: &str,
    only: &[Box<str>],
    record: &TableRecord,
    n_pairs: usize,
    rows: &[rows::EffectRow],
    outputs: &Outputs,
) -> anyhow::Result<(String, String)> {
    let link_community = record.options.link_community;
    let stratum = record.cell_type_stratum.as_ref();
    let (path, thresholds_path) = match stratum {
        Some(s) => super::cell_type_strata::table_and_thresholds_paths(out, &s.tag()),
        None => super::link_community_scope::table_and_thresholds_paths(out, only, link_community),
    };
    let q_scope = match stratum {
        Some(s) => format!("co-expression lfdr fitted within {}", s.label()),
        None => super::link_community_scope::q_scope(only, n_pairs, record.n_all, link_community),
    };
    let read =
        crate::util::metadata::FieldMethodsRecord::read_of(record.options.field_methods.as_ref());
    output::write_effects(&path, rows, &q_scope, read)?;
    output::write_thresholds(&thresholds_path, rows)?;
    // an older run's tables beside the table no longer match it
    for retired in output::retired_beside(&path) {
        crate::util::staging::remove_file_if_present(retired)?;
    }
    let null_path = output::null_beside(&path);
    write_or_remove(&null_path, outputs.null.as_deref(), |path, null| {
        output::write_null(path, null)?;
        Ok(format!("{} null estimates", null.len()))
    })?;
    let propensity_path = output::propensity_beside(&path);
    write_or_remove(&propensity_path, outputs.propensity.as_ref(), |path, p| {
        output::write_propensity(path, p)?;
        Ok(format!("{} propensity fits' coefficients", p.fits.len()))
    })?;
    let null = outputs.null.as_ref().map(|_| null_path.as_str());
    record_tables(record, only, n_pairs, &path, &thresholds_path, null)?;
    Ok((path, q_scope))
}

/// A table beside the effect table at `path`: `write` it from `what` when
/// the run made it, saying what it wrote, else remove an earlier run's,
/// which is not this table's.
fn write_or_remove<T: ?Sized>(
    path: &str,
    what: Option<&T>,
    write: impl FnOnce(&str, &T) -> anyhow::Result<String>,
) -> anyhow::Result<()> {
    match what {
        Some(what) => {
            let wrote = write(path, what)?;
            info!(
                target: LOG_TARGET,
                "Wrote {wrote} to {}",
                crate::util::staging::final_str(path)
            );
            Ok(())
        }
        None => Ok(crate::util::staging::remove_file_if_present(path)?),
    }
}

/// The lines a run ends with.
fn print_run_summary(
    manifest: &Path,
    only: &[Box<str>],
    rows: &[rows::EffectRow],
    path: &str,
    q_scope: &str,
) {
    let power_check = crate::util::metadata::PintoMetadata::read(manifest)
        .ok()
        .and_then(|m| m.outputs.lra.simulate);
    let path = crate::util::staging::final_str(path);
    crate::util::staging::say(output::console_summary(rows, &path, power_check.as_deref()));
    if !only.is_empty() {
        crate::util::staging::say(format!(
            "  {q_scope}; the full table, when there is one, is unchanged"
        ));
    }
}

/// `--shard`: the shard's pairs' rows, before the local fdrs, to
/// [`shard::path`]; no table, nothing recorded.
fn write_shard(
    a: &Settings<'_>,
    s: shard::Shard,
    prep: &Prepared,
    by_pair: Vec<Vec<rows::EffectRow>>,
    mut null: Option<Vec<Vec<NullRow>>>,
    propensity: Option<PropensityCoefficients>,
) -> anyhow::Result<()> {
    let record = table_record(a, prep);
    let names = prep.all_names.iter().map(|(l, r)| (&**l, &**r));
    let run_key = shard::run_key(&record, names);
    let pairs = by_pair
        .into_iter()
        .zip(&prep.index_in_all)
        .enumerate()
        .map(|(k, (rows, &index))| shard::ShardPair {
            index,
            rows,
            null: null
                .as_mut()
                .map(|n| std::mem::take(&mut n[k]))
                .unwrap_or_default(),
        })
        .collect();
    let file = shard::Contents::Lra(Box::new(shard::ShardFile {
        header: shard::Header::new(s, run_key),
        record,
        pairs,
        propensity,
    }));
    let path = super::link_community_scope::shard_path(a.out, s, a.link_community);
    shard::write(&path, &file)?;
    crate::util::staging::say(format!(
        "Shard {s}: {} pairs to {}; `pinto lra merge` puts the {} shards together",
        prep.pairs.len(),
        crate::util::staging::final_str(&path),
        s.count
    ));
    Ok(())
}

pub fn run(inp: &RunInputs<'_>) -> anyhow::Result<()> {
    run_prepared(inp, &prepare(inp)?)
}

/// [`run`] on the receivers `prep` holds, made by [`prepare`] from `inp`
/// (its tissue under `inp`'s link community, if any).
pub(super) fn run_prepared(inp: &RunInputs<'_>, prep: &Prepared) -> anyhow::Result<()> {
    let a = &inp.settings;
    let (by_pair, propensity) = estimate_pairs(prep, a.propensity_coefficients)?;
    let null = (a.null_permutations > 0)
        .then(|| null::estimate_null_draws(prep, a.null_permutations, a.seed))
        .transpose()?;
    if let Some(s) = a.shard {
        return write_shard(a, s, prep, by_pair, null, propensity);
    }
    let record = table_record(a, prep);
    let rows = by_pair.into_iter().flatten().collect();
    let null = null.map(|n| n.into_iter().flatten().collect());
    let outputs = Outputs { null, propensity };
    finish(a.out, a.only, &record, prep.pairs.len(), rows, outputs)?;
    Ok(())
}

/// What a run writes beside its table when asked: the null draws'
/// estimates (`--null-permutations`) and the propensity coefficients
/// (`--propensity-coefficients`).
struct Outputs {
    null: Option<Vec<NullRow>>,
    propensity: Option<PropensityCoefficients>,
}

/// Every estimated pair's `rows` (`n_pairs` pairs) judged across pairs
/// ([`report::report`]), written under `out` and recorded
/// ([`write_tables`]), and the run's closing lines: what a run and a merge
/// end with alike. The effect table's path.
fn finish(
    out: &str,
    only: &[Box<str>],
    record: &TableRecord,
    n_pairs: usize,
    mut rows: Vec<rows::EffectRow>,
    outputs: Outputs,
) -> anyhow::Result<String> {
    report::report(&mut rows, INTERNALS.min_arm);
    let (path, q_scope) = write_tables(out, only, record, n_pairs, &rows, &outputs)?;
    // a cell-type stratum ends in the run's by-cell-type summary
    if record.cell_type_stratum.is_none() {
        print_run_summary(&record.manifest, only, &rows, &path, &q_scope);
    }
    Ok(path)
}

/// `{out}.pinto.json`, when it does not exist yet, as the shard's manifest
/// at `shard_manifest` reads but for its prefix and time.
fn own_manifest(shard_manifest: &Path, out: &str) -> anyhow::Result<std::path::PathBuf> {
    use crate::util::metadata::{manifest_path, now_secs, PintoMetadata};
    let out = crate::util::staging::final_str(out);
    let path = std::path::PathBuf::from(manifest_path(&out));
    let shard = PintoMetadata::read(shard_manifest)
        .map_err(|e| anyhow::anyhow!("{}: {e}", shard_manifest.display()))?;
    PintoMetadata {
        timestamp: now_secs(),
        prefix: out,
        outputs: Default::default(),
        ..shard
    }
    .write_if_missing(&path)?;
    Ok(path)
}

/// `pinto lra merge`: every shard of a run at `shards`, its tables under
/// `out` as a run without `--shard` writes them, recorded in its manifest.
pub fn merge(shards: &[String], out: &str) -> anyhow::Result<()> {
    let files = shard::read_set(shards)?;
    // out's folder, as a run without --shard makes it
    legume_numeric::matrix::common_io::mkdir_parent(out)?;
    if matches!(files[0], shard::Contents::Simulate(_)) {
        return merge_sim(files, out);
    }
    let shard::Merged {
        run_key,
        mut record,
        count,
        rows,
        null,
        propensity,
    } = shard::merge_lra(files)?;
    if !record.from_run {
        // a run on data files: the merge's own manifest, as the shards' own
        record.manifest = own_manifest(&record.manifest, out)?;
    }
    info!(
        target: LOG_TARGET,
        "Merging {count} shards: {} pairs, {} rows",
        record.n_all,
        rows.len()
    );
    finish(
        out,
        &[],
        &record,
        record.n_all,
        rows,
        Outputs { null, propensity },
    )?;
    // which shards made these tables, for a later call to check, and their
    // options, for a viewer the manifest's record never reaches
    let text = serde_json::to_string_pretty(&serde_json::json!({
        "run_key": run_key,
        "shards": count,
        "options": record.options,
    }))?;
    let merge_record =
        super::link_community_scope::merge_record_path(out, record.options.link_community);
    super::reference::write_atomic(Path::new(&merge_record), text.as_bytes())?;
    Ok(())
}

/// Who is competent for this receptor, by the estimator's own rule.
pub(super) fn competent_receivers(
    tissue: &Tissue,
    receptor_counts: &[f64],
    eopts: &EffectOpts,
) -> Vec<bool> {
    let detected: Vec<bool> = receptor_counts.iter().map(|&r| r > 0.0).collect();
    contacts::competence(&tissue.identity_bin, &detected, eopts.competence())
}

/// The most abundant distinct ligands among pairs with receivers to estimate
/// on: a benchmark on a ligand seen in a handful of cells would measure
/// sparsity, not the estimator, one without competent receivers would measure
/// nothing, and three receptors of one ligand would benchmark one ligand three
/// times.
///
/// With a planted region, the competent receivers counted are those inside it.
fn benchmark_pairs(
    prep: &Prepared,
    eopts: &EffectOpts,
    n_pairs: usize,
    region: Option<u32>,
) -> anyhow::Result<Vec<usize>> {
    let pairs = &prep.pairs;
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let abundance = |p: &Pair| {
        p.ligand_genes
            .iter()
            .map(|g| prep.store.total(prep.local[g]))
            .fold(f64::INFINITY, f64::min)
    };
    order.sort_by(|&x, &y| abundance(&pairs[y]).total_cmp(&abundance(&pairs[x])));
    // Both arms at `min_arm` receivers, were the competent receivers split evenly.
    let enough = 2 * eopts.min_arm;
    let inside = region
        .map(|code| prep.tissue.region_rows(code).map(|r| prep.tissue.mask(r)))
        .transpose()?;
    let has_receivers = |k: usize| {
        let competent = competent_receivers(&prep.tissue, &prep.receptor_counts(&pairs[k]), eopts);
        (0..competent.len())
            .filter(|&i| competent[i] && inside.as_ref().is_none_or(|m| m[i]))
            .count()
            >= enough
    };
    let mut seen_ligand: HashSet<&[usize]> = HashSet::default();
    let order: Vec<usize> = order
        .into_iter()
        .filter(|&k| {
            let ligand = pairs[k].ligand_genes.as_slice();
            !seen_ligand.contains(ligand) && has_receivers(k) && seen_ligand.insert(ligand)
        })
        .take(n_pairs)
        .collect();
    anyhow::ensure!(
        !order.is_empty(),
        "no pair has {enough} receptor-competent receivers{} to benchmark on",
        if region.is_some() {
            " in the planted region"
        } else {
            ""
        }
    );
    Ok(order)
}

/// The real-gene confounder and its counts: the most abundant gene read for
/// the run that no benchmarked pair uses. It is left out of the identity
/// projection with the other signalling and program genes, so it lies
/// outside the adjustment's basis.
fn real_gene_confounder(prep: &Prepared, order: &[usize]) -> Option<(usize, Vec<f64>)> {
    let store = &prep.store;
    let mut used: HashSet<usize> = HashSet::default();
    for &k in order {
        let p = &prep.pairs[k];
        used.extend(&p.ligand_genes);
        used.extend(&p.receptor_genes);
        used.extend(p.targets.iter().map(|(g, _, _)| *g));
    }
    prep.local
        .iter()
        .filter(|(g, _)| !used.contains(*g))
        .max_by(|x, y| {
            store
                .total(*x.1)
                .total_cmp(&store.total(*y.1))
                .then(y.0.cmp(x.0))
        })
        .map(|(&g, &l)| (g, store.dense(l, prep.tissue.n())))
}

/// Name the real-gene confounder, or drop that kind from the grid when no
/// gene is left to play it.
fn settle_real_gene(
    pairs: &[Pair],
    confounder_gene: Option<&(usize, Vec<f64>)>,
    gopts: &mut simulate::GridOpts,
) {
    match confounder_gene {
        Some((g, _)) => {
            let name = pairs
                .iter()
                .find(|p| p.ligand_genes == [*g])
                .map_or_else(|| format!("gene #{g}"), |p| p.ligand.to_string());
            info!(target: LOG_TARGET, "Real-gene confounder: {name}");
        }
        None if gopts
            .confounders
            .contains(&simulate::ConfounderKind::RealGene) =>
        {
            warn!(
                target: LOG_TARGET,
                "No gene outside the benchmarked pairs for the real-gene confounder; dropped"
            );
            gopts
                .confounders
                .retain(|&c| c != simulate::ConfounderKind::RealGene);
        }
        None => {}
    }
}

/// What every benchmarked pair's runs share.
struct Benchmark<'a> {
    prep: &'a Prepared,
    eopts: &'a EffectOpts,
    grid: &'a [simulate::Scenario],
    confounder_gene: Option<&'a [f64]>,
    /// The real-gene field at each scale, shared by every pair.
    gene_fields: &'a [(f64, Vec<f64>)],
    seed: u64,
    pb: &'a Progress,
    /// `--reference-data`, fitted ([`fit_reference_program_genes`]).
    reference_data: Option<&'a simulate::reference_data::ReferenceProgramGenes>,
    /// `--causal-link-communities` ([`sim_communities`]).
    communities: Option<&'a simulate::SimCommunities>,
    /// `--causal-cell-types` ([`sim_cell_types`]) and `--effect-sign-mix`.
    cell_types: Option<&'a simulate::SimCellTypes>,
    effect_sign_mix: f64,
    /// `--export` ([`sim_export`]).
    export: Option<&'a simulate::Export>,
}

/// `--export`'s writer, the tissue's cells and the field methods' settings
/// written, for the call of run key `run_key` (its shards sharing the
/// folder), recording the call by its output prefix and seed; `None`
/// without it.
pub(super) fn sim_export(
    inp: &RunInputs<'_>,
    prep: &Prepared,
    run_key: &str,
) -> anyhow::Result<Option<simulate::Export>> {
    let a = &inp.settings;
    let Some(dir) = a.simulate_export else {
        return Ok(None);
    };
    let call = simulate::export::call_record(a.out, a.seed);
    let names = inp.data.column_names()?;
    simulate::Export::create(dir, &prep.tissue, &names, (run_key, call)).map(Some)
}

/// `--reference-data` fitted over the program genes of the pairs `order`, each
/// identity bin matched to a group by those genes' bin means; `None` without
/// it.
fn fit_reference_program_genes(
    prep: &Prepared,
    a: &Settings<'_>,
    order: &[usize],
) -> anyhow::Result<Option<simulate::reference_data::ReferenceProgramGenes>> {
    let Some(path) = a.reference_data else {
        return Ok(None);
    };
    let mut genes: Vec<usize> = order
        .iter()
        .flat_map(|&k| prep.pairs[k].targets.iter().map(|(g, _, _)| *g))
        .collect();
    genes.sort_unstable();
    genes.dedup();
    let names: Vec<Box<str>> = genes.iter().map(|&g| prep.gene_names[g].clone()).collect();
    let nonzeros: Vec<&[(u32, f32)]> = genes
        .iter()
        .map(|g| prep.store.nonzeros(prep.local[g]))
        .collect();
    let bin_means = simulate::target_bin_means(&prep.tissue, &nonzeros);
    info!(target: LOG_TARGET, "Fitting the reference data {path}...");
    let r = simulate::reference_data::ReferenceProgramGenes::fit(
        path,
        a.reference_data_labels,
        &names,
        &bin_means,
        &simulate::receivers_by_bin(&prep.tissue),
    )?;
    let mut bins_of_group = vec![0usize; r.cell_groups.len()];
    for &k in &r.cell_group_of_bin {
        bins_of_group[k] += 1;
    }
    let per_group: Vec<String> = r
        .cell_groups
        .iter()
        .zip(&bins_of_group)
        .filter(|(_, &n)| n > 0)
        .map(|((name, _), n)| format!("{name} {n}"))
        .collect();
    info!(
        target: LOG_TARGET,
        "Reference data: {} of {} program genes drawn with it; identity bins per cell group: {}",
        names.iter().filter(|n| r.gene_position(n).is_some()).count(),
        names.len(),
        per_group.join(", ")
    );
    Ok(Some(r))
}

/// What a benchmarked pair's runs draw on, read once: its ligand and receptor
/// counts, its competent receivers, and its program's weights and bin
/// means.
struct PairSim {
    ligand: Vec<f64>,
    receptor: Vec<f64>,
    /// A complex receptor's subunits' counts, `None` for a single gene.
    receptor_subunits: Option<Vec<Vec<f64>>>,
    competent: Vec<bool>,
    weights: Vec<f64>,
    bin_means: Vec<f64>,
    /// Each program gene's position in the reference data, under it.
    reference_position_of_target: Option<Vec<Option<usize>>>,
}

impl PairSim {
    fn new(
        prep: &Prepared,
        eopts: &EffectOpts,
        p: &Pair,
        reference_data: Option<&simulate::reference_data::ReferenceProgramGenes>,
    ) -> Self {
        let (tissue, store, local) = (&prep.tissue, &prep.store, &prep.local);
        let ligand = prep.ligand_counts(p);
        let receptor = prep.receptor_counts(p);
        let competent = competent_receivers(tissue, &receptor, eopts);
        let weights = p.targets.iter().map(|(_, w, _)| *w).collect();
        let genes: Vec<&[(u32, f32)]> = p
            .targets
            .iter()
            .map(|(g, _, _)| store.nonzeros(local[g]))
            .collect();
        Self {
            ligand,
            receptor,
            receptor_subunits: prep.subunit_counts(&p.receptor_genes),
            competent,
            weights,
            bin_means: simulate::target_bin_means(tissue, &genes),
            reference_position_of_target: reference_data.map(|r| {
                p.targets
                    .iter()
                    .map(|(g, _, _)| r.gene_position(&prep.gene_names[*g]))
                    .collect()
            }),
        }
    }

    fn base<'a>(&'a self, p: &'a Pair, confounder_gene: Option<&'a [f64]>) -> SimBase<'a> {
        SimBase {
            ligand: &p.ligand,
            receptor: &p.receptor,
            ligand_counts: &self.ligand,
            target_weights: &self.weights,
            target_bin_means: &self.bin_means,
            competent: &self.competent,
            receptor_counts: &self.receptor,
            receptor_subunits: self.receptor_subunits.as_deref(),
            confounder_gene,
            reference_position_of_target: self.reference_position_of_target.as_deref(),
        }
    }
}

impl Benchmark<'_> {
    /// The runs of pair `k` on the scenarios `scenarios` (indices into the
    /// grid), each with its scenario; a scenario that fails is warned about
    /// and has no row.
    fn pair_runs(&self, k: usize, scenarios: &[usize]) -> Vec<(usize, Option<simulate::SimRow>)> {
        let (prep, eopts, grid) = (self.prep, self.eopts, self.grid);
        let tissue = &prep.tissue;
        let p = &prep.pairs[k];
        let pair = PairSim::new(prep, eopts, p, self.reference_data);
        let base = pair.base(p, self.confounder_gene);
        let shared = SimShared {
            producers: simulate::calibrate_producers(tissue, base.ligand_counts),
            gene_fields: self.gene_fields,
            field: None,
            reference_data: self.reference_data,
            communities: self.communities,
            cell_types: self.cell_types,
            effect_sign_mix: self.effect_sign_mix,
            export: self.export,
        };
        // Scenarios are independent: run as many at once as the memory
        // budget allows (each holds about a pair's worth of vectors).
        // and the receivers' copula factors under reference data
        let factors = self.reference_data.map_or(0, |r| r.copula_rank());
        // a planted link community's reads run after the whole tissue's fit
        // has let go of its buffers, each on fewer receivers: no more at once
        let per_run = pair_memory(50 + factors, tissue);
        let concurrent = pair_workers(per_run, tissue, prep.memory_budget);
        run_bounded(scenarios, concurrent, |&si| {
            let seed = legume_numeric::matrix::rand_util::mix_seed(
                self.seed,
                (k * grid.len() + si) as u64,
            );
            let r = match simulate(tissue, &base, &shared, &grid[si], eopts, seed) {
                Ok(r) => {
                    run_done(p, &format!("scenario {si}"), r.seconds);
                    Some(r)
                }
                Err(e) => {
                    warn!(target: LOG_TARGET, "{}-{} scenario {si}: {e}", p.ligand, p.receptor);
                    None
                }
            };
            self.pb.inc();
            vec![(si, r)]
        })
    }
}

/// The link communities a call reads every run on, as stratified `lra`
/// fits each ([`simulate::plant_link_communities`]), shared by every run of
/// the call: under `--causal-link-communities` also what it plants through
/// (an error without the run's link communities), under
/// `--causal-cell-types` read alone when the run has them; `None` without
/// an effect planted in groups.
pub(super) fn sim_communities(
    inp: &RunInputs<'_>,
    prep: &Prepared,
) -> anyhow::Result<Option<simulate::SimCommunities>> {
    let a = &inp.settings;
    let plants = a.plant_link_communities.is_some();
    if !plants && a.plant_cell_types.is_none() {
        return Ok(None);
    }
    let of_pair = match inp.link_community_of_pair {
        Some(of_pair) => of_pair,
        None if plants => {
            anyhow::bail!("--causal-link-communities needs the --from run's link communities")
        }
        None => return Ok(None),
    };
    let (_, row_of) = receivers::receiver_rows(inp.coords, inp.pairs);
    let c = simulate::plant_link_communities(
        &prep.tissue,
        (inp.pairs, &row_of),
        of_pair,
        a.plant_link_communities,
        a.min_receivers,
        a.seed,
    );
    let c = match c {
        Ok(c) => c,
        Err(e) if !plants => {
            info!(target: LOG_TARGET, "Not reading link communities: {e:#}");
            return Ok(None);
        }
        Err(e) => return Err(e.context("--causal-link-communities")),
    };
    if let Some(plant) = a.plant_link_communities {
        let carried: usize = c.communities.iter().map(|k| k.carrying.links()).sum();
        let links: usize = c
            .communities
            .iter()
            .map(|k| k.view.community.exposure_contacts.links())
            .sum();
        info!(
            target: LOG_TARGET,
            "Planting each effect through 1 to {} of {} link communities ({carried} of their \
             {links} links carry the ligand); each run read on {}",
            plant.max_causal,
            c.communities.len(),
            plant.read_cap.map_or_else(
                || "every one".to_string(),
                |n| format!("the largest {n} and its causal ones")
            )
        );
    } else {
        info!(
            target: LOG_TARGET,
            "Each run also read on every one of {} link communities, as stratified lra reads them",
            c.communities.len()
        );
    }
    Ok(Some(c))
}

/// How a call plants its effect in groups, as its record and run key hold
/// it: the causal cell types asked for with their `--min-receivers`, the
/// link communities' settings, and `--effect-sign-mix` when not 0.
pub(super) fn planted_groups(a: &Settings<'_>) -> serde_json::Value {
    serde_json::json!({
        "plant_cell_types": a.plant_cell_types.map(|max_causal| serde_json::json!({
            "max_causal": max_causal,
            "min_receivers": a.min_receivers,
        })),
        "plant_link_communities": simulate::PlantLinkCommunities::asked(a.plant_link_communities, a.min_receivers),
        "effect_sign_mix": (a.effect_sign_mix > 0.0).then_some(a.effect_sign_mix),
    })
}

/// The receiver cell types a call reads every run on, as stratified `lra`
/// fits each ([`simulate::SimCellTypes`]): under `--causal-cell-types` also
/// what it plants in (an error without named types), under
/// `--causal-link-communities` read alone when the run names types; `None`
/// without an effect planted in groups.
pub(super) fn sim_cell_types(
    inp: &RunInputs<'_>,
    prep: &Prepared,
) -> anyhow::Result<Option<simulate::SimCellTypes>> {
    let a = &inp.settings;
    let plants = a.plant_cell_types.is_some();
    if !plants && a.plant_link_communities.is_none() {
        return Ok(None);
    }
    let Some(c) = simulate::SimCellTypes::new(&prep.tissue, a.plant_cell_types, a.min_receivers)?
    else {
        anyhow::ensure!(
            !plants,
            "--causal-cell-types: no named receiver cell type with --min-receivers {} \
             receivers and folds that each hold some (give --cell-types, or a --from run with \
             a lupin round)",
            a.min_receivers
        );
        return Ok(None);
    };
    let names = c
        .types
        .iter()
        .map(|t| &*t.name)
        .collect::<Vec<_>>()
        .join(", ");
    match a.plant_cell_types {
        Some(max_causal) => info!(
            target: LOG_TARGET,
            "Planting each effect in 1 to {max_causal} of {} receiver cell types ({names}); \
             each run read on every one, as stratified lra reads them",
            c.types.len(),
        ),
        None => info!(
            target: LOG_TARGET,
            "Each run also read on every one of {} receiver cell types ({names}), as \
             stratified lra reads them",
            c.types.len(),
        ),
    }
    Ok(Some(c))
}

/// The region code `--plant-region` names among the tissue's `--region`
/// labels, `unassigned` not one of them; `None` without it.
pub(super) fn planted_region(tissue: &Tissue, name: Option<&str>) -> anyhow::Result<Option<u32>> {
    let Some(name) = name else {
        return Ok(None);
    };
    let (_, names) = tissue
        .region
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--plant-region {name} needs --region"))?;
    let unassigned = crate::lr_activity::input::UNASSIGNED;
    let code = names
        .iter()
        .position(|n| &**n == name)
        .filter(|_| name != unassigned)
        .ok_or_else(|| {
            let choices: Vec<&str> = names
                .iter()
                .map(|n| &**n)
                .filter(|&n| n != unassigned)
                .collect();
            anyhow::anyhow!(
                "--plant-region {name}: not a region of --region (has {})",
                choices.join(", ")
            )
        })?;
    info!(target: LOG_TARGET, "Planting every effect in region {name} alone");
    Ok(Some(code as u32))
}

pub fn run_simulate(inp: &RunInputs<'_>, shard: Option<shard::Shard>) -> anyhow::Result<()> {
    run_grid(inp, simulate::GridOpts::default(), shard)
}

/// The built-in benchmark on the grid `gopts` builds ([`default_grid`]).
pub(super) fn run_grid(
    inp: &RunInputs<'_>,
    mut gopts: simulate::GridOpts,
    shard: Option<shard::Shard>,
) -> anyhow::Result<()> {
    let a = &inp.settings;
    let prep = prepare(inp)?;
    // The benchmark plants on one competence threshold.
    let eopts = &EffectOpts {
        competences: &options::BENCHMARK_COMPETENCE,
        ..prep.eopts
    };
    let region = planted_region(&prep.tissue, a.plant_region)?;
    let communities = sim_communities(inp, &prep)?;
    let cell_types = sim_cell_types(inp, &prep)?;
    let order = benchmark_pairs(&prep, eopts, gopts.pairs, region)?;
    let confounder_gene = real_gene_confounder(&prep, &order);
    settle_real_gene(&prep.pairs, confounder_gene.as_ref(), &mut gopts);
    let grid: Vec<simulate::Scenario> = default_grid(&gopts)
        .into_iter()
        .map(|s| simulate::Scenario { region, ..s })
        .collect();
    info!(
        target: LOG_TARGET,
        "Simulating {} scenarios × {} pairs on the real tissue...",
        grid.len(),
        order.len()
    );
    let confounder_counts = confounder_gene.as_ref().map(|(_, v)| v.as_slice());
    let gene_fields = simulate::gene_fields(&prep.tissue, confounder_counts, &gopts.scales);
    let reference_data = fit_reference_program_genes(&prep, a, &order)?;
    // the runs, pair by pair in benchmark order, each pair's scenarios in
    // grid order: run `o * grid.len() + si` is scenario `si` of `order[o]`
    let n_runs = grid.len() * order.len();
    let finish = shard::SimFinish::Grid {
        manifest: std::path::absolute(a.manifest).unwrap_or_else(|_| a.manifest.to_path_buf()),
        from_run: a.from_run,
        abf_prior_scale: a.abf_prior_scale,
        tile_width: a.tile_width,
        plant_region: a.plant_region.map(str::to_string),
        reference_provenance: reference_data
            .as_ref()
            .map(|r| serde_json::to_string_pretty(&r.provenance()))
            .transpose()?,
        cell_types: simulate::SimCellTypes::names(cell_types.as_ref()),
        planted_groups: planted_groups(a),
        field_methods: Some(prep.field_methods.clone()),
    };
    let mine: Vec<usize> = match shard {
        Some(s) => {
            let pair_of_run: Vec<usize> = (0..n_runs).map(|j| order[j / grid.len()]).collect();
            let groups: Vec<Vec<usize>> = (0..order.len())
                .map(|o| (o * grid.len()..(o + 1) * grid.len()).collect())
                .collect();
            sim_shard_runs(&prep, eopts, &pair_of_run, &groups, s)
        }
        None => (0..n_runs).collect(),
    };
    // every run of the call, for the run key: its shards' and its export's;
    // the options decide every run's row, as the seed, grid and pairs do
    let names: Vec<String> = order
        .iter()
        .map(|&k| format!("{}:{}", prep.pairs[k].ligand, prep.pairs[k].receptor))
        .collect();
    let options = serde_json::to_string(&a.options())?;
    let described = format!("{} {options} {grid:?} {names:?}", a.seed);
    let run_key = shard::sim_run_key(&prep.tissue_key, &finish, &described);
    let export = sim_export(inp, &prep, &run_key)?;
    let pb = Progress::new(mine.len(), "benchmark runs");
    let benchmark = Benchmark {
        prep: &prep,
        eopts,
        grid: &grid,
        confounder_gene: confounder_counts,
        gene_fields: &gene_fields,
        seed: a.seed,
        pb: &pb,
        reference_data: reference_data.as_ref(),
        communities: communities.as_ref(),
        cell_types: cell_types.as_ref(),
        effect_sign_mix: a.effect_sign_mix,
        export: export.as_ref(),
    };
    let mut runs: Vec<shard::SimRun> = Vec::new();
    for (o, &k) in order.iter().enumerate() {
        let scenarios: Vec<usize> = mine
            .iter()
            .filter(|&&j| j / grid.len() == o)
            .map(|&j| j % grid.len())
            .collect();
        if scenarios.is_empty() {
            continue;
        }
        for (si, row) in benchmark.pair_runs(k, &scenarios) {
            runs.push(shard::SimRun {
                index: o * grid.len() + si,
                row,
                rank: o,
                planted: true,
                seed: 0,
            });
        }
    }
    pb.finish();
    let export = export.map(simulate::Export::finish).transpose()?;
    if let Some(s) = shard {
        return write_sim_shard(a.out, s, run_key, finish, export, n_runs, runs);
    }
    finish_sim(a.out, &finish, runs, export.as_ref())
}

/// The runs `shard` is dealt of a simulate call, `pair_of_run` each run's
/// pair, `groups` the runs kept together (a pair's scenarios), each run
/// weighed by its pair's competent receivers ([`shard::deal`]).
fn sim_shard_runs(
    prep: &Prepared,
    eopts: &EffectOpts,
    pair_of_run: &[usize],
    groups: &[Vec<usize>],
    s: shard::Shard,
) -> Vec<usize> {
    let mut competent: HashMap<usize, f64> = HashMap::default();
    for &k in pair_of_run {
        competent.entry(k).or_insert_with(|| {
            let c = competent_receivers(&prep.tissue, &prep.receptor_counts(&prep.pairs[k]), eopts);
            c.iter().filter(|&&x| x).count().max(1) as f64
        });
    }
    let weight: Vec<f64> = pair_of_run.iter().map(|k| competent[k]).collect();
    let of = shard::deal(groups, &weight, s.count);
    let mine: Vec<usize> = (0..of.len()).filter(|&j| of[j] == s.index).collect();
    info!(
        target: LOG_TARGET,
        "--shard {s}: {} of {} runs",
        mine.len(),
        of.len()
    );
    mine
}

/// A finished benchmark run, named, for the log of a long call.
fn run_done(p: &Pair, what: &str, seconds: f64) {
    eprintln!(
        "run done: {}-{} {what} in {seconds:.0}s",
        p.ligand, p.receptor
    );
}

/// `--shard` of a simulate call of run key `run_key`: its `runs` of the
/// call's `n_runs`, how the call finishes and `--export`'s record, to
/// [`shard::sim_path`]; no table.
fn write_sim_shard(
    out: &str,
    s: shard::Shard,
    run_key: String,
    finish: shard::SimFinish,
    export: Option<simulate::ExportRecord>,
    n_runs: usize,
    runs: Vec<shard::SimRun>,
) -> anyhow::Result<()> {
    let n = runs.len();
    let file = shard::Contents::Simulate(Box::new(shard::SimShardFile {
        header: shard::Header::new(s, run_key),
        n_runs,
        finish,
        runs,
        export,
    }));
    let path = shard::sim_path(out, s);
    shard::write(&path, &file)?;
    crate::util::staging::say(format!(
        "Shard {s}: {n} of {n_runs} runs to {}; `pinto lra merge` puts the {} shards together",
        crate::util::staging::final_str(&path),
        s.count
    ));
    Ok(())
}

/// Every simulate shard at `files` put together under `out`, as the call
/// without `--shard` finishes.
fn merge_sim(files: Vec<shard::Contents>, out: &str) -> anyhow::Result<()> {
    let count = files.len();
    let shard::SimMerged {
        run_key,
        mut finish,
        runs,
        export,
    } = shard::merge_sim(files)?;
    if let shard::SimFinish::Grid {
        manifest,
        from_run: false,
        ..
    } = &mut finish
    {
        *manifest = own_manifest(manifest, out)?;
    }
    info!(target: LOG_TARGET, "Merging {count} shards: {} runs", runs.len());
    finish_sim(out, &finish, runs, export.as_ref())?;
    let text = serde_json::to_string_pretty(&serde_json::json!({
        "run_key": run_key,
        "shards": count,
    }))?;
    super::reference::write_atomic(Path::new(&output::merge_record_path(out)), text.as_bytes())?;
    Ok(())
}

/// A simulate call's end once every run is in (`runs`, in order): the
/// grid's table, reference-data sidecar and record, or `--one`'s scored
/// table and sidecar ([`single::finish_one`]); then `--export`'s record.
fn finish_sim(
    out: &str,
    finish: &shard::SimFinish,
    runs: Vec<shard::SimRun>,
    export: Option<&simulate::ExportRecord>,
) -> anyhow::Result<()> {
    match finish {
        shard::SimFinish::One {
            plant_region,
            record,
            cell_types,
        } => single::finish_one(out, (plant_region.as_deref(), cell_types), record, runs),
        shard::SimFinish::Grid {
            manifest,
            abf_prior_scale,
            tile_width,
            plant_region,
            reference_provenance,
            cell_types,
            field_methods,
            ..
        } => {
            let rows: Vec<simulate::SimRow> = runs.into_iter().filter_map(|r| r.row).collect();
            let plant_region = plant_region.as_deref();
            let path = output::lra_simulate_path(out);
            let read = crate::util::metadata::FieldMethodsRecord::read_of(field_methods.as_ref());
            output::write_sim(&path, &rows, plant_region, read)?;
            output::write_sim_strata(out, (&rows, None), cell_types, read)?;
            // the reference data the program genes were drawn with, beside
            // the table
            // (an earlier run's is removed when this one used none)
            let side = format!("{}.reference-data.json", path.trim_end_matches(".parquet"));
            match reference_provenance {
                Some(r) => std::fs::write(&side, format!("{r}\n"))?,
                None if Path::new(&side).exists() => std::fs::remove_file(&side)?,
                None => {}
            }
            let table = crate::lr_activity::recorded(Path::new(&path));
            let field_methods = field_methods.clone();
            record(manifest, (*abf_prior_scale, *tile_width), |o| {
                o.simulate = Some(table);
                o.simulate_field_methods = field_methods;
            })?;
            crate::util::staging::say(output::sim_summary(&rows, plant_region));
            crate::util::staging::say(format!(
                "lra-simulate: wrote {} runs to {}",
                rows.len(),
                crate::util::staging::final_str(&path)
            ));
            Ok(())
        }
    }?;
    export.map(simulate::ExportRecord::write).transpose()?;
    Ok(())
}
