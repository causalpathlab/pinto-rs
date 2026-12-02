//! Fitting every gene, with its section jackknife, in one of two ways:
//!
//! * `fit_genes_on_cpu_threads` (`--device cpu`, and `metal`, which has no
//!   kernel here): one gene per rayon task, `contrast_fit` and
//!   `section_jackknife` on the CPU;
//! * `fit_genes_on_device` (`--device cuda`): blocks of genes on the GPU,
//!   `batched_contrast_fit`, each gene over its own sets with counts, a
//!   block as many genes as fit the device's free memory.
//!
//! Both read a gene's activity the same way (`write_activity_of_gene`): its
//! pooled counts on each pair, divided by its same-section factor.

use super::batched_contrast_fit::{fit_block_of_genes, GeneRows, SetsOnDevice};
use super::contrast_fit::{
    contrast_sets_of_gene, ContrastFitSettings, IterationCounts, PairStates,
};
use super::matched_other_donor_pairs::MatchedOtherDonorPairs;
use super::outputs::FittedGene;
use super::{same_section_gene_factor, section_jackknife, IndexedSections};
use crate::util::common::*;

/// What a gene's activity is read with.
pub(super) struct ActivityInputs<'a> {
    pub matched: &'a MatchedOtherDonorPairs,
    /// For every pair, the pairs that list it among their matches.
    pub pairs_matching_pair: &'a [Vec<u32>],
    pub sections: &'a IndexedSections,
}

/// One thread's scratch over all pairs, all 0 / false between genes.
struct GeneScratch {
    activity_of_pair: Vec<f32>,
    pair_has_signal: Vec<bool>,
}

impl ActivityInputs<'_> {
    fn number_of_pairs(&self) -> usize {
        self.sections.section_index_of_pair.len()
    }

    fn new_scratch(&self) -> GeneScratch {
        GeneScratch {
            activity_of_pair: vec![0f32; self.number_of_pairs()],
            pair_has_signal: vec![false; self.number_of_pairs()],
        }
    }

    /// Write a gene's activity into the scratch at its `nonzero_pairs`: the
    /// pooled count divided by the exp of its section's log factor.
    /// `clear_activity_of_gene` puts the scratch back to 0.
    fn write_activity_of_gene(&self, nonzero_pairs: &[(u32, f32)], scratch: &mut GeneScratch) {
        for &(pair, count) in nonzero_pairs {
            scratch.activity_of_pair[pair as usize] = count;
        }
        let pairs_with_signal = self.pairs_with_own_or_matched_counts(nonzero_pairs, scratch);
        let log_factor_of_section = same_section_gene_factor::log_factor_of_section_for_gene(
            &scratch.activity_of_pair,
            &pairs_with_signal,
            self.matched,
            &self.sections.section_index_of_pair,
            &self.sections.number_of_pairs_in_section,
        );
        for &(pair, _) in nonzero_pairs {
            let pair = pair as usize;
            scratch.activity_of_pair[pair] /=
                log_factor_of_section[self.sections.section_index_of_pair[pair]].exp();
        }
    }

    /// The pairs whose log ratio to their matches is not exactly 0 for a
    /// gene: those with a count of their own, and those with one among their
    /// matches; each once (marked in the scratch, then unmarked).
    fn pairs_with_own_or_matched_counts(
        &self,
        nonzero_pairs: &[(u32, f32)],
        scratch: &mut GeneScratch,
    ) -> Vec<u32> {
        let mut pairs = Vec::with_capacity(nonzero_pairs.len());
        for &(pair, _) in nonzero_pairs {
            let own_and_matching = std::iter::once(pair)
                .chain(self.pairs_matching_pair[pair as usize].iter().copied());
            for p in own_and_matching {
                if !scratch.pair_has_signal[p as usize] {
                    scratch.pair_has_signal[p as usize] = true;
                    pairs.push(p);
                }
            }
        }
        for &p in &pairs {
            scratch.pair_has_signal[p as usize] = false;
        }
        pairs
    }
}

fn clear_activity_of_gene(nonzero_pairs: &[(u32, f32)], scratch: &mut GeneScratch) {
    for &(pair, _) in nonzero_pairs {
        scratch.activity_of_pair[pair as usize] = 0.0;
    }
}

/// `--device cpu`: each gene a rayon task, its full fit then its refits
/// without each section, started from it.
pub(super) fn fit_genes_on_cpu_threads(
    nonzero_pairs_of_gene: &[Vec<(u32, f32)>],
    inputs: &ActivityInputs,
    anchor_pairs: &[u32],
    states: &PairStates,
    settings: &ContrastFitSettings,
) -> Vec<FittedGene> {
    nonzero_pairs_of_gene
        .par_iter()
        .progress_count(nonzero_pairs_of_gene.len() as u64)
        .map_init(
            || inputs.new_scratch(),
            |scratch, nonzero_pairs| {
                inputs.write_activity_of_gene(nonzero_pairs, scratch);
                let sets =
                    contrast_sets_of_gene(&scratch.activity_of_pair, anchor_pairs, inputs.matched);
                clear_activity_of_gene(nonzero_pairs, scratch);
                let (full_fit, refits) = section_jackknife::fit_with_section_jackknife(
                    &sets,
                    states,
                    &inputs.sections.section_index_of_pair,
                    inputs.sections.section_names.len(),
                    settings,
                );
                let fits = || std::iter::once(&full_fit).chain(&refits);
                let iterations = IterationCounts::of(fits().map(|fit| fit.iterations));
                let fits_at_iteration_cap = fits().filter(|fit| fit.reached_iteration_cap).count();
                FittedGene {
                    deviation: full_fit.deviation,
                    deviation_without_section: refits
                        .into_iter()
                        .map(|fit| fit.deviation)
                        .collect(),
                    fits_at_iteration_cap,
                    iterations,
                }
            },
        )
        .collect()
}

/// The iterations every fit of `genes` ran.
pub(super) fn iterations_of(genes: &[FittedGene]) -> IterationCounts {
    genes.iter().fold(IterationCounts::default(), |all, gene| {
        all.with(&gene.iterations)
    })
}

/// Genes whose rows are read on CPU threads together, before they join a
/// block.
const GENES_READ_TOGETHER: usize = 256;

/// Genes in a block at most, whatever the memory allows: it bounds the
/// block's per-item tensors and host arrays, and a run on a large GPU still
/// logs a line every few seconds to a minute.
const MAX_GENES_PER_BLOCK: usize = 1024;

/// The device memory a block of genes may take where the device reports
/// no free memory.
const BLOCK_BYTES_WITHOUT_MEMORY_QUERY: usize = 1 << 30;

/// `--device cuda`: genes read on CPU threads (their sets with counts and
/// each fit's step), gathered into blocks of as many as fit
/// `memory_fraction` of the device's free memory, [`MAX_GENES_PER_BLOCK`]
/// at most, each block fitted on the device. A line per block says how far
/// the run is.
pub(super) fn fit_genes_on_device(
    nonzero_pairs_of_gene: &[Vec<(u32, f32)>],
    inputs: &ActivityInputs,
    sets: &SetsOnDevice,
    settings: &ContrastFitSettings,
    memory_fraction: f32,
) -> anyhow::Result<Vec<FittedGene>> {
    let budget = match legume_numeric::candle::device::gpu_mem_info(sets.device()) {
        Some((free, _total)) => {
            (f64::from(memory_fraction.clamp(0.05, 0.95)) * free as f64) as usize
        }
        None => BLOCK_BYTES_WITHOUT_MEMORY_QUERY,
    };
    let genes = nonzero_pairs_of_gene.len();
    let started = std::time::Instant::now();
    let mut fitted = Vec::with_capacity(genes);
    let mut block: Vec<GeneRows> = Vec::new();
    let mut block_bytes = 0;
    let fit_block = |block: Vec<GeneRows>, fitted: &mut Vec<FittedGene>| {
        let block_started = std::time::Instant::now();
        let rows: usize = block.iter().map(GeneRows::number_of_rows).sum();
        let genes_fitted = fit_block_of_genes(sets, &block, settings)?;
        let block_iterations = iterations_of(&genes_fitted);
        fitted.extend(genes_fitted);
        info!(
            "{}/{genes} genes fitted: a block of {} genes on {rows} sets in {:.1} s \
             ({:.0} iterations per fit, at most {}); {:.0} s so far",
            fitted.len(),
            block.len(),
            block_started.elapsed().as_secs_f64(),
            block_iterations.mean(),
            block_iterations.largest,
            started.elapsed().as_secs_f64()
        );
        anyhow::Ok(())
    };
    // one scratch over all pairs per thread, for the whole run
    let scratch_of_thread: Vec<std::sync::Mutex<GeneScratch>> = (0..rayon::current_num_threads())
        .map(|_| std::sync::Mutex::new(inputs.new_scratch()))
        .collect();
    for read_together in nonzero_pairs_of_gene.chunks(GENES_READ_TOGETHER) {
        let rows: Vec<GeneRows> = read_together
            .par_iter()
            .map(|nonzero_pairs| {
                let scratch = &mut scratch_of_thread[rayon::current_thread_index().unwrap_or(0)]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inputs.write_activity_of_gene(nonzero_pairs, scratch);
                let rows = sets.rows_of_gene(&scratch.activity_of_pair);
                clear_activity_of_gene(nonzero_pairs, scratch);
                rows
            })
            .collect();
        for gene in rows {
            let bytes = sets.bytes_of_gene(&gene);
            if !block.is_empty()
                && (block_bytes + bytes > budget || block.len() == MAX_GENES_PER_BLOCK)
            {
                fit_block(std::mem::take(&mut block), &mut fitted)?;
                block_bytes = 0;
            }
            block_bytes += bytes;
            block.push(gene);
        }
    }
    if !block.is_empty() {
        fit_block(block, &mut fitted)?;
    }
    Ok(fitted)
}
