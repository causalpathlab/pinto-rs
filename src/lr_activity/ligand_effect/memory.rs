//! How many pairs run at once, from the memory each needs and what the machine
//! has, and runs them under that bound.

use super::tissue::Tissue;

use crate::util::memory::Budget;

/// The memory budget the pairs are sized by: the `set` bytes
/// ([`crate::util::memory::budget_var`], read once at the start of the run),
/// else half of what is available now, as each sizing finds it
/// ([`Budget::measured`]).
pub(super) fn pair_memory_budget(set: Option<usize>) -> usize {
    Budget::measured(set).bytes()
}

/// Propensities a pair (or benchmark scenario) fitting its own keeps: the
/// main one and each adjustment step's ([`super::fits::ThresholdFits`]),
/// each a receiver-length vector.
const PROPENSITIES_KEPT: usize = 1 + super::tissue::STEP_NAMES.len();

/// Propensities a ligand's share keeps ([`super::fits::LigandShare`]): one
/// at each threshold of the grid (τ = 0, the curve quantiles and the
/// headline) and each adjustment step's at the headline, each a
/// receiver-length vector.
const SHARED_BASES: usize = MAIN_PROPENSITIES + super::tissue::STEP_NAMES.len();

/// Of [`SHARED_BASES`], the main propensities: one at each threshold of the
/// grid, each with its infinitesimal jackknife once built.
const MAIN_PROPENSITIES: usize = 2 + super::options::CURVE_QUANTILES.len();

/// Memory held beside the data: `vectors` receiver-length vectors and `kept`
/// propensities, each one too.
fn held(vectors: usize, kept: usize, tissue: &Tissue) -> usize {
    tissue.n() * 8 * (vectors + kept)
}

/// Memory one live pair (or benchmark scenario) fitting its own
/// propensities holds ([`held`]).
pub(super) fn pair_memory(vectors: usize, tissue: &Tissue) -> usize {
    held(vectors, PROPENSITIES_KEPT, tissue)
}

/// Memory one live ligand holds: its live pair, its share's propensities
/// ([`held`]), and the infinitesimal jackknife each of its main ones builds
/// ([`influence_bytes`]), `own` its own columns.
pub(super) fn ligand_memory(vectors: usize, own: usize, tissue: &Tissue) -> usize {
    held(vectors, SHARED_BASES, tissue) + MAIN_PROPENSITIES * influence_bytes(own, tissue)
}

/// One propensity's infinitesimal jackknife
/// ([`super::propensity_influence::PropensityInfluence`]): per fold, the
/// solved tiles' scores, `(design columns + own) × tiles` doubles.
pub(super) fn influence_bytes(own: usize, tissue: &Tissue) -> usize {
    tissue.cf.k * (tissue.design.p() + own) * tissue.cf.n_clusters() * 8
}

/// The design's bytes that stay in a core's share of the cache: every pass
/// over a pair's rows streams the design (f32), and past this, pairs side by
/// side compete for memory.
const DESIGN_IN_CACHE: usize = 4 << 20;

/// Pairs (or benchmark scenarios) to run at once, each holding `per_pair`
/// bytes: what the memory budget allows, and on a tissue whose design
/// outgrows the cache a quarter of the threads, the rest serving each pair's
/// parallel steps ([`run_bounded`]). Passes slow each other down past that:
/// more of them at once take longer in all. `budget` is the bytes the budget
/// variable sets, if any ([`pair_memory_budget`]).
pub(super) fn pair_workers(per_pair: usize, tissue: &Tissue, budget: Option<usize>) -> usize {
    let design_bytes = tissue.n() * tissue.design.p() * std::mem::size_of::<f32>();
    workers_within(
        pair_memory_budget(budget),
        per_pair,
        rayon::current_num_threads(),
        design_bytes,
    )
}

/// [`pair_workers`] on a `budget` of bytes and `threads`, each pair holding
/// `per_pair` bytes and streaming a design of `design_bytes`: at least one.
pub(super) fn workers_within(
    budget: usize,
    per_pair: usize,
    threads: usize,
    design_bytes: usize,
) -> usize {
    let by_cache = if design_bytes < DESIGN_IN_CACHE {
        threads
    } else {
        (threads / 4).max(1)
    };
    (budget / per_pair.max(1)).min(by_cache).max(1)
}

/// `one` over every item, at most `workers` at a time, in item order. Each
/// worker takes the next item as soon as it is free, so one slow item holds
/// up only its own worker (no barrier between batches). The threads are
/// shared out: each worker's item runs its parallel steps on a rayon pool of
/// its own, so no item waits inside another item's work, which a shared pool
/// would have it steal and finish first.
pub(super) fn run_bounded<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    one: impl Fn(&T) -> Vec<R> + Sync,
) -> Vec<R> {
    let workers = workers.min(items.len());
    if workers <= 1 {
        return items.iter().flat_map(&one).collect();
    }
    let threads = (rayon::current_num_threads() / workers).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut done: Vec<(usize, Vec<R>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let work = || {
                        let mut out = Vec::new();
                        loop {
                            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(item) = items.get(k) else { break };
                            out.push((k, one(item)));
                        }
                        out
                    };
                    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                        Ok(pool) => pool.install(work),
                        Err(_) => work(),
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("pair worker panicked"))
            .collect()
    });
    done.sort_unstable_by_key(|(k, _)| *k);
    done.into_iter().flat_map(|(_, r)| r).collect()
}
