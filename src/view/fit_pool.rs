//! The pool the lra charts' refits run their parallel work on, apart from
//! the global one the screen's own drawing uses, so a panic in a fit is
//! told from any other by the thread it happens on
//! ([`crate::view::panics`]).

use std::sync::OnceLock;

/// The fit pool, once built.
static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

/// The fit pool, built on first use with as many threads as the global
/// pool. It is a second pool beside the global one, not a share of it: while
/// a chart fits, the process can run up to twice the global pool's threads
/// (the screen's drawing on the global pool, the fit on this one).
pub fn fit_pool() -> &'static rayon::ThreadPool {
    POOL.get_or_init(|| fit_pool_of(rayon::current_num_threads()))
}

/// A pool of `threads` built as the fit pool is, its threads named.
pub fn fit_pool_of(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .thread_name(|i| format!("pinto-fit-{i}"))
        .build()
        .expect("the fit pool's threads")
}

/// `f` with its parallel work on the fit pool.
pub fn on_fit_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    fit_pool().install(f)
}

/// Whether the current thread is one of the fit pool's; asking never
/// builds the pool, so a panic hook may ask.
pub fn on_fit_pool_thread() -> bool {
    POOL.get()
        .is_some_and(|pool| pool.current_thread_index().is_some())
}

#[cfg(test)]
mod tests {
    use super::{on_fit_pool, on_fit_pool_thread};
    use rayon::prelude::*;

    #[test]
    fn a_fits_parallel_work_runs_on_the_fit_pool_and_nothing_else_does() {
        let fit = on_fit_pool(|| (0..64).into_par_iter().all(|_| on_fit_pool_thread()));
        assert!(fit, "a fit's parallel work ran off the fit pool");
        let other = (0..64).into_par_iter().any(|_| on_fit_pool_thread());
        assert!(!other, "the global pool's work ran on a fit pool thread");
        assert!(!on_fit_pool_thread());
    }
}
