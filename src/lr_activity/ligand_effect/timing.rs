//! Wall time per stage summed over calls (and threads), and counts of fits and
//! skipped pairs, for the run log.

use std::sync::atomic::{AtomicU64, Ordering};

const STAGES: [&str; 11] = [
    "frame",
    "main fits",
    "no-spill fit",
    "step fits",
    "other thresholds",
    "band",
    "region jackknife (its refits also count as main fits)",
    "(in fits: outcome ridge",
    "propensity",
    "propensity's influence built",
    "its tile shifts read)",
];
pub const RIDGE: usize = 7;
pub const LOGISTIC: usize = 8;
pub const INFLUENCE: usize = 9;
pub const SHIFTS: usize = 10;
pub const FRAME: usize = 0;
pub const MAIN: usize = 1;
pub const NOSPILL: usize = 2;
pub const STEPS: usize = 3;
pub const THRESHOLDS: usize = 4;
pub const BAND: usize = 5;
pub const JACKKNIFE: usize = 6;

static NS: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];
static ALL_SKIPPED: AtomicU64 = AtomicU64::new(0);
static PROPENSITY_FITS: AtomicU64 = AtomicU64::new(0);
static BOUND_STEPS: AtomicU64 = AtomicU64::new(0);
static UNCONVERGED: AtomicU64 = AtomicU64::new(0);
static FIRST_USE: AtomicU64 = AtomicU64::new(0);

/// One ligand propensity a pair asked for that its ligand's pre-fit did not
/// cover ([`super::ligand_propensities`]), fitted on first use.
pub fn first_use() {
    FIRST_USE.fetch_add(1, Ordering::Relaxed);
}

/// One propensity fold fit that took `steps` bound steps; `converged` false
/// when it stopped at the step guard, not at convergence.
pub fn logistic(steps: usize, converged: bool) {
    PROPENSITY_FITS.fetch_add(1, Ordering::Relaxed);
    BOUND_STEPS.fetch_add(steps as u64, Ordering::Relaxed);
    if !converged {
        UNCONVERGED.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn time<T>(stage: usize, f: impl FnOnce() -> T) -> T {
    let t = std::time::Instant::now();
    let out = f();
    NS[stage].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

pub fn add(stage: usize, since: std::time::Instant) {
    NS[stage].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// One pair none of whose fits ran: every subset left an arm thin.
pub fn all_skipped() {
    ALL_SKIPPED.fetch_add(1, Ordering::Relaxed);
}

/// Thread-seconds per stage and the pairs
/// with every fit skipped.
pub fn summary() -> String {
    let stages: Vec<String> = STAGES
        .iter()
        .zip(&NS)
        .map(|(s, n)| format!("{s} {:.0}s", n.load(Ordering::Relaxed) as f64 * 1e-9))
        .collect();
    let fits = PROPENSITY_FITS.load(Ordering::Relaxed);
    format!(
        "{}; {} pairs with every fit skipped (thin \
         arms); {} propensity fold fits, {:.1} bound steps each, {} not converged; {} ligand propensities fitted on first use",
        stages.join(", "),
        ALL_SKIPPED.load(Ordering::Relaxed),
        fits,
        BOUND_STEPS.load(Ordering::Relaxed) as f64 / fits.max(1) as f64,
        UNCONVERGED.load(Ordering::Relaxed),
        FIRST_USE.load(Ordering::Relaxed)
    )
}
