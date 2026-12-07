//! A pair's response by dose group against the receivers' balancing score
//! (for two groups, the propensity of exposure): one smooth curve per
//! group, the group's potential outcome by local linear regression on the
//! score, with a pointwise 95% band from a bootstrap over tiles.
//!
//! Each receiver `i` in group `gᵢ` (0 the lowest dose) carries, for every
//! group `k`, the outcome model's prediction `m_k`, cross-fitted. Drawn by
//! [`PropensityCurveMode`], group `k`'s curve at score `x` is
//!
//! | mode | curve | smoothed over |
//! |---|---|---|
//! | `Aipw` | `E[m_k | x] + E[y − m_k | x, g = k]` | all; then group `k` |
//! | `Observed` | `E[y | x, g = k]` | group `k` |
//! | `Model` | `E[m_k | x]` | all |
//!
//! At a given balancing score the groups are balanced on the confounders,
//! so group `k`'s residuals there estimate what the outcome model misses of
//! its potential outcome: the `Aipw` curve is doubly robust given the
//! score, right when either the model or the score is. It is the AIPW
//! potential outcome `m_k + 1{g = k} (y − m_k) / p_k` smoothed on the score
//! with its inverse weight made a ratio: at a given score `p_k` is fixed,
//! so dividing by it adds only noise, which near a score of 0 or 1 swamps
//! the curve (lra's overlap-weighted estimate never divides by a
//! propensity either). A group's curve is drawn only where enough of its
//! own receivers lie near. The outcome model lra fits shifts the response
//! by one constant per competence class and receiver type, so its `Model`
//! curves are parallel whatever the effect does: they show the model, not
//! the effect.
//!
//! The smoother is local linear with a Gaussian kernel, on the receivers
//! binned finely along the score (each bin at its midpoint). The bandwidth
//! is given, or chosen by leave-one-tile-out cross-validation over a few
//! fractions of the score's range. The band resamples whole tiles with
//! replacement and smooths again; the AIPW terms are held fixed, so the
//! nuisance fits' own uncertainty is not carried into it. The band is
//! descriptive: when the dose groups' cutoffs were chosen on the same data
//! to separate the curves, it is not a test.

use rand::{RngExt as _, SeedableRng};
use rayon::prelude::*;

/// What each group's curve smooths: see the module's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropensityCurveMode {
    Aipw,
    Observed,
    Model,
}

/// Per receiver: its score, dose group, response, and per group `k` the
/// outcome model's prediction `m[k]`; its tile, the band's resampling unit.
pub struct PropensityCurveInputs<'a> {
    pub x: &'a [f64],
    pub group: &'a [u8],
    pub y: &'a [f64],
    pub m: &'a [&'a [f64]],
    pub cluster: &'a [u32],
}

#[derive(Clone, Debug)]
pub struct PropensityCurveOpts {
    /// Kernel SD on the score's scale; `None` chooses it by
    /// leave-one-tile-out cross-validation.
    pub bandwidth: Option<f64>,
    /// Points each curve is evaluated at.
    pub grid: usize,
    /// Bootstrap draws for the band.
    pub draws: usize,
    pub seed: u64,
    /// The score's quantiles each curve is drawn between.
    pub support: (f64, f64),
}

impl Default for PropensityCurveOpts {
    fn default() -> Self {
        Self {
            bandwidth: None,
            grid: 100,
            draws: 300,
            seed: 0,
            support: (0.025, 0.975),
        }
    }
}

/// One group's curve: the fit at each `x` and its pointwise 95% band; NaN
/// where too few receivers lie near.
#[derive(Clone, Debug)]
pub struct PropensityCurve {
    pub group: usize,
    pub x: Vec<f64>,
    pub fit: Vec<f64>,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    /// The receivers in the group.
    pub n: usize,
}

pub struct PropensityCurves {
    pub curves: Vec<PropensityCurve>,
    pub bandwidth: f64,
}

/// Bins along the score.
const BINS: usize = 256;
/// Bandwidths tried, as fractions of the score's range.
const CANDIDATES: [f64; 6] = [0.03, 0.05, 0.08, 0.12, 0.18, 0.3];
/// The kernel weight, in receivers, below which a point has no fit.
const MIN_WEIGHT: f64 = 5.0;

/// One group's receivers summed by tile and bin: `(tile, bin, n, Σv, Σv²)`,
/// sorted by tile.
pub(super) type Cells = Vec<(usize, usize, f64, f64, f64)>;

/// [`BINS`] equal bins from `lo` to `hi`, each smoothed at its midpoint.
pub(super) struct Bins {
    lo: f64,
    width: f64,
    pub mid: Vec<f64>,
}

impl Bins {
    pub fn new(lo: f64, hi: f64) -> Self {
        let width = (hi - lo) / BINS as f64;
        Self {
            lo,
            width,
            mid: (0..BINS).map(|b| lo + (b as f64 + 0.5) * width).collect(),
        }
    }

    pub fn of(&self, v: f64) -> usize {
        (((v - self.lo) / self.width).max(0.0) as usize).min(BINS - 1)
    }

    /// The values `v` at `x` summed by tile (`tile[i]` in `0..`) and bin.
    pub fn cells(&self, x: &[f64], v: &[f64], tile: &[usize]) -> Cells {
        let mut sums = std::collections::BTreeMap::<(usize, usize), (f64, f64, f64)>::new();
        for ((&xi, &vi), &t) in x.iter().zip(v).zip(tile) {
            let e = sums.entry((t, self.of(xi))).or_default();
            *e = (e.0 + 1.0, e.1 + vi, e.2 + vi * vi);
        }
        sums.into_iter()
            .map(|((t, b), (c, s, ss))| (t, b, c, s, ss))
            .collect()
    }
}

/// The tiles receivers lie in, numbered 0..C in the order of their ids,
/// for [`tile_draws`].
pub(super) struct Tiles(Vec<u32>);

impl Tiles {
    pub(super) fn new(ids: impl IntoIterator<Item = u32>) -> Self {
        let mut v: Vec<u32> = ids.into_iter().collect();
        v.sort_unstable();
        v.dedup();
        Self(v)
    }

    pub(super) fn count(&self) -> usize {
        self.0.len()
    }

    /// The number of tile `id`, one of those it was built from.
    pub(super) fn of(&self, id: u32) -> usize {
        self.0.binary_search(&id).expect("a read receiver's tile")
    }
}

/// `draws` bootstrap weightings of `n_tiles` tiles: each draws the tiles
/// with replacement, a tile's weight the times it was drawn.
pub(super) fn tile_draws(n_tiles: usize, draws: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    (0..draws)
        .map(|_| {
            let mut w = vec![0.0; n_tiles];
            for _ in 0..n_tiles {
                w[rng.random_range(0..n_tiles)] += 1.0;
            }
            w
        })
        .collect()
}

/// The sum of the `parts` smoothed at `at` with bandwidth `h`, and its
/// pointwise 95% band over the tile `draws`: NaN where too few lie near.
pub(super) fn fit_and_band(
    parts: &[Cells],
    mid: &[f64],
    at: &[f64],
    h: f64,
    draws: &[Vec<f64>],
    n_tiles: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (fit, boot) = fit_and_draws(parts, mid, at, h, draws, n_tiles);
    let (lo, hi) = band_of(&fit, &boot);
    (fit, lo, hi)
}

/// The curve of `parts` at `at`, and its curve in each of `draws`.
pub(super) fn fit_and_draws(
    parts: &[Cells],
    mid: &[f64],
    at: &[f64],
    h: f64,
    draws: &[Vec<f64>],
    n_tiles: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let kernel = kernel_matrix(at, mid, h);
    let curve = |w: &[f64]| -> Vec<f64> {
        parts
            .iter()
            .map(|part| smooth(&kernel, &totals(part, w), at, mid))
            .reduce(|a, b| a.iter().zip(&b).map(|(u, v)| u + v).collect())
            .expect("a part per curve")
    };
    let fit = curve(&vec![1.0; n_tiles]);
    let boot = draws.par_iter().map(|w| curve(w)).collect();
    (fit, boot)
}

/// A curve's 95% band at each point from its draws' curves; NaN where the
/// curve has no value.
pub(super) fn band_of(fit: &[f64], boot: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    (0..fit.len())
        .map(|j| {
            let v: Vec<f64> = boot.iter().map(|b| b[j]).collect();
            if !fit[j].is_finite() {
                return (f64::NAN, f64::NAN);
            }
            percentile_band(v)
        })
        .unzip()
}

/// The 2.5% and 97.5% points of the finite `v`; NaN with fewer than 10.
pub(super) fn percentile_band(v: Vec<f64>) -> (f64, f64) {
    let mut v: Vec<f64> = v.into_iter().filter(|v| v.is_finite()).collect();
    if v.len() < 10 {
        return (f64::NAN, f64::NAN);
    }
    v.sort_by(f64::total_cmp);
    let at = |f: f64| crate::util::common::quantile_sorted(&v, f).expect("ten or more");
    (at(0.025), at(0.975))
}

/// The curves of every group the inputs have.
pub fn propensity_curves(
    inp: &PropensityCurveInputs<'_>,
    mode: PropensityCurveMode,
    opts: &PropensityCurveOpts,
) -> anyhow::Result<PropensityCurves> {
    let n = inp.x.len();
    let k_groups = inp.m.len();
    anyhow::ensure!(
        k_groups >= 2,
        "{k_groups} dose groups: at least two are drawn"
    );
    anyhow::ensure!(
        [inp.group.len(), inp.y.len(), inp.cluster.len()]
            .into_iter()
            .chain(inp.m.iter().map(|v| v.len()))
            .all(|l| l == n),
        "the receivers' inputs differ in length"
    );
    let valid: Vec<bool> = (0..n)
        .map(|i| {
            let fitted = (0..k_groups).all(|k| inp.m[k][i].is_finite());
            inp.x[i].is_finite()
                && inp.y[i].is_finite()
                && (inp.group[i] as usize) < k_groups
                && (fitted || mode == PropensityCurveMode::Observed)
        })
        .collect();
    let xs: Vec<f64> = (0..n).filter(|&i| valid[i]).map(|i| inp.x[i]).collect();
    anyhow::ensure!(xs.len() >= 2, "too few receivers to draw");
    let (x_min, x_max) = xs
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    anyhow::ensure!(x_max > x_min, "every receiver has the same score");
    let bins = Bins::new(x_min, x_max);
    let mid = &bins.mid;

    let tiles = Tiles::new((0..n).filter(|&i| valid[i]).map(|i| inp.cluster[i]));

    // each curve is a sum of parts, each smoothed over its own receivers:
    // the model part over all, the residual or response over the group's
    let in_group = |k: usize, i: usize| inp.group[i] as usize == k;
    let all_part = |k: usize, i: usize| Some(inp.m[k][i]);
    let residual = |k: usize, i: usize| in_group(k, i).then(|| inp.y[i] - inp.m[k][i]);
    let response = |k: usize, i: usize| in_group(k, i).then_some(inp.y[i]);
    type Part<'f> = &'f dyn Fn(usize, usize) -> Option<f64>;
    let parts: Vec<Part<'_>> = match mode {
        PropensityCurveMode::Aipw => vec![&all_part, &residual],
        PropensityCurveMode::Model => vec![&all_part],
        PropensityCurveMode::Observed => vec![&response],
    };
    let cells_of = |k: usize, part: Part<'_>| -> Cells {
        let (mut x, mut v, mut t) = (Vec::new(), Vec::new(), Vec::new());
        for i in (0..n).filter(|&i| valid[i]) {
            if let Some(value) = part(k, i) {
                x.push(inp.x[i]);
                v.push(value);
                t.push(tiles.of(inp.cluster[i]));
            }
        }
        bins.cells(&x, &v, &t)
    };
    let mut cells: Vec<Vec<Cells>> = Vec::with_capacity(k_groups);
    let mut supports = Vec::with_capacity(k_groups);
    let mut counts = Vec::with_capacity(k_groups);
    for k in 0..k_groups {
        // the curve is drawn between the quantiles of the group's own scores
        let mut xk: Vec<f64> = (0..n)
            .filter(|&i| valid[i] && in_group(k, i))
            .map(|i| inp.x[i])
            .collect();
        anyhow::ensure!(
            xk.len() >= 2,
            "dose group {k} has too few receivers to draw"
        );
        xk.sort_by(f64::total_cmp);
        let q = |f: f64| crate::util::common::quantile_sorted(&xk, f).expect("two or more");
        supports.push((q(opts.support.0), q(opts.support.1)));
        counts.push(xk.len());
        cells.push(parts.iter().map(|&part| cells_of(k, part)).collect());
    }

    let bandwidth = match opts.bandwidth {
        Some(h) => {
            anyhow::ensure!(
                h > 0.0 && h.is_finite(),
                "bandwidth {h}: give a positive number"
            );
            h
        }
        // chosen on the noisiest part, the group's own
        None => {
            let own: Vec<Cells> = cells
                .iter_mut()
                .map(|c| c.pop().expect("a part per curve"))
                .collect();
            let h = choose_bandwidth(&own, mid, tiles.count(), x_max - x_min, &CANDIDATES);
            for (c, o) in cells.iter_mut().zip(own) {
                c.push(o);
            }
            h
        }
    };

    let draws = tile_draws(tiles.count(), opts.draws, opts.seed);

    let curves = (0..k_groups)
        .map(|k| {
            let (lo, hi) = supports[k];
            let g = opts.grid.max(2);
            let x: Vec<f64> = (0..g)
                .map(|j| lo + (hi - lo) * j as f64 / (g - 1) as f64)
                .collect();
            let (fit, band_lo, band_hi) =
                fit_and_band(&cells[k], mid, &x, bandwidth, &draws, tiles.count());
            PropensityCurve {
                group: k,
                x,
                fit,
                lo: band_lo,
                hi: band_hi,
                n: counts[k],
            }
        })
        .collect();
    Ok(PropensityCurves { curves, bandwidth })
}

/// Per bin, the receivers and their values summed over tiles weighted `w`.
fn totals(cells: &Cells, w: &[f64]) -> Vec<(f64, f64)> {
    let mut t = vec![(0.0, 0.0); BINS];
    for &(tile, b, c, s, _) in cells {
        let wt = w[tile];
        if wt != 0.0 {
            t[b].0 += wt * c;
            t[b].1 += wt * s;
        }
    }
    t
}

/// The Gaussian kernel of each point `at` against each bin `mid`.
fn kernel_matrix(at: &[f64], mid: &[f64], h: f64) -> Vec<Vec<f64>> {
    at.iter()
        .map(|&a| {
            mid.iter()
                .map(|&m| {
                    let d = (m - a) / h;
                    (-0.5 * d * d).exp()
                })
                .collect()
        })
        .collect()
}

/// The local linear fit at each point `at` from bin totals `(n, Σv)`.
fn smooth(kernel: &[Vec<f64>], t: &[(f64, f64)], at: &[f64], mid: &[f64]) -> Vec<f64> {
    kernel
        .iter()
        .zip(at)
        .map(|(row, &a)| local_linear(row, t, a, mid))
        .collect()
}

fn local_linear(row: &[f64], t: &[(f64, f64)], a: f64, mid: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut t0, mut t1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for ((&k, &(c, s)), &m) in row.iter().zip(t).zip(mid) {
        if c == 0.0 || k < 1e-12 {
            continue;
        }
        let d = m - a;
        let kc = k * c;
        s0 += kc;
        s1 += kc * d;
        s2 += kc * d * d;
        t0 += k * s;
        t1 += k * s * d;
    }
    let det = s0 * s2 - s1 * s1;
    if s0 < MIN_WEIGHT || det <= 1e-12 * s0 * s2.max(f64::MIN_POSITIVE) {
        return f64::NAN;
    }
    (s2 * t0 - s1 * t1) / det
}

/// The candidate bandwidth (each a fraction of `range`) whose
/// leave-one-tile-out squared error, summed over the groups, is least.
pub(super) fn choose_bandwidth(
    cells: &[Cells],
    mid: &[f64],
    n_tiles: usize,
    range: f64,
    fractions: &[f64],
) -> f64 {
    let ones = vec![1.0; n_tiles];
    let mut best = (f64::INFINITY, fractions[fractions.len() / 2] * range);
    for &frac in fractions {
        let h = frac * range;
        let kernel = kernel_matrix(mid, mid, h);
        let mut err = 0.0;
        for group in cells {
            let all = totals(group, &ones);
            // each tile's bins, then the fit without that tile at them
            let mut start = 0;
            while start < group.len() {
                let tile = group[start].0;
                let end = start + group[start..].iter().take_while(|c| c.0 == tile).count();
                let mut rest = all.clone();
                for &(_, b, c, s, _) in &group[start..end] {
                    rest[b].0 -= c;
                    rest[b].1 -= s;
                }
                // where the rest leaves too little near, its mean stands in,
                // so a narrow bandwidth is not scored on fewer points
                let (n_rest, s_rest) = rest.iter().fold((0.0, 0.0), |a, t| (a.0 + t.0, a.1 + t.1));
                let mean = if n_rest > 0.0 { s_rest / n_rest } else { 0.0 };
                for &(_, b, c, s, ss) in &group[start..end] {
                    let f = local_linear(&kernel[b], &rest, mid[b], mid);
                    let f = if f.is_finite() { f } else { mean };
                    err += ss - 2.0 * f * s + c * f * f;
                }
                start = end;
            }
        }
        if err < best.0 {
            best = (err, h);
        }
    }
    best.1
}

/// The `k − 1` cuts of `bins` (each `(n, Σr)`, in dose order) into `k`
/// contiguous groups that maximise the between-group sum of squares
/// `Σ_g (Σr)²_g / n_g`, every group holding at least `min_n`: each cut the
/// index of the first bin of the next group. Exact, by dynamic programming
/// over the bins; `None` when no cut leaves every group `min_n`.
pub fn best_cutoffs(bins: &[(f64, f64)], k: usize, min_n: f64) -> Option<Vec<usize>> {
    let b = bins.len();
    if k == 0 || k > b {
        return None;
    }
    // prefix sums: group [i, j) is (n[j] − n[i], s[j] − s[i])
    let mut n = vec![0.0; b + 1];
    let mut s = vec![0.0; b + 1];
    for (i, &(c, t)) in bins.iter().enumerate() {
        n[i + 1] = n[i] + c;
        s[i + 1] = s[i] + t;
    }
    let gain = |i: usize, j: usize| -> Option<f64> {
        let (c, t) = (n[j] - n[i], s[j] - s[i]);
        (c >= min_n && c > 0.0).then(|| t * t / c)
    };
    // best[g][j]: the best score of the first j bins in g groups; from[g][j]
    // where its last group starts
    let neg = f64::NEG_INFINITY;
    let mut best = vec![vec![neg; b + 1]; k + 1];
    let mut from = vec![vec![0usize; b + 1]; k + 1];
    best[0][0] = 0.0;
    for g in 1..=k {
        for j in g..=b {
            for i in (g - 1)..j {
                if best[g - 1][i] == neg {
                    continue;
                }
                if let Some(v) = gain(i, j) {
                    let total = best[g - 1][i] + v;
                    if total > best[g][j] {
                        best[g][j] = total;
                        from[g][j] = i;
                    }
                }
            }
        }
    }
    if best[k][b] == neg {
        return None;
    }
    let mut cuts = Vec::with_capacity(k - 1);
    let mut j = b;
    for g in (1..=k).rev() {
        let i = from[g][j];
        if g > 1 {
            cuts.push(i);
        }
        j = i;
    }
    cuts.reverse();
    Some(cuts)
}
