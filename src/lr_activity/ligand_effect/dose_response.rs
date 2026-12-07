//! A pair's response by dose, doubly robust: the mean response had every
//! receiver been given dose `a`, as a smooth curve over the positive doses,
//! and its own point at no dose (Kennedy, Ma, McHugh & Small 2017, JRSSB
//! 79:1229).
//!
//! Each receiver `i` with confounders `Lᵢ` carries, cross-fitted: the
//! outcome model at its own dose `μ(Lᵢ, xᵢ)` and at none `μ(Lᵢ, 0)`; the
//! chance of any dose `p(Lᵢ)`; and among dosed receivers its dose's
//! density, Gaussian with mean `m(Lᵢ)` and sd `s(Lᵢ)` on the drawn scale,
//! so `π(x | L) = p(L) φ((x − m(L)) / s(L)) / s(L)`. With `ϖ(x)` the mean of
//! `π(x | Lⱼ)` over all receivers and `μ̄(x)` the mean of `μ(Lⱼ, x)`, a dosed
//! receiver's pseudo-outcome is
//!
//! ```text
//! ξᵢ = (yᵢ − μ(Lᵢ, xᵢ)) ϖ(xᵢ) / π(xᵢ | Lᵢ) + μ̄(xᵢ)
//! ```
//!
//! and its local linear regression on the dose estimates the curve, right
//! when either the outcome model or the dose density is. The weight
//! `ϖ / π` is capped ([`DoseOpts::weight_cap`]): a receiver whose dose its
//! confounders make unlikely would otherwise swamp the curve near it; the
//! receivers capped are counted. No dose is the AIPW mean
//! `μ̄(0) + mean(1{none} (y − μ(L, 0)) / (1 − p(L)))`, its weight capped
//! the same way.
//!
//! The curve is drawn between quantiles of the dosed receivers' doses, with
//! a bandwidth chosen by leave-one-tile-out cross-validation among
//! fractions of that range no narrower than [`FRACTIONS`]' first; the band,
//! the no-dose point's and the dose bins' come from one bootstrap over
//! tiles, the pseudo-outcomes held fixed (the nuisance fits' own
//! uncertainty is not carried into them). The unadjusted curve smooths the
//! dosed receivers' responses alone, at the same bandwidth.

use super::propensity_curves::{
    choose_bandwidth, fit_and_band, percentile_band, tile_draws, Bins, Tiles,
};
use rayon::prelude::*;

/// Bandwidths tried, as fractions of the drawn range: the narrowest is the
/// floor, so a community with few dosed receivers is not drawn wiggling.
const FRACTIONS: [f64; 5] = [0.08, 0.12, 0.18, 0.25, 0.35];
/// Points the dose density's marginal `ϖ` is computed at, then interpolated.
const MARGINAL_GRID: usize = 256;
/// Most doses kept to draw the marginal dose density.
const MARGINAL_TICKS: usize = 250;

/// How a dose is drawn on the x-axis, and smoothed along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoseScale {
    /// `log(1 + dose)`
    Log,
    /// `√dose`
    Sqrt,
    /// the dose itself
    Raw,
}

impl DoseScale {
    pub fn apply(self, dose: f64) -> f64 {
        match self {
            DoseScale::Log => dose.ln_1p(),
            DoseScale::Sqrt => dose.max(0.0).sqrt(),
            DoseScale::Raw => dose,
        }
    }

    /// The axis's label.
    pub fn label(self) -> &'static str {
        match self {
            DoseScale::Log => "dose, log(1 + contact exposure)",
            DoseScale::Sqrt => "dose, sqrt(contact exposure)",
            DoseScale::Raw => "dose, contact exposure",
        }
    }

    /// The axis's label where the full one does not fit.
    pub fn short_label(self) -> &'static str {
        match self {
            DoseScale::Log => "log(1 + dose)",
            DoseScale::Sqrt => "sqrt(dose)",
            DoseScale::Raw => "dose",
        }
    }
}

/// Per receiver, on the drawn scale: its dose `x` (0 for none), response,
/// the outcome model at its own dose and at none, its chance of any dose,
/// and its dose's density among dosed receivers (mean and sd); its tile.
/// `mean_mu(a)` is the outcome model at a positive dose `a` averaged over
/// all receivers.
pub struct DoseInputs<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub mu_own: &'a [f64],
    pub mu_zero: &'a [f64],
    pub mean_mu: &'a dyn Fn(f64) -> f64,
    pub p_dosed: &'a [f64],
    pub dose_mean: &'a [f64],
    pub dose_sd: &'a [f64],
    pub cluster: &'a [u32],
}

#[derive(Clone, Debug)]
pub struct DoseOpts {
    /// Kernel SD on the drawn scale; `None` chooses it.
    pub bandwidth: Option<f64>,
    pub grid: usize,
    pub draws: usize,
    pub seed: u64,
    /// The dosed receivers' dose quantiles the curve is drawn between.
    pub support: (f64, f64),
    /// Dose bins of equal count, their means drawn as points.
    pub bins: usize,
    pub weight_cap: f64,
    /// The fewest dosed receivers a curve is drawn for; never fewer than
    /// two, whatever is asked ([`DoseOpts::fewest_dosed`]).
    pub min_dosed: usize,
}

impl DoseOpts {
    /// The fewest dosed receivers a curve is drawn for: `min_dosed`, and
    /// at least two, so the doses have a range.
    pub fn fewest_dosed(&self) -> usize {
        self.min_dosed.max(2)
    }
}

/// Dose bins drawn by default.
pub const DOSE_BINS: usize = 20;

/// The fewest dosed receivers a curve is drawn for, by default.
pub const MIN_DOSED: usize = 200;

impl Default for DoseOpts {
    fn default() -> Self {
        Self {
            bandwidth: None,
            grid: 80,
            draws: 300,
            seed: 0,
            support: (0.025, 0.975),
            bins: DOSE_BINS,
            weight_cap: 20.0,
            min_dosed: MIN_DOSED,
        }
    }
}

/// One dose bin: its receivers' mean dose, their pseudo-outcomes' mean and
/// its standard error over tiles (the bootstrap draws' sd), and how many.
#[derive(Clone, Debug)]
pub struct DoseBin {
    pub x: f64,
    pub y: f64,
    pub se: f64,
    pub n: usize,
}

#[derive(Clone, Debug)]
pub struct DoseResponse {
    pub x: Vec<f64>,
    pub fit: Vec<f64>,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub unadjusted: Vec<f64>,
    /// No dose: the mean and its 95% band.
    pub zero: (f64, f64, f64),
    pub bins: Vec<DoseBin>,
    /// The dosed receivers' doses, a thinned sample that draws their marginal density.
    pub doses: Vec<f64>,
    /// The receivers read, those dosed, and those whose weight was capped.
    pub n: usize,
    pub n_dosed: usize,
    pub capped: usize,
    pub bandwidth: f64,
}

fn phi(x: f64, mean: f64, sd: f64) -> f64 {
    let z = (x - mean) / sd;
    (-0.5 * z * z).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt())
}

/// The value at `a` of `f` given at increasing `grid` points, linearly
/// interpolated and held flat beyond.
fn interpolate(grid: &[f64], f: &[f64], a: f64) -> f64 {
    let j = grid.partition_point(|&g| g < a);
    if j == 0 {
        return f[0];
    }
    if j == grid.len() {
        return f[f.len() - 1];
    }
    let t = (a - grid[j - 1]) / (grid[j] - grid[j - 1]);
    f[j - 1] + t * (f[j] - f[j - 1])
}

pub fn dose_response(inp: &DoseInputs<'_>, opts: &DoseOpts) -> anyhow::Result<DoseResponse> {
    let n_all = inp.x.len();
    anyhow::ensure!(
        [
            inp.y.len(),
            inp.mu_own.len(),
            inp.mu_zero.len(),
            inp.p_dosed.len(),
            inp.dose_mean.len(),
            inp.dose_sd.len(),
            inp.cluster.len()
        ]
        .iter()
        .all(|&l| l == n_all),
        "the receivers' inputs differ in length"
    );
    let rows: Vec<usize> = (0..n_all)
        .filter(|&i| {
            [
                inp.x[i],
                inp.y[i],
                inp.mu_own[i],
                inp.mu_zero[i],
                inp.p_dosed[i],
                inp.dose_mean[i],
            ]
            .iter()
            .all(|v| v.is_finite())
                && inp.dose_sd[i] > 0.0
                && inp.x[i] >= 0.0
        })
        .collect();
    let dosed: Vec<usize> = rows.iter().copied().filter(|&i| inp.x[i] > 0.0).collect();
    anyhow::ensure!(
        dosed.len() >= opts.fewest_dosed(),
        "{} dosed receivers, fewer than the {} a curve needs",
        dosed.len(),
        opts.fewest_dosed()
    );
    let cap = opts.weight_cap;
    let p = |i: usize| inp.p_dosed[i].clamp(1e-3, 1.0 - 1e-3);

    let tiles = Tiles::new(rows.iter().map(|&i| inp.cluster[i]));
    let tile_of = |i: usize| tiles.of(inp.cluster[i]);
    let draws = tile_draws(tiles.count(), opts.draws, opts.seed);

    // the dose density's marginal over all receivers, on a grid
    let mut xs: Vec<f64> = dosed.iter().map(|&i| inp.x[i]).collect();
    xs.sort_by(f64::total_cmp);
    let (x_min, x_max) = (xs[0], xs[xs.len() - 1]);
    anyhow::ensure!(x_max > x_min, "every dosed receiver has the same dose");
    let marginal_at: Vec<f64> = (0..MARGINAL_GRID)
        .map(|g| x_min + (x_max - x_min) * g as f64 / (MARGINAL_GRID - 1) as f64)
        .collect();
    let marginal: Vec<f64> = marginal_at
        .par_iter()
        .map(|&a| {
            rows.iter()
                .map(|&i| p(i) * phi(a, inp.dose_mean[i], inp.dose_sd[i]))
                .sum::<f64>()
                / rows.len() as f64
        })
        .collect();

    let mut capped = 0;
    let xi: Vec<f64> = dosed
        .iter()
        .map(|&i| {
            let x = inp.x[i];
            let own = p(i) * phi(x, inp.dose_mean[i], inp.dose_sd[i]);
            let mut w = interpolate(&marginal_at, &marginal, x) / own.max(f64::MIN_POSITIVE);
            if w > cap {
                w = cap;
                capped += 1;
            }
            (inp.y[i] - inp.mu_own[i]) * w + (inp.mean_mu)(x)
        })
        .collect();

    // the curve
    let q = |f: f64| crate::util::common::quantile_sorted(&xs, f).expect("two or more dosed");
    let (lo, hi) = (q(opts.support.0), q(opts.support.1));
    let g = opts.grid.max(2);
    let at: Vec<f64> = (0..g)
        .map(|j| lo + (hi - lo) * j as f64 / (g - 1) as f64)
        .collect();
    let bins = Bins::new(x_min, x_max);
    let x_dosed: Vec<f64> = dosed.iter().map(|&i| inp.x[i]).collect();
    let t_dosed: Vec<usize> = dosed.iter().map(|&i| tile_of(i)).collect();
    let cells = bins.cells(&x_dosed, &xi, &t_dosed);
    let bandwidth = match opts.bandwidth {
        Some(h) => {
            anyhow::ensure!(
                h > 0.0 && h.is_finite(),
                "bandwidth {h}: give a positive number"
            );
            h
        }
        None => choose_bandwidth(
            std::slice::from_ref(&cells),
            &bins.mid,
            tiles.count(),
            hi - lo,
            &FRACTIONS,
        ),
    };
    let (fit, band_lo, band_hi) = fit_and_band(
        std::slice::from_ref(&cells),
        &bins.mid,
        &at,
        bandwidth,
        &draws,
        tiles.count(),
    );
    let y_dosed: Vec<f64> = dosed.iter().map(|&i| inp.y[i]).collect();
    let (unadjusted, _, _) = fit_and_band(
        &[bins.cells(&x_dosed, &y_dosed, &t_dosed)],
        &bins.mid,
        &at,
        bandwidth,
        &[],
        tiles.count(),
    );

    // each tile's sum of `v` (tiles `t`) and its count, once: a draw's
    // mean is then a sum over tiles, not over receivers
    let tile_sums = |v: &[f64], t: &[usize]| {
        let mut s = vec![(0.0, 0.0); tiles.count()];
        for (&v, &t) in v.iter().zip(t) {
            s[t].0 += v;
            s[t].1 += 1.0;
        }
        s
    };
    // the mean over tiles weighted `w`, or unweighted
    let draw_mean = |s: &[(f64, f64)], w: Option<&[f64]>| {
        let (a, b) = s
            .iter()
            .enumerate()
            .fold((0.0, 0.0), |(a, b), (k, &(v, c))| {
                let wk = w.map_or(1.0, |w| w[k]);
                (a + wk * v, b + wk * c)
            });
        a / b
    };

    // no dose
    let marg0 = rows.iter().map(|&i| 1.0 - p(i)).sum::<f64>() / rows.len() as f64;
    let psi0: Vec<f64> = rows
        .iter()
        .map(|&i| {
            let none = if inp.x[i] > 0.0 { 0.0 } else { 1.0 };
            let w = (marg0 / (1.0 - p(i))).min(cap) / marg0;
            inp.mu_zero[i] + none * (inp.y[i] - inp.mu_zero[i]) * w
        })
        .collect();
    let t_rows: Vec<usize> = rows.iter().map(|&i| tile_of(i)).collect();
    let zero = {
        let s = tile_sums(&psi0, &t_rows);
        let (l, h) = percentile_band(draws.iter().map(|w| draw_mean(&s, Some(w))).collect());
        (draw_mean(&s, None), l, h)
    };

    // dose bins of equal count, within the drawn range
    let mut order: Vec<usize> = (0..dosed.len())
        .filter(|&k| lo <= x_dosed[k] && x_dosed[k] <= hi)
        .collect();
    order.sort_by(|&a, &b| x_dosed[a].total_cmp(&x_dosed[b]));
    let n_bins = opts.bins.min(order.len());
    let dose_bins = (0..n_bins)
        .map(|b| {
            let part = &order[b * order.len() / n_bins..(b + 1) * order.len() / n_bins];
            let v: Vec<f64> = part.iter().map(|&k| xi[k]).collect();
            let t: Vec<usize> = part.iter().map(|&k| t_dosed[k]).collect();
            let s = tile_sums(&v, &t);
            // a draw that leaves out every tile of the bin has no mean
            let means: Vec<f64> = draws
                .iter()
                .map(|w| draw_mean(&s, Some(w)))
                .filter(|m| m.is_finite())
                .collect();
            let m = means.len() as f64;
            let centre = means.iter().sum::<f64>() / m;
            let var = if means.len() < 2 {
                f64::NAN
            } else {
                means.iter().map(|x| (x - centre).powi(2)).sum::<f64>() / (m - 1.0)
            };
            DoseBin {
                x: part.iter().map(|&k| x_dosed[k]).sum::<f64>() / part.len() as f64,
                y: draw_mean(&s, None),
                se: var.sqrt(),
                n: part.len(),
            }
        })
        .collect();

    Ok(DoseResponse {
        x: at,
        fit,
        lo: band_lo,
        hi: band_hi,
        unadjusted,
        zero,
        bins: dose_bins,
        doses: xs
            .iter()
            .step_by(xs.len().div_ceil(MARGINAL_TICKS).max(1))
            .copied()
            .collect(),
        n: rows.len(),
        n_dosed: dosed.len(),
        capped,
        bandwidth,
    })
}
