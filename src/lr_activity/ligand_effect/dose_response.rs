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

use super::output::Estimator;
use super::propensity_curves::{
    band_of, choose_bandwidth, fit_and_band, fit_and_draws, percentile_band, tile_draws, Bins,
    Tiles,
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
/// `model` is the outcome model at any positive dose.
pub struct DoseInputs<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub mu_own: &'a [f64],
    pub mu_zero: &'a [f64],
    pub model: OutcomeTerms<'a>,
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
    /// What the curve, its bins and no dose estimate: doubly robust, the
    /// outcome model alone, or the dose density's weights alone.
    pub estimator: Estimator,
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
            estimator: Estimator::Dr,
        }
    }
}

/// One dose bin: its receivers' mean dose, the estimate there (their
/// pseudo-outcomes' mean, their weighted mean, or the outcome model at
/// that dose averaged over all receivers) and its standard error over
/// tiles (the bootstrap draws' sd), and how many.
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

/// The sd of a bootstrap's draws, those with a value (a draw that leaves
/// out every tile of a bin has no mean); NaN with fewer than two.
fn draws_sd(drawn: Vec<f64>) -> f64 {
    let means: Vec<f64> = drawn.into_iter().filter(|m| m.is_finite()).collect();
    if means.len() < 2 {
        return f64::NAN;
    }
    let m = means.len() as f64;
    let centre = means.iter().sum::<f64>() / m;
    (means.iter().map(|x| (x - centre).powi(2)).sum::<f64>() / (m - 1.0)).sqrt()
}

/// The outcome model at a positive dose `a`, linear in its basis: receiver
/// `i`'s is `mu_zero[i] + basis(a) · coef[fold[i]]`.
pub struct OutcomeTerms<'a> {
    pub fold: &'a [usize],
    pub coef: &'a [Vec<f64>],
    pub basis: &'a (dyn Fn(f64) -> Vec<f64> + Sync),
}

fn dot(b: &[f64], c: &[f64]) -> f64 {
    b.iter().zip(c).map(|(u, v)| u * v).sum()
}

pub fn dose_response(inp: &DoseInputs<'_>, opts: &DoseOpts) -> anyhow::Result<DoseResponse> {
    let n_all = inp.x.len();
    anyhow::ensure!(
        [
            inp.y.len(),
            inp.mu_own.len(),
            inp.mu_zero.len(),
            inp.model.fold.len(),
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
    // the outcome model's terms summed per tile (none, its coefficients,
    // the receivers), once: at any dose a tile's sum is then one product
    let k = inp.model.coef.iter().map(Vec::len).max().unwrap_or(0);
    let mut tile_terms = vec![(0.0, vec![0.0; k], 0.0); tiles.count()];
    for &i in &rows {
        let (base, coef, n) = &mut tile_terms[tile_of(i)];
        *base += inp.mu_zero[i];
        for (a, c) in coef.iter_mut().zip(&inp.model.coef[inp.model.fold[i]]) {
            *a += c;
        }
        *n += 1.0;
    }
    let (all_base, all_coef) =
        tile_terms
            .iter()
            .fold((0.0, vec![0.0; k]), |(b, mut c), (tb, tc, _)| {
                c.iter_mut().zip(tc).for_each(|(a, v)| *a += v);
                (b + tb, c)
            });
    let n_rows = rows.len() as f64;
    // the model at a positive dose averaged over the receivers
    let mean_mu = |a: f64| (all_base + dot(&(inp.model.basis)(a), &all_coef)) / n_rows;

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
    // each dosed receiver's weight, the dose density's marginal over its own
    let w: Vec<f64> = dosed
        .iter()
        .map(|&i| {
            let x = inp.x[i];
            let own = p(i) * phi(x, inp.dose_mean[i], inp.dose_sd[i]);
            let w = interpolate(&marginal_at, &marginal, x) / own.max(f64::MIN_POSITIVE);
            if w > cap {
                capped += 1;
            }
            w.min(cap)
        })
        .collect();
    // the doubly robust pseudo-outcomes: its curve, and every estimate's
    // bandwidth, so the unadjusted curve is the same whichever is drawn
    let xi: Vec<f64> = dosed
        .iter()
        .zip(&w)
        .map(|(&i, &w)| (inp.y[i] - inp.mu_own[i]) * w + mean_mu(inp.x[i]))
        .collect();
    // weighted alone, the weighted mean (Hájek): `y w` over `w`, each
    // summed or smoothed alike
    let yw: Vec<f64> = dosed.iter().zip(&w).map(|(&i, &w)| inp.y[i] * w).collect();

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
    // the mean of `v` over receivers (tiles `t`), or the ratio of `v`'s
    // mean to `d`'s, and the same in each draw
    let estimate = |v: &[f64], d: Option<&[f64]>, t: &[usize]| -> (f64, Vec<f64>) {
        let (sv, sd) = (tile_sums(v, t), d.map(|d| tile_sums(d, t)));
        let at = |w: Option<&[f64]>| match &sd {
            Some(sd) => draw_mean(&sv, w) / draw_mean(sd, w),
            None => draw_mean(&sv, w),
        };
        (at(None), draws.iter().map(|w| at(Some(w))).collect())
    };

    // the outcome model at dose `a` averaged over the receivers, and over
    // each draw's tiles
    let averaged = |a: f64| -> (f64, Vec<f64>) {
        let b = (inp.model.basis)(a);
        let s: Vec<(f64, f64)> = tile_terms
            .iter()
            .map(|(base, coef, n)| (base + dot(&b, coef), *n))
            .collect();
        let drawn = draws.iter().map(|w| draw_mean(&s, Some(w))).collect();
        (draw_mean(&s, None), drawn)
    };
    let t_rows: Vec<usize> = rows.iter().map(|&i| tile_of(i)).collect();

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
    let smoothed = |v: &[f64]| {
        fit_and_draws(
            &[bins.cells(&x_dosed, v, &t_dosed)],
            &bins.mid,
            &at,
            bandwidth,
            &draws,
            tiles.count(),
        )
    };
    // the curve and its curve in each draw
    let (fit, boot): (Vec<f64>, Vec<Vec<f64>>) = match opts.estimator {
        Estimator::Dr => fit_and_draws(
            std::slice::from_ref(&cells),
            &bins.mid,
            &at,
            bandwidth,
            &draws,
            tiles.count(),
        ),
        Estimator::Outcome => {
            let (fit, by_dose): (Vec<f64>, Vec<Vec<f64>>) =
                at.par_iter().map(|&a| averaged(a)).unzip();
            let boot = (0..draws.len())
                .map(|d| by_dose.iter().map(|v| v[d]).collect())
                .collect();
            (fit, boot)
        }
        Estimator::Ipw => {
            let ((num, num_boot), (den, den_boot)) = rayon::join(|| smoothed(&yw), || smoothed(&w));
            // a local linear fit's equivalent weights go negative near
            // the support's ends: where the weights' smooth falls below a
            // tenth of their mean, the ratio has no value
            let floor = w.iter().sum::<f64>() / w.len() as f64 / 10.0;
            let ratio = |a: &[f64], b: &[f64]| -> Vec<f64> {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| if *b > floor { a / b } else { f64::NAN })
                    .collect()
            };
            let boot = num_boot
                .iter()
                .zip(&den_boot)
                .map(|(a, b)| ratio(a, b))
                .collect();
            (ratio(&num, &den), boot)
        }
    };
    let (band_lo, band_hi) = band_of(&fit, &boot);
    let y_dosed: Vec<f64> = dosed.iter().map(|&i| inp.y[i]).collect();
    let (unadjusted, _, _) = fit_and_band(
        &[bins.cells(&x_dosed, &y_dosed, &t_dosed)],
        &bins.mid,
        &at,
        bandwidth,
        &[],
        tiles.count(),
    );

    // no dose: the undosed receivers' share weighted by their chance of
    // none, over the outcome model at none or in place of it
    let marg0 = rows.iter().map(|&i| 1.0 - p(i)).sum::<f64>() / rows.len() as f64;
    let none = |i: usize| if inp.x[i] > 0.0 { 0.0 } else { 1.0 };
    let w0: Vec<f64> = rows
        .iter()
        .map(|&i| none(i) * (marg0 / (1.0 - p(i))).min(cap) / marg0)
        .collect();
    let of_rows = |f: &dyn Fn(usize, f64) -> f64| -> Vec<f64> {
        rows.iter().zip(&w0).map(|(&i, &w)| f(i, w)).collect()
    };
    let (v, d) = match opts.estimator {
        Estimator::Dr => (
            of_rows(&|i, w| inp.mu_zero[i] + (inp.y[i] - inp.mu_zero[i]) * w),
            None,
        ),
        Estimator::Outcome => (of_rows(&|i, _| inp.mu_zero[i]), None),
        Estimator::Ipw => (of_rows(&|i, w| inp.y[i] * w), Some(&w0)),
    };
    let (y0, drawn) = estimate(&v, d.map(Vec::as_slice), &t_rows);
    let (l, h) = percentile_band(drawn);
    let zero = (y0, l, h);

    // dose bins of equal count, within the drawn range
    let mut order: Vec<usize> = (0..dosed.len())
        .filter(|&k| lo <= x_dosed[k] && x_dosed[k] <= hi)
        .collect();
    order.sort_by(|&a, &b| x_dosed[a].total_cmp(&x_dosed[b]));
    let n_bins = opts.bins.min(order.len());
    // each bin's mean dose and its estimate there: its receivers'
    // pseudo-outcomes' mean, their weighted mean, or the outcome model
    // averaged at that dose; its standard error the draws' sd
    let dose_bins = (0..n_bins)
        .map(|b| {
            let part = &order[b * order.len() / n_bins..(b + 1) * order.len() / n_bins];
            let x = part.iter().map(|&k| x_dosed[k]).sum::<f64>() / part.len() as f64;
            let pick = |v: &[f64]| part.iter().map(|&k| v[k]).collect::<Vec<f64>>();
            let t: Vec<usize> = part.iter().map(|&k| t_dosed[k]).collect();
            let (y, drawn) = match opts.estimator {
                Estimator::Dr => estimate(&pick(&xi), None, &t),
                Estimator::Ipw => estimate(&pick(&yw), Some(&pick(&w)), &t),
                Estimator::Outcome => averaged(x),
            };
            DoseBin {
                x,
                y,
                se: draws_sd(drawn),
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
        // the outcome model alone weighs no one
        capped: match opts.estimator {
            Estimator::Outcome => 0,
            Estimator::Dr | Estimator::Ipw => capped,
        },
        bandwidth,
    })
}
