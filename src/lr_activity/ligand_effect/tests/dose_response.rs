//! A pair's response by dose, doubly robust (Kennedy, Ma, McHugh & Small
//! 2017): on a tissue whose confounder raises both dose and response, the
//! curve recovers a planted nonlinear dose response where the unadjusted
//! one does not; it does so with either nuisance model wrong, the other
//! right; a null tissue draws flat; and no dose has its own point.

use super::super::dose_response::{
    dose_response, DoseInputs, DoseOpts, DoseResponse, OutcomeTerms,
};
use super::super::output::Estimator;
use rand::{RngExt as _, SeedableRng};
use rand_distr::{Distribution, Normal};

/// The planted response to a dose `x` (on the drawn scale).
fn bump(x: f64) -> f64 {
    0.06 * (1.6 * x).sin()
}

/// A tissue of `n` receivers in tiles of 25: a confounder `z` raises the
/// chance of a dose, its size and the response; the response is
/// `0.3 + 0.1 z + effect(x)` for a dose `x > 0`, `0.3 + 0.1 z` for none.
/// The nuisances are the true ones unless a test breaks them.
struct Tissue {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    p_dosed: Vec<f64>,
    dose_mean: Vec<f64>,
    dose_sd: Vec<f64>,
    cluster: Vec<u32>,
}

fn tissue(n: usize, effect: fn(f64) -> f64, seed: u64) -> Tissue {
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    let unit = Normal::new(0.0, 1.0).unwrap();
    let z: Vec<f64> = (0..n).map(|_| unit.sample(&mut rng)).collect();
    let p_dosed: Vec<f64> = z
        .iter()
        .map(|&z| 1.0 / (1.0 + (0.2 - 0.9 * z).exp()))
        .collect();
    let dose_mean: Vec<f64> = z.iter().map(|&z| 0.9 + 0.35 * z).collect();
    let dose_sd = vec![0.45; n];
    let x: Vec<f64> = (0..n)
        .map(|i| {
            if rng.random::<f64>() < p_dosed[i] {
                // a dose too small to tell from none is drawn again
                loop {
                    let v = dose_mean[i] + dose_sd[i] * unit.sample(&mut rng);
                    if v > 0.05 {
                        break v;
                    }
                }
            } else {
                0.0
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let e = if x[i] > 0.0 { effect(x[i]) } else { 0.0 };
            0.3 + 0.1 * z[i] + e + 0.08 * unit.sample(&mut rng)
        })
        .collect();
    Tissue {
        cluster: (0..n).map(|i| (i / 25) as u32).collect(),
        x,
        y,
        z,
        p_dosed,
        dose_mean,
        dose_sd,
    }
}

/// An outcome model: at each receiver's own dose, at none, and the
/// coefficient on the effect, its one basis term at any dose.
type Outcome = (Vec<f64>, Vec<f64>, f64);

/// The outcome model at each receiver's own dose and at none, and its
/// coefficient on the effect: right, `0.3 + 0.1 z + effect(x)`; or blind
/// to both confounder and dose, the mean response whatever they are, so
/// only the dose density can take the confounding out.
fn outcome(t: &Tissue, effect: fn(f64) -> f64, right: bool) -> Outcome {
    let n = t.x.len();
    if !right {
        let c = t.y.iter().sum::<f64>() / n as f64;
        return (vec![c; n], vec![c; n], 0.0);
    }
    let base: Vec<f64> = t.z.iter().map(|&z| 0.3 + 0.1 * z).collect();
    let own = (0..n)
        .map(|i| base[i] + if t.x[i] > 0.0 { effect(t.x[i]) } else { 0.0 })
        .collect();
    (own, base, 1.0)
}

fn draw(t: &Tissue, effect: fn(f64) -> f64, right: bool, opts: &DoseOpts) -> DoseResponse {
    let (mu_own, mu_zero, slope) = outcome(t, effect, right);
    let (fold, coef) = (vec![0; mu_zero.len()], [vec![slope]]);
    let basis = move |a: f64| vec![effect(a)];
    let inp = DoseInputs {
        x: &t.x,
        y: &t.y,
        mu_own: &mu_own,
        mu_zero: &mu_zero,
        model: OutcomeTerms {
            fold: &fold,
            coef: &coef,
            basis: &basis,
        },
        p_dosed: &t.p_dosed,
        dose_mean: &t.dose_mean,
        dose_sd: &t.dose_sd,
        cluster: &t.cluster,
    };
    dose_response(&inp, opts).unwrap()
}

fn opts() -> DoseOpts {
    DoseOpts {
        draws: 100,
        seed: 3,
        ..DoseOpts::default()
    }
}

/// The response by dose as `estimator` estimates it.
fn draw_by(t: &Tissue, right: bool, estimator: Estimator) -> DoseResponse {
    let o = DoseOpts {
        estimator,
        ..opts()
    };
    draw(t, bump, right, &o)
}

/// The curve's largest distance from `0.3 + effect` over its finite points.
fn worst(x: &[f64], fit: &[f64], effect: fn(f64) -> f64) -> f64 {
    x.iter()
        .zip(fit)
        .filter(|(_, f)| f.is_finite())
        .map(|(&x, &f)| (f - 0.3 - effect(x)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn the_curve_recovers_a_confounded_nonlinear_response() {
    let t = tissue(20000, bump, 1);
    let d = draw(&t, bump, true, &opts());
    let err = worst(&d.x, &d.fit, bump);
    // the mutation check: the same receivers unadjusted miss it
    let err_unadjusted = worst(&d.x, &d.unadjusted, bump);
    assert!(err < 0.015, "the curve strays {err} from the truth");
    assert!(
        err_unadjusted > 4.0 * err,
        "unadjusted strays {err_unadjusted}, the curve {err}: the confounding is not seen"
    );
    let covered = (0..d.x.len())
        .filter(|&j| d.lo[j] <= 0.3 + bump(d.x[j]) && 0.3 + bump(d.x[j]) <= d.hi[j])
        .count();
    assert!(
        covered as f64 >= 0.8 * d.x.len() as f64,
        "the band covers the truth at {covered} of {} points",
        d.x.len()
    );
}

#[test]
fn a_wrong_outcome_model_is_corrected_by_the_dose_density() {
    // an outcome model blind to confounder and dose: the weights alone take
    // the confounding out, most of it (weighting alone is noisy, and the
    // weight cap leans on the highest doses)
    let t = tissue(20000, bump, 2);
    let d = draw(&t, bump, false, &opts());
    let err = worst(&d.x, &d.fit, bump);
    let err_unadjusted = worst(&d.x, &d.unadjusted, bump);
    assert!(
        err < err_unadjusted / 3.0,
        "the curve strays {err}, unadjusted {err_unadjusted}: the weights take out too little"
    );
}

#[test]
fn a_wrong_dose_density_is_corrected_by_the_outcome_model() {
    let mut t = tissue(20000, bump, 3);
    // a density blind to the confounder
    let mean = t.dose_mean.iter().sum::<f64>() / t.dose_mean.len() as f64;
    t.dose_mean = vec![mean; t.x.len()];
    t.dose_sd = vec![0.55; t.x.len()];
    let d = draw(&t, bump, true, &opts());
    let err = worst(&d.x, &d.fit, bump);
    assert!(err < 0.015, "the curve strays {err} from the truth");
}

#[test]
fn a_null_tissue_draws_flat() {
    let t = tissue(20000, |_| 0.0, 4);
    let d = draw(&t, |_| 0.0, true, &opts());
    let err = worst(&d.x, &d.fit, |_| 0.0);
    assert!(err < 0.01, "the null curve strays {err} from flat");
}

#[test]
fn no_dose_has_its_own_point() {
    // with the outcome model right, and with it blind (the chance of a
    // dose then takes the confounding out)
    let t = tissue(20000, bump, 5);
    for right in [true, false] {
        let (y, lo, hi) = draw(&t, bump, right, &opts()).zero;
        assert!(
            lo <= 0.3 && 0.3 <= hi,
            "no dose, model right {right}: {y} ({lo} to {hi}), truth 0.3"
        );
        assert!(hi - lo < 0.03, "no dose's band {lo} to {hi} is too wide");
    }
}

#[test]
fn too_few_dosed_receivers_draw_nothing_and_say_why() {
    let t = tissue(400, bump, 6);
    let (mu_own, mu_zero, slope) = outcome(&t, bump, true);
    let (fold, coef) = (vec![0; mu_zero.len()], [vec![slope]]);
    let basis = move |a: f64| vec![bump(a)];
    let inp = DoseInputs {
        x: &t.x,
        y: &t.y,
        mu_own: &mu_own,
        mu_zero: &mu_zero,
        model: OutcomeTerms {
            fold: &fold,
            coef: &coef,
            basis: &basis,
        },
        p_dosed: &t.p_dosed,
        dose_mean: &t.dose_mean,
        dose_sd: &t.dose_sd,
        cluster: &t.cluster,
    };
    let err = dose_response(&inp, &opts()).expect_err("too few to draw");
    assert!(
        err.to_string().contains("dosed"),
        "the reason names the dosed receivers: {err}"
    );
}

#[test]
fn the_dose_bins_lie_within_the_curve() {
    let t = tissue(20000, bump, 7);
    let d = draw(&t, bump, true, &opts());
    let (first, last) = (d.x[0], d.x[d.x.len() - 1]);
    assert_eq!(d.bins.len(), opts().bins);
    let mut n = 0;
    for b in &d.bins {
        assert!(
            first <= b.x && b.x <= last,
            "a bin at {} beyond {first} to {last}",
            b.x
        );
        assert!(b.se.is_finite() && b.se > 0.0);
        n += b.n;
    }
    assert!(n <= d.n_dosed && n as f64 > 0.9 * d.n_dosed as f64);
}

#[test]
fn the_same_seed_draws_the_same_band() {
    let t = tissue(5000, bump, 8);
    let a = draw(&t, bump, true, &opts());
    let b = draw(&t, bump, true, &opts());
    assert_eq!(a.lo, b.lo);
    assert_eq!(a.hi, b.hi);
}

#[test]
fn the_dose_density_fits_with_more_columns_than_its_spread_can_bear() {
    // 400 dosed of 600 receivers, a design of an intercept, the confounder
    // and 300 noise columns: each fold trains on fewer dosed rows than
    // columns, as a small link community's does. The ridge fits all the
    // same, and the spread it reports is the held-out one, near the
    // truth, not the training residuals' shrunk by the noise columns.
    use super::super::crossfit::{CrossFit, Design, DEFAULT_RIDGE};
    use super::super::overlap::dose_density;
    let n = 600;
    let p = 302;
    let mut rng = rand::rngs::SmallRng::seed_from_u64(9);
    let unit = Normal::new(0.0, 1.0).unwrap();
    let z: Vec<f64> = (0..n).map(|_| unit.sample(&mut rng)).collect();
    let x = nalgebra::DMatrix::<f32>::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        1 => z[i] as f32,
        _ => unit.sample(&mut rng) as f32,
    });
    let cf = CrossFit::new(
        (0..n).map(|i| (i % 5) as u8).collect(),
        5,
        (0..n).map(|i| (i / 20) as u32).collect(),
    );
    let design = Design::new(x, &cf);
    let dosed: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
    let dose: Vec<f64> = (0..n)
        .map(|i| {
            if dosed[i] {
                1.0 + 0.5 * z[i] + 0.4 * unit.sample(&mut rng)
            } else {
                0.0
            }
        })
        .collect();
    let (mean, sd) = dose_density(design.view(), &cf, &dosed, &dose, DEFAULT_RIDGE).unwrap();
    assert!(mean.iter().all(|v| v.is_finite()));
    let s = sd[0];
    assert!(sd.iter().all(|&v| v == s), "one spread for every row");
    assert!(
        (0.35..0.7).contains(&s),
        "the dose's spread is read as {s}, truth 0.4"
    );
}

#[test]
fn the_dose_density_on_lras_summaries_reads_the_spread_the_full_design_blurs() {
    // the same small community: the dose follows a confounder z, the design
    // holds z among 300 noise columns. lra's no-dose prediction and its
    // chance of a dose both carry z; a density on those summaries (and the
    // cell type) reads the dose's spread near the truth, tighter than the
    // full design's, whose noise columns blur the held-out means.
    use super::super::crossfit::{CrossFit, Design, DEFAULT_RIDGE};
    use super::super::overlap::{dose_density, summary_nuisances, Summaries};
    let n = 600;
    let p = 302;
    let mut rng = rand::rngs::SmallRng::seed_from_u64(9);
    let unit = Normal::new(0.0, 1.0).unwrap();
    let z: Vec<f64> = (0..n).map(|_| unit.sample(&mut rng)).collect();
    let x = nalgebra::DMatrix::<f32>::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        1 => z[i] as f32,
        _ => unit.sample(&mut rng) as f32,
    });
    let cf = CrossFit::new(
        (0..n).map(|i| (i % 5) as u8).collect(),
        5,
        (0..n).map(|i| (i / 20) as u32).collect(),
    );
    let design = Design::new(x, &cf);
    let dosed: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
    let dose: Vec<f64> = (0..n)
        .map(|i| {
            if dosed[i] {
                1.0 + 0.5 * z[i] + 0.4 * unit.sample(&mut rng)
            } else {
                0.0
            }
        })
        .collect();
    // lra's summaries, each a noisy reading of z
    let m0: Vec<f64> = z
        .iter()
        .map(|&z| 0.3 + 0.1 * z + 0.01 * unit.sample(&mut rng))
        .collect();
    let p_dosed: Vec<f64> = z
        .iter()
        .map(|&z| 1.0 / (1.0 + (-0.7 - 0.8 * z + 0.05 * unit.sample(&mut rng)).exp()))
        .collect();
    let cell_type: Vec<u32> = (0..n).map(|i| (i % 4) as u32).collect();
    let (_, full) = dose_density(design.view(), &cf, &dosed, &dose, DEFAULT_RIDGE).unwrap();
    let competent = vec![true; n];
    let summaries = Summaries {
        m0: &m0,
        p_dosed: &p_dosed,
        cell_type: Some(&cell_type),
        competent: &competent,
    };
    let (_, mean, sd) = summary_nuisances(&summaries, &cf, &dosed, &dose, DEFAULT_RIDGE).unwrap();
    assert!(mean.iter().all(|v| v.is_finite()));
    let s = sd[0];
    assert!(sd.iter().all(|&v| v == s), "one spread for every row");
    assert!(
        (0.36..0.46).contains(&s),
        "the dose's spread is read as {s}, truth 0.4"
    );
    assert!(
        s < full[0],
        "on the summaries {s}, on the full design {}",
        full[0]
    );
}

#[test]
fn a_dose_bins_error_bar_is_its_standard_error() {
    // over tissues drawn again, each bin's mean scatters as its reported
    // standard error says: their ratio near 1, not the 2 of a 95% interval
    let reps: Vec<DoseResponse> = (0..40)
        .map(|seed| draw(&tissue(4000, bump, 100 + seed), bump, true, &opts()))
        .collect();
    let bins = reps[0].bins.len();
    let m = reps.len() as f64;
    let mut ratios = Vec::with_capacity(bins);
    for b in 0..bins {
        let ys: Vec<f64> = reps.iter().map(|d| d.bins[b].y).collect();
        let centre = ys.iter().sum::<f64>() / m;
        let scatter = (ys.iter().map(|y| (y - centre).powi(2)).sum::<f64>() / (m - 1.0)).sqrt();
        let se = reps.iter().map(|d| d.bins[b].se).sum::<f64>() / m;
        ratios.push(se / scatter);
    }
    ratios.sort_by(f64::total_cmp);
    let median = ratios[bins / 2];
    assert!(
        (0.7..1.4).contains(&median),
        "a bin's se over its scatter across tissues: median {median}, all {ratios:?}"
    );
}

#[test]
fn the_chance_of_a_dose_is_refit_calibrated_in_its_scope() {
    // lra's chance of a dose, read in a link community, ranks receivers
    // right but runs low (its cube); a dosed receiver it calls nearly
    // impossible would weigh far beyond the cap. Refit on the summaries
    // within the scope, the chance matches how often receivers are dosed.
    use super::super::crossfit::{CrossFit, DEFAULT_RIDGE};
    use super::super::overlap::{summary_nuisances, Summaries};
    let n = 3000;
    let mut rng = rand::rngs::SmallRng::seed_from_u64(11);
    let unit = Normal::new(0.0, 1.0).unwrap();
    let z: Vec<f64> = (0..n).map(|_| unit.sample(&mut rng)).collect();
    let truth: Vec<f64> = z.iter().map(|&z| 1.0 / (1.0 + (-0.3 - z).exp())).collect();
    let dosed: Vec<bool> = truth.iter().map(|&p| rng.random::<f64>() < p).collect();
    let dose: Vec<f64> = (0..n)
        .map(|i| {
            if dosed[i] {
                1.0 + 0.3 * z[i] + 0.3 * unit.sample(&mut rng)
            } else {
                0.0
            }
        })
        .collect();
    let lra: Vec<f64> = truth.iter().map(|p| p.powi(3)).collect();
    let m0: Vec<f64> = z.iter().map(|&z| 0.3 + 0.1 * z).collect();
    let cf = CrossFit::new(
        (0..n).map(|i| (i % 5) as u8).collect(),
        5,
        (0..n).map(|i| (i / 25) as u32).collect(),
    );
    let competent = vec![true; n];
    let summaries = Summaries {
        m0: &m0,
        p_dosed: &lra,
        cell_type: None,
        competent: &competent,
    };
    let (p, _, _) = summary_nuisances(&summaries, &cf, &dosed, &dose, DEFAULT_RIDGE).unwrap();
    // calibration: in each tenth of the chance, its mean against the share dosed
    let miscalibration = |p: &[f64]| {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
        order
            .chunks(n / 10)
            .map(|c| {
                let m = c.len() as f64;
                let mean = c.iter().map(|&i| p[i]).sum::<f64>() / m;
                let share = c.iter().filter(|&&i| dosed[i]).count() as f64 / m;
                (mean - share).abs()
            })
            .fold(0.0, f64::max)
    };
    let (refit, given) = (miscalibration(&p), miscalibration(&lra));
    assert!(
        refit < 0.08,
        "refit off by {refit} in a tenth, lra's by {given}"
    );
}

#[test]
fn a_bin_held_by_one_tile_keeps_a_finite_standard_error() {
    // the middle tenth of the doses all in one tile: a bootstrap draw that
    // leaves that tile out has no mean for their bins, and a bin's error
    // comes from the draws that do
    let mut t = tissue(20000, bump, 12);
    let mut doses: Vec<f64> = t.x.iter().copied().filter(|&v| v > 0.0).collect();
    doses.sort_by(f64::total_cmp);
    let (from, to) = (doses[doses.len() / 2], doses[doses.len() * 6 / 10]);
    let lone = t.cluster.iter().max().unwrap() + 1;
    for i in 0..t.x.len() {
        if from <= t.x[i] && t.x[i] < to {
            t.cluster[i] = lone;
        }
    }
    let d = draw(&t, bump, true, &opts());
    for b in &d.bins {
        assert!(b.se.is_finite(), "a bin at {} has se {}", b.x, b.se);
    }
}

#[test]
fn no_dosed_receivers_draw_nothing_even_when_no_minimum_is_asked() {
    let mut t = tissue(2000, bump, 13);
    t.x = vec![0.0; t.x.len()];
    let (mu_own, mu_zero, slope) = outcome(&t, bump, true);
    let (fold, coef) = (vec![0; mu_zero.len()], [vec![slope]]);
    let basis = move |a: f64| vec![bump(a)];
    let inp = DoseInputs {
        x: &t.x,
        y: &t.y,
        mu_own: &mu_own,
        mu_zero: &mu_zero,
        model: OutcomeTerms {
            fold: &fold,
            coef: &coef,
            basis: &basis,
        },
        p_dosed: &t.p_dosed,
        dose_mean: &t.dose_mean,
        dose_sd: &t.dose_sd,
        cluster: &t.cluster,
    };
    let o = DoseOpts {
        min_dosed: 0,
        ..opts()
    };
    let err = dose_response(&inp, &o).expect_err("no dose to draw");
    assert!(err.to_string().contains("dosed"), "{err}");
}

#[test]
fn no_bins_are_drawn_when_none_are_asked_for() {
    let t = tissue(5000, bump, 14);
    let o = DoseOpts { bins: 0, ..opts() };
    assert!(draw(&t, bump, true, &o).bins.is_empty());
}

/// The outcome model alone: right, it recovers the response, its band
/// over the truth; blind to the confounder and the dose, nothing corrects
/// it (as the dose density corrects the doubly robust curve).
#[test]
fn the_outcome_model_alone_is_right_only_when_it_is() {
    let t = tissue(20000, bump, 6);
    let d = draw_by(&t, true, Estimator::Outcome);
    let err = worst(&d.x, &d.fit, bump);
    assert!(err < 0.005, "the outcome model's curve strays {err}");
    let covered = (0..d.x.len())
        .filter(|&j| d.lo[j] <= 0.3 + bump(d.x[j]) && 0.3 + bump(d.x[j]) <= d.hi[j])
        .count();
    assert!(
        covered as f64 >= 0.8 * d.x.len() as f64,
        "its band covers the truth at {covered} of {} points",
        d.x.len()
    );
    // a blind model's curve is its one value: the response it misses
    // stays missed
    let blind = draw_by(&t, false, Estimator::Outcome);
    let c = t.y.iter().sum::<f64>() / t.y.len() as f64;
    let off = blind.fit.iter().map(|f| (f - c).abs()).fold(0.0, f64::max);
    assert!(
        off < 1e-12,
        "a blind model's curve strays {off} from its {c}"
    );
    let err_blind = worst(&blind.x, &blind.fit, bump);
    assert!(
        err_blind > 0.04,
        "a blind outcome model strays only {err_blind}"
    );
}

/// Weighting alone: with the dose density right and its weights uncapped
/// (the cap trades the tail's bias for its variance) it takes out most of
/// the confounding whatever the outcome model; with a density blind to the
/// confounder every weight is one, and it is the unadjusted curve (up to
/// the marginal density's interpolation).
#[test]
fn weighting_alone_is_right_only_when_the_dose_density_is() {
    let t = tissue(20000, bump, 7);
    let uncapped = DoseOpts {
        estimator: Estimator::Ipw,
        weight_cap: 1e6,
        ..opts()
    };
    let d = draw(&t, bump, true, &uncapped);
    let err = worst(&d.x, &d.fit, bump);
    let err_unadjusted = worst(&d.x, &d.unadjusted, bump);
    assert!(
        err < err_unadjusted / 3.0,
        "weighting strays {err}, unadjusted {err_unadjusted}"
    );
    // no outcome model in it, at one bandwidth
    let held = DoseOpts {
        bandwidth: Some(0.3),
        ..uncapped
    };
    assert_eq!(
        draw(&t, bump, true, &held).fit,
        draw(&t, bump, false, &held).fit
    );
    let mut flat = tissue(20000, bump, 7);
    let n = flat.x.len();
    flat.p_dosed = vec![0.5; n];
    flat.dose_mean = vec![1.0; n];
    flat.dose_sd = vec![0.5; n];
    let d = draw_by(&flat, true, Estimator::Ipw);
    let off = d
        .fit
        .iter()
        .zip(&d.unadjusted)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    // one, up to the marginal density's interpolation on its grid
    assert!(
        off < 1e-3,
        "unit weights stray {off} from the unadjusted curve"
    );
}

/// Each estimate's no-dose point: the outcome model's mean at no dose, and
/// the undosed receivers weighted by their chance of none; both cover the
/// truth with their nuisance right.
#[test]
fn each_estimate_has_its_own_no_dose_point() {
    let t = tissue(20000, bump, 8);
    for estimator in [Estimator::Outcome, Estimator::Ipw] {
        let (y, lo, hi) = draw_by(&t, true, estimator).zero;
        assert!(
            lo <= 0.3 && 0.3 <= hi,
            "{estimator:?} no dose: {y} ({lo} to {hi}), truth 0.3"
        );
    }
    // a blind outcome model's no dose is its one value
    let c = t.y.iter().sum::<f64>() / t.y.len() as f64;
    let (y, _, _) = draw_by(&t, false, Estimator::Outcome).zero;
    assert!((y - c).abs() < 1e-12, "{y} is not the model's {c}");
}

/// Weighting alone is the weighted mean (Hájek), so a response raised by
/// one raises the curve, its bins and no dose by exactly one, even with a
/// dose density whose weights do not average one at each dose.
#[test]
fn weighting_alone_moves_with_the_response() {
    let mut t = tissue(20000, bump, 9);
    for m in &mut t.dose_mean {
        *m += 0.3;
    }
    // the bandwidth held: the doubly robust pseudo-outcomes that choose it
    // move by the weight, not by one
    let o = DoseOpts {
        estimator: Estimator::Ipw,
        bandwidth: Some(0.3),
        ..opts()
    };
    let before = draw(&t, bump, true, &o);
    for y in &mut t.y {
        *y += 1.0;
    }
    let after = draw(&t, bump, true, &o);
    let moved = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (b - a - 1.0).abs())
            .fold(0.0, f64::max)
    };
    let off = moved(&before.fit, &after.fit);
    assert!(off < 1e-9, "the curve moves {off} off one");
    let bins = |d: &DoseResponse| d.bins.iter().map(|b| b.y).collect::<Vec<f64>>();
    let off = moved(&bins(&before), &bins(&after));
    assert!(off < 1e-9, "the bins move {off} off one");
    let off = (after.zero.0 - before.zero.0 - 1.0).abs();
    assert!(off < 1e-9, "no dose moves {off} off one");
}
