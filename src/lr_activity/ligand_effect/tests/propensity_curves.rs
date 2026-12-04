//! A pair's response by dose group against the receivers' propensity: each
//! group's potential outcome smoothed over the propensity, with a band from
//! a bootstrap over tiles. A planted effect that rises with the propensity
//! shows as a widening gap; a constant one as parallel curves; and the
//! outcome model alone, whose effect does not vary with the propensity,
//! cannot show the rise.

use super::super::propensity_curves::{
    propensity_curves, PropensityCurve, PropensityCurveInputs, PropensityCurveMode,
    PropensityCurveOpts,
};
use rand::{RngExt as _, SeedableRng};
use rand_distr::{Distribution, Normal};

/// A tissue of `n` receivers in tiles of 30: propensity `e` uniform on
/// (0.1, 0.9), exposure drawn with it, response `1 + e` unexposed and
/// `1 + e + effect(e)` exposed, plus noise. The outcome model is the
/// linear one lra fits: the true `m₀` and a constant shift, the mean
/// effect, for `m₁`.
struct Synthetic {
    x: Vec<f64>,
    group: Vec<u8>,
    y: Vec<f64>,
    m: [Vec<f64>; 2],
    cluster: Vec<u32>,
}

fn synthetic(n: usize, effect: impl Fn(f64) -> f64, seed: u64) -> Synthetic {
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    let noise = Normal::new(0.0, 0.3).unwrap();
    let x: Vec<f64> = (0..n).map(|_| 0.1 + 0.8 * rng.random::<f64>()).collect();
    let group: Vec<u8> = x
        .iter()
        .map(|&e| u8::from(rng.random::<f64>() < e))
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let base = 1.0 + x[i];
            base + f64::from(group[i]) * effect(x[i]) + noise.sample(&mut rng)
        })
        .collect();
    let mean_effect = x.iter().map(|&e| effect(e)).sum::<f64>() / n as f64;
    let m0: Vec<f64> = x.iter().map(|&e| 1.0 + e).collect();
    let m1: Vec<f64> = m0.iter().map(|&v| v + mean_effect).collect();
    Synthetic {
        cluster: (0..n).map(|i| (i / 30) as u32).collect(),
        x,
        group,
        y,
        m: [m0, m1],
    }
}

fn curves(
    s: &Synthetic,
    mode: PropensityCurveMode,
    bandwidth: Option<f64>,
) -> Vec<PropensityCurve> {
    let m: Vec<&[f64]> = s.m.iter().map(Vec::as_slice).collect();
    let inputs = PropensityCurveInputs {
        x: &s.x,
        group: &s.group,
        y: &s.y,
        m: &m,
        cluster: &s.cluster,
    };
    let opts = PropensityCurveOpts {
        bandwidth,
        draws: 200,
        seed: 7,
        ..PropensityCurveOpts::default()
    };
    propensity_curves(&inputs, mode, &opts).unwrap().curves
}

/// The curve's value at the grid point nearest `x`.
fn at(c: &PropensityCurve, x: f64) -> (f64, f64, f64) {
    let k = (0..c.x.len())
        .min_by(|&a, &b| (c.x[a] - x).abs().total_cmp(&(c.x[b] - x).abs()))
        .unwrap();
    (c.fit[k], c.lo[k], c.hi[k])
}

/// The gap between the exposed and the unexposed curve at `x`.
fn gap(cs: &[PropensityCurve], x: f64) -> f64 {
    at(&cs[1], x).0 - at(&cs[0], x).0
}

#[test]
fn an_effect_rising_with_the_propensity_widens_the_gap() {
    let s = synthetic(8000, |e| 2.0 * e, 1);
    let cs = curves(&s, PropensityCurveMode::Aipw, None);
    assert_eq!(cs.len(), 2);
    let widening = gap(&cs, 0.75) - gap(&cs, 0.25);
    // truth: 2 × (0.75 − 0.25) = 1
    assert!(
        (widening - 1.0).abs() < 0.35,
        "the gap widens by {widening}, not about 1"
    );
    // each curve's pointwise band covers its truth near its nominal 95%,
    // on average over tissues (one tissue's curve wanders off in runs)
    let tissues = 10;
    let mut covered = [0.0f64; 2];
    for seed in 1..=tissues {
        let cs = curves(
            &synthetic(8000, |e| 2.0 * e, seed),
            PropensityCurveMode::Aipw,
            None,
        );
        for (g, c) in cs.iter().enumerate() {
            let hits = (0..c.x.len())
                .filter(|&k| {
                    let t = 1.0 + c.x[k] + if g == 1 { 2.0 * c.x[k] } else { 0.0 };
                    c.lo[k] <= t && t <= c.hi[k]
                })
                .count();
            covered[g] += hits as f64 / c.x.len() as f64 / tissues as f64;
        }
    }
    for (g, c) in covered.iter().enumerate() {
        assert!(*c >= 0.85, "group {g}: the band covers the truth at {c:.2}");
    }
}

#[test]
fn the_outcome_model_alone_cannot_show_the_rise() {
    // the mutation check: the outcome model's predictions without their
    // residual terms carry a constant effect, so the gap they draw does
    // not widen however the effect varies
    let s = synthetic(8000, |e| 2.0 * e, 1);
    let cs = curves(&s, PropensityCurveMode::Model, None);
    let widening = gap(&cs, 0.75) - gap(&cs, 0.25);
    assert!(
        widening.abs() < 0.05,
        "the model's gap widens by {widening}"
    );
}

#[test]
fn a_constant_effect_draws_parallel_curves() {
    let s = synthetic(8000, |_| 0.5, 2);
    let cs = curves(&s, PropensityCurveMode::Aipw, None);
    let widening = gap(&cs, 0.75) - gap(&cs, 0.25);
    assert!(widening.abs() < 0.3, "the gap widens by {widening}");
    assert!((gap(&cs, 0.5) - 0.5).abs() < 0.2, "gap {}", gap(&cs, 0.5));
}

#[test]
fn the_observed_responses_by_group_show_the_same_rise() {
    // exposure depends on the propensity alone here, so within one
    // propensity the arms are balanced and their observed means compare
    let s = synthetic(8000, |e| 2.0 * e, 3);
    let cs = curves(&s, PropensityCurveMode::Observed, None);
    let widening = gap(&cs, 0.75) - gap(&cs, 0.25);
    assert!((widening - 1.0).abs() < 0.35, "widening {widening}");
    // each curve counts its own arm's receivers
    let n1 = s.group.iter().filter(|&&g| g == 1).count();
    assert_eq!(cs[1].n, n1);
}

#[test]
fn a_given_bandwidth_is_kept_and_a_chosen_one_is_in_range() {
    let s = synthetic(4000, |e| 2.0 * e, 4);
    let m: Vec<&[f64]> = s.m.iter().map(Vec::as_slice).collect();
    let inputs = PropensityCurveInputs {
        x: &s.x,
        group: &s.group,
        y: &s.y,
        m: &m,
        cluster: &s.cluster,
    };
    let given = PropensityCurveOpts {
        bandwidth: Some(0.07),
        draws: 20,
        ..PropensityCurveOpts::default()
    };
    assert_eq!(
        propensity_curves(&inputs, PropensityCurveMode::Aipw, &given)
            .unwrap()
            .bandwidth,
        0.07
    );
    let chosen = PropensityCurveOpts {
        draws: 20,
        ..PropensityCurveOpts::default()
    };
    let h = propensity_curves(&inputs, PropensityCurveMode::Aipw, &chosen)
        .unwrap()
        .bandwidth;
    // among the candidates: fractions of the x range 0.8
    assert!(h > 0.0 && h <= 0.8 * 0.3 + 1e-12, "bandwidth {h}");
}

#[test]
fn each_curve_stays_inside_its_groups_scores() {
    let s = synthetic(4000, |e| 2.0 * e, 5);
    let cs = curves(&s, PropensityCurveMode::Aipw, Some(0.08));
    for (g, c) in cs.iter().enumerate() {
        // between the quantiles of the group's own scores
        let mut x: Vec<f64> = (0..s.x.len())
            .filter(|&i| s.group[i] as usize == g)
            .map(|i| s.x[i])
            .collect();
        x.sort_by(f64::total_cmp);
        let (lo, hi) = (
            x[(0.025 * (x.len() - 1) as f64).floor() as usize],
            x[(0.975 * (x.len() - 1) as f64).ceil() as usize],
        );
        assert!(c.x.first().unwrap() >= &(lo - 1e-9) && c.x.last().unwrap() <= &(hi + 1e-9));
        assert!(c.x.windows(2).all(|w| w[0] < w[1]));
        assert!(c.fit.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn the_same_seed_draws_the_same_band() {
    let s = synthetic(2000, |e| e, 6);
    let a = curves(&s, PropensityCurveMode::Aipw, Some(0.1));
    let b = curves(&s, PropensityCurveMode::Aipw, Some(0.1));
    assert_eq!(a[1].lo, b[1].lo);
    assert_eq!(a[1].hi, b[1].hi);
}

use super::super::propensity_curves::best_cutoffs;

/// Every way to cut `bins` into `k` contiguous groups of at least
/// `min_n`, by brute force: the cut with the largest between-group sum of
/// squares.
fn brute(bins: &[(f64, f64)], k: usize, min_n: f64) -> Option<Vec<usize>> {
    fn rec(
        at: usize,
        left: usize,
        bins: &[(f64, f64)],
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if left == 0 {
            out.push(cur.clone());
            return;
        }
        for c in at + 1..bins.len() {
            cur.push(c);
            rec(c, left - 1, bins, cur, out);
            cur.pop();
        }
    }
    let mut all = Vec::new();
    rec(0, k - 1, bins, &mut Vec::new(), &mut all);
    let score = |cuts: &Vec<usize>| -> Option<f64> {
        let mut edges = vec![0];
        edges.extend(cuts);
        edges.push(bins.len());
        let mut s = 0.0;
        for w in edges.windows(2) {
            let (n, t) = bins[w[0]..w[1]]
                .iter()
                .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            if n < min_n {
                return None;
            }
            s += t * t / n;
        }
        Some(s)
    };
    all.into_iter()
        .filter_map(|c| score(&c).map(|s| (s, c)))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, c)| c)
}

#[test]
fn the_cutoffs_are_the_best_of_every_cut() {
    let mut rng = rand::rngs::SmallRng::seed_from_u64(11);
    for trial in 0..200 {
        let nb = 3 + trial % 8;
        let bins: Vec<(f64, f64)> = (0..nb)
            .map(|_| {
                let n = (1 + rng.random_range(0..40)) as f64;
                (n, n * (rng.random::<f64>() * 4.0 - 2.0))
            })
            .collect();
        for k in 2..=4.min(nb) {
            let min_n = 10.0;
            let got = best_cutoffs(&bins, k, min_n);
            let want = brute(&bins, k, min_n);
            let score = |cuts: &[usize]| {
                let mut edges = vec![0];
                edges.extend(cuts);
                edges.push(bins.len());
                edges
                    .windows(2)
                    .map(|w| {
                        let (n, t) = bins[w[0]..w[1]]
                            .iter()
                            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                        t * t / n
                    })
                    .sum::<f64>()
            };
            match (got, want) {
                (None, None) => {}
                (Some(g), Some(w)) => assert!(
                    (score(&g) - score(&w)).abs() < 1e-9,
                    "trial {trial} k {k}: {g:?} vs {w:?}"
                ),
                (g, w) => panic!("trial {trial} k {k}: {g:?} vs {w:?}"),
            }
        }
    }
}

#[test]
fn cutting_one_group_at_a_time_misses_the_best() {
    // the mutation check: greedy cuts, each the best given the ones before,
    // are not the best pair of cuts here, and the exact search finds it
    let bins = [
        (10.0, -20.0),
        (10.0, 20.0),
        (10.0, -20.0),
        (10.0, 30.0),
        (10.0, 0.0),
    ];
    let exact = best_cutoffs(&bins, 3, 1.0).unwrap();
    let mut greedy = vec![best_cutoffs(&bins, 2, 1.0).unwrap()[0]];
    let second = (1..bins.len())
        .filter(|c| !greedy.contains(c))
        .max_by(|&a, &b| {
            let s = |c: usize| {
                let mut cuts = vec![greedy[0], c];
                cuts.sort_unstable();
                let mut edges = vec![0];
                edges.extend(&cuts);
                edges.push(bins.len());
                edges
                    .windows(2)
                    .map(|w| {
                        let (n, t) = bins[w[0]..w[1]]
                            .iter()
                            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                        t * t / n
                    })
                    .sum::<f64>()
            };
            s(a).total_cmp(&s(b))
        })
        .unwrap();
    greedy.push(second);
    greedy.sort_unstable();
    assert_eq!(exact, vec![3, 4]);
    assert_eq!(greedy, vec![1, 3]);
}

#[test]
fn a_planted_step_in_dose_is_found() {
    // ten bins, the mean steps up after bin 3 and again after bin 6
    let bins: Vec<(f64, f64)> = (0..10)
        .map(|b| {
            let mean = if b < 3 {
                0.0
            } else if b < 7 {
                1.0
            } else {
                2.5
            };
            (50.0, 50.0 * mean)
        })
        .collect();
    assert_eq!(best_cutoffs(&bins, 3, 20.0), Some(vec![3, 7]));
    // too few receivers for three groups of the floor: none
    assert_eq!(best_cutoffs(&bins[..2], 3, 20.0), None);
}

#[test]
fn three_dose_groups_each_recover_their_own_shift() {
    // group probabilities depend on the score; each group shifts the
    // response by its own amount; the model knows the shifts but not that
    // the top group's grows with the score
    let mut rng = rand::rngs::SmallRng::seed_from_u64(9);
    let noise = Normal::new(0.0, 0.3).unwrap();
    let n = 9000;
    let x: Vec<f64> = (0..n).map(|_| 0.15 + 0.7 * rng.random::<f64>()).collect();
    let probs = |s: f64| [(1.0 - s) * 0.7, 0.3, s * 0.7];
    let shift = |g: usize, s: f64| [0.0, 0.5, 1.0 + s][g];
    let group: Vec<u8> = x
        .iter()
        .map(|&s| {
            let u = rng.random::<f64>();
            let p = probs(s);
            if u < p[0] {
                0
            } else if u < p[0] + p[1] {
                1
            } else {
                2
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + x[i] + shift(group[i] as usize, x[i]) + noise.sample(&mut rng))
        .collect();
    let m: Vec<Vec<f64>> = (0..3)
        .map(|g| x.iter().map(|&s| 1.0 + s + shift(g, 0.5)).collect())
        .collect();
    let cluster: Vec<u32> = (0..n).map(|i| (i / 30) as u32).collect();
    let ms: Vec<&[f64]> = m.iter().map(Vec::as_slice).collect();
    let inputs = PropensityCurveInputs {
        x: &x,
        group: &group,
        y: &y,
        m: &ms,
        cluster: &cluster,
    };
    let opts = PropensityCurveOpts {
        draws: 100,
        seed: 3,
        ..PropensityCurveOpts::default()
    };
    let cs = propensity_curves(&inputs, PropensityCurveMode::Aipw, &opts)
        .unwrap()
        .curves;
    assert_eq!(cs.len(), 3);
    for at_x in [0.3, 0.7] {
        for (g, c) in cs.iter().enumerate() {
            let truth = 1.0 + at_x + shift(g, at_x);
            let (fit, _, _) = at(c, at_x);
            assert!(
                (fit - truth).abs() < 0.15,
                "group {g} at {at_x}: {fit} vs {truth}"
            );
        }
    }
}

#[test]
fn a_nearly_impossible_exposure_does_not_blow_the_curve_up() {
    // a crowd of receivers given a propensity of 0.003, inside the drawn
    // range, many more of them exposed than that says, with a modest
    // residual: divided by the propensity, their terms throw the exposed
    // curve far off; at a given propensity the division adds only noise,
    // and without it the curve moves by no more than their residual
    let mut s = synthetic(8000, |_| 0.5, 3);
    let tile0 = (s.x.len() / 30) as u32 + 1;
    for i in 0..600u32 {
        let e = 0.003;
        let exposed = i < 200;
        s.x.push(e);
        s.group.push(u8::from(exposed));
        s.y.push(1.0 + e + if exposed { 0.5 + 0.3 } else { 0.0 });
        s.m[0].push(1.0 + e);
        s.m[1].push(1.0 + e + 0.5);
        s.cluster.push(tile0 + i / 20);
    }
    let cs = curves(&s, PropensityCurveMode::Aipw, None);
    let exposed = &cs[1];
    assert!(
        exposed.x[0] < 0.05,
        "the drawn range starts at {}, not among the crowd",
        exposed.x[0]
    );
    let worst = (0..exposed.x.len())
        .filter(|&k| exposed.fit[k].is_finite())
        .map(|k| (exposed.fit[k] - (1.5 + exposed.x[k])).abs())
        .fold(0.0f64, f64::max);
    assert!(
        worst < 0.5,
        "the exposed curve strays {worst} from its truth"
    );
}
