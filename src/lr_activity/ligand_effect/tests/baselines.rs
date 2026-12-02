//! The co-expression baselines: blind to a planted response effect (they
//! score co-expression, not response), and pinned.

use super::run_sim;
use super::simulate::{base, fixture, opts, Fixture};
use crate::lr_activity::ligand_effect::baselines::{
    baselines, tile_clustered_log_odds, within_section_z, Baselines,
};
use crate::lr_activity::ligand_effect::simulate::{ConfounderKind, Scenario, SimBase};

/// Ligand and receptor at the same rate in both cell types, so only the
/// hidden field can tie them together.
fn even(f: &Fixture) -> (Vec<f64>, Vec<f64>) {
    let n = f.tissue.n();
    let l = (0..n).map(|i| if i % 3 == 0 { 6.0 } else { 0.0 }).collect();
    let r = (0..n).map(|i| if i % 2 == 0 { 6.0 } else { 0.0 }).collect();
    (l, r)
}

fn confounded(effect: f64, rep: usize) -> Scenario {
    Scenario {
        effect_pve: effect,
        ligand_field_pve: 0.5,
        response_field_pve: 0.5,
        confounder: ConfounderKind::Bumps,
        scale: 32.0,
        rep,
        ..Scenario::default()
    }
}

/// The same runs with an effect planted: ligand and receptor are drawn
/// before the response, from their own streams, so every baseline is
/// unchanged while the truth is not.
#[test]
fn a_planted_effect_leaves_the_baselines_unchanged() {
    let f = fixture();
    // a lattice pattern with no randomness: every tile holds nearly the same
    // table, so the co-expression's tile-clustered SE is small
    let (l, r) = even(&f);
    let b = SimBase {
        ligand_counts: &l,
        receptor_counts: &r,
        ..base(&f)
    };
    let none = run_sim(&f.tissue, &b, &confounded(0.0, 0), &opts(), 71).unwrap();
    let some = run_sim(&f.tissue, &b, &confounded(0.2, 0), &opts(), 71).unwrap();
    assert!(some.truth() > 0.05, "truth {}", some.truth());
    let ps = |b: &Baselines| values(b).into_iter().filter(|(n, _)| n.ends_with("_p"));
    for ((name, p), (_, q)) in ps(&none.baselines).zip(ps(&some.baselines)) {
        assert_eq!(p, q, "{name}");
    }
}

/// Every statistic of one run, named, in [`Baselines`]' field order.
fn values(b: &Baselines) -> [(&'static str, f64); 11] {
    [
        (stringify!(celltype_score), b.celltype_score),
        (stringify!(celltype_p), b.celltype_p),
        (stringify!(celltype_tested), b.celltype_tested as f64),
        (stringify!(moran_i), b.moran_i),
        (stringify!(moran_p), b.moran_p),
        (stringify!(contact_score), b.contact_score),
        (stringify!(contact_p), b.contact_p),
        (stringify!(coexpr_log_or), b.coexpr_log_or),
        (stringify!(coexpr_se), b.coexpr_se),
        (stringify!(coexpr_df), b.coexpr_df),
        (stringify!(coexpr_p), b.coexpr_p),
    ]
}

/// Each statistic of `b` equals its `want` to a relative 1e-12.
#[track_caller]
fn assert_pinned(b: &Baselines, want: [f64; 11]) {
    let moved: Vec<String> = (values(b).into_iter().zip(want))
        // NaN matches NaN alone
        .filter(|((_, got), want)| match (got.is_nan(), want.is_nan()) {
            (true, true) => false,
            (false, false) => (got - want).abs() > 1e-12 * want.abs(),
            _ => true,
        })
        .map(|((field, got), want)| format!("{field}: {got:?} != {want:?}"))
        .collect();
    assert!(moved.is_empty(), "{}", moved.join("; "));
}

/// What `lra-simulate` reports for two pairs on the fixture, pinned: the
/// cell-type test on identity bins and the contact statistics, value for
/// value, so a change to the code `lra` shares cannot move the benchmark;
/// Moran's I and the contact score carry their z-score p. Values match to
/// a part in 1e12, the rounding platforms differ by; a change to the code
/// moves them far more.
#[test]
fn the_benchmark_baselines_are_pinned() {
    let f = fixture();
    let b = baselines(&f.tissue, &f.ligand, &f.receptor, 7);
    assert_pinned(
        &b,
        [
            0.7742558873543621,
            0.0009995002498750624,
            2.0,
            -0.25864063578360863,
            1.0,
            1782.1335134361896,
            1.0,
            -1.5296461582183838,
            0.10508096607009478,
            99.0,
            1.0,
        ],
    );
    let (l, r) = even(&f);
    let b = baselines(&f.tissue, &l, &r, 8);
    assert_pinned(
        &b,
        [
            0.6727535228830798,
            1.0,
            4.0,
            0.012633672125407561,
            8.430763534031475e-7,
            9611.818943933049,
            0.004134096270951982,
            0.03821168839931488,
            0.008300015350668892,
            54.71802239485579,
            1.2556387740221186e-5,
        ],
    );
}

/// Every ordering of `v`, by Heap's algorithm.
fn orderings(v: &[f64]) -> Vec<Vec<f64>> {
    fn heap(k: usize, a: &mut Vec<f64>, out: &mut Vec<Vec<f64>>) {
        if k <= 1 {
            out.push(a.clone());
            return;
        }
        for i in 0..k {
            heap(k - 1, a, out);
            a.swap(if k.is_multiple_of(2) { i } else { 0 }, k - 1);
        }
    }
    let mut out = Vec::new();
    heap(v.len(), &mut v.to_vec(), &mut out);
    out
}

/// The spatial baselines' z: the closed-form mean and variance of `x · v`
/// under permutations of `x` within sections are those of every such
/// permutation enumerated.
#[test]
fn the_within_section_z_matches_every_permutation() {
    let x = [0.0, 2.0, 5.0, 1.0, 3.0, 0.0, 4.0];
    let v = [1.5, -0.5, 2.0, 0.0, 1.0, 3.0, -1.0];
    let rows = vec![vec![0, 1, 2, 3], vec![4, 5, 6]];
    let dot = |x: &[f64]| x.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>();
    let (a, b) = (orderings(&x[..4]), orderings(&x[4..]));
    let t: Vec<f64> = a
        .iter()
        .flat_map(|p| b.iter().map(move |q| [&p[..], &q[..]].concat()))
        .map(|x| dot(&x))
        .collect();
    let mean = t.iter().sum::<f64>() / t.len() as f64;
    let var = t.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / t.len() as f64;
    let obs = dot(&x);
    let want = (obs - mean) / var.sqrt();
    let got = within_section_z(&x, &v, &rows, obs);
    assert!((got - want).abs() < 1e-9, "{got} {want}");
    // nothing moves: no z
    assert!(within_section_z(&[1.0; 7], &v, &rows, 7.0).is_nan());
}

/// The co-expression log odds' tile-clustered SE: with every instance a
/// tile of its own it is Woolf's (on the Jeffreys cells, up to the
/// clustered variance's C / (C − 1)); with each instance repeated four
/// times in lockstep within its tile, it stays near that SE where Woolf's
/// on the counts, taking them as independent, would halve.
#[test]
fn the_coexpression_se_clusters_by_tile() {
    let counts = [30usize, 20, 25, 125];
    let one_each: Vec<[usize; 4]> = (0..4)
        .flat_map(|k| (0..counts[k]).map(move |_| std::array::from_fn(|j| usize::from(j == k))))
        .collect();
    let (lor, se, df) = tile_clustered_log_odds(&one_each);
    // the effective tiles less one: at most the 200 less one
    assert!(df > 1.0 && df <= 199.0, "{df}");
    let cell = |k: usize| counts[k] as f64 + 0.5;
    // the log odds itself is kept in f32
    assert!((lor - (cell(0) * cell(3) / (cell(1) * cell(2))).ln()).abs() < 1e-6);
    let n = 200.0;
    // the shrunk cells leave a small mean influence, removed before squaring
    let u: Vec<f64> = (0..4)
        .map(|k| if k == 0 || k == 3 { 1.0 } else { -1.0 } / cell(k))
        .collect();
    let mean = (0..4).map(|k| u[k] * counts[k] as f64).sum::<f64>() / n;
    let ss: f64 = (0..4)
        .map(|k| counts[k] as f64 * (u[k] - mean).powi(2))
        .sum();
    let woolf = (ss * n / (n - 1.0)).sqrt();
    assert!((se - woolf).abs() < 1e-12, "{se} {woolf}");
    // each tile four copies of one instance: four times the influence of
    // one instance at the larger table's cells
    let fours: Vec<[usize; 4]> = one_each.iter().map(|c| c.map(|x| 4 * x)).collect();
    let (_, se4, _) = tile_clustered_log_odds(&fours);
    let u4: Vec<f64> = (0..4)
        .map(|k| if k == 0 || k == 3 { 1.0 } else { -1.0 } / (4.0 * counts[k] as f64 + 0.5))
        .collect();
    let mean4 = (0..4).map(|k| u4[k] * counts[k] as f64).sum::<f64>() / n;
    let ss4: f64 = (0..4)
        .map(|k| counts[k] as f64 * (4.0 * (u4[k] - mean4)).powi(2))
        .sum();
    assert!((se4 - (ss4 * n / (n - 1.0)).sqrt()).abs() < 1e-12, "{se4}");
    assert!(se4 > 0.95 * se, "{se4} {se}: not halved");
}
