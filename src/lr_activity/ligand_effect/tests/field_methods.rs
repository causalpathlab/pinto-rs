//! The field methods ([`crate::lr_activity::ligand_effect::field_methods`]):
//! each analytic null against its permutations enumerated, the cell-type
//! test read on its stratum's own type pairs, and every method blind to a
//! planted response effect (they score co-expression, not response).

use super::simulate::{base, fixture, opts, Fixture};
use super::{lattice, rows_of, run_sim, type_names};
use crate::lr_activity::ligand_effect::field_methods::{
    cells_of, field_method_results, tile_clustered_log_odds, type_pair_z, within_section_z,
    FieldMethodResults, Moments, PairExpression, Stratum, TypeLabels,
};
use crate::lr_activity::ligand_effect::simulate::{ConfounderKind, Scenario, SimBase};
use crate::lr_activity::ligand_effect::tissue::{Tissue, TissueInputs, TissueOpts};
use crate::util::common::Mat;

const SIDE: usize = 30;

/// Each cell's type code: CT1, CT2 and CT3 in vertical bands of eight
/// columns, the last six columns unassigned.
fn type_code(i: usize) -> u32 {
    ((i % SIDE) / 8).min(3) as u32
}

/// A grid touching its four neighbours, with identity bins in horizontal
/// bands, so that bins and types cut the tissue differently; with
/// `types`, the cell types of [`type_code`].
fn tissue(types: bool) -> Tissue {
    let n = SIDE * SIDE;
    let (coords, pairs) = lattice(SIDE);
    let bin: Vec<usize> = (0..n).map(|i| (i / SIDE) / 10).collect();
    let identity = Mat::from_fn(3, n, |k, i| (bin[i] as f32 - 1.0) * (k as f32 + 1.0));
    let section: Vec<Box<str>> = vec!["s0".into(); n];
    let log1p_depth = vec![500f32.ln_1p(); n];
    let codes: Vec<u32> = (0..n).map(type_code).collect();
    let t = Tissue::build(
        &TissueInputs {
            coords: &coords,
            section: &section,
            pairs: &pairs,
            identity: &identity,
            identity_bin: &bin,
            log1p_depth: &log1p_depth,
            cell_type: types.then_some(codes.as_slice()),
            region: None,
            link_community: None,
        },
        &TissueOpts {
            folds: 4,
            tile: 6.0,
            ..TissueOpts::default()
        },
    )
    .unwrap();
    if types {
        t.with_cell_type_names(type_names())
    } else {
        t
    }
}

/// Ligand planted in CT1 and receptor in CT3: half of each type's cells
/// carry four counts, every other type one count in a fifth of its cells
/// (detected often enough to be tested). The unassigned cells carry both,
/// so a pair with them would score highest were they ever tested.
fn planted(t: &Tissue) -> (Vec<f64>, Vec<f64>) {
    let draw = |hot: u32| -> Vec<f64> {
        t.cell
            .iter()
            .map(|&c| match (type_code(c), c % 2 == 0, c % 5 == 0) {
                (3, _, _) => 6.0,
                (ty, true, _) if ty == hot => 4.0,
                (_, _, true) => 1.0,
                _ => 0.0,
            })
            .collect()
    };
    (draw(0), draw(2))
}

/// Every field method on the whole tissue, or on its cell-type stratum
/// `sender_receiver_type_pair` (every cell a receiver, the tissue's contacts).
fn results_on(
    t: &Tissue,
    (l, r): (&[f64], &[f64]),
    sender_receiver_type_pair: Option<(Option<u32>, u32)>,
) -> FieldMethodResults {
    let receivers = vec![true; t.n()];
    let stratum = Stratum {
        exposure_contacts: &t.contacts,
        receiver_rows: &rows_of(&receivers),
        sender_receiver_type_pair,
    };
    let expression = PairExpression::new(t, l, r);
    field_method_results(t, &stratum, &expression, &TypeLabels::of(t))
}

/// The whole tissue tests every named sender type × receiver type pair (the
/// unassigned cells never), and its p is the smallest pair's,
/// Bonferroni-corrected over the nine: exactly nine times the p of the
/// planted CT1 → CT3 stratum, which tests that pair alone. Another pair's
/// stratum is far from significant; a receiver-type stratum tests every
/// sender type into its receiver type.
#[test]
fn the_cell_type_test_reads_its_stratum_type_pairs() {
    let t = tissue(true);
    let (l, r) = planted(&t);
    let whole = results_on(&t, (&l, &r), None);
    assert_eq!(whole.cellphonedb_type_pairs_tested, 9);
    let planted_pair = results_on(&t, (&l, &r), Some((Some(0), 2)));
    assert_eq!(planted_pair.cellphonedb_type_pairs_tested, 1);
    let (p_whole, p_pair) = (
        whole.cellphonedb_celltype_test.p_value,
        planted_pair.cellphonedb_celltype_test.p_value,
    );
    assert!(p_pair < 1e-6, "{p_pair}");
    assert!((p_whole - (9.0 * p_pair).min(1.0)).abs() <= 1e-12 * p_whole.max(1e-300));
    // the score of a single tested pair is its own mean product
    let sf = &t.size_factor;
    let mean_of = |x: &[f64], ty: u32| {
        let rows: Vec<usize> = (0..t.n()).filter(|&i| type_code(t.cell[i]) == ty).collect();
        rows.iter().map(|&i| (x[i] / sf[i]).ln_1p()).sum::<f64>() / rows.len() as f64
    };
    let want = mean_of(&l, 0) * mean_of(&r, 2);
    let got = planted_pair.cellphonedb_celltype_test.statistic;
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    assert_eq!(whole.cellphonedb_celltype_test.statistic, got);
    let other = results_on(&t, (&l, &r), Some((Some(1), 0)));
    assert!(other.cellphonedb_celltype_test.p_value > 0.5);
    let into_ct3 = results_on(&t, (&l, &r), Some((None, 2)));
    assert_eq!(into_ct3.cellphonedb_type_pairs_tested, 3);
    assert!(
        (into_ct3.cellphonedb_celltype_test.p_value - (3.0 * p_pair).min(1.0)).abs()
            <= 1e-12 * p_pair.max(1e-300)
    );
}

/// Given cell types, the test groups cells by them; without, by the
/// identity bins' leading bits.
#[test]
fn real_cell_types_are_used_when_given() {
    let (typed, bare) = (tissue(true), tissue(false));
    let labels = TypeLabels::of(&typed);
    assert_eq!(labels.names, type_names());
    assert_eq!(labels.testable, [true, true, true, false]);
    let bins = TypeLabels::of(&bare);
    assert_eq!(&*bins.names[0], "bin0");
    assert!(bins.testable.iter().all(|&b| b));
}

/// Every way of labelling `n` cells with `a` of type A, the rest B.
fn labellings(n: usize, a: usize) -> Vec<Vec<bool>> {
    (0u32..1 << n)
        .filter(|m| m.count_ones() as usize == a)
        .map(|m| (0..n).map(|i| m >> i & 1 == 1).collect())
        .collect()
}

/// The cell-type test's null against every relabelling of seven cells
/// (three of type A, four of B) enumerated: the score's mean is exact, for
/// two types and for one (`same`); and where the receptor is constant the
/// score is linear in one sample mean, whose without-replacement variance
/// `σ² / a · (n − a) / (n − 1)` is then exact too.
#[test]
fn the_cell_type_null_matches_every_relabelling() {
    let xl = [0.0, 2.0, 5.0, 1.0, 3.0, 0.0, 4.0];
    let xr = [1.5, 0.5, 2.0, 0.0, 1.0, 3.0, 0.2];
    let cells: Vec<usize> = (0..7).collect();
    let mean_in = |x: &[f64], is: &[bool], want: bool| {
        let v: Vec<f64> = (0..7).filter(|&i| is[i] == want).map(|i| x[i]).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let moments_of = |xl: &[f64], xr: &[f64], same: bool| {
        let scores: Vec<f64> = labellings(7, 3)
            .iter()
            .map(|is_a| mean_in(xl, is_a, true) * mean_in(xr, is_a, same))
            .collect();
        let mean = scores.iter().sum::<f64>() / scores.len() as f64;
        let var = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / scores.len() as f64;
        (mean, var)
    };
    for same in [false, true] {
        let b = if same { 3.0 } else { 4.0 };
        let (mean, _) = moments_of(&xl, &xr, same);
        let z = type_pair_z(&Moments::over(&cells, &xl, &xr), (3.0, b), same, mean);
        assert!(z.abs() < 1e-12, "same {same}: z {z} at the exact mean");
    }
    let flat = [1.0; 7];
    let (mean, var) = moments_of(&xl, &flat, false);
    let m = Moments::over(&cells, &xl, &flat);
    let z = type_pair_z(&m, (3.0, 4.0), false, mean + var.sqrt());
    assert!((z - 1.0).abs() < 1e-12, "{z}");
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

/// Moran's I's and the contact score's z: the closed-form mean and variance
/// of `x · v` under permutations of `x` within sections are those of every
/// such permutation enumerated.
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

/// Ligand and receptor at the same rate in both cell types, so only the
/// hidden field can tie them together.
fn even(f: &Fixture) -> (Vec<f64>, Vec<f64>) {
    let n = f.tissue.n();
    let l = (0..n).map(|i| if i % 3 == 0 { 6.0 } else { 0.0 }).collect();
    let r = (0..n).map(|i| if i % 2 == 0 { 6.0 } else { 0.0 }).collect();
    (l, r)
}

fn confounded(effect: f64) -> Scenario {
    Scenario {
        effect_pve: effect,
        ligand_field_pve: 0.5,
        response_field_pve: 0.5,
        confounder: ConfounderKind::Bumps,
        scale: 32.0,
        ..Scenario::default()
    }
}

/// The same runs with an effect planted: ligand and receptor are drawn
/// before the response, from their own streams, so every field method on
/// the whole tissue's line is unchanged while the truth is not.
#[test]
fn a_planted_effect_leaves_the_field_methods_unchanged() {
    let f = fixture();
    let (l, r) = even(&f);
    let b = SimBase {
        ligand_counts: &l,
        receptor_counts: &r,
        ..base(&f)
    };
    let none = run_sim(&f.tissue, &b, &confounded(0.0), &opts(), 71).unwrap();
    let some = run_sim(&f.tissue, &b, &confounded(0.2), &opts(), 71).unwrap();
    assert!(some.truth() > 0.05, "truth {}", some.truth());
    let (a, z) = (
        none.whole().row.field_methods,
        some.whole().row.field_methods,
    );
    // bit for bit: a method without an SE carries NaN there
    assert_eq!(format!("{a:?}"), format!("{z:?}"));
    assert!(a.niches_contact_score.p_value.is_finite());
    assert!(a.coexpression_log_odds.standard_error > 0.0);
}

/// A stratum's cells are its receivers and the senders in contact with
/// them: one receiver on the grid brings its four neighbours, the whole
/// tissue every cell. A stratum whose cells are all one type has a null that
/// cannot move: its one testable pair gets p = 1.
#[test]
fn a_strata_cells_are_its_receivers_and_their_senders() {
    let t = tissue(true);
    let centre = (0..t.n()).find(|&i| t.cell[i] == 5 * SIDE + 5).unwrap();
    let mut receivers = vec![false; t.n()];
    receivers[centre] = true;
    let centre_rows = rows_of(&receivers);
    let stratum = Stratum {
        exposure_contacts: &t.contacts,
        receiver_rows: &centre_rows,
        sender_receiver_type_pair: None,
    };
    let mut want: Vec<usize> = t.contacts.adj[centre].iter().map(|&j| j as usize).collect();
    want.push(centre);
    want.sort_unstable();
    assert_eq!(cells_of(&stratum.roles(t.n())), want);
    let all = vec![true; t.n()];
    let all_rows = rows_of(&all);
    let whole = Stratum {
        receiver_rows: &all_rows,
        ..stratum
    };
    assert_eq!(
        cells_of(&whole.roles(t.n())),
        (0..t.n()).collect::<Vec<_>>()
    );

    // receivers deep inside CT1's band, and their senders, all CT1
    let (l, r) = planted(&t);
    let inside: Vec<bool> = (0..t.n())
        .map(|i| (2..6).contains(&(t.cell[i] % SIDE)))
        .collect();
    let inside_rows = rows_of(&inside);
    let one_type = Stratum {
        receiver_rows: &inside_rows,
        sender_receiver_type_pair: Some((Some(0), 0)),
        ..stratum
    };
    let expression = PairExpression::new(&t, &l, &r);
    let got = field_method_results(&t, &one_type, &expression, &TypeLabels::of(&t));
    assert_eq!(got.cellphonedb_type_pairs_tested, 1);
    assert_eq!(got.cellphonedb_celltype_test.p_value, 1.0);
}
