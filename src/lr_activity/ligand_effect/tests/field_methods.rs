//! The field methods ([`crate::lr_activity::ligand_effect::field_methods`]):
//! each analytic null against its permutations enumerated, the cell-type
//! test read on its stratum's own type pairs, and every method blind to a
//! planted response effect (they score co-expression, not response).

use super::simulate::{base, fixture, opts, Fixture};
use super::{lattice, rows_of, run_sim, type_names};
use crate::lr_activity::ligand_effect::field_methods::{
    cells_of, field_method_forms, spatialdm::Kernel, tile_clustered_log_odds, FieldMethodResults,
    FieldMethodsRead, PairExpression, PairMethodInputs, Reading, Stratum, SubunitCounts,
    TypeLabels,
};
use crate::lr_activity::ligand_effect::simulate::{ConfounderKind, Scenario, SimBase};
use crate::lr_activity::ligand_effect::tissue::{Tissue, TissueInputs, TissueOpts};
use crate::util::common::Mat;

const SIDE: usize = 30;

/// The field methods as published, on the receptor.
fn field_method_results(
    tissue: &Tissue,
    stratum: &Stratum<'_>,
    expression: &PairExpression,
    pair: &PairMethodInputs<'_>,
) -> FieldMethodResults {
    field_method_forms(tissue, stratum, expression, (true, None), pair).0
}

/// The field methods' response form, on the response `y`, its receivers
/// those of the stratum that can respond, `responding`.
fn response_form_results(
    tissue: &Tissue,
    stratum: &Stratum<'_>,
    expression: &PairExpression,
    (y, responding): (&[f64], &[u32]),
    pair: &PairMethodInputs<'_>,
) -> FieldMethodResults {
    let form = (false, Some((y, responding)));
    field_method_forms(tissue, stratum, expression, form, pair).1
}

/// Results bit for bit: a method without an SE carries NaN there.
fn bits(r: impl std::fmt::Debug) -> String {
    format!("{r:?}")
}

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

/// What a pair brings: the tissue's cell types, a fixed seed, the secreted
/// kernel.
fn inputs(t: &Tissue) -> PairMethodInputs<'_> {
    PairMethodInputs {
        labels: TypeLabels::of(t),
        seed: 7,
        kernel: Kernel::Secreted,
    }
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
    let expression = PairExpression::new(t, (l, r), SubunitCounts::default());
    field_method_results(t, &stratum, &expression, &inputs(t))
}

/// CellPhoneDB on the whole tissue reads every ordered cluster pair of the
/// four labels (`unassigned` a cluster as in CellPhoneDB), and its one
/// number is the pair of smallest p, the larger mean among equal p: here
/// `unassigned` → `unassigned`, whose cells carry both genes. A sender type
/// → receiver type stratum reads its own pair alone, its mean CellPhoneDB's
/// `(m_L(A) + m_R(B)) / 2`; a receiver type's stratum every sender into it.
#[test]
fn cellphonedb_reads_its_stratum_s_cluster_pairs() {
    let t = tissue(true);
    let (l, r) = planted(&t);
    let sf = &t.size_factor;
    let mean_of = |x: &[f64], ty: u32| {
        let rows: Vec<usize> = (0..t.n()).filter(|&i| type_code(t.cell[i]) == ty).collect();
        rows.iter().map(|&i| (x[i] / sf[i]).ln_1p()).sum::<f64>() / rows.len() as f64
    };
    let whole = results_on(&t, (&l, &r), None);
    assert_eq!(whole.cellphonedb_type_pairs_tested, 16);
    assert_eq!(whole.cellphonedb_celltype_test.p_value, 0.0);
    let both = (mean_of(&l, 3) + mean_of(&r, 3)) / 2.0;
    assert!((whole.cellphonedb_celltype_test.statistic - both).abs() < 1e-12);
    let planted_pair = results_on(&t, (&l, &r), Some((Some(0), 2)));
    assert_eq!(planted_pair.cellphonedb_type_pairs_tested, 1);
    assert_eq!(planted_pair.cellphonedb_celltype_test.p_value, 0.0);
    let want = (mean_of(&l, 0) + mean_of(&r, 2)) / 2.0;
    let got = planted_pair.cellphonedb_celltype_test.statistic;
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    let other = results_on(&t, (&l, &r), Some((Some(1), 0)));
    assert!(other.cellphonedb_celltype_test.p_value > 0.5);
    let into_ct3 = results_on(&t, (&l, &r), Some((None, 2)));
    assert_eq!(into_ct3.cellphonedb_type_pairs_tested, 4);
}

/// CellPhoneDB needs its clusters given: without cell types its columns
/// are empty, never filled from another grouping.
#[test]
fn cellphonedb_needs_cell_types() {
    let (typed, bare) = (tissue(true), tissue(false));
    assert!(TypeLabels::of(&typed).is_some());
    assert!(TypeLabels::of(&bare).is_none());
    let (l, r) = planted(&typed);
    let none = results_on(&bare, (&l, &r), None);
    assert!(none.cellphonedb_celltype_test.p_value.is_nan());
    assert_eq!(none.cellphonedb_type_pairs_tested, 0);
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
    assert!(a.spatialdm_bivariate_moran.p_value.is_finite());
    assert!(a.niches_contact_score.statistic.is_finite());
    assert!(a.coexpression_log_odds.standard_error > 0.0);
    // the response form reads the program the effect is planted on
    let (a, z) = (
        none.whole().row.field_methods_response,
        some.whole().row.field_methods_response,
    );
    for (m, (x, y)) in [
        (
            "spatialdm",
            (a.spatialdm_bivariate_moran, z.spatialdm_bivariate_moran),
        ),
        ("niches", (a.niches_contact_score, z.niches_contact_score)),
        (
            "coexpression",
            (a.coexpression_log_odds, z.coexpression_log_odds),
        ),
    ] {
        assert!(
            x.statistic.is_finite() && y.statistic > x.statistic,
            "{m}: {x:?} {y:?}"
        );
    }
}

/// A signed response over the fixture: high in half of CT3's cells,
/// negative in CT1's, a ramp elsewhere.
fn signed_response(t: &Tissue) -> Vec<f64> {
    (t.cell.iter())
        .map(|&c| match (type_code(c), c % 2 == 0) {
            (2, true) => 1.5,
            (0, _) => -0.5 - 0.01 * (c % 7) as f64,
            _ => 0.02 * (c % 11) as f64 - 0.1,
        })
        .collect()
}

/// The response form on the whole tissue or a cell-type stratum (every
/// cell a receiver and every one able to respond), the response `y` in
/// the receptor's place.
fn response_on(
    t: &Tissue,
    l: &[f64],
    y: &[f64],
    pair: Option<(Option<u32>, u32)>,
) -> FieldMethodResults {
    let every = rows_of(&vec![true; t.n()]);
    response_among(t, l, (y, &every), pair)
}

/// [`response_on`], the receivers that can respond `responding`.
fn response_among(
    t: &Tissue,
    l: &[f64],
    (y, responding): (&[f64], &[u32]),
    pair: Option<(Option<u32>, u32)>,
) -> FieldMethodResults {
    let every = rows_of(&vec![true; t.n()]);
    let stratum = Stratum {
        exposure_contacts: &t.contacts,
        receiver_rows: &every,
        sender_receiver_type_pair: pair,
    };
    let zeros = vec![0.0; t.n()];
    let expression = PairExpression::new(t, (l, &zeros), SubunitCounts::default());
    response_form_results(t, &stratum, &expression, (y, responding), &inputs(t))
}

/// The response form reads the stratum's receivers that can respond (lra's
/// competent ones) and the cells in contact with them, as lra does: the
/// response of a cell beyond them does not move it, the receivers that
/// cannot respond do, and with none able to respond there is nothing to
/// read. A cell that cannot respond but touches one that can is a sender:
/// NICHES and co-expression read the receiving side at the receivers
/// alone, so its response does not move them; SpatialDM, symmetric, reads
/// both sides at every cell it is given.
#[test]
fn the_response_form_reads_the_receivers_that_can_respond() {
    let t = tissue(true);
    let (l, _) = planted(&t);
    let y = signed_response(&t);
    let read = |y: &[f64], responding: &[u32]| response_among(&t, &l, (y, responding), None);
    // `y` raised by `by` where `hit`
    let bump = |hit: &dyn Fn(usize) -> bool, by: &dyn Fn(usize) -> f64| -> Vec<f64> {
        (0..t.n())
            .map(|i| y[i] + if hit(i) { by(i) } else { 0.0 })
            .collect()
    };
    // the top band of identity bins can respond; the bottom band is beyond
    // its contacts; the middle band's first row touches it
    let band = |i: usize| (t.cell[i] / SIDE) / 10;
    let top = rows_of(&(0..t.n()).map(|i| band(i) == 0).collect::<Vec<_>>());
    let got = read(&y, &top);
    assert!(got.spatialdm_bivariate_moran.p_value.is_finite(), "{got:?}");
    assert!(got.coexpression_log_odds.standard_error > 0.0, "{got:?}");
    let beyond = bump(&|i| band(i) == 2, &|i| 3.0 + (i % 7) as f64);
    assert_eq!(bits(read(&beyond, &top)), bits(got), "a cell beyond them");
    let at_edge = read(&bump(&|i| t.cell[i] / SIDE == 10, &|_| 5.0), &top);
    assert_eq!(
        bits(at_edge.niches_contact_score),
        bits(got.niches_contact_score)
    );
    assert_eq!(
        bits(at_edge.coexpression_log_odds),
        bits(got.coexpression_log_odds)
    );
    assert_ne!(
        bits(at_edge.spatialdm_bivariate_moran),
        bits(got.spatialdm_bivariate_moran)
    );
    let every = rows_of(&vec![true; t.n()]);
    assert_ne!(bits(read(&y, &every)), bits(got), "every receiver read");
    assert_eq!(bits(read(&y, &[])), bits(FieldMethodResults::NONE));
}

/// The response's reading on a stratum: its least value over the cells,
/// the shifted response detected above its receivers' median.
#[test]
fn the_response_is_floored_at_its_least_value_and_detected_above_the_median() {
    let y = [3.0, -1.0, 2.0, 0.5, 9.0];
    // shifted by -1: the receivers' 4, 3 and 1.5
    let r = Reading::response(&y, &[0, 1, 2, 3, 4], &[0, 2, 3]);
    assert_eq!(
        r,
        Reading {
            floor: -1.0,
            detected_above: 3.0
        }
    );
    // an even count's median is the mean of its middle two: shifted by
    // 2, the receivers' 1, 0, -1.5 and 7
    let r = Reading::response(&y, &[0, 2], &[0, 2, 3, 4]);
    assert_eq!(
        r,
        Reading {
            floor: 2.0,
            detected_above: 0.5
        }
    );
    // no receiver: nothing read, not the receptor's reading
    let none = Reading::response(&y, &[], &[]);
    assert!(
        none.floor.is_nan() && none.detected_above.is_nan(),
        "{none:?}"
    );
}

/// The response form's co-expression is the published form's with a
/// receptor detected exactly where the shifted response is above the
/// receivers' median.
#[test]
fn the_response_form_s_coexpression_reads_the_response_above_its_median() {
    let t = tissue(true);
    let (l, _) = planted(&t);
    let y = signed_response(&t);
    let got = response_on(&t, &l, &y, None).coexpression_log_odds;
    // every cell a receiver: shifted by its least value, the median of all
    let floor = y.iter().copied().fold(f64::INFINITY, f64::min);
    let shifted: Vec<f64> = y.iter().map(|v| v - floor).collect();
    let mut sorted = shifted.clone();
    sorted.sort_by(f64::total_cmp);
    let median = (sorted[t.n() / 2 - 1] + sorted[t.n() / 2]) / 2.0;
    let above: Vec<f64> = (shifted.iter())
        .map(|&v| f64::from(u8::from(v > median)))
        .collect();
    let want = results_on(&t, (&l, &above), None).coexpression_log_odds;
    assert!(got.statistic.is_finite());
    assert_eq!(format!("{got:?}"), format!("{want:?}"));
}

/// CellPhoneDB's mean on a type pair is `(m_L(A) + m_Y(B) - floor) / 2`,
/// the response's least value over the stratum's cells taken off, and a
/// receiving type whose response is below the median in all but a tenth
/// of its cells is not tested.
#[test]
fn the_response_form_s_cellphonedb_reads_the_floored_response() {
    let t = tissue(true);
    let (l, _) = planted(&t);
    let y = signed_response(&t);
    let sf = &t.size_factor;
    let rows =
        |ty: u32| -> Vec<usize> { (0..t.n()).filter(|&i| type_code(t.cell[i]) == ty).collect() };
    let mean = |v: &dyn Fn(usize) -> f64, ty: u32| {
        rows(ty).iter().map(|&i| v(i)).sum::<f64>() / rows(ty).len() as f64
    };
    let floor = y.iter().copied().fold(f64::INFINITY, f64::min);
    let got = response_on(&t, &l, &y, Some((Some(0), 2)));
    let want = (mean(&|i| (l[i] / sf[i]).ln_1p(), 0) + mean(&|i| y[i] - floor, 2)) / 2.0;
    assert_eq!(got.cellphonedb_type_pairs_tested, 1);
    assert!(
        (got.cellphonedb_celltype_test.statistic - want).abs() < 1e-12,
        "{got:?} {want}"
    );
    // CT1 is below the median throughout: as a receiver it is not tested
    let low = response_on(&t, &l, &y, Some((Some(2), 0)));
    assert_eq!(low.cellphonedb_type_pairs_tested, 0);
    assert_eq!(low.cellphonedb_celltype_test.p_value, 1.0);
}

/// Shifting the response leaves CellPhoneDB, SpatialDM and co-expression
/// as they were (a response below zero throughout is still read), and
/// moves NICHES, which reads the response as it is, by the shift times its
/// value on a constant response.
#[test]
fn a_shifted_response_moves_niches_alone() {
    let t = tissue(true);
    let (l, _) = planted(&t);
    let y = signed_response(&t);
    let base = response_on(&t, &l, &y, None);
    let ones = response_on(&t, &l, &vec![1.0; t.n()], None)
        .niches_contact_score
        .statistic;
    assert!(ones > 0.0);
    for c in [-40.0, 3.0] {
        let shifted: Vec<f64> = y.iter().map(|v| v + c).collect();
        let got = response_on(&t, &l, &shifted, None);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
        let (x, z) = (
            got.cellphonedb_celltype_test,
            base.cellphonedb_celltype_test,
        );
        assert!(
            close(x.statistic, z.statistic) && x.p_value == z.p_value,
            "{c}: {x:?} {z:?}"
        );
        assert_eq!(
            got.cellphonedb_type_pairs_tested,
            base.cellphonedb_type_pairs_tested
        );
        let (x, z) = (
            got.spatialdm_bivariate_moran,
            base.spatialdm_bivariate_moran,
        );
        assert!(z.p_value.is_finite(), "{z:?}");
        assert!(
            close(x.statistic, z.statistic) && close(x.p_value, z.p_value),
            "{c}: {x:?} {z:?}"
        );
        assert_eq!(
            format!("{:?}", got.coexpression_log_odds),
            format!("{:?}", base.coexpression_log_odds)
        );
        let (x, z) = (
            got.niches_contact_score.statistic,
            base.niches_contact_score.statistic,
        );
        assert!(close(x, z + c * ones), "{c}: {x} {z} {ones}");
    }
}

/// A stratum's cells are its receivers and the senders in contact with
/// them: one receiver on the grid brings its four neighbours, the whole
/// tissue every cell. A stratum whose cells are all one type has shuffles
/// that cannot move: none exceeds the real mean, so CellPhoneDB's p is 0.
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
    let expression = PairExpression::new(&t, (&l, &r), SubunitCounts::default());
    let got = field_method_results(&t, &one_type, &expression, &inputs(&t));
    assert_eq!(got.cellphonedb_type_pairs_tested, 1);
    // one cluster holds every cell: no shuffle exceeds the real mean
    assert_eq!(got.cellphonedb_celltype_test.p_value, 0.0);
}

/// SpatialDM and NICHES read the stratum's cells as their whole input: the
/// lra line's SpatialDM I and p are the global test on those cells' weights
/// (the pair's kernel, l the median contact length, single-cell), and its
/// NICHES score the mean over the stratum's receivers of NICHES's value on
/// the neighbourhoods among those cells.
#[test]
fn spatialdm_and_niches_read_their_stratum_s_cells() {
    use crate::lr_activity::ligand_effect::field_methods::{niches, spatialdm, CellRole};
    let t = tissue(true);
    // l is the median contact length: the lattice's spacing
    let spacing = f64::from(t.coords[1].0 - t.coords[0].0).abs();
    assert_eq!(t.field_methods.spatialdm_l, spacing);
    assert!(t.field_methods.spatialdm_single_cell);
    let (l, r) = planted(&t);
    let band: Vec<bool> = (0..t.n())
        .map(|i| (4..20).contains(&(t.cell[i] % SIDE)))
        .collect();
    let band_rows = rows_of(&band);
    let stratum = Stratum {
        exposure_contacts: &t.contacts,
        receiver_rows: &band_rows,
        sender_receiver_type_pair: None,
    };
    let roles = stratum.roles(t.n());
    let cells = cells_of(&roles);
    assert!(cells.len() > band_rows.len(), "the senders around the band");
    let points: Vec<(f64, f64)> = (cells.iter())
        .map(|&i| (f64::from(t.coords[i].0), f64::from(t.coords[i].1)))
        .collect();
    let group: Vec<u32> = cells.iter().map(|&i| t.section[i]).collect();
    let expression = PairExpression::new(&t, (&l, &r), SubunitCounts::default());
    let (ls, rs) = (expression.ligand_subunits(), expression.receptor_subunits());
    for kernel in [Kernel::Secreted, Kernel::Contact] {
        let got = field_method_results(
            &t,
            &stratum,
            &expression,
            &PairMethodInputs {
                kernel,
                ..inputs(&t)
            },
        );
        let w = spatialdm::Weights::new(
            &points,
            &group,
            spatialdm::WeightOpts::new(kernel, spacing, true),
        );
        let (i, _, p) = spatialdm::global_test(
            &w,
            &spatialdm::subunit_mean(&ls, &cells),
            &spatialdm::subunit_mean(&rs, &cells),
        )
        .unwrap();
        assert_eq!(got.spatialdm_bivariate_moran.statistic, i, "{kernel:?}");
        assert_eq!(got.spatialdm_bivariate_moran.p_value, p, "{kernel:?}");
        let n = niches::Neighbourhoods::new(&points, &group, niches::K);
        let v = niches::neighborhood_to_cell(
            &n,
            &niches::subunit_product(&ls, &cells),
            &niches::subunit_product(&rs, &cells),
        );
        let receivers: Vec<f64> = (cells.iter().zip(&v))
            .filter(|(&i, _)| roles[i] == CellRole::Receiver)
            .map(|(_, &x)| x)
            .collect();
        assert_eq!(receivers.len(), band_rows.len());
        let want = receivers.iter().sum::<f64>() / receivers.len() as f64;
        assert_eq!(got.niches_contact_score.statistic, want);
        assert!(got.niches_contact_score.p_value.is_nan());
    }
    // the two kernels read different neighbours
    let secreted = field_method_results(&t, &stratum, &expression, &inputs(&t));
    let contact = field_method_results(
        &t,
        &stratum,
        &expression,
        &PairMethodInputs {
            kernel: Kernel::Contact,
            ..inputs(&t)
        },
    );
    assert_ne!(
        secreted.spatialdm_bivariate_moran.statistic,
        contact.spatialdm_bivariate_moran.statistic
    );
}

/// `--spatialdm-l`, `--spatialdm-spots` and `--spatialdm-categories` set
/// SpatialDM as asked: each category picks SpatialDM's kernel for it, a
/// pair not listed is secreted, and the record counts both. As in
/// SpatialDM, every category but "Secreted Signaling" reads the contact
/// kernel; a header row is skipped whatever its names.
#[test]
fn the_spatialdm_choices_are_set_and_recorded() {
    use crate::lr_activity::ligand_effect::field_methods::{FieldMethodOptions, FieldMethodSetup};
    let dir = tempfile::tempdir().unwrap();
    let table = dir.path().join("categories.tsv");
    std::fs::write(
        &table,
        "ligand\treceptor\tannotation\n\
         GENE1\tGENE2\tCell-Cell Contact\n\
         GENE3\tGENE4_GENE5\tECM-Receptor\n\
         GENE6\tGENE7\tSecreted Signaling\n",
    )
    .unwrap();
    let path = table.to_str().unwrap();
    // a tissue's setup (l its median contact length) with the run's choices
    let configured = |l: f64, opts: &FieldMethodOptions<'_>| {
        let mut setup = FieldMethodSetup::new(l);
        setup.configure(opts).map(|()| setup)
    };
    let opts = FieldMethodOptions {
        spatialdm_l: Some(2.5),
        spatialdm_categories: Some(path),
        spatialdm_spots: true,
        read: FieldMethodsRead::BOTH,
    };
    let setup = configured(1.0, &opts).unwrap();
    assert_eq!(setup.read, FieldMethodsRead::BOTH);
    assert_eq!(setup.spatialdm_l, 2.5);
    assert!(!setup.spatialdm_single_cell);
    assert_eq!(setup.kernel("GENE1", "GENE2"), Kernel::Contact);
    assert_eq!(setup.kernel("GENE3", "GENE4_GENE5"), Kernel::Contact);
    assert_eq!(setup.kernel("GENE6", "GENE7"), Kernel::Secreted);
    assert_eq!(setup.kernel("GENE2", "GENE1"), Kernel::Secreted);
    let pairs = [("GENE1", "GENE2"), ("GENE6", "GENE7"), ("GENE8", "GENE9")];
    let record = setup.record(&opts, pairs.into_iter());
    assert_eq!(record.version, 2);
    assert_eq!(
        (
            record.spatialdm_contact_pairs,
            record.spatialdm_unlisted_pairs
        ),
        (1, 1)
    );
    assert_eq!(record.spatialdm_l_given, Some(2.5));
    assert!(!record.spatialdm_single_cell);

    let default = configured(1.5, &FieldMethodOptions::default()).unwrap();
    assert_eq!(default.spatialdm_l, 1.5);
    assert!(default.spatialdm_single_cell);
    let record = default.record(&FieldMethodOptions::default(), pairs.into_iter());
    assert_eq!(
        (
            record.spatialdm_contact_pairs,
            record.spatialdm_unlisted_pairs
        ),
        (0, 3)
    );

    std::fs::write(
        &table,
        "ligand.symbol\treceptor.symbol\tannotation\n\
         GENE1\tGENE2\tNon-protein Signaling\n\
         GENE6\tGENE7\tSecreted Signaling\n",
    )
    .unwrap();
    let setup = configured(1.0, &opts).unwrap();
    assert_eq!(setup.spatialdm_categories.len(), 2, "the header is no pair");
    assert_eq!(setup.kernel("GENE1", "GENE2"), Kernel::Contact);
    assert_eq!(setup.kernel("GENE6", "GENE7"), Kernel::Secreted);
}

/// A table's SpatialDM choices come back on its rerun's command line, and
/// pinto parses them.
#[cfg(feature = "view")]
#[test]
fn a_rerun_keeps_its_spatialdm_choices() {
    use crate::lr_activity::args::LraMethod;
    use crate::util::metadata::{FieldMethodsRecord, LraOptions};
    use clap::Parser;
    let o = LraOptions {
        field_methods: Some(FieldMethodsRecord {
            version: 2,
            spatialdm_l: 2.5,
            spatialdm_l_given: Some(2.5),
            spatialdm_single_cell: false,
            spatialdm_categories: Some("c.tsv".into()),
            read: FieldMethodsRead::RECEPTOR,
            ..FieldMethodsRecord::default()
        }),
        ..LraOptions::default()
    };
    let argv = o.argv(Some("r.pinto.json"), None, LraMethod::default(), &[]);
    for flag in [
        "--spatialdm-spots",
        "--spatialdm-l=2.5",
        "--spatialdm-categories=c.tsv",
        "--field-methods-read=receptor",
    ] {
        assert!(argv.iter().any(|a| a == flag), "{flag}: {argv:?}");
    }
    let cli = crate::Cli::try_parse_from(std::iter::once("pinto".to_string()).chain(argv));
    assert!(cli.is_ok(), "{:?}", cli.err());
    // the flag as lra reads it: each form once, in any order
    let read = |given: &[&str]| {
        let args = crate::lr_activity::SrtLrActivityArgs::try_parse_from(
            ["lra", "--from", "r.pinto.json"].iter().chain(given),
        )
        .unwrap();
        args.input.field_method_options().read
    };
    assert_eq!(read(&[]), FieldMethodsRead::RESPONSE);
    assert_eq!(
        read(&["--field-methods-read", "receptor"]),
        FieldMethodsRead::RECEPTOR
    );
    assert_eq!(
        read(&["--field-methods-read", "receptor,response"]),
        FieldMethodsRead::BOTH
    );
    // a default run's line carries none
    let plain = LraOptions {
        field_methods: Some(FieldMethodsRecord {
            spatialdm_single_cell: true,
            ..FieldMethodsRecord::default()
        }),
        ..LraOptions::default()
    };
    let argv = plain.argv(Some("r.pinto.json"), None, LraMethod::default(), &[]);
    assert!(
        !argv
            .iter()
            .any(|a| a.starts_with("--spatialdm") || a.starts_with("--field-methods")),
        "{argv:?}"
    );
}

/// Simulate shards made with other field methods never merge: their run
/// keys differ.
#[test]
fn shards_of_other_field_methods_have_other_keys() {
    use crate::lr_activity::ligand_effect::shard::{sim_run_key, SimFinish};
    use crate::util::metadata::FieldMethodsRecord;
    let finish = |l: f64| SimFinish::Grid {
        manifest: "m.pinto.json".into(),
        from_run: true,
        abf_prior_scale: 10.0,
        tile_width: 25.0,
        plant_region: None,
        reference_provenance: None,
        cell_types: Vec::new(),
        planted_groups: serde_json::Value::Null,
        field_methods: Some(FieldMethodsRecord {
            version: 2,
            spatialdm_l: l,
            ..FieldMethodsRecord::default()
        }),
    };
    assert_eq!(
        sim_run_key("t", &finish(1.0), "r"),
        sim_run_key("t", &finish(1.0), "r")
    );
    assert_ne!(
        sim_run_key("t", &finish(1.0), "r"),
        sim_run_key("t", &finish(5.0), "r")
    );
}

/// The strata's geometry is kept within its cap: with none, no stratum is
/// kept, each built again when read again, and every result is what a
/// cache keeping them all gives.
#[test]
fn the_strata_cache_keeps_within_its_cap() {
    let read = |cap: usize| {
        let mut t = tissue(true);
        t.field_methods.keep_geometry_within(cap);
        let (l, r) = planted(&t);
        let expression = PairExpression::new(&t, (&l, &r), SubunitCounts::default());
        let mut got = Vec::new();
        for _ in 0..2 {
            for lo in [0, 4, 8] {
                let band = rows_of(
                    &(0..t.n())
                        .map(|i| (lo..lo + 10).contains(&(t.cell[i] % SIDE)))
                        .collect::<Vec<_>>(),
                );
                let stratum = Stratum {
                    exposure_contacts: &t.contacts,
                    receiver_rows: &band,
                    sender_receiver_type_pair: None,
                };
                let f = field_method_results(&t, &stratum, &expression, &inputs(&t));
                for m in [f.spatialdm_bivariate_moran, f.niches_contact_score] {
                    got.extend([m.statistic, m.p_value].map(f64::to_bits));
                }
            }
        }
        (got, t.field_methods.cached_strata())
    };
    let (kept, all) = read(usize::MAX);
    let (rebuilt, none) = read(0);
    assert_eq!(all, 3, "every stratum kept without a cap");
    assert_eq!(none, 0, "none kept under a cap of 0");
    assert_eq!(kept, rebuilt);
}

/// The geometry of a response form's cells that are not its stratum's own
/// (one receptor's responders) is kept only while the cache holds less
/// than half its cap; a stratum's own cells, which every pair reads, up to
/// the cap. With no receiver able to respond, nothing is built.
#[test]
fn a_receptor_s_responders_keep_to_half_the_cache() {
    let band = |t: &Tissue, lo: usize| {
        rows_of(
            &(0..t.n())
                .map(|i| (lo..lo + 10).contains(&(t.cell[i] % SIDE)))
                .collect::<Vec<_>>(),
        )
    };
    // its own strata read, then one receptor's responders, then another
    // stratum: how many it keeps, and how much one stratum held
    let read = |budget: usize| {
        let mut t = tissue(true);
        t.field_methods.keep_geometry_within(budget);
        let (l, r) = planted(&t);
        let y = signed_response(&t);
        let expression = PairExpression::new(&t, (&l, &r), SubunitCounts::default());
        let (first, second) = (band(&t, 0), band(&t, 12));
        let on = |receiver_rows| Stratum {
            exposure_contacts: &t.contacts,
            receiver_rows,
            sender_receiver_type_pair: None,
        };
        let (first, second) = (on(&first), on(&second));
        // with no receiver able to respond nothing is read, nor kept
        let none = response_form_results(&t, &first, &expression, (&y, &[]), &inputs(&t));
        assert_eq!(bits(none), bits(FieldMethodResults::NONE));
        assert_eq!(t.field_methods.cached_strata(), 0);
        field_method_results(&t, &first, &expression, &inputs(&t));
        let held = t.field_methods.cached_bytes();
        let half: Vec<u32> = (first.receiver_rows.iter().copied())
            .filter(|i| i % 2 == 0)
            .collect();
        response_form_results(&t, &first, &expression, (&y, &half), &inputs(&t));
        field_method_results(&t, &second, &expression, &inputs(&t));
        (t.field_methods.cached_strata(), held)
    };
    let (all, held) = read(usize::MAX);
    assert_eq!(all, 3, "every one kept without a cap");
    // a cap just under two strata: the responders find the cache at half
    // of it, the second stratum below it
    let (kept, _) = read(8 * (2 * held - 1));
    assert_eq!(kept, 2, "the responders not kept");
}
