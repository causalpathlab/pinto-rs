//! The field methods against the published tools' own output on one
//! synthetic fixture: 150 cells on two sections, three cell types and an
//! `unassigned` label, a ligand (GENE1), a receptor (GENE2), a two-subunit
//! receptor complex (GENE3, GENE4) and a rare ligand (GENE5), all built from
//! integer formulas. The expected values were computed by the tools from the
//! same formulas: CellPhoneDB 5.0.1's statistical analysis (its own helper
//! functions, in the order its method calls them, on its float32 cast of
//! the expression; 20,000 shuffles for p).

use crate::lr_activity::ligand_effect::field_methods::cellphonedb::{
    cluster_pairs, smallest_p, ClusterPair,
};

const N: usize = 150;

/// Each cell's label code: CT1, CT2, CT3 (0, 1, 2) and `unassigned` (3).
fn cell_type(i: usize) -> u32 {
    let k = (i * 7 + i / 5) % 10;
    if k == 9 {
        3
    } else {
        (k % 3) as u32
    }
}

fn size_factor(i: usize) -> f64 {
    0.75 + (i % 5) as f64 * 0.125
}

fn count(g: usize, i: usize) -> f64 {
    let t = cell_type(i);
    let h = (i * 131 + g * 71) % 97;
    let c = match g {
        0 if (t == 0 && h < 60) || h < 8 => h % 6 + 1,
        1 if (t == 2 && h < 55) || h < 12 => h % 4 + 1,
        2 if h < 45 => h % 3 + 1,
        3 if (t >= 1 && h < 50) || h < 6 => h % 5 + 1,
        4 if h < 7 => 1,
        0..=4 => 0,
        _ => unreachable!(),
    };
    c as f64
}

/// `log1p(count / sf)`, the expression both tools were given.
fn expression(g: usize) -> Vec<f64> {
    (0..N)
        .map(|i| (count(g, i) / size_factor(i)).ln_1p())
        .collect()
}

/// CellPhoneDB 5.0.1 on the fixture: (ligand, receptor, sender, receiver,
/// mean, passed the detection rule, p at 20,000 shuffles).
const CELLPHONEDB: [(&str, &str, u32, u32, f64, bool, f64); 48] = [
    ("GENE1", "GENE2", 0, 0, 4.763910174e-01, true, 0.00220),
    ("GENE1", "GENE2", 0, 1, 4.934235215e-01, true, 0.00345),
    ("GENE1", "GENE2", 0, 2, 7.722499371e-01, true, 0.00000),
    ("GENE1", "GENE2", 0, 3, 5.553323030e-01, true, 0.01190),
    ("GENE1", "GENE2", 1, 0, 1.092245206e-01, false, 1.00000),
    ("GENE1", "GENE2", 1, 1, 1.262570024e-01, false, 1.00000),
    ("GENE1", "GENE2", 1, 2, 4.050834477e-01, false, 1.00000),
    ("GENE1", "GENE2", 1, 3, 1.881658137e-01, false, 1.00000),
    ("GENE1", "GENE2", 2, 0, 1.365114450e-01, true, 0.99995),
    ("GENE1", "GENE2", 2, 1, 1.535439193e-01, true, 1.00000),
    ("GENE1", "GENE2", 2, 2, 4.323703647e-01, true, 0.02500),
    ("GENE1", "GENE2", 2, 3, 2.154527307e-01, true, 0.92245),
    ("GENE1", "GENE2", 3, 0, 1.042646617e-01, false, 1.00000),
    ("GENE1", "GENE2", 3, 1, 1.212971509e-01, false, 1.00000),
    ("GENE1", "GENE2", 3, 2, 4.001235962e-01, false, 1.00000),
    ("GENE1", "GENE2", 3, 3, 1.832059473e-01, false, 1.00000),
    (
        "GENE1",
        "GENE3_GENE4",
        0,
        0,
        4.547074437e-01,
        false,
        1.00000,
    ),
    ("GENE1", "GENE3_GENE4", 0, 1, 6.711673141e-01, true, 0.00000),
    ("GENE1", "GENE3_GENE4", 0, 2, 6.309194565e-01, true, 0.00000),
    ("GENE1", "GENE3_GENE4", 0, 3, 6.882225275e-01, true, 0.00000),
    (
        "GENE1",
        "GENE3_GENE4",
        1,
        0,
        8.754091710e-02,
        false,
        1.00000,
    ),
    (
        "GENE1",
        "GENE3_GENE4",
        1,
        1,
        3.040007949e-01,
        false,
        1.00000,
    ),
    (
        "GENE1",
        "GENE3_GENE4",
        1,
        2,
        2.637529075e-01,
        false,
        1.00000,
    ),
    (
        "GENE1",
        "GENE3_GENE4",
        1,
        3,
        3.210560083e-01,
        false,
        1.00000,
    ),
    (
        "GENE1",
        "GENE3_GENE4",
        2,
        0,
        1.148278341e-01,
        false,
        1.00000,
    ),
    ("GENE1", "GENE3_GENE4", 2, 1, 3.312877119e-01, true, 0.83610),
    ("GENE1", "GENE3_GENE4", 2, 2, 2.910398245e-01, true, 0.98835),
    ("GENE1", "GENE3_GENE4", 2, 3, 3.483429253e-01, true, 0.53485),
    (
        "GENE1",
        "GENE3_GENE4",
        3,
        0,
        8.258105814e-02,
        false,
        1.00000,
    ),
    (
        "GENE1",
        "GENE3_GENE4",
        3,
        1,
        2.990409434e-01,
        false,
        1.00000,
    ),
    (
        "GENE1",
        "GENE3_GENE4",
        3,
        2,
        2.587930560e-01,
        false,
        1.00000,
    ),
    (
        "GENE1",
        "GENE3_GENE4",
        3,
        3,
        3.160961568e-01,
        false,
        1.00000,
    ),
    ("GENE5", "GENE2", 0, 0, 7.625970244e-02, false, 1.00000),
    ("GENE5", "GENE2", 0, 1, 9.329219162e-02, false, 1.00000),
    ("GENE5", "GENE2", 0, 2, 3.721186221e-01, false, 1.00000),
    ("GENE5", "GENE2", 0, 3, 1.552009881e-01, false, 1.00000),
    ("GENE5", "GENE2", 1, 0, 9.498463571e-02, false, 1.00000),
    ("GENE5", "GENE2", 1, 1, 1.120171249e-01, false, 1.00000),
    ("GENE5", "GENE2", 1, 2, 3.908435702e-01, false, 1.00000),
    ("GENE5", "GENE2", 1, 3, 1.739259213e-01, false, 1.00000),
    ("GENE5", "GENE2", 2, 0, 8.508571982e-02, false, 1.00000),
    ("GENE5", "GENE2", 2, 1, 1.021182090e-01, false, 1.00000),
    ("GENE5", "GENE2", 2, 2, 3.809446692e-01, false, 1.00000),
    ("GENE5", "GENE2", 2, 3, 1.640270054e-01, false, 1.00000),
    ("GENE5", "GENE2", 3, 0, 1.146949232e-01, true, 0.60985),
    ("GENE5", "GENE2", 3, 1, 1.317274123e-01, true, 0.59510),
    ("GENE5", "GENE2", 3, 2, 4.105538726e-01, true, 0.00000),
    ("GENE5", "GENE2", 3, 3, 1.936362088e-01, true, 0.31530),
];

/// The fixture's genes by name, each a list of subunits.
fn genes() -> Vec<(&'static str, Vec<Vec<f64>>)> {
    vec![
        ("GENE1", vec![expression(0)]),
        ("GENE2", vec![expression(1)]),
        ("GENE3_GENE4", vec![expression(2), expression(3)]),
        ("GENE5", vec![expression(4)]),
    ]
}

fn cellphonedb_on_fixture(ligand: &str, receptor: &str, shuffles: usize) -> Vec<ClusterPair> {
    let genes = genes();
    let find = |name: &str| -> Vec<&[f64]> {
        let (_, g) = genes.iter().find(|(n, _)| *n == name).unwrap();
        g.iter().map(Vec::as_slice).collect()
    };
    let (l, r) = (find(ligand), find(receptor));
    let codes: Vec<u32> = (0..N).map(cell_type).collect();
    let cells: Vec<usize> = (0..N).collect();
    cluster_pairs(&codes, 4, &cells, (&l, &r, 0.0), |_, _| true, shuffles, 5).unwrap()
}

/// Every cluster pair's mean equals CellPhoneDB's (to its float32), its
/// detection rule the same, and its p within the two runs' permutation
/// noise (four SEs of their difference, and a shuffle's worth either side).
#[test]
fn cellphonedb_matches_cellphonedb() {
    let shuffles = 20_000;
    for (ligand, receptor) in [
        ("GENE1", "GENE2"),
        ("GENE1", "GENE3_GENE4"),
        ("GENE5", "GENE2"),
    ] {
        let mine = cellphonedb_on_fixture(ligand, receptor, shuffles);
        let theirs: Vec<_> = CELLPHONEDB
            .iter()
            .filter(|r| r.0 == ligand && r.1 == receptor)
            .collect();
        assert_eq!(mine.len(), theirs.len(), "{ligand} {receptor}");
        for (m, &&(_, _, s, t, mean, passed, p)) in mine.iter().zip(&theirs) {
            let at = format!("{ligand} {receptor} {s}→{t}");
            assert_eq!((m.sender, m.receiver), (s, t), "{at}");
            assert!(
                (m.mean - mean).abs() <= 1e-6 * mean.max(1e-3),
                "{at}: mean {} vs {mean}",
                m.mean
            );
            assert_eq!(m.passed, passed, "{at}");
            let pooled = (m.p + p) / 2.0;
            let tol = 4.0 * (pooled * (1.0 - pooled) * 2.0 / shuffles as f64).sqrt()
                + 1.0 / shuffles as f64;
            assert!(
                (m.p - p).abs() <= tol,
                "{at}: p {} vs {p} (± {tol:.5})",
                m.p
            );
        }
    }
}

/// The stratum's one number: the smallest p, the larger mean among equal
/// p, and how many pairs passed. GENE1 → GENE3_GENE4 has three pairs at
/// p = 0; the largest mean among them is CT1 → unassigned's.
#[test]
fn the_smallest_p_breaks_ties_by_the_mean() {
    let pairs = cellphonedb_on_fixture("GENE1", "GENE3_GENE4", 1000);
    let (mean, p, passed) = smallest_p(&pairs).unwrap();
    assert_eq!(p, 0.0);
    assert!((mean - 6.882225275e-01).abs() < 1e-6);
    assert_eq!(passed, 6);
    assert_eq!(smallest_p(&[]), None);
}

/// An interaction whose receptor is zero on every cell is not tested.
#[test]
fn an_unexpressed_gene_is_not_tested() {
    let zero = vec![0.0; N];
    let l = expression(0);
    let codes: Vec<u32> = (0..N).map(cell_type).collect();
    let cells: Vec<usize> = (0..N).collect();
    let none = cluster_pairs(
        &codes,
        4,
        &cells,
        (&[&l], &[&zero], 0.0),
        |_, _| true,
        10,
        1,
    );
    assert!(none.is_none());
}

/// The shuffled p against every relabelling of seven cells (three of
/// cluster 0, four of cluster 1) enumerated: the share of the 35 whose mean
/// exceeds the real one.
#[test]
fn the_shuffles_draw_every_relabelling_alike() {
    let l = [2.0, 0.0, 1.5, 0.3, 0.0, 0.7, 0.2];
    let r = [0.0, 1.2, 0.4, 0.0, 2.2, 0.9, 0.1];
    let codes = [0u32, 0, 0, 1, 1, 1, 1];
    let cells: Vec<usize> = (0..7).collect();
    let mean_of = |labels: &[u32], x: &[f64], c: u32| {
        let v: Vec<f64> = (0..7).filter(|&i| labels[i] == c).map(|i| x[i]).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let pair = |labels: &[u32]| {
        let (a, b) = (mean_of(labels, &l, 0), mean_of(labels, &r, 1));
        if a > 0.0 && b > 0.0 {
            (a + b) / 2.0
        } else {
            0.0
        }
    };
    let real = pair(&codes);
    let mut greater = 0;
    let mut total = 0;
    for mask in 0u32..128 {
        if mask.count_ones() != 3 {
            continue;
        }
        let labels: Vec<u32> = (0..7).map(|i| u32::from(mask >> i & 1 == 0)).collect();
        total += 1;
        greater += usize::from(pair(&labels) > real);
    }
    let exact = greater as f64 / total as f64;
    let shuffles = 200_000;
    let got = cluster_pairs(
        &codes,
        2,
        &cells,
        (&[&l], &[&r], 0.0),
        |a, b| (a, b) == (0, 1),
        shuffles,
        3,
    )
    .unwrap();
    let se = (exact * (1.0 - exact) / shuffles as f64).sqrt();
    assert!(
        (got[0].p - exact).abs() < 4.0 * se,
        "p {} vs exact {exact}",
        got[0].p
    );
}

/// CellPhoneDB's detection rule is strict: a ligand detected in exactly a
/// tenth of its cluster's cells is not tested; in two of ten, it is.
#[test]
fn a_share_of_exactly_the_threshold_is_not_tested() {
    let codes = [0u32; 10]
        .iter()
        .chain(&[1u32; 10])
        .copied()
        .collect::<Vec<_>>();
    let cells: Vec<usize> = (0..20).collect();
    let r: Vec<f64> = (0..20).map(|i| if i >= 10 { 1.0 } else { 0.0 }).collect();
    let passed = |detected: usize| {
        let l: Vec<f64> = (0..20).map(|i| f64::from(u8::from(i < detected))).collect();
        cluster_pairs(
            &codes,
            2,
            &cells,
            (&[&l], &[&r], 0.0),
            |a, b| (a, b) == (0, 1),
            10,
            1,
        )
        .unwrap()[0]
            .passed
    };
    assert!(!passed(1));
    assert!(passed(2));
}

// * SpatialDM

use crate::lr_activity::ligand_effect::field_methods::spatialdm::{
    global_test, subunit_mean, Kernel, WeightOpts, Weights,
};

/// SpatialDM 0.3.1 on the fixture (sections 1000 units apart, one weight
/// matrix): (configuration, ligand, receptor, I, z, p).
const SPATIALDM: [(&str, &str, &str, f64, f64, f64); 12] = [
    (
        "secreted",
        "GENE1",
        "GENE2",
        -2.580117047897e-02,
        -1.129767369688e+00,
        8.707128694723e-01,
    ),
    (
        "secreted",
        "GENE1",
        "GENE3_GENE4",
        -3.363867267596e-02,
        -1.472951577135e+00,
        9.296179534307e-01,
    ),
    (
        "secreted",
        "GENE5",
        "GENE2",
        5.352759465623e-03,
        2.343836682518e-01,
        4.073435682064e-01,
    ),
    (
        "contact",
        "GENE1",
        "GENE2",
        -6.700227376481e-02,
        -2.037393692413e+00,
        9.791946972729e-01,
    ),
    (
        "contact",
        "GENE1",
        "GENE3_GENE4",
        -4.643934417827e-02,
        -1.412119642995e+00,
        9.210426320565e-01,
    ),
    (
        "contact",
        "GENE5",
        "GENE2",
        1.956733240964e-03,
        5.950001005739e-02,
        4.762769287342e-01,
    ),
    (
        "secreted_capped_single",
        "GENE1",
        "GENE2",
        -1.094698910893e-03,
        -9.994531874699e-02,
        5.398061313550e-01,
    ),
    (
        "secreted_capped_single",
        "GENE1",
        "GENE3_GENE4",
        1.674697498905e-03,
        1.528988232904e-01,
        4.392390319387e-01,
    ),
    (
        "secreted_capped_single",
        "GENE5",
        "GENE2",
        8.948058161874e-03,
        8.169520552691e-01,
        2.069779138813e-01,
    ),
    (
        "contact_single",
        "GENE1",
        "GENE2",
        -3.747664071095e-02,
        -1.064267332332e+00,
        8.563961938307e-01,
    ),
    (
        "contact_single",
        "GENE1",
        "GENE3_GENE4",
        5.699253818958e-02,
        1.618482751687e+00,
        5.277930051733e-02,
    ),
    (
        "contact_single",
        "GENE5",
        "GENE2",
        5.253797703745e-02,
        1.491981447830e+00,
        6.785200446487e-02,
    ),
];

fn section(i: usize) -> u32 {
    u32::from(i >= 90)
}

/// A grid of 10 (section 0) and 8 (section 1) columns, each cell jittered
/// by a quadratic, so no two of a cell's neighbours tie at the nearest
/// neighbour counts the kernels read (6 and 40).
fn coords(i: usize) -> (f64, f64) {
    let (j, side) = if i < 90 { (i, 10) } else { (i - 90, 8) };
    let jx = ((j * j) as f64 * 0.6180339887) % 1.0;
    let jy = ((j * j) as f64 * 0.4142135623 + j as f64 * 0.31) % 1.0;
    ((j % side) as f64 + 0.3 * jx, (j / side) as f64 + 0.3 * jy)
}

/// Every cell's coordinates and section.
fn layout() -> (Vec<(f64, f64)>, Vec<u32>) {
    ((0..N).map(coords).collect(), (0..N).map(section).collect())
}

/// The gene or complex `name` over every cell, its subunits combined as a
/// method combines them (`combine`: SpatialDM's mean, NICHES's product).
fn gene_as(name: &str, combine: fn(&[&[f64]], &[usize]) -> Vec<f64>) -> Vec<f64> {
    let genes = genes();
    let (_, g) = genes.iter().find(|(n, _)| *n == name).unwrap();
    let parts: Vec<&[f64]> = g.iter().map(Vec::as_slice).collect();
    combine(&parts, &(0..N).collect::<Vec<_>>())
}

/// SpatialDM's I, z and p under each of its kernels, with and without the
/// diagonal, and with the secreted kernel's neighbours capped below the
/// cells within its cutoff, equal SpatialDM's to floating point.
#[test]
fn spatialdm_matches_spatialdm() {
    let (points, group) = layout();
    let value = |name: &str| gene_as(name, subunit_mean);
    for &(config, ligand, receptor, i, z, p) in &SPATIALDM {
        let opts = match config {
            "secreted" => WeightOpts::new(Kernel::Secreted, 1.2, false),
            "contact" => WeightOpts::new(Kernel::Contact, 1.2, false),
            "secreted_capped_single" => WeightOpts {
                neighbors: 40,
                ..WeightOpts::new(Kernel::Secreted, 4.0, true)
            },
            "contact_single" => WeightOpts::new(Kernel::Contact, 1.2, true),
            _ => unreachable!(),
        };
        let w = Weights::new(&points, &group, opts);
        let (mi, mz, mp) = global_test(&w, &value(ligand), &value(receptor)).unwrap();
        let at = format!("{config} {ligand} {receptor}");
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1e-6);
        assert!(close(mi, i), "{at}: I {mi:e} vs {i:e}");
        assert!(close(mz, z), "{at}: z {mz:e} vs {z:e}");
        assert!(close(mp, p), "{at}: p {mp:e} vs {p:e}");
    }
}

/// A pair whose receptor is zero on every cell is not tested; a constant
/// non-zero one is, with p = 1 (SpatialDM's NaN read as 1).
#[test]
fn spatialdm_skips_an_unexpressed_gene() {
    let points: Vec<(f64, f64)> = (0..N).map(coords).collect();
    let w = Weights::new(
        &points,
        &vec![0; N],
        WeightOpts::new(Kernel::Contact, 1.2, false),
    );
    let l = expression(0);
    assert!(global_test(&w, &l, &vec![0.0; N]).is_none());
    let (i, _, p) = global_test(&w, &l, &vec![1.0; N]).unwrap();
    assert!(i.is_nan());
    assert_eq!(p, 1.0);
}

// * NICHES

use crate::lr_activity::ligand_effect::field_methods::niches::{
    neighborhood_to_cell, subunit_product, Neighbourhoods, K,
};

/// NICHES's NeighborhoodToCell on the fixture (its `ComputeEdgelist` at
/// k = 4 and `RunNeighborhoodToCell` at `blend = "mean"`, sections 1000
/// units apart): (ligand, receptor, mean over cells, sum of squares, sum
/// weighted by row + 1, cells above 0).
const NICHES: [(&str, &str, f64, f64, f64, usize); 3] = [
    (
        "GENE1",
        "GENE2",
        9.431249732737317e-02,
        9.651352381767303e+00,
        9.588941685895129e+02,
        29,
    ),
    (
        "GENE1",
        "GENE3_GENE4",
        6.485313331885155e-02,
        8.840775618744026e+00,
        8.590710182887705e+02,
        20,
    ),
    (
        "GENE5",
        "GENE2",
        2.057117549649166e-02,
        8.010238627924329e-01,
        2.733429589699072e+02,
        15,
    ),
];

/// Every cell's NeighborhoodToCell value equals NICHES's: their mean, sum
/// of squares and row-weighted sum to floating point, and the same cells
/// above 0.
#[test]
fn niches_matches_niches() {
    let (points, group) = layout();
    let n = Neighbourhoods::new(&points, &group, K);
    let value = |name: &str| gene_as(name, subunit_product);
    for &(ligand, receptor, mean, squares, weighted, above) in &NICHES {
        let v = neighborhood_to_cell(&n, &value(ligand), &value(receptor));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1e-6);
        let at = format!("{ligand} {receptor}");
        assert!(close(v.iter().sum::<f64>() / N as f64, mean), "{at}: mean");
        assert!(
            close(v.iter().map(|x| x * x).sum(), squares),
            "{at}: squares"
        );
        let w: f64 = v.iter().enumerate().map(|(i, x)| (i + 1) as f64 * x).sum();
        assert!(close(w, weighted), "{at}: weighted {w} vs {weighted}");
        assert_eq!(v.iter().filter(|&&x| x > 0.0).count(), above, "{at}");
    }
}
