//! `--propensity-coefficients`: each ligand's propensity of exposure, its
//! coefficients named by the confounder group they belong to, written beside
//! the table, and the same from shards merged.

use super::super::confounders::{Group, CONTACT_COUNT_COLS};
use super::super::link_community_scope::{shard_path, table_and_thresholds_paths};
use super::super::output::propensity_beside;
use super::super::pairs::Pair;
use super::super::pipeline::{ligand_names, merge, run};
use super::super::propensity_coefficients::{columns, PropensityCoefficients, PropensityFit};
use super::super::shard::Shard;
use super::super::{RunInputs, Settings};
use super::marginal_run::{
    test_tissue_contacts, test_tissue_row, with_test_tissue_inputs, TestRunChoices,
};
use super::{lra_path, manifest_in};
use legume_numeric::matrix::parquet::read_table_columns;
use std::path::Path;

fn group(name: &str, cols: std::ops::Range<usize>) -> Group {
    Group {
        name: name.into(),
        cols,
    }
}

fn named(cols: &[(&str, usize)]) -> Vec<(Box<str>, usize)> {
    cols.iter().map(|&(g, i)| (g.into(), i)).collect()
}

#[test]
fn the_columns_name_each_design_group_then_the_ligand_s_own() {
    let groups = [
        group("intercept", 0..1),
        group("section", 1..2),
        group("smooth@8", 2..5),
    ];
    let design = [
        ("intercept", 0),
        ("section", 0),
        ("smooth@8", 0),
        ("smooth@8", 1),
        ("smooth@8", 2),
    ];
    let own = [
        ("own ligand", 0),
        ("ligand niche", 0),
        ("stratum contact count", 1),
    ];
    let all: Vec<(&str, usize)> = design.iter().chain(&own).copied().collect();
    assert_eq!(columns(&groups, &own), named(&all));
}

fn fit(ligand: &str, tau: f64, own_threshold: bool, fold: usize, coef: &[f64]) -> PropensityFit {
    PropensityFit {
        ligand: ligand.into(),
        tau,
        own_threshold,
        fold,
        coef: coef.to_vec(),
    }
}

#[test]
fn a_fit_in_two_shards_is_kept_once_own_where_either_has_it() {
    let cols = named(&[("intercept", 0), ("own ligand", 0)]);
    let part = |fits| PropensityCoefficients {
        columns: cols.clone(),
        fits,
    };
    let a = part(vec![
        fit("L2", 1.0, false, 0, &[0.1, 0.2]),
        fit("L1", 2.0, false, 1, &[0.3, 0.4]),
    ]);
    let b = part(vec![
        fit("L1", 2.0, true, 1, &[0.3, 0.4]),
        fit("L1", 0.5, false, 0, &[0.5, 0.6]),
        fit("L1", 2.0, false, 0, &[0.7, 0.8]),
    ]);
    let merged = PropensityCoefficients::merge(vec![a, b]).unwrap();
    assert_eq!(merged.columns, cols);
    assert_eq!(
        merged.fits,
        vec![
            fit("L1", 0.5, false, 0, &[0.5, 0.6]),
            fit("L1", 2.0, false, 0, &[0.7, 0.8]),
            fit("L1", 2.0, true, 1, &[0.3, 0.4]),
            fit("L2", 1.0, false, 0, &[0.1, 0.2]),
        ],
        "sorted by ligand, threshold and fold; a fit two shards made once"
    );
    let other = PropensityCoefficients {
        columns: named(&[("intercept", 0)]),
        fits: Vec::new(),
    };
    assert!(PropensityCoefficients::merge(vec![part(Vec::new()), other]).is_err());
}

fn pair(ligand: &str, receptor: &str, genes: &[usize]) -> Pair {
    Pair {
        ligand: ligand.into(),
        receptor: receptor.into(),
        ligand_genes: genes.to_vec(),
        receptor_genes: vec![9],
        targets: Vec::new(),
        n_removed: 0,
    }
}

/// Pairs whose ligands name one gene otherwise share one propensity: each
/// name gets its fits, once.
#[test]
fn a_shared_ligand_is_named_by_each_of_its_pairs_names() {
    let pairs = [
        pair("L1", "R1", &[0]),
        pair("L1", "R2", &[0]),
        pair("Lig1", "R3", &[0]),
        pair("L2", "R1", &[1]),
    ];
    assert_eq!(ligand_names(&pairs, &[0, 1, 2]), ["L1", "Lig1"]);
    assert_eq!(ligand_names(&pairs, &[3]), ["L2"]);
}

/// `pinto lra` on the test tissue as `choices` ask, writing the propensity
/// coefficients when `coefficients`.
fn run_asking(
    dir: &Path,
    out: &str,
    manifest: &Path,
    choices: &TestRunChoices<'_>,
    coefficients: bool,
) {
    with_test_tissue_inputs(dir, out, manifest, choices, |inp| {
        run(&RunInputs {
            settings: Settings {
                propensity_coefficients: coefficients,
                ..inp.settings.clone()
            },
            ..*inp
        })
    })
    .unwrap();
}

/// A propensity table as read: each row's ligand, group, threshold, own
/// flag, fold, index and coefficient.
struct Read {
    ligand: Vec<Box<str>>,
    group: Vec<Box<str>>,
    tau: Vec<f64>,
    own: Vec<f64>,
    fold: Vec<f64>,
    index: Vec<f64>,
    coefficient: Vec<f64>,
}

fn read(path: &str) -> Read {
    let (mut s, mut x) = read_table_columns(
        path,
        &["ligand", "group"],
        &["tau", "own_threshold", "fold", "index", "coefficient"],
    )
    .unwrap();
    let mut x = x.drain(..);
    let mut s = s.drain(..);
    let mut next = || x.next().unwrap();
    Read {
        ligand: s.next().unwrap(),
        group: s.next().unwrap(),
        tau: next(),
        own: next(),
        fold: next(),
        index: next(),
        coefficient: next(),
    }
}

impl Read {
    /// Each fit's rows: a run of one ligand, threshold and fold.
    fn fits(&self) -> Vec<std::ops::Range<usize>> {
        let key = |r: usize| {
            (
                &self.ligand[r],
                self.tau[r].to_bits(),
                self.fold[r] as usize,
            )
        };
        let mut out: Vec<std::ops::Range<usize>> = Vec::new();
        for r in 0..self.ligand.len() {
            match out.last_mut() {
                Some(f) if key(f.start) == key(r) => f.end = r + 1,
                _ => out.push(r..r + 1),
            }
        }
        out
    }

    fn columns(&self, rows: std::ops::Range<usize>) -> Vec<(&str, usize)> {
        rows.map(|r| (&*self.group[r], self.index[r] as usize))
            .collect()
    }
}

fn choices(shard: Option<Shard>) -> TestRunChoices<'static> {
    TestRunChoices {
        only: &[],
        shard,
        link_community: None,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    }
}

/// Every fit of the full design: the design's groups in order, then the
/// ligand's own columns, each coefficient finite; sorted by ligand,
/// threshold and fold, every fold of a threshold there, and every ligand of
/// the table fitted at its pairs' own threshold. Shards merged write the
/// same table; a run that does not ask leaves none, and a merge refuses
/// shards of which only some kept their coefficients.
#[test]
fn a_run_writes_its_propensity_coefficients_and_its_shards_merge_to_them() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = manifest_in(dir.path());
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let whole = at("whole");
    run_asking(dir.path(), &whole, &manifest, &choices(None), true);
    let path = propensity_beside(&lra_path(&whole));
    let t = read(&path);
    let fits = t.fits();
    assert!(!fits.is_empty());
    let first = t.columns(fits[0].clone());
    assert_eq!(first[0], ("intercept", 0));
    assert_eq!(
        first[first.len() - 2..],
        [("own ligand", 0), ("ligand niche", 0)],
        "the marginal run's own columns: no stratum count"
    );
    for g in ["section", "identity", "cell type", "depth", "contact count"] {
        assert!(first.iter().any(|&(n, _)| n == g), "{g}: {first:?}");
    }
    for f in &fits {
        assert_eq!(t.columns(f.clone()), first, "every fit on the full design");
        assert!(f.clone().all(|r| t.own[r] == t.own[f.start]));
    }
    assert!(t.coefficient.iter().all(|c| c.is_finite()));
    assert!(t.coefficient.iter().any(|&c| c != 0.0));
    let keys: Vec<(&str, f64, usize)> = fits
        .iter()
        .map(|f| {
            (
                &*t.ligand[f.start],
                t.tau[f.start],
                t.fold[f.start] as usize,
            )
        })
        .collect();
    assert!(
        keys.windows(2)
            .all(|w| (w[0].0, w[0].1, w[0].2) < (w[1].0, w[1].1, w[1].2)),
        "sorted, each fit once: {keys:?}"
    );
    let folds = |l: &str, tau: f64| keys.iter().filter(|k| k.0 == l && k.1 == tau).count();
    assert!(
        keys.iter().all(|k| folds(k.0, k.1) > 1),
        "every fold of a threshold"
    );

    let (s, x) = read_table_columns(&lra_path(&whole), &["ligand"], &["effect_dr"]).unwrap();
    let estimated: std::collections::BTreeSet<&str> = (s[0].iter().zip(&x[0]))
        .filter(|(_, e)| e.is_finite())
        .map(|(l, _)| &**l)
        .collect();
    assert!(!estimated.is_empty());
    for l in estimated {
        assert!(
            (0..t.ligand.len()).any(|r| &*t.ligand[r] == l && t.own[r] == 1.0),
            "{l}: fitted at a pair's own threshold"
        );
    }

    let shard_files = |asks: [bool; 2]| -> Vec<String> {
        (0..2)
            .map(|index| {
                let s = Shard { index, count: 2 };
                let out = at(&format!("shard{index}/o"));
                run_asking(dir.path(), &out, &manifest, &choices(Some(s)), asks[index]);
                shard_path(&out, s, None)
            })
            .collect()
    };
    let merged = at("merged");
    merge(&shard_files([true, true]), &merged).unwrap();
    assert_eq!(
        std::fs::read(&path).unwrap(),
        std::fs::read(propensity_beside(&lra_path(&merged))).unwrap(),
        "a fit is the same in a shard as in the whole run"
    );
    let e = merge(&shard_files([true, false]), &at("mixed")).unwrap_err();
    assert!(e.to_string().contains("another run"), "{e}");

    run_asking(dir.path(), &whole, &manifest, &choices(None), false);
    assert!(
        !Path::new(&path).exists(),
        "an earlier run's coefficients are not this table's"
    );
}

/// A link community's own count of its exposure contacts enters every
/// propensity after the ligand's own columns.
#[test]
fn a_link_community_s_propensity_carries_its_contact_count() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = manifest_in(dir.path());
    let communities: Vec<i64> = test_tissue_contacts()
        .iter()
        .map(|&(i, j)| 1 + i64::from(test_tissue_row(i) >= 12 || test_tissue_row(j) >= 12))
        .collect();
    let out = dir.path().join("lc").to_string_lossy().into_owned();
    let choices = TestRunChoices {
        link_community: Some((1, &communities)),
        ..choices(None)
    };
    run_asking(dir.path(), &out, &manifest, &choices, true);
    let (table, _) = table_and_thresholds_paths(&out, &[], Some(1));
    let t = read(&propensity_beside(&table));
    let fits = t.fits();
    assert!(!fits.is_empty());
    let cols = t.columns(fits[0].clone());
    let own: Vec<(&str, usize)> = [("own ligand", 0), ("ligand niche", 0)]
        .into_iter()
        .chain((0..CONTACT_COUNT_COLS).map(|i| ("stratum contact count", i)))
        .collect();
    assert_eq!(cols[cols.len() - own.len()..], own[..]);
}
