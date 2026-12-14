//! `pinto lra --marginal-only` from data to tables: the contact-effect
//! pipeline on a small tissue with named cell types, in full and with
//! `--only`, every method on every table line, and the run's record in the
//! manifest.

use super::super::field_methods::response_column;
use super::super::output::thresholds_beside;
use super::super::pipeline::merge;
use super::super::pipeline::run;
use super::super::reference::{with_test_root, write_empty_reference, Species};
use super::super::shard::Shard;
use super::super::tissue::ALL_SECTIONS;
use super::super::{RunInputs, Settings};
use super::lra_path;
use super::stratum_kind::{assert_every_line_names_its_stratum_kind, kind_set};
use super::{lattice_contacts, type_names};
use crate::lr_activity::args::{ReferenceSpecies, RegionJackknife};
use crate::lr_activity::recorded;
use crate::test_support::{numbered, sparse_vec};
use crate::util::common::*;
use crate::util::feature_axis::FeatureAxis;
use crate::util::metadata::PintoMetadata;
use legume_numeric::matrix::parquet::read_table_columns;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Poisson};
use std::path::Path;

/// Cells per side of each of the two sections.
const SIDE: usize = 20;
const SECTIONS: usize = 2;
const IDENTITY_GENES: usize = 30;
const TARGETS: usize = 8;

fn gene(g: usize) -> Box<str> {
    format!("GENE{}", g + 1).into()
}

/// GENE1 and GENE3 the ligands, GENE2 their receptor, GENE4 to GENE11 the
/// targets, the rest the receivers' identity.
fn n_genes() -> usize {
    3 + TARGETS + IDENTITY_GENES
}

/// A cell's row and column within its section.
fn place(c: usize) -> (usize, usize) {
    let i = c % (SIDE * SIDE);
    (i / SIDE, i % SIDE)
}

/// The identity group (by rows), which the identity genes and the
/// receptor follow, and the cell type (by columns), which nothing follows.
fn group(c: usize) -> usize {
    place(c).0 / 7
}

fn type_code(c: usize) -> u32 {
    (place(c).1 / 7) as u32
}

/// Counts per gene and cell: the identity genes high in their group, the
/// receptor rare in the last group, ligands and targets everywhere.
fn triplets(n: usize) -> Vec<(u64, u64, f32)> {
    let mut rng = SmallRng::seed_from_u64(5);
    let mut out = Vec::new();
    for c in 0..n {
        for g in 0..n_genes() {
            let rate = match g {
                0 | 2 => 0.4,
                1 if group(c) == 2 => 0.02,
                1 => 0.8,
                g if g < 3 + TARGETS => 1.0,
                g => 0.3 + 2.0 * f64::from(u8::from((g - 3 - TARGETS) % 3 == group(c))),
            };
            let x = Poisson::new(rate).unwrap().sample(&mut rng);
            if x > 0.0 {
                out.push((g as u64, c as u64, x as f32));
            }
        }
    }
    out
}

fn data(dir: &Path, n: usize) -> SparseIoVec {
    let rows: Vec<Box<str>> = (0..n_genes()).map(gene).collect();
    sparse_vec(dir, "d", &rows, &numbered("c", n), &triplets(n))
}

/// The pair file and the receptor's program, beside an empty reference.
fn reference_and_files(dir: &Path) -> (String, String) {
    write_empty_reference(&dir.join("reference"), Species::Human).unwrap();
    let pairs = dir.join("pairs.tsv");
    std::fs::write(&pairs, "ligand\treceptor\nGENE1\tGENE2\nGENE3\tGENE2\n").unwrap();
    let targets = dir.join("targets.tsv");
    let mut t = String::from("receptor\ttarget\tweight\n");
    for g in 3..3 + TARGETS {
        t += &format!("GENE2\t{}\t1\n", gene(g));
    }
    std::fs::write(&targets, t).unwrap();
    let s = |p: &Path| p.to_string_lossy().into_owned();
    (s(&pairs), s(&targets))
}

/// `pinto lra` on the whole tissue with `only` (and `shard`) into `out`, the
/// run's manifest at `manifest`.
fn marginal_run(dir: &Path, out: &str, manifest: &Path, only: &[Box<str>], shard: Option<Shard>) {
    run_on_the_test_tissue(
        dir,
        out,
        manifest,
        &TestRunChoices {
            only,
            shard,
            link_community: None,
            null_permutations: 0,
            tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
        },
    );
}

/// What a run on the test tissue is asked for.
pub(super) struct TestRunChoices<'a> {
    pub only: &'a [Box<str>],
    pub shard: Option<Shard>,
    /// `--link-community K` and each contact's community, aligned with
    /// [`test_tissue_contacts`].
    pub link_community: Option<(i64, &'a [i64])>,
    /// `--null-permutations`.
    pub null_permutations: u32,
    /// `--tile-width`.
    pub tile_width: f64,
}

/// The test tissue's contacts: two [`SIDE`]-square lattices.
pub(super) fn test_tissue_contacts() -> Vec<(usize, usize)> {
    lattice_contacts(SIDE, SECTIONS)
}

/// A cell's row within its section of the test tissue.
pub(super) fn test_tissue_row(c: usize) -> usize {
    place(c).0
}

/// `pinto lra` on the test tissue into `out`, the run's manifest at
/// `manifest`, as `choices` ask.
pub(super) fn run_on_the_test_tissue(
    dir: &Path,
    out: &str,
    manifest: &Path,
    choices: &TestRunChoices<'_>,
) {
    with_test_tissue_inputs(dir, out, manifest, choices, run).unwrap();
}

/// `f` on the test tissue's inputs to `pinto lra` into `out` (the run's
/// manifest at `manifest`) as `choices` ask, under the test reference.
pub(super) fn with_test_tissue_inputs<R>(
    dir: &Path,
    out: &str,
    manifest: &Path,
    choices: &TestRunChoices<'_>,
    f: impl FnOnce(&RunInputs<'_>) -> R,
) -> R {
    let TestRunChoices {
        only,
        shard,
        link_community,
        null_permutations,
        tile_width,
    } = *choices;
    let n = SECTIONS * SIDE * SIDE;
    let data = data(dir, n);
    let axis =
        FeatureAxis::resolve_or_identity(&(0..n_genes()).map(gene).collect::<Vec<_>>()).unwrap();
    let (pairs_file, targets_file) = reference_and_files(dir);
    let targets = [targets_file.into_boxed_str()];
    let coords: Vec<Option<(f32, f32)>> = (0..n)
        .map(|c| {
            let (r, col) = place(c);
            let shift = (c / (SIDE * SIDE) * 10 * SIDE) as f32;
            Some((col as f32 * 10.0 + shift, r as f32 * 10.0))
        })
        .collect();
    let section: Vec<Box<str>> = (0..n)
        .map(|c| format!("s{}", c / (SIDE * SIDE)).into())
        .collect();
    let codes: Vec<u32> = (0..n).map(type_code).collect();
    let names = type_names();
    let pairs = test_tissue_contacts();
    with_test_root(&dir.join("reference"), || {
        f(&RunInputs {
            settings: Settings {
                out,
                manifest,
                from_run: true,
                lr_pairs: Some(&pairs_file),
                targets: &targets,
                species: ReferenceSpecies::Human,
                seed: 7,
                only,
                shard,
                link_community: link_community.map(|(k, _)| k),
                min_receivers:
                    crate::lr_activity::ligand_effect::link_community_scope::MIN_RECEIVERS,
                cell_types: Some("ct.tsv"),
                region: None,
                plant_region: None,
                plant_link_communities: None,
                plant_cell_types: None,
                cell_type_stratum: None,
                effect_sign_mix: 0.0,
                simulate_export: None,
                reference_data: None,
                reference_data_labels: None,
                region_jackknife: RegionJackknife::NoRefit,
                tile_width,
                abf_prior_scale: crate::lr_activity::ligand_effect::ABF_PRIOR_SCALE,
                curve_quantiles: Default::default(),
                null_permutations,
                propensity_coefficients: false,
                // both forms, so every test reads the published methods
                // and their response form alike
                field_methods: crate::lr_activity::ligand_effect::FieldMethodOptions {
                    read: crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
                    ..Default::default()
                },
                memory_budget: None,
            },
            data: &data,
            axis: &axis,
            pairs: &pairs,
            cell_section: &section,
            coords: &coords,
            cell_type: Some((&codes, &names)),
            region: None,
            link_community_of_pair: link_community.map(|(_, communities)| communities),
        })
    })
}

/// Every field method's columns, as every table line carries them.
const FIELD_METHOD_COLUMNS: [&str; 17] = [
    "cellphonedb_score",
    "cellphonedb_se",
    "cellphonedb_df",
    "cellphonedb_p",
    "spatialdm_moran_i",
    "spatialdm_se",
    "spatialdm_df",
    "spatialdm_p",
    "niches_contact_score",
    "niches_se",
    "niches_df",
    "niches_p",
    "coexpression_log_odds",
    "coexpression_se",
    "coexpression_df",
    "coexpression_p",
    "cellphonedb_type_pairs_tested",
];

/// Every line of the table at `path` carries every field method's columns
/// in both forms (the tests read both), each p a probability or NaN (the
/// CellPhoneDB test's NaN exactly where it tested no type pair); and in
/// each stratum (a line's values of `stratum_columns`) every method is
/// read on some line: a stratum whose methods were read on the wrong
/// receivers or contacts would be NaN throughout. The response form reads
/// the receivers that can respond: a line with none has nothing read, and
/// a stratum with none on any line is read on no line.
pub(super) fn assert_every_line_has_every_method(path: &str, stratum_columns: &[&str]) {
    assert_every_line_has_every_method_of(path, stratum_columns, str::to_string);
    assert_every_line_has_every_method_of(path, stratum_columns, response_column);
}

/// [`assert_every_line_has_every_method`] for one form, its columns named
/// by `named`.
fn assert_every_line_has_every_method_of(
    path: &str,
    stratum_columns: &[&str],
    named: fn(&str) -> String,
) {
    let response = named("cellphonedb_score") != "cellphonedb_score";
    let (_, competent) = read_table_columns(path, &[], &["n_competent"]).unwrap();
    // whether a line's receivers can be read in this form
    let readable = |i: usize| !response || competent[0][i] > 0.0;
    let strings: Vec<&str> = stratum_columns.iter().copied().chain(["ligand"]).collect();
    let names: Vec<String> = FIELD_METHOD_COLUMNS.iter().map(|c| named(c)).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let (s, x) = read_table_columns(path, &strings, &names).unwrap();
    let column = |name: &str| {
        &x[FIELD_METHOD_COLUMNS
            .iter()
            .position(|c| *c == name)
            .unwrap()]
    };
    let lines = s[0].len();
    assert!(lines > 0, "{path}: no lines");
    let tested = column("cellphonedb_type_pairs_tested");
    // each method, its statistic, and whether it has a test (NICHES none)
    let methods = [
        ("cellphonedb", "cellphonedb_score", true),
        ("spatialdm", "spatialdm_moran_i", true),
        ("niches", "niches_contact_score", false),
        ("coexpression", "coexpression_log_odds", true),
    ];
    let mut read_in: std::collections::BTreeMap<String, [bool; 4]> = Default::default();
    for i in 0..lines {
        let stratum: Vec<&str> = (0..stratum_columns.len()).map(|k| &*s[k][i]).collect();
        if !readable(i) {
            // nothing read: every column NaN, no type pair tested
            for (k, name) in names.iter().enumerate() {
                let x = x[k][i];
                assert!(x.is_nan() || x == 0.0, "{path}: line {i} {name} {x}");
            }
            continue;
        }
        let read = read_in.entry(stratum.join("/")).or_default();
        for (m, &(method, statistic, tested)) in methods.iter().enumerate() {
            let p = column(&format!("{method}_p"))[i];
            assert!(
                p.is_nan() || (tested && (0.0..=1.0).contains(&p)),
                "{path}: line {i} {method}_p {p}"
            );
            read[m] |= if tested {
                p.is_finite()
            } else {
                column(statistic)[i].is_finite()
            };
        }
        // a tested pair carries a p; a line whose pairs all fail the
        // detection rule carries CellPhoneDB's p = 1 for an untested pair
        let p = column("cellphonedb_p")[i];
        assert!(
            if tested[i] > 0.0 {
                p.is_finite()
            } else {
                p.is_nan() || p == 1.0
            },
            "{path}: line {i}: {} tested, p {p}",
            tested[i]
        );
    }
    for (stratum, read) in read_in {
        for (m, (method, ..)) in methods.iter().enumerate() {
            assert!(
                read[m],
                "{path}: stratum {stratum}: {} read on no line",
                named(method)
            );
        }
    }
}

/// `--field-methods-read`: by default a run writes the response form's
/// columns alone (`_resp` after each method's name), with `receptor` the
/// published methods' alone under their own names, and its manifest
/// records which it read.
#[test]
fn the_forms_read_decide_the_field_method_columns() {
    use crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead;
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("run.pinto.json");
    PintoMetadata {
        command: "lra".into(),
        ..Default::default()
    }
    .write(&manifest)
    .unwrap();
    let choices = TestRunChoices {
        only: &[],
        shard: None,
        link_community: None,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    };
    for read in [FieldMethodsRead::default(), FieldMethodsRead::RECEPTOR] {
        let out = (dir.path().join(read.names().join("-")))
            .to_string_lossy()
            .into_owned();
        with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
            let settings = Settings {
                field_methods: crate::lr_activity::ligand_effect::FieldMethodOptions {
                    read,
                    ..inp.settings.field_methods
                },
                ..inp.settings.clone()
            };
            run(&RunInputs {
                settings,
                data: inp.data,
                axis: inp.axis,
                pairs: inp.pairs,
                cell_section: inp.cell_section,
                coords: inp.coords,
                cell_type: inp.cell_type,
                region: inp.region,
                link_community_of_pair: inp.link_community_of_pair,
            })
        })
        .unwrap();
        let table = lra_path(&out);
        let names = legume_numeric::matrix::parquet::peek_parquet_field_names(&table).unwrap();
        let has = |c: &str| names.iter().any(|n| &**n == c);
        for c in FIELD_METHOD_COLUMNS.iter().chain(&["coexpression_lfdr"]) {
            assert_eq!(has(c), read.receptor, "{table}: {c}");
            assert_eq!(has(&response_column(c)), read.response, "{table}: {c}");
        }
        let options = PintoMetadata::read(&manifest).unwrap().outputs.lra.options;
        let recorded = options.and_then(|o| o.field_methods).map(|f| f.read);
        assert_eq!(recorded, Some(read));
    }
    assert_eq!(FieldMethodsRead::default(), FieldMethodsRead::RESPONSE);
    assert_eq!(
        response_column("cellphonedb_score"),
        "cellphonedb_resp_score"
    );
    assert_eq!(response_column("niches_p"), "niches_resp_p");
    assert_eq!(response_column("effect_dr"), "effect_dr");
}

/// From data to tables: every method on every line, the run recorded in the
/// manifest, for the full table and for a `--only` subset.
#[test]
fn a_run_writes_every_method_on_every_line_and_records_its_tables() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("run.pinto.json");
    PintoMetadata {
        command: "lra".into(),
        ..Default::default()
    }
    .write(&manifest)
    .unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();

    marginal_run(dir.path(), &out, &manifest, &[], None);
    let table = lra_path(&out);
    let (s, _) = read_table_columns(&table, &["section"], &[]).unwrap();
    assert!(s[0].iter().any(|r| &**r == ALL_SECTIONS), "{:?}", s[0]);
    assert!(s[0].iter().any(|r| &**r != ALL_SECTIONS), "{:?}", s[0]);
    assert_every_line_has_every_method(&table, &["section"]);
    assert_eq!(
        assert_every_line_names_its_stratum_kind(&table, &["section"]),
        kind_set(&["whole", "section", "receiver_type"])
    );
    let lra = PintoMetadata::read(&manifest).unwrap().outputs.lra;
    assert_eq!(
        lra.table.as_deref(),
        Some(recorded(Path::new(&table)).as_str())
    );

    let subset: Vec<Box<str>> = vec!["GENE1:GENE2".into()];
    marginal_run(dir.path(), &out, &manifest, &subset, None);
    let sub_table =
        super::super::link_community_scope::table_and_thresholds_paths(&out, &subset, None).0;
    assert_every_line_has_every_method(&sub_table, &["section"]);
    assert_every_line_names_its_stratum_kind(&sub_table, &["section"]);
    let lra = PintoMetadata::read(&manifest).unwrap().outputs.lra;
    assert!(
        lra.subsets
            .iter()
            .any(|e| e.table == recorded(Path::new(&sub_table))),
        "the subset is recorded"
    );
    assert_eq!(
        lra.table.as_deref(),
        Some(recorded(Path::new(&table)).as_str()),
        "the full table's record stays"
    );
}

/// `--shard I/N` on every shard, then `pinto lra merge`: the tables of the
/// whole run, byte for byte, recorded in its manifest.
#[test]
fn shards_merged_write_the_tables_of_the_whole_run() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("run.pinto.json");
    PintoMetadata {
        command: "lra".into(),
        ..Default::default()
    }
    .write(&manifest)
    .unwrap();
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let whole = at("whole");
    marginal_run(dir.path(), &whole, &manifest, &[], None);
    let count = 2;
    let files: Vec<String> = (0..count)
        .map(|index| {
            let s = Shard { index, count };
            let out = at(&format!("shard{index}/o"));
            marginal_run(dir.path(), &out, &manifest, &[], Some(s));
            assert!(
                !Path::new(&lra_path(&out)).exists(),
                "a shard writes no table"
            );
            super::super::link_community_scope::shard_path(&out, s, None)
        })
        .collect();
    // a shard missing, or given twice, is refused
    let err = merge(&files[..1], &at("merged")).unwrap_err().to_string();
    assert!(err.contains("missing shard(s) 1/2"), "{err}");
    let twice = [files[0].clone(), files[0].clone(), files[1].clone()];
    assert!(merge(&twice, &at("merged")).is_err());

    let merged = at("merged");
    // in any order
    merge(&[files[1].clone(), files[0].clone()], &merged).unwrap();
    for (a, b) in [
        (lra_path(&whole), lra_path(&merged)),
        (
            thresholds_beside(&lra_path(&whole)),
            thresholds_beside(&lra_path(&merged)),
        ),
    ] {
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "{b}"
        );
    }
    assert_eq!(
        assert_every_line_names_its_stratum_kind(&lra_path(&merged), &["section"]),
        kind_set(&["whole", "section", "receiver_type"])
    );
    let lra = PintoMetadata::read(&manifest).unwrap().outputs.lra;
    assert_eq!(
        lra.table.as_deref(),
        Some(recorded(Path::new(&lra_path(&merged))).as_str())
    );
}
