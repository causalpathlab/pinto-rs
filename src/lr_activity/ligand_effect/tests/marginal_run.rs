//! `pinto lra --marginal-baselines` from data to tables: the contact-effect
//! pipeline on a small tissue with named cell types, in full and with
//! `--only`, its tables and its record in the manifest.

use super::super::output::{celltype_beside, thresholds_beside};
use super::super::pipeline::merge;
use super::super::pipeline::run;
use super::super::reference::{with_test_root, write_empty_reference, Species};
use super::super::shard::Shard;
use super::super::tissue::ALL_SECTIONS;
use super::super::{RunInputs, Settings};
use super::lra_path;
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
/// Permutations asked for: more than one round of the early stop, so a
/// test that stopped early would show fewer.
const PERMUTATIONS: usize = 1000;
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

/// `pinto lra --marginal-baselines --marginal-permutations` [`PERMUTATIONS`]
/// with `only` (and `shard`) into `out`, the run's manifest at `manifest`.
fn marginal_run(dir: &Path, out: &str, manifest: &Path, only: &[Box<str>], shard: Option<Shard>) {
    run_on_the_test_tissue(
        dir,
        out,
        manifest,
        &TestRunChoices {
            only,
            shard,
            marginal_baselines: true,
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
    /// `--marginal-baselines` with [`PERMUTATIONS`].
    pub marginal_baselines: bool,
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
        marginal_baselines,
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
                reference_data: None,
                reference_data_labels: None,
                region_jackknife: RegionJackknife::NoRefit,
                tile_width,
                abf_prior_scale: crate::lr_activity::ligand_effect::ABF_PRIOR_SCALE,
                marginal: marginal_baselines.then_some(PERMUTATIONS),
                null_permutations,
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

/// The per-type-pair table at `path`: its type names and labels, and the
/// permutations of each row.
fn celltype_table(path: &str) -> (Vec<Box<str>>, Vec<Box<str>>, Vec<f64>) {
    let (s, x) = read_table_columns(
        path,
        &["sender_type", "receiver_type", "labels"],
        &["permutations"],
    )
    .unwrap();
    let mut s = s.into_iter();
    let (senders, receivers, labels) = (s.next().unwrap(), s.next().unwrap(), s.next().unwrap());
    let types = senders.into_iter().chain(receivers).collect();
    (types, labels, x.into_iter().next().unwrap())
}

/// Every row of the per-type-pair table is on the run's cell types, never
/// `unassigned`, and has every permutation asked for.
fn assert_full_celltype_table(path: &str) {
    assert!(Path::new(path).is_file(), "{path}");
    let (types, labels, permutations) = celltype_table(path);
    assert!(!labels.is_empty(), "type pairs were tested");
    assert!(labels.iter().all(|l| &**l == "cell-types"), "{labels:?}");
    assert!(
        types.iter().all(|t| ["CT1", "CT2", "CT3"].contains(&&**t)),
        "{types:?}"
    );
    assert!(
        permutations.iter().all(|&p| p == PERMUTATIONS as f64),
        "{permutations:?}"
    );
}

/// From data to tables: real labels, every permutation, the baselines on
/// the pooled rows alone, and the per-type-pair table recorded in the
/// manifest, for the full table and for a `--only` subset.
#[test]
fn a_run_with_marginal_baselines_writes_and_records_its_tables() {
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
    let celltype = celltype_beside(&table);
    assert_full_celltype_table(&celltype);
    let (s, x) =
        read_table_columns(&table, &["section"], &["celltype_p", "celltype_tested"]).unwrap();
    let pooled: Vec<bool> = s[0].iter().map(|r| &**r == ALL_SECTIONS).collect();
    assert!(pooled.iter().any(|&p| p), "{:?}", s[0]);
    assert!(
        pooled.iter().any(|&p| !p),
        "rows besides the pooled: {:?}",
        s[0]
    );
    for (i, &p) in pooled.iter().enumerate() {
        let (cp, tested) = (x[0][i], x[1][i]);
        if p {
            assert!(cp.is_finite() && tested > 0.0, "{} {cp} {tested}", s[0][i]);
        } else {
            assert!(cp.is_nan() && tested == 0.0, "{} {cp} {tested}", s[0][i]);
        }
    }
    let lra = PintoMetadata::read(&manifest).unwrap().outputs.lra;
    assert_eq!(
        lra.celltype.as_deref(),
        Some(recorded(Path::new(&celltype)).as_str())
    );
    let options = lra.options.unwrap();
    assert_eq!(options.marginal_baselines.as_deref(), Some("cell-types"));
    assert_eq!(options.marginal_permutations, Some(PERMUTATIONS));

    let subset: Vec<Box<str>> = vec!["GENE1:GENE2".into()];
    marginal_run(dir.path(), &out, &manifest, &subset, None);
    let sub_table =
        super::super::link_community_scope::table_and_thresholds_paths(&out, &subset, None).0;
    let sub_celltype = celltype_beside(&sub_table);
    assert_full_celltype_table(&sub_celltype);
    let lra = PintoMetadata::read(&manifest).unwrap().outputs.lra;
    let entry = lra
        .subsets
        .iter()
        .find(|e| e.table == recorded(Path::new(&sub_table)))
        .expect("the subset is recorded");
    assert_eq!(
        entry.celltype.as_deref(),
        Some(recorded(Path::new(&sub_celltype)).as_str())
    );
    assert_eq!(
        lra.celltype.as_deref(),
        Some(recorded(Path::new(&celltype)).as_str()),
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
        (
            celltype_beside(&lra_path(&whole)),
            celltype_beside(&lra_path(&merged)),
        ),
    ] {
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "{b}"
        );
    }
    let lra = PintoMetadata::read(&manifest).unwrap().outputs.lra;
    assert_eq!(
        lra.table.as_deref(),
        Some(recorded(Path::new(&lra_path(&merged))).as_str())
    );
}
