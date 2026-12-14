//! `pinto lra simulate` from data to tables on a small tissue: the built-in
//! grid, pinned, and the single-scenario mode a sweep runs one call per
//! point of.

use super::super::memory::{pair_memory_budget, workers_within};
use super::super::output::{
    lra_simulate_by_stratum_path, lra_simulate_path, lra_simulate_sidecar_path,
};
use super::super::pipeline::{interleaved_ranks, random_labels, run_grid, run_simulate_one};
use super::super::reference::{with_test_root, write_empty_reference, Species};
use super::super::simulate::{
    ConfoundShape, ConfounderKind, GridOpts, Scenario, ScenarioKeys, SingleScenario,
};
use super::super::{RunInputs, Settings};
use crate::lr_activity::args::{ReferenceSpecies, RegionJackknife};
use crate::util::common::*;
use crate::util::feature_axis::FeatureAxis;
use crate::util::memory::{budget_var, half_available, parse_budget, MEMORY_BUDGET_VAR};
use legume_numeric::matrix::parquet::read_table_columns;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Poisson};
use std::path::{Path, PathBuf};

/// Cells per side of each of the two sections.
const SIDE: usize = 20;
const SECTIONS: usize = 2;
/// Distinct ligands, each paired with the one receptor.
const LIGANDS: usize = 6;
const TARGETS: usize = 8;
const IDENTITY_GENES: usize = 30;

fn gene(g: usize) -> Box<str> {
    format!("GENE{}", g + 1).into()
}

/// GENE1 to GENE6 the ligands, GENE7 their receptor, GENE8 to GENE15 the
/// targets, the rest the receivers' identity.
fn n_genes() -> usize {
    LIGANDS + 1 + TARGETS + IDENTITY_GENES
}

fn n_cells() -> usize {
    SECTIONS * SIDE * SIDE
}

/// A cell's row and column within its section.
fn place(c: usize) -> (usize, usize) {
    let i = c % (SIDE * SIDE);
    (i / SIDE, i % SIDE)
}

/// The identity group (by rows), which the identity genes and the receptor
/// follow.
fn group(c: usize) -> usize {
    place(c).0 / 7
}

/// Counts per gene and cell: each ligand more abundant than the one before,
/// so their abundance ranks are their order; the receptor rare in the last
/// group; targets everywhere; identity genes high in their group.
fn triplets() -> Vec<(u64, u64, f32)> {
    let mut rng = SmallRng::seed_from_u64(5);
    let mut out = Vec::new();
    for c in 0..n_cells() {
        for g in 0..n_genes() {
            let rate = match g {
                g if g < LIGANDS => 0.2 + 0.15 * g as f64,
                g if g == LIGANDS && group(c) == 2 => 0.02,
                g if g == LIGANDS => 0.8,
                g if g <= LIGANDS + TARGETS => 1.0,
                g => {
                    let k = g - LIGANDS - 1 - TARGETS;
                    0.3 + 2.0 * f64::from(u8::from(k % 3 == group(c)))
                }
            };
            let x = Poisson::new(rate).unwrap().sample(&mut rng);
            if x > 0.0 {
                out.push((g as u64, c as u64, x as f32));
            }
        }
    }
    out
}

/// What a run reads, written once under a test's folder.
struct Fixture {
    data: SparseIoVec,
    axis: FeatureAxis,
    pairs: Vec<(usize, usize)>,
    coords: Vec<Option<(f32, f32)>>,
    section: Vec<Box<str>>,
    pairs_file: String,
    targets: [Box<str>; 1],
    reference: PathBuf,
}

fn fixture(dir: &Path) -> Fixture {
    let n = n_cells();
    let t = triplets();
    let path = dir.join("d.zarr");
    let mut backend = create_sparse_from_triplets(
        &t,
        (n_genes(), n, t.len()),
        Some(path.to_str().unwrap()),
        Some(&SparseIoBackend::Zarr),
    )
    .unwrap();
    let names: Vec<Box<str>> = (0..n_genes()).map(gene).collect();
    backend.register_row_names_vec(&names);
    let cells: Vec<Box<str>> = (0..n).map(|c| format!("c{c}").into()).collect();
    backend.register_column_names_vec(&cells);
    let mut data = SparseIoVec::new();
    data.push(Arc::from(backend), None).unwrap();
    let axis = FeatureAxis::resolve_or_identity(&names).unwrap();

    let mut pairs = Vec::new();
    for c in 0..n {
        let (r, col) = place(c);
        if col + 1 < SIDE {
            pairs.push((c, c + 1));
        }
        if r + 1 < SIDE {
            pairs.push((c, c + SIDE));
        }
    }
    let coords = (0..n)
        .map(|c| {
            let (r, col) = place(c);
            let shift = (c / (SIDE * SIDE) * 10 * SIDE) as f32;
            Some((col as f32 * 10.0 + shift, r as f32 * 10.0))
        })
        .collect();
    let section = (0..n)
        .map(|c| format!("s{}", c / (SIDE * SIDE)).into())
        .collect();

    let reference = dir.join("reference");
    write_empty_reference(&reference, Species::Human).unwrap();
    let pairs_path = dir.join("pairs.tsv");
    let mut p = String::from("ligand\treceptor\n");
    for l in 0..LIGANDS {
        p += &format!("{}\t{}\n", gene(l), gene(LIGANDS));
    }
    std::fs::write(&pairs_path, p).unwrap();
    let targets_path = dir.join("targets.tsv");
    let mut t = String::from("receptor\ttarget\tweight\n");
    for g in LIGANDS + 1..=LIGANDS + TARGETS {
        t += &format!("{}\t{}\t1\n", gene(LIGANDS), gene(g));
    }
    std::fs::write(&targets_path, t).unwrap();
    let s = |p: &Path| p.to_string_lossy().into_owned();
    Fixture {
        data,
        axis,
        pairs,
        coords,
        section,
        pairs_file: s(&pairs_path),
        targets: [s(&targets_path).into_boxed_str()],
        reference,
    }
}

impl Fixture {
    /// The run's inputs, writing under `out` and recording in `manifest`.
    fn inputs<'a>(&'a self, out: &'a str, manifest: &'a Path, seed: u64) -> RunInputs<'a> {
        RunInputs {
            settings: Settings {
                out,
                manifest,
                from_run: true,
                lr_pairs: Some(&self.pairs_file),
                targets: &self.targets,
                species: ReferenceSpecies::Human,
                seed,
                only: &[],
                shard: None,
                link_community: None,
                min_receivers:
                    crate::lr_activity::ligand_effect::link_community_scope::MIN_RECEIVERS,
                cell_types: None,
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
                abf_prior_scale: crate::lr_activity::ligand_effect::ABF_PRIOR_SCALE,
                curve_quantiles: Default::default(),
                tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
                null_permutations: 0,
                propensity_coefficients: false,
                // both forms, so every test reads the published methods
                // and their response form alike
                field_methods: crate::lr_activity::ligand_effect::FieldMethodOptions {
                    read: crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
                    ..Default::default()
                },
                memory_budget: None,
            },
            data: &self.data,
            axis: &self.axis,
            pairs: &self.pairs,
            cell_section: &self.section,
            coords: &self.coords,
            cell_type: None,
            region: None,
            link_community_of_pair: None,
        }
    }
}

/// A fresh manifest for a run into `dir`.
fn manifest(dir: &Path) -> PathBuf {
    let path = dir.join("run.pinto.json");
    crate::util::metadata::PintoMetadata {
        command: "lra".into(),
        ..Default::default()
    }
    .write(&path)
    .unwrap();
    path
}

/// The smallest grid (no effect and one planted, unconfounded, on one
/// pair) gives the same scores, bit for bit, on one thread or two.
#[test]
fn the_smallest_grid_reproduces_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    // The grid's table has no `effect_dr_p` column; the single-scenario one adds it.
    let cols: Vec<&str> = SCORED
        .iter()
        .copied()
        .filter(|&c| c != "effect_dr_p")
        .collect();
    let run = |name: &str, threads: usize| {
        let out = dir.path().join(name).to_string_lossy().into_owned();
        let grid = one_pair_grid();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            with_test_root(&f.reference, || {
                run_grid(&f.inputs(&out, &m, 42), grid, None)
            })
        })
        .unwrap();
        read_table_columns(&lra_simulate_path(&out), &["ligand"], &cols).unwrap()
    };
    let (ligands, one) = run("one", 1);
    assert_eq!(ligands[0].len(), 2, "no effect and one planted");
    assert!(
        ligands[0].iter().all(|l| &**l == "GENE6"),
        "the most abundant ligand"
    );
    let (_, two) = run("two", 2);
    for ((col, a), b) in cols.iter().zip(&one).zip(&two) {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(a), bits(b), "{col}: one thread or two");
    }
    // the check records what its field methods used, as a table does
    let lra = crate::util::metadata::PintoMetadata::read(&m)
        .unwrap()
        .outputs
        .lra;
    let field = lra
        .simulate_field_methods
        .expect("the field methods' record");
    assert_eq!(
        field.version,
        crate::lr_activity::ligand_effect::field_methods::FIELD_METHODS_VERSION
    );
}

// * The single-scenario mode

/// One single-scenario call with `sets` on `planted` and `null` pairs, on
/// a pool of `threads`, into `{dir}/{name}`, handed the manifest `m`; its
/// output prefix, or the call's error.
fn single_call(
    f: &Fixture,
    (dir, m): (&Path, &Path),
    name: &str,
    sets: &[&str],
    pairs: (usize, usize),
    threads: usize,
) -> anyhow::Result<String> {
    single_call_shard(f, (dir, m), name, sets, pairs, threads, None)
}

/// [`single_call`] as shard `shard` of the call.
fn single_call_shard(
    f: &Fixture,
    (dir, m): (&Path, &Path),
    name: &str,
    sets: &[&str],
    pairs: (usize, usize),
    threads: usize,
    shard: Option<crate::lr_activity::ligand_effect::shard::Shard>,
) -> anyhow::Result<String> {
    let out = dir.join(name).to_string_lossy().into_owned();
    let sets: Vec<String> = sets.iter().map(|s| s.to_string()).collect();
    let one = SingleScenario::new(&sets, pairs.0, pairs.1)?;
    single_call_with(f, (&out, m), one, threads, shard)
}

/// [`single_call_shard`] of the scenario `one` as given, into `out`.
fn single_call_with(
    f: &Fixture,
    (out, m): (&str, &Path),
    one: SingleScenario,
    threads: usize,
    shard: Option<crate::lr_activity::ligand_effect::shard::Shard>,
) -> anyhow::Result<String> {
    let out = out.to_string();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(|| {
        with_test_root(&f.reference, || {
            run_simulate_one(&f.inputs(&out, m, 42), &one, shard)
        })
    })?;
    Ok(out)
}

/// A confounded point with an effect planted: the keys a sweep varies.
const CONFOUNDED: [&str; 4] = [
    "ligand_field_pve=0.25",
    "response_field_pve=0.25",
    "confounder=bumps",
    "confound_scale=32",
];

fn with_effect(effect: &str) -> Vec<&str> {
    std::iter::once(effect).chain(CONFOUNDED).collect()
}

/// Columns compared between calls: the scores and what they rest on.
const SCORED: [&str; 16] = [
    "effect_pve",
    "truth",
    "truth_exposed",
    "estimable",
    "effect_dr",
    "effect_dr_se",
    "effect_dr_df",
    "marginal_cor",
    "effect_unadj",
    "effect_ipw",
    "cellphonedb_p",
    "spatialdm_p",
    "niches_p",
    "coexpression_p",
    "misclassified",
    "effect_dr_p",
];

/// The labels are spread over the top `N1 + N0` abundance ranks, the fewer
/// label evenly among the more, so ligand abundance does not predict them:
/// equal counts alternate (even ranks planted), and unequal ones still give
/// both labels the same mean rank to within one. Fewer pairs than asked
/// keep the asked share of each.
#[test]
fn labels_spread_evenly_over_the_abundance_ranks() {
    let t = |r: &[(usize, bool)]| r.to_vec();
    let planted_at =
        |r: &[(usize, bool)]| -> Vec<usize> { r.iter().filter(|x| x.1).map(|x| x.0).collect() };
    assert_eq!(
        interleaved_ranks(10, 2, 2),
        t(&[(0, true), (1, false), (2, true), (3, false)])
    );
    // Ten planted, two null: the nulls sit inside the planted run.
    let r = interleaved_ranks(20, 10, 2);
    assert_eq!(
        r.iter().map(|x| x.0).collect::<Vec<_>>(),
        (0..12).collect::<Vec<_>>()
    );
    assert_eq!(planted_at(&r), [0, 1, 2, 4, 5, 6, 7, 8, 10, 11]);
    assert_eq!(planted_at(&interleaved_ranks(20, 3, 10)), [2, 6, 10]);
    assert_eq!(
        interleaved_ranks(3, 2, 2),
        t(&[(0, true), (1, false), (2, true)])
    );
    assert_eq!(interleaved_ranks(1, 2, 2), t(&[(0, true)]));
    for planted in 1..=25 {
        for null in 1..=25 {
            let r = interleaved_ranks(100, planted, null);
            let ranks: Vec<usize> = r.iter().map(|x| x.0).collect();
            assert_eq!(ranks, (0..planted + null).collect::<Vec<_>>());
            let mean = |label: bool| {
                let of: Vec<f64> = r
                    .iter()
                    .filter(|x| x.1 == label)
                    .map(|x| x.0 as f64)
                    .collect();
                assert_eq!(of.len(), if label { planted } else { null });
                of.iter().sum::<f64>() / of.len() as f64
            };
            let (m1, m0) = (mean(true), mean(false));
            assert!(
                (m1 - m0).abs() <= 1.0,
                "{planted} planted at mean rank {m1}, {null} null at {m0}"
            );
        }
    }
}

/// The keys are the table's own column names, a 0/1 column reads as a
/// flag, and what no column names is refused.
#[test]
fn scenario_keys_are_the_table_columns() {
    let keys = |sets: &[&str]| {
        let sets: Vec<String> = sets.iter().map(|s| s.to_string()).collect();
        ScenarioKeys::default().with_overrides(&sets)
    };
    let k = keys(&[
        "effect_pve=0.05",
        "response_field_pve=-0.2",
        "confounder=realgene",
        "confound_shape=quadratic",
        "confound_scale=4",
        "marker=1",
        "heterogeneous=true",
        "dose_order=3",
        "rep=2",
    ])
    .unwrap();
    let s = k.scenario();
    assert_eq!(s.effect_pve, 0.05);
    assert_eq!(s.response_field_pve, -0.2);
    assert_eq!(s.confounder, ConfounderKind::RealGene);
    assert_eq!(s.shape, ConfoundShape::Quadratic);
    assert_eq!(s.scale, 4.0);
    assert!(s.marker && s.heterogeneous && !s.dose_response);
    assert_eq!((s.dose_order, s.rep), (3, 2));
    let d = ScenarioKeys::default().scenario();
    let base = Scenario::default();
    assert_eq!(
        (d.effect_pve, d.scale, d.rep),
        (base.effect_pve, base.scale, base.rep)
    );
    for bad in [
        "scale=4",
        "seed=3",
        "effect_pve",
        "confounder=gaussian",
        "marker=2",
    ] {
        assert!(keys(&[bad]).is_err(), "{bad}");
    }
    // Every key is a column of the table, under the same name.
    let names = serde_json::to_value(ScenarioKeys::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.parquet").to_string_lossy().into_owned();
    crate::lr_activity::ligand_effect::output::write_sim(
        &path,
        &[],
        None,
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    let columns = legume_numeric::matrix::parquet::peek_parquet_field_names(&path).unwrap();
    for key in names.as_object().unwrap().keys() {
        assert!(columns.iter().any(|c| &**c == key), "{key}");
    }
    // And every value is spelt as the table spells it.
    for kind in [
        ConfounderKind::Fourier,
        ConfounderKind::Bumps,
        ConfounderKind::RealGene,
    ] {
        assert_eq!(serde_json::to_value(kind).unwrap(), kind.label());
        let k = keys(&[&format!("confounder={}", kind.label())]).unwrap();
        assert_eq!(k.confounder, kind);
    }
    for shape in [ConfoundShape::Linear, ConfoundShape::Quadratic] {
        assert_eq!(serde_json::to_value(shape).unwrap(), shape.label());
        let k = keys(&[&format!("confound_shape={}", shape.label())]).unwrap();
        assert_eq!(k.confound_shape, shape);
    }
}

/// A point out of range, or a pair count of zero, is refused as it is read.
#[test]
fn an_invalid_point_is_refused() {
    let new = |sets: &[&str], p, n| {
        let sets: Vec<String> = sets.iter().map(|s| s.to_string()).collect();
        SingleScenario::new(&sets, p, n)
    };
    assert!(new(&["effect_pve=0.1"], 10, 10).is_ok());
    for bad in [
        &["effect_pve=0.8", "response_field_pve=0.5"][..],
        &["ligand_field_pve=1"],
        &["effect_pve=-0.1"],
        &["confound_scale=0"],
        &["dose_order=0"],
        &["dose_midpoint=1.5"],
    ] {
        let e = new(bad, 10, 10).unwrap_err().to_string();
        assert!(!e.is_empty(), "{bad:?}");
    }
    assert!(new(&[], 0, 10).is_err() && new(&[], 10, 0).is_err());
}

/// `PINTO_MEMORY_BUDGET` sets the budget; unset, half of what is available.
#[test]
fn the_memory_budget_can_be_set() {
    let gib = 1usize << 30;
    assert_eq!(parse_budget("123456789").unwrap(), 123_456_789);
    assert_eq!(half_available(Some(16 * gib)), 8 * gib);
    assert!(parse_budget("lots").is_err());
    assert!(parse_budget("0").is_err());
}

/// Pairs at once are what the budget holds, never more than the threads
/// (a quarter of them when a fit outgrows the cache), and one at least,
/// even when the budget holds less than one pair.
#[test]
fn the_memory_budget_bounds_the_pairs_at_once() {
    let (mib, small, large) = (1usize << 20, 1 << 10, 1 << 30);
    assert_eq!(workers_within(10 * mib, 100 * mib, 8, small), 1);
    assert_eq!(workers_within(300 * mib, 100 * mib, 8, small), 3);
    assert_eq!(workers_within(usize::MAX, 100 * mib, 8, small), 8);
    assert_eq!(workers_within(usize::MAX, 100 * mib, 8, large), 2);
    assert_eq!(workers_within(usize::MAX, 100 * mib, 2, large), 1);
}

/// What [`the_memory_budget_variable_sets_the_pairs_budget`] runs in a
/// process of its own, the variable set there: a test in this one could not
/// set the process's environment safely beside the others.
#[test]
#[ignore = "run in a process of its own by the_memory_budget_variable_sets_the_pairs_budget"]
fn memory_budget_in_a_process_of_its_own() {
    if let Ok(want) = std::env::var("PINTO_TEST_WANT_BUDGET") {
        let set = budget_var().unwrap();
        assert_eq!(pair_memory_budget(set).to_string(), want);
    }
}

/// `PINTO_MEMORY_BUDGET` is the budget pairs at once are counted against,
/// in place of half the free memory.
#[test]
fn the_memory_budget_variable_sets_the_pairs_budget() {
    let (_, here) = module_path!().split_once("::").unwrap();
    let probe = format!("{here}::memory_budget_in_a_process_of_its_own");
    let run = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &probe, "--ignored", "--test-threads=1"])
        .env(MEMORY_BUDGET_VAR, "123456789")
        .env("PINTO_TEST_WANT_BUDGET", "123456789")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success() && said.contains("1 passed"), "{said}");
}

/// One call holds N1 planted and N0 null rows under the same scenario, on
/// interleaved abundance ranks, with the scores a sweep reads, and a sidecar;
/// the same call on one thread or four writes the same bytes, and leaves the
/// run's manifest as it was.
#[test]
fn a_call_holds_both_labels_and_reproduces_byte_for_byte() {
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    let before = std::fs::read(&m).unwrap();
    let sets = with_effect("effect_pve=0.05");
    let four = single_call(&f, (dir.path(), &m), "four", &sets, (2, 2), 4).unwrap();
    assert_eq!(
        std::fs::read(&m).unwrap(),
        before,
        "the manifest is untouched"
    );
    let path = lra_simulate_path(&four);
    let (s, x) = read_table_columns(
        &path,
        &["ligand"],
        &[
            "planted",
            "effect_pve",
            "effect_dr",
            "effect_dr_se",
            "effect_dr_p",
            "effect_dr_df",
        ],
    )
    .unwrap();
    let ligands: Vec<&str> = s[0].iter().map(|l| &**l).collect();
    // GENE6 is the most abundant ligand, GENE3 the fourth.
    assert_eq!(ligands, ["GENE6", "GENE5", "GENE4", "GENE3"]);
    assert_eq!(x[0], [1.0, 0.0, 1.0, 0.0], "planted on even ranks");
    for (i, (&planted, &pve)) in x[0].iter().zip(&x[1]).enumerate() {
        let want = if planted == 1.0 { 0.05 } else { 0.0 };
        assert!((pve - want).abs() < 1e-6, "row {i}: effect_pve {pve}");
        let (est, se, p, df) = (x[2][i], x[3][i], x[4][i], x[5][i]);
        if est.is_finite() {
            let t = est / se;
            let want = crate::lr_activity::ligand_effect::inference::t_two_sided_p(t, df);
            assert!((p - want).abs() < 1e-5, "row {i}: p {p} vs {want}");
        }
    }
    let (_, ps) = read_table_columns(
        &path,
        &[],
        &[
            "marginal_cor_p",
            "effect_unadj_p",
            "effect_ipw_p",
            "effect_outcome_p",
        ],
    )
    .unwrap();
    assert!(ps.iter().all(|c| c.len() == 4), "a p column per method");

    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(lra_simulate_sidecar_path(&four)).unwrap()).unwrap();
    assert_eq!(sidecar["planted"], 2);
    assert_eq!(sidecar["null"], 2);
    assert_eq!(sidecar["assignment"], "interleaved-rank");
    assert_eq!(sidecar["scenario"]["effect_pve"], 0.05);
    assert_eq!(sidecar["scenario"]["confounder"], "bumps");
    assert_eq!(sidecar["seed"], 42);
    assert_eq!(sidecar["version"], env!("CARGO_PKG_VERSION"));
    assert!(sidecar["reference"]["sha256"].is_string(), "{sidecar}");
    // The sidecar is written after the table it completes, whose bytes it
    // names.
    assert_eq!(
        sidecar["table_sha256"],
        super::super::reference::sha256_file(Path::new(&path)).unwrap(),
        "{sidecar}"
    );
    let pairs = sidecar["pairs"].as_array().unwrap();
    assert_eq!(pairs.len(), 4);
    for (rank, p) in pairs.iter().enumerate() {
        assert_eq!(p["rank"], rank);
        assert_eq!(p["ligand"], ligands[rank]);
        assert_eq!(p["planted"], rank % 2 == 0);
        assert_eq!(
            p["seed"],
            legume_numeric::matrix::rand_util::mix_seed(42, rank as u64)
        );
    }

    let one = single_call(&f, (dir.path(), &m), "one", &sets, (2, 2), 1).unwrap();
    assert_eq!(
        std::fs::read(lra_simulate_path(&one)).unwrap(),
        std::fs::read(&path).unwrap(),
        "one thread or four, the same bytes"
    );
}

/// A pair's rows depend on its rank, its label, the seed and the scenario
/// alone: a call with more planted pairs, whose nulls fall on the same
/// ranks, gives the same null rows. Null pairs take the planted pairs'
/// log-rate noise, so another effect size moves them.
#[test]
fn a_pair_s_rows_do_not_depend_on_the_rest_of_the_call() {
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    let a = single_call(
        &f,
        (dir.path(), &m),
        "a",
        &with_effect("effect_pve=0.05"),
        (2, 2),
        2,
    )
    .unwrap();
    let b = single_call(
        &f,
        (dir.path(), &m),
        "b",
        &with_effect("effect_pve=0.05"),
        (3, 2),
        2,
    )
    .unwrap();
    let c = single_call(
        &f,
        (dir.path(), &m),
        "c",
        &with_effect("effect_pve=0.1"),
        (2, 2),
        2,
    )
    .unwrap();
    let read = |out: &str| {
        let (s, x) = read_table_columns(&lra_simulate_path(out), &["ligand"], &SCORED).unwrap();
        let (_, planted) = read_table_columns(&lra_simulate_path(out), &[], &["planted"]).unwrap();
        (
            s.into_iter().next().unwrap(),
            x,
            planted.into_iter().next().unwrap(),
        )
    };
    let ((la, xa, pa), (lb, xb, pb), (_, xc, pc)) = (read(&a), read(&b), read(&c));
    assert_eq!(pb, [1.0, 0.0, 1.0, 0.0, 1.0]);
    let nulls = |l: &[Box<str>], p: &[f64]| -> Vec<(usize, Box<str>)> {
        (0..l.len())
            .filter(|&i| p[i] == 0.0)
            .map(|i| (i, l[i].clone()))
            .collect()
    };
    let (na, nb) = (nulls(&la, &pa), nulls(&lb, &pb));
    assert_eq!(
        na.iter().map(|x| &x.1).collect::<Vec<_>>(),
        nb.iter().map(|x| &x.1).collect::<Vec<_>>()
    );
    for ((ia, l), (ib, _)) in na.iter().zip(&nb) {
        for (k, col) in SCORED.iter().enumerate() {
            let (u, v) = (xa[k][*ia], xb[k][*ib]);
            assert!(u.to_bits() == v.to_bits(), "{l} {col}: {u} vs {v}");
        }
    }
    // Another effect size: the same null pairs, under other noise.
    assert_eq!(pc, pa);
    let effect = SCORED.iter().position(|c| *c == "effect_dr").unwrap();
    assert!(
        na.iter().any(|(i, _)| xa[effect][*i] != xc[effect][*i]),
        "the null rows follow the planted pairs' noise"
    );
}

/// The real-gene confounder needs a gene outside every pair of the call:
/// with all six ligands benchmarked there is none, and the call fails
/// rather than change what it simulates, an earlier call's outputs under
/// its prefix gone. Without a field to draw, no gene is needed.
#[test]
fn realgene_without_a_free_gene_fails() {
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    let out = dir.path().join("x").to_string_lossy().into_owned();
    let (table, sidecar) = (lra_simulate_path(&out), lra_simulate_sidecar_path(&out));
    for earlier in [&table, &sidecar] {
        std::fs::write(earlier, "an earlier call's").unwrap();
    }
    let sets = [
        "effect_pve=0.05",
        "ligand_field_pve=0.25",
        "confounder=realgene",
    ];
    let e = single_call(&f, (dir.path(), &m), "x", &sets, (3, 3), 2).unwrap_err();
    assert!(format!("{e:#}").contains("realgene"), "{e:#}");
    assert!(!Path::new(&table).exists(), "the earlier table is gone");
    assert!(!Path::new(&sidecar).exists(), "the earlier sidecar is gone");

    let unconfounded = ["effect_pve=0.05", "confounder=realgene"];
    single_call(&f, (dir.path(), &m), "x", &unconfounded, (3, 3), 2).unwrap();
    let made: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    assert!(made["real_gene_confounder"].is_null(), "{made}");
}

/// The sidecar of the call that wrote into `out`.
fn sidecar(out: &str) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(lra_simulate_sidecar_path(out)).unwrap()).unwrap()
}

/// `composition=off` as a call sets it: the table's `composition` column
/// and the sidecar's scenario.
#[test]
fn composition_off_is_recorded_where_the_scenario_is() {
    use crate::lr_activity::ligand_effect::simulate::Composition;
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    for (name, sets, want) in [
        (
            "off",
            vec!["effect_pve=0.05", "composition=off"],
            Composition::Off,
        ),
        ("kept", vec!["effect_pve=0.05"], Composition::Keep),
    ] {
        let out = single_call(&f, (dir.path(), &m), name, &sets, (2, 2), 2).unwrap();
        let (column, _) =
            read_table_columns(&lra_simulate_path(&out), &["composition"], &[]).unwrap();
        assert!(!column[0].is_empty(), "{name}");
        assert!(
            column[0].iter().all(|c| &**c == want.label()),
            "{name}: {:?}",
            column[0]
        );
        let recorded = &sidecar(&out)["scenario"];
        assert_eq!(recorded["composition"], want.label(), "{name}: {recorded}");
    }
    assert!(SingleScenario::new(&["composition=sometimes".into()], 1, 1).is_err());
}

/// Every pair of a call faces the one hidden field, drawn from `--seed` and
/// `rep` alone: the same for calls of other pair counts and effects, another
/// for another `rep`.
#[test]
fn every_pair_of_a_call_faces_one_field_of_its_seed_and_rep() {
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    let call = |name: &str, effect: &str, rep: &str, pairs| {
        let mut sets = with_effect(effect);
        sets.push(rep);
        single_call(&f, (dir.path(), &m), name, &sets, pairs, 2).unwrap()
    };
    let a = sidecar(&call("a", "effect_pve=0.05", "rep=1", (2, 2)));
    let b = sidecar(&call("b", "effect_pve=0.1", "rep=1", (1, 3)));
    let c = sidecar(&call("c", "effect_pve=0.05", "rep=2", (2, 2)));
    for s in [&a, &b, &c] {
        let field = s["field_sha256"].as_str().unwrap();
        for p in s["pairs"].as_array().unwrap() {
            assert_eq!(p["field_sha256"], field, "{p}");
        }
    }
    assert_eq!(
        a["field_sha256"], b["field_sha256"],
        "the seed and rep alone"
    );
    assert_ne!(a["field_sha256"], c["field_sha256"], "rep draws another");
}

/// A call that fails before it simulates (here its pairs file is missing)
/// still removes an earlier call's table and sidecar under its prefix,
/// which would otherwise pass for this call's.
#[test]
fn a_call_that_fails_early_leaves_no_earlier_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let mut f = fixture(dir.path());
    let m = manifest(dir.path());
    f.pairs_file = dir
        .path()
        .join("no-pairs.tsv")
        .to_string_lossy()
        .into_owned();
    let out = dir.path().join("x").to_string_lossy().into_owned();
    let (table, sidecar) = (lra_simulate_path(&out), lra_simulate_sidecar_path(&out));
    for earlier in [&table, &sidecar] {
        std::fs::write(earlier, "an earlier call's").unwrap();
    }
    let call = single_call(
        &f,
        (dir.path(), &m),
        "x",
        &with_effect("effect_pve=0.05"),
        (2, 2),
        2,
    );
    assert!(call.is_err(), "no pairs file to read");
    assert!(!Path::new(&table).exists(), "the earlier table is gone");
    assert!(!Path::new(&sidecar).exists(), "the earlier sidecar is gone");
}

/// Each method's p column is that method's own two-sided p on its t
/// reference, NaN where its estimate is: a sweep scores each method by its
/// column.
#[test]
fn each_method_s_p_column_is_its_own() {
    use super::super::inference::Estimate;
    use super::super::simulate::SimRow;
    let est = |theta: f64, se: f64, df: f64| Estimate {
        theta,
        se,
        df,
        ..Estimate::nan(100, 50)
    };
    let row = |estimate: Estimate, marginal_cor: Estimate, unadj: Estimate, ipw: Estimate| {
        let mut r = SimRow {
            scenario: Scenario::default(),
            ..super::regions::planted_run(0)
        };
        let w = &mut r.strata[0].row;
        w.effects.competent = estimate;
        w.marginal_cor = marginal_cor;
        w.effects.unadj = unadj;
        w.effects.ipw = ipw;
        r
    };
    // Each method its own t and reference, so no column passes for another.
    let rows = [
        row(
            est(1.0, 0.5, 30.0),
            est(0.3, 0.1, 8.0),
            est(1.0, 1.0, f64::INFINITY),
            est(-2.6, 1.0, 5.0),
        ),
        row(
            est(0.4, 0.2, 12.0),
            Estimate::nan(100, 50),
            est(0.5, 0.2, 40.0),
            Estimate::nan(100, 50),
        ),
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.parquet").to_string_lossy().into_owned();
    super::super::output::write_sim_scored(
        &path,
        &rows,
        None,
        &[true, false],
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    type Method = fn(&SimRow) -> Estimate;
    let methods: [(&str, Method); 4] = [
        ("effect_dr_p", |r| r.estimate()),
        ("marginal_cor_p", |r| r.marginal_cor()),
        ("effect_unadj_p", |r| r.unadj()),
        ("effect_ipw_p", |r| r.ipw()),
    ];
    let names: Vec<&str> = methods.iter().map(|m| m.0).collect();
    let (_, cols) = read_table_columns(&path, &[], &names).unwrap();
    for ((name, of), col) in methods.iter().zip(&cols) {
        for (r, &got) in rows.iter().zip(col) {
            let want = of(r).p();
            if want.is_nan() {
                assert!(got.is_nan(), "{name}: {got} where the estimate is NaN");
            } else {
                assert!(
                    (got - want).abs() <= 1e-6 * want.max(1e-6),
                    "{name}: {got} vs {want}"
                );
            }
        }
    }
    let (_, t) = read_table_columns(&path, &[], &["planted"]).unwrap();
    assert_eq!(t[0], [1.0, 0.0]);
}

/// The score columns are doubles, computed in f64 from the estimates: a p
/// far below single precision's smallest value is kept, positive, where a
/// float would round it to 0 and a sweep's `-log10 p` to infinity. Each
/// method's column is its own, on the normal and on a finite-df t
/// reference. The label stays an integer and the grid's columns keep their
/// float.
#[test]
fn scores_are_written_as_doubles() {
    use super::super::inference::Estimate;
    use super::super::simulate::SimRow;
    use parquet::basic::Type;
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let est = |theta: f64, df: f64| Estimate {
        theta,
        se: 1.0,
        df,
        ..Estimate::nan(100, 50)
    };
    let row = |estimate: Estimate, marginal_cor: Estimate, unadj: Estimate, ipw: Estimate| {
        let mut r = SimRow {
            scenario: Scenario::default(),
            ..super::regions::planted_run(0)
        };
        let w = &mut r.strata[0].row;
        w.effects.competent = estimate;
        w.marginal_cor = marginal_cor;
        w.effects.unadj = unadj;
        w.effects.ipw = ipw;
        r
    };
    let rows = [
        row(
            est(20.1, f64::INFINITY),
            est(25.3, 2000.0),
            est(18.7, f64::INFINITY),
            est(30.9, 5000.0),
        ),
        row(
            est(0.3, 40.0),
            est(-0.2, 8.0),
            est(1.1, f64::INFINITY),
            est(0.7, 12.0),
        ),
    ];
    type Score = fn(&SimRow) -> f64;
    let scores: [(&str, Score); 4] = [
        ("effect_dr_p", |r| r.estimate().p()),
        ("marginal_cor_p", |r| r.marginal_cor().p()),
        ("effect_unadj_p", |r| r.unadj().p()),
        ("effect_ipw_p", |r| r.ipw().p()),
    ];
    for (name, of) in &scores {
        let tiny = of(&rows[0]);
        assert!(
            tiny > 0.0 && tiny < 1e-60,
            "{name}: the p must be positive in f64 and far below f32's smallest: {tiny}"
        );
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.parquet").to_string_lossy().into_owned();
    super::super::output::write_sim_scored(
        &path,
        &rows,
        None,
        &[true, false],
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();

    let names: Vec<&str> = scores.iter().map(|s| s.0).collect();
    let (_, cols) = read_table_columns(&path, &[], &names).unwrap();
    for ((name, of), col) in scores.iter().zip(&cols) {
        for (r, &got) in rows.iter().zip(col) {
            assert_eq!(got, of(r), "{name}: written as computed, not rounded");
        }
    }

    let reader = SerializedFileReader::new(std::fs::File::open(&path).unwrap()).unwrap();
    let schema = reader.metadata().file_metadata().schema_descr_ptr();
    let ty = |name: &str| {
        (0..schema.num_columns())
            .map(|j| schema.column(j))
            .find(|c| c.name() == name)
            .unwrap_or_else(|| panic!("no column {name}"))
            .physical_type()
    };
    for name in names {
        assert_eq!(ty(name), Type::DOUBLE, "{name}");
    }
    assert_eq!(ty("planted"), Type::INT32);
    assert_eq!(
        ty("effect_dr"),
        Type::FLOAT,
        "the grid's columns keep their type"
    );
}

// * Shards

/// `--shard I/N` on every shard of a call, then `pinto lra merge`: the
/// call's table, every scored column bit for bit, for the grid and for one
/// scenario alike.
#[test]
fn simulate_shards_merged_give_the_whole_call() {
    use crate::lr_activity::ligand_effect::pipeline::merge;
    use crate::lr_activity::ligand_effect::shard::{sim_path, Shard};
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let count = 2;

    // the grid: two scenarios of one pair, one per shard
    let grid = one_pair_grid;
    let cols: Vec<&str> = SCORED
        .iter()
        .copied()
        .filter(|&c| c != "effect_dr_p")
        .collect();
    let grid_call = |out: &str, shard: Option<Shard>| {
        with_test_root(&f.reference, || {
            run_grid(&f.inputs(out, &m, 42), grid(), shard)
        })
        .unwrap()
    };
    grid_call(&at("grid"), None);
    let files: Vec<String> = (0..count)
        .map(|index| {
            let s = Shard { index, count };
            let out = at(&format!("gs{index}/o"));
            grid_call(&out, Some(s));
            assert!(
                !Path::new(&lra_simulate_path(&out)).exists(),
                "a shard writes no table"
            );
            sim_path(&out, s)
        })
        .collect();
    // into a folder not made yet
    merge(&files, &at("new/grid_merged")).unwrap();
    let (_, whole) =
        read_table_columns(&lra_simulate_path(&at("grid")), &["ligand"], &cols).unwrap();
    let (_, merged) = read_table_columns(
        &lra_simulate_path(&at("new/grid_merged")),
        &["ligand"],
        &cols,
    )
    .unwrap();
    for ((col, a), b) in cols.iter().zip(&whole).zip(&merged) {
        assert_eq!(bits(a), bits(b), "grid {col}");
    }

    // one scenario on two planted and two null pairs
    let sets = with_effect("effect_pve=0.5");
    let whole = single_call(&f, (dir.path(), &m), "one", &sets, (2, 2), 1).unwrap();
    let files: Vec<String> = (0..count)
        .map(|index| {
            let s = Shard { index, count };
            let name = format!("os{index}");
            let out =
                single_call_shard(&f, (dir.path(), &m), &name, &sets, (2, 2), 1, Some(s)).unwrap();
            sim_path(&out, s)
        })
        .collect();
    merge(&files, &at("one_merged")).unwrap();
    assert_eq!(
        std::fs::read(lra_simulate_path(&whole)).unwrap(),
        std::fs::read(lra_simulate_path(&at("one_merged"))).unwrap(),
        "one scenario: the same table, byte for byte"
    );
    assert_eq!(
        std::fs::read(lra_simulate_by_stratum_path(&whole)).unwrap(),
        std::fs::read(lra_simulate_by_stratum_path(&at("one_merged"))).unwrap(),
        "one scenario: the same table by stratum, byte for byte"
    );
    // shards of the grid and of one scenario never merge together
    let mixed = [
        files[0].clone(),
        sim_path(&at("gs1/o"), Shard { index: 1, count }),
    ];
    assert!(merge(&mixed, &at("mixed")).is_err());
}

/// The random draw: `planted + null` distinct ranks of those available, in
/// rank order, the asked share of each label, a function of the seed alone,
/// and other ranks for other seeds.
#[test]
fn random_labels_draw_distinct_ranks_by_the_seed() {
    let a = random_labels(40, 3, 5, 7);
    assert_eq!(a, random_labels(40, 3, 5, 7), "the seed alone");
    assert_eq!(a.len(), 8);
    assert_eq!(a.iter().filter(|x| x.1).count(), 3);
    assert!(
        a.windows(2).all(|w| w[0].0 < w[1].0),
        "distinct, in rank order"
    );
    assert!(a.iter().all(|x| x.0 < 40));
    let draws: std::collections::HashSet<Vec<(usize, bool)>> =
        (0..8).map(|seed| random_labels(40, 3, 5, seed)).collect();
    assert!(draws.len() > 1, "other seeds draw other pairs");
    // fewer ranks than asked: all of them, each label its share
    let few = random_labels(3, 2, 2, 1);
    assert_eq!(few.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(few.iter().filter(|x| x.1).count(), 2);
}

/// `--pair-assignment random`: the call records its rule and draw seed,
/// other reps draw other pairs where there are more to draw from, and
/// shards of a call draw the same pairs, merging to the whole call.
#[test]
fn random_pairs_change_with_rep_and_shards_agree() {
    use crate::lr_activity::ligand_effect::pipeline::merge;
    use crate::lr_activity::ligand_effect::shard::{sim_path, Shard};
    use crate::lr_activity::ligand_effect::simulate::PairAssignment;
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let random = |rep: &str| {
        let mut sets: Vec<String> = with_effect("effect_pve=0.5")
            .iter()
            .map(|s| s.to_string())
            .collect();
        sets.push(rep.into());
        let mut one = SingleScenario::new(&sets, 1, 1).unwrap();
        one.assignment = PairAssignment::Random;
        one
    };
    let drawn = |s: &serde_json::Value| -> Vec<(String, bool)> {
        s["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p["ligand"].to_string(), p["planted"].as_bool().unwrap()))
            .collect()
    };
    let mut seen = std::collections::HashSet::new();
    let mut eligible = 0;
    for rep in 1..=4 {
        let out = single_call_with(
            &f,
            (&at(&format!("r{rep}")), &m),
            random(&format!("rep={rep}")),
            1,
            None,
        )
        .unwrap();
        let s = sidecar(&out);
        assert_eq!(s["assignment"], "random");
        assert!(s["draw_seed"].is_u64(), "{s}");
        eligible = s["eligible_pairs"].as_u64().unwrap();
        seen.insert(drawn(&s));
    }
    if eligible > 2 {
        assert!(seen.len() > 1, "reps draw other pairs: {seen:?}");
    }

    // rep 3's whole call, from the loop
    let whole = at("r3");
    let count = 2;
    let files: Vec<String> = (0..count)
        .map(|index| {
            let s = Shard { index, count };
            let out = at(&format!("rs{index}/o"));
            single_call_with(&f, (&out, &m), random("rep=3"), 1, Some(s)).unwrap();
            sim_path(&out, s)
        })
        .collect();
    merge(&files, &at("merged")).unwrap();
    assert_eq!(
        std::fs::read(lra_simulate_path(&whole)).unwrap(),
        std::fs::read(lra_simulate_path(&at("merged"))).unwrap(),
        "random pairs: shards merge to the whole call, byte for byte"
    );
    assert_eq!(drawn(&sidecar(&whole)), drawn(&sidecar(&at("merged"))));
}

// * --export

/// A JSON file's value.
fn json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The smallest grid: one pair, one rep, unconfounded, no marker.
fn one_pair_grid() -> GridOpts {
    GridOpts {
        reps: 1,
        pairs: 1,
        confounders: vec![],
        marker: false,
        heterogeneous: false,
        ..GridOpts::default()
    }
}

/// A TSV's header and rows, split on tabs.
fn tsv(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text
        .lines()
        .map(|l| l.split('\t').map(String::from).collect());
    (lines.next().unwrap(), lines.collect())
}

/// `--export` writes all the field methods read: each method run on the
/// exported files alone, as an outside driver runs the published tools on
/// them, gives pinto's results bit for bit, on every stratum of every run
/// (the whole tissue's CellPhoneDB over every type pair, a receiver type's
/// over its own).
#[test]
fn the_export_holds_what_the_field_methods_read() {
    use crate::lr_activity::ligand_effect::field_methods::{
        cellphonedb, niches, response_column, spatialdm, Reading,
    };
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    let out = dir.path().join("sim").to_string_lossy().into_owned();
    let export = dir.path().join("export");
    let codes: Vec<u32> = (0..n_cells()).map(|c| group(c) as u32).collect();
    let names: Vec<Box<str>> = (1..=3).map(|t| format!("CT{t}").into()).collect();
    // coordinates off the f32 grid's round numbers, as real ones are
    let coords: Vec<Option<(f32, f32)>> = (f.coords.iter())
        .map(|c| c.map(|(x, y)| (x * 1.1 + 0.1, y * 0.7 + 0.3)))
        .collect();
    let mut inputs = f.inputs(&out, &m, 42);
    inputs.coords = &coords;
    inputs.cell_type = Some((&codes, &names));
    inputs.settings.plant_cell_types = Some(1);
    let export_dir = export.to_string_lossy().into_owned();
    inputs.settings.simulate_export = Some(&export_dir);
    let grid = one_pair_grid();
    with_test_root(&f.reference, || run_grid(&inputs, grid, None)).unwrap();

    let (head, cells) = tsv(&export.join("cells.tsv"));
    let col = |name: &str| head.iter().position(|h| h == name).unwrap();
    let num = |s: &str| -> f64 { s.parse().unwrap() };
    let points: Vec<(f64, f64)> = (cells.iter())
        .map(|r| (num(&r[col("x")]), num(&r[col("y")])))
        .collect();
    let section: Vec<u32> = (cells.iter())
        .map(|r| u32::from(r[col("section")] != cells[0][col("section")]))
        .collect();
    let type_code: Vec<u32> = (cells.iter())
        .map(|r| r[col("cell_type_code")].parse().unwrap())
        .collect();
    let k = type_code.iter().max().unwrap() + 1;
    let settings: serde_json::Value = json(&export.join("settings.json"));
    let l = settings["spatialdm"]["l"].as_f64().unwrap();
    let single_cell = settings["spatialdm"]["single_cell"].as_bool().unwrap();
    // the test runs read both forms
    assert_eq!(
        settings["field_methods_read"],
        serde_json::json!(["response", "receptor"])
    );

    let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    let (mut runs, mut typed, mut tested, mut fewer) = (0, 0, [0, 0], 0);
    for entry in std::fs::read_dir(&export).unwrap() {
        let run_dir = entry.unwrap().path();
        if !run_dir.is_dir() {
            continue;
        }
        runs += 1;
        let run: serde_json::Value = json(&run_dir.join("run.json"));
        let seed = run["cellphonedb_seed"].as_u64().unwrap();
        let kernel = match run["spatialdm_kernel"].as_str().unwrap() {
            "secreted" => spatialdm::Kernel::Secreted,
            _ => spatialdm::Kernel::Contact,
        };
        let (eh, expr) = tsv(&run_dir.join("expression.tsv"));
        let gene = |prefix: &str| -> Vec<Vec<f64>> {
            (eh.iter().enumerate())
                .filter(|(_, h)| h.starts_with(prefix))
                .map(|(j, _)| expr.iter().map(|r| num(&r[j])).collect())
                .collect()
        };
        let (lig, rec) = (gene("ligand_"), gene("receptor_"));
        let response = gene("response").remove(0);
        let lig: Vec<&[f64]> = lig.iter().map(Vec::as_slice).collect();
        let rec: Vec<&[f64]> = rec.iter().map(Vec::as_slice).collect();
        let (_, members) = tsv(&run_dir.join("members.tsv"));
        let (sh, strata) = tsv(&run_dir.join("strata.tsv"));
        let at = |r: &[String], name: &str| num(&r[sh.iter().position(|h| h == name).unwrap()]);
        assert!(strata.len() > 1, "the whole tissue and each receiver type");
        for s in &strata {
            let name = &s[0];
            // each form's cells and whether each is a receiver
            let of = |form: &str| -> (Vec<usize>, Vec<bool>) {
                (members.iter())
                    .filter(|r| &r[0] == name && r[1] == form)
                    .map(|r| (r[2].parse::<usize>().unwrap(), r[3] == "receiver"))
                    .unzip()
            };
            let members_of = [of("receptor"), of("response")];
            // the response form reads the receivers that can respond, among
            // the stratum's
            let receivers = |(cells, receiver): &(Vec<usize>, Vec<bool>)| -> Vec<usize> {
                (cells.iter().zip(receiver))
                    .filter(|c| *c.1)
                    .map(|c| *c.0)
                    .collect()
            };
            let (all, responding) = (receivers(&members_of[0]), receivers(&members_of[1]));
            assert!(!responding.is_empty(), "{name}");
            assert!(responding.iter().all(|i| all.contains(i)), "{name}");
            fewer += usize::from(responding.len() < all.len());
            let (cells, receiver) = &members_of[1];
            // CellPhoneDB: the stratum's type pair, else every one
            let pair = (!s[2].is_empty()).then(|| {
                let sender = (!s[1].is_empty()).then(|| s[1].parse::<u32>().unwrap());
                (sender, s[2].parse::<u32>().unwrap())
            });
            typed += usize::from(pair.is_some());
            let wanted = |a: u32, b: u32| {
                pair.is_none_or(|(sender, receiver)| b == receiver && sender.is_none_or(|s| a == s))
            };
            // the response form's reading: its least value on the cells and
            // its receivers' median of the shifted response, as written and
            // as computed here
            let reading = Reading {
                floor: at(s, "response_floor"),
                detected_above: at(s, "response_detected_above"),
            };
            let floor = (cells.iter())
                .map(|&i| response[i])
                .fold(f64::INFINITY, f64::min);
            let shifted: Vec<f64> = response.iter().map(|v| v - floor).collect();
            let mut on: Vec<f64> = (cells.iter().zip(receiver))
                .filter(|c| *c.1)
                .map(|c| shifted[*c.0])
                .collect();
            on.sort_by(f64::total_cmp);
            let median = match on.len() % 2 {
                1 => on[on.len() / 2],
                _ => (on[on.len() / 2 - 1] + on[on.len() / 2]) / 2.0,
            };
            assert!(
                same(reading.floor, floor) && same(reading.detected_above, median),
                "{name}"
            );
            // each form: its columns' names, what CellPhoneDB, SpatialDM
            // and co-expression read and its detection threshold, and what
            // NICHES reads
            type Form<'v> = (fn(&str) -> String, Vec<&'v [f64]>, f64, Vec<&'v [f64]>);
            let forms: [Form<'_>; 2] = [
                (str::to_string, rec.clone(), 0.0, rec.clone()),
                (
                    response_column,
                    vec![&shifted[..]],
                    median,
                    vec![&response[..]],
                ),
            ];
            // in `members_of`'s order: the receptor's, then the response's
            for (form, ((named, values, detected_above, nic), (cells, receiver))) in
                forms.into_iter().zip(&members_of).enumerate()
            {
                let at = |name: &str| at(s, &named(name));
                let found = cellphonedb::cluster_pairs(
                    &type_code,
                    k as usize,
                    cells,
                    (&lig, &values, detected_above),
                    wanted,
                    cellphonedb::PERMUTATIONS,
                    seed,
                )
                .as_deref()
                .and_then(cellphonedb::smallest_p);
                let (mean, p, passed) = found.unwrap_or((f64::NAN, f64::NAN, 0));
                tested[form] += usize::from(p.is_finite());
                let m = named("cellphonedb");
                assert!(same(mean, at("cellphonedb_score")), "{name}: {m} mean");
                assert!(same(p, at("cellphonedb_p")), "{name}: {m} p");
                assert_eq!(
                    passed as f64,
                    at("cellphonedb_type_pairs_tested"),
                    "{name}: {m}"
                );
                // SpatialDM and NICHES over the stratum's cells, by section
                let pts: Vec<(f64, f64)> = cells.iter().map(|&i| points[i]).collect();
                let grp: Vec<u32> = cells.iter().map(|&i| section[i]).collect();
                let w = spatialdm::Weights::new(
                    &pts,
                    &grp,
                    spatialdm::WeightOpts::new(kernel, l, single_cell),
                );
                let moran = spatialdm::global_test(
                    &w,
                    &spatialdm::subunit_mean(&lig, cells),
                    &spatialdm::subunit_mean(&values, cells),
                );
                let (i, _, p) = moran.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
                assert!(same(i, at("spatialdm_moran_i")), "{name}: {m} SpatialDM I");
                assert!(same(p, at("spatialdm_p")), "{name}: {m} SpatialDM p");
                let v = niches::neighborhood_to_cell(
                    &niches::Neighbourhoods::new(&pts, &grp, niches::K),
                    &niches::subunit_product(&lig, cells),
                    &niches::subunit_product(&nic, cells),
                );
                let on: Vec<f64> = (v.iter().zip(receiver))
                    .filter(|p| *p.1)
                    .map(|p| *p.0)
                    .collect();
                let mean = on.iter().sum::<f64>() / on.len() as f64;
                assert!(same(mean, at("niches_contact_score")), "{name}: {m} NICHES");
            }
        }
    }
    assert_eq!(runs, 2, "no effect and one planted");
    assert!(
        typed > 0,
        "a receiver type's stratum reads its own type pair"
    );
    assert!(
        tested.iter().all(|&t| t > 0),
        "CellPhoneDB tests some stratum in each form: {tested:?}"
    );
    assert!(fewer > 0, "some stratum has receivers that cannot respond");
    // the call recorded last; another call refused the folder, so no two
    // calls' runs mix in it
    let record: serde_json::Value = json(&export.join("export.json"));
    assert_eq!(record["seed"], 42);
    // another grid, another call (another run key)
    let other = GridOpts {
        heterogeneous: true,
        ..one_pair_grid()
    };
    let e = with_test_root(&f.reference, || run_grid(&inputs, other, None)).unwrap_err();
    assert!(format!("{e:#}").contains("another call's export"), "{e:#}");
    // the same call again, over its finished export or one cut off before
    // its record, writes it again
    let runs_of = || {
        let mut runs: Vec<_> = std::fs::read_dir(&export)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("run-"))
            .collect();
        runs.sort();
        runs
    };
    let before = runs_of();
    for cut_off in [false, true] {
        if cut_off {
            std::fs::remove_file(export.join("export.json")).unwrap();
        }
        with_test_root(&f.reference, || run_grid(&inputs, one_pair_grid(), None)).unwrap();
        assert_eq!(
            json(&export.join("export.json")),
            record,
            "cut off {cut_off}"
        );
        assert_eq!(runs_of(), before, "cut off {cut_off}");
    }
}

/// A sharded call's shards write into one export folder and none records
/// the call: the merge does, once every shard is in.
#[test]
fn a_sharded_export_is_recorded_by_the_merge() {
    use crate::lr_activity::ligand_effect::pipeline::merge;
    use crate::lr_activity::ligand_effect::shard::{sim_path, Shard};
    let dir = tempfile::tempdir().unwrap();
    let f = fixture(dir.path());
    let m = manifest(dir.path());
    let out = dir.path().join("sim").to_string_lossy().into_owned();
    let export = dir.path().join("export");
    let export_dir = export.to_string_lossy().into_owned();
    let mut inputs = f.inputs(&out, &m, 42);
    inputs.settings.simulate_export = Some(&export_dir);
    let count = 2;
    let files: Vec<String> = (0..count)
        .map(|index| {
            let s = Shard { index, count };
            with_test_root(&f.reference, || run_grid(&inputs, one_pair_grid(), Some(s))).unwrap();
            assert!(
                !export.join("export.json").exists(),
                "shard {index} records no call"
            );
            sim_path(&out, s)
        })
        .collect();
    let merged = dir.path().join("merged").to_string_lossy().into_owned();
    merge(&files, &merged).unwrap();
    let record: serde_json::Value = json(&export.join("export.json"));
    assert_eq!(record["seed"], 42);
}
