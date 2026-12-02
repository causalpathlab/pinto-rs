//! `pinto lra` stratified by link community (its default on a run with them): the whole tissue and every link
//! community large enough, in one run, collected into one table with a
//! `link_community` column.

use super::marginal_run::{
    run_on_the_test_tissue, test_tissue_contacts, test_tissue_row, with_test_tissue_inputs,
    TestRunChoices,
};
use crate::lr_activity::ligand_effect::link_community_scope::table_and_thresholds_paths;
use crate::lr_activity::ligand_effect::output::collect::by_link_community_path;
use crate::lr_activity::ligand_effect::stratified::run_stratified;
use crate::lr_activity::ligand_effect::{RunInputs, Settings};
use crate::util::metadata::PintoMetadata;
use legume_numeric::matrix::parquet::read_table_columns;
use std::path::Path;

/// Each test-tissue contact's community: 3 for the few contacts within the
/// top row's first three cells (too few receivers to fit), 1 for the rest of
/// those within the top 12 rows, 2 for every other.
fn three_communities() -> Vec<i64> {
    let column = |c: usize| c % 20;
    test_tissue_contacts()
        .iter()
        .map(|&(i, j)| {
            let (ri, rj) = (test_tissue_row(i), test_tissue_row(j));
            if ri == 0 && rj == 0 && column(i) < 3 && column(j) < 3 {
                3
            } else if ri < 12 && rj < 12 {
                1
            } else {
                2
            }
        })
        .collect()
}

fn choices(link_community: Option<(i64, &[i64])>) -> TestRunChoices<'_> {
    TestRunChoices {
        only: &[],
        shard: None,
        link_community,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    }
}

fn manifest_in(dir: &Path) -> std::path::PathBuf {
    let manifest = dir.join("run.pinto.json");
    PintoMetadata {
        command: "lra".into(),
        ..Default::default()
    }
    .write(&manifest)
    .unwrap();
    manifest
}

#[test]
fn one_stratified_run_writes_the_whole_tissue_and_each_community_as_their_own_runs_do() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = manifest_in(dir.path());
    let communities = three_communities();
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();

    // the stratified run: no --link-community, the contacts' communities given
    let out = at("strat");
    let ran = with_test_tissue_inputs(
        dir.path(),
        &out,
        &manifest,
        &choices(Some((0, &communities))),
        |inp| {
            run_stratified(&RunInputs {
                settings: Settings {
                    link_community: None,
                    ..inp.settings.clone()
                },
                ..*inp
            })
        },
    )
    .unwrap();
    assert_eq!(ran.fitted, [1, 2]);
    assert_eq!(ran.skipped.len(), 1, "{:?}", ran.skipped);
    assert_eq!(ran.skipped[0].0, 3);
    assert!(
        ran.skipped[0].1.contains("receivers"),
        "{}",
        ran.skipped[0].1
    );
    assert_eq!(ran.table, by_link_community_path(&out));
    super::marginal_run::assert_every_line_has_every_method(
        &ran.table,
        &["link_community", "section"],
    );
    // each community's lines as its own table wrote them, collected
    use super::stratum_kind::{assert_every_line_names_its_stratum_kind, kind_set};
    assert_eq!(
        assert_every_line_names_its_stratum_kind(&ran.table, &["link_community", "section"]),
        kind_set(&[
            "whole",
            "section",
            "receiver_type",
            "link_community",
            "link_community,section",
            "link_community,receiver_type",
        ])
    );

    // each part as the run of its own writes it
    let whole = at("whole");
    run_on_the_test_tissue(dir.path(), &whole, &manifest, &choices(None));
    let own_community = |k: i64| {
        let o = at(&format!("own{k}"));
        run_on_the_test_tissue(dir.path(), &o, &manifest, &choices(Some((k, &communities))));
        table_and_thresholds_paths(&o, &[], Some(k))
    };
    let parts = [
        (table_and_thresholds_paths(&whole, &[], None), None),
        (own_community(1), Some(1)),
        (own_community(2), Some(2)),
    ];
    for ((table, thresholds), k) in parts {
        let (ours, our_thresholds) = table_and_thresholds_paths(&out, &[], k);
        for (a, b) in [(&table, &ours), (&thresholds, &our_thresholds)] {
            assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap(), "{b}");
        }
    }

    // one table, each pair under every scope fitted (the pairs here share a
    // receptor, so their ligands name them)
    let (labels, _) = read_table_columns(&ran.table, &["link_community", "ligand"], &[]).unwrap();
    let mut scopes: Vec<&str> = labels[0].iter().map(AsRef::as_ref).collect();
    scopes.dedup();
    assert_eq!(scopes, ["all", "1", "2"]);
    let pairs_under = |scope: &str| {
        labels[0]
            .iter()
            .zip(&labels[1])
            .filter(|(s, _)| &***s == scope)
            .map(|(_, p)| p.clone())
            .collect::<Vec<_>>()
    };
    assert!(!pairs_under("all").is_empty());
    for k in ["1", "2"] {
        assert_eq!(pairs_under(k), pairs_under("all"), "community {k}");
    }
}

#[test]
fn a_stratified_run_needs_the_contacts_communities_and_no_single_community() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = manifest_in(dir.path());
    let communities = three_communities();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    // without communities on the contacts
    let e = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices(None), run_stratified)
        .unwrap_err()
        .to_string();
    assert!(e.contains("link communit"), "{e}");
    // with --link-community as well
    let e = with_test_tissue_inputs(
        dir.path(),
        &out,
        &manifest,
        &choices(Some((1, &communities))),
        run_stratified,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("--link-community"), "{e}");
}

/// A full run clears an earlier run's collected tables before it starts, so
/// one that estimates the whole tissue alone never leaves them beside its
/// own table; with none there, nothing to clear.
#[test]
fn a_full_run_clears_earlier_collected_tables() {
    use crate::lr_activity::ligand_effect::cell_type_strata::by_cell_type_path;
    use crate::lr_activity::ligand_effect::stratified::remove_earlier_collected_tables;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let (by_link, by_type) = (by_link_community_path(&out), by_cell_type_path(&out));
    for earlier in [&by_link, &by_type] {
        std::fs::write(earlier, "an earlier run's").unwrap();
    }
    let own = table_and_thresholds_paths(&out, &[], None).0;
    std::fs::write(&own, "this run's").unwrap();
    remove_earlier_collected_tables(&out).unwrap();
    assert!(!Path::new(&by_link).exists() && !Path::new(&by_type).exists());
    assert!(
        Path::new(&own).exists(),
        "the run's own table is not collected"
    );
    remove_earlier_collected_tables(&out).unwrap();
}
