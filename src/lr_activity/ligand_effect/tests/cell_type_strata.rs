//! `pinto lra` stratified by cell type: each receiving cell type, and each sending →
//! receiving pair, fitted on its own and collected with the whole tissue
//! into one long table.

use super::marginal_run::{with_test_tissue_inputs, TestRunChoices};
use super::simulate::fixture_typed;
use crate::lr_activity::ligand_effect::cell_type_strata::*;
use crate::lr_activity::ligand_effect::link_community_scope::CommunityNotFitted;
use crate::lr_activity::ligand_effect::stratified::run_strata;
use crate::lr_activity::ligand_effect::RunInputs;
use crate::util::metadata::PintoMetadata;
use legume_numeric::matrix::parquet::read_table_columns;

#[test]
fn the_strata_are_every_receiving_type_then_every_pair_with_a_contact() {
    let f = fixture_typed(true);
    let strata = cell_type_strata(&f.tissue);
    let names = &f.tissue.cell_type_names;
    let named: Vec<(String, String)> = strata
        .iter()
        .map(|s| {
            let n = s.names(names);
            (n.sender_type, n.receiver_type)
        })
        .collect();
    let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
    assert_eq!(
        named,
        [
            pair("*", "T0"),
            pair("*", "T1"),
            pair("T0", "T0"),
            pair("T1", "T0"),
            pair("T0", "T1"),
            pair("T1", "T1"),
        ]
    );
    assert_eq!(strata[0].names(names).tag(), "any-to-T0");
    assert_eq!(strata[3].names(names).tag(), "T1-to-T0");
    assert_eq!(strata[3].names(names).label(), "cell types T1 -> T0");
    assert!(cell_type_strata(&fixture_typed(false).tissue).is_empty());
}

/// A pair stratum's receivers are the receiving type's cells touching the
/// sending type, their exposure through those contacts alone; a receiving
/// type's are all its cells with a contact, through every one.
#[test]
fn a_strata_scope_holds_its_receivers_and_their_links() {
    let f = fixture_typed(true);
    let t = &f.tissue;
    let codes = t.cell_type.as_ref().unwrap();
    let any = cell_type_scope(
        t,
        CellTypeStratum {
            sender: None,
            receiver: 0,
        },
        0,
        1,
    )
    .unwrap();
    let from_1 = cell_type_scope(
        t,
        CellTypeStratum {
            sender: Some(1),
            receiver: 0,
        },
        1,
        1,
    )
    .unwrap();
    for i in 0..t.n() {
        let of_type = codes[i] == 0 && t.contacts.degree(i) > 0;
        assert_eq!(any.in_community[i], of_type, "row {i}");
        if any.in_community[i] {
            assert_eq!(any.exposure_contacts.adj[i].len(), t.contacts.adj[i].len());
        }
        let touches_1 = codes[i] == 0 && t.contacts.adj[i].iter().any(|&j| codes[j as usize] == 1);
        assert_eq!(from_1.in_community[i], touches_1, "row {i}");
        if from_1.in_community[i] {
            assert!(from_1.exposure_contacts.adj[i]
                .iter()
                .all(|&j| codes[j as usize] == 1));
        }
    }
    assert!(from_1.receiver_rows.len() < any.receiver_rows.len());
    let too_few = cell_type_scope(
        t,
        CellTypeStratum {
            sender: None,
            receiver: 0,
        },
        0,
        1_000_000,
    )
    .err()
    .expect("a stratum below --min-receivers is refused");
    assert!(too_few.downcast_ref::<CommunityNotFitted>().is_some());
}

/// One run writes the whole tissue's table, each stratum's, and the long
/// table: every pair under every fitted stratum, `*` marking any type.
#[test]
fn a_by_cell_type_run_collects_every_stratum_in_one_long_table() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("run.pinto.json");
    PintoMetadata {
        command: "lra".into(),
        ..Default::default()
    }
    .write(&manifest)
    .unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let choices = TestRunChoices {
        only: &[],
        shard: None,
        link_community: None,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    };
    let (by_link, by_type) =
        with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
            run_strata(
                &RunInputs {
                    settings: crate::lr_activity::ligand_effect::Settings {
                        min_receivers: 20,
                        ..inp.settings.clone()
                    },
                    ..*inp
                },
                false,
                true,
            )
        })
        .unwrap();
    assert!(by_link.is_none());
    let by_type = by_type.unwrap();
    assert!(!by_type.fitted.is_empty());
    super::marginal_run::assert_every_line_has_every_method(
        &by_type.table,
        &["sender_type", "receiver_type", "section"],
    );
    let (strings, numbers) = read_table_columns(
        &by_type.table,
        &["sender_type", "receiver_type", "section", "ligand"],
        &[
            "n_receivers",
            "effect_outcome",
            "effect_dr",
            "effect_ipw",
            "effect_unadj",
        ],
    )
    .unwrap();
    let stratum = |i: usize| (&*strings[0][i], &*strings[1][i]);
    let whole_pairs = (0..strings[0].len())
        .filter(|&i| stratum(i) == ("*", "*") && &*strings[2][i] == "all")
        .count();
    assert!(whole_pairs > 0);
    for (a, b) in &by_type.fitted {
        let rows: Vec<usize> = (0..strings[0].len())
            .filter(|&i| stratum(i) == (a.as_str(), b.as_str()) && &*strings[2][i] == "all")
            .collect();
        assert_eq!(rows.len(), whole_pairs, "{a} -> {b}");
        let whole_n = (0..strings[0].len())
            .find(|&i| stratum(i) == ("*", "*") && &*strings[2][i] == "all")
            .map(|i| numbers[0][i])
            .unwrap();
        assert!(
            rows.iter().all(|&i| numbers[0][i] < whole_n),
            "{a} -> {b} has fewer receivers"
        );
        let (table, _) = table_and_thresholds_paths(&out, &CellTypeStratum::tag_of(a, b));
        assert!(std::path::Path::new(&table).exists(), "{table}");
    }
    // a stratum's table is not the run's: the manifest records the whole
    // tissue's alone
    let recorded = PintoMetadata::read(&manifest)
        .unwrap()
        .outputs
        .lra
        .table
        .unwrap();
    assert!(recorded.ends_with("o.lra.parquet"), "{recorded}");
}
