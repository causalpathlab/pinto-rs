//! `view_lra`'s `start` asks `run_lra` for the command the terminal's
//! ctrl+r builds from the same options.

use super::*;
use crate::lr_activity::args::LraMethod;

#[test]
fn a_subset_run_passes_what_the_terminal_passes() {
    let options = LraOptions {
        // absolute, as run_lra writes paths out in full
        lr_pairs: Some("/data/pairs.tsv".into()),
        targets: vec!["/data/t.tsv".into()],
        seed: 7,
        null_permutations: Some(3),
        field_methods: Some(crate::util::metadata::FieldMethodsRecord {
            spatialdm_l_given: Some(25.0),
            spatialdm_categories: Some("/data/categories.tsv".into()),
            spatialdm_single_cell: false,
            read: crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
            ..Default::default()
        }),
        ..LraOptions::default()
    };
    let only = vec!["L1:R1".to_string(), "L2:R2".to_string()];
    let manifest = Path::new("r.pinto.json");
    let a = crate::mcp::parse(subset_args(manifest, "r", &options, &only)).unwrap();
    let mut mcp =
        super::super::lra::lra_argv(&a, LraMethod::ContactEffect, Some("r.pinto.json"), "r");
    let mut tui = options.argv(
        Some("r.pinto.json"),
        Some("r"),
        LraMethod::ContactEffect,
        &only,
    );
    mcp.sort();
    tui.sort();
    assert!(
        tui.contains(&"--field-methods-read=response,receptor".to_string()),
        "{tui:?}"
    );
    assert_eq!(mcp, tui);
}

#[test]
fn a_subset_of_a_link_community_table_runs_in_its_community() {
    let options = LraOptions {
        link_community: Some(3),
        ..LraOptions::default()
    };
    let only = vec!["L1:R1".to_string()];
    let manifest = Path::new("r.pinto.json");
    let a = crate::mcp::parse(subset_args(manifest, "r", &options, &only)).unwrap();
    let mut mcp =
        super::super::lra::lra_argv(&a, LraMethod::ContactEffect, Some("r.pinto.json"), "r");
    // the community comes with the options; the terminal adds the fitted
    // --min-receivers (lra_command)
    let mut tui = options.argv(
        Some("r.pinto.json"),
        Some("r"),
        LraMethod::ContactEffect,
        &only,
    );
    tui.push("--min-receivers=1".to_string());
    mcp.sort();
    tui.sort();
    assert_eq!(mcp, tui);
    assert!(mcp.contains(&"--link-community=3".to_string()), "{mcp:?}");
    assert!(mcp.contains(&"--min-receivers=1".to_string()), "{mcp:?}");
}
