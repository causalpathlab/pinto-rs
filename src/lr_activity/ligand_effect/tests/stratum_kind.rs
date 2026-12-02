//! Every lra table line's `stratum_kind`: the run's stratum, then the
//! line's scope within it.

use crate::lr_activity::ligand_effect::cell_type_strata::CellTypeStratum;
use crate::lr_activity::ligand_effect::link_community_scope::StratumKind;
use crate::lr_activity::ligand_effect::rows::stratum_kind;
use crate::lr_activity::ligand_effect::tissue::Scope;
use legume_numeric::matrix::parquet::read_table_columns;
use std::collections::BTreeSet;

#[test]
fn the_stratum_kind_names_the_runs_stratum_then_the_lines_scope() {
    let receiver_type = StratumKind::CellTypes(CellTypeStratum {
        sender: None,
        receiver: 1,
    });
    let type_pair = StratumKind::CellTypes(CellTypeStratum {
        sender: Some(0),
        receiver: 1,
    });
    let scopes = [
        Scope::All,
        Scope::Section(1),
        Scope::Region(2),
        Scope::CellType(3),
    ];
    let kinds = |run: Option<StratumKind>| scopes.map(|s| stratum_kind(run, s).to_string());
    assert_eq!(kinds(None), ["whole", "section", "region", "receiver_type"]);
    assert_eq!(
        kinds(Some(StratumKind::LinkCommunity(4))),
        [
            "link_community",
            "link_community,section",
            "link_community,region",
            "link_community,receiver_type",
        ]
    );
    assert_eq!(
        kinds(Some(receiver_type))[..3],
        [
            "receiver_type",
            "receiver_type,section",
            "receiver_type,region"
        ]
    );
    assert_eq!(
        kinds(Some(type_pair))[..3],
        ["type_pair", "type_pair,section", "type_pair,region"]
    );
}

/// Every line of the table at `path` names its stratum in `stratum_kind`,
/// as read independently off its label columns `label_columns` (each by its
/// name, `section` among them): the run's stratum from `link_community`
/// (not `all`), or from `sender_type` and `receiver_type` (`*` any; a named
/// sender a type pair), then the line's scope from `section` (`all` none,
/// `type:` a receiving type, `region:` a region, else a section), `whole`
/// for neither. The kinds the table holds.
pub(super) fn assert_every_line_names_its_stratum_kind(
    path: &str,
    label_columns: &[&str],
) -> BTreeSet<String> {
    let columns: Vec<&str> = label_columns
        .iter()
        .copied()
        .chain(["stratum_kind"])
        .collect();
    let (s, _) = read_table_columns(path, &columns, &[]).unwrap();
    let lines = s[0].len();
    assert!(lines > 0, "{path}: no lines");
    let mut kinds = BTreeSet::new();
    for i in 0..lines {
        let label = |name: &str| {
            label_columns
                .iter()
                .position(|c| *c == name)
                .map(|k| &*s[k][i])
        };
        let run_level = match (
            label("link_community"),
            label("sender_type"),
            label("receiver_type"),
        ) {
            (Some(k), _, _) if k != "all" => Some("link_community"),
            (_, Some(sender), Some(receiver)) if sender != "*" && receiver != "*" => {
                Some("type_pair")
            }
            (_, _, Some(receiver)) if receiver != "*" => Some("receiver_type"),
            _ => None,
        };
        let section = label("section").expect("a section column");
        let scope_level = if section == "all" {
            None
        } else if section.starts_with("type:") {
            Some("receiver_type")
        } else if section.starts_with("region:") {
            Some("region")
        } else {
            Some("section")
        };
        let levels: Vec<&str> = run_level.into_iter().chain(scope_level).collect();
        let want = match levels.is_empty() {
            true => "whole".to_string(),
            false => levels.join(","),
        };
        let have = &*s[label_columns.len()][i];
        assert_eq!(have, want, "{path}: line {i}");
        kinds.insert(want);
    }
    kinds
}

/// `kinds` as a set, to hold [`assert_every_line_names_its_stratum_kind`]'s
/// against.
pub(super) fn kind_set(kinds: &[&str]) -> BTreeSet<String> {
    kinds.iter().map(|k| k.to_string()).collect()
}
