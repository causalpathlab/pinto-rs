//! The charts fitted on demand, as asked: a receiver type is checked
//! against the cell types the refit reads (the table's `--cell-types`,
//! else the run's newest lupin round), before anything is fitted, and a
//! type a threshold's receivers lack is an error, never an empty panel; a
//! response by dose whose run cannot be read says why in every panel.

use crate::lr_activity::ligand_effect::dose_response::{DoseOpts, DoseScale};
use crate::lr_activity::ligand_effect::potential_outcomes::{ReceiverOutcomes, ThresholdAt};
use crate::lr_activity::ligand_effect::propensity_curves::{
    PropensityCurveMode, PropensityCurveOpts,
};
use crate::util::metadata::LraOptions;
use crate::view::dose_plot::DoseShow;
use crate::view::lra::chart_fits::{
    threshold_panel, DoseRequest, DoseScope, PropensityCut, PropensityRequest, UnknownReceiverType,
};
use std::path::Path;

/// A response by propensity of `pair` on the run at `prefix`, read with
/// `cell_types`, of receivers of `receiver_type`.
fn request(
    prefix: &str,
    pair: &str,
    cell_types: Option<String>,
    receiver_type: &str,
) -> PropensityRequest {
    PropensityRequest {
        manifest: format!("{prefix}.pinto.json").into(),
        pair: pair.into(),
        options: LraOptions {
            cell_types,
            ..LraOptions::default()
        },
        cut: PropensityCut::Thresholds(vec![ThresholdAt::Own]),
        receiver_type: Some(receiver_type.into()),
        mode: PropensityCurveMode::Aipw,
        opts: PropensityCurveOpts {
            draws: 20,
            ..PropensityCurveOpts::default()
        },
    }
}

/// A cell-type table at `path` naming the data's `cells`: the first half
/// CT1, the rest but the last CT2 (the last left unlabelled), and `extra`
/// rows after them.
fn write_types(path: &Path, cells: &[Box<str>], extra: &str) {
    let half = cells.len() / 2;
    let mut t = String::from("cell\tcell_type\n");
    for (i, c) in cells.iter().enumerate().take(cells.len() - 1) {
        t.push_str(&format!("{c}\t{}\n", if i < half { "CT1" } else { "CT2" }));
    }
    t.push_str(extra);
    std::fs::write(path, t).unwrap();
}

#[test]
fn a_type_from_the_runs_lupin_round_passes_the_check() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = super::lra::lra_run(dir.path());
    let cells = contacts.data.column_names().unwrap();
    write_types(&dir.path().join("types.tsv"), &cells, "");
    // the table was made without --cell-types; the run's lupin round has them
    let round = serde_json::json!({
        "annotate": {"source": "run.pinto.json", "argmax": "types.tsv"}
    });
    std::fs::write(format!("{prefix}.L1.a1.lupin.json"), round.to_string()).unwrap();
    // each type the refit reads passes: the fit goes on, and fails later
    // here (the fixture's pair has no response program), not on the type
    for ty in ["CT1", "ct2", "unassigned"] {
        let Err(e) = request(&prefix, "L1:R1", None, ty).fit() else {
            continue;
        };
        assert!(
            e.downcast_ref::<UnknownReceiverType>().is_none(),
            "{ty} refused: {e:#}"
        );
    }
    // and one it does not read is refused, naming those it does
    let Err(e) = request(&prefix, "L1:R1", None, "CT9").fit() else {
        panic!("drawn")
    };
    let unknown = e
        .downcast_ref::<UnknownReceiverType>()
        .unwrap_or_else(|| panic!("not a receiver-type error: {e:#}"));
    assert_eq!(unknown.known, ["CT1", "CT2", "unassigned"]);
}

#[test]
fn a_type_only_on_cells_outside_the_data_is_refused_before_any_fit() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = super::lra::lra_run(dir.path());
    let cells = contacts.data.column_names().unwrap();
    let types = dir.path().join("types.tsv");
    write_types(&types, &cells, "ghost_0\tCT3\nghost_1\tCT3\n");
    let types = Some(types.to_string_lossy().into_owned());
    // a pair lra has no table row for: any fit fails on it, so an error
    // naming the type came before the fit
    let Err(e) = request(&prefix, "NOPE:R1", types, "CT3").fit() else {
        panic!("drawn")
    };
    let unknown = e
        .downcast_ref::<UnknownReceiverType>()
        .unwrap_or_else(|| panic!("not a receiver-type error: {e:#}"));
    assert_eq!(unknown.known, ["CT1", "CT2", "unassigned"]);
    assert_eq!(
        e.to_string(),
        "receiver type CT3 is not among the cell types: CT1, CT2, unassigned"
    );
}

/// One threshold's reads of four receivers, with no cell types.
fn reads_without_types() -> ReceiverOutcomes {
    let four = |v: [f64; 4]| v.to_vec();
    ReceiverOutcomes {
        cell: vec!["a".into(), "b".into(), "c".into(), "d".into()],
        threshold: 0.0,
        link_community: None,
        cell_type_stratum: None,
        exposure: four([2.0, 0.0, 1.0, 0.0]),
        exposed: vec![true, false, true, false],
        competent: vec![true; 4],
        observed: four([3.0, 1.0, 2.0, 1.0]),
        m0: four([1.0; 4]),
        m1: four([2.0; 4]),
        propensity: four([0.6, 0.4, 0.6, 0.4]),
        pooled_m0: four([1.0; 4]),
        pooled_m1: four([2.0; 4]),
        cluster: vec![0, 0, 1, 1],
        cell_type: None,
        cell_type_names: Vec::new(),
        quantile: 0.0,
    }
}

#[test]
fn a_type_a_thresholds_receivers_lack_is_an_error_not_an_empty_panel() {
    let Err(e) = threshold_panel(
        Ok(reads_without_types()),
        Some("CT9"),
        PropensityCurveMode::Aipw,
        &PropensityCurveOpts::default(),
    ) else {
        panic!("an empty panel, not an error")
    };
    assert!(e.downcast_ref::<UnknownReceiverType>().is_some(), "{e:#}");
    // a threshold that could not be read is an empty panel saying why
    assert!(threshold_panel(
        Err("no estimate here".into()),
        Some("CT9"),
        PropensityCurveMode::Aipw,
        &PropensityCurveOpts::default(),
    )
    .is_ok());
}

#[test]
fn a_run_that_cannot_be_read_says_why_in_every_panel() {
    let scope = |name: &str| DoseScope {
        name: name.into(),
        options: LraOptions::default(),
    };
    let request = DoseRequest {
        manifest: "nowhere.pinto.json".into(),
        pair: "L1:R1".into(),
        scale: DoseScale::Log,
        opts: DoseOpts::default(),
        show: DoseShow::default(),
        scopes: vec![scope("whole tissue"), scope("link community 1")],
    };
    // the cause under its context, as a read of the run wraps it
    let read = Err(
        anyhow::anyhow!("no cell it names is a cell of the data").context("--cell-types t.tsv")
    );
    let panels = request.fit_group(&[0, 1], read);
    assert_eq!(panels.len(), 2);
    for p in &panels {
        let why = p.curve.as_ref().expect_err("why not");
        assert!(
            why.contains("--cell-types t.tsv") && why.contains("no cell it names"),
            "{}: {why}",
            p.scope
        );
    }
}

/// The command line names its own flag when the receiver type is unknown.
#[test]
fn an_unknown_receiver_type_names_the_flag_that_gave_it() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = super::lra::lra_run(dir.path());
    let png = dir.path().join("p.png");
    let args = super::view_args(
        &prefix,
        &[
            "--pair",
            "L1:R1",
            "--plot",
            "propensity",
            "--propensity-receiver-type",
            "CT9",
            "--png",
            &png.to_string_lossy(),
        ],
    );
    let e = crate::view::write_still(&args).expect_err("refused");
    assert!(
        e.to_string()
            .starts_with("--propensity-receiver-type: receiver type CT9"),
        "{e:#}"
    );
}
