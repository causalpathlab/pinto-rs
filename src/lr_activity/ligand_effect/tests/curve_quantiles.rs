//! `--curve-quantiles`: the thresholds the curve visits and the estimate
//! averages over. The default writes the tables it always wrote; other
//! quantiles add their points; shards run with other quantiles do not
//! merge; and the flag takes only quantiles in (0, 1).

use super::super::options::{CurveQuantiles, CURVE_QUANTILES, MAX_CURVE_QUANTILES};
#[cfg(feature = "view")]
use super::super::output::read_curves;
use super::super::output::thresholds_beside;
use super::super::pipeline::{merge, run};
use super::super::shard::Shard;
use super::super::RunInputs;
use super::lra_path;
use super::marginal_run::{with_test_tissue_inputs, TestRunChoices};
use crate::util::metadata::PintoMetadata;
use std::path::Path;

/// `pinto lra` on the test tissue into `out` with `quantiles` (the default
/// when `None`), as a `shard` of the run or whole.
fn run_with(
    dir: &Path,
    out: &str,
    manifest: &Path,
    quantiles: Option<&[f64]>,
    shard: Option<Shard>,
) -> anyhow::Result<()> {
    let choices = TestRunChoices {
        only: &[],
        shard,
        link_community: None,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    };
    with_test_tissue_inputs(dir, out, manifest, &choices, |inp| {
        let mut settings = inp.settings.clone();
        if let Some(q) = quantiles {
            settings.curve_quantiles = CurveQuantiles::new(q).unwrap();
        }
        run(&RunInputs { settings, ..*inp })
    })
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
fn the_quantiles_are_checked_sorted_and_kept_once() {
    let q = CurveQuantiles::new(&[0.75, 0.25, 0.5, 0.25]).unwrap();
    assert_eq!(q.as_slice(), &[0.25, 0.5, 0.75]);
    assert_eq!(q, CurveQuantiles::default());
    assert_eq!(CurveQuantiles::default().as_slice(), &CURVE_QUANTILES);
    for bad in [&[0.0][..], &[1.0], &[-0.1], &[f64::NAN], &[]] {
        assert!(CurveQuantiles::new(bad).is_err(), "{bad:?}");
    }
    let many: Vec<f64> = (1..=MAX_CURVE_QUANTILES + 1)
        .map(|k| k as f64 / (MAX_CURVE_QUANTILES + 2) as f64)
        .collect();
    assert!(CurveQuantiles::new(&many).is_err());
    assert!(CurveQuantiles::new(&many[..MAX_CURVE_QUANTILES]).is_ok());
}

#[test]
fn the_default_quantiles_write_the_tables_they_always_wrote() {
    // the default, given in another order, writes the same bytes as left
    // out, and the manifest records no quantiles for it
    let dir = tempfile::tempdir().unwrap();
    let manifest = manifest_in(dir.path());
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let (a, b) = (at("a"), at("b"));
    run_with(dir.path(), &a, &manifest, None, None).unwrap();
    run_with(dir.path(), &b, &manifest, Some(&[0.75, 0.5, 0.25]), None).unwrap();
    for (x, y) in [
        (lra_path(&a), lra_path(&b)),
        (
            thresholds_beside(&lra_path(&a)),
            thresholds_beside(&lra_path(&b)),
        ),
    ] {
        assert_eq!(
            std::fs::read(&x).unwrap(),
            std::fs::read(&y).unwrap(),
            "{y}"
        );
    }
    let text = std::fs::read_to_string(&manifest).unwrap();
    assert!(
        !text.contains("curve_quantiles"),
        "a default run records none"
    );
}

#[cfg(feature = "view")]
#[test]
fn more_quantiles_add_their_points_and_are_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = manifest_in(dir.path());
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let (three, five) = (at("three"), at("five"));
    run_with(dir.path(), &three, &manifest, None, None).unwrap();
    let qs = [0.1, 0.3, 0.5, 0.7, 0.9];
    run_with(dir.path(), &five, &manifest, Some(&qs), None).unwrap();
    let c3 = read_curves(&thresholds_beside(&lra_path(&three))).unwrap();
    let c5 = read_curves(&thresholds_beside(&lra_path(&five))).unwrap();
    let points = |c: &super::super::output::Curves| c.values().map(Vec::len).sum::<usize>();
    assert!(
        points(&c5) > points(&c3),
        "{} points with five quantiles, {} with three",
        points(&c5),
        points(&c3)
    );
    // each pair's points: τ = 0, the quantiles its arms allow, its own
    for curve in c5.values() {
        assert!(curve.len() <= 2 + qs.len(), "{} points", curve.len());
    }
    let text = std::fs::read_to_string(&manifest).unwrap();
    assert!(
        text.contains("curve_quantiles"),
        "the quantiles are recorded"
    );
}

#[test]
fn shards_with_other_quantiles_do_not_merge() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = manifest_in(dir.path());
    let at = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let count = 2;
    let files: Vec<String> = (0..count)
        .map(|index| {
            let s = Shard { index, count };
            let out = at(&format!("shard{index}/o"));
            // the second shard with other quantiles
            let q = (index == 1).then_some(&[0.2, 0.8][..]);
            run_with(dir.path(), &out, &manifest, q, Some(s)).unwrap();
            super::super::link_community_scope::shard_path(&out, s, None)
        })
        .collect();
    let err = merge(&files, &at("merged")).unwrap_err().to_string();
    assert!(err.contains("another run"), "{err}");
}
