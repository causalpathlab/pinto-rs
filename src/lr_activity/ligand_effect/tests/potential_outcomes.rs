//! A pair's potential outcomes per receiver: each estimator's `Y(0)` and
//! `Y(1)` by the formulas, and the doubly robust effects averaged by the
//! overlap weights equal to lra's own estimate at the threshold.

use super::super::options::COMPETENCE_GRID;
use super::super::output::{read_curves, read_pair_rows, thresholds_beside, Estimator};
use super::super::potential_outcomes::{
    dose_group_outcomes, receiver_outcomes, receiver_outcomes_at, DoseCutoffs, ReceiverOutcomes,
    ThresholdAt, SEARCH_GRID,
};
use super::lra_path;
use super::marginal_run::{run_on_the_test_tissue, with_test_tissue_inputs, TestRunChoices};

#[test]
fn each_estimator_reads_its_potential_outcomes() {
    // an exposed and an unexposed competent receiver, and one not competent
    let reads = ReceiverOutcomes {
        cell: vec!["a".into(), "b".into(), "c".into()],
        threshold: 0.0,
        link_community: None,
        cell_type_stratum: None,
        exposure: vec![2.0, 0.0, 1.0],
        exposed: vec![true, false, true],
        competent: vec![true, true, false],
        observed: vec![3.0, 1.0, 5.0],
        m0: vec![1.0, 0.5, 1.0],
        m1: vec![2.0, 1.5, 2.0],
        propensity: vec![0.8, 0.25, 0.5],
        // pooled over the folds: unlike the held-out ones, so a mix-up shows
        pooled_m0: vec![1.25, 0.75, 1.25],
        pooled_m1: vec![2.25, 1.75, 2.25],
        cluster: vec![0, 0, 1],
        cell_type: None,
        cell_type_names: Vec::new(),
        quantile: 0.0,
    };
    // the outcome model as drawn: pooled
    let (y0, y1) = reads.potential(Estimator::Outcome);
    assert_eq!((y0[0], y1[0], y0[1], y1[1]), (1.25, 2.25, 0.75, 1.75));
    let (y0, y1) = reads.potential(Estimator::Ipw);
    assert_eq!((y0[0], y1[0]), (0.0, 3.0 / 0.8));
    assert_eq!((y0[1], y1[1]), (1.0 / 0.75, 0.0));
    let (y0, y1) = reads.potential(Estimator::Dr);
    assert_eq!((y0[0], y1[0]), (1.0, 2.0 + (3.0 - 2.0) / 0.8));
    assert_eq!((y0[1], y1[1]), (0.5 + (1.0 - 0.5) / 0.75, 1.5));
    // not competent: none
    assert!(y0[2].is_nan() && y1[2].is_nan());
    // the individual effect: responders alone (exposed, competent), y − m₀
    let individual = reads.individual();
    assert_eq!(individual[0], 3.0 - 1.25);
    assert!(individual[1].is_nan() && individual[2].is_nan());
}

/// The doubly robust effects, averaged over the competent receivers by the
/// overlap weights `e(1 − e)`, are lra's estimate at that threshold: the
/// pair's curve point there.
#[test]
fn the_doubly_robust_effects_average_to_lras_estimate_at_the_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let manifest = dir.path().join("run.pinto.json");
    let only = ["GENE1:GENE2".into()];
    let full = TestRunChoices {
        only: &[],
        shard: None,
        link_community: None,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    };
    run_on_the_test_tissue(dir.path(), &out, &manifest, &full);
    let choices = TestRunChoices {
        only: &only,
        ..full
    };
    let table = lra_path(&out);
    let (rows, _) = read_pair_rows(&table).unwrap();
    let row = rows.iter().find(|r| r.name() == "GENE1:GENE2").unwrap();
    let curves = read_curves(&thresholds_beside(&table)).unwrap();
    let curve = &curves[&("GENE1".into(), "GENE2".into())];
    let at = curve
        .iter()
        .min_by(|a, b| {
            (a.tau - row.threshold)
                .abs()
                .total_cmp(&(b.tau - row.threshold).abs())
        })
        .unwrap();
    assert!(
        (at.tau - row.threshold).abs() < 1e-4,
        "{} vs {}",
        at.tau,
        row.threshold
    );
    // the thresholds table holds the outcome regression's effect beside it
    assert!(curve.iter().any(|p| p.outcome.is_finite()));
    assert_eq!(
        at.by(Estimator::Outcome).effect.to_bits(),
        at.outcome.to_bits()
    );
    assert!(at.by(Estimator::Ipw).effect.is_nan());

    let reads = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes(inp, Some(row.threshold), &[])
    })
    .unwrap();
    assert_close(overlap_weighted_dr(&reads), at.effect, "at the own τ");
    // and at the τ the viewer draws, where the average leans most
    let at_top = curve
        .iter()
        .min_by(|a, b| {
            (a.tau - row.tau_top)
                .abs()
                .total_cmp(&(b.tau - row.tau_top).abs())
        })
        .unwrap();
    let reads_at_top = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes(inp, Some(at_top.tau), &[])
    })
    .unwrap();
    assert_close(
        overlap_weighted_dr(&reads_at_top),
        at_top.effect,
        "at tau_top",
    );
    // what is drawn of the outcome model is pooled over its folds: its
    // effect is one value per competence level and receiver cell type (its
    // effect modifiers), whichever fold holds a receiver out, while the
    // held-out ones differ by fold
    let distinct = |of: &dyn Fn(usize) -> f64| {
        let mut v: Vec<i64> = (0..reads.cell.len())
            .filter(|&i| reads.competent[i] && reads.propensity[i].is_finite())
            .map(|i| (of(i) * 1e9).round() as i64)
            .collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    };
    let pooled = distinct(&|i| reads.pooled_m1[i] - reads.pooled_m0[i]);
    let held_out = distinct(&|i| reads.m1[i] - reads.m0[i]);
    assert!(
        pooled <= (COMPETENCE_GRID.len() + 1) * super::type_names().len(),
        "{pooled} pooled effects"
    );
    assert!(
        held_out > pooled,
        "{held_out} held-out vs {pooled} pooled effects"
    );
    // and the pooled predictions are each fold model's, averaged
    for i in 0..reads.cell.len() {
        assert_eq!(reads.pooled_m0[i].is_finite(), reads.m0[i].is_finite());
    }
    let individual = reads.individual();
    for i in 0..reads.cell.len() {
        let responder = reads.exposed[i] && reads.competent[i] && reads.m0[i].is_finite();
        assert_eq!(individual[i].is_finite(), responder);
    }
}

/// The doubly robust effects averaged over the receivers fitted by the
/// overlap weights `e(1 − e)`.
fn overlap_weighted_dr(reads: &ReceiverOutcomes) -> f64 {
    let (y0, y1) = reads.potential(Estimator::Dr);
    let (mut weighted, mut total) = (0.0, 0.0);
    for i in 0..y0.len() {
        if y0[i].is_finite() {
            let e = reads.propensity[i];
            weighted += e * (1.0 - e) * (y1[i] - y0[i]);
            total += e * (1.0 - e);
        }
    }
    weighted / total
}

/// Equal to the curve's stored precision.
fn assert_close(got: f64, curve: f64, at: &str) {
    assert!(
        (got - curve).abs() < 1e-5 * (1.0 + curve.abs()),
        "{at}: {got} vs the curve's {curve}"
    );
}

/// Under `--link-community`, the individual effect is the community's
/// alone: exposure through its links, responders inside it, every other
/// receiver without a value.
#[test]
fn a_link_community_table_draws_only_its_own_responders() {
    use super::marginal_run::{test_tissue_contacts, test_tissue_row};
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let manifest = dir.path().join("run.pinto.json");
    // community 1: the contacts within the top 12 rows of each section
    let communities: Vec<i64> = test_tissue_contacts()
        .iter()
        .map(|&(i, j)| {
            if test_tissue_row(i) < 12 && test_tissue_row(j) < 12 {
                1
            } else {
                2
            }
        })
        .collect();
    let only = ["GENE1:GENE2".into()];
    let choices = |link_community| TestRunChoices {
        only: &only,
        shard: None,
        link_community,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    };
    let read = |c: &TestRunChoices<'_>| {
        with_test_tissue_inputs(dir.path(), &out, &manifest, c, |inp| {
            receiver_outcomes(inp, None, &[])
        })
        .unwrap()
    };
    let row_of = |name: &str| {
        let digits: String = name[1..].chars().take_while(char::is_ascii_digit).collect();
        test_tissue_row(digits.parse().unwrap())
    };
    let responders_below = |reads: &ReceiverOutcomes| {
        let individual = reads.individual();
        (0..reads.cell.len())
            .filter(|&i| individual[i].is_finite())
            .filter(|&i| row_of(&reads.cell[i]) >= 12)
            .count()
    };
    // the marginal run: responders anywhere
    let marginal = read(&choices(None));
    assert!(responders_below(&marginal) > 0);
    // community 1: none below its rows, and some within them
    let community = read(&choices(Some((1, &communities))));
    assert_eq!(responders_below(&community), 0);
    assert!(community.individual().iter().any(|v| v.is_finite()));
}

/// `--tile-width`: the manifest records it, a refit on the same tiles gives
/// back lra's own estimate at the threshold, and a refit on the default
/// tiles does not, so the width the manifest records is the one a refit
/// needs.
#[test]
fn a_run_on_narrower_tiles_records_them_and_its_refit_matches_it() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let manifest = dir.path().join("run.pinto.json");
    let only = ["GENE1:GENE2".into()];
    // the test tissue narrows the default to about 5 contact lengths, so
    // fewer than that cuts other folds
    let full = TestRunChoices {
        only: &[],
        shard: None,
        link_community: None,
        null_permutations: 0,
        tile_width: 3.2,
    };
    // a run's manifest for lra to record in
    crate::util::metadata::PintoMetadata {
        command: "lra".into(),
        ..Default::default()
    }
    .write(&manifest)
    .unwrap();
    run_on_the_test_tissue(dir.path(), &out, &manifest, &full);
    let recorded = crate::util::metadata::PintoMetadata::read(&manifest).unwrap();
    let options = recorded.outputs.lra.options.expect("recorded");
    assert_eq!(options.tile_width, 3.2);
    let settings = recorded.outputs.lra.settings.expect("recorded");
    assert_eq!(settings["tile"], 3.2);

    let table = lra_path(&out);
    let (rows, _) = read_pair_rows(&table).unwrap();
    let row = rows.iter().find(|r| r.name() == "GENE1:GENE2").unwrap();
    let curves = read_curves(&thresholds_beside(&table)).unwrap();
    let at = curves[&("GENE1".into(), "GENE2".into())]
        .iter()
        .min_by(|a, b| {
            (a.tau - row.threshold)
                .abs()
                .total_cmp(&(b.tau - row.threshold).abs())
        })
        .copied()
        .unwrap();
    let refit = |tile_width| {
        let choices = TestRunChoices {
            only: &only,
            tile_width,
            ..full
        };
        let reads = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
            receiver_outcomes(inp, Some(row.threshold), &[])
        })
        .unwrap();
        overlap_weighted_dr(&reads)
    };
    assert_close(refit(3.2), at.effect, "on the run's tiles");
    let default = refit(crate::lr_activity::ligand_effect::TILE_WIDTH);
    assert!(
        (default - at.effect).abs() > 1e-5 * (1.0 + at.effect.abs()),
        "the default tiles give the same {default}"
    );
}

/// A rerun of a table (`pinto lra --only`, the viewer's refits, MCP's
/// run_lra) cuts the same tiles: the command asks for their width when it
/// is not the default, and the command line takes it back.
#[cfg(feature = "view")]
#[test]
fn a_rerun_keeps_its_tile_width() {
    use crate::lr_activity::args::LraMethod;
    use crate::util::metadata::LraOptions;
    let o = LraOptions {
        tile_width: 12.5,
        ..LraOptions::default()
    };
    let argv = o.argv(Some("r.pinto.json"), None, LraMethod::default(), &[]);
    assert!(argv.iter().any(|a| a == "--tile-width=12.5"), "{argv:?}");
    let plain = LraOptions::default().argv(Some("r.pinto.json"), None, LraMethod::default(), &[]);
    assert!(
        !plain.iter().any(|a| a.starts_with("--tile-width")),
        "{plain:?}"
    );
    use clap::Parser;
    let cli = crate::Cli::try_parse_from([
        "pinto",
        "lra",
        "--from",
        "r.pinto.json",
        "--tile-width",
        "12.5",
    ])
    .unwrap();
    let crate::Commands::Lra(args) = cli.commands else {
        panic!("an lra command")
    };
    assert_eq!(args.args.input.tile_width, 12.5);
    // tiles narrower than 3 contact lengths stop separating neighbourhoods
    for narrow in ["0", "2.9", "-1"] {
        assert!(crate::Cli::try_parse_from(["pinto", "lra", "--tile-width", narrow]).is_err());
    }
    assert!(crate::Cli::try_parse_from(["pinto", "lra", "--tile-width", "3"]).is_ok());
}

/// Read at several thresholds, the tissue built once: each read is the one
/// a single threshold gives, a quantile of 0 is τ = 0, and every row
/// carries its tile and the share of positive doses at or below τ.
#[test]
fn several_thresholds_read_as_each_alone() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let manifest = dir.path().join("run.pinto.json");
    let only = ["GENE1:GENE2".into()];
    let full = TestRunChoices {
        only: &[],
        shard: None,
        link_community: None,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    };
    run_on_the_test_tissue(dir.path(), &out, &manifest, &full);
    let choices = TestRunChoices {
        only: &only,
        ..full
    };
    let at = [
        ThresholdAt::Quantile(0.0),
        ThresholdAt::Quantile(0.5),
        ThresholdAt::Own,
    ];
    let reads = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes_at(inp, &at, &[])
    })
    .unwrap();
    assert_eq!(reads.len(), 3);
    let zero = reads[0].as_ref().unwrap();
    assert_eq!(zero.threshold, 0.0);
    assert_eq!(zero.quantile, 0.0);
    let half = reads[1].as_ref().unwrap();
    assert!(half.threshold > 0.0);
    assert!((half.quantile - 0.5).abs() < 0.1, "{}", half.quantile);
    let own = reads[2].as_ref().unwrap();
    let alone = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes(inp, None, &[])
    })
    .unwrap();
    assert_eq!(own.threshold.to_bits(), alone.threshold.to_bits());
    assert_eq!(own.m1.len(), alone.m1.len());
    for i in 0..own.m1.len() {
        assert_eq!(own.m1[i].to_bits(), alone.m1[i].to_bits());
        assert_eq!(own.propensity[i].to_bits(), alone.propensity[i].to_bits());
    }
    for r in [zero, half, own] {
        assert_eq!(r.cluster.len(), r.cell.len());
    }
    // a quantile out of [0, 1) is refused in its place
    let bad = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes_at(inp, &[ThresholdAt::Quantile(1.0)], &[])
    })
    .unwrap();
    assert!(bad[0].as_ref().is_err_and(|e| e.contains("[0, 1)")));
}

/// Dose groups: each receiver's group follows its dose and the cutoffs;
/// the groups' probabilities sum to one; for two groups the score is the
/// propensity at the cutoff and the second group's probability is it; and
/// a search returns cutoffs among its candidates.
#[test]
fn dose_groups_follow_the_doses_and_reduce_to_two_arms() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let manifest = dir.path().join("run.pinto.json");
    let only = ["GENE1:GENE2".into()];
    let full = TestRunChoices {
        only: &[],
        shard: None,
        link_community: None,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    };
    run_on_the_test_tissue(dir.path(), &out, &manifest, &full);
    let choices = TestRunChoices {
        only: &only,
        ..full
    };
    let read = |how: DoseCutoffs| {
        with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
            dose_group_outcomes(inp, &how, &[])
        })
    };

    // two groups at the median: the binary read at the same threshold
    let two = read(DoseCutoffs::Quantiles(vec![0.5])).unwrap();
    let binary = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes_at(inp, &[ThresholdAt::Quantile(0.5)], &[])
    })
    .unwrap()
    .pop()
    .unwrap()
    .unwrap();
    assert_eq!(two.cutoffs, vec![binary.threshold]);
    assert!(!two.searched);
    for i in 0..two.group.len() {
        assert_eq!(two.group[i] == 1, binary.exposed[i]);
        if two.fitted[i] {
            assert_eq!(two.score[i].to_bits(), binary.propensity[i].to_bits());
        }
    }

    // three groups: none (dose 0), up to the median, above
    let three = read(DoseCutoffs::Quantiles(vec![0.0, 0.5])).unwrap();
    assert_eq!(three.cutoffs.len(), 2);
    assert_eq!(three.cutoffs[0], 0.0);
    assert_eq!(three.m.len(), 3);
    let binary_doses = &binary.exposure;
    let mut fitted = 0;
    for i in 0..three.group.len() {
        let d = binary_doses[i];
        let want = u8::from(d > three.cutoffs[0]) + u8::from(d > three.cutoffs[1]);
        assert_eq!(three.group[i], want);
        if three.fitted[i] {
            fitted += 1;
            assert!((0.0..=1.0).contains(&three.score[i]));
        }
    }
    assert!(fitted > 0);

    // a search: cutoffs among τ = 0 and the grid's doses
    let searched = read(DoseCutoffs::Search {
        groups: 3,
        grid: SEARCH_GRID.to_vec(),
    });
    match searched {
        Ok(s) => {
            assert!(s.searched);
            assert_eq!(s.cutoffs.len(), 2);
            assert!(s.cutoffs[0] < s.cutoffs[1]);
        }
        // the test tissue may be too small for three groups of the floor
        Err(e) => assert!(e.to_string().contains("too few receivers"), "{e}"),
    }
}

#[test]
fn the_dose_response_reads_lras_fits_on_the_doses_it_draws() {
    use super::super::dose_response::{DoseOpts, DoseScale};
    use super::super::potential_outcomes::pair_dose_response;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let manifest = dir.path().join("run.pinto.json");
    let only = ["GENE1:GENE2".into()];
    let full = TestRunChoices {
        only: &[],
        shard: None,
        link_community: None,
        null_permutations: 0,
        tile_width: crate::lr_activity::ligand_effect::TILE_WIDTH,
    };
    run_on_the_test_tissue(dir.path(), &out, &manifest, &full);
    let choices = TestRunChoices {
        only: &only,
        ..full
    };
    let opts = DoseOpts {
        min_dosed: 20,
        draws: 50,
        ..DoseOpts::default()
    };
    let read = |scale: DoseScale| {
        with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
            pair_dose_response(inp, scale, &opts, &[])
        })
        .unwrap()
    };
    // the receivers lra reads: competent at the middle of the grid, their
    // doses lra's own
    let binary = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes_at(inp, &[ThresholdAt::Tau(0.0)], &[])
    })
    .unwrap()
    .pop()
    .unwrap()
    .unwrap();
    let competent_dosed = (0..binary.cell.len())
        .filter(|&i| binary.competent[i] && binary.exposure[i] > 0.0)
        .count();
    let log = read(DoseScale::Log);
    assert!(log.n_dosed <= competent_dosed && log.n_dosed > 0);
    assert!(log.fit.iter().any(|v| v.is_finite()), "no curve drawn");
    assert!(log.zero.0.is_finite());
    let top = binary
        .exposure
        .iter()
        .copied()
        .filter(|d| d.is_finite())
        .fold(0.0, f64::max);
    assert!(log.x[log.x.len() - 1] <= top.ln_1p() + 1e-9);
    // the same receivers on another scale: the axis moves, the counts do not
    let sqrt = read(DoseScale::Sqrt);
    assert_eq!(sqrt.n_dosed, log.n_dosed);
    assert!(sqrt.x[sqrt.x.len() - 1] <= top.sqrt() + 1e-9);
    assert_ne!(sqrt.x, log.x);
}
