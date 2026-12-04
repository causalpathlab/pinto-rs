//! A pair's exposure thresholds read on the receivers its arms count: the
//! own threshold rule, the curve's thresholds and the curve's `quantile`, all on
//! the pooled scope's receivers competent at the middle competence threshold.

use super::lattice;
use crate::lr_activity::ligand_effect::curve::curve_taus;
use crate::lr_activity::ligand_effect::dose::{choose_threshold, exposed, Exposure};
use crate::lr_activity::ligand_effect::fits::{Reads, Rows};
use crate::lr_activity::ligand_effect::options::EffectOpts;
use crate::lr_activity::ligand_effect::thresholds::{pair_exposure, thresholds};
use crate::lr_activity::ligand_effect::tissue::{Tissue, TissueInputs, TissueOpts};
use crate::util::common::Mat;

const SIDE: usize = 40;
const N: usize = SIDE * SIDE;

/// A 40 by 40 grid, one section, one identity bin: only its row count
/// matters here, the doses and competence being set by hand on its first
/// 64 rows (every other row out of the arms).
fn tissue() -> Tissue {
    let (coords, pairs) = lattice(SIDE);
    let bin = vec![0usize; N];
    let identity = Mat::from_fn(2, N, |k, i| ((i * (k + 3)) % 7) as f32);
    let section: Vec<Box<str>> = vec!["s".into(); N];
    let log1p_depth = vec![500f32.ln_1p(); N];
    Tissue::build(
        &TissueInputs {
            coords: &coords,
            section: &section,
            pairs: &pairs,
            identity: &identity,
            identity_bin: &bin,
            log1p_depth: &log1p_depth,
            cell_type: None,
            region: None,
            link_community: None,
        },
        &TissueOpts {
            folds: 4,
            tile: 6.0,
            ..TissueOpts::default()
        },
    )
    .unwrap()
}

/// The ligand's exposure with the doses `dose`, its threshold the ligand's
/// rule over every row (what a ligand's exposure is built with).
fn ligand_exposure(dose: Vec<f64>, opts: &EffectOpts) -> Exposure {
    let tau = choose_threshold(&dose, opts);
    Exposure {
        tau,
        t: exposed(&dose, tau),
        own: vec![0.0; dose.len()],
        niche: vec![0.0; dose.len()],
        dose,
        stratum_contact_count: None,
    }
}

fn opts() -> EffectOpts {
    EffectOpts {
        threshold: None,
        min_arm: 5,
        curve: true,
        ..EffectOpts::default()
    }
}

/// Rows 0..50 have a positive dose (1 to 50), every other row none. Every row
/// counts 0 as a split with both arms full, but the competent receivers
/// (rows 0..30 and 50..52) hold only two without ligand: the own threshold read
/// over them is their median dose, and the arm guard passes it, where the
/// all-receiver threshold 0 leaves the competent unexposed arm at two.
#[test]
fn the_pairs_own_threshold_is_read_on_the_competent_receivers() {
    let t = tissue();
    let rows = Rows::cells(&t);
    let o = opts();
    let dose: Vec<f64> = (0..N)
        .map(|i| if i < 50 { (i + 1) as f64 } else { 0.0 })
        .collect();
    let ex = ligand_exposure(dose, &o);
    assert_eq!(ex.tau, 0.0, "every row splits at 0");
    let middle: Vec<bool> = (0..N).map(|i| i < 30 || (50..52).contains(&i)).collect();
    let levels = vec![vec![true; N], middle, vec![false; N]];
    assert!(
        !Reads::of(rows, &ex, &levels, &o).competent,
        "at 0 the competent unexposed arm holds two"
    );
    let own = pair_exposure(rows, &ex, &levels, &o);
    // the 32 competent doses sorted: 0, 0, 1..=30; the median, the 17th, is 15
    assert_eq!(own.tau, 15.0);
    assert!(Reads::of(rows, &own, &levels, &o).competent);
    assert_eq!(
        own.t.iter().filter(|&&x| x).count(),
        35,
        "exposed rows 15..50"
    );
}

/// Rows outside the pair's arm receivers (a stratum's senders, receivers
/// not competent) carry large doses; the curve's thresholds and quantiles
/// are those of the arm receivers' doses alone.
#[test]
fn curve_thresholds_and_quantiles_ignore_rows_outside_the_arms() {
    let t = tissue();
    let rows = Rows::cells(&t);
    let o = opts();
    // the arm receivers, rows 0..40: 8 without ligand, then doses 1..=32;
    // every other row is not competent and carries 1000
    let dose: Vec<f64> = (0..N)
        .map(|i| match i {
            0..8 => 0.0,
            8..40 => (i - 7) as f64,
            _ => 1000.0,
        })
        .collect();
    let arm: Vec<bool> = (0..N).map(|i| i < 40).collect();
    let levels = vec![arm.clone(); 3];
    let ex = ligand_exposure(dose.clone(), &o);
    let own = pair_exposure(rows, &ex, &levels, &o);
    assert_eq!(own.tau, 0.0, "8 and 32 arm receivers either side of 0");
    let taus = thresholds(rows, &own, &levels, &o);
    let arm_dose: Vec<f64> = dose[..40].to_vec();
    let alone = curve_taus(
        &arm_dose,
        own.tau,
        &[true; 40],
        o.min_arm,
        o.curve_quantiles.as_slice(),
    );
    assert_eq!(taus, alone, "the curve of the arm receivers alone");
    let positive: Vec<f64> = arm_dose.iter().copied().filter(|&d| d > 0.0).collect();
    for &(tau, q) in &taus {
        assert!(tau <= 32.0, "τ {tau} from a row outside the arms");
        let at_or_below = positive.iter().filter(|&&d| d <= tau).count();
        assert_eq!(q, at_or_below as f64 / positive.len() as f64);
    }
}
