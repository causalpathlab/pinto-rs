//! End to end on a synthetic tissue: a grid of cells touching their four
//! neighbours, two cell types in patches, uneven depth. The simulator
//! plants or withholds an effect under a hidden regional confounder; the
//! estimate should track the truth while the unadjusted difference is fooled.

use super::{lattice, run_sim, run_sim_with};
use crate::lr_activity::ligand_effect::contacts::{competence, Contacts};
use crate::lr_activity::ligand_effect::field_methods::FieldMethodResults;
use crate::lr_activity::ligand_effect::options::EffectOpts;
use crate::lr_activity::ligand_effect::overlap::NuisanceOpts;
use crate::lr_activity::ligand_effect::simulate::{
    Competence, Composition, ConfounderKind, Scenario, SimBase, SimRow,
};
use crate::lr_activity::ligand_effect::tissue::{Tissue, TissueInputs, TissueOpts};
use crate::util::common::Mat;

const SIDE: usize = 60;

pub(super) struct Fixture {
    pub(super) tissue: Tissue,
    pub(super) ligand: Vec<f64>,
    /// Signed program weights, and each gene's mean per identity bin
    /// (bins × genes).
    pub(super) weights: Vec<f64>,
    pub(super) bin_means: Vec<f64>,
    pub(super) competent: Vec<bool>,
    /// Receptor counts: two in every cell that detects it.
    pub(super) receptor: Vec<f64>,
    /// A spatially patterned gene for the real-gene confounder.
    pub(super) gene: Vec<f64>,
}

pub(super) fn fixture() -> Fixture {
    fixture_typed(false)
}

/// [`fixture`], its two types named `T0` and `T1` when `named` (a `type:`
/// row each, and the receiver's and its neighbours' types among the
/// confounders).
pub(super) fn fixture_typed(named: bool) -> Fixture {
    let n = SIDE * SIDE;
    let (coords, pairs) = lattice(SIDE);
    // Two types in 10×10 patches; type 1 makes the ligand, type 0 expresses
    // the receptor more.
    let ty: Vec<usize> = (0..n)
        .map(|i| ((i % SIDE) / 10 + (i / SIDE) / 10) % 2)
        .collect();
    let identity = Mat::from_fn(4, n, |k, i| {
        let base = if ty[i] == 1 { 1.0 } else { -1.0 };
        base * (k as f32 + 1.0) + ((i * 31 + k * 7) % 11) as f32 * 0.05
    });
    let section: Vec<Box<str>> = vec!["s0".into(); n];
    let log1p_depth: Vec<f32> = (0..n)
        .map(|i| (200.0 + (i % 17) as f32 * 30.0).ln_1p())
        .collect();
    let codes: Vec<u32> = ty.iter().map(|&t| t as u32).collect();
    let tissue = Tissue::build(
        &TissueInputs {
            coords: &coords,
            section: &section,
            pairs: &pairs,
            identity: &identity,
            identity_bin: &ty,
            log1p_depth: &log1p_depth,
            cell_type: named.then_some(codes.as_slice()),
            region: None,
            link_community: None,
        },
        &TissueOpts {
            folds: 4,
            tile: 6.0,
            ..TissueOpts::default()
        },
    )
    .unwrap();
    let tissue = if named {
        tissue.with_cell_type_names(vec!["T0".into(), "T1".into()])
    } else {
        tissue
    };
    // Type 1 makes the ligand: a third of its cells detect six counts,
    // which the calibration reads as a share of strong producers. Type 0
    // detects as many in one cell of forty: rare producers, which reach
    // receivers inside type-0 patches too.
    let ligand: Vec<f64> = (0..n)
        .map(|i| match (ty[i], i % 3 == 0, i % 40 == 7) {
            (1, true, _) => 6.0,
            (0, _, true) => 6.0,
            _ => 0.0,
        })
        .collect();
    // One program gene, higher in type 0.
    let weights = vec![1.0];
    let bin_means = vec![3.0, 2.0];
    let gene: Vec<f64> = (0..n)
        .map(|i| {
            let (x, y) = ((i % SIDE) as f64, (i / SIDE) as f64);
            (2.0 + 2.0 * (x / 9.0).sin() * (y / 13.0).cos()).round()
        })
        .collect();
    let detected: Vec<bool> = (0..n).map(|i| ty[i] == 0 || i % 5 == 0).collect();
    let competent = competence(&tissue.identity_bin, &detected, 0.5);
    let receptor: Vec<f64> = detected.iter().map(|&d| 2.0 * d as u8 as f64).collect();
    Fixture {
        tissue,
        ligand,
        weights,
        bin_means,
        competent,
        receptor,
        gene,
    }
}

pub(super) fn opts() -> EffectOpts {
    EffectOpts {
        threshold: Some(0.0),
        competences: &[0.5],
        nuisance: NuisanceOpts::default(),
        ..EffectOpts::default()
    }
}

pub(super) fn base(f: &Fixture) -> SimBase<'_> {
    SimBase {
        ligand: "L",
        receptor: "R",
        ligand_counts: &f.ligand,
        target_weights: &f.weights,
        target_bin_means: &f.bin_means,
        competent: &f.competent,
        receptor_counts: &f.receptor,
        receptor_subunits: None,
        confounder_gene: Some(&f.gene),
        reference_position_of_target: None,
    }
}

#[test]
fn contacts_and_competence() {
    let c = Contacts::from_pairs(4, &[(0, 1), (1, 0), (1, 2), (2, 2)]);
    assert_eq!(c.adj[1], [0, 2], "symmetric, deduplicated, no self loops");
    assert_eq!(c.sum(&[1.0, 10.0, 100.0, 0.0])[1], 101.0);
    assert_eq!(c.mean(&[1.0, 10.0, 100.0, 0.0])[3], 0.0);

    let f = fixture();
    let t = &f.tissue;
    let unit = t.unit[0];
    assert!((unit - 10.0).abs() < 1e-6, "median contact length {unit}");
    assert_eq!(
        competence(&[0, 0, 1, 1], &[true, false, false, false], 0.5),
        [true, true, false, false]
    );
}

#[test]
fn the_truth_contrasts_the_realized_effect_between_seen_arms() {
    use crate::lr_activity::ligand_effect::simulate::seen_contrast;
    // Two exposed receivers with effect 2 and two unexposed with none.
    let effect = [2.0, 2.0, 0.0, 0.0];
    let comp = [true; 4];
    let even = [1.0; 4];
    // Seen correctly, the contrast is the effect among the exposed.
    assert_eq!(
        seen_contrast(&effect, &[true, true, false, false], &comp, &even),
        2.0
    );
    // One exposed receiver seen as unexposed: the unexposed arm carries a third
    // of its weight in effect, and the contrast falls.
    let missed = seen_contrast(&effect, &[true, false, false, false], &comp, &even);
    assert!((missed - (2.0 - 2.0 / 3.0)).abs() < 1e-12, "{missed}");
    // Arm weights and competence both count.
    let heavy = seen_contrast(
        &effect,
        &[true, false, false, false],
        &comp,
        &[1.0, 3.0, 1.0, 0.0],
    );
    assert!((heavy - (2.0 - 6.0 / 4.0)).abs() < 1e-12, "{heavy}");
    let skip = seen_contrast(
        &effect,
        &[true, false, false, false],
        &[true, false, true, true],
        &even,
    );
    assert_eq!(skip, 2.0);
    // An empty arm has no contrast.
    assert!(seen_contrast(&effect, &[true; 4], &comp, &even).is_nan());
}

/// A field PVE is its share of the linear predictor's variance: on a log
/// rate the coefficient's square, on a logit beside the logistic's own
/// `π²/3`; the sign of a log-rate PVE is the direction of the push.
#[test]
fn field_coefficients_give_their_share_of_variance() {
    use crate::lr_activity::ligand_effect::simulate::{log_rate_coef, logit_coef};
    let logistic = std::f64::consts::PI.powi(2) / 3.0;
    for pve in [0.05, 0.25, 0.5, 0.9] {
        let a = logit_coef(pve);
        assert!(
            (a * a / (a * a + logistic) - pve).abs() < 1e-12,
            "logit {pve}"
        );
        let b = log_rate_coef(pve);
        assert!((b * b - pve).abs() < 1e-12, "log rate {pve}");
        assert_eq!(log_rate_coef(-pve), -b);
    }
    assert_eq!(logit_coef(0.0), 0.0);
}

/// The effect coefficient gives the exposure term `effect_pve` of the log
/// rate's variance among responding receivers, beyond their identity bin:
/// bin offsets and non-responders do not count.
#[test]
fn the_effect_coefficient_explains_its_pve_within_bins() {
    use crate::lr_activity::ligand_effect::simulate::effect_coef;
    // Two bins with different exposure rates, and non-responders exposed too.
    let n = 400;
    let bin: Vec<usize> = (0..n).map(|i| i % 2).collect();
    let responds: Vec<bool> = (0..n).map(|i| i % 5 != 0).collect();
    let x: Vec<f64> = (0..n)
        .map(|i| if (i % 7) < 2 + 3 * bin[i] { 1.0 } else { 0.0 })
        .collect();
    let pve = 0.04;
    let theta = effect_coef(pve, &x, &responds, &bin);
    let rows: Vec<usize> = (0..n).filter(|&i| responds[i]).collect();
    let mut ss = 0.0;
    for b in 0..2 {
        let r: Vec<usize> = rows.iter().copied().filter(|&i| bin[i] == b).collect();
        let m = r.iter().map(|&i| x[i]).sum::<f64>() / r.len() as f64;
        ss += r.iter().map(|&i| (theta * (x[i] - m)).powi(2)).sum::<f64>();
    }
    assert!((ss / rows.len() as f64 - pve).abs() < 1e-12);
    assert_eq!(effect_coef(0.0, &x, &responds, &bin), 0.0);
}

/// Where nearly every responder is exposed, the coefficient that would
/// explain the PVE is huge: it is capped at [`MAX_EFFECT_COEF`].
#[test]
fn the_effect_coefficient_is_capped_where_exposure_barely_varies() {
    use crate::lr_activity::ligand_effect::simulate::{effect_coef, MAX_EFFECT_COEF};
    let n = 1000;
    let bin = vec![0usize; n];
    let responds = vec![true; n];
    let x: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { 1.0 }).collect();
    assert_eq!(effect_coef(0.1, &x, &responds, &bin), MAX_EFFECT_COEF);
}

/// A field handed in ([`SimShared::field`]) is the run's hidden field: the
/// one the run would draw gives the same run, another moves it.
#[test]
fn a_shared_field_is_the_run_s_field() {
    use crate::lr_activity::ligand_effect::simulate::{
        calibrate_producers, confounding, simulate, SimShared,
    };
    use legume_numeric::matrix::rand_util::mix_seed;
    let f = fixture();
    let scen = Scenario {
        effect_pve: 0.05,
        ligand_field_pve: 0.5,
        response_field_pve: 0.5,
        confounder: ConfounderKind::Bumps,
        rep: 1,
        ..Scenario::default()
    };
    let seed = 11;
    let b = base(&f);
    let drawn = run_sim(&f.tissue, &b, &scen, &opts(), seed).unwrap();
    let with = |field_seed: u64| {
        let field = confounding(&f.tissue, b.confounder_gene, &[], &scen, field_seed).unwrap();
        let shared = SimShared {
            producers: calibrate_producers(&f.tissue, b.ligand_counts),
            gene_fields: &[],
            field: Some(&field),
            reference_data: None,
            communities: None,
            cell_types: None,
            effect_sign_mix: 0.0,
            export: None,
        };
        simulate(&f.tissue, &b, &shared, &scen, &opts(), seed).unwrap()
    };
    // The run's own field seed (`simulate`'s, rep mixed in, then salt 1).
    let same = with(mix_seed(mix_seed(seed, 1), 1));
    let bits = |r: &SimRow| [r.estimate().theta, r.estimate().se, r.truth()].map(f64::to_bits);
    assert_eq!(bits(&same), bits(&drawn));
    let other = with(mix_seed(seed, 99));
    assert_ne!(bits(&other), bits(&drawn), "another field, another run");
}

/// Composition confounding, and the switch that removes it. Both types
/// competent, type 1 making the ligand (so its receivers are the exposed
/// ones) and the program lower in it: under no effect and no hidden field
/// the unadjusted difference is fooled by cell type alone. With
/// `composition=off` every cell's program is drawn from one baseline
/// pooled over the competent receivers, and the unadjusted difference is
/// calibrated; under `marker` too, whose type would otherwise lift its own
/// program.
#[test]
fn composition_off_removes_the_cell_type_s_baseline() {
    let f = all_competent(false);
    for (composition, marker) in [
        (Composition::Keep, false),
        (Composition::Off, false),
        (Composition::Keep, true),
        (Composition::Off, true),
    ] {
        let scen = Scenario {
            composition,
            marker,
            ..Scenario::default()
        };
        let label = format!("composition {}, marker {marker}", composition.label());
        let null = null_unadjusted_z(&label, |rep| {
            run_sim(&f.tissue, &base(&f), &Scenario { rep, ..scen }, &opts(), 31)
        });
        match composition {
            Composition::Keep => null.assert_biased(&label),
            Composition::Off => null.assert_calibrated(&label),
        }
    }
}

/// Both types competent, the receptor in every cell: the composition
/// tests' tissue, its cell types `named` or not.
fn all_competent(named: bool) -> Fixture {
    let mut f = fixture_typed(named);
    let n = f.tissue.n();
    f.receptor = vec![2.0; n];
    f.competent = vec![true; n];
    f
}

/// A run of the named composition tissue with `composition=off`: no
/// confounding left, the planted effect at `effect_pve`.
fn uncomposed(f: &Fixture, effect_pve: f64, rep: usize) -> SimRow {
    let scen = Scenario {
        effect_pve,
        composition: Composition::Off,
        rep,
        ..Scenario::default()
    };
    run_sim(&f.tissue, &base(f), &scen, &opts(), 31).unwrap()
}

/// [`NULL_RUNS`] runs of [`uncomposed`] under no effect, drawn once for
/// the tests that read them.
fn uncomposed_nulls() -> &'static [SimRow] {
    use rayon::prelude::*;
    static NULLS: std::sync::OnceLock<Vec<SimRow>> = std::sync::OnceLock::new();
    NULLS.get_or_init(|| {
        let f = all_competent(true);
        (0..NULL_RUNS)
            .into_par_iter()
            .map(|rep| uncomposed(&f, 0.0, rep))
            .collect()
    })
}

/// A run's field methods in their response form.
fn response(r: &SimRow) -> &FieldMethodResults {
    &r.whole().row.field_methods_response
}

/// Mean and sample standard deviation.
fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let ss = v.iter().map(|x| (x - m).powi(2)).sum::<f64>();
    (m, (ss / (n - 1.0)).sqrt())
}

/// With nothing confounding, each field method's response form ranks runs
/// with an effect above null ones the better the larger the effect: its
/// AUPRC over 40 runs of each rises with `effect_pve`, near 1 at the
/// largest.
#[test]
fn the_response_form_s_auprc_rises_with_the_effect() {
    use crate::lr_activity::ligand_effect::field_methods::METHOD_COLUMNS;
    use rayon::prelude::*;
    let f = all_competent(true);
    let runs = 40;
    let null = &uncomposed_nulls()[..runs];
    let planted: Vec<bool> = (0..2 * runs).map(|i| i < runs).collect();
    let levels = [0.0002, 0.001, 0.01];
    let lifted: Vec<Vec<SimRow>> = (levels.iter())
        .map(|&pve| {
            (1000..1000 + runs)
                .into_par_iter()
                .map(|rep| uncomposed(&f, pve, rep))
                .collect()
        })
        .collect();
    for (name, _, pick) in METHOD_COLUMNS {
        let ap: Vec<f64> = (lifted.iter())
            .map(|with| {
                let scores: Vec<f64> = (with.iter().chain(null))
                    .map(|r| pick(response(r)).statistic)
                    .collect();
                crate::sim_eval::pairs::average_precision(&scores, &planted)
            })
            .collect();
        eprintln!("{name}: AUPRC {ap:.3?} at effect PVE {levels:?}");
        assert!(ap.windows(2).all(|w| w[0] < w[1]), "{name}: {ap:?}");
        assert!(ap[ap.len() - 1] > 0.95, "{name}: {ap:?}");
    }
}

/// With nothing confounding and no effect, over [`NULL_RUNS`] runs:
///
/// - co-expression's response-form p is uniform (Kolmogorov-Smirnov
///   distance under its 1% critical value, type I at 5% at most 10%);
/// - SpatialDM's and CellPhoneDB's are not, as their published tests
///   define them, their nulls not this one. SpatialDM's z-test takes `σ`
///   from the weights alone, which holds when neither variable is
///   spatially structured; with the ligand in patches, the smoothed ligand
///   varies more than that, and its null z spreads wider than the
///   normal's (sd over 1.15, mean about 0). CellPhoneDB's p asks whether
///   the pair's expression is specific to the cell types; with the ligand
///   made by one type it is, so every null run has p 0.
#[test]
fn the_response_form_s_p_under_the_null() {
    use crate::lr_activity::ligand_effect::inference::normal_score_of_upper_p;
    let rows = uncomposed_nulls();
    let mut p: Vec<f64> = (rows.iter())
        .map(|r| response(r).coexpression_log_odds.p_value)
        .collect();
    assert!(p.iter().all(|p| p.is_finite()));
    p.sort_by(f64::total_cmp);
    let n = p.len() as f64;
    let ks = (p.iter().enumerate())
        .map(|(i, &x)| ((i as f64 + 1.0) / n - x).max(x - i as f64 / n))
        .fold(0.0, f64::max);
    let rejected = p.iter().filter(|&&x| x < 0.05).count();
    eprintln!("co-expression null p: KS {ks:.3}, type I {rejected}/{NULL_RUNS}");
    assert!(ks < 1.63 / n.sqrt(), "KS {ks:.3}");
    assert!(rejected <= NULL_RUNS / 10, "type I {rejected}/{NULL_RUNS}");

    let z: Vec<f64> = (rows.iter())
        .map(|r| normal_score_of_upper_p(response(r).spatialdm_bivariate_moran.p_value))
        .collect();
    let (mean, sd) = mean_sd(&z);
    eprintln!("SpatialDM null z: mean {mean:+.3}, sd {sd:.3}");
    assert!(mean.abs() < 0.3 && sd > 1.15, "mean {mean:+.3}, sd {sd:.3}");
    let cellphonedb = |r: &SimRow| response(r).cellphonedb_celltype_test.p_value;
    assert!(rows.iter().all(|r| cellphonedb(r) == 0.0));
}

/// The unadjusted z of [`NULL_RUNS`] runs under no effect, `run(rep)` each.
struct NullZ {
    mean: f64,
    rejected: usize,
    estimable: usize,
}

const NULL_RUNS: usize = 200;

fn null_unadjusted_z(label: &str, run: impl Fn(usize) -> anyhow::Result<SimRow> + Sync) -> NullZ {
    use rayon::prelude::*;
    let z: Vec<f64> = (0..NULL_RUNS)
        .into_par_iter()
        .map(|rep| run(rep).unwrap().unadj().z())
        .collect::<Vec<f64>>()
        .into_iter()
        .filter(|z| z.is_finite())
        .collect();
    let null = NullZ {
        mean: z.iter().sum::<f64>() / z.len() as f64,
        rejected: z.iter().filter(|z| z.abs() > 1.96).count(),
        estimable: z.len(),
    };
    eprintln!(
        "{label}: unadjusted mean z {:+.2}, type I {}/{}",
        null.mean, null.rejected, null.estimable
    );
    assert!(null.estimable >= NULL_RUNS * 9 / 10, "{label}: estimable");
    null
}

impl NullZ {
    fn assert_calibrated(&self, label: &str) {
        assert!(self.mean.abs() < 0.4, "{label}: mean z {:+.2}", self.mean);
        let rejected = self.rejected;
        assert!(
            rejected <= NULL_RUNS / 10,
            "{label}: type I {rejected}/{NULL_RUNS}"
        );
    }

    fn assert_biased(&self, label: &str) {
        assert!(self.mean.abs() > 2.0, "{label}: mean z {:+.2}", self.mean);
    }
}

/// `composition=off` pools at the competent receivers' shares: each bin's
/// share of them, every row's where none is competent; each gene's
/// baseline their bins' means at those shares; and the shape bins drawn at
/// those shares.
#[test]
fn composition_off_pools_at_the_competent_receivers_shares() {
    use crate::lr_activity::ligand_effect::simulate::Pooled;
    let mut f = fixture();
    let n = f.tissue.n();
    // half of bin 0's rows competent and every one of bin 1's
    f.competent = (0..n)
        .map(|i| f.tissue.identity_bin[i] == 1 || i % 2 == 0)
        .collect();
    let count = |b: usize| {
        (0..n)
            .filter(|&i| f.competent[i] && f.tissue.identity_bin[i] == b)
            .count() as f64
    };
    let pooled = Pooled::new(&f.tissue, &base(&f), 9).unwrap();
    let shares = &pooled.shares;
    let total = count(0) + count(1);
    assert_eq!(*shares, vec![count(0) / total, count(1) / total]);
    // the fixture's one gene: 3 in bin 0, 2 in bin 1
    assert_eq!(pooled.means, vec![shares[0] * 3.0 + shares[1] * 2.0]);
    let got = pooled.shape_bin.iter().filter(|&&b| b == 1).count() as f64 / n as f64;
    let se = (shares[1] * shares[0] / n as f64).sqrt();
    assert!((got - shares[1]).abs() < 4.0 * se, "{got} vs {}", shares[1]);
    // none competent: every row's
    let mut every = |competent: Vec<bool>| {
        f.competent = competent;
        Pooled::new(&f.tissue, &base(&f), 9).unwrap().shares
    };
    assert_eq!(every(vec![false; n]), every(vec![true; n]));
}

/// The same under reference data, whose cell groups differ in their
/// counts' spread as well as their mean: the program gene narrow in the
/// group bin 0 takes, wide in bin 1's. `composition=off` pools the groups'
/// shapes as it pools the baselines (each receiver's shape from a group
/// drawn at the competent receivers' shares), else the wide group's lower
/// mean `log1p` would still confound.
#[test]
fn composition_off_pools_the_reference_groups_shapes_too() {
    use crate::lr_activity::ligand_effect::simulate::reference_data::ReferenceProgramGenes;
    use rand::SeedableRng;
    use rand_distr::{Distribution, Gamma, Poisson};
    let f = all_competent(false);
    let n = f.tissue.n();
    // the reference: T0 Poisson at 3 in the program gene G0, T1 at 2 with
    // gamma rates of cv² 2; G1..G5 alike in both
    let dir = tempfile::tempdir().unwrap();
    let names: Vec<String> = (0..6).map(|g| format!("G{g}")).collect();
    let rows: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut r = rand::rngs::SmallRng::seed_from_u64(5);
    let mut triplets = Vec::new();
    let cells = 400u64;
    for c in 0..cells {
        let wide = c >= cells / 2;
        for g in 0..6u64 {
            let rate = match (g, wide) {
                (0, false) => 3.0,
                (0, true) => 2.0 * Gamma::new(0.5, 2.0).unwrap().sample(&mut r),
                _ => 1.0,
            };
            let y: f64 = Poisson::new(f64::max(rate, 1e-9)).unwrap().sample(&mut r);
            if y > 0.0 {
                triplets.push((g, c, y as f32));
            }
        }
    }
    let path = crate::test_support::write_zarr(dir.path(), "ref", &rows, cells as usize, &triplets);
    let labels = dir.path().join("labels.txt");
    let text: String = (0..cells)
        .map(|c| format!("T{}\n", c * 2 / cells))
        .collect();
    std::fs::write(&labels, text).unwrap();
    let genes: Vec<Box<str>> = vec!["G0".into()];
    let receivers = [n / 2, n / 2];
    let reference = ReferenceProgramGenes::fit(
        path.as_ref(),
        labels.to_str(),
        &genes,
        &f.bin_means,
        &receivers,
    )
    .unwrap();
    let group = |b: usize| {
        reference.cell_groups[reference.cell_group_of_bin[b]]
            .0
            .clone()
    };
    assert_eq!((group(0).as_str(), group(1).as_str()), ("T0", "T1"));
    let position = [reference.gene_position("G0")];
    let base = SimBase {
        reference_position_of_target: Some(&position),
        ..base(&f)
    };
    let scen = Scenario {
        composition: Composition::Off,
        ..Scenario::default()
    };
    let label = "reference data, composition off";
    null_unadjusted_z(label, |rep| {
        let scen = Scenario { rep, ..scen };
        run_sim_with(&f.tissue, &base, &scen, &opts(), 31, Some(&reference))
    })
    .assert_calibrated(label);
}

/// The fixture's receptor as counts: Poisson about `mean` in the cells
/// that detect it, so a lift and a thinning have counts to act on.
pub(super) fn poisson_receptor(f: &mut Fixture, mean: f64) {
    use rand::SeedableRng;
    use rand_distr::{Distribution, Poisson};
    let mut r = rand::rngs::SmallRng::seed_from_u64(11);
    let p = Poisson::new(mean).unwrap();
    for c in f.receptor.iter_mut().filter(|c| **c > 0.0) {
        *c = p.sample(&mut r);
    }
}

/// Every lra column of a row, bit for bit, and its field methods'
/// published-form statistics.
fn lra_bits(row: &SimRow) -> Vec<u64> {
    let r = &row.whole().row;
    [row.estimate(), row.unadj(), row.ipw(), row.outcome()]
        .iter()
        .flat_map(|e| [e.theta, e.se])
        .chain([r.n_competent as f64, row.truth()])
        .map(f64::to_bits)
        .collect()
}

/// A receptor effect under `pre` competence: the receptor the field
/// methods read is lifted in exposed receivers, and lra, which reads its
/// competence from the receptor before the lift and its response from the
/// program, is bit for bit the run without it.
#[test]
fn a_receptor_effect_leaves_lra_alone_under_pre_competence() {
    let mut f = fixture();
    poisson_receptor(&mut f, 2.0);
    let run = |receptor_effect_pve| {
        let scen = Scenario {
            effect_pve: 0.1,
            receptor_effect_pve,
            ..Scenario::default()
        };
        run_sim(&f.tissue, &base(&f), &scen, &opts(), 31).unwrap()
    };
    let (without, with) = (run(0.0), run(0.3));
    assert_eq!(lra_bits(&without), lra_bits(&with));
    let niches = |r: &SimRow| r.whole().row.field_methods.niches_contact_score.statistic;
    assert!(
        niches(&with) > niches(&without),
        "NICHES {} vs {}",
        niches(&with),
        niches(&without)
    );
}

/// The field methods in their published form, which read the receptor,
/// tell a pair whose receptor rises with exposure from a null pair:
/// NICHES's contact score and SpatialDM's Moran's I rank lifted runs above
/// null ones (AUROC over 40 runs of each).
#[test]
fn the_field_methods_find_a_receptor_effect() {
    use rayon::prelude::*;
    let mut f = fixture();
    poisson_receptor(&mut f, 2.0);
    let runs = 40;
    let stats = |receptor_effect_pve: f64| -> Vec<(f64, f64)> {
        (0..runs)
            .into_par_iter()
            .map(|rep| {
                let scen = Scenario {
                    receptor_effect_pve,
                    rep,
                    ..Scenario::default()
                };
                let row = run_sim(&f.tissue, &base(&f), &scen, &opts(), 31).unwrap();
                let m = &row.whole().row.field_methods;
                (
                    m.niches_contact_score.statistic,
                    m.spatialdm_bivariate_moran.statistic,
                )
            })
            .collect()
    };
    let (lifted, null) = (stats(0.3), stats(0.0));
    let planted: Vec<bool> = (lifted.iter().map(|_| true))
        .chain(null.iter().map(|_| false))
        .collect();
    let auroc = |pick: fn(&(f64, f64)) -> f64| {
        let scores: Vec<f64> = lifted.iter().chain(&null).map(pick).collect();
        crate::sim_eval::pairs::auroc(&scores, &planted)
    };
    let (niches, moran) = (auroc(|s| s.0), auroc(|s| s.1));
    eprintln!("receptor effect 0.3: AUROC NICHES {niches:.3}, SpatialDM {moran:.3}");
    assert!(niches > 0.7, "NICHES AUROC {niches:.3}");
    assert!(moran > 0.7, "SpatialDM AUROC {moran:.3}");
}

/// Under `reread`, lra reads competence from the lifted receptor: a bin
/// below the competence threshold before the lift crosses it once its
/// exposed receivers gain the receptor, so the estimator's competent
/// receivers grow, while under `pre` they stay those before the lift.
#[test]
fn reread_competence_follows_the_lifted_receptor() {
    let mut f = fixture();
    poisson_receptor(&mut f, 2.0);
    let n = f.tissue.n();
    let in_bin = |b: usize| (0..n).filter(|&i| f.tissue.identity_bin[i] == b).count();
    let run = |competence| {
        let scen = Scenario {
            receptor_effect_pve: 0.5,
            competence,
            ..Scenario::default()
        };
        run_sim(&f.tissue, &base(&f), &scen, &opts(), 31).unwrap()
    };
    let competent = |r: &SimRow| r.whole().row.n_competent;
    // before the lift, bin 0 alone is competent
    assert_eq!(competent(&run(Competence::Pre)), in_bin(0));
    assert_eq!(
        competent(&run(Competence::Reread)),
        n,
        "bin 1 crosses the threshold"
    );
}

/// A complex's count is its scarcest lifted subunit, not a lift of its own:
/// a complex of one subunit reads, under a receptor effect and `reread`,
/// exactly as that gene alone, field methods and lra alike.
#[test]
fn a_complex_receptor_is_its_scarcest_lifted_subunit() {
    let mut f = fixture();
    poisson_receptor(&mut f, 2.0);
    let one = [f.receptor.clone()];
    let fm = |r: &SimRow| {
        let m = &r.whole().row.field_methods;
        [
            m.niches_contact_score.statistic,
            m.spatialdm_bivariate_moran.statistic,
            m.cellphonedb_celltype_test.statistic,
            m.coexpression_log_odds.statistic,
        ]
        .map(f64::to_bits)
    };
    for receptor_effect_pve in [0.0, 0.3] {
        let scen = Scenario {
            effect_pve: 0.1,
            receptor_effect_pve,
            competence: Competence::Reread,
            ..Scenario::default()
        };
        let gene = run_sim(&f.tissue, &base(&f), &scen, &opts(), 31).unwrap();
        let complex = SimBase {
            receptor_subunits: Some(&one),
            ..base(&f)
        };
        let complex = run_sim(&f.tissue, &complex, &scen, &opts(), 31).unwrap();
        assert_eq!(fm(&gene), fm(&complex), "PVE {receptor_effect_pve}");
        assert_eq!(
            lra_bits(&gene),
            lra_bits(&complex),
            "PVE {receptor_effect_pve}"
        );
    }
}

/// A cell type that never detects the receptor can gain it: the lift adds
/// counts at a floored rate where its bin's is 0, so under `reread` a bin
/// with no receptor at all becomes competent.
#[test]
fn a_type_without_the_receptor_can_gain_it() {
    let mut f = fixture();
    poisson_receptor(&mut f, 2.0);
    let n = f.tissue.n();
    let bin = f.tissue.identity_bin.clone();
    for i in (0..n).filter(|&i| bin[i] == 1) {
        f.receptor[i] = 0.0;
    }
    let scen = Scenario {
        receptor_effect_pve: 0.5,
        competence: Competence::Reread,
        ..Scenario::default()
    };
    let row = run_sim(&f.tissue, &base(&f), &scen, &opts(), 31).unwrap();
    assert_eq!(row.whole().row.n_competent, n, "bin 1 gains the receptor");
}

/// A receptor effect without the receptor form read would show nowhere:
/// the run refuses it.
#[test]
fn a_receptor_effect_needs_the_receptor_form() {
    use crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead;
    let mut f = fixture();
    f.tissue.field_methods.read = FieldMethodsRead::RESPONSE;
    let scen = |receptor_effect_pve| Scenario {
        receptor_effect_pve,
        ..Scenario::default()
    };
    let err = run_sim(&f.tissue, &base(&f), &scen(0.3), &opts(), 31).unwrap_err();
    assert!(
        err.to_string().contains("--field-methods-read receptor"),
        "{err}"
    );
    run_sim(&f.tissue, &base(&f), &scen(0.0), &opts(), 31).unwrap();
}

/// A single scenario's null pair withholds both effects and reads back as
/// its planted pairs' scenario.
#[test]
fn a_null_pair_withholds_the_receptor_effect_too() {
    let planted = Scenario {
        effect_pve: 0.1,
        receptor_effect_pve: 0.2,
        competence: Competence::Reread,
        ..Scenario::default()
    };
    let null = planted.withheld();
    assert_eq!((null.effect_pve, null.receptor_effect_pve), (0.0, 0.0));
    // reread needs a lift, its null pair's the planted pairs'
    null.validate().unwrap();
    let set = |keys: &[&str]| {
        let keys: Vec<String> = keys.iter().map(|k| k.to_string()).collect();
        crate::lr_activity::ligand_effect::simulate::SingleScenario::new(&keys, 1, 1)
    };
    set(&["competence=reread", "receptor_effect_pve=0.2"]).unwrap();
    let err = set(&["competence=reread"]).unwrap_err().to_string();
    assert!(err.contains("needs receptor_effect_pve"), "{err}");
    assert_eq!(
        format!("{:?}", null.planted_pairs_scenario()),
        format!("{planted:?}")
    );
}

/// Under no effect and no confounding, each estimator's z (estimate over its
/// tile-jackknife SE) is about standard over runs, and each rejects at about
/// its 5%, at one exposure threshold and averaged over several: the
/// jackknife gives every estimator, the outcome regression included, an SE
/// of the right size on the pooled row. Printed beside them, to tell bias
/// from a wrong SE: the mean estimate and z, and the estimates' spread over
/// the runs against their mean SE.
#[test]
fn every_estimator_s_jackknife_se_is_calibrated_under_the_null() {
    use crate::lr_activity::ligand_effect::inference::Estimate;
    use rayon::prelude::*;
    let f = fixture();
    let runs = 200;
    let averaged = EffectOpts {
        threshold: None,
        ..opts()
    };
    for (how, o) in [("one threshold", opts()), ("thresholds averaged", averaged)] {
        let clock = std::time::Instant::now();
        let rows: Vec<SimRow> = (0..runs)
            .into_par_iter()
            .map(|rep| {
                let scen = Scenario {
                    effect_pve: 0.0,
                    rep,
                    ..Scenario::default()
                };
                run_sim(&f.tissue, &base(&f), &scen, &o, 31).unwrap()
            })
            .collect();
        let seconds = clock.elapsed().as_secs_f64();
        type Pick = fn(&SimRow) -> Estimate;
        let methods: [(&str, Pick); 4] = [
            ("dr", |r| r.estimate()),
            ("ipw", |r| r.ipw()),
            ("outcome", |r| r.outcome()),
            ("unadj", |r| r.unadj()),
        ];
        for (name, pick) in methods {
            let ok: Vec<Estimate> = rows
                .iter()
                .map(pick)
                .filter(|e| e.z().is_finite())
                .collect();
            let n = ok.len() as f64;
            let z: Vec<f64> = ok.iter().map(|e| e.z()).collect();
            let theta: Vec<f64> = ok.iter().map(|e| e.theta).collect();
            let (zm, zsd) = mean_sd(&z);
            let (tm, tsd) = mean_sd(&theta);
            let se = ok.iter().map(|e| e.se).sum::<f64>() / n;
            let rejected = ok.iter().filter(|e| e.p() < 0.05).count();
            let mut ses: Vec<f64> = ok.iter().map(|e| e.se).collect();
            ses.sort_by(f64::total_cmp);
            let median_se = ses[ses.len() / 2];
            eprintln!(
                "{how}, {name}: {} of {runs} estimable; mean estimate {tm:+.4}, mean z {zm:+.2} \
                 (± {:.2}); estimates' sd {tsd:.4}, SE mean {se:.4} median {median_se:.4}; z sd {zsd:.2}, \
                 type I {rejected}/{runs}; {seconds:.1} s for the runs",
                ok.len(),
                2.0 * zsd / n.sqrt(),
            );
            assert!(n >= 0.9 * runs as f64, "{how}, {name}: estimable");
            assert!(
                (0.7..1.3).contains(&zsd),
                "{how}, {name}: null z sd {zsd:.2}"
            );
            assert!(zm.abs() < 0.4, "{how}, {name}: null z mean {zm:+.2}");
            assert!(rejected <= 20, "{how}, {name}: type I {rejected}/{runs}");
        }
    }
}
