//! Reference data: states take the reference's groups largest first,
//! each state's rates are its group's, the drawn
//! counts follow their means, every term explains exactly its share of the
//! reference cells' total log-mean variance, and the parameters it
//! replaces are refused.

use super::*;
use crate::simulate::panel::grid;
use crate::simulate::params::SimParams;
use crate::simulate::sim::Sim;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Gamma, Poisson};

/// Groups of the fixture: sizes, largest first by index, and the genes each
/// is high in.
const SIZES: [usize; 6] = [140, 120, 110, 100, 90, 80];
const GENES_PER_GROUP: usize = 6;
const N_GENES: usize = SIZES.len() * GENES_PER_GROUP + 4;

/// A reference of `SIZES` cells in six labelled groups, group `k` high
/// (mean 8) in genes `6k..6k+6` and low (0.5) elsewhere, with its labels
/// file; their paths.
fn fixture(dir: &std::path::Path) -> (String, String) {
    fixture_spread(dir, None)
}

/// [`fixture`], each cell's rates gamma-distributed around those means at
/// `shape` (`cv²` its inverse) when given, Poisson when not.
fn fixture_spread(dir: &std::path::Path, shape: Option<f64>) -> (String, String) {
    let names: Vec<String> = (0..N_GENES).map(|g| format!("G{g}")).collect();
    let rows: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut r = SmallRng::seed_from_u64(7);
    let (mut triplets, mut labels, mut col) = (Vec::new(), String::new(), 0u64);
    for (k, &n) in SIZES.iter().enumerate() {
        for _ in 0..n {
            for g in 0..N_GENES {
                let high = g / GENES_PER_GROUP == k;
                let mean = if high { 8.0 } else { 0.5 };
                let rate = match shape {
                    Some(a) => mean * Gamma::new(a, 1.0 / a).unwrap().sample(&mut r),
                    None => mean,
                };
                let y: f64 = Poisson::new(rate.max(1e-9)).unwrap().sample(&mut r);
                if y > 0.0 {
                    triplets.push((g as u64, col, y as f32));
                }
            }
            labels.push_str(&format!("T{k}\n"));
            col += 1;
        }
    }
    let n_cells = SIZES.iter().sum();
    let data = crate::test_support::write_zarr(dir, "ref", &rows, n_cells, &triplets);
    let lab = dir.join("ref.labels.txt");
    std::fs::write(&lab, labels).unwrap();
    (data.to_string(), lab.to_str().unwrap().to_string())
}

fn params() -> SimParams {
    SimParams {
        grid_side: 16,
        n_domains: 4,
        program_genes: 3,
        ..SimParams::default()
    }
}

fn simulation(dir: &std::path::Path, p: SimParams) -> Sim {
    simulation_of(fixture(dir), p)
}

fn simulation_of((data, labels): (String, String), p: SimParams) -> Sim {
    let g = grid(p.grid_side, p.grid_spacing_um);
    Sim::from_reference_data(p, &[g], &data, Some(&labels)).unwrap()
}

#[test]
fn the_states_take_the_largest_groups_and_their_rates() {
    let dir = tempfile::tempdir().unwrap();
    let sim = simulation(dir.path(), params());
    let r = sim.reference_data.as_ref().unwrap();
    let n_states = sim.truth.n_states();
    let names: Vec<&str> = r
        .cell_group_of_state
        .iter()
        .map(|&k| r.cell_groups[k].0.as_str())
        .collect();
    let want: Vec<String> = (0..n_states).map(|k| format!("T{k}")).collect();
    assert_eq!(names, want, "largest first");
    for (c, &k) in r.cell_group_of_state.iter().enumerate() {
        // the group's own genes are high, the others low
        let own = k * GENES_PER_GROUP;
        let name = &r.cell_groups[k].0;
        let idx: usize = name[1..].parse().unwrap();
        assert_eq!(idx * GENES_PER_GROUP, own);
        assert!(
            (r.mean_count_by_state[c][own] - 8.0).abs() < 1.0,
            "{}",
            r.mean_count_by_state[c][own]
        );
        assert!(r.mean_count_by_state[c][N_GENES - 1] < 1.0);
    }
    assert_eq!(sim.genes.names.len(), N_GENES, "the reference's genes");
    // each state's markers are its group's own genes
    for (c, &k) in r.cell_group_of_state.iter().enumerate() {
        let markers: Vec<usize> = (0..N_GENES)
            .filter(|&g| sim.genes.program[c][g] > 0.0)
            .collect();
        assert_eq!(markers.len(), 3);
        assert!(
            markers.iter().all(|&g| g / GENES_PER_GROUP == k),
            "{markers:?}"
        );
    }
}

#[test]
fn the_drawn_counts_follow_their_means() {
    let dir = tempfile::tempdir().unwrap();
    let sim = simulation(dir.path(), params());
    let on = crate::simulate::expression::active(&sim.p);
    let counts = sim.counts(0);
    for g in [0usize, 6, 12] {
        let drawn: f64 = counts
            .iter()
            .filter(|t| t.0 == g as u64)
            .map(|t| f64::from(t.2))
            .sum();
        let mu = sim.mean(0, g, on);
        let want: f64 = mu.iter().sum();
        // a sum of counts each of variance at most a few times its mean
        let sd = (10.0 * want).sqrt();
        assert!(
            (drawn - want).abs() < 5.0 * sd,
            "gene {g}: {drawn} vs {want}"
        );
    }
}

/// A run with every nuisance term on.
fn with_nuisance() -> SimParams {
    SimParams {
        pve_donor: 0.1,
        pve_inter: 0.1,
        pve_section: 0.05,
        ..params()
    }
}

#[test]
fn v_is_the_reference_cells_total_log_mean_variance() {
    let dir = tempfile::tempdir().unwrap();
    let sim = simulation(dir.path(), params());
    let r = sim.reference_data.as_ref().unwrap();
    let share = crate::simulate::sim::spot_share_by_state(&sim.truth);
    let genes = pve_genes(&r.floored_mean_count_by_state, &share, &r.detected);
    assert_eq!(
        genes, r.pve_genes,
        "the genes V and the scales are read over"
    );
    let between =
        cell_type_log_count_variance(&r.floored_mean_count_by_state, &sim.truth.mixture, &genes);
    let v = r.log_mean_variance;
    assert!(between > 0.0);
    assert!((v.between_type - between).abs() < 1e-12);
    // Poisson cells: the mixtures carry little spread beyond their means
    assert!(v.within_type >= 0.0 && v.within_type < between, "{v:?}");
    assert_eq!(sim.p.log_rate_var, v.total());
    // V is the reference's, whatever the shares
    let other = simulation(dir.path(), with_nuisance());
    assert_eq!(other.reference_data.unwrap().log_mean_variance, v);
}

/// Every term, rescaled after it is drawn, explains exactly its share of
/// `V` over the reference's genes, alone: with the nuisance on, off, and
/// the shares summing to 1.
#[test]
fn each_term_explains_exactly_its_share_of_v() {
    let dir = tempfile::tempdir().unwrap();
    for p in [
        params(),
        with_nuisance(),
        SimParams {
            nuisance_off: true,
            ..with_nuisance()
        },
    ] {
        let sim = simulation(dir.path(), p.clone());
        let r = sim.reference_data.as_ref().unwrap();
        let (genes, weight): (Vec<usize>, Vec<f64>) = r.pve_genes.iter().copied().unzip();
        let (alone, _, _) = sim.term_variances_over(&genes, &weight);
        let v = sim.p.log_rate_var;
        let shares = sim.target_shares();
        if !p.nuisance_off {
            assert!((shares.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        for k in 0..5 {
            assert!(
                (alone[k] - shares[k] * v).abs() < 1e-8 * v,
                "term {k}: {} vs {} ({alone:?})",
                alone[k],
                shares[k] * v
            );
        }
        // the manifest's read: each term over the total, near its share of
        // what the run keeps
        let realized = sim.realized_pve_expressed_genes().unwrap();
        let kept: f64 = shares.iter().sum();
        for k in 0..5 {
            assert!(
                (realized[k] - shares[k] / kept).abs() < 0.05,
                "term {k}: {realized:?} vs {shares:?}"
            );
        }
    }
}

/// With the nuisance off, the type and noise terms are those of the run
/// with it on: an off term's share passes to no other.
#[test]
fn the_run_without_nuisance_is_the_exact_counterfactual() {
    let dir = tempfile::tempdir().unwrap();
    let on = simulation(dir.path(), with_nuisance());
    let off = simulation(
        dir.path(),
        SimParams {
            nuisance_off: true,
            ..with_nuisance()
        },
    );
    assert_eq!(on.scaling.ty, off.scaling.ty);
    assert_eq!(on.scaling.noise, off.scaling.noise);
}

/// At `pve_type` the reference's own between-state share `T / V`, the
/// type term is the reference's log means unscaled (up to the spots that
/// mix states).
#[test]
fn at_the_references_between_share_the_type_scale_is_one() {
    let dir = tempfile::tempdir().unwrap();
    let first = simulation(dir.path(), params());
    let v = first.reference_data.unwrap().log_mean_variance;
    let sim = simulation(
        dir.path(),
        SimParams {
            pve_type: v.between_type / v.total(),
            ..params()
        },
    );
    let scale = sim.scaling.ty[0].1;
    assert!((scale - 1.0).abs() < 0.05, "{scale}");
}

/// Tempered, a mixture keeps the asked fraction of its log-mean spread and
/// its mean; at 1 it is itself; zeros alone past the fraction are flagged.
#[test]
fn a_kept_mixture_has_the_asked_share_of_its_spread() {
    use data_beans::sim::copula::mixture::PoissonMixture;
    let m = PoissonMixture {
        rates: vec![1.0, 5.0, 20.0],
        weights: vec![0.5, 0.3, 0.2],
    };
    let spread = |m: &PoissonMixture| m.rate_cv2().ln_1p();
    for keep in [0.0, 0.3, 0.7] {
        let (k, ok) = mixture_keeping(&m, keep);
        assert!(ok);
        assert!((spread(&k) - keep * spread(&m)).abs() < 1e-9, "{keep}");
        assert!((k.mean() - m.mean()).abs() < 1e-9);
    }
    assert_eq!(mixture_keeping(&m, 1.0).0.rates, m.rates);
    let zeros = PoissonMixture {
        rates: vec![0.0, 4.0],
        weights: vec![0.8, 0.2],
    };
    let (k, ok) = mixture_keeping(&zeros, 0.1);
    assert!(!ok);
    assert!(spread(&k) > 0.1 * spread(&zeros));
}

/// The noise's share is carried by the states' own mixtures first: with
/// less noise than their spread they are tempered to it and the log-mean
/// noise is 0; with more they stay as fitted and the log-mean noise takes
/// the rest. Either way the noise explains exactly its share of `V`.
#[test]
fn the_mixtures_carry_the_noise_and_the_log_mean_noise_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let reference = fixture_spread(dir.path(), Some(2.0));
    let first = simulation_of(reference.clone(), params());
    let v = first.reference_data.as_ref().unwrap().log_mean_variance;
    let within = v.within_type / v.total();
    assert!(within > 0.1, "{v:?}");
    for pve_type in [1.0 - 0.5 * within, 0.5 * (1.0 - within)] {
        let sim = simulation_of(
            reference.clone(),
            SimParams {
                pve_type,
                ..params()
            },
        );
        let r = sim.reference_data.as_ref().unwrap();
        let (genes, weight): (Vec<usize>, Vec<f64>) = r.pve_genes.iter().copied().unzip();
        let (alone, _, _) = sim.term_variances_over(&genes, &weight);
        let noise = sim.p.pve_noise() * v.total();
        let k = crate::simulate::expression::Term::Noise as usize;
        assert!(
            (alone[k] - noise).abs() < 1e-8 * v.total(),
            "{alone:?} vs {noise}"
        );
        if sim.p.pve_noise() < within {
            assert!(
                (r.mixture_spread_kept - 0.5).abs() < 1e-9,
                "{} {:?} {}",
                r.mixture_spread_kept,
                r.log_mean_variance,
                r.mixtures_at_floor
            );
            assert_eq!(sim.scaling.noise, 0.0);
        } else {
            assert_eq!(r.mixture_spread_kept, 1.0);
            assert!(sim.scaling.noise > 0.0);
        }
    }
    // at the reference's own shares: the mixtures as fitted, no log-mean
    // noise; with the type term unscaled, the reference's own counts
    let own = simulation_of(
        reference,
        SimParams {
            pve_type: v.between_type / v.total(),
            ..params()
        },
    );
    let r = own.reference_data.as_ref().unwrap();
    assert!(r.mixture_spread_kept > 1.0 - 1e-9);
    assert!(own.scaling.noise.abs() < 1e-6, "{}", own.scaling.noise);
}

/// The within-state part by hand: two states at equal shares, two genes.
#[test]
fn the_within_type_variance_is_each_states_log_one_plus_cv2() {
    let cv2 = [vec![0.0, 1.0], vec![3.0, 0.0]];
    let genes = [(0, 1.0), (1, 3.0)];
    let w = within_type_log_mean_variance(&cv2, &[0.5, 0.5], &genes);
    // gene 0: (ln 1 + ln 4) / 2 = ln 2; gene 1: (ln 2 + ln 1) / 2; weights 1, 3
    let ln2 = std::f64::consts::LN_2;
    let want = (ln2 + 3.0 * 0.5 * ln2) / 4.0;
    assert!((w - want).abs() < 1e-12, "{w} vs {want}");
}

/// `T` by hand: two spots, one of each of two states, one gene twice as
/// high in the second, and a flat gene, weighted by their mean rates.
#[test]
fn the_cell_type_variance_is_the_count_weighted_log_mean_variance_over_spots() {
    let mean_count = [vec![1.0, 2.0], vec![1.0, 4.0]];
    let mixture = vec![vec![vec![1.0, 0.0], vec![0.0, 1.0]]];
    let genes = pve_genes(&mean_count, &[0.5, 0.5], &[true, true]);
    assert_eq!(
        genes,
        vec![(1, 3.0), (0, 1.0)],
        "by mean count, largest first"
    );
    let t = cell_type_log_count_variance(&mean_count, &mixture, &genes);
    // gene 1: logs ln 2 and ln 4, population variance (ln 2)² / 4, weight 3 of 4
    let want = 3.0 * std::f64::consts::LN_2.powi(2) / 4.0 / 4.0;
    assert!((t - want).abs() < 1e-12, "{t} vs {want}");
}

#[test]
fn the_parameters_a_reference_replaces_are_refused() {
    use crate::simulate::run::{resolve_params, SimulateArgs};
    use clap::Parser;
    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        a: SimulateArgs,
    }
    let parse = |extra: &[&str]| {
        let mut argv = vec!["x", "--reference-data", "r.zarr", "-o", "o"];
        argv.extend_from_slice(extra);
        Cli::try_parse_from(argv).unwrap().a
    };
    let e = resolve_params(&parse(&["--set", "n_genes=50"]))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("n_genes") && e.contains("--reference-data"),
        "{e}"
    );
    assert!(resolve_params(&parse(&["--set", "pve_donor=0.2"])).is_ok());
}

/// A cell group that never shows a gene puts it at the group's detection
/// limit, not at zero: the between-state variance stays that of counts.
#[test]
fn a_gene_a_group_never_shows_sits_at_its_detection_limit() {
    let floor = detection_limit(0.25, 400);
    assert!((floor - 0.005).abs() < 1e-15, "{floor}");
    // one state shows the gene at 2, the other never: the log means are
    // ln 2 and ln 0.005, not ln 2 and −690
    let floored_mean = vec![vec![2.0], vec![floor]];
    let mixture = vec![vec![vec![1.0, 0.0], vec![0.0, 1.0]]];
    let genes = pve_genes(&floored_mean, &[0.5, 0.5], &[true]);
    let t = cell_type_log_count_variance(&floored_mean, &mixture, &genes);
    let want = ((2.0f64.ln() - floor.ln()) / 2.0).powi(2);
    assert!((t - want).abs() < 1e-12, "{t} vs {want}");
}

#[test]
fn k_means_asks_as_many_more_groups_as_were_missing() {
    use crate::simulate::reference_data::more_cell_groups;
    // 17 asked kept 16: ask one more
    assert_eq!(more_cell_groups(17, 16, 17, 30_000), Some(18));
    assert_eq!(more_cell_groups(18, 15, 17, 30_000), Some(20));
    // enough kept
    assert_eq!(more_cell_groups(17, 17, 17, 30_000), None);
    assert_eq!(more_cell_groups(8, 8, 5, 30_000), None);
    // no more than every group could fill with 100 cells
    assert_eq!(more_cell_groups(17, 16, 17, 1_800), Some(18));
    assert_eq!(more_cell_groups(17, 16, 17, 1_799), None);
}

/// Reference-data labels are read as text: a text table passes, a binary
/// file (as a parquet table is) is refused by name.
#[test]
fn reference_labels_must_be_text() {
    let dir = tempfile::tempdir().unwrap();
    let text = dir.path().join("labels.tsv");
    std::fs::write(&text, "cell\tcell_type\nc1\tT\n").unwrap();
    assert!(super::check_text_labels(&text.to_string_lossy()).is_ok());
    let binary = dir.path().join("labels.parquet");
    std::fs::write(&binary, [b'P', b'A', b'R', b'1', 0xff, 0xfe, 0x00, 0x9c]).unwrap();
    let e = super::check_text_labels(&binary.to_string_lossy()).unwrap_err();
    assert!(e.to_string().contains("not a text table"), "{e}");
}
