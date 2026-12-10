//! `pinto lra simulate --causal-cell-types M` and `--effect-sign-mix`: each
//! planted pair's effect in a few receiver cell types, each with its own
//! sign, and every run read on every type as stratified `lra` fits it, and
//! on the link communities too, whichever kind the effect was planted in,
//! each read in its role: causal, reached or untouched.

use super::simulate::{base, fixture_typed, opts, poisson_receptor, Fixture};
use super::{code, community_reads, type_reads};
#[cfg(feature = "view")]
use crate::lr_activity::ligand_effect::output::{read_group_numbers, write_sim_strata};
use crate::lr_activity::ligand_effect::simulate::{
    calibrate_producers, causal_groups, group_signs, simulate, ConfounderKind, GroupRole,
    Producers, Scenario, SimCellTypes, SimCommunities, SimRow, SimShared, StratumRead,
};

#[test]
fn a_run_draws_one_to_m_causal_groups_and_none_without_an_effect() {
    let mut sizes = [0usize; 3];
    for seed in 0..200 {
        let causal = causal_groups(4, 2, true, seed);
        assert!((1..=2).contains(&causal.len()), "{causal:?}");
        assert!(causal.windows(2).all(|w| w[0] < w[1]));
        assert!(causal.iter().all(|&k| k < 4));
        sizes[causal.len()] += 1;
    }
    assert!(sizes[1] > 50 && sizes[2] > 50, "{sizes:?}");
    assert!(causal_groups(4, 2, false, 3).is_empty());
    assert!(causal_groups(0, 2, true, 3).is_empty());
}

#[test]
fn the_sign_mix_is_the_share_of_negative_groups() {
    assert!(group_signs(50, 0.0, 1).iter().all(|&s| s == 1.0));
    assert!(group_signs(50, 1.0, 1).iter().all(|&s| s == -1.0));
    let mixed = group_signs(2000, 0.5, 1);
    let negative = mixed.iter().filter(|&&s| s < 0.0).count() as f64 / 2000.0;
    assert!((0.45..0.55).contains(&negative), "{negative}");
}

/// Planting or reading alone, the named types with `--min-receivers`
/// receivers, each the stratum `lra` fits: its cells with a contact.
fn types(f: &Fixture, plants: bool) -> SimCellTypes {
    SimCellTypes::new(&f.tissue, plants.then_some(1), 1)
        .unwrap()
        .unwrap()
}

#[test]
fn the_types_are_the_named_ones_with_enough_receivers() {
    let f = fixture_typed(true);
    let c = types(&f, true);
    let names: Vec<&str> = c.types.iter().map(|t| &*t.name).collect();
    assert_eq!(names, ["T0", "T1"]);
    let codes = f.tissue.cell_type.as_ref().unwrap();
    for t in &c.types {
        for (i, &code) in codes.iter().enumerate() {
            let want = i64::from(code) == t.code && f.tissue.contacts.degree(i) > 0;
            assert_eq!(t.inside()[i], want, "row {i}");
        }
    }
    assert!(
        SimCellTypes::new(&f.tissue, Some(1), 10_000)
            .unwrap()
            .is_none(),
        "none large enough"
    );
    assert!(
        SimCellTypes::new(&fixture_typed(false).tissue, Some(1), 1)
            .unwrap()
            .is_none(),
        "no names"
    );
}

fn shared<'a>(
    producers: Vec<Producers>,
    (communities, cell_types): (Option<&'a SimCommunities>, Option<&'a SimCellTypes>),
    sign_mix: f64,
) -> SimShared<'a> {
    SimShared {
        producers,
        gene_fields: &[],
        field: None,
        reference_data: None,
        communities,
        cell_types,
        effect_sign_mix: sign_mix,
        export: None,
    }
}

fn scenario(effect_pve: f64) -> Scenario {
    Scenario {
        effect_pve,
        ligand_field_pve: 0.0,
        response_field_pve: 0.0,
        confounder: ConfounderKind::Bumps,
        rep: 1,
        ..Scenario::default()
    }
}

fn run(f: &Fixture, c: &SimCellTypes, effect_pve: f64, sign_mix: f64, seed: u64) -> SimRow {
    let b = base(f);
    let producers = calibrate_producers(&f.tissue, b.ligand_counts);
    let shared = shared(producers, (None, Some(c)), sign_mix);
    simulate(&f.tissue, &b, &shared, &scenario(effect_pve), &opts(), seed).unwrap()
}

/// A null run reads every type, none causal, each with no effect; a
/// planted one marks its causal type, the effect there with its sign and
/// none in the other, whose receivers do not respond. A type with no
/// receptor-competent receiver (`T1` here) has no truth to read.
#[test]
fn each_run_is_read_on_every_type_its_causal_ones_marked_and_signed() {
    let f = fixture_typed(true);
    let c = types(&f, true);
    let competent = |k: usize| (0..f.tissue.n()).any(|i| c.types[k].inside()[i] && f.competent[i]);
    assert!(competent(0) && !competent(1), "the fixture's competence");
    let no_effect = |truth: f64, k: usize| {
        if competent(k) {
            truth == 0.0
        } else {
            truth.is_nan()
        }
    };
    let null = run(&f, &c, 0.0, 0.0, 5);
    let read: Vec<i64> = type_reads(&null).iter().map(|r| code(r)).collect();
    assert_eq!(read, [0, 1]);
    for (k, r) in type_reads(&null).iter().enumerate() {
        assert!(!r.causal() && r.sign == 0.0);
        assert_eq!(r.role(), GroupRole::Untouched);
        assert!(no_effect(r.truth, k), "{}", r.truth);
    }
    let mut seen_competent = false;
    for seed in 0..6 {
        for (mix, sign) in [(0.0, 1.0), (1.0, -1.0)] {
            let effect = run(&f, &c, 0.1, mix, seed);
            for (k, r) in type_reads(&effect).iter().enumerate() {
                if r.sign == 0.0 {
                    // not planted in it, and the types do not overlap: the
                    // effect reaches no other
                    assert_eq!(r.role(), GroupRole::Untouched);
                    assert!(no_effect(r.truth, k), "{}", r.truth);
                    continue;
                }
                assert_eq!(r.sign, sign);
                if competent(k) {
                    // planted, realized and identifiable: causal
                    seen_competent = true;
                    assert_eq!(r.role(), GroupRole::Causal);
                    assert!(sign * r.truth > 0.0, "{}", r.truth);
                } else {
                    // planted where no receiver is competent: nothing to
                    // find, so not causal
                    assert!(r.truth.is_nan());
                    assert!(!r.causal());
                    assert_eq!(r.role(), GroupRole::Untouched);
                }
            }
            let planted = type_reads(&effect).into_iter().filter(|r| r.sign != 0.0);
            assert_eq!(planted.count(), 1);
        }
    }
    assert!(seen_competent, "some run planted in the competent type");
}

/// The by-stratum table holds a row per run and type, read back as each
/// type's runs by role and their mean estimate.
#[cfg(feature = "view")]
#[test]
fn the_by_stratum_table_counts_each_types_runs() {
    let f = fixture_typed(true);
    let c = types(&f, true);
    let rows: Vec<SimRow> = (0..3).map(|seed| run(&f, &c, 0.1, 0.0, seed)).collect();
    use crate::lr_activity::ligand_effect::simulate::GroupKind;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("t").to_string_lossy().into_owned();
    let names = SimCellTypes::names(Some(&c));
    let path = write_sim_strata(
        &out,
        (&rows, None),
        &names,
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    let rates = read_group_numbers(&path)
        .unwrap()
        .into_iter()
        .find(|(kind, _)| *kind == GroupKind::CellType)
        .map(|(_, rates)| rates)
        .unwrap_or_default();
    let runs = |r: usize| rates.iter().map(|g| g.runs[r]).sum::<usize>();
    // a read without an estimate (no competent receiver) is left out
    let estimable = rows
        .iter()
        .flat_map(type_reads)
        .filter(|g| g.estimate().theta.is_finite() && g.estimate().se.is_finite())
        .count();
    assert_eq!(runs(0) + runs(1) + runs(2), estimable);
    assert_eq!(runs(1), 0, "the types do not overlap: none reached");
    // a type's causal mean: its causal reads' estimates on their planted sign
    for (k, g) in rates.iter().enumerate().filter(|(_, g)| g.runs[0] > 0) {
        let causal: Vec<f64> = rows
            .iter()
            .map(|r| type_reads(r)[k])
            .filter(|c| c.causal() && c.estimate().se.is_finite())
            .map(|c| c.sign * c.estimate().theta)
            .collect();
        let want = causal.iter().sum::<f64>() / causal.len() as f64;
        assert!(
            (g.mean_estimate[0] - want).abs() < 1e-5,
            "{} {want}",
            g.group
        );
    }
}

/// pinto view's lra panel finds the checks by stratum beside the run's
/// recorded simulate table.
#[cfg(feature = "view")]
#[test]
fn the_strata_table_sits_beside_the_simulate_table() {
    use crate::lr_activity::ligand_effect::output::{lra_simulate_path, strata_table_beside};
    assert_eq!(
        strata_table_beside(&lra_simulate_path("/p/r")).as_deref(),
        Some("/p/r.lra-simulate.by-stratum.parquet")
    );
    assert!(strata_table_beside("/p/r.lra.parquet").is_none());
}

/// Every read of the kind the effect was not planted in: none causal, each
/// reached where some of its receivers respond, untouched (no effect in
/// truth) where none do.
fn check_cross(reads: &[&StratumRead]) {
    assert!(!reads.is_empty());
    for r in reads {
        assert!(!r.causal() && r.sign == 0.0);
        assert!((0.0..=1.0).contains(&r.reached_share));
        if r.role() == GroupRole::Untouched && r.truth.is_finite() {
            assert_eq!(r.truth, 0.0, "group {}", code(r));
        }
    }
}

/// Planted in one kind of group, every run is read on the other kind too,
/// each in its role; a null run reaches none of either.
#[test]
fn a_run_is_read_on_the_kind_it_was_not_planted_in_each_in_its_role() {
    let f = fixture_typed(true);
    let b = base(&f);
    let producers = || calibrate_producers(&f.tissue, b.ligand_counts);
    // planted in cell types, read on the link communities too
    let plant_types = types(&f, true);
    let read_lc = SimCommunities {
        plant: None,
        ..super::planted_community::planted(&f.tissue, (1, 1.0, None), 1).unwrap()
    };
    let mut reached = 0;
    for seed in 0..4 {
        let sh = shared(producers(), (Some(&read_lc), Some(&plant_types)), 0.0);
        let r = simulate(&f.tissue, &b, &sh, &scenario(0.1), &opts(), seed).unwrap();
        assert!(r.causal_link_communities.is_empty());
        assert_eq!(type_reads(&r).iter().filter(|g| g.sign != 0.0).count(), 1);
        check_cross(&community_reads(&r));
        reached += community_reads(&r)
            .iter()
            .filter(|g| g.role() == GroupRole::Reached)
            .count();
    }
    assert!(reached > 0, "a cell type's effect reaches the communities");
    // planted in link communities, read on the cell types too
    let plant_lc = super::planted_community::planted(&f.tissue, (1, 1.0, None), 1).unwrap();
    let read_types = types(&f, false);
    let sh = shared(producers(), (Some(&plant_lc), Some(&read_types)), 0.0);
    // a run whose planted community is causal: planted, reached and
    // identifiable (in a small tissue not every draw is)
    let r = (0..12)
        .map(|seed| simulate(&f.tissue, &b, &sh, &scenario(0.1), &opts(), seed).unwrap())
        .find(|r| community_reads(r).iter().any(|g| g.causal()))
        .expect("some run's planted community is causal");
    assert_eq!(r.causal_link_communities.len(), 1);
    check_cross(&type_reads(&r));
    let null = simulate(&f.tissue, &b, &sh, &scenario(0.0), &opts(), 3).unwrap();
    for g in type_reads(&null).iter().chain(&community_reads(&null)) {
        assert_eq!(g.role(), GroupRole::Untouched);
    }
    // the summary scores each kind by role: power on the planted kind's
    // causal groups alone, type I error on the untouched of both
    let summary = crate::lr_activity::ligand_effect::output::sim_summary(&[r, null], None);
    let line = |name: &str| summary.lines().any(|l| l.trim_start().starts_with(name));
    assert!(line("lc_causal ") && line("lc_causal_or "), "{summary}");
    assert!(
        line("type_untouched ") && line("lc_untouched "),
        "{summary}"
    );
    assert!(
        !line("type_causal "),
        "no type is causal under link communities"
    );
}

/// The outcome model's per-type effect modifiers: one indicator per type
/// among the fitted receivers but their most common, the reference whose
/// effect is the model's own.
#[test]
fn each_type_but_the_largest_modifies_the_outcome_models_effect() {
    use crate::lr_activity::ligand_effect::tissue::cell_type_modifiers;
    let every = |n: u32| (0..n).collect::<Vec<u32>>();
    let m = cell_type_modifiers(&[0, 0, 1, 2, 2, 2], &every(6));
    assert_eq!(
        m,
        [vec![1., 1., 0., 0., 0., 0.], vec![0., 0., 1., 0., 0., 0.]]
    );
    // ties to the smaller code as the reference; one type has none
    assert_eq!(cell_type_modifiers(&[0, 1], &every(2)), [vec![0., 1.]]);
    assert!(cell_type_modifiers(&[3, 3], &every(2)).is_empty());
    // over some receivers: the reference and the columns are theirs (type 0,
    // which none of them is, gets no column), each written over every row
    assert_eq!(
        cell_type_modifiers(&[0, 0, 0, 1, 2, 2], &[3, 4, 5]),
        [vec![0., 0., 0., 1., 0., 0.]]
    );
    // receivers of one type alone: no modifier, though the tissue has three
    assert!(cell_type_modifiers(&[0, 1, 2, 1, 1], &[1, 3, 4]).is_empty());
    // a tissue with named types carries them
    let f = fixture_typed(true);
    assert_eq!(f.tissue.type_modifiers.len(), 1);
    assert!(fixture_typed(false).tissue.type_modifiers.is_empty());
}

/// Every stratum row of `lra simulate` is a regular `lra` row: the
/// by-stratum table ends with the regular effect table's columns, in its
/// order, and each row's estimate is its read's (the whole tissue first,
/// then each link community, then each receiving type).
#[cfg(feature = "view")]
#[test]
fn the_by_stratum_rows_are_regular_lra_rows() {
    use crate::lr_activity::ligand_effect::output::write_effects;
    use legume_numeric::matrix::parquet::read_table_columns;
    let f = fixture_typed(true);
    let c = types(&f, true);
    let rows: Vec<SimRow> = (0..2).map(|seed| run(&f, &c, 0.1, 0.0, seed)).collect();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("t").to_string_lossy().into_owned();
    let path = write_sim_strata(
        &out,
        (&rows, None),
        &SimCellTypes::names(Some(&c)),
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    super::marginal_run::assert_every_line_has_every_method(
        &path,
        &["link_community", "receiver_type", "section"],
    );
    use super::stratum_kind::{assert_every_line_names_its_stratum_kind, kind_set};
    assert_eq!(
        assert_every_line_names_its_stratum_kind(
            &path,
            &["link_community", "sender_type", "receiver_type", "section"]
        ),
        kind_set(&["whole", "receiver_type"])
    );
    let regular = dir
        .path()
        .join("r.lra.parquet")
        .to_string_lossy()
        .into_owned();
    write_effects(
        &regular,
        &[rows[0].whole().row.clone()],
        "all",
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    let columns = |p: &str| -> Vec<String> {
        let file = std::fs::File::open(p).unwrap();
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file);
        let schema = reader.unwrap().schema().clone();
        schema.fields().iter().map(|f| f.name().clone()).collect()
    };
    let long = columns(&path);
    let effect: Vec<String> = columns(&regular)
        .into_iter()
        .filter(|c| c != "row" && c != "q_scope")
        .collect();
    assert_eq!(long[long.len() - effect.len()..], effect[..]);
    let (_, numbers) = read_table_columns(&path, &[], &["effect_dr"]).unwrap();
    let want: Vec<f64> = rows
        .iter()
        .flat_map(|r| r.strata.iter().map(|g| g.estimate().theta))
        .collect();
    // the table holds them in f32
    let bits = |v: &[f64]| v.iter().map(|&x| (x as f32).to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&numbers[0]), bits(&want));
}

/// A receptor effect planted in cell types, its sign each type's: a
/// negative one thins the receptor in the causal type's exposed receivers
/// (NICHES's contact score falls), a positive one lifts it (it rises), and
/// with no response effect the types are still drawn, the receptor's.
#[test]
fn a_receptor_effect_in_cell_types_takes_each_type_s_sign() {
    let mut f = fixture_typed(true);
    poisson_receptor(&mut f, 4.0);
    let c = types(&f, true);
    let b = base(&f);
    let run = |receptor_effect_pve: f64, sign_mix: f64| {
        let producers = calibrate_producers(&f.tissue, b.ligand_counts);
        let shared = shared(producers, (None, Some(&c)), sign_mix);
        let scen = Scenario {
            receptor_effect_pve,
            ..scenario(0.0)
        };
        simulate(&f.tissue, &b, &shared, &scen, &opts(), 5).unwrap()
    };
    let niches = |r: SimRow| r.whole().row.field_methods.niches_contact_score.statistic;
    let none = niches(run(0.0, 0.0));
    let (up, down) = (niches(run(0.4, 0.0)), niches(run(0.4, 1.0)));
    assert!(
        up > none && down < none,
        "lifted {up}, thinned {down}, none {none}"
    );
    // the types carry the receptor's sign, not lra's: their strata, truth 0
    // (NaN where not estimable), are written with none
    let row = run(0.4, 1.0);
    let signs: Vec<(f64, f64)> = type_reads(&row).iter().map(|t| (t.sign, t.truth)).collect();
    let none = |(sign, truth): (f64, f64)| sign == 0.0 && (truth == 0.0 || truth.is_nan());
    assert!(
        !signs.is_empty() && signs.iter().all(|&s| none(s)),
        "{signs:?}"
    );
}
