//! The lra layer: the run's tables, the pair list filtered and sorted, the
//! curve drawn whatever its points, the commands it starts, and `view_lra`
//! driven as an agent drives it, a pair selected and then drawn by
//! `view_map`.

use crate::lr_activity::input::Contacts;
use crate::lr_activity::ligand_effect::frame::RunFrame;
use crate::lr_activity::ligand_effect::output::{
    Control, EstimateRead, Estimator, PairRow, Q_SCOPE_ALL,
};
use crate::test_support::boxed;
use crate::util::feature_axis::FeatureAxis;
use crate::util::metadata::{LraOptions, LraSubset};
use crate::view::color::Theme;
use crate::view::curve::{self, tick_labels, ticks, Curve};
use crate::view::lra::{
    lra_command, lra_table, probability_text, visible, Filter, LraView, Receivers, Sort,
};
use crate::view::Base;
use legume_numeric::matrix::parquet::{write_named_table, Column};
use std::path::Path;

// * A run with an lra table

/// Grid side of the fixture's cells.
const SIDE: usize = 10;

/// The reasons a pair of the fixture's full table gives in `warnings`.
pub(crate) const WARNING: &str =
    "the tile jackknife could not run (deleting a tile leaves an arm thin)";

/// `{out}.lra.parquet` of `rows` (ligand, receptor, p, pct, threshold), each pooled, with a section row that is not; `scope` its
/// `q_scope`; the threshold the average leans on most (2, at weight 0.8),
/// the effect minus the control with its p (-0.05 at 0.01 over
/// receptor-negative receivers, significantly short of them) and
/// [`WARNING`].
fn write_table(path: &Path, rows: &[(&str, &str, f32, f32, f32)], scope: &str) {
    write_table_as(path, rows, scope, |n| n);
}

/// [`write_table`] with each column named by `name`.
fn write_table_as(
    path: &Path,
    rows: &[(&str, &str, f32, f32, f32)],
    scope: &str,
    name: fn(&str) -> &str,
) {
    let n = rows.len() + 1;
    fn col(n: usize, f: impl Fn(usize) -> String) -> Vec<Box<str>> {
        (0..n).map(|i| f(i).into()).collect()
    }
    let section = col(n, |i| {
        if i < rows.len() { "all" } else { "section:s1" }.into()
    });
    let at = |i: usize| rows[i.min(rows.len() - 1)];
    let ligand = col(n, |i| at(i).0.into());
    let receptor = col(n, |i| at(i).1.into());
    let warnings = col(n, |_| WARNING.into());
    let scope = col(n, |_| scope.into());
    let num = |f: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..n).map(f).collect() };
    let p = num(&|i| at(i).2);
    let effect = num(&|i| (1.0 + at(i).3 / 100.0).ln());
    let tau = num(&|i| at(i).4);
    let se = num(&|_| 0.05);
    let log_lo = num(&|i| (1.0 + (at(i).3 - 5.0) / 100.0).ln());
    let log_hi = num(&|i| (1.0 + (at(i).3 + 5.0) / 100.0).ln());
    let counts = num(&|_| 10.0);
    let names: Vec<Box<str>> = (0..n).map(|i| i.to_string().into()).collect();
    let (top, weight) = (num(&|_| 2.0), num(&|_| 0.8));
    let (contrast, contrast_p) = (num(&|_| -0.05), num(&|_| 0.01));
    let later = [
        ("tau_top", &top),
        ("tau_top_weight", &weight),
        ("effect_dr_contrast", &contrast),
        ("effect_dr_contrast_p", &contrast_p),
    ];
    let later = later.iter().map(|(n, v)| (name(n).into(), Column::F32(v)));
    write_named_table(
        &path.to_string_lossy(),
        "row",
        &names,
        &[
            ("section".into(), Column::Str(&section)),
            ("ligand".into(), Column::Str(&ligand)),
            ("receptor".into(), Column::Str(&receptor)),
            ("warnings".into(), Column::Str(&warnings)),
            (name("effect_dr").into(), Column::F32(&effect)),
            (name("effect_dr_se").into(), Column::F32(&se)),
            (name("effect_dr_p").into(), Column::F32(&p)),
            (name("coexpr_lfdr").into(), Column::F32(&p)),
            (name("effect_dr_lo").into(), Column::F32(&log_lo)),
            (name("effect_dr_hi").into(), Column::F32(&log_hi)),
            // the outcome regression the same as the doubly robust
            (name("effect_outcome").into(), Column::F32(&effect)),
            (name("effect_outcome_se").into(), Column::F32(&se)),
            (name("effect_outcome_p").into(), Column::F32(&p)),
            (name("effect_outcome_lo").into(), Column::F32(&log_lo)),
            (name("effect_outcome_hi").into(), Column::F32(&log_hi)),
            ("exposure_threshold".into(), Column::F32(&tau)),
            ("n_receivers".into(), Column::F32(&counts)),
            ("n_competent".into(), Column::F32(&counts)),
            ("n_exposed".into(), Column::F32(&counts)),
            ("q_scope".into(), Column::Str(&scope)),
        ]
        .into_iter()
        .chain(later)
        .collect::<Vec<_>>(),
    )
    .unwrap();
}

/// `{out}.lra.curve.parquet`: four thresholds for `pair`, the last not
/// estimable.
fn write_thresholds(path: &Path, pair: (&str, &str)) {
    let ligand = boxed(&[pair.0; 4]);
    let receptor = boxed(&[pair.1; 4]);
    let tau = [0.0f32, 1.0, 2.0, 3.0];
    let quantile = [0.0f32, 0.25, 0.5, 0.75];
    let effect = [0.1f32, 0.2, 0.25, f32::NAN];
    let lo = [0.0f32, 0.1, 0.1, f32::NAN];
    let hi = [0.2f32, 0.3, 0.4, f32::NAN];
    let band_lo = [-0.05f32, 0.05, 0.05, f32::NAN];
    let band_hi = [0.25f32, 0.35, 0.45, f32::NAN];
    let names = boxed(&["0", "1", "2", "3"]);
    write_named_table(
        &path.to_string_lossy(),
        "row",
        &names,
        &[
            ("ligand".into(), Column::Str(&ligand)),
            ("receptor".into(), Column::Str(&receptor)),
            ("tau".into(), Column::F32(&tau)),
            ("quantile".into(), Column::F32(&quantile)),
            ("effect".into(), Column::F32(&effect)),
            ("lo".into(), Column::F32(&lo)),
            ("hi".into(), Column::F32(&hi)),
            ("band_lo".into(), Column::F32(&band_lo)),
            ("band_hi".into(), Column::F32(&band_hi)),
        ],
    )
    .unwrap();
}

/// A run of `SIDE²` cells on a grid with its expression (ligand `L1` on
/// the left, receptor `R1` in every other cell, filler genes), an lra table
/// of three pairs and a subset table of one, recorded in its manifest; its
/// prefix, and the run's cells, data and contacts as lra reads them.
pub(crate) fn lra_run(dir: &Path) -> (String, Contacts) {
    use legume_numeric::matrix::traits::IoOps;
    let n = SIDE * SIDE;
    let prefix = dir.join("run").to_string_lossy().into_owned();
    let genes = [
        "L1", "R1", "G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9",
    ];
    let mut triplets = Vec::new();
    for c in 0..n {
        let (x, y) = (c % SIDE, c / SIDE);
        if x < 3 {
            triplets.push((0u64, c as u64, 2.0f32));
        }
        if c % 2 == 0 {
            triplets.push((1, c as u64, 1.0));
        }
        for g in 2..genes.len() {
            let v = ((c * 7 + g * 13 + x * y) % 5) as f32;
            if v > 0.0 {
                triplets.push((g as u64, c as u64, v));
            }
        }
    }
    let zarr = crate::test_support::write_zarr(dir, "d", &genes, n, &triplets);
    let names: Vec<Box<str>> = (0..n).map(|j| format!("d_{j}").into()).collect();
    let xy = nalgebra::DMatrix::<f32>::from_fn(n, 2, |i, j| {
        if j == 0 {
            (i % SIDE) as f32
        } else {
            (i / SIDE) as f32
        }
    });
    xy.to_parquet_with_names(
        &format!("{prefix}.cells.parquet"),
        (Some(&names), Some("cell")),
        Some(&boxed(&["x", "y"])),
    )
    .unwrap();
    let prop = nalgebra::DMatrix::<f32>::from_fn(n, 2, |i, j| {
        if ((i % SIDE) < SIDE / 2) == (j == 0) {
            0.9
        } else {
            0.1
        }
    });
    prop.to_parquet_with_names(
        &format!("{prefix}.propensity.parquet"),
        (Some(&names), Some("cell")),
        Some(&boxed(&["C0", "C1"])),
    )
    .unwrap();
    let table = format!("{prefix}.lra.parquet");
    let curve = format!("{prefix}.lra.curve.parquet");
    write_table(
        Path::new(&table),
        &[
            ("L1", "G0", 0.6, 1.0, 0.0),
            ("L1", "R1", 0.01, 25.0, 0.0),
            ("G1", "R1", f32::NAN, f32::NAN, f32::NAN),
        ],
        Q_SCOPE_ALL,
    );
    write_thresholds(Path::new(&curve), ("L1", "R1"));
    let only = format!("{prefix}.lra.only-l1-r1.parquet");
    write_table(
        Path::new(&only),
        &[("L1", "R1", 0.01, 25.0, 0.0)],
        "co-expression lfdr fitted within the --only subset (1 of 3 pairs)",
    );
    let subset = LraSubset {
        only: vec!["L1:R1".into()],
        pairs: 1,
        of: 3,
        table: only.clone(),
        thresholds: format!("{prefix}.lra.only-l1-r1.thresholds.parquet"),
        null: None,
        options: None,
    };
    let manifest = serde_json::json!({
        "command": "lc",
        "version": "0",
        "timestamp": "",
        "prefix": prefix,
        "n_cells": n,
        "n_features": genes.len(),
        "data_files": [zarr.to_string()],
        "outputs": {
            "cells": format!("{prefix}.cells.parquet"),
            "propensity": format!("{prefix}.propensity.parquet"),
            "lra": {
                "table": table,
                "curve": curve,
                "options": LraOptions::default(),
                "subsets": [subset],
            },
        },
    });
    std::fs::write(format!("{prefix}.pinto.json"), manifest.to_string()).unwrap();

    let data = crate::lr_activity::fit::load_expr_data(&[zarr]).unwrap();
    let axis = FeatureAxis::resolve_or_identity(&data.row_names().unwrap()).unwrap();
    let mut pairs = Vec::new();
    for c in 0..n {
        if c % SIDE + 1 < SIDE {
            pairs.push((c, c + 1));
        }
        if c / SIDE + 1 < SIDE {
            pairs.push((c, c + SIDE));
        }
    }
    // The run's cell pairs, as lra reads them from the run.
    let left: Vec<Box<str>> = pairs.iter().map(|&(i, _)| names[i].clone()).collect();
    let right: Vec<Box<str>> = pairs.iter().map(|&(_, j)| names[j].clone()).collect();
    let ids: Vec<Box<str>> = (0..pairs.len()).map(|k| k.to_string().into()).collect();
    write_named_table(
        &format!("{prefix}.coord_pairs.parquet"),
        "cell_pair",
        &ids,
        &[
            ("left_cell".into(), Column::Str(&left)),
            ("right_cell".into(), Column::Str(&right)),
        ],
    )
    .unwrap();
    let contacts = Contacts {
        data,
        axis,
        pairs,
        cell_section: vec!["all".into(); n],
        coords: (0..n)
            .map(|c| Some(((c % SIDE) as f32, (c / SIDE) as f32)))
            .collect(),
        cell_type: None,
        cell_type_source: None,
        region: None,
        coord_pairs_row_of_pair: None,
    };
    (prefix, contacts)
}

/// The run's receivers, read without the reference the tests lack.
pub(crate) fn receivers(base: &Base, contacts: Contacts) -> Receivers {
    let frame = RunFrame::without_reference(contacts, &[]).unwrap();
    Receivers::new(frame, base, &LraOptions::default())
}

// * The list

fn row(ligand: &str, receptor: &str, p: f64, pct: f64) -> PairRow {
    let dr = EstimateRead {
        effect: (1.0 + pct / 100.0).ln(),
        se: 0.1,
        p,
        pct,
        pct_lo: pct - 1.0,
        pct_hi: pct + 1.0,
    };
    PairRow {
        ligand: ligand.into(),
        receptor: receptor.into(),
        key: (ligand.to_uppercase().into(), receptor.to_uppercase().into()),
        warnings: "".into(),
        coexpression_lfdr: Some(p),
        coexpression_resp_lfdr: None,
        threshold: 0.0,
        n_receivers: 100,
        n_competent: 40,
        n_exposed: 20,
        tau_top: 0.0,
        tau_top_weight: 1.0,
        controls: [Control {
            over: f64::NAN,
            p: f64::NAN,
        }; 1],
        dr,
        // the outcome regression the same as the doubly robust
        outcome: dr,
        ipw: EstimateRead::NOT_READ,
    }
}

fn names(rows: &[PairRow], shown: &[usize]) -> Vec<String> {
    shown.iter().map(|&i| rows[i].name()).collect()
}

fn rows() -> Vec<PairRow> {
    vec![
        row("LIGB1", "RECE1_RECE2", 0.4, -2.0),
        row("LIGA1", "RECA1", 0.001, 12.0),
        row("LIGA1", "RECC1", 0.03, -30.0),
        row("LIGA0", "RECD1", f64::NAN, f64::NAN),
        row("LIGB1", "RECB1", 0.02, 5.0),
    ]
}

#[test]
fn the_list_sorts_by_p_effect_or_name_unestimable_last() {
    let r = rows();
    let by = |sort| {
        names(
            &r,
            &visible(
                &r,
                &Filter {
                    sort,
                    ..Filter::default()
                },
            ),
        )
    };
    assert_eq!(
        by(Sort::P),
        [
            "LIGA1:RECA1",
            "LIGB1:RECB1",
            "LIGA1:RECC1",
            "LIGB1:RECE1_RECE2",
            "LIGA0:RECD1"
        ]
    );
    assert_eq!(
        by(Sort::Effect),
        [
            "LIGA1:RECC1",
            "LIGA1:RECA1",
            "LIGB1:RECB1",
            "LIGB1:RECE1_RECE2",
            "LIGA0:RECD1"
        ]
    );
    assert_eq!(
        by(Sort::Name),
        [
            "LIGA0:RECD1",
            "LIGA1:RECA1",
            "LIGA1:RECC1",
            "LIGB1:RECB1",
            "LIGB1:RECE1_RECE2"
        ]
    );
    let next = crate::util::cli::next_value::<Sort>;
    assert_eq!(next(&next(&next(&Sort::P))), Sort::P);
}

#[test]
fn the_list_searches_by_genes() {
    let r = rows();
    let f = |search: &str| {
        names(
            &r,
            &visible(
                &r,
                &Filter {
                    search: search.into(),
                    sort: Sort::Name,
                    ..Filter::default()
                },
            ),
        )
    };
    assert_eq!(f("").len(), 5);
    // A gene of the ligand or the receptor, a complex's subunit too, case aside.
    assert_eq!(f("rece2"), ["LIGB1:RECE1_RECE2"]);
    assert_eq!(f("liga1"), ["LIGA1:RECA1", "LIGA1:RECC1"]);
    // Every word must match.
    assert_eq!(f("liga1 reca1"), ["LIGA1:RECA1"]);
}

// * The curve

/// A curve point at quantile `q` with effect `e`, its bands about it.
fn curve_row(q: f64, e: f64) -> crate::lr_activity::ligand_effect::output::CurveRow {
    crate::lr_activity::ligand_effect::output::CurveRow {
        tau: q * 4.0,
        quantile: q,
        effect: e,
        lo: e - 0.1,
        hi: e + 0.1,
        band_lo: e - 0.2,
        band_hi: e + 0.2,
        outcome: e / 2.0,
        outcome_lo: e / 2.0 - 0.1,
        outcome_hi: e / 2.0 + 0.1,
    }
}

/// A curve of two points.
fn two_point_curve() -> Curve {
    Curve {
        title: "x".into(),
        points: [curve_row(0.0, 0.1), curve_row(0.5, 0.3)][..].into(),
        top: None,
        average: None,
    }
}

#[test]
fn the_curve_draws_whatever_its_points() {
    use crate::lr_activity::ligand_effect::output::CurveRow;
    let p = curve_row;
    let nan = CurveRow {
        effect: f64::NAN,
        lo: f64::NAN,
        hi: f64::NAN,
        band_lo: f64::NAN,
        band_hi: f64::NAN,
        ..p(0.5, 0.0)
    };
    let cases: Vec<Vec<CurveRow>> = vec![
        Vec::new(),
        vec![nan],
        vec![p(0.0, 0.1)],
        vec![p(0.0, 0.1), nan, p(0.5, -0.3), p(0.75, f64::INFINITY)],
        vec![p(0.25, 0.0), p(0.0, 0.0)],
    ];
    for (k, pts) in cases.iter().enumerate() {
        let c = Curve {
            title: format!("case {k}"),
            points: pts.as_slice().into(),
            top: Some(0.0),
            average: Some(0.05),
        };
        for (w, h) in [(1, 1), (40, 12), (600, 360)] {
            let f = curve::render(&c, (w, h), Theme::Dark, 16.);
            assert_eq!((f.w, f.h), (w, h), "case {k}");
        }
        let f = curve::render(&c, (300, 200), Theme::Light, 12.);
        assert_eq!(f.rgba.len(), 300 * 200 * 4);
        let pdf = curve::page(&c, &Default::default(), Theme::Dark).finish();
        crate::view::sheet::testing::vector_page(&pdf);
    }
    // Something is drawn in the curve's colour where it has points.
    let c = two_point_curve();
    let f = curve::render(&c, (400, 240), Theme::Dark, 12.);
    let bg = Theme::Dark.background();
    let coloured = f
        .rgba
        .chunks(4)
        .filter(|p| p[2] > 200 && i32::from(p[2]) > i32::from(p[0]) + 60)
        .count();
    assert!(coloured > 50, "{coloured} blue pixels");
    assert!(f.rgba.chunks(4).any(|p| p[..3] == bg));
}

/// The curve and the response by propensity take `--plot-background` as
/// the dose plot does: unfilled and transparent with none, the theme's
/// page by default.
#[test]
fn every_plot_takes_the_background_asked() {
    use crate::view::sheet::testing::page_fill;
    let page_filled = |pdf: Vec<u8>| page_fill(&pdf).is_some();
    use crate::view::sheet::{Backdrop, Figure};
    let c = two_point_curve();
    let none = Figure {
        background: Some(Backdrop::None),
        size_pt: Some((86., 86.)),
        ..Default::default()
    };
    assert!(page_filled(
        curve::page(&c, &Default::default(), Theme::Dark).finish()
    ));
    assert!(!page_filled(curve::page(&c, &none, Theme::Dark).finish()));
    let f = curve::figure_still(&c, &none, Theme::Dark).unwrap();
    assert_eq!(f.rgba[3], 0);
    let p = crate::view::propensity_plot::tests::plot();
    use crate::view::propensity_plot as pp;
    assert!(page_filled(
        pp::page(&p, &Default::default(), Theme::Light).finish()
    ));
    assert!(!page_filled(pp::page(&p, &none, Theme::Light).finish()));
    assert_eq!(
        pp::figure_still(&p, &none, Theme::Light).unwrap().rgba[3],
        0
    );
}

/// The table's average is drawn on the curve's axes even where no
/// threshold's point reaches it.
#[test]
fn the_curves_range_holds_the_average() {
    use crate::lr_activity::ligand_effect::output::CurveRow;
    let pts = [CurveRow {
        tau: 0.0,
        quantile: 0.0,
        effect: 0.1,
        lo: 0.0,
        hi: 0.2,
        band_lo: -0.05,
        band_hi: 0.25,
        outcome: 0.05,
        outcome_lo: 0.0,
        outcome_hi: 0.1,
    }];
    let c = |average| Curve {
        title: "x".into(),
        points: pts[..].into(),
        top: None,
        average,
    };
    let (lo, _) = curve::y_range(&c(None)).unwrap();
    assert!(lo > -10.0, "{lo}");
    let (lo, _) = curve::y_range(&c(Some(-0.5))).unwrap();
    assert!(lo < (-0.5f64).exp_m1() * 100.0, "{lo}");
}

#[test]
fn probabilities_read_in_a_few_characters() {
    assert_eq!(probability_text(0.0123), "0.012");
    assert_eq!(probability_text(2e-5), "2e-5");
    // One too small for the table's f32 still reads as small, not as `0e0`.
    assert_eq!(probability_text(0.0), "<1e-45");
    assert_eq!(probability_text(f64::NAN), "—");
}

#[test]
fn ticks_are_round_and_cover_the_range() {
    assert_eq!(ticks(0.0, 10.0), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
    assert_eq!(ticks(-3.0, 4.0), [-2.0, 0.0, 2.0, 4.0]);
    let t = ticks(-0.04, 0.03);
    assert!(t.len() >= 3 && t.len() <= 6, "{t:?}");
    assert_eq!(ticks(1.0, 1.0), [1.0]);
    assert_eq!(ticks(f64::NAN, 1.0), [0.0]);
}

#[test]
fn tick_labels_carry_the_decimals_their_step_needs() {
    // a quarter step keeps its third decimal: 0.225 is not 0.23
    assert_eq!(
        tick_labels(&(8..=11).map(|k| f64::from(k) * 0.025).collect::<Vec<_>>()),
        ["0.200", "0.225", "0.250", "0.275"]
    );
    assert_eq!(
        tick_labels(&ticks(0.0, 0.4)),
        ["0.0", "0.1", "0.2", "0.3", "0.4"]
    );
    assert_eq!(tick_labels(&[0.0, 1.0, 2.0, 3.0]), ["0", "1", "2", "3"]);
    assert_eq!(tick_labels(&[0.0, 0.5, 1.0]), ["0.0", "0.5", "1.0"]);
}

// * Commands

#[test]
fn the_layer_starts_lra_beside_the_run() {
    let opts = LraOptions::default();
    let argv = lra_command(Path::new("run.pinto.json"), &opts, &[]);
    assert_eq!(argv, ["lra", "--from=run.pinto.json"]);
    let opts = LraOptions {
        lr_pairs: Some("/p/pairs.tsv".into()),
        targets: vec!["/p/a.gmt".into(), "/p/b.tsv".into()],
        species: "mouse".into(),
        seed: 7,
        identity_excluded: vec!["G0".into()],
        ..LraOptions::default()
    };
    let only = vec!["LIGA1:RECA1".to_string(), "LIGB1".to_string()];
    let argv = lra_command(Path::new("run.pinto.json"), &opts, &only);
    assert_eq!(
        argv,
        [
            "lra",
            "--from=run.pinto.json",
            "--lr-pairs=/p/pairs.tsv",
            "--targets=/p/a.gmt,/p/b.tsv",
            "--species=mouse",
            "--seed=7",
            "--only=LIGA1:RECA1,LIGB1"
        ]
    );
    // pinto takes it as written.
    let mut cli = <crate::Cli as clap::CommandFactory>::command();
    cli.build();
    crate::run::form::check(&cli, &argv).unwrap();
    // The table it writes, beside the run.
    let t = lra_table("/r/run", &only, LraOptions::default());
    assert_eq!(
        t.path,
        Path::new("/r/run.lra.only-liga1-reca1+ligb1.parquet")
    );
    assert_eq!(
        t.thresholds.as_deref(),
        Some(Path::new(
            "/r/run.lra.only-liga1-reca1+ligb1.thresholds.parquet"
        ))
    );
    assert_eq!(t.label(), "only LIGA1:RECA1,LIGB1");
    // Without --only, the full table and its curve.
    let t = lra_table("/r/run", &[], LraOptions::default());
    assert_eq!(t.path, Path::new("/r/run.lra.parquet"));
    assert_eq!(
        t.thresholds.as_deref(),
        Some(Path::new("/r/run.lra.thresholds.parquet"))
    );
    assert_eq!(t.label(), "full table");

    // A --link-community table's run stays in its community, its table
    // named so; any number of receivers, as the table was fitted.
    let community = LraOptions {
        link_community: Some(3),
        ..LraOptions::default()
    };
    let argv = lra_command(Path::new("/r/run.pinto.json"), &community, &only);
    assert!(argv.contains(&"--link-community=3".to_string()), "{argv:?}");
    assert!(argv.contains(&"--min-receivers=1".to_string()), "{argv:?}");
    crate::run::form::check(&cli, &argv).unwrap();
    let t = lra_table("/r/run", &only, community.clone());
    assert_eq!(
        t.path,
        Path::new("/r/run.lra.link-community-3.only-liga1-reca1+ligb1.parquet")
    );
    assert_eq!(t.label(), "link community 3 only LIGA1:RECA1,LIGB1");
    let t = lra_table("/r/run", &[], community);
    assert_eq!(t.label(), "link community 3");
}

#[test]
fn a_table_read_by_its_path_is_named_by_what_it_holds() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let run = crate::view::data::Run::open(&prefix).unwrap();
    let at = |name: &str| crate::view::lra::TableRef::at(&dir.path().join(name), &run);
    let community = at("run.lra.link-community-39.parquet");
    assert_eq!(community.label(), "link community 39");
    assert_eq!(community.options.link_community, Some(39));
    // no null draws: no community run makes them
    assert!(community.options.null_permutations.is_none());
    // an --only table the manifest does not record names no pairs: its tag
    let only = at("other.lra.only-abc.parquet");
    assert_eq!(only.label(), "only-abc");
    let community_only = at("run.lra.link-community-39.only-abc.parquet");
    assert_eq!(community_only.label(), "link community 39 only-abc");
}

// * The run's tables and view_lra

#[test]
fn the_runs_tables_are_the_full_one_then_its_subsets() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let run = crate::view::data::Run::open(&prefix).unwrap();
    let tables = run.tables();
    assert_eq!(tables.len(), 2);
    assert_eq!(tables[0].label(), "full table");
    assert!(tables[0].thresholds.is_some());
    assert_eq!(tables[1].label(), "only L1:R1");
    // Its curve was never written: none.
    assert!(tables[1].thresholds.is_none());
    let mut v = LraView::new(tables).unwrap().unwrap();
    assert_eq!(v.rows().len(), 3, "pooled rows only");
    assert!(!v.table().subset_fitted());
    v.select("l1:r1").unwrap();
    let e = v.select("L1:R2").unwrap_err().to_string();
    assert!(e.contains("nearest: L1:R1"), "{e}");
    assert_eq!(v.curve().unwrap().points.len(), 4);
    // The curve rings the threshold the table's average leans on most, and
    // draws that average, not a point of its own.
    let row = v.selected_row().unwrap();
    assert_eq!((row.tau_top, row.tau_top_weight), (2.0, 0.8_f32 as f64));
    let c = v.curve().unwrap();
    assert_eq!(c.top, Some(2.0));
    assert_eq!(c.average, Some(row.estimate(Estimator::default()).effect));
    // The subset keeps the pair selected, co-expression's lfdr fitted within the subset.
    v.load(1).unwrap();
    assert_eq!(v.selected_row().unwrap().name(), "L1:R1");
    assert!(v.table().subset_fitted());
    assert!(&*v.table().q_scope != Q_SCOPE_ALL);
    assert!(v.curve().unwrap().points.is_empty());
    assert!(v.curve().unwrap().title.contains("subset"));
    // with no curve of its own, its average and top threshold still read
    let row = v.selected_row().unwrap().clone();
    assert_eq!(v.curve().unwrap().top, Some(2.0));
    assert_eq!(
        v.curve().unwrap().average,
        Some(row.estimate(Estimator::default()).effect)
    );
    // A run without a table has no layer.
    assert!(LraView::new(Vec::new()).unwrap().is_none());
}

/// A `run_lra --only` that ends after the run was opened: its table is listed
/// and can be switched to, the ones read kept.
#[test]
fn view_lra_finds_a_table_written_after_the_run_was_opened() {
    use crate::view::mcp::{LraArgs, Open};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let manifest = format!("{prefix}.pinto.json");
    let text = std::fs::read_to_string(&manifest).unwrap();
    let mut held: serde_json::Value = serde_json::from_str(&text).unwrap();
    let subsets = held["outputs"]["lra"]["subsets"].take();
    held["outputs"]["lra"]["subsets"] = json!([]);
    std::fs::write(&manifest, held.to_string()).unwrap();

    let mut open = Open::new(&prefix, None).unwrap();
    let call = |open: &mut Open, a: serde_json::Value| {
        let a: LraArgs = serde_json::from_value(a).unwrap();
        open.lra_with(a, &|_| {})
    };
    call(&mut open, json!({})).unwrap();
    assert_eq!(open.lra.as_ref().unwrap().tables.len(), 1);

    std::fs::write(&manifest, text).unwrap();
    assert!(subsets.as_array().is_some_and(|s| !s.is_empty()));
    call(&mut open, json!({"table": "L1:R1"})).unwrap();
    let v = open.lra.as_ref().unwrap();
    assert_eq!(v.tables.len(), 2);
    assert_eq!(v.tables[v.at].label(), "only L1:R1");
}

/// A table merged elsewhere (`pinto lra merge` on a cluster) is opened by
/// its path though the run's manifest records no lra table, its thresholds
/// and the merge's options read from beside it.
#[test]
fn view_lra_opens_a_table_by_path_the_manifest_does_not_record() {
    use crate::view::mcp::{LraArgs, Open};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let manifest = format!("{prefix}.pinto.json");
    let mut held: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest).unwrap()).unwrap();
    held["outputs"]
        .as_object_mut()
        .unwrap()
        .remove("lra")
        .unwrap();
    std::fs::write(&manifest, held.to_string()).unwrap();
    let merged = dir.path().join("merged");
    std::fs::create_dir(&merged).unwrap();
    let table = merged.join("out.lra.link-community-2.parquet");
    std::fs::copy(format!("{prefix}.lra.parquet"), &table).unwrap();
    let thresholds = merged.join("out.lra.link-community-2.thresholds.parquet");
    std::fs::copy(format!("{prefix}.lra.curve.parquet"), &thresholds).unwrap();
    // the merge's record beside it, with the options it was made with
    let made_with = LraOptions {
        seed: 7,
        link_community: Some(2),
        ..LraOptions::default()
    };
    let record = json!({"run_key": "k", "shards": 2, "options": made_with});
    std::fs::write(
        merged.join("out.lra.link-community-2.merge.json"),
        record.to_string(),
    )
    .unwrap();

    let mut open = Open::new(&prefix, None).unwrap();
    let call = |open: &mut Open, a: serde_json::Value| {
        let a: LraArgs = serde_json::from_value(a).unwrap();
        open.lra_with(a, &|_| {})
    };
    let e = call(&mut open, json!({})).unwrap_err().to_string();
    assert!(e.contains("no lra table"), "{e}");
    // a mistyped path is said to be missing
    let typo = merged.join("out.lra.link-comunity-2.parquet");
    let e = call(&mut open, json!({"table": typo.to_string_lossy()}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("no such table file"), "{e}");

    let r = call(&mut open, json!({"table": table.to_string_lossy()})).unwrap();
    assert_eq!(r["table"], "link community 2");
    assert_eq!(r["pairs"], 3);
    let v = open.lra.as_ref().unwrap();
    assert_eq!(v.tables.len(), 1);
    let t = &v.tables[v.at];
    assert_eq!(t.thresholds.as_deref(), Some(thresholds.as_path()));
    assert_eq!(t.options, made_with, "the merge's options, not the run's");
    // a still of it (view_export) names it, the run having no table of
    // its own to fall back on
    let v = open.lra.as_mut().unwrap();
    v.selected = Some(0);
    let still = v
        .still_pair(crate::view::pair_plot::PairPlot::Curve)
        .unwrap();
    assert_eq!(still.table, Some(table.as_path()));
}

#[test]
fn view_lra_lists_selects_and_view_map_draws_the_pair() {
    use crate::view::mcp::{LraArgs, MapArgs, Open};
    use legume_mcp::Content;
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let mut open = Open::new(&prefix, None).unwrap();
    let lra = |a: serde_json::Value| -> LraArgs { serde_json::from_value(a).unwrap() };
    let call = |open: &mut Open, a| open.lra_with(lra(a), &|_| {});

    let r = call(&mut open, json!({})).unwrap();
    assert_eq!(r["table"], "full table");
    assert_eq!(r["pairs"], 3);
    assert_eq!(r["q_scope"], "all pairs");
    assert_eq!(r["estimable"], 2);
    assert_eq!(r["list"][0]["pair"], "L1:R1", "by p");
    assert_eq!(r["list"][0]["change"], "+25% (95% CI +20% to +30%)");
    assert_eq!(r["tables"].as_array().unwrap().len(), 2);
    assert!(r["selected"].is_null());

    // Filters stay set until changed.
    let r = call(&mut open, json!({"search": "g0"})).unwrap();
    assert_eq!(r["shown"], 1);
    let r = call(&mut open, json!({"limit": 0})).unwrap();
    assert_eq!(r["filter"]["search"], "g0");
    assert_eq!(r["list"].as_array().unwrap().len(), 0);
    let r = call(&mut open, json!({"search": "g1", "sort": "name"})).unwrap();
    assert_eq!(r["shown"], 1);
    assert_eq!(r["list"][0]["pair"], "G1:R1");
    let e = call(&mut open, json!({"sort": "q"}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("p, effect, name"), "{e}");

    // A pair selected is drawn by view_map: its classes, then its exposure.
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let rx = receivers(&base, contacts);
    open.lra.as_mut().unwrap().receivers = Some(rx);
    let r = call(&mut open, json!({"pair": "L1:R1", "search": ""})).unwrap();
    let sel = &r["selected"];
    assert_eq!(sel["pair"], "L1:R1");
    assert!((sel["effect_dr_p"].as_f64().unwrap() - 0.01).abs() < 1e-6);
    assert_eq!(sel["curve_points"], 4);
    assert_eq!(sel["drawn"], true);
    let map = &sel["map"]["classes"];
    let senders = map["sender (ligand+)"].as_u64().unwrap();
    assert_eq!(senders, 30, "the three left columns carry L1");
    let total: u64 = map
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_u64().unwrap())
        .sum();
    assert_eq!(total, (SIDE * SIDE) as u64);
    // The table's threshold (0): every receiver touching a sender.
    assert_eq!(sel["map"]["threshold"], 0.0);
    assert_eq!(
        sel["map"]["exposed"], 40,
        "the senders and the column beside them"
    );

    let state = |content: Vec<Content>| -> (serde_json::Value, bool) {
        let mut png = false;
        let mut state = serde_json::Value::Null;
        for c in content {
            match c {
                Content::Png(_) => png = true,
                Content::Text(t) => state = serde_json::from_str(&t).unwrap(),
                _ => {}
            }
        }
        (state, png)
    };
    let (s, png) = state(open.map(MapArgs::default()).unwrap());
    assert!(png);
    assert_eq!(s["pair"], "L1:R1");
    assert_eq!(s["pair_show"], "classes");
    assert_eq!(s["legend"]["groups"].as_array().unwrap().len(), 5);
    // the classes' colours asked of view_map: in the legend and the map,
    // the rest kept, and the still's command; a bad one changes nothing
    let colours = "sender=#7b3294,unexposed=#80cdc1,nolink=#d9d9d9";
    let args: MapArgs = serde_json::from_value(json!({"pair_colours": colours})).unwrap();
    let (s, _) = state(open.map(args).unwrap());
    let legend = |s: &serde_json::Value| -> Vec<String> {
        s["legend"]["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| g["colour"].as_str().unwrap().to_string())
            .collect()
    };
    let asked = legend(&s);
    let own = crate::view::lra::class_palette(Theme::Dark, &Default::default());
    assert_eq!(asked[0], "#7b3294");
    assert_eq!(asked[3], "#80cdc1");
    assert_eq!(asked[1], crate::view::color::hex(own[1]), "the rest kept");
    assert_eq!(s["pair_colours"], colours);
    assert_eq!(s["no_receiver"], "#d9d9d9");
    let still = open
        .lra
        .as_ref()
        .unwrap()
        .still_pair(crate::view::pair_plot::PairPlot::Map)
        .unwrap();
    assert!(still
        .flags()
        .contains(&("--pair-colours", Some(colours.to_string()))));
    let args: MapArgs = serde_json::from_value(json!({"pair_colours": "sender=red"})).unwrap();
    assert!(open
        .map(args)
        .unwrap_err()
        .to_string()
        .contains("pair_colours"));
    let (s, _) = state(open.map(MapArgs::default()).unwrap());
    assert_eq!(legend(&s), asked, "unchanged");
    // a theme keeps them
    let args: MapArgs = serde_json::from_value(json!({"theme": "light"})).unwrap();
    let (s, _) = state(open.map(args).unwrap());
    assert_eq!(legend(&s)[0], "#7b3294");
    let args: MapArgs =
        serde_json::from_value(json!({"pair_colours": "", "theme": "dark"})).unwrap();
    let (s, _) = state(open.map(args).unwrap());
    assert_eq!(legend(&s)[0], crate::view::color::hex(own[0]), "set back");
    call(&mut open, json!({"show": "exposure"})).unwrap();
    let (s, _) = state(open.map(MapArgs::default()).unwrap());
    assert_eq!(s["pair_show"], "exposure");
    assert_eq!(s["legend"]["ramp"], "L1 contact exposure");
    // A layer asked of view_map draws the groups again.
    let args: MapArgs = serde_json::from_value(json!({"layer": "argmax"})).unwrap();
    let (s, _) = state(open.map(args).unwrap());
    assert!(s["pair"].is_null());
    assert_eq!(s["layer"], "argmax");

    // The subset table, by its list: the pair stays, co-expression's lfdr fitted within it.
    let r = call(&mut open, json!({"table": "l1:r1", "pair": "L1:R1"})).unwrap();
    assert_eq!(r["table"], "only L1:R1");
    assert_eq!(r["selected"]["subset_fitted"], true);
    assert!(r["q_scope"].as_str().unwrap().contains("--only subset"));
    let e = call(&mut open, json!({"pair": "X:Y"}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("no pair"), "{e}");
}

// * Reading and drawing that fails, or changes the receivers

/// A table that does not read leaves the layer as it was: a path new to
/// it is not added, and the table shown, read again and broken now, stays
/// shown as it was read.
#[test]
fn a_table_that_does_not_read_changes_nothing() {
    use crate::view::lra::TableRef;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let run = crate::view::data::Run::open(&prefix).unwrap();
    let mut v = LraView::new(run.tables()).unwrap().unwrap();
    v.select("L1:R1").unwrap();
    let missing = TableRef {
        path: dir.path().join("none.lra.parquet"),
        thresholds: None,
        subset: None,
        options: LraOptions::default(),
    };
    assert!(v.load_path(missing).is_err());
    assert_eq!((v.tables.len(), v.at), (2, 0), "no table added");
    // The table shown, written over with what does not read.
    let shown = v.tables[0].clone();
    std::fs::write(&shown.path, "not a table").unwrap();
    assert!(v.load_path(shown).is_err());
    assert_eq!(v.table().r.label(), "full table");
    assert_eq!(v.rows().len(), 3);
    assert_eq!(v.selected_row().unwrap().name(), "L1:R1");
    assert!(v.curve().is_some());
}

/// The receivers are read for the options of the table shown: a table made
/// with other options reads them again (from the genes its manifest
/// records the identity left out), and a pair drawn on the others is not
/// shown on it. The FDR alone does not change them.
#[test]
fn receivers_are_read_again_for_a_table_made_with_other_options() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let mut tables = base.run.tables();
    tables[1].options = LraOptions {
        identity_excluded: vec!["L1".into(), "R1".into()],
        ..LraOptions::default()
    };
    let mut v = LraView::new(tables).unwrap().unwrap();
    v.receivers = Some(receivers(&base, contacts));
    v.select("L1:R1").unwrap();
    assert!(!v.needs_receivers());
    assert!(v.on_map(&base, 0).unwrap().is_some());
    v.load(1).unwrap();
    assert!(v.needs_receivers());
    assert!(v.shown().is_none(), "drawn on the other receivers");
    // Read from the run with the genes recorded: no reference needed.
    let on = v.on_map(&base, 0).unwrap().unwrap();
    assert_eq!(on.legend().iter().map(|l| l.2).sum::<usize>(), SIDE * SIDE);
    assert!(!v.needs_receivers() && v.shown().is_some());
}

/// A manifest from before the genes were recorded reads the pairs' files
/// again; one that moved is named.
#[test]
fn receivers_name_a_pair_file_that_is_gone() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let manifest = Path::new(&format!("{prefix}.pinto.json")).to_path_buf();
    let gone = dir.path().join("moved/pairs.tsv");
    let options = LraOptions {
        lr_pairs: Some(gone.to_string_lossy().into()),
        ..LraOptions::default()
    };
    let e = match RunFrame::open(&manifest, &options) {
        Ok(_) => panic!("the pairs file is gone"),
        Err(e) => format!("{e:#}"),
    };
    assert!(e.contains(&*gone.to_string_lossy()), "{e}");
}

/// `view_lra` checks all it is asked before it keeps any of it: a pair the
/// table switched to lacks changes neither the table, nor the filter, nor
/// what the map shows. A pair drawn stays drawn in the table switched to,
/// at that table's threshold.
#[test]
fn view_lra_changes_nothing_when_a_call_fails_and_redraws_on_a_table_switch() {
    use crate::view::mcp::{LraArgs, Open};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let mut open = Open::new(&prefix, None).unwrap();
    let call = |open: &mut Open, a: serde_json::Value| {
        let a: LraArgs = serde_json::from_value(a).unwrap();
        open.lra_with(a, &|_| {})
    };
    call(&mut open, json!({})).unwrap();
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    open.lra.as_mut().unwrap().receivers = Some(receivers(&base, contacts));
    let r = call(&mut open, json!({"pair": "L1:R1"})).unwrap();
    assert_eq!(r["selected"]["drawn"], true);

    let e = call(
        &mut open,
        json!({"table": "l1:r1", "search": "g0", "show": "exposure", "pair": "L1:G0"}),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("no pair"), "{e}");
    let r = call(&mut open, json!({})).unwrap();
    assert_eq!(r["table"], "full table");
    assert_eq!(r["filter"]["search"], "");
    assert_eq!(r["show"], "classes");
    assert_eq!(r["selected"]["pair"], "L1:R1");
    assert_eq!(r["selected"]["drawn"], true);
    // The threshold the average weighs most.
    assert_eq!(r["selected"]["tau_top"], 2.0);
    // The effect minus the control, signed, with its p.
    let c = &r["selected"]["controls"];
    let near = |v: &serde_json::Value, x: f64| (v.as_f64().unwrap() - x).abs() < 1e-6;
    assert_eq!(c[0]["control"], "receptor_negative", "{c}");
    assert!(
        near(&c[0]["effect_minus_control"], -0.05) && near(&c[0]["p"], 0.01),
        "{c}"
    );
    assert!(c[1].is_null(), "one control: {c}");

    // Another table of the pair, at another threshold: drawn there too.
    let other = dir.path().join("other.lra.only-l1-r1.parquet");
    write_table(
        &other,
        &[("L1", "R1", 0.01, 25.0, 0.5)],
        "co-expression lfdr fitted within the --only subset (1 of 3 pairs)",
    );
    let r = call(&mut open, json!({"table": other.to_string_lossy()})).unwrap();
    assert_eq!(r["selected"]["pair"], "L1:R1");
    assert_eq!(r["selected"]["drawn"], true);
    assert_eq!(r["selected"]["map"]["threshold"], 0.5);
}

/// A table from before 0.17.16, with BH q-values, is refused with what to
/// do: its q is not shown as an lfdr.
#[test]
fn a_table_with_q_values_is_refused() {
    use crate::lr_activity::ligand_effect::output::read_pair_rows;
    let dir = tempfile::tempdir().unwrap();
    let rows = [("L1", "R1", 0.01, 25.0, 0.5)];
    let old = dir.path().join("old.parquet");
    write_table_as(&old, &rows, "all pairs", |n| match n {
        "effect_dr_p" => "effect_dr_q",
        "coexpr_lfdr" => "coexpr_q",
        "effect_dr_contrast_p" => "effect_dr_contrast_q",
        other => other,
    });
    let e = read_pair_rows(&old.to_string_lossy())
        .unwrap_err()
        .to_string();
    assert!(e.contains("rerun pinto lra"), "{e}");
}

/// Each form's co-expression lfdr is read where the table holds it: a
/// response-only table (the default) has the response form's alone, a
/// table of the published methods the receptor's (by its name before
/// 0.17.44 too).
#[test]
fn each_form_s_lfdr_is_read_where_the_table_holds_it() {
    use crate::lr_activity::ligand_effect::output::read_pair_rows;
    let dir = tempfile::tempdir().unwrap();
    let rows = [("L1", "R1", 0.01, 25.0, 0.5)];
    let read = |name: fn(&str) -> &str| {
        let path = dir.path().join("t.parquet");
        write_table_as(&path, &rows, "all pairs", name);
        let r = read_pair_rows(&path.to_string_lossy()).unwrap().0.remove(0);
        (r.coexpression_lfdr, r.coexpression_resp_lfdr)
    };
    let p = Some(f64::from(0.01f32));
    assert_eq!(read(|n| n), (p, None));
    let response = read(|n| match n {
        "coexpr_lfdr" => "coexpression_resp_lfdr",
        other => other,
    });
    assert_eq!(response, (None, p));
}

/// `view_lra`'s marks: pairs marked by name, every pair shown, unmarked and
/// cleared; an unknown name changes nothing.
#[test]
fn view_lra_marks_pairs_by_name_or_as_shown() {
    use crate::view::mcp::{LraArgs, Open};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let mut open = Open::new(&prefix, None).unwrap();
    let call = |open: &mut Open, a: serde_json::Value| {
        let a: LraArgs = serde_json::from_value(a).unwrap();
        open.lra_with(a, &|_| {})
    };
    let marked = |r: &serde_json::Value| -> Vec<String> {
        serde_json::from_value(r["marked"].clone()).unwrap()
    };
    let r = call(&mut open, json!({"mark": ["L1:R1"]})).unwrap();
    assert_eq!(marked(&r), ["L1:R1"]);
    assert_eq!(r["list"][0]["marked"], true);

    let e = call(&mut open, json!({"mark": ["L9:R9"], "search": "g0"}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("no pair"), "{e}");
    let r = call(&mut open, json!({})).unwrap();
    assert_eq!(marked(&r), ["L1:R1"], "nothing changed");
    assert_eq!(r["filter"]["search"], "");

    let r = call(&mut open, json!({"search": "g1", "mark_shown": true})).unwrap();
    assert_eq!(marked(&r), ["G1:R1", "L1:R1"]);
    let r = call(&mut open, json!({"unmark": ["L1:R1"]})).unwrap();
    assert_eq!(marked(&r), ["G1:R1"]);
    let r = call(&mut open, json!({"clear_marks": true})).unwrap();
    assert!(marked(&r).is_empty());
}

/// The list shows and sorts by the estimate asked for, each with its own p
/// and interval; a table without the column reads none.
#[test]
fn the_list_shows_and_sorts_by_the_estimate_asked_for() {
    let mut r = rows();
    // the outcome regression ranks the pairs the other way round
    for (k, row) in r.iter_mut().enumerate() {
        row.outcome = EstimateRead {
            effect: 0.1,
            se: 0.05,
            p: 0.5 - 0.1 * k as f64,
            pct: 10.0,
            pct_lo: 1.0,
            pct_hi: 20.0,
        };
    }
    let by = |estimator| {
        names(
            &r,
            &visible(
                &r,
                &Filter {
                    estimator,
                    ..Filter::default()
                },
            ),
        )
    };
    let dr = by(Estimator::Dr);
    let mut outcome = by(Estimator::Outcome);
    assert_ne!(dr, outcome);
    // sorted by the outcome's p: the last row first
    assert_eq!(outcome.remove(0), r[r.len() - 1].name());
    assert!(
        crate::view::lra::change(&r[0], Estimator::Outcome).starts_with("+10"),
        "{}",
        crate::view::lra::change(&r[0], Estimator::Outcome)
    );
    assert_eq!(
        crate::view::lra::change(&r[0], Estimator::Ipw),
        "not estimable"
    );
}

/// A percent tick is labelled with the decimals that say it exactly.
#[test]
fn the_curve_labels_its_percent_ticks_exactly() {
    let labels = crate::view::curve::percent_labels(&[-1.0, -0.75, -0.5, -0.25, 0.0, 0.25]);
    assert_eq!(
        labels,
        ["-1.00%", "-0.75%", "-0.50%", "-0.25%", "0.00%", "+0.25%"]
    );
}

/// `--pair-colours` reads each class's colour by its name, and writes back
/// only those asked for.
#[test]
fn class_colours_read_by_name() {
    use crate::view::lra::{class_palette, ClassColours, CLASS_KEYS};
    let c: ClassColours = "sender=#7b3294, exposed=01665e,nolink=#D9D9D9"
        .parse()
        .unwrap();
    assert_eq!(c.0[0], Some([0x7b, 0x32, 0x94]));
    assert_eq!(c.0[1], Some([0x01, 0x66, 0x5e]));
    assert_eq!(c.no_link(), Some([0xd9; 3]));
    assert_eq!(c.0[2..5], [None; 3]);
    assert_eq!(
        c.to_string(),
        "sender=#7b3294,exposed=#01665e,nolink=#d9d9d9"
    );
    assert_eq!(c.to_string().parse::<ClassColours>().unwrap(), c);
    assert_eq!("".parse::<ClassColours>().unwrap(), ClassColours::default());
    // every class by its name, in the classes' order
    for (k, name) in CLASS_KEYS.iter().enumerate() {
        let c: ClassColours = format!("{name}=#010203").parse().unwrap();
        assert_eq!(c.0[k], Some([1, 2, 3]), "{name}");
    }
    let e = "receptor=#000000".parse::<ClassColours>().unwrap_err();
    assert!(e.contains("sender, exposed, exposed-neg"), "{e}");
    assert!("sender=#12345".parse::<ClassColours>().is_err());
    assert!("sender".parse::<ClassColours>().is_err());
    // the palette: those asked for, the rest the theme's
    for theme in [Theme::Dark, Theme::Light] {
        let own = class_palette(theme, &ClassColours::default());
        let p = class_palette(theme, &c);
        assert_eq!(p.len(), 5);
        assert_eq!(p[..2], [[0x7b, 0x32, 0x94], [0x01, 0x66, 0x5e]]);
        assert_eq!(p[2..], own[2..]);
    }
}

/// The classes' colours asked for draw the pair's map, a theme changed
/// after keeps them, and the cells drawn as no receiver take theirs.
#[test]
fn the_pair_map_is_drawn_in_the_colours_asked() {
    use crate::lr_activity::ligand_effect::output::Estimator;
    use crate::view::lra::PairShow;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let mut v = LraView::new(base.run.tables()).unwrap().unwrap();
    v.receivers = Some(receivers(&base, contacts));
    v.select("L1:R1").unwrap();
    let sender = [0x7b, 0x32, 0x94];
    let colours = "sender=#7b3294,nolink=#d9d9d9".parse().unwrap();
    v.set_colours(Theme::Dark, colours);
    let drawn = |v: &mut LraView| {
        let on = v.on_map(&base, 0).unwrap().unwrap();
        let (level, style, gene) = on.drawn(
            &base,
            (PairShow::Classes, Estimator::default()),
            false,
            1.,
            Default::default(),
        );
        assert_eq!(level.no_group, Some([0xd9; 3]));
        let vp = crate::view::render::Viewport::fit(base.geom.bounds(), 200, 200);
        base.render(level, &style, gene, &vp).rgba
    };
    let has = |rgba: &[u8], c: [u8; 3]| rgba.chunks(4).any(|p| p[..3] == c);
    assert!(has(&drawn(&mut v), sender), "drawn on a new pair");
    v.retheme(Theme::Light);
    assert!(has(&drawn(&mut v), sender), "kept through a theme");
}

/// view_export's dose plot, run as its command: the estimate asked for
/// (outcome too, the list's default) drawn and named in the command and
/// the TSV; the page's fill as asked, none leaving the PDF unfilled and
/// the PNG transparent; the theme view_map set carried; and with nothing
/// asked, the command as before.
#[test]
fn view_export_draws_the_dose_plot_as_asked() {
    use crate::view::mcp::{ExportArgs, LraArgs, MapArgs, Open};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let mut open = Open::new(&prefix, None).unwrap();
    let lra = |a: serde_json::Value| -> LraArgs { serde_json::from_value(a).unwrap() };
    let call = |open: &mut Open, a| open.lra_with(lra(a), &|_| {});
    call(&mut open, json!({})).unwrap();
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    open.lra.as_mut().unwrap().receivers = Some(receivers(&base, contacts));
    call(&mut open, json!({"pair": "L1:R1", "estimate": "outcome"})).unwrap();
    let out = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    let export = |open: &Open, a: serde_json::Value| {
        let a: ExportArgs = serde_json::from_value(a).unwrap();
        open.export_still(&a)
    };
    // a flag's value in the command, `--name=value`
    let flag = |e: &crate::view::mcp::Export, name: &str| -> Option<String> {
        let at = format!("{name}=");
        e.args
            .iter()
            .find_map(|a| a.strip_prefix(&at).map(String::from))
    };
    // the command as the server runs it
    let run = |e: &crate::view::mcp::Export| {
        let rest: Vec<&str> = e.args[2..].iter().map(String::as_str).collect();
        let view = super::view_args(&e.args[1], &rest);
        crate::view::still::write_still(&view).unwrap();
        view
    };
    let corner_alpha = |png: &str| image::open(out(png)).unwrap().to_rgba8().get_pixel(0, 0)[3];

    // nothing asked: the command as it was, doubly robust for the list's
    // default, the theme's page
    let plain = export(&open, json!({"pdf": out("a.pdf"), "plot": "dose"})).unwrap();
    assert_eq!(flag(&plain, "--lra-estimate"), None);
    assert_eq!(flag(&plain, "--plot-background"), None);
    assert_eq!(flag(&plain, "--theme").as_deref(), Some("dark"));

    // the estimate asked for, and the page
    let asked = json!({
        "pdf": out("d.pdf"),
        "png": out("d.png"),
        "dose_tsv": out("d.tsv"),
        "plot": "dose",
        "dose_estimate": "outcome",
        "dose_min_dosed": 1,
        "plot_background": "none",
        "figure_size": "86x86pt",
        "font_size": 5.5,
    });
    let e = export(&open, asked).unwrap();
    assert_eq!(flag(&e, "--lra-estimate").as_deref(), Some("outcome"));
    assert_eq!(flag(&e, "--plot-background").as_deref(), Some("none"));
    let view = run(&e);
    // the estimate the still fits its curve by (this run has no response
    // programs to fit one: the plot is drawn empty)
    assert_eq!(
        crate::view::lra::chart_fits::dose_estimate(view.lra_estimate),
        crate::lr_activity::ligand_effect::output::Estimator::Outcome
    );
    // no fill under the plot, and nothing where nothing is drawn
    let pdf = std::fs::read(out("d.pdf")).unwrap();
    assert_eq!(crate::view::sheet::testing::page_fill(&pdf), None);
    assert_eq!(corner_alpha("d.png"), 0);
    // a PNG of the view's pixels, no figure size asked, the dose plot's
    // and the curve's (the propensity plot is fitted again: this run cannot)
    for plot in ["dose", "curve"] {
        let png = format!("{plot}.png");
        let a = json!({"png": out(&png), "plot": plot, "plot_background": "none"});
        run(&export(&open, a).unwrap());
        assert_eq!(corner_alpha(&png), 0, "{plot}");
    }

    // the list's other estimates go through as they did; one asked of
    // another plot is refused
    call(&mut open, json!({"estimate": "ipw"})).unwrap();
    let e = export(&open, json!({"pdf": out("i.pdf"), "plot": "dose"})).unwrap();
    assert_eq!(flag(&e, "--lra-estimate").as_deref(), Some("ipw"));
    let e = export(
        &open,
        json!({"pdf": out("c.pdf"), "plot": "curve", "dose_estimate": "dr"}),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(e.contains("dose_estimate goes with plot dose"), "{e}");
    let e = export(
        &open,
        json!({"pdf": out("c.pdf"), "plot": "dose", "plot_background": "grey"}),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        e.contains("--plot-background") && e.contains("none, white"),
        "{e}"
    );
    let e = export(
        &open,
        json!({"pdf": out("m.pdf"), "plot_background": "white"}),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(e.contains("--plot-background go with --plot"), "{e}");

    // the theme view_map set
    let args: MapArgs = serde_json::from_value(json!({"theme": "light"})).unwrap();
    open.map(args).unwrap();
    let e = export(&open, json!({"pdf": out("l.pdf"), "plot": "dose"})).unwrap();
    assert_eq!(flag(&e, "--theme").as_deref(), Some("light"));
}
