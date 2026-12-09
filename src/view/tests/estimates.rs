//! `--plot estimates`: two estimates against each other over every pair,
//! a panel per table in the order given; its TSV, its page, what it
//! refuses, and view_export's command for it.

use super::lra::lra_run;
use crate::view::still::write_still;
use legume_numeric::matrix::parquet::{write_named_table, Column};
use std::path::Path;

/// A contact-effect table of `rows` (ligand, receptor, marginal and its
/// p, outcome effect and its p), each pooled, and one per-section row
/// that must be left out.
fn write_table(path: &Path, rows: &[(&str, &str, f32, f32, f32, f32)]) {
    let n = rows.len() + 1;
    let at = |i: usize| rows[i.min(rows.len() - 1)];
    let text =
        |f: &dyn Fn(usize) -> String| -> Vec<Box<str>> { (0..n).map(|i| f(i).into()).collect() };
    let num = |f: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..n).map(f).collect() };
    let section = text(&|i| {
        if i < rows.len() {
            "all".into()
        } else {
            "section:s1".into()
        }
    });
    let ligand = text(&|i| at(i).0.into());
    let receptor = text(&|i| at(i).1.into());
    // the section row passes both, were it counted
    let pick = |i: usize, v: f32, pass: f32| if i < rows.len() { v } else { pass };
    let (x, x_p) = (num(&|i| at(i).2), num(&|i| pick(i, at(i).3, 1e-9)));
    let (y, y_p) = (num(&|i| at(i).4), num(&|i| pick(i, at(i).5, 1e-9)));
    let names: Vec<Box<str>> = (0..n).map(|i| i.to_string().into()).collect();
    write_named_table(
        &path.to_string_lossy(),
        "row",
        &names,
        &[
            ("section".into(), Column::Str(&section)),
            ("ligand".into(), Column::Str(&ligand)),
            ("receptor".into(), Column::Str(&receptor)),
            ("marginal_cor".into(), Column::F32(&x)),
            ("marginal_cor_p".into(), Column::F32(&x_p)),
            ("effect_outcome".into(), Column::F32(&y)),
            ("effect_outcome_p".into(), Column::F32(&y_p)),
            ("effect_dr".into(), Column::F32(&y)),
            ("effect_dr_p".into(), Column::F32(&y_p)),
        ],
    )
    .unwrap();
}

/// Two tables: `a` with one pair of each class and a tie at the third
/// x-only place; `b` with two x-only pairs and a NaN p.
fn tables(dir: &Path) -> (String, String) {
    let a = dir.join("a.parquet");
    write_table(
        &a,
        &[
            ("GENE1", "GENE2", 0.5, 1e-4, 0.1, 1e-4),
            ("GENE3", "GENE4", 0.1, 0.5, -0.2, 1e-5),
            ("GENE5", "GENE6", 0.4, 1e-6, 0.0, 0.9),
            ("GENE5", "GENE7", 0.4, 1e-5, 0.0, 0.9),
            ("GENE8", "GENE9", 0.3, 2e-4, 0.0, 0.9),
            ("GENE8", "GENE10", 0.3, 2e-4, 0.0, 0.9),
            ("GENE13", "GENE14", 0.0, 0.2, 0.0, 0.2),
        ],
    );
    let b = dir.join("b.parquet");
    write_table(
        &b,
        &[
            ("GENE21", "GENE22", -0.3, 1e-6, 0.0, 0.5),
            ("GENE23", "GENE24", 0.3, 1e-5, 0.0, 0.5),
            ("GENE25", "GENE26", 0.0, f32::NAN, 0.0, 0.5),
            ("GENE27", "GENE28", 0.0, 0.4, 0.01, 0.6),
        ],
    );
    let s = |p: std::path::PathBuf| p.to_string_lossy().into_owned();
    (s(a), s(b))
}

/// The TSV's rows as maps of its header's names.
fn tsv_rows(path: &Path) -> Vec<std::collections::HashMap<String, String>> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap().split('\t').collect();
    lines
        .map(|l| {
            head.iter()
                .map(|h| h.to_string())
                .zip(l.split('\t').map(String::from))
                .collect()
        })
        .collect()
}

#[test]
fn estimates_plot_writes_its_panels_in_order_and_every_point() {
    use crate::view::sheet::testing::page_fill;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let (a, b) = tables(dir.path());
    let out = |n: &str| dir.path().join(n).to_string_lossy().into_owned();
    let tables = format!("{b},{a}");
    let view = super::view_args(
        &prefix,
        &[
            "--plot",
            "estimates",
            "--estimates-tables",
            &tables,
            "--estimates-panels",
            "2x1",
            "--figure-size",
            "240x90pt",
            "--font-size",
            "5.5",
            "--title",
            "",
            "--plot-background",
            "none",
            "--pdf",
            &out("e.pdf"),
            "--png",
            &out("e.png"),
            "--estimates-tsv",
            &out("e.tsv"),
        ],
    );
    write_still(&view).unwrap();
    let rows = tsv_rows(Path::new(&out("e.tsv")));
    // two tables of one name in the run: each panel titled by its file
    let panels: Vec<&str> = rows.iter().map(|r| r["panel"].as_str()).collect();
    assert_eq!((panels[0], panels[3]), ("b", "a"));
    // b's three (its NaN row left out) first, then a's seven; no section row
    assert_eq!(rows.len(), 3 + 7);
    assert!(rows[..3].iter().all(|r| r["table"] == b));
    assert!(rows[3..].iter().all(|r| r["table"] == a));
    let count = |t: &str, c: &str| {
        rows.iter()
            .filter(|r| r["table"] == t && r["class"] == c)
            .count()
    };
    assert_eq!(
        ["both", "y-only", "x-only", "neither"].map(|c| count(&a, c)),
        [1, 1, 4, 1]
    );
    assert_eq!(
        ["both", "y-only", "x-only", "neither"].map(|c| count(&b, c)),
        [0, 0, 2, 1]
    );
    let yes = |r: &std::collections::HashMap<String, String>, k: &str| r[k] == "yes";
    let pair = |r: &std::collections::HashMap<String, String>| {
        format!("{}:{}", r["ligand"], r["receptor"])
    };
    let labelled: Vec<String> = rows
        .iter()
        .filter(|r| yes(r, "labelled"))
        .map(pair)
        .collect();
    assert_eq!(
        labelled,
        [
            "GENE21:GENE22",
            "GENE23:GENE24",
            "GENE3:GENE4",
            "GENE5:GENE6",
            "GENE5:GENE7",
            "GENE8:GENE9",
            "GENE8:GENE10"
        ]
    );
    let tied: Vec<String> = rows.iter().filter(|r| yes(r, "tied")).map(pair).collect();
    assert_eq!(tied, ["GENE8:GENE9", "GENE8:GENE10"]);
    let r = rows.iter().find(|r| pair(r) == "GENE5:GENE6").unwrap();
    assert_eq!(
        (r["x_estimate"].as_str(), r["y_estimate"].as_str()),
        ("marginal_cor", "effect_outcome")
    );
    let holm: f64 = r["x_holm"].parse().unwrap();
    assert!((holm - 7e-6).abs() < 1e-9, "{holm}");
    let pdf = std::fs::read(out("e.pdf")).unwrap();
    assert!(pdf.starts_with(b"%PDF"));
    assert_eq!(
        page_fill(&pdf),
        None,
        "--plot-background none: no page fill"
    );
    let png = image::open(out("e.png")).unwrap().to_rgba8();
    assert_eq!(png.get_pixel(0, 0)[3], 0);
    // the theme's page otherwise
    let filled = super::view_args(
        &prefix,
        &[
            "--plot",
            "estimates",
            "--estimates-tables",
            &a,
            "--figure-size",
            "120x90pt",
            "--pdf",
            &out("f.pdf"),
        ],
    );
    write_still(&filled).unwrap();
    assert!(page_fill(&std::fs::read(out("f.pdf")).unwrap()).is_some());
}

#[test]
fn estimates_plot_refuses_what_it_cannot_draw() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let (a, b) = tables(dir.path());
    let pdf = dir.path().join("x.pdf").to_string_lossy().into_owned();
    let tables = format!("{a},{b}");
    let refused = |rest: &[&str]| -> String {
        let mut all = vec!["--pdf", &pdf];
        all.extend_from_slice(rest);
        format!(
            "{:#}",
            write_still(&super::view_args(&prefix, &all)).unwrap_err()
        )
    };
    let e = refused(&["--estimates-x", "effect_dr"]);
    assert!(
        e.contains("--estimates-x") && e.contains("--plot estimates"),
        "{e}"
    );
    let e = refused(&["--plot", "estimates", "--pair", "L1:R1"]);
    assert!(e.contains("drop --pair"), "{e}");
    // a pair's flags refused, not taken silently
    let outcomes = dir.path().join("o.tsv").to_string_lossy().into_owned();
    let e = refused(&[
        "--plot",
        "estimates",
        "--estimates-tables",
        &a,
        "--pair-outcomes",
        &outcomes,
    ]);
    assert!(e.contains("drop --pair-outcomes"), "{e}");
    assert!(!Path::new(&outcomes).exists());
    let e = refused(&[
        "--plot",
        "estimates",
        "--lra-table",
        &a,
        "--lra-estimate",
        "dr",
    ]);
    assert!(e.contains("drop --lra-table, --lra-estimate"), "{e}");
    // not on screen
    let e = crate::view::pair_plot::Plot::check_for_screen(&super::view_args(
        &prefix,
        &["--plot", "estimates"],
    ))
    .unwrap_err()
    .to_string();
    assert_eq!(e, "--plot estimates draws a still: give --png or --pdf");
    let e = refused(&[
        "--plot",
        "estimates",
        "--estimates-tables",
        &a,
        "--estimates-diagonal",
    ]);
    assert!(e.contains("not on one scale"), "{e}");
    let e = refused(&[
        "--plot",
        "estimates",
        "--estimates-tables",
        &tables,
        "--estimates-panels",
        "1x1",
    ]);
    assert!(e.contains("1x1") && e.contains("2 tables"), "{e}");
    // the run's own table has no marginal correlation
    let e = refused(&["--plot", "estimates"]);
    assert!(
        e.contains("contact-effect table") && e.contains("'marginal_cor' not found"),
        "{e}"
    );
    // two estimates on one scale: the diagonal drawn
    let fine = super::view_args(
        &prefix,
        &[
            "--plot",
            "estimates",
            "--estimates-tables",
            &a,
            "--estimates-x",
            "effect_dr",
            "--estimates-diagonal",
            "--pdf",
            &pdf,
        ],
    );
    write_still(&fine).unwrap();
}

/// view_export's `plot: estimates`, with no pair selected, run as its
/// command: every flag asked recorded, the figure as the command line
/// draws it.
#[test]
fn view_export_draws_the_estimates_plot_as_asked() {
    use crate::view::mcp::{ExportArgs, Open};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let (a, b) = tables(dir.path());
    let open = Open::new(&prefix, None).unwrap();
    let out = |n: &str| dir.path().join(n).to_string_lossy().into_owned();
    let asked: ExportArgs = serde_json::from_value(json!({
        "pdf": out("m.pdf"),
        "plot": "estimates",
        "estimates_tables": [b, a],
        "estimates_x": "effect_dr",
        "estimates_panels": "1x2",
        "estimates_axes": "shared",
        "estimates_diagonal": true,
        "estimates_colours": "x-only=#112233",
        "estimates_label_top_x": 1,
        "estimates_tsv": out("m.tsv"),
        "figure_size": "120x200pt",
        "plot_background": "none",
    }))
    .unwrap();
    let e = open.export_still(&asked).unwrap();
    let line = e.args.join(" ");
    for f in [
        "--plot=estimates",
        &format!("--estimates-tables={b},{a}"),
        "--estimates-x=effect_dr",
        "--estimates-panels=1x2",
        "--estimates-axes=shared",
        "--estimates-diagonal",
        "--estimates-colours=x-only=#112233",
        "--estimates-label-top-x=1",
        "--estimates-tsv=",
        "--figure-size=",
        "--plot-background=none",
        "--theme=",
    ] {
        assert!(line.contains(f), "{f} not in {line}");
    }
    let rest: Vec<&str> = e.args[2..].iter().map(String::as_str).collect();
    write_still(&super::view_args(&e.args[1], &rest)).unwrap();
    let rows = tsv_rows(Path::new(&out("m.tsv")));
    // b's NaN is in its marginal p: by the doubly robust estimate, kept
    assert_eq!(rows.len(), 4 + 7);
    assert!(rows.iter().all(|r| r["x_estimate"] == "effect_dr"));
    // with N = 1 the tie at a's third place is not reached
    assert!(rows.iter().all(|r| r["tied"] == "no"));
    assert!(e.wrote.iter().any(|w| w.ends_with("m.tsv")));
    // a table's path recorded as the records show paths, absolute
    let here = std::env::current_dir().unwrap();
    let up = "../".repeat(here.components().count() - 1);
    let relative = format!("{up}{}", a.trim_start_matches('/'));
    let rel: ExportArgs = serde_json::from_value(json!({
        "pdf": out("r.pdf"), "plot": "estimates", "estimates_tables": [relative],
    }))
    .unwrap();
    let r = open.export_still(&rel).unwrap();
    let recorded = r
        .args
        .iter()
        .find_map(|f| f.strip_prefix("--estimates-tables="))
        .unwrap();
    assert!(Path::new(recorded).is_absolute(), "{recorded}");
    let rest: Vec<&str> = r.args[2..].iter().map(String::as_str).collect();
    write_still(&super::view_args(&r.args[1], &rest)).unwrap();
    // what goes with one pair, or cannot be given, refused
    for (bad, says) in [
        (
            json!({"pdf": out("n.pdf"), "plot": "estimates", "dose_estimate": "ipw"}),
            "dose_estimate",
        ),
        (
            json!({"pdf": out("n.pdf"), "plot": "estimates", "outcomes": out("o.tsv")}),
            "outcomes",
        ),
        (
            json!({"pdf": out("n.pdf"), "plot": "estimates", "estimates_tables": ["x,y.parquet"]}),
            "comma",
        ),
    ] {
        let bad: ExportArgs = serde_json::from_value(bad).unwrap();
        let Err(e) = open.export_still(&bad) else {
            panic!("{says}: not refused")
        };
        let e = format!("{e:#}");
        assert!(e.contains(says), "{e}");
    }
    // an estimate column refused as the command line refuses it
    let bad: ExportArgs = serde_json::from_value(
        json!({"pdf": out("n.pdf"), "plot": "estimates", "estimates_x": "nonsense"}),
    )
    .unwrap();
    assert!(open.export_still(&bad).is_err());
}

/// Each estimate is named on the command line as its column; a field
/// method's response form is its published form's columns with `_resp`
/// after the method's name, and each form names the other. A table holding
/// one form, asked for the other, is refused naming the column it holds.
#[test]
fn the_response_form_s_estimates_are_their_own_columns() {
    use crate::lr_activity::ligand_effect::field_methods::response_column;
    use crate::view::estimates::{read_rows, EstimateColumn};
    use clap::ValueEnum;
    for &e in EstimateColumn::value_variants() {
        assert_eq!(crate::util::cli::value_name(&e), e.column());
        if let Some(other) = e.other_form() {
            assert_eq!(other.other_form(), Some(e));
            let (receptor, response) = if e.column().contains("_resp") {
                (other, e)
            } else {
                (e, other)
            };
            assert_eq!(response_column(receptor.column()), response.column());
            assert_eq!(response_column(receptor.p_column()), response.p_column());
            assert!(
                response.words().contains("target program (adapted)"),
                "{}",
                response.words()
            );
            assert_eq!(e.has_test(), other.has_test());
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resp.parquet");
    let one = |v: f32| vec![v];
    let (score, p, y, y_p) = (one(0.4), one(0.01), one(0.1), one(0.02));
    let text = |s: &str| -> Vec<Box<str>> { vec![s.into()] };
    let (section, ligand, receptor) = (text("all"), text("GENE1"), text("GENE2"));
    write_named_table(
        &path.to_string_lossy(),
        "row",
        &text("0"),
        &[
            ("section".into(), Column::Str(&section)),
            ("ligand".into(), Column::Str(&ligand)),
            ("receptor".into(), Column::Str(&receptor)),
            ("cellphonedb_resp_score".into(), Column::F32(&score)),
            ("cellphonedb_resp_p".into(), Column::F32(&p)),
            ("effect_outcome".into(), Column::F32(&y)),
            ("effect_outcome_p".into(), Column::F32(&y_p)),
        ],
    )
    .unwrap();
    let path = path.to_string_lossy();
    let rows = read_rows(
        &path,
        EstimateColumn::CellphonedbRespScore,
        EstimateColumn::EffectOutcome,
    )
    .unwrap();
    assert_eq!(rows[0].2[0], 0.4f32 as f64);
    let e = read_rows(
        &path,
        EstimateColumn::CellphonedbScore,
        EstimateColumn::EffectOutcome,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("has no cellphonedb_score") && e.contains("holds cellphonedb_resp_score"),
        "{e}"
    );
}
