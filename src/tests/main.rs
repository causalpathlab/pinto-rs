use super::*;

fn out_of(argv: &[&str]) -> String {
    let mut cli = Cli::try_parse_from(argv).unwrap_or_else(|e| panic!("{e}"));
    name_folder_out(&mut cli.commands);
    let (out, _) = cli.commands.out_mut().unwrap();
    out.to_string()
}

#[test]
fn an_out_ending_in_a_slash_is_a_folder_named_for_the_method() {
    assert_eq!(
        out_of(&["pinto", "fit", "lc", "d.zarr", "--out", "res/"]),
        "res/lc"
    );
    assert_eq!(
        out_of(&["pinto", "fit", "dsvd", "d.zarr", "--out", "a/b/"]),
        "a/b/dsvd"
    );
    assert_eq!(
        out_of(&["pinto", "fit", "lc", "d.zarr", "--out", "res/r"]),
        "res/r"
    );
    // as `pinto run` names it
    assert_eq!(
        out_of(&["pinto", "fit", "cage-cell", "d.zarr", "--out", "res/"]),
        "res/cage-cell"
    );
}

fn lra(extra: &[&str]) -> Result<SrtLrActivityArgs, clap::Error> {
    let mut argv = vec!["pinto", "lra"];
    argv.extend_from_slice(extra);
    match Cli::try_parse_from(argv)?.commands {
        Commands::Lra(a) => Ok(a.args),
        _ => panic!("not lra"),
    }
}

#[test]
fn lra_methods_parse_and_default_to_contact_effect() {
    use lr_activity::args::LraMethod;
    let a = lra(&["--from", "r.pinto.json"]).unwrap();
    assert_eq!(a.method, LraMethod::ContactEffect);
    assert_eq!(a.input.from.as_deref(), Some("r.pinto.json"));
    assert!(a.out.is_none() && a.input.data_files.is_empty());
    for (name, m) in [
        ("contact-effect", LraMethod::ContactEffect),
        ("coexpression-test", LraMethod::CoexpressionTest),
        ("coexpression-scores", LraMethod::CoexpressionScores),
    ] {
        assert_eq!(
            lra(&["-f", "r.pinto.json", "--method", name])
                .unwrap()
                .method,
            m
        );
    }
    assert!(lra(&["--method", "permutation"]).is_err());
    let a = lra(&["d.zarr", "--coord", "c.csv", "-o", "o"]).unwrap();
    assert_eq!(a.input.data_files, vec!["d.zarr".into()]);
    assert_eq!(a.input.coord_files, vec!["c.csv".into()]);
}

#[test]
fn lra_simulate_parses_its_study_flags() {
    let parse = |extra: &[&str]| {
        let mut argv = vec!["pinto", "lra", "simulate"];
        argv.extend_from_slice(extra);
        match Cli::try_parse_from(argv)
            .unwrap_or_else(|e| panic!("{e}"))
            .commands
        {
            Commands::Lra(a) => match a.simulate {
                Some(LraSub::Simulate(s)) => s,
                _ => panic!("not lra simulate"),
            },
            _ => panic!("not lra-simulate"),
        }
    };
    let a = parse(&["--from", "r.pinto.json", "-o", "x"]);
    assert_eq!(a.out.as_deref(), Some("x"));
    // The study file and its example are gone.
    for flag in [&["--study", "s.json"][..], &["--example-study"][..]] {
        let argv = [&["pinto", "lra", "simulate", "--from", "r"][..], flag].concat();
        assert!(Cli::try_parse_from(argv).is_err(), "{flag:?} still parses");
    }
    let mut cli =
        Cli::try_parse_from(["pinto", "lra", "simulate", "-f", "r", "-o", "res/"]).unwrap();
    name_folder_out(&mut cli.commands);
    assert_eq!(cli.commands.out_mut().unwrap().0.as_ref(), "res/lra");
    // The benchmark flags are gone from lra.
    assert!(lra(&["-f", "r", "--sim-reps", "3"]).is_err());
}

/// `--knn-spatial 0` is refused as it is parsed, by lra and lra-simulate
/// alike, rather than quietly built as one contact per cell.
#[test]
fn lra_needs_a_contact_per_cell_at_least() {
    for cmd in [&["lra"][..], &["lra", "simulate"]] {
        let parse = |k: &str| {
            Cli::try_parse_from(
                [
                    &["pinto"][..],
                    cmd,
                    &["d.zarr", "--coord", "c.csv", "--knn-spatial", k][..],
                ]
                .concat(),
            )
        };
        assert!(parse("0").is_err(), "{cmd:?}");
        assert!(parse("1").is_ok(), "{cmd:?}");
    }
}

fn lra_simulate(extra: &[&str]) -> LraSimulateArgs {
    let mut argv = vec!["pinto", "lra", "simulate"];
    argv.extend_from_slice(extra);
    match Cli::try_parse_from(argv)
        .unwrap_or_else(|e| panic!("{e}"))
        .commands
    {
        Commands::Lra(a) => match a.simulate {
            Some(LraSub::Simulate(s)) => *s,
            _ => panic!("not lra simulate"),
        },
        _ => panic!("not lra-simulate"),
    }
}

/// Any of `--one`, `--set`, `--pairs` and `--null-pairs` selects the
/// single-scenario mode, its pair counts ten each unless given; without
/// them the built-in grid runs.
#[test]
fn lra_simulate_selects_one_scenario_by_its_flags() {
    let base = ["--from", "r.pinto.json", "-o", "x"];
    let with = |extra: &[&str]| lra_simulate(&[&base[..], extra].concat());
    assert!(with(&[]).single().unwrap().is_none(), "the grid");
    for extra in [
        &["--one"][..],
        &["--set", "effect_pve=0.05"],
        &["--set=marker=1"],
        &["--pairs", "4"],
        &["--null-pairs=3"],
    ] {
        assert!(with(extra).single().unwrap().is_some(), "{extra:?}");
    }
    let one = with(&["--set", "effect_pve=0.05", "--set", "rep=2", "--pairs=4"])
        .single()
        .unwrap()
        .unwrap();
    assert_eq!((one.planted, one.null), (4, 10));
    assert_eq!((one.scenario.effect_pve, one.scenario.rep), (0.05, 2));
    assert!(Cli::try_parse_from(
        [&["pinto", "lra", "simulate"][..], &base, &["--pairs", "0"]].concat()
    )
    .is_err());
}

/// A receptor effect, which only the field methods' receptor form reads,
/// is refused at the command line without that form.
#[test]
fn lra_simulate_refuses_a_receptor_effect_without_the_receptor_form() {
    let base = [
        "--from",
        "r.pinto.json",
        "-o",
        "x",
        "--set",
        "receptor_effect_pve=0.2",
    ];
    let with = |extra: &[&str]| lra_simulate(&[&base[..], extra].concat()).single();
    let err = with(&[]).unwrap_err().to_string();
    assert!(err.contains("--field-methods-read receptor"), "{err}");
    for form in ["receptor", "response,receptor"] {
        assert!(
            with(&["--field-methods-read", form]).unwrap().is_some(),
            "{form}"
        );
    }
}

/// A single-scenario call checks its point and its `--out` before reading
/// any data: the data files here do not exist, and the error is the point's.
#[test]
fn lra_simulate_refuses_a_bad_point_before_reading_data() {
    let data = ["missing.zarr", "--coord", "missing.csv"];
    let run = |extra: &[&str]| {
        lr_activity::fit_lra_simulate(&lra_simulate(&[&data[..], extra].concat()))
            .unwrap_err()
            .to_string()
    };
    let e = run(&[
        "-o",
        "x",
        "--set",
        "effect_pve=0.8",
        "--set",
        "response_field_pve=0.5",
    ]);
    assert!(e.contains("PVE out of range"), "{e}");
    let e = run(&["-o", "x", "--set", "no_such_key=1"]);
    assert!(e.contains("no_such_key"), "{e}");
    let e = run(&["--set", "effect_pve=0.05"]);
    assert!(e.contains("--out"), "{e}");
    let e =
        lr_activity::fit_lra_simulate(&lra_simulate(&["--from", "missing.pinto.json", "--one"]))
            .unwrap_err()
            .to_string();
    assert!(e.contains("--out"), "{e}");
}

/// A simulate shard, grid or single scenario, takes its earlier shard file
/// away before reading any data, so a shard file is always of its latest
/// attempt finished (a merge never records an `--export` the attempt is
/// rewriting as complete).
#[test]
fn lra_simulate_shard_clears_its_earlier_shard_file_first() {
    use crate::lr_activity::ligand_effect::shard::{sim_path, Shard};
    use std::path::Path;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("sim").to_string_lossy().into_owned();
    let s = Shard { index: 0, count: 2 };
    let other = sim_path(&out, Shard { index: 1, count: 2 });
    for single in [false, true] {
        std::fs::write(sim_path(&out, s), b"an earlier attempt's").unwrap();
        std::fs::write(&other, b"the other shard's").unwrap();
        let mut argv = vec!["missing.zarr", "--coord", "missing.csv", "-o", &out];
        argv.extend(["--shard", "0/2"]);
        if single {
            argv.extend(["--set", "effect_pve=0.05"]);
        }
        assert!(lr_activity::fit_lra_simulate(&lra_simulate(&argv)).is_err());
        assert!(!Path::new(&sim_path(&out, s)).exists(), "single {single}");
        assert!(
            Path::new(&other).exists(),
            "single {single}: another shard's file kept"
        );
    }
}

#[test]
fn lra_simulate_has_a_version() {
    let e = Cli::try_parse_from(["pinto", "lra", "simulate", "--version"]).unwrap_err();
    assert_eq!(e.kind(), clap::error::ErrorKind::DisplayVersion);
}

/// A single scenario never takes the `--from` run's own prefix, whose
/// `{prefix}.lra-simulate.parquet` is the grid's the manifest records.
#[test]
fn lra_simulate_keeps_a_single_scenario_off_the_run_s_table() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("d.zarr"), b"").unwrap();
    let m = dir.path().join("run.pinto.json");
    crate::util::metadata::PintoMetadata {
        command: "lc".into(),
        prefix: "run".into(),
        data_files: Some(vec!["d.zarr".into()]),
        ..Default::default()
    }
    .write(&m)
    .unwrap();
    let from = m.to_string_lossy().into_owned();
    let prefix = dir.path().join("run").to_string_lossy().into_owned();
    let e =
        lr_activity::fit_lra_simulate(&lra_simulate(&["--from", &from, "-o", &prefix, "--one"]))
            .unwrap_err()
            .to_string();
    assert!(e.contains("prefix"), "{e}");
    let other = dir.path().join("other").to_string_lossy().into_owned();
    let e = lr_activity::fit_lra_simulate(&lra_simulate(&["--from", &from, "-o", &other, "--one"]))
        .unwrap_err()
        .to_string();
    assert!(
        !e.contains("prefix"),
        "another prefix gets past the check: {e}"
    );
    // The same folder by a symbolic link is the same prefix, either way round.
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(dir.path(), &link).unwrap();
    let linked = |name: &str| link.join(name).to_string_lossy().into_owned();
    for (from, out) in [
        (linked("run.pinto.json"), prefix.clone()),
        (from, linked("run")),
    ] {
        let e =
            lr_activity::fit_lra_simulate(&lra_simulate(&["--from", &from, "-o", &out, "--one"]))
                .unwrap_err()
                .to_string();
        assert!(e.contains("prefix"), "--from {from} -o {out}: {e}");
    }
    // A folder not made yet and left by `..`, and on a file system that
    // ignores case the name in another case, are the same prefix too.
    let mut same = vec![dir.path().join("new").join("..").join("run")];
    if dir.path().join("RUN.pinto.json").is_file() {
        same.push(dir.path().join("RUN"));
    }
    for out in same {
        let out = out.to_string_lossy().into_owned();
        let e = lr_activity::fit_lra_simulate(&lra_simulate(&[
            "--from",
            &m.to_string_lossy(),
            "-o",
            &out,
            "--one",
        ]))
        .unwrap_err()
        .to_string();
        assert!(e.contains("prefix"), "-o {out}: {e}");
    }
}

/// A single scenario removes an earlier call's table and sidecar under its
/// prefix before it reads any data, so a call that fails there leaves
/// neither to pass for its own.
#[test]
fn lra_simulate_clears_a_single_scenario_s_earlier_outputs_first() {
    let dir = tempfile::tempdir().unwrap();
    // A data file that is there but cannot be read.
    std::fs::write(dir.path().join("d.zarr"), b"").unwrap();
    let m = dir.path().join("run.pinto.json");
    crate::util::metadata::PintoMetadata {
        command: "lc".into(),
        prefix: "run".into(),
        data_files: Some(vec!["d.zarr".into()]),
        ..Default::default()
    }
    .write(&m)
    .unwrap();
    let out = dir.path().join("p").to_string_lossy().into_owned();
    let earlier = [
        format!("{out}.lra-simulate.parquet"),
        format!("{out}.lra-simulate.json"),
    ];
    for f in &earlier {
        std::fs::write(f, "an earlier call's").unwrap();
    }
    let from = m.to_string_lossy().into_owned();
    lr_activity::fit_lra_simulate(&lra_simulate(&["--from", &from, "-o", &out, "--one"]))
        .unwrap_err();
    for f in &earlier {
        assert!(!std::path::Path::new(f).exists(), "{f} is left");
    }
}

/// Draws one command's help, short or long.
type Render = fn(&mut clap::Command) -> clap::builder::StyledStr;

/// Every command's help as `render` draws it, the top level's first, each
/// with the command line that reaches it.
fn every_help(render: Render) -> Vec<(String, String)> {
    fn walk(
        cmd: &mut clap::Command,
        path: String,
        render: Render,
        out: &mut Vec<(String, String)>,
    ) {
        out.push((path.clone(), render(cmd).to_string()));
        for sub in cmd.get_subcommands_mut() {
            let p = format!("{path} {}", sub.get_name());
            walk(sub, p, render, out);
        }
    }
    let mut out = Vec::new();
    walk(&mut built_cli(), "pinto".into(), render, &mut out);
    out
}

/// Every command's help as `render` draws it, then the README.
fn help_and_readme(render: Render) -> Vec<(String, String)> {
    let mut out = every_help(render);
    out.push(("README.md".into(), include_str!("../../README.md").into()));
    out
}

/// The annotate stub is gone: its name and alias are unknown commands.
#[test]
fn annotate_is_no_command() {
    for name in ["annotate", "cage-annotate"] {
        let err = built_cli()
            .try_get_matches_from(["pinto", name])
            .expect_err(name);
        assert_eq!(
            err.kind(),
            clap::error::ErrorKind::InvalidSubcommand,
            "{name}"
        );
    }
}

/// No help, short or long, nor the README or the notices, names a method
/// pinto dropped for its license (the names are spelt in pieces so a search
/// of the tree finds none).
#[test]
fn no_help_names_a_dropped_method() {
    let dropped = [["bank", "sy"].concat(), ["mc", "lust"].concat()];
    let notices = (
        "THIRD_PARTY_NOTICES.md".to_string(),
        include_str!("../../THIRD_PARTY_NOTICES.md").to_string(),
    );
    let texts = [clap::Command::render_help, clap::Command::render_long_help]
        .into_iter()
        .flat_map(help_and_readme)
        .chain([notices]);
    for (path, text) in texts {
        let text = text.to_lowercase();
        for d in &dropped {
            assert!(!text.contains(d.as_str()), "{path} names {d}");
        }
    }
}

/// cage-cell has its own --embedding-l2 default; cage keeps cage's, and
/// either takes the flag when it is given.
#[test]
fn cage_cell_defaults_to_no_embedding_l2_and_cage_keeps_its_own() {
    let l2 = |argv: &[&str]| match Cli::try_parse_from(argv)
        .unwrap_or_else(|e| panic!("{e}"))
        .commands
    {
        Commands::Fit(Fit::Cage(a) | Fit::CageCell(a)) => a.embedding_l2,
        _ => panic!("not cage"),
    };
    assert_eq!(l2(&["pinto", "fit", "cage", "d.zarr", "-o", "o"]), 0.0625);
    assert_eq!(l2(&["pinto", "fit", "cage-cell", "d.zarr", "-o", "o"]), 0.0);
    for cmd in ["cage", "cage-cell"] {
        assert_eq!(
            l2(&[
                "pinto",
                "fit",
                cmd,
                "d.zarr",
                "-o",
                "o",
                "--embedding-l2",
                "0.25"
            ]),
            0.25
        );
    }
}

/// cage-cell names the flags given on its command line that shape only the
/// pseudobulks, in a run that builds none: one without feature modules
/// (`--feature-modules 0`, or the default yielding to
/// `--feature-inclusion moran`). It names none it was not given (their
/// defaults are not the user's doing), and none in a run with modules, the
/// default, whose seeding pseudobulks they shape.
#[test]
fn cage_cell_names_only_the_no_op_flags_it_was_given() {
    use cell_activity_graph_embedding::fit::cell_level_no_ops;
    let given = |extra: &[&str]| cage_cell(extra, cell_level_no_ops);
    let shaping = ["-d", "3", "--n-hvg", "100"];
    let with = |more: &[&str]| given(&[&shaping[..], more].concat());
    for off in [
        &["--feature-modules", "0"][..],
        &["--feature-inclusion", "moran"][..],
    ] {
        assert!(given(off).is_empty(), "{off:?}");
        assert_eq!(with(off), ["--n-hvg", "--n-pseudobulk"], "{off:?}");
    }
    // the batch-effect estimate reads --num-levels, so it is not a no-op
    assert_eq!(
        given(&[
            "--num-levels=9",
            "--must-train-features",
            "f.txt",
            "--feature-modules",
            "0"
        ]),
        ["--must-train-features"]
    );
    // with modules, by default or by the flag, the pseudobulks seed them
    assert!(given(&[]).is_empty());
    assert!(with(&[]).is_empty());
    assert!(with(&["--feature-modules", "4"]).is_empty());
    assert!(with(&["--feature-modules", "auto"]).is_empty());
}

/// cage-cell takes `--feature-modules` as cage does, before it reads a
/// file.
#[test]
fn cage_cell_takes_feature_modules() {
    use cell_activity_graph_embedding::fit::check_cell_level;
    let modules = ["--feature-modules", "4", "--n-pseudobulk", "3"];
    assert!(cage_cell(&modules, check_cell_level).unwrap().is_empty());
    // under auto the fit may find no module layer, and only then did the
    // flags shaping its seeding pseudobulks do nothing: they are handed on
    let seeding = |extra: &[&str]| cage_cell(extra, check_cell_level).unwrap();
    assert_eq!(seeding(&["--n-pseudobulk", "3"]), ["--n-pseudobulk"]);
    assert_eq!(
        seeding(&["--n-hvg", "9", "--feature-modules", "auto"]),
        ["--n-hvg"]
    );
    assert!(seeding(&[]).is_empty());
    assert!(seeding(&["--n-hvg", "9", "--feature-modules", "0"]).is_empty());
}

/// cage-cell refuses, before it reads a file, what needs a hierarchy of
/// pseudobulks (`--feature-embedding`), and takes `--chain-levels`, which no
/// run uses any more (the fit warns of it).
#[test]
fn cage_cell_refuses_hierarchy_flags() {
    use cell_activity_graph_embedding::fit::check_cell_level;
    let e = cage_cell(&["--feature-embedding", "dict.parquet"], |c, m| {
        check_cell_level(c, m).unwrap_err().to_string()
    });
    assert!(e.starts_with("cage-cell: --feature-embedding"), "{e}");
    assert!(cage_cell(&["--chain-levels", "1"], check_cell_level).is_ok());
    assert!(cage_cell(&[], check_cell_level).is_ok());
}

/// `f` of `pinto fit cage-cell` with `extra`, as built, and its matches.
fn cage_cell<T>(extra: &[&str], f: impl Fn(&clap::Command, &clap::ArgMatches) -> T) -> T {
    use clap::CommandFactory;
    let argv = [
        &["pinto", "fit", "cage-cell", "d.zarr", "-o", "o"][..],
        extra,
    ]
    .concat();
    let mut cmd = Cli::command();
    let m = cmd.try_get_matches_from_mut(argv).unwrap();
    f(
        cmd.find_subcommand("fit")
            .and_then(|f| f.find_subcommand("cage-cell"))
            .unwrap(),
        m.subcommand_matches("fit")
            .and_then(|f| f.subcommand_matches("cage-cell"))
            .unwrap(),
    )
}

/// `--inclusion-blocks` is a tuning knob, hidden; `--feature-inclusion` and
/// `--feature-modules` are shown, on cage and cage-cell alike.
#[test]
fn cage_hides_the_inclusion_knob() {
    let cli = built_cli();
    for cmd in ["cage", "cage-cell"] {
        let sub = crate::cli_path::find(&cli, cmd).expect(cmd).1;
        let hidden = |id: &str| {
            sub.get_arguments()
                .find(|a| a.get_id() == id)
                .unwrap_or_else(|| panic!("{cmd}: no {id}"))
                .is_hide_set()
        };
        assert!(hidden("inclusion_blocks"), "{cmd}");
        assert!(!hidden("feature_inclusion"), "{cmd}");
        assert!(!hidden("feature_modules"), "{cmd}");
    }
}

/// A one-cell manifest at `{dir}/run` naming `command`, the model kind
/// impute dispatches on; no other artifact is written.
fn tiny_model(dir: &std::path::Path, command: &str) -> String {
    use crate::util::metadata::{create_dsvd_metadata, GraphParams, RunInputs};
    let prefix = dir.join("run").to_string_lossy().to_string();
    let data_files: Vec<Box<str>> = vec!["a.zarr".into()];
    let mut meta = create_dsvd_metadata(&RunInputs {
        prefix: &prefix,
        data_files: &data_files,
        coord_file: None,
        coord_columns: &[],
        n_cells: 1,
        n_features: 1,
        n_edges: 0,
        k: 1,
        graph: GraphParams::default(),
        ablation: None,
        delta: None,
    });
    meta.command = command.into();
    meta.write(&dir.join("run.pinto.json")).unwrap();
    prefix
}

/// `pinto apply impute` of the model at `model` with the extra flags `extra`: its
/// error message.
fn impute_error(model: &str, extra: &[&str]) -> String {
    use clap::CommandFactory;
    let mut argv = vec![
        "pinto", "apply", "impute", "q.zarr", "--model", model, "-o", "o",
    ];
    argv.extend_from_slice(extra);
    let mut cmd = Cli::command();
    let m = cmd.try_get_matches_from_mut(&argv).unwrap();
    let qc_given = util::input::SrtInputArgs::qc_flags_given(
        cmd.find_subcommand("apply")
            .and_then(|f| f.find_subcommand("impute"))
            .unwrap(),
        m.subcommand_matches("apply")
            .and_then(|f| f.subcommand_matches("impute"))
            .unwrap(),
    );
    let Commands::Apply(Apply::Impute(a)) = Cli::try_parse_from(argv).unwrap().commands else {
        panic!("not impute")
    };
    crate::impute::run_impute(&a, &qc_given)
        .unwrap_err()
        .to_string()
}

/// impute of an lc / dsvd model runs no cell QC, so it refuses every QC
/// flag given on the command line, by name, even at its default value,
/// before it reads a file. `--no-qc` asks for what that path does and is
/// not refused; a cage model's impute runs QC through `pinto apply predict` and is
/// not refused.
#[test]
fn impute_refuses_qc_flags_on_the_profile_path_only() {
    let dir = tempfile::tempdir().unwrap();
    let lc = tiny_model(dir.path(), "lc");
    let err = impute_error(&lc, &["--qc-mads", "5"]);
    assert!(err.contains("runs no cell QC"), "{err}");
    assert!(err.contains(": --qc-mads would"), "{err}");
    let err = impute_error(&lc, &["--no-qc", "--qc-min-counts", "1", "--qc-histogram"]);
    assert!(
        err.contains(": --qc-min-counts, --qc-histogram would"),
        "{err}"
    );
    // neither --no-qc nor the defaults are reported: the run goes on and
    // fails later
    for extra in [&[][..], &["--no-qc"]] {
        let err = impute_error(&lc, extra);
        assert!(!err.contains("runs no cell QC"), "{err}");
    }

    let cage_dir = tempfile::tempdir().unwrap();
    let cage = tiny_model(cage_dir.path(), "cage");
    let err = impute_error(&cage, &["--qc-mads", "5"]);
    assert!(!err.contains("runs no cell QC"), "{err}");
}

/// impute refuses a feature QC floor as every other command that takes the
/// flag does, as it parses its command line.
#[test]
fn impute_refuses_a_feature_qc_floor() {
    let argv = [
        "pinto", "apply", "impute", "q.zarr", "--model", "m", "-o", "o",
    ];
    let parse =
        |floor: &str| Cli::try_parse_from([&argv[..], &["--qc-feature-min-cells", floor]].concat());
    assert!(parse("0").is_ok());
    let err = parse("5").err().unwrap().to_string();
    assert!(err.contains("--qc-feature-min-cells"), "{err}");
    assert!(err.contains("reads only the cell QC"), "{err}");
}
