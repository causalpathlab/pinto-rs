use super::*;
use crate::built_cli as cli;
use crate::lr_activity::ligand_effect::output::{read_pooled_effects, Estimator, SimRun};
use crate::lr_activity::ligand_effect::simulate::Scenario;
use crate::lr_activity::lra_outputs;
use crate::run::lra_table_summary::effects_summary;
use legume_numeric::matrix::parquet::{write_named_table, Column};

fn lra_args(v: Value) -> LraToolArgs {
    crate::mcp::parse(v).unwrap()
}

// * Command lines

#[test]
fn run_lra_builds_pinto_lras_command_line() {
    let a = lra_args(json!({
        "run": "r.pinto.json",
        "method": "coexpression-test",
        "lr_pairs": "pairs.tsv",
        "targets": ["a.gmt", "b.tsv"],
        "species": "mouse",
    }));
    let argv = lra_argv(
        &a,
        LraMethod::CoexpressionTest,
        Some("/p/r.pinto.json"),
        "/p/out",
    );
    let pairs = shown_path(Path::new("pairs.tsv"));
    let targets = format!(
        "{},{}",
        shown_path(Path::new("a.gmt")),
        shown_path(Path::new("b.tsv"))
    );
    let want: Vec<String> = [
        "lra",
        "--from=/p/r.pinto.json",
        "--out=/p/out",
        "--method=coexpression-test",
        &format!("--lr-pairs={pairs}"),
        &format!("--targets={targets}"),
        "--species=mouse",
    ]
    .map(String::from)
    .to_vec();
    assert_eq!(argv, want);
    checked(&cli(), &argv).unwrap();
    // Only what was given: the CLI's defaults stay its own.
    let bare = lra_argv(
        &lra_args(json!({"run": "r"})),
        LraMethod::ContactEffect,
        Some("r.pinto.json"),
        "o",
    );
    assert_eq!(bare, ["lra", "--from=r.pinto.json", "--out=o"]);
    // clap's complaint on a value pinto does not take.
    let bad = lra_argv(
        &lra_args(json!({"run": "r", "species": "fish"})),
        LraMethod::ContactEffect,
        Some("r"),
        "o",
    );
    assert!(checked(&cli(), &bad)
        .unwrap_err()
        .to_string()
        .contains("fish"));
}

#[test]
fn run_lra_passes_only_and_writes_the_subset_table() {
    let a = lra_args(json!({"run": "r", "only": ["LIGA1", "LIGB1:RECE1_RECE2"]}));
    let argv = lra_argv(
        &a,
        LraMethod::ContactEffect,
        Some("/p/r.pinto.json"),
        "/p/out",
    );
    assert_eq!(argv[argv.len() - 1], "--only=LIGA1,LIGB1:RECE1_RECE2");
    checked(&cli(), &argv).unwrap();
    let made = lra_outputs(LraMethod::ContactEffect, "/p/out", &a.only());
    let tag = crate::lr_activity::ligand_effect::only::tag(&a.only());
    assert_eq!(
        made[0],
        Path::new(&format!("/p/out.lra.only-{tag}.parquet"))
    );
    assert!(crate::mcp::parse::<LraToolArgs>(json!({"run": "r", "only": "LIGA1"})).is_err());
}

#[test]
fn run_lra_passes_shard_and_writes_its_shard_file() {
    let a = lra_args(json!({"run": "r", "shard": "1/4"}));
    let argv = lra_argv(
        &a,
        LraMethod::ContactEffect,
        Some("/p/r.pinto.json"),
        "/p/out",
    );
    assert_eq!(argv[argv.len() - 1], "--shard=1/4");
    checked_lra(&cli(), &argv).unwrap();
    assert_eq!(
        a.outputs(LraMethod::ContactEffect, "/p/out"),
        [PathBuf::from("/p/out.lra.shard-1-of-4.cbor")]
    );
    // the merge it points to names every shard under the same out
    let merge = merge_args(a.shard().unwrap().unwrap(), "/p/out", None);
    let shards: Vec<String> = (0..4)
        .map(|i| format!("/p/out.lra.shard-{i}-of-4.cbor"))
        .collect();
    assert_eq!(merge, json!({"shards": shards, "out": "/p/out"}));
    assert!(lra_args(json!({"run": "r", "shard": "4/4"}))
        .shard()
        .is_err());
}

#[test]
fn run_lra_stratifies_by_link_community_by_default() {
    let dir = tempfile::tempdir().unwrap();
    let run = crate::run::lra_link_communities::run_with_link_communities(dir.path(), true);
    let made = |v: Value| lra_args(v).outputs(LraMethod::ContactEffect, "/p/out");
    let by_community = PathBuf::from("/p/out.lra.by-link-community.parquet");
    // by default: the whole tissue, then each community, collected
    let all = made(json!({"run": run}));
    assert_eq!(all[0], PathBuf::from("/p/out.lra.parquet"));
    assert!(all.contains(&by_community), "{all:?}");
    for k in [0, 1] {
        let table = PathBuf::from(format!("/p/out.lra.link-community-{k}.parquet"));
        assert!(all.contains(&table), "{all:?}");
    }
    // a finished stratified call is read back by what it always writes (a
    // community too small is left out), unless it asks for another
    // min_receivers than its tables can show
    let a = lra_args(json!({"run": run}));
    let always = a.always_written(LraMethod::ContactEffect, "/p/out");
    assert!(always.contains(&by_community), "{always:?}");
    assert!(!always
        .iter()
        .any(|p| p.to_string_lossy().contains("link-community-")));
    assert!(a.read_back_allowed(LraMethod::ContactEffect));
    let other = lra_args(json!({"run": run, "min_receivers": 50}));
    assert!(!other.read_back_allowed(LraMethod::ContactEffect));
    // each community's null table is the call's too
    let nulls = made(json!({"run": run, "null_permutations": 10}));
    for k in [0, 1] {
        let null = PathBuf::from(format!("/p/out.lra.link-community-{k}.null.parquet"));
        assert!(nulls.contains(&null), "{nulls:?}");
    }
    // the whole tissue alone, one community, a shard or a few pairs: one scope
    for one in [
        json!({"run": run, "marginal_only": true}),
        json!({"run": run, "link_community": 1}),
        json!({"run": run, "shard": "0/2"}),
        json!({"run": run, "only": ["LIGA1"]}),
    ] {
        assert!(!made(one.clone()).contains(&by_community), "{one}");
    }
    // a run without link communities is estimated whole
    let plain = tempfile::tempdir().unwrap();
    let without = crate::run::lra_link_communities::run_with_link_communities(plain.path(), false);
    assert!(!made(json!({"run": without})).contains(&by_community));
    // nor one whose link-community table is gone, as `pinto lra` falls back
    let moved = tempfile::tempdir().unwrap();
    let gone = crate::run::lra_link_communities::run_with_link_communities(moved.path(), true);
    std::fs::remove_file(moved.path().join("run.link_community.parquet")).unwrap();
    assert!(!made(json!({"run": gone})).contains(&by_community));
    // --marginal-only reaches the command line, and refuses a community
    let a = lra_args(json!({"run": run, "marginal_only": true}));
    let argv = lra_argv(&a, LraMethod::ContactEffect, Some(&run), "/p/out");
    assert!(argv.contains(&"--marginal-only".to_string()), "{argv:?}");
    checked_lra(&cli(), &argv).unwrap();
    let both = lra_args(json!({"run": run, "marginal_only": true, "link_community": 1}));
    let argv = lra_argv(&both, LraMethod::ContactEffect, Some(&run), "o");
    let said = checked_lra(&cli(), &argv).unwrap_err().to_string();
    assert!(said.contains("--marginal-only"), "{said}");
}

/// A full run removes an earlier run's collected tables, so an out holding
/// them is refused like one holding its outputs, though it does not write
/// them; a call of one scope removes none.
#[test]
fn a_full_run_guards_the_collected_tables_it_removes() {
    use crate::lr_activity::ligand_effect::stratified::collected_table_paths;
    let collected = collected_table_paths("o").map(PathBuf::from);
    let full = lra_args(json!({"run": "r", "marginal_only": true}));
    let (written, guarded) = (
        full.outputs(LraMethod::ContactEffect, "o"),
        full.outputs_and_removed(LraMethod::ContactEffect, "o"),
    );
    for p in &collected {
        assert!(!written.contains(p) && guarded.contains(p), "{p:?}");
    }
    let one = lra_args(json!({"run": "r", "only": ["LIGA1"]}));
    let guarded = one.outputs_and_removed(LraMethod::ContactEffect, "o");
    assert!(collected.iter().all(|p| !guarded.contains(p)));
}

#[test]
fn run_lra_refuses_shard_with_only_or_another_method() {
    let both = lra_args(json!({"run": "r", "shard": "0/2", "only": ["LIGA1"]}));
    let argv = lra_argv(&both, LraMethod::ContactEffect, Some("r.pinto.json"), "o");
    let said = checked_lra(&cli(), &argv).unwrap_err().to_string();
    assert!(
        said.contains("--shard") && said.contains("--only"),
        "{said}"
    );
    let coexpression = lra_args(json!({"run": "r", "shard": "0/2"}));
    let argv = lra_argv(
        &coexpression,
        LraMethod::CoexpressionTest,
        Some("r.pinto.json"),
        "o",
    );
    let said = checked_lra(&cli(), &argv).unwrap_err().to_string();
    assert!(said.contains("--shard"), "{said}");
}

#[test]
fn run_lra_merge_builds_pinto_lra_merges_command_line() {
    let shards = ["/p/o.lra.shard-1-of-2.cbor", "/p/o.lra.shard-0-of-2.cbor"];
    let a: LraMergeToolArgs =
        crate::mcp::parse(json!({"shards": shards, "out": "/p/o", "max_threads": 2})).unwrap();
    let argv = lra_merge_argv(&a, "/p/o");
    assert_eq!(
        argv,
        [
            "lra",
            "merge",
            shards[0],
            shards[1],
            "--out=/p/o",
            "--max-threads=2"
        ]
    );
    checked(&cli(), &argv).unwrap();
    assert!(crate::mcp::parse::<LraMergeToolArgs>(json!({"out": "o"})).is_err());
    assert!(crate::mcp::parse::<LraMergeToolArgs>(
        json!({"shards": shards, "out": "o", "only": []})
    )
    .is_err());
}

#[test]
fn each_method_declares_what_it_writes() {
    let names = |m| -> Vec<String> {
        lra_outputs(lra_method(m).unwrap(), "o", &[])
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect()
    };
    assert_eq!(names(None), ["o.lra.parquet", "o.lra.thresholds.parquet"]);
    assert_eq!(
        names(Some("coexpression-test")),
        ["o.lr_activity.parquet", "o.lr_activity.json"]
    );
    assert_eq!(names(Some("coexpression-scores")), ["o.lr_scores.parquet"]);
    let e = lra_method(Some("both")).unwrap_err().to_string();
    assert!(e.contains("contact-effect, coexpression-test"), "{e}");
    assert_eq!(named_out(Some("le/")).as_deref(), Some("le/lra"));
    assert_eq!(named_out(Some("le/x")).as_deref(), Some("le/x"));
}

#[test]
fn a_simulate_call_becomes_its_command_line() {
    let a: LraSimulateToolArgs =
        crate::mcp::parse(json!({"run": "r", "species": "human"})).unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    assert_eq!(
        argv,
        [
            "lra",
            "simulate",
            "--from=/p/r.pinto.json",
            "--out=/p/out",
            "--species=human"
        ]
    );
    checked(&cli(), &argv).unwrap();
    // The jackknife's kind passes through as given.
    let a: LraSimulateToolArgs = crate::mcp::parse(json!({
        "run": "r", "region": "/p/region.tsv", "region_jackknife": "no-refit"
    }))
    .unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    assert!(
        argv.iter().any(|w| w == "--region-jackknife=no-refit"),
        "{argv:?}"
    );
    checked(&cli(), &argv).unwrap();
    // Each pair's effect planted through a few link communities' links, a
    // share of them, each run read on the largest communities.
    let a: LraSimulateToolArgs = crate::mcp::parse(json!({
        "run": "r", "causal_link_communities": 3, "read_link_communities": 5,
        "planted_link_share": 0.25, "min_receivers": 50
    }))
    .unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    for flag in [
        "--causal-link-communities=3",
        "--read-link-communities=5",
        "--planted-link-share=0.25",
        "--min-receivers=50",
    ] {
        assert!(argv.iter().any(|w| w == flag), "{flag}: {argv:?}");
    }
    checked(&cli(), &argv).unwrap();
    // Each pair's effect planted in a few receiver cell types, half of them
    // negative, each run read on every type.
    let a: LraSimulateToolArgs = crate::mcp::parse(json!({
        "run": "r", "causal_cell_types": 2, "effect_sign_mix": 0.5
    }))
    .unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    for flag in ["--causal-cell-types=2", "--effect-sign-mix=0.5"] {
        assert!(argv.iter().any(|w| w == flag), "{flag}: {argv:?}");
    }
    checked(&cli(), &argv).unwrap();
    // The field methods' inputs exported, and the export an output: a
    // finished table without it is not this call's.
    let a: LraSimulateToolArgs =
        crate::mcp::parse(json!({"run": "r", "export": "/p/exp"})).unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    assert!(argv.iter().any(|w| w == "--export=/p/exp"), "{argv:?}");
    checked(&cli(), &argv).unwrap();
    assert!(
        a.outputs("/p/out")
            .contains(&std::path::PathBuf::from("/p/exp/export.json")),
        "{:?}",
        a.outputs("/p/out")
    );
    // A finished call's export is read back only if it names the call.
    let dir = tempfile::tempdir().unwrap();
    let exp = dir.path().join("exp");
    std::fs::create_dir(&exp).unwrap();
    let out = shown_path(&dir.path().join("o"));
    let a: LraSimulateToolArgs =
        crate::mcp::parse(json!({"run": "r", "export": exp, "seed": 5})).unwrap();
    for (seed, ok) in [(5, true), (6, false)] {
        let record = json!({"out": out, "seed": seed});
        std::fs::write(exp.join("export.json"), record.to_string()).unwrap();
        let made = a.check_made(&out, Path::new("none.pinto.json"));
        assert_eq!(made.is_ok(), ok, "seed {seed}: {made:?}");
    }
    // The tile width passes through as given, so a power check cuts the
    // tissue as the run it checks.
    let a: LraSimulateToolArgs =
        crate::mcp::parse(json!({"run": "r", "tile_width": 12.5})).unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    assert!(argv.iter().any(|w| w == "--tile-width=12.5"), "{argv:?}");
    checked(&cli(), &argv).unwrap();
    // A region benchmark on data no reference names.
    let a: LraSimulateToolArgs = crate::mcp::parse(json!({
        "run": "r", "lr_pairs": "/p/pairs.tsv", "targets": ["/p/t.tsv"],
        "region": "/p/region.tsv", "plant_region": "D3_specific_domain_1"
    }))
    .unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    let tail: Vec<&str> = argv[4..].iter().map(String::as_str).collect();
    assert_eq!(
        tail,
        [
            "--region=/p/region.tsv",
            "--lr-pairs=/p/pairs.tsv",
            "--targets=/p/t.tsv",
            "--plant-region=D3_specific_domain_1"
        ]
    );
    checked(&cli(), &argv).unwrap();
    // The study and its example are gone from the tool as from the CLI.
    for gone in ["study", "example_study"] {
        let call = json!({"run": "r", gone: true});
        assert!(
            crate::mcp::parse::<LraSimulateToolArgs>(call).is_err(),
            "{gone}"
        );
    }
}

#[test]
fn unknown_arguments_are_refused() {
    let e = crate::mcp::parse::<LraToolArgs>(json!({"run": "r", "fdr_level": 0.1}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("unknown field `fdr_level`"), "{e}");
    let e = crate::mcp::parse::<LraSimulateToolArgs>(json!({"reps": 3}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("unknown field `reps`"), "{e}");
    let none = crate::mcp::parse::<LraToolArgs>(json!({})).unwrap();
    assert!(
        none.input().run().is_err(),
        "run or data files are required"
    );
    let only_data: LraToolArgs = crate::mcp::parse(json!({"data_files": ["d.h5"]})).unwrap();
    assert!(
        only_data.input().run().is_err(),
        "data files need coordinates"
    );
}

#[test]
fn run_lra_refuses_what_a_run_or_data_files_would_ignore() {
    let dir = tempfile::tempdir().unwrap();
    let run = dir.path().join("r.pinto.json");
    std::fs::write(&run, "{}").unwrap();
    let run = run.to_str().unwrap();
    for ignored in [
        json!({"run": run, "coord_files": ["c.csv"]}),
        json!({"run": run, "batch_files": ["b.txt"]}),
        json!({"run": run, "knn_spatial": 7}),
        json!({"run": run, "coord_column_names": ["x", "y"]}),
    ] {
        let e = lra_args(ignored).input().run().unwrap_err().to_string();
        assert!(e.contains("read directly"), "{e}");
    }
    // The co-expression methods need a run's link communities.
    assert!(method_can_read(LraMethod::ContactEffect, None).is_ok());
    assert!(method_can_read(LraMethod::CoexpressionTest, Some(run)).is_ok());
    let e = method_can_read(LraMethod::CoexpressionScores, None).unwrap_err();
    assert!(e.to_string().contains("give run"), "{e}");
    // The call a reply names reads what this one read.
    let a = lra_args(json!({"run": run, "data_files": ["new.h5"]}));
    let args = a.input().args(Some(run));
    assert_eq!(args["run"], run);
    assert_eq!(args["data_files"], json!(["new.h5"]));
}

#[test]
fn run_lra_reads_data_files_and_passes_the_rest_of_the_flags() {
    let a = lra_args(json!({
        "data_files": ["d1.h5", "d2.h5"],
        "coord_files": ["c1.csv", "c2.csv"],
        "coord_column_names": ["x", "y"],
        "batch_files": ["b1.txt", "b2.txt"],
        "knn_spatial": 7,
        "seed": 3,
        "n_permutations": 20,
        "min_gene_count": 5.0,
    }));
    assert_eq!(a.input().run().unwrap(), None);
    let argv = lra_argv(&a, LraMethod::ContactEffect, None, "o");
    assert!(!argv.iter().any(|w| w.starts_with("--from")), "{argv:?}");
    for flag in [
        "--coord",
        "--coord-column-names",
        "--batch-files",
        "--knn-spatial",
        "--seed",
        "--n-permutations",
        "--min-gene-count",
    ] {
        let given = format!("{flag}=");
        assert!(
            argv.iter().any(|w| w.starts_with(&given)),
            "{flag}: {argv:?}"
        );
    }
    checked(&cli(), &argv).unwrap();
    let s: LraSimulateToolArgs = crate::mcp::parse(json!({
        "data_files": ["d.h5"],
        "coord_files": ["c.csv"],
        "seed": 3,
    }))
    .unwrap();
    let argv = lra_simulate_argv(&s, None, "o");
    assert!(argv.iter().any(|w| w == "--seed=3"), "{argv:?}");
    checked(&cli(), &argv).unwrap();
}

/// The removed `marginal_baselines` and `marginal_permutations` are refused
/// by name: every table line carries the field methods without asking.
#[test]
fn run_lra_refuses_the_removed_marginal_baselines() {
    for removed in ["marginal_baselines", "marginal_permutations"] {
        let e = crate::mcp::parse::<LraToolArgs>(json!({"run": "r", removed: true}))
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(e.contains(removed), "{removed}: {e}");
    }
}

// * Reading finished tables

/// A run's manifest at `dir` recording the full contact-effect table at
/// `{dir}/o` and a subset of it, each with `options`; the manifest's path
/// and the full table's outputs.
fn recorded_run(dir: &Path, options: LraOptions) -> (String, Vec<PathBuf>) {
    let run = dir.join("r.pinto.json");
    let out = dir.join("o").to_string_lossy().into_owned();
    let made = lra_outputs(LraMethod::ContactEffect, &out, &[]);
    let only: Vec<Box<str>> = vec!["LIGA1".into()];
    let subset = lra_outputs(LraMethod::ContactEffect, &out, &only);
    let mut m = PintoMetadata::default();
    let lra = &mut m.outputs.lra;
    lra.table = Some(crate::lr_activity::recorded(&made[0]));
    lra.options = Some(options.clone());
    lra.record_subset(crate::util::metadata::LraSubset {
        only: vec!["LIGA1".into()],
        table: crate::lr_activity::recorded(&subset[0]),
        thresholds: crate::lr_activity::recorded(&subset[1]),
        options: Some(LraOptions { seed: 9, ..options }),
        ..Default::default()
    });
    m.write(&run).unwrap();
    (run.to_string_lossy().into_owned(), made)
}

/// A finished table is read back only for a call asking what made it, as
/// the manifest records it: a call asking otherwise is refused, naming
/// what differs, rather than answered with flags that never made the
/// table. A table the manifest records nothing for is read back unchecked.
/// A table whose field methods are of another version, or recorded none
/// (made before them), is refused too: its columns are other methods.
#[test]
fn a_finished_table_answers_only_the_options_that_made_it() {
    use crate::lr_activity::ligand_effect::field_methods::FIELD_METHODS_VERSION;
    use crate::util::metadata::FieldMethodsRecord;
    let field = |version: u32| FieldMethodsRecord {
        version,
        spatialdm_l: 10.0,
        spatialdm_single_cell: true,
        ..FieldMethodsRecord::default()
    };
    for (record, named) in [(None, "version 1"), (Some(field(1)), "version 1")] {
        let dir = tempfile::tempdir().unwrap();
        let options = LraOptions {
            field_methods: record,
            ..LraOptions::default()
        };
        let (run, made) = recorded_run(dir.path(), options);
        let a = lra_args(json!({"run": run}));
        let e = made_as_asked(&a, LraMethod::ContactEffect, Path::new(&run), &made)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(named) && e.contains("remove the table") && !e.contains("options it"),
            "{e}"
        );
    }
    let dir = tempfile::tempdir().unwrap();
    let pairs = dir.path().join("pairs.tsv").to_string_lossy().into_owned();
    let options = LraOptions {
        lr_pairs: Some(shown_path(Path::new(&pairs))),
        field_methods: Some(field(FIELD_METHODS_VERSION)),
        ..LraOptions::default()
    };
    let (run, made) = recorded_run(dir.path(), options);
    let made_as = |extra: Value| {
        let mut v = json!({"run": run, "lr_pairs": pairs});
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let a = lra_args(v);
        let method = lra_method(a.method.as_deref()).unwrap();
        let made = if a.only.is_empty() {
            made.clone()
        } else {
            lra_outputs(
                method,
                &made[0].to_string_lossy().replace(".lra.parquet", ""),
                &a.only(),
            )
        };
        made_as_asked(&a, method, Path::new(&run), &made)
    };
    assert!(made_as(json!({})).unwrap(), "the call that made it");
    assert!(
        made_as(json!({"species": "auto", "seed": 42, "field_methods_read": ["response"]}))
            .unwrap(),
        "its defaults spelled out"
    );
    for (extra, named) in [
        (json!({"species": "mouse"}), "species"),
        (json!({"region": "regions.tsv"}), "region"),
        (json!({"seed": 3}), "seed"),
        (json!({"spatialdm_l": 5.0}), "spatialdm_l"),
        (json!({"spatialdm_spots": true}), "spatialdm_spots"),
        (
            json!({"field_methods_read": ["receptor"]}),
            "field_methods_read response, asked receptor",
        ),
        (
            json!({"field_methods_read": ["response", "receptor"]}),
            "field_methods_read response, asked response,receptor",
        ),
    ] {
        let e = made_as(extra.clone()).unwrap_err().to_string();
        assert!(
            e.contains(named) && e.contains("give another out"),
            "{extra}: {e}"
        );
    }
    let e = made_as(json!({"lr_pairs": null})).unwrap_err().to_string();
    assert!(e.contains("lr_pairs"), "{e}");
    // A subset answers with its own options.
    assert!(made_as(json!({"only": ["LIGA1"], "seed": 9})).unwrap());
    assert!(made_as(json!({"only": ["LIGA1"]})).is_err());
    // Nothing recorded for the co-expression methods, nor for a table the
    // manifest does not name.
    assert!(!made_as(json!({"method": "coexpression-scores", "species": "mouse"})).unwrap());
    // Nor for the data files a table read.
    assert!(!made_as(json!({"data_files": ["d.zarr"]})).unwrap());
    let elsewhere = lra_outputs(LraMethod::ContactEffect, "elsewhere", &[]);
    let a = lra_args(json!({"run": run, "species": "mouse"}));
    assert!(!made_as_asked(&a, LraMethod::ContactEffect, Path::new(&run), &elsewhere).unwrap());
}

/// The power check a reply suggests reads the pairs and programs the
/// analysis read: its lr_pairs, targets and species go with it.
#[test]
fn the_suggested_power_check_reads_the_same_pairs() {
    let a = lra_args(json!({
        "run": "r",
        "lr_pairs": "pairs.tsv",
        "targets": ["t.tsv"],
        "species": "human",
        "region": "regions.tsv",
        "only": ["LIGA1"],
    }));
    let args = a.simulate_args(Some("r.pinto.json"));
    assert_eq!(args["run"], "r.pinto.json");
    assert_eq!(args["lr_pairs"], "pairs.tsv");
    assert_eq!(args["targets"], json!(["t.tsv"]));
    assert_eq!(args["species"], "human");
    assert_eq!(args["region"], "regions.tsv");
    let s: LraSimulateToolArgs = crate::mcp::parse(args).unwrap();
    let argv = lra_simulate_argv(&s, Some("r.pinto.json"), "o");
    checked(&cli(), &argv).unwrap();
}

/// The by-cell-type table, written only when the input names cell types,
/// is listed when it was.
#[test]
fn a_reply_lists_the_by_cell_type_table_when_written() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("o.lra.parquet");
    write_effects(path.to_str().unwrap());
    let a = lra_args(json!({"run": "r"}));
    let made = [path.clone()];
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let written = |out: &str| {
        let reply = lra_reply(&a, LraMethod::ContactEffect, None, None, (out, &made)).unwrap();
        let Content::Json(v) = &reply[0] else {
            panic!("a JSON reply")
        };
        v["written"].to_string()
    };
    assert!(!written(&out).contains("by-cell-type"));
    std::fs::write(format!("{out}.lra.by-cell-type.parquet"), b"").unwrap();
    assert!(written(&out).contains("o.lra.by-cell-type.parquet"));
}

/// A reply read back unchecked shows no command: the call's flags may not
/// be those that made the table.
#[test]
fn an_unchecked_read_back_shows_no_command() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("o.lra.parquet");
    write_effects(path.to_str().unwrap());
    let a = lra_args(json!({"run": "r"}));
    let made = [path.clone()];
    let argv: Vec<String> = vec!["lra".into()];
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let reply = lra_reply(
        &a,
        LraMethod::ContactEffect,
        Some(&argv),
        None,
        (&out, &made),
    )
    .unwrap();
    let Content::Json(v) = &reply[0] else {
        panic!("a JSON reply")
    };
    assert_eq!(v["command"], "pinto lra");
    let reply = lra_reply(&a, LraMethod::ContactEffect, None, None, (&out, &made)).unwrap();
    let Content::Json(v) = &reply[0] else {
        panic!("a JSON reply")
    };
    assert!(v.get("command").is_none(), "{v}");
}

// * Replies

/// A small `{out}.lra.parquet`: three pairs pooled and one section row.
fn write_effects(path: &str) {
    let s = |v: &[&str]| -> Vec<Box<str>> { v.iter().map(|&x| x.into()).collect() };
    let section = s(&["all", "all", "all", "s1"]);
    let ligand = s(&["LIGB1", "LIGE1", "LIGF1", "LIGB1"]);
    let receptor = s(&["RECE1", "RECG1", "RECH1", "RECE1"]);
    let effect = [0.3f32, 0.01, f32::NAN, 0.4];
    let p = [3.21e-5f32, 0.4, f32::NAN, 1e-4];
    let lo = [20.0f32, -5.0, f32::NAN, 10.0];
    let hi = [51.0f32, 7.0, f32::NAN, 90.0];
    // the intervals as percent changes, written as log rate ratios
    let log = |v: [f32; 4]| v.map(|x| (1.0 + x / 100.0).ln());
    let (log_lo, log_hi) = (log(lo), log(hi));
    let names = s(&["0", "1", "2", "3"]);
    let blank = s(&["", "", "", ""]);
    let all = s(&["all pairs"; 4]);
    let zero = [0f32; 4];
    write_named_table(
        path,
        "row",
        &names,
        &[
            ("section".into(), Column::Str(&section)),
            ("ligand".into(), Column::Str(&ligand)),
            ("receptor".into(), Column::Str(&receptor)),
            ("warnings".into(), Column::Str(&blank)),
            ("effect_dr_se".into(), Column::F32(&zero)),
            ("coexpr_lfdr".into(), Column::F32(&zero)),
            ("exposure_threshold".into(), Column::F32(&zero)),
            ("n_receivers".into(), Column::F32(&zero)),
            ("n_competent".into(), Column::F32(&zero)),
            ("n_exposed".into(), Column::F32(&zero)),
            ("effect_dr".into(), Column::F32(&effect)),
            ("effect_dr_p".into(), Column::F32(&p)),
            ("effect_dr_lo".into(), Column::F32(&log_lo)),
            ("effect_dr_hi".into(), Column::F32(&log_hi)),
            ("effect_outcome".into(), Column::F32(&effect)),
            ("effect_outcome_se".into(), Column::F32(&zero)),
            ("effect_outcome_p".into(), Column::F32(&p)),
            ("effect_outcome_lo".into(), Column::F32(&log_lo)),
            ("effect_outcome_hi".into(), Column::F32(&log_hi)),
            ("tau_top".into(), Column::F32(&zero)),
            ("tau_top_weight".into(), Column::F32(&zero)),
            ("effect_dr_contrast".into(), Column::F32(&zero)),
            ("effect_dr_contrast_p".into(), Column::F32(&zero)),
            ("q_scope".into(), Column::Str(&all)),
        ],
    )
    .unwrap();
}

#[test]
fn the_lra_reply_counts_pairs_and_ranks_them_by_p() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("o.lra.parquet");
    write_effects(path.to_str().unwrap());
    let rows = read_pooled_effects(path.to_str().unwrap(), Estimator::default()).unwrap();
    assert_eq!(rows.len(), 3, "pooled rows only");
    let v = effects_summary(&rows, Estimator::default());
    assert_eq!(v["pairs"], 3);
    assert_eq!(
        v["estimate"], "effect_outcome",
        "the reply names what it reads"
    );
    assert_eq!(v["estimable"], 2);
    // The estimable pairs, smallest p first.
    let top = v["top"].as_array().unwrap();
    assert_eq!(top.len(), 2);
    assert_eq!(top[0]["ligand"], "LIGB1");
    assert_eq!(top[0]["receptor"], "RECE1");
    assert_eq!(top[0]["change"], "+35% (95% CI +20% to +51%)");
    assert_eq!(top[0]["p"], 3.21e-5);
    assert_eq!(top[1]["ligand"], "LIGE1");
}

fn run(effect: f64, alpha: f64, estimable: bool) -> SimRun {
    SimRun {
        scenario: Scenario {
            effect_pve: effect,
            ligand_field_pve: alpha,
            response_field_pve: alpha,
            ..Scenario::default()
        },
        estimable,
    }
}

/// The reply counts each scenario's runs and the share with an estimate,
/// and makes no call.
#[test]
fn the_simulate_reply_counts_each_scenarios_runs() {
    let runs = [
        run(0.0, 0.5, true),
        run(0.0, 0.5, false),
        run(0.3, 0.0, true),
        run(0.3, 0.0, true),
    ];
    let counts = output::scenario_counts(&runs, None);
    assert_eq!(counts.len(), 2);
    assert_eq!((counts[0].1, counts[0].2), (2, 0.5));
    assert_eq!((counts[1].1, counts[1].2), (2, 1.0));
}

#[test]
fn simulate_runs_read_back_as_written() {
    use crate::lr_activity::ligand_effect::simulate::{Competence, Composition};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("o.lra-simulate.parquet");
    let n = 2;
    let s = |x: &str| -> Vec<Box<str>> { vec![x.into(); n] };
    let (confounder, shape, composition) = (s("realgene"), s("quadratic"), s("off"));
    let competence = s("reread");
    let f = |x: f32| vec![x; n];
    let (code, planted) = (vec![1f32; n], s("R2"));
    let (no_code, not_planted) = (vec![f32::NAN; n], s(""));
    // The table, without the columns `without`, and with the effect planted
    // in region R2 when `in_region`.
    let write = |path: &std::path::Path, without: &[&str], in_region: bool| {
        let floats: Vec<(String, Vec<f32>)> = vec![
            ("effect_pve".into(), f(0.3)),
            ("ligand_field_pve".into(), f(0.3)),
            ("response_field_pve".into(), f(0.3)),
            ("confound_scale".into(), f(16.0)),
            ("dose_midpoint".into(), f(0.75)),
            ("receptor_effect_pve".into(), f(0.2)),
        ];
        let ints: Vec<(String, Vec<i32>)> = vec![
            ("heterogeneous".into(), vec![0, 0]),
            ("marker".into(), vec![1, 1]),
            ("rep".into(), vec![0, 1]),
            ("estimable".into(), vec![1, 0]),
            ("dose_response".into(), vec![1, 1]),
            ("dose_order".into(), vec![8, 8]),
        ];
        let names: Vec<Box<str>> = vec!["0".into(), "1".into()];
        let mut table: Vec<(Box<str>, Column)> = vec![
            ("confounder".into(), Column::Str(&confounder)),
            ("confound_shape".into(), Column::Str(&shape)),
            ("composition".into(), Column::Str(&composition)),
            ("competence".into(), Column::Str(&competence)),
        ];
        table.extend(
            floats
                .iter()
                .map(|(k, v)| (k.as_str().into(), Column::F32(v))),
        );
        table.extend(
            ints.iter()
                .map(|(k, v)| (k.as_str().into(), Column::I32(v))),
        );
        let (code, planted) = if in_region {
            (&code, &planted)
        } else {
            (&no_code, &not_planted)
        };
        table.push(("region".into(), Column::F32(code)));
        table.push(("planted_region".into(), Column::Str(planted)));
        table.retain(|(k, _)| !without.contains(&k.as_ref()));
        write_named_table(path.to_str().unwrap(), "row", &names, &table).unwrap();
    };
    let old = dir.path().join("old.lra-simulate.parquet");
    write(&path, &[], false);
    let runs = read_sim_runs(path.to_str().unwrap()).unwrap();
    assert_eq!(runs.len(), 2);
    let sc = runs[0].scenario;
    assert_eq!(sc.ligand_field_pve, 0.3, "the value as written, not f32's");
    assert!(sc.dose_response);
    assert_eq!((sc.dose_midpoint, sc.dose_order), (0.75, 8));
    assert!(sc.marker && !sc.heterogeneous);
    assert_eq!(runs[1].scenario.rep, 1);
    assert!(runs[0].estimable && !runs[1].estimable);
    // Both replicates are one scenario, worded as the run's summary words it.
    let s = output::scenario_counts(&runs, None);
    assert_eq!(s.len(), 1);
    assert_eq!(
        s[0].0,
        "effect PVE=0.3 field PVE ligand=0.3 response=0.3 realgene/quadratic@16 composition off \
         receptor PVE=0.2 competence reread dose marker"
    );
    assert_eq!((s[0].1, s[0].2), (2, 0.5));
    // A table from before the composition, receptor effect and competence
    // keys reads every run as kept, no receptor effect, competence pre.
    let later = ["composition", "receptor_effect_pve", "competence"];
    write(&old, &later, false);
    let runs = read_sim_runs(old.to_str().unwrap()).unwrap();
    let defaults = (Composition::Keep, 0.0, Competence::Pre);
    assert!(runs.iter().all(|r| {
        let s = &r.scenario;
        (s.composition, s.receptor_effect_pve, s.competence) == defaults
    }));

    // A table without a column it is read for is an error, not read with a
    // default in its place.
    for gone in ["estimable", "dose_order"] {
        write(&old, &[gone], false);
        assert!(read_sim_runs(old.to_str().unwrap()).is_err(), "{gone}");
    }

    // The read-back names the region the effect was planted in.
    write(&path, &[], true);
    let reply = simulate_reply(None, std::slice::from_ref(&path)).unwrap();
    let Content::Json(v) = &reply[0] else {
        panic!("a JSON reply")
    };
    let scenario = v["scenarios"][0]["scenario"].as_str().unwrap();
    assert!(scenario.ends_with("planted in region R2"), "{scenario}");
    assert!(v.get("command").is_none(), "read back unchecked: {v}");
}

/// A single-scenario call's settings reach `pinto lra simulate` one token
/// each, which it takes, and the sidecar marking the call complete is among
/// what it writes; without them, the grid's table alone.
#[test]
fn a_single_scenario_call_passes_its_settings() {
    let a: LraSimulateToolArgs = crate::mcp::parse(json!({
        "run": "r",
        "set": ["effect_pve=0.05", "confounder=bumps"],
        "pairs": 4,
        "null_pairs": 6,
        "pair_assignment": "random",
    }))
    .unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    let tail: Vec<&str> = argv[4..].iter().map(String::as_str).collect();
    assert_eq!(
        tail,
        [
            "--set=effect_pve=0.05",
            "--set=confounder=bumps",
            "--pairs=4",
            "--null-pairs=6",
            "--pair-assignment=random"
        ]
    );
    checked(&cli(), &argv).unwrap();
    assert_eq!(
        a.outputs("/p/out"),
        [
            PathBuf::from("/p/out.lra-simulate.parquet"),
            PathBuf::from("/p/out.lra-simulate.json")
        ]
    );
    let grid: LraSimulateToolArgs = crate::mcp::parse(json!({"run": "r"})).unwrap();
    assert_eq!(
        grid.outputs("/p/out"),
        [PathBuf::from("/p/out.lra-simulate.parquet")]
    );
    // `one` alone selects the mode at its defaults.
    let one: LraSimulateToolArgs = crate::mcp::parse(json!({"run": "r", "one": true})).unwrap();
    let argv = lra_simulate_argv(&one, Some("/p/r.pinto.json"), "/p/out");
    assert_eq!(argv.last().map(String::as_str), Some("--one"));
    checked(&cli(), &argv).unwrap();
    assert_eq!(one.outputs("/p/out").len(), 2);
    // A pair count alone selects it too, as on the command line.
    for alone in [
        json!({"run": "r", "pairs": 4}),
        json!({"run": "r", "null_pairs": 4}),
    ] {
        let a: LraSimulateToolArgs = crate::mcp::parse(alone.clone()).unwrap();
        assert_eq!(a.outputs("/p/out").len(), 2, "{alone}");
    }
    // A pair count of zero is refused as the command line refuses it.
    let zero: LraSimulateToolArgs = crate::mcp::parse(json!({"run": "r", "pairs": 0})).unwrap();
    assert!(checked(
        &cli(),
        &lra_simulate_argv(&zero, Some("/p/r.pinto.json"), "/p/out")
    )
    .is_err());
}

/// A finished single scenario is read back only for the call that made it
/// (its sidecar from before the composition key read as kept): another
/// point, pair count, seed, region or pair assignment under the same out is
/// refused,
/// and a grid call refuses a single scenario's table.
#[test]
fn a_finished_single_scenario_is_read_back_for_its_own_call_alone() {
    use crate::lr_activity::ligand_effect::simulate::ScenarioKeys;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("p1").to_string_lossy().into_owned();
    let call = |v: Value| -> LraSimulateToolArgs { crate::mcp::parse(v).unwrap() };
    let a = call(json!({"run": "r", "set": ["effect_pve=0.02"], "pairs": 4}));
    let grid = call(json!({"run": "r"}));
    grid.check_made(&out, Path::new("none.pinto.json")).unwrap();
    let sets = vec!["effect_pve=0.02".to_string()];
    let sidecar = json!({
        "scenario": ScenarioKeys::default().with_overrides(&sets).unwrap(),
        "asked": {"planted": 4, "null": 10},
        "seed": 42,
        "plant_region": null,
        "assignment": "interleaved-rank",
    });
    std::fs::write(output::lra_simulate_sidecar_path(&out), sidecar.to_string()).unwrap();
    a.check_made(&out, Path::new("none.pinto.json")).unwrap();
    // a sidecar recorded before the composition key is the kept one's
    let mut before = sidecar.clone();
    before["scenario"]
        .as_object_mut()
        .unwrap()
        .remove("composition");
    std::fs::write(output::lra_simulate_sidecar_path(&out), before.to_string()).unwrap();
    a.check_made(&out, Path::new("none.pinto.json")).unwrap();
    for other in [
        json!({"run": "r", "set": ["effect_pve=0.02", "composition=off"], "pairs": 4}),
        json!({"run": "r", "set": ["effect_pve=0.05"], "pairs": 4}),
        json!({"run": "r", "set": ["effect_pve=0.02"], "pairs": 5}),
        json!({"run": "r", "set": ["effect_pve=0.02"], "pairs": 4, "seed": 3}),
        json!({"run": "r", "set": ["effect_pve=0.02"], "pairs": 4, "plant_region": "R1"}),
        json!({"run": "r", "set": ["effect_pve=0.02"], "pairs": 4, "pair_assignment": "random"}),
    ] {
        let e = call(other.clone())
            .check_made(&out, Path::new("none.pinto.json"))
            .unwrap_err()
            .to_string();
        assert!(e.contains(NOT_WRITTEN_OVER), "{other}: {e}");
    }
    let e = grid
        .check_made(&out, Path::new("none.pinto.json"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("single scenario"), "{e}");
}

#[test]
fn run_lra_simulate_passes_shard_and_writes_its_shard_file() {
    let a: LraSimulateToolArgs = crate::mcp::parse(json!({
        "run": "r",
        "one": true,
        "shard": "2/8",
    }))
    .unwrap();
    let argv = lra_simulate_argv(&a, Some("/p/r.pinto.json"), "/p/out");
    assert_eq!(argv[argv.len() - 1], "--shard=2/8");
    checked(&cli(), &argv).unwrap();
    assert_eq!(
        a.outputs("/p/out"),
        [PathBuf::from("/p/out.lra-simulate.shard-2-of-8.cbor")]
    );
}

/// `min_receivers` reaches `pinto lra` with `link_community`, which it needs.
#[test]
fn run_lra_passes_min_receivers_with_a_link_community() {
    let a = lra_args(json!({"run": "r", "link_community": 2, "min_receivers": 50}));
    let argv = lra_argv(&a, LraMethod::ContactEffect, Some("r.pinto.json"), "o");
    assert!(argv.iter().any(|w| w == "--min-receivers=50"), "{argv:?}");
    checked(&cli(), &argv).unwrap();
}

#[test]
fn asked_curve_quantiles_are_compared_as_the_run_records_them() {
    // the run records its quantiles sorted and once each; a call that asks
    // for the same ones in another order, or one twice, asks for that run
    let a = lra_args(json!({"run": "r", "curve_quantiles": [0.75, 0.25, 0.25]}));
    assert_eq!(a.asked_options().curve_quantiles, vec![0.25, 0.75]);
    let mut shuffled = crate::lr_activity::ligand_effect::CURVE_QUANTILES.to_vec();
    shuffled.reverse();
    let b = lra_args(json!({"run": "r", "curve_quantiles": shuffled}));
    assert_eq!(
        b.asked_options().curve_quantiles,
        LraOptions::default().curve_quantiles
    );
}

/// A finished power check is read back only for a call asking the field
/// methods that made it: another form read or another SpatialDM choice is
/// refused, naming it, a grid's as the manifest records it and a single
/// scenario's as its sidecar does. A manifest recording another table's
/// check says nothing of this one.
#[test]
fn a_finished_power_check_answers_only_its_field_methods() {
    use crate::lr_activity::ligand_effect::simulate::ScenarioKeys;
    use crate::util::metadata::FieldMethodsRecord;
    // made reading the default form, SpatialDM at its defaults for cells
    let record = FieldMethodsRecord {
        spatialdm_single_cell: true,
        ..FieldMethodsRecord::default()
    };
    let call = |base: Value, extra: &Value| -> LraSimulateToolArgs {
        let mut v = base;
        (v.as_object_mut().unwrap()).extend(extra.as_object().unwrap().clone());
        crate::mcp::parse(v).unwrap()
    };
    let otherwise = [
        (
            json!({"field_methods_read": ["receptor"]}),
            "field_methods_read",
        ),
        (
            json!({"field_methods_read": ["receptor", "response"]}),
            "field_methods_read",
        ),
        (json!({"spatialdm_l": 30.0}), "spatialdm_l"),
        (json!({"spatialdm_spots": true}), "spatialdm_spots"),
    ];
    let refused = |a: LraSimulateToolArgs, out: &str, manifest: &Path, named: &str| {
        let e = a.check_made(out, manifest).unwrap_err().to_string();
        assert!(
            e.contains(NOT_WRITTEN_OVER) && e.contains(named),
            "{named}: {e}"
        );
    };
    // the grid, by its manifest
    let dir = tempfile::tempdir().unwrap();
    let out = shown_path(&dir.path().join("o"));
    let manifest = dir.path().join("r.pinto.json");
    let grid = json!({"run": "r"});
    let mut m = PintoMetadata::default();
    m.outputs.lra.simulate = Some(crate::lr_activity::recorded(Path::new(&lra_simulate_path(
        &out,
    ))));
    m.outputs.lra.simulate_field_methods = Some(record.clone());
    m.write(&manifest).unwrap();
    call(grid.clone(), &json!({}))
        .check_made(&out, &manifest)
        .unwrap();
    let defaults = json!({"field_methods_read": ["response"], "spatialdm_spots": false});
    call(grid.clone(), &defaults)
        .check_made(&out, &manifest)
        .unwrap();
    for (extra, named) in &otherwise {
        refused(call(grid.clone(), extra), &out, &manifest, named);
    }
    let elsewhere = shown_path(&dir.path().join("elsewhere"));
    call(grid.clone(), &otherwise[0].0)
        .check_made(&elsewhere, &manifest)
        .unwrap();
    // a single scenario, by its sidecar
    let one = json!({"run": "r", "pairs": 4});
    let sidecar = json!({
        "scenario": ScenarioKeys::default(),
        "asked": {"planted": 4, "null": 10},
        "seed": 42,
        "plant_region": null,
        "assignment": "interleaved-rank",
        "options": {"field_methods": record},
    });
    std::fs::write(output::lra_simulate_sidecar_path(&out), sidecar.to_string()).unwrap();
    let none = dir.path().join("none.pinto.json");
    call(one.clone(), &json!({}))
        .check_made(&out, &none)
        .unwrap();
    for (extra, named) in &otherwise {
        refused(call(one.clone(), extra), &out, &none, named);
    }
}
