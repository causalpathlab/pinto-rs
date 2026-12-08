//! `--plot` and its settings: a setting given without its plot is refused
//! by name, a still's flags draw the same plot again, and the help states
//! the defaults the plots use.

use super::view_args;
use crate::view::pair_plot::{DoseSettings, PairPlot, Plot, PropensitySettings, PROPENSITY_GROUPS};

/// The pair's plot `rest` asks for.
fn plot_of(rest: &[&str]) -> anyhow::Result<PairPlot> {
    match Plot::from_args(&view_args("run", rest))? {
        Plot::Pair(p) => Ok(p),
        Plot::Estimates(_) => anyhow::bail!("--plot estimates: not a pair's plot"),
    }
}

#[test]
fn a_setting_without_its_plot_is_refused_by_name() {
    let refused = |rest: &[&str], said: &str| {
        let e = plot_of(rest).expect_err("refused").to_string();
        assert!(e.contains(said), "{rest:?}: {e}");
    };
    refused(
        &["--plot", "propensity", "--dose-bins", "5"],
        "--dose-bins go with --plot dose",
    );
    refused(
        &["--propensity-groups", "3"],
        "--propensity-groups go with --plot propensity",
    );
    refused(
        &["--plot", "dose", "--propensity-tsv", "t.tsv"],
        "--propensity-tsv go with --plot propensity",
    );
    refused(
        &["--dose-hide-density"],
        "--dose-hide-density go with --plot dose",
    );
    refused(
        &["--plot", "curve", "--bandwidth", "0.2"],
        "--plot propensity or dose",
    );
    refused(&["--curve", "--plot", "dose"], "--curve is --plot curve");
}

#[test]
fn curve_is_plot_curve_and_no_plot_is_the_map() {
    assert_eq!(plot_of(&["--curve"]).unwrap(), PairPlot::Curve);
    assert_eq!(
        plot_of(&["--curve", "--plot", "curve"]).unwrap(),
        PairPlot::Curve
    );
    assert_eq!(plot_of(&[]).unwrap(), PairPlot::Map);
    assert_eq!(
        plot_of(&["--plot", "propensity"]).unwrap(),
        PairPlot::Propensity(PropensitySettings::default())
    );
    assert_eq!(
        plot_of(&["--plot", "dose"]).unwrap(),
        PairPlot::Dose(DoseSettings::default())
    );
}

#[test]
fn a_plots_flags_draw_the_same_plot_again() {
    use crate::view::args::{DoseScaleShown, PropensityCurvesShown};
    let plots = [
        PairPlot::Map,
        PairPlot::Curve,
        PairPlot::Propensity(PropensitySettings::default()),
        PairPlot::Propensity(PropensitySettings {
            groups: 4,
            cutoffs: Some(vec![0.25, 0.5, 0.75]),
            curves: PropensityCurvesShown::Observed,
            receiver_type: Some("CT1".into()),
            bandwidth: Some(0.3),
            tsv: Some("p.tsv".into()),
        }),
        PairPlot::Dose(DoseSettings::default()),
        PairPlot::Dose(DoseSettings {
            scale: DoseScaleShown::Raw,
            bins: 0,
            min_dosed: 50,
            communities: Some("1,3".into()),
            unadjusted: false,
            density: false,
            zero: true,
            y_scale: crate::view::args::DoseYScale::Log1p,
            bandwidth: Some(0.2),
            tsv: Some("d.tsv".into()),
        }),
    ];
    for plot in plots {
        let argv: Vec<String> = plot
            .flags()
            .into_iter()
            .flat_map(|(flag, value)| std::iter::once(flag.to_string()).chain(value))
            .collect();
        let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(plot_of(&argv).unwrap(), plot, "{argv:?}");
    }
}

#[test]
fn the_help_states_the_defaults_the_plots_use() {
    use crate::lr_activity::ligand_effect::dose_response::{DOSE_BINS, MIN_DOSED};
    use crate::util::cli::value_name;
    use crate::view::args::{DoseScaleShown, DoseYScale};
    use clap::CommandFactory;
    #[derive(clap::Parser)]
    struct Args {
        #[command(flatten)]
        view: crate::view::ViewArgs,
    }
    let cmd = Args::command();
    let help = |long: &str| {
        cmd.get_arguments()
            .find(|a| a.get_long() == Some(long))
            .and_then(|a| a.get_help())
            .map(ToString::to_string)
            .unwrap_or_default()
    };
    for (long, default) in [
        ("propensity-groups", PROPENSITY_GROUPS.to_string()),
        ("dose-bins", DOSE_BINS.to_string()),
        ("dose-min-dosed", MIN_DOSED.to_string()),
        ("dose-scale", value_name(&DoseScaleShown::default())),
        ("dose-y-scale", value_name(&DoseYScale::default())),
    ] {
        let h = help(long);
        assert!(
            h.contains(&format!("[default: {default}]")),
            "--{long}: {h}"
        );
    }
}

#[test]
fn the_export_refuses_a_setting_without_its_plot_as_the_command_line_does() {
    use crate::view::mcp::export_plot;
    use serde_json::json;
    let refused = |args: serde_json::Value, said: &str| {
        let e = export_plot(args.clone()).expect_err("refused").to_string();
        assert!(e.contains(said), "{args}: {e}");
    };
    refused(
        json!({"png": "f.png", "plot": "propensity", "dose_bins": 5}),
        "--dose-bins go with --plot dose",
    );
    refused(
        json!({"png": "f.png", "propensity_groups": 3}),
        "--propensity-groups go with --plot propensity",
    );
    refused(
        json!({"png": "f.png", "plot": "propensity", "dose_density": false}),
        "--dose-hide-density go with --plot dose",
    );
    refused(
        json!({"png": "f.png", "curve": true, "plot": "dose"}),
        "--curve is --plot curve",
    );
    refused(json!({"png": "f.png", "plot": "violin"}), "violin");
    refused(
        json!({"png": "f.png", "figure_size": "3x3cm", "title": ""}),
        "--figure-size, --title go with --plot curve, propensity, dose or estimates",
    );
    refused(
        json!({"png": "f.png", "plot": "dose", "figure_size": "3cm"}),
        "give WxH with a unit",
    );
    refused(
        json!({"png": "f.png", "plot": "dose", "font_size": 0.5}),
        "a text size in points",
    );
    // the same fields read as the plot the command line draws
    let read = export_plot(json!({
        "png": "f.png",
        "plot": "dose",
        "dose_scale": "sqrt",
        "dose_bins": 0,
        "dose_unadjusted": false,
        "dose_zero": true,
        "dose_y_scale": "sqrt",
        "dose_communities": "all",
    }))
    .unwrap();
    let PairPlot::Dose(d) = read else {
        panic!("{read:?}")
    };
    assert_eq!(d.bins, 0);
    assert!(!d.unadjusted && d.density && d.zero);
    assert_eq!(d.y_scale, crate::view::args::DoseYScale::Sqrt);
    assert_eq!(d.communities.as_deref(), Some("all"));
}

#[test]
fn plot_names_are_read_in_any_case() {
    use crate::view::args::{DoseScaleShown, PropensityCurvesShown};
    let PairPlot::Dose(d) = plot_of(&["--plot", "Dose", "--dose-scale", "Log"]).unwrap() else {
        panic!("not the dose plot")
    };
    assert_eq!(d.scale, DoseScaleShown::Log);
    let PairPlot::Propensity(p) =
        plot_of(&["--plot", "PROPENSITY", "--propensity-curves", "AIPW"]).unwrap()
    else {
        panic!("not the propensity plot")
    };
    assert_eq!(p.curves, PropensityCurvesShown::Aipw);
}

#[test]
fn hiding_a_dose_layer_either_way_goes_with_the_dose_plot() {
    // given at all, even to keep the layer, it is the dose plot's setting
    let e = plot_of(&["--plot", "propensity", "--dose-hide-unadjusted=false"])
        .expect_err("refused")
        .to_string();
    assert!(
        e.contains("--dose-hide-unadjusted go with --plot dose"),
        "{e}"
    );
    let shown = |rest: &[&str]| match plot_of(rest).unwrap() {
        PairPlot::Dose(d) => (d.unadjusted, d.density),
        other => panic!("{other:?}"),
    };
    let zero = |rest: &[&str]| match plot_of(rest).unwrap() {
        PairPlot::Dose(d) => d.zero,
        other => panic!("{other:?}"),
    };
    // the point at 0 is drawn only when asked for
    assert!(!zero(&["--plot", "dose"]));
    assert!(zero(&["--plot", "dose", "--dose-show-zero"]));
    assert!(!zero(&["--plot", "dose", "--dose-show-zero=false"]));
    assert!(plot_of(&["--plot", "curve", "--dose-show-zero"]).is_err());
    assert_eq!(shown(&["--plot", "dose"]), (true, true));
    assert_eq!(
        shown(&["--plot", "dose", "--dose-hide-unadjusted"]),
        (false, true)
    );
    assert_eq!(
        shown(&["--plot", "dose", "--dose-hide-density=false"]),
        (true, true)
    );
    assert_eq!(
        shown(&["--plot", "dose", "--dose-hide-density=true"]),
        (true, false)
    );
}

#[test]
fn the_export_refuses_a_dose_layer_setting_without_the_dose_plot_either_way() {
    use crate::view::mcp::export_plot;
    use serde_json::json;
    for keep in [true, false] {
        let e = export_plot(json!({"png": "f.png", "plot": "propensity", "dose_unadjusted": keep}))
            .expect_err("refused")
            .to_string();
        assert!(
            e.contains("--dose-hide-unadjusted go with --plot dose"),
            "{keep}: {e}"
        );
    }
}

#[test]
fn the_export_refuses_no_cutoffs_plainly() {
    use crate::view::mcp::export_plot;
    use serde_json::json;
    let e = export_plot(json!({"png": "f.png", "plot": "propensity", "propensity_cutoffs": []}))
        .expect_err("refused")
        .to_string();
    assert!(e.contains("propensity_cutoffs: give at least one"), "{e}");
}

#[test]
fn the_export_passes_values_that_start_with_a_dash_as_values() {
    use crate::view::mcp::export_plot;
    use serde_json::json;
    // a negative bandwidth is refused as a bandwidth, not read as a flag
    let e = export_plot(json!({"png": "f.png", "plot": "dose", "bandwidth": -0.1}))
        .expect_err("refused")
        .to_string();
    assert!(!e.contains("unexpected argument"), "{e}");
    assert!(e.contains("bandwidth") && e.contains("-0.1"), "{e}");
    // a cell type named with a leading dash is a cell type
    let read = export_plot(json!({
        "png": "f.png",
        "plot": "propensity",
        "propensity_receiver_type": "-CT1",
    }))
    .unwrap();
    let PairPlot::Propensity(p) = read else {
        panic!("{read:?}")
    };
    assert_eq!(p.receiver_type.as_deref(), Some("-CT1"));
}

#[test]
fn the_bandwidth_is_a_positive_number() {
    use clap::Parser;
    #[derive(Parser)]
    struct Args {
        #[command(flatten)]
        view: crate::view::ViewArgs,
    }
    for bad in ["0", "-0.2", "nan", "inf"] {
        let parsed = Args::try_parse_from(["view", "run", "--plot", "dose", "--bandwidth", bad]);
        assert!(parsed.is_err(), "--bandwidth {bad} accepted");
    }
    assert!(Args::try_parse_from(["view", "run", "--plot", "dose", "--bandwidth", "0.3"]).is_ok());
}

#[test]
fn the_export_writes_its_tables_only_as_new_tsv_files() {
    use crate::view::mcp::export_outputs_checked;
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    for (field, plot) in [("dose_tsv", "dose"), ("propensity_tsv", "propensity")] {
        // not a .tsv
        let e = export_outputs_checked(
            json!({"png": path("f.png"), "plot": plot, field: path("run.sh")}),
        )
        .expect_err("refused")
        .to_string();
        assert!(e.contains(".tsv"), "{field}: {e}");
        // a file that is there, unless overwrite
        let there = path(&format!("{field}.tsv"));
        std::fs::write(&there, "x").unwrap();
        let e = export_outputs_checked(json!({"png": path("f.png"), "plot": plot, field: there}))
            .expect_err("refused")
            .to_string();
        assert!(e.contains("exists"), "{field}: {e}");
        export_outputs_checked(
            json!({"png": path("f.png"), "plot": plot, field: there, "overwrite": true}),
        )
        .unwrap();
        // without its plot it is a stray setting, refused as such before its
        // path is looked at
        let e = export_outputs_checked(json!({"png": path("f.png"), field: there}))
            .expect_err("refused")
            .to_string();
        assert!(e.contains(&format!("--plot {plot}")), "{field}: {e}");
    }
}

#[test]
fn a_plot_on_screen_is_refused_and_says_to_draw_a_still() {
    let check = |rest: &[&str]| Plot::check_for_screen(&view_args("run", rest));
    let e = check(&["--plot", "dose", "--dose-tsv", "d.tsv"])
        .expect_err("refused")
        .to_string();
    assert!(e.contains("--png or --pdf"), "{e}");
    let e = check(&["--dose-bins", "5"])
        .expect_err("refused")
        .to_string();
    assert!(e.contains("--dose-bins go with --plot dose"), "{e}");
    check(&[]).unwrap();
}

/// A plot's page, text and title go into the command that draws it again,
/// and are read back as asked.
#[test]
fn a_still_says_its_figure_and_the_command_line_reads_it_back() {
    use crate::lr_activity::ligand_effect::output::Estimator;
    use crate::view::sheet::{Backdrop, Figure};
    use crate::view::still::StillPair;
    let figure = Figure {
        size_pt: Some((86., 86.)),
        font_pt: Some(5.5),
        title: Some(String::new()),
        background: Some(Backdrop::None),
    };
    let pair = StillPair {
        name: "L1:R1".into(),
        show: Default::default(),
        table: None,
        plot: PairPlot::Dose(Default::default()),
        cell_types: None,
        type_pair: None,
        // the list's default, asked for: said, so a dose plot draws it
        estimator: Some(Estimator::Outcome),
        outcomes: None,
        figure: figure.clone(),
        colours: "sender=#7b3294,nolink=#d9d9d9".parse().unwrap(),
    };
    let flags: Vec<String> = pair
        .flags()
        .into_iter()
        .flat_map(|(f, v)| std::iter::once(f.to_string()).chain(v))
        .collect();
    let at = |f: &str| {
        flags
            .iter()
            .position(|x| x == f)
            .map(|k| flags[k + 1].as_str())
    };
    assert_eq!(at("--figure-size"), Some("86x86pt"));
    assert_eq!(at("--font-size"), Some("5.5"));
    assert_eq!(at("--title"), Some(""));
    assert_eq!(at("--plot-background"), Some("none"));
    assert_eq!(at("--lra-estimate"), Some("outcome"));
    #[derive(clap::Parser)]
    struct Args {
        #[command(flatten)]
        view: crate::view::ViewArgs,
    }
    use clap::Parser;
    let argv = ["view", "run"].into_iter().map(String::from).chain(flags);
    let args = Args::try_parse_from(argv).unwrap();
    assert_eq!(args.view.figure(), figure);
    assert_eq!(args.view.pair_colours, Some(pair.colours));
    assert_eq!(args.view.lra_estimate, pair.estimator);
}

/// `--lra-estimate` not given is no estimate asked, so the dose plot draws
/// its doubly robust curve and the other views their default; given, it
/// is read as asked.
#[test]
fn the_estimate_is_asked_for_or_left_to_each_plot() {
    use crate::lr_activity::ligand_effect::output::Estimator;
    use clap::Parser;
    #[derive(clap::Parser)]
    struct Args {
        #[command(flatten)]
        view: crate::view::ViewArgs,
    }
    let read = |extra: &[&str]| {
        let argv = ["view", "run", "--pair", "L1:R1", "--plot", "dose"];
        Args::try_parse_from(argv.iter().chain(extra))
            .unwrap()
            .view
            .lra_estimate
    };
    assert_eq!(read(&[]), None);
    assert_eq!(read(&["--lra-estimate", "ipw"]), Some(Estimator::Ipw));
    assert_eq!(
        read(&["--lra-estimate", "outcome"]),
        Some(Estimator::Outcome)
    );
}

/// The TUI's and the MCP's dose plot draw what its command draws: the
/// list's estimate when the reader chose one, doubly robust at the
/// default, which the command leaves out.
#[test]
fn the_dose_plot_draws_the_estimate_its_command_names() {
    use crate::lr_activity::ligand_effect::output::Estimator;
    use crate::view::lra::chart_fits::{dose_estimate, list_asked};
    let drawn = |list| dose_estimate(list_asked(list));
    assert_eq!(Estimator::default(), Estimator::Outcome);
    assert_eq!(drawn(Estimator::Outcome), Estimator::Dr);
    assert_eq!(drawn(Estimator::Dr), Estimator::Dr);
    assert_eq!(drawn(Estimator::Ipw), Estimator::Ipw);
}
