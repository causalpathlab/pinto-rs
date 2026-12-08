//! What a still draws in place of the map (`--plot`): a plot of an lra
//! pair, or the estimates over every pair; and each plot's settings: read
//! from the command line in one place ([`Plot::from_args`]), which refuses
//! a setting given without its plot, and written back as flags in one
//! place (`flags`), so a still's command draws the same plot again.

use super::args::{DoseScaleShown, EstimatesAxes, PairPlotShown, PropensityCurvesShown, ViewArgs};
use super::estimates::{ClassInks, EstimateColumn, LABEL_TOP_X};
use super::value_name;
use crate::lr_activity::ligand_effect::dose_response::DoseOpts;

/// Dose groups the response by propensity draws by default: exposed or
/// not.
pub const PROPENSITY_GROUPS: u8 = 2;

/// An lra pair's plot, or the pair on the map.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum PairPlot {
    /// The pair on the map.
    #[default]
    Map,
    /// Its threshold-response curve.
    Curve,
    /// Each dose group's response against the propensity of exposure.
    Propensity(PropensitySettings),
    /// Its response by dose, doubly robust unless another estimate is asked.
    Dose(DoseSettings),
}

/// What `--plot` asks for: a plot of an lra pair (or the pair on the map),
/// or two estimates against each other over every pair, a panel per table.
#[derive(Clone, Debug, PartialEq)]
pub enum Plot {
    Pair(PairPlot),
    Estimates(EstimatesSettings),
}

/// `--plot estimates`' settings.
#[derive(Clone, Debug, PartialEq)]
pub struct EstimatesSettings {
    /// The tables, a panel each, in order; the run's when `None`.
    pub tables: Option<Vec<String>>,
    pub x: EstimateColumn,
    pub y: EstimateColumn,
    /// Columns and rows; as square as fits when `None`.
    pub panels: Option<(usize, usize)>,
    pub axes: EstimatesAxes,
    pub diagonal: bool,
    pub colours: ClassInks,
    pub label_top_x: usize,
    /// Where its points are written as a table, when asked.
    pub tsv: Option<String>,
}

impl Default for EstimatesSettings {
    fn default() -> Self {
        Self {
            tables: None,
            x: EstimateColumn::MarginalCor,
            y: EstimateColumn::EffectOutcome,
            panels: None,
            axes: EstimatesAxes::default(),
            diagonal: false,
            colours: ClassInks::default(),
            label_top_x: LABEL_TOP_X,
            tsv: None,
        }
    }
}

impl EstimatesSettings {
    /// `--plot estimates`' settings in `args`, refused with a pair's flags,
    /// a diagonal across two scales, or an empty table path.
    fn from_args(args: &ViewArgs) -> anyhow::Result<Self> {
        let pair_flags = given(&[
            ("--pair", args.pair.is_some()),
            ("--pair-outcomes", args.pair_outcomes.is_some()),
            ("--pair-colours", args.pair_colours.is_some()),
            ("--lra-table", args.lra_table.is_some()),
            ("--lra-estimate", args.lra_estimate.is_some()),
            ("--lra-cell-types", args.lra_cell_types.is_some()),
            ("--type-heatmap", args.type_heatmap),
            ("--type-pair", args.type_pair.is_some()),
        ]);
        anyhow::ensure!(
            pair_flags.is_empty(),
            "--plot estimates draws every pair of its tables (--estimates-tables, its \
             estimates by --estimates-x and --estimates-y): drop {}",
            pair_flags.join(", ")
        );
        let plain = EstimatesSettings::default();
        let e = EstimatesSettings {
            tables: args.estimates_tables.clone(),
            x: args.estimates_x.unwrap_or(plain.x),
            y: args.estimates_y.unwrap_or(plain.y),
            panels: args.estimates_panels,
            axes: args.estimates_axes.unwrap_or(plain.axes),
            diagonal: args.estimates_diagonal.unwrap_or(plain.diagonal),
            colours: args.estimates_colours.unwrap_or(plain.colours),
            label_top_x: args.estimates_label_top_x.unwrap_or(plain.label_top_x),
            tsv: args.estimates_tsv.clone(),
        };
        anyhow::ensure!(
            !e.diagonal || e.x.shares_scale(e.y),
            "--estimates-diagonal: {} and {} are not on one scale",
            e.x.column(),
            e.y.column()
        );
        anyhow::ensure!(
            e.tables
                .as_ref()
                .is_none_or(|t| t.iter().all(|t| !t.trim().is_empty())),
            "--estimates-tables: a path each, comma-separated"
        );
        Ok(e)
    }

    /// The flags that draw this plot again, each setting only where it is
    /// not its default.
    pub fn flags(&self) -> Vec<(&'static str, Option<String>)> {
        let mut out: Vec<(&'static str, Option<String>)> = Vec::new();
        let plain = EstimatesSettings::default();
        out.push(("--plot", Some("estimates".into())));
        if let Some(t) = &self.tables {
            out.push(("--estimates-tables", Some(t.join(","))));
        }
        if self.x != plain.x {
            out.push(("--estimates-x", Some(value_name(&self.x))));
        }
        if self.y != plain.y {
            out.push(("--estimates-y", Some(value_name(&self.y))));
        }
        if let Some((c, r)) = self.panels {
            out.push(("--estimates-panels", Some(format!("{c}x{r}"))));
        }
        if self.axes != plain.axes {
            out.push(("--estimates-axes", Some(value_name(&self.axes))));
        }
        if self.diagonal {
            out.push(("--estimates-diagonal", None));
        }
        if self.colours != plain.colours {
            out.push(("--estimates-colours", Some(self.colours.to_string())));
        }
        if self.label_top_x != plain.label_top_x {
            out.push((
                "--estimates-label-top-x",
                Some(self.label_top_x.to_string()),
            ));
        }
        if let Some(t) = &self.tsv {
            out.push(("--estimates-tsv", Some(t.clone())));
        }
        out
    }
}

/// `--plot propensity`'s settings.
#[derive(Clone, Debug, PartialEq)]
pub struct PropensitySettings {
    pub groups: u8,
    /// The exposure cutoffs, as quantiles of the positive exposures; the
    /// table's curve thresholds when `None`.
    pub cutoffs: Option<Vec<f64>>,
    pub curves: PropensityCurvesShown,
    /// Only receivers of this cell type, when given.
    pub receiver_type: Option<String>,
    /// The smoother's bandwidth; cross-validated when `None`.
    pub bandwidth: Option<f64>,
    /// Where its curves are written as a table, when asked.
    pub tsv: Option<String>,
}

impl Default for PropensitySettings {
    fn default() -> Self {
        Self {
            groups: PROPENSITY_GROUPS,
            cutoffs: None,
            curves: PropensityCurvesShown::default(),
            receiver_type: None,
            bandwidth: None,
            tsv: None,
        }
    }
}

/// `--plot dose`'s settings.
#[derive(Clone, Debug, PartialEq)]
pub struct DoseSettings {
    pub scale: DoseScaleShown,
    /// Dose bins drawn as points; none at 0.
    pub bins: usize,
    /// The fewest dosed receivers a panel's curve is drawn for.
    pub min_dosed: usize,
    /// `all`, or the link communities given a panel each, when asked.
    pub communities: Option<String>,
    pub unadjusted: bool,
    /// The marginal dose density, ticks at the dosed receivers' doses.
    pub density: bool,
    /// The mean with no dose as its own point at dose 0.
    pub zero: bool,
    /// How the response axis is drawn.
    pub y_scale: crate::view::args::DoseYScale,
    /// The smoother's bandwidth; cross-validated when `None`.
    pub bandwidth: Option<f64>,
    /// Where its curves, points and bins are written as a table, when asked.
    pub tsv: Option<String>,
}

impl Default for DoseSettings {
    fn default() -> Self {
        let opts = DoseOpts::default();
        let show = super::dose_plot::DoseShow::default();
        Self {
            scale: DoseScaleShown::default(),
            bins: opts.bins,
            min_dosed: opts.min_dosed,
            communities: None,
            unadjusted: show.unadjusted,
            density: show.marginal_density,
            zero: show.zero,
            y_scale: show.y_scale,
            bandwidth: None,
            tsv: None,
        }
    }
}

impl Plot {
    /// The plot `args` ask for, from `--plot` (or `--curve`, which is
    /// `--plot curve`) and its settings; refused when a setting is given
    /// without its plot, or `--curve` and `--plot` disagree.
    pub fn from_args(args: &ViewArgs) -> anyhow::Result<Self> {
        let shown = match (args.curve, args.plot) {
            (true, None | Some(PairPlotShown::Curve)) => Some(PairPlotShown::Curve),
            (true, Some(other)) => anyhow::bail!(
                "--curve is --plot curve: not with --plot {}",
                value_name(&other)
            ),
            (false, plot) => plot,
        };
        let propensity_given = given(&[
            ("--propensity-groups", args.propensity_groups.is_some()),
            ("--propensity-cutoffs", args.propensity_cutoffs.is_some()),
            ("--propensity-curves", args.propensity_curves.is_some()),
            (
                "--propensity-receiver-type",
                args.propensity_receiver_type.is_some(),
            ),
            ("--propensity-tsv", args.propensity_tsv.is_some()),
        ]);
        let dose_given = given(&[
            ("--dose-scale", args.dose_scale.is_some()),
            ("--dose-bins", args.dose_bins.is_some()),
            ("--dose-min-dosed", args.dose_min_dosed.is_some()),
            ("--dose-communities", args.dose_communities.is_some()),
            (
                "--dose-hide-unadjusted",
                args.dose_hide_unadjusted.is_some(),
            ),
            ("--dose-hide-density", args.dose_hide_density.is_some()),
            ("--dose-show-zero", args.dose_show_zero.is_some()),
            ("--dose-y-scale", args.dose_y_scale.is_some()),
            ("--dose-tsv", args.dose_tsv.is_some()),
        ]);
        let estimates_given = given(&[
            ("--estimates-tables", args.estimates_tables.is_some()),
            ("--estimates-x", args.estimates_x.is_some()),
            ("--estimates-y", args.estimates_y.is_some()),
            ("--estimates-panels", args.estimates_panels.is_some()),
            ("--estimates-axes", args.estimates_axes.is_some()),
            ("--estimates-diagonal", args.estimates_diagonal.is_some()),
            ("--estimates-colours", args.estimates_colours.is_some()),
            (
                "--estimates-label-top-x",
                args.estimates_label_top_x.is_some(),
            ),
            ("--estimates-tsv", args.estimates_tsv.is_some()),
        ]);
        let refuse = |flags: &[&str], plot: &str| {
            anyhow::bail!("{} go with --plot {plot}", flags.join(", "))
        };
        if shown != Some(PairPlotShown::Propensity) && !propensity_given.is_empty() {
            return refuse(&propensity_given, "propensity");
        }
        if shown != Some(PairPlotShown::Dose) && !dose_given.is_empty() {
            return refuse(&dose_given, "dose");
        }
        if shown != Some(PairPlotShown::Estimates) && !estimates_given.is_empty() {
            return refuse(&estimates_given, "estimates");
        }
        let smoothed = matches!(shown, Some(PairPlotShown::Propensity | PairPlotShown::Dose));
        if args.bandwidth.is_some() && !smoothed {
            return refuse(&["--bandwidth"], "propensity or dose");
        }
        let figure_given = given(&[
            ("--figure-size", args.figure_size.is_some()),
            ("--font-size", args.font_size.is_some()),
            ("--title", args.title.is_some()),
            ("--plot-background", args.plot_background.is_some()),
        ]);
        if shown.is_none() && !figure_given.is_empty() {
            return refuse(&figure_given, "curve, propensity, dose or estimates");
        }
        Ok(Self::Pair(match shown {
            None => PairPlot::Map,
            Some(PairPlotShown::Curve) => PairPlot::Curve,
            Some(PairPlotShown::Propensity) => {
                let plain = PropensitySettings::default();
                PairPlot::Propensity(PropensitySettings {
                    groups: args.propensity_groups.unwrap_or(plain.groups),
                    cutoffs: args.propensity_cutoffs.clone(),
                    curves: args.propensity_curves.unwrap_or(plain.curves),
                    receiver_type: args.propensity_receiver_type.clone(),
                    bandwidth: args.bandwidth,
                    tsv: args.propensity_tsv.clone(),
                })
            }
            Some(PairPlotShown::Dose) => {
                let plain = DoseSettings::default();
                PairPlot::Dose(DoseSettings {
                    scale: args.dose_scale.unwrap_or(plain.scale),
                    bins: args.dose_bins.unwrap_or(plain.bins),
                    min_dosed: args.dose_min_dosed.unwrap_or(plain.min_dosed),
                    communities: args.dose_communities.clone(),
                    unadjusted: args.dose_hide_unadjusted != Some(true),
                    density: args.dose_hide_density != Some(true),
                    zero: args.dose_show_zero.unwrap_or(plain.zero),
                    y_scale: args.dose_y_scale.unwrap_or(plain.y_scale),
                    bandwidth: args.bandwidth,
                    tsv: args.dose_tsv.clone(),
                })
            }
            Some(PairPlotShown::Estimates) => {
                return EstimatesSettings::from_args(args).map(Self::Estimates);
            }
        }))
    }

    /// The plot the command-line `flags` ask for, parsed as `pinto view`
    /// parses them and checked by [`Plot::from_args`]: what the MCP
    /// export asks for is refused exactly as the command line would be.
    pub fn parse(flags: &[String]) -> anyhow::Result<Self> {
        use clap::Parser;
        #[derive(Parser)]
        struct Args {
            #[command(flatten)]
            view: ViewArgs,
        }
        let argv = ["view", "run"].into_iter().map(String::from);
        let args = Args::try_parse_from(argv.chain(flags.iter().cloned()))
            .map_err(|e| anyhow::anyhow!("{}", e.render().to_string().trim()))?;
        Self::from_args(&args.view)
    }

    /// Refuse `args` for the viewer on screen: a setting without its plot,
    /// as a still refuses it, and any plot, which is drawn as a still
    /// (the viewer draws its own under the map).
    pub fn check_for_screen(args: &ViewArgs) -> anyhow::Result<()> {
        let plot = match Self::from_args(args)? {
            Self::Estimates(_) => {
                anyhow::bail!("--plot estimates draws a still: give --png or --pdf")
            }
            Self::Pair(p) => p,
        };
        anyhow::ensure!(
            !plot.replaces_map(),
            "--plot draws the pair as a still: give --png or --pdf (on screen, c steps \
             the plots under the map)"
        );
        Ok(())
    }
}

impl PairPlot {
    /// Whether the plot is drawn in place of the map.
    pub fn replaces_map(&self) -> bool {
        !matches!(self, Self::Map)
    }

    /// The table of numbers the plot writes beside its figure, when asked.
    pub fn tsv(&self) -> Option<&str> {
        match self {
            Self::Propensity(p) => p.tsv.as_deref(),
            Self::Dose(d) => d.tsv.as_deref(),
            Self::Map | Self::Curve => None,
        }
    }

    /// The flags that draw this plot again, each setting only where it is
    /// not its default.
    pub fn flags(&self) -> Vec<(&'static str, Option<String>)> {
        let mut out: Vec<(&'static str, Option<String>)> = Vec::new();
        match self {
            Self::Map => {}
            Self::Curve => out.push(("--plot", Some("curve".into()))),
            Self::Propensity(p) => {
                let plain = PropensitySettings::default();
                out.push(("--plot", Some("propensity".into())));
                if p.groups != plain.groups {
                    out.push(("--propensity-groups", Some(p.groups.to_string())));
                }
                if let Some(qs) = &p.cutoffs {
                    let qs: Vec<String> = qs.iter().map(f64::to_string).collect();
                    out.push(("--propensity-cutoffs", Some(qs.join(","))));
                }
                if p.curves != plain.curves {
                    out.push(("--propensity-curves", Some(value_name(&p.curves))));
                }
                if let Some(t) = &p.receiver_type {
                    out.push(("--propensity-receiver-type", Some(t.clone())));
                }
                if let Some(h) = p.bandwidth {
                    out.push(("--bandwidth", Some(h.to_string())));
                }
                if let Some(t) = &p.tsv {
                    out.push(("--propensity-tsv", Some(t.clone())));
                }
            }
            Self::Dose(d) => {
                let plain = DoseSettings::default();
                out.push(("--plot", Some("dose".into())));
                if d.scale != plain.scale {
                    out.push(("--dose-scale", Some(value_name(&d.scale))));
                }
                if d.bins != plain.bins {
                    out.push(("--dose-bins", Some(d.bins.to_string())));
                }
                if d.min_dosed != plain.min_dosed {
                    out.push(("--dose-min-dosed", Some(d.min_dosed.to_string())));
                }
                if let Some(k) = &d.communities {
                    out.push(("--dose-communities", Some(k.clone())));
                }
                if !d.unadjusted {
                    out.push(("--dose-hide-unadjusted", None));
                }
                if !d.density {
                    out.push(("--dose-hide-density", None));
                }
                if d.zero {
                    out.push(("--dose-show-zero", None));
                }
                if d.y_scale != plain.y_scale {
                    out.push(("--dose-y-scale", Some(value_name(&d.y_scale))));
                }
                if let Some(h) = d.bandwidth {
                    out.push(("--bandwidth", Some(h.to_string())));
                }
                if let Some(t) = &d.tsv {
                    out.push(("--dose-tsv", Some(t.clone())));
                }
            }
        }
        out
    }
}

/// The flags of `flags` that were given.
fn given<'a>(flags: &[(&'a str, bool)]) -> Vec<&'a str> {
    flags
        .iter()
        .filter(|(_, on)| *on)
        .map(|(flag, _)| *flag)
        .collect()
}
