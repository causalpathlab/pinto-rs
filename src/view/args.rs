//! The options of `pinto view`, and the checks on their values.

use super::color::{Rgb, Theme};
use super::lra;
use super::render::Layer;
use clap::Args;

#[derive(Args, Clone, Debug)]
#[command(group(clap::ArgGroup::new("still_output").args(["png", "pdf"]).multiple(true)))]
pub struct ViewArgs {
    #[arg(
        help = "Run prefix (as given to -o) or its .pinto.json [default: browse]",
        long_help = "Output prefix of a pinto run (the -o it was fit with),\n\
                     or the path of its {prefix}.pinto.json manifest. Without it,\n\
                     the terminal viewer opens a browser to pick a run."
    )]
    pub prefix: Option<Box<str>>,

    #[arg(
        long,
        help = "Community level to show (e.g. L2, final)",
        long_help = "Community level to show, by the tag the manifest lists\n\
                     (L1, L2, ... for cascade levels, final for the last).\n\
                     Defaults to the last level."
    )]
    pub level: Option<Box<str>>,

    #[arg(long, help = "Print what the run holds and exit")]
    pub summary: bool,

    #[arg(
        long,
        requires = "still_output",
        help = "With --png/--pdf, draw the structure plot instead of the map",
        long_help = "With --png and/or --pdf, draw the level's structure plot\n\
                     (every cell's community mixture as a stacked bar, a panel\n\
                     per batch) instead of the map, as the viewer's structure\n\
                     view does."
    )]
    pub structure: bool,

    #[arg(
        long,
        value_enum,
        requires = "layout_out",
        help = "Lay a table out in 2-D and write the coordinates (--layout-out)",
        long_help = "Lay a table out in two dimensions, as the viewer's layout\n\
                     does (its kNN graph coarsened into pseudobulks, laid out,\n\
                     every row placed from them), write each row's x, y to\n\
                     --layout-out and exit."
    )]
    pub layout: Option<crate::view::layout::Method>,

    #[arg(
        long,
        value_name = "FILE",
        requires = "layout",
        help = "Table to lay out [default: the run's final propensity]",
        long_help = "The table --layout lays out: any N x K parquet, its first\n\
                     column the rows' names; community columns (C0, C1, ...) are\n\
                     read as a propensity, any other table as an embedding (a cell\n\
                     embedding, or a cell-pair latent). Default: the run's final\n\
                     propensity, {prefix}.propensity.parquet."
    )]
    pub layout_table: Option<Box<str>>,

    #[arg(
        long,
        value_name = "FILE",
        requires = "layout",
        help = "Parquet to write the --layout coordinates to"
    )]
    pub layout_out: Option<Box<str>>,

    #[arg(
        long,
        value_name = "FILE",
        help = "Draw one view to a PNG file and exit",
        long_help = "Draw one view to a PNG file and exit, without a terminal.\n\
                     The view is the whole run, or --bbox."
    )]
    pub png: Option<Box<str>>,

    #[arg(
        long,
        value_name = "FILE",
        help = "Draw one view to a PDF figure and exit",
        long_help = "Draw one view to a one-page PDF figure and exit: the map as an\n\
                     image, with title, scale bar, legend and (with --focus) the\n\
                     focused communities' markers as vector text. Combines with --png."
    )]
    pub pdf: Option<Box<str>>,

    #[arg(
        long,
        default_value = "auto",
        help = "Coordinate units for the scale bar: auto, um, px, or none",
        long_help = "Coordinate units for the scale bar:\n\
                     \x20 auto  µm for Space Ranger pxl_* columns when its\n\
                     \x20       scalefactors_json.json sits beside the coordinates\n\
                     \x20       (or in spatial/), else px; µm for Xenium centroids;\n\
                     \x20       otherwise a bare number\n\
                     \x20 um    micrometres (1000 µm shows as 1 mm)\n\
                     \x20 px    image pixels\n\
                     \x20 none  no scale bar"
    )]
    pub units: Box<str>,

    #[arg(
        long,
        value_name = "FEATURE",
        help = "Colour cells by one feature, by its symbol or full name (--png/--pdf)",
        long_help = "Colour cells by one feature instead of communities: its symbol\n\
                     (SYMBOL) or full name (ENSG…_SYMBOL). Shows the observed\n\
                     log1p CP10k, ln(1 + 1e4 * count / the cell's total count), from\n\
                     the run's data files, or, with --expected or when no data file\n\
                     is found, the community model's expected level.\n\
                     In the terminal, click a marker in the panel instead."
    )]
    pub gene: Option<Box<str>>,

    #[arg(
        long,
        help = "With --gene, show the model-expected level, not the observed log1p CP10k"
    )]
    pub expected: bool,

    #[arg(
        long,
        default_value_t = 99.,
        value_name = "PERCENTILE",
        value_parser = parse_clip,
        help = "Top of a gene's colour ramp: this percentile of its positive values",
        long_help = "Top of a gene's colour ramp, as a percentile of its positive\n\
                     values; cells above it show the top colour, so a few extreme\n\
                     cells do not darken the rest. 95 clips harder, 100 is the maximum.\n\
                     In the terminal, p switches between 99 and 95."
    )]
    pub clip: f32,

    #[arg(long, default_value_t = 2400, help = "Image width in pixels")]
    pub width: usize,

    #[arg(
        long,
        help = "Image height in pixels [default: from the view's aspect ratio]",
        hide = true
    )]
    pub height: Option<usize>,

    #[arg(
        long,
        default_value = "argmax",
        help = "What colours cells: argmax, soft, entropy, or C<k>",
        long_help = "What colours cells:\n\
                     \x20 argmax   the cell's most likely community\n\
                     \x20 soft     community colours mixed by propensity\n\
                     \x20 entropy  propensity entropy / ln K (viridis)\n\
                     \x20 C<k>     community k's propensity (magma), e.g. C3"
    )]
    pub layer: Layer,

    #[arg(
        long,
        value_delimiter = ',',
        allow_negative_numbers = true,
        value_name = "X0,Y0,X1,Y1",
        help = "World window to draw (tiled coordinates; see --summary)",
        long_help = "World window to draw, in the tiled coordinates --summary reports.\n\
                     Write --bbox=X0,Y0,X1,Y1 when X0 is negative, so it is not\n\
                     read as a flag."
    )]
    pub bbox: Option<Vec<f32>>,

    #[arg(
        long,
        help = "Draw edges coloured by link community, or by a round's groups",
        long_help = "Draw adjacent cell pairs coloured by their link community.\n\
                     With --show types or clusters, a link both of whose ends\n\
                     are in one group (isotypic) is in that group's colour, and\n\
                     one between two groups (heterotypic) in the page's text\n\
                     colour, drawn on top (--edges-shown picks which).\n\
                     They appear only where the view is zoomed in far enough\n\
                     for an edge to span a few pixels."
    )]
    pub edges: bool,

    #[arg(
        long,
        value_enum,
        default_value = "all",
        help = "With --edges on a round's groups: all, heterotypic or isotypic links",
        long_help = "Which links --edges draws on a round's groups (--show types\n\
                     or clusters), by the groups of their two ends:\n\
                     \x20 all          both, heterotypic on top\n\
                     \x20 heterotypic  only links between two groups\n\
                     \x20 isotypic     only links within one group\n\
                     Links by link community (--show communities) are all drawn."
    )]
    pub edges_shown: EdgesShown,

    #[arg(
        long,
        value_name = "#RRGGBB",
        value_parser = parse_colour,
        help = "With --edges on a round's groups: heterotypic links in this colour",
        long_help = "The colour of heterotypic links (between two groups of a\n\
                     round) with --edges, as #rrggbb, e.g. '#d7191c' for red;\n\
                     by default the page's text colour."
    )]
    pub heterotypic_colour: Option<Rgb>,

    #[arg(
        long,
        default_value_t = 1.,
        value_name = "X",
        value_parser = parse_edge_width,
        help = "Edge line width, × the default",
        long_help = "Edge line width, as a multiple of the default (1 to 3 pixels,\n\
                     with the zoom), so links stay visible on a wide figure."
    )]
    pub edge_width: f32,

    #[arg(
        long,
        default_value_t = 1.,
        value_name = "A",
        value_parser = parse_point_alpha,
        help = "Cell opacity, 0 to 1, so edges under them stand out",
        long_help = "Cell opacity over the page, from 0 (hidden) to 1 (opaque);\n\
                     below 1, cells fade towards the page and the edges under\n\
                     them show through. Where large discs (--point-size)\n\
                     overlap, the overlap is more opaque."
    )]
    pub point_alpha: f32,

    #[arg(
        long,
        default_value_t = 1.,
        value_name = "X",
        value_parser = parse_point_size,
        help = "Cell disc size, × the default",
        long_help = "Cell disc size, as a multiple of the default (half the typical\n\
                     cell spacing across). Above 1, discs are also drawn from further\n\
                     out, where cells would otherwise be averaged per pixel.\n\
                     In the terminal, < and > change it."
    )]
    pub point_size: f32,

    #[arg(
        long,
        value_delimiter = ',',
        value_name = "C1,C7,...",
        help = "Show only these communities; dim the rest (--png)",
        long_help = "Show only these communities, comma separated (C7 or 7);\n\
                     other cells are dimmed and their edges hidden.\n\
                     In the terminal, click a cell or a legend entry instead."
    )]
    pub focus: Option<Vec<Box<str>>>,

    #[arg(
        long,
        value_name = "N",
        num_args = 0..=1,
        default_missing_value = "8",
        help = "With --summary, list each community's top N marker features",
        long_help = "With --summary, list each community's top N marker\n\
                     features [default N: 8]. A feature's fold is its rate in\n\
                     the community over its mean rate in the other ones,\n\
                     among features at or above the community's median rate."
    )]
    pub markers: Option<usize>,

    #[arg(
        long,
        default_value_t = 2,
        value_name = "N",
        help = "In the terminal, `s` exports the view at N × screen resolution",
        hide = true
    )]
    pub export_scale: usize,

    #[arg(
        long,
        value_enum,
        default_value = "auto",
        help = "How the map is drawn in the terminal"
    )]
    pub graphics: legume_tui::map::kitty::MapGraphics,

    #[arg(
        long,
        value_name = "FILE",
        help = "Open this lupin round ({out}.lupin.json) [default: the newest]",
        long_help = "Open this lupin annotation round ({out}.lupin.json). Without it\n\
                     the terminal viewer finds the newest round made from this run\n\
                     (press a to show it); --png/--pdf need it to draw one."
    )]
    pub round: Option<Box<str>>,

    #[arg(
        long,
        value_enum,
        default_value = "communities",
        help = "What groups cells: communities, types or clusters (--round)",
        long_help = "What groups cells:\n\
                     \x20 communities  the level's communities\n\
                     \x20 types        the lupin round's cell types\n\
                     \x20 clusters     the lupin round's clusters (merges applied)"
    )]
    pub show: Show,

    #[arg(
        long,
        value_enum,
        help = "Map colours for a dark or light background [default: the terminal's]",
        long_help = "Map colours for a dark or a light background: background,\n\
                     dimmed tissue, palette, ramps and scale bar. The terminal viewer\n\
                     defaults to the terminal's own background, and `t` switches it;\n\
                     --png and --pdf default to dark."
    )]
    pub theme: Option<Theme>,

    #[arg(
        long,
        value_name = "SERVER",
        num_args = 0..=1,
        default_missing_value = "",
        conflicts_with_all = ["prefix", "summary", "png", "pdf"],
        help = "Follow what an agent shows on `pinto mcp` [default: the newest]",
        long_help = "Follow the view an agent has on a running `pinto mcp`: the\n\
                     newest, or the one SERVER names (its pid, or its watch folder).\n\
                     The map follows the agent's as it changes; a move of your own\n\
                     pauses that, and F follows again. Nothing goes back to the\n\
                     agent. The panel lists its last calls."
    )]
    pub follow: Option<Box<str>>,

    #[arg(
        long,
        value_name = "LIGAND:RECEPTOR",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "Colour cells by an lra pair, or several together (L1:R1,L2:R2) (--png/--pdf)",
        long_help = "Colour cells by a ligand-receptor pair of the run's lra table\n\
                     (pinto lra): senders (cells carrying the ligand), and receivers by\n\
                     exposed or not (contact exposure above the table's threshold) and\n\
                     receptor-competent or not, computed as lra computes them. Several\n\
                     pairs (at most 10, comma-separated) are drawn together: each responder\n\
                     in the colour of the pair it is most exposed to (by exposure\n\
                     quantile), and with --edges each link in the colour of the pair it\n\
                     carries most (share times the responder's quantile). In the\n\
                     terminal, I opens the pair list instead."
    )]
    pub pair: Option<Box<str>>,

    /// Open in the pairs layer, as `I` does: how `pinto lra`'s screens open
    /// the run they analysed.
    #[arg(long, hide = true)]
    pub pair_list: bool,

    #[arg(
        long,
        value_enum,
        default_value = "classes",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --pair: classes, exposure, or a potential outcome (response, if-unexposed, if-exposed, effect, individual, individual-smoothed, individual-by-section)",
        long_help = "With --pair: what the map shows. classes: senders, and receivers\n\
                     exposed or not and receptor-competent or not; exposure: each\n\
                     receiver's contact exposure. Each competent receiver's potential\n\
                     outcomes from lra's own fits for the pair (made again, at the\n\
                     threshold its average leans on most), by --lra-estimate:\n\
                     response (observed),\n\
                     if-unexposed (Y(0)), if-exposed (Y(1)) and effect (Y(1) − Y(0), on a\n\
                     diverging ramp). individual: each responder's (exposed, receptor-\n\
                     competent) individual effect, its response observed less the\n\
                     outcome model's had it been unexposed (y − m0), the outcome\n\
                     model alone whatever\n\
                     --lra-estimate says: red above, blue below, the rest white;\n\
                     individual-smoothed:\n\
                     each averaged with its responding neighbours within two rings, a\n\
                     responder with few pulled towards the mean; individual-by-section:\n\
                     each section on its own scale. The outcome model's values drawn are\n\
                     averaged over its cross-fitting folds, so no fold tiles show."
    )]
    pub pair_show: lra::PairShow,

    #[arg(
        long,
        value_name = "NAME=#RRGGBB,...",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        long_help = "With --pair --pair-show classes: the classes' colours, in the map, its \
                     legend, the PNG and PDF, and the terminal view; a class left out keeps \
                     its own. Names: sender (ligand+), exposed (exposed, receptor+), \
                     exposed-neg (exposed, receptor-), unexposed (unexposed, receptor+), \
                     unexposed-neg (unexposed, receptor-), and nolink (cells drawn as no \
                     receiver: outside the table's link community, or no receiver of the \
                     run's; on the map alone, as no legend lists those cells). E.g. \
                     sender=#7b3294,exposed=#01665e,nolink=#d9d9d9",
        help = "With --pair-show classes: the classes' colours, NAME=#RRGGBB,... (sender, exposed, exposed-neg, unexposed, unexposed-neg, nolink); the rest keep theirs"
    )]
    pub pair_colours: Option<lra::ClassColours>,

    #[arg(
        long,
        value_enum,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --pair: the estimate the potential outcomes and the curve are read by: outcome (default), dr or ipw (the inverse-probability terms; no ipw curve, dr's drawn). With --plot dose: the curve's, dr when not given (outcome when given as outcome)"
    )]
    pub lra_estimate: Option<crate::lr_activity::ligand_effect::output::Estimator>,

    #[arg(
        long,
        value_name = "FILE",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --pair: write each receiver's potential outcomes, every estimate, to FILE (TSV)"
    )]
    pub pair_outcomes: Option<String>,

    #[arg(
        long,
        value_name = "FILE",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --pair: the lra table [default: the run's full table]",
        long_help = "With --pair: the contact-effect table the pair is read from, such\n\
                     as a subset of pinto lra --only ({prefix}.lra.only-<tag>.parquet).\n\
                     One the manifest does not record (merged elsewhere) is read with\n\
                     the options its pinto lra merge kept beside it, else the run's.\n\
                     Defaults to the full table the run's manifest records, else its\n\
                     first subset."
    )]
    pub lra_table: Option<Box<str>>,

    #[arg(
        long,
        value_name = "WxH",
        value_parser = super::sheet::parse_size,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot: the figure's page, e.g. 86x86pt or 3x3cm",
        long_help = "With --plot (curve, propensity, dose): the figure's page, width by\n\
                     height with a unit (pt, cm, mm or in; points when none), e.g.\n\
                     86x86pt or 3x3cm. The plot is laid out for that page, a square\n\
                     one too. The PDF is that size; the PNG is it at 600 dpi, and\n\
                     --width is not read. [default: 7 in wide, the plot's own shape]"
    )]
    pub figure_size: Option<(f32, f32)>,

    #[arg(
        long,
        value_name = "PT",
        value_parser = super::sheet::parse_font_size,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot: the text's size in points [default: 8.1]",
        long_help = "With --plot (curve, propensity, dose): the text's size in\n\
                     points, in the PDF and the PNG alike; with it, the PNG is the\n\
                     figure's page at 600 dpi. [default: 8.1]"
    )]
    pub font_size: Option<f32>,

    #[arg(
        long,
        value_name = "TEXT",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot: the figure's title; '' for none",
        long_help = "With --plot (curve, propensity, dose): the title in place of\n\
                     the plot's own (which names the run and the pair); '' for none,\n\
                     its room given to the plot."
    )]
    pub title: Option<String>,

    #[arg(
        long,
        value_name = "none|white|#RRGGBB",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot: the page's fill; none for no fill [default: the theme's]",
        long_help = "With --plot (curve, propensity, dose): what the page is filled\n\
                     with in place of the theme's background: none (transparent in\n\
                     the PDF and the PNG), white, or a colour as #RRGGBB. Hollow\n\
                     points are filled with it too (white with none), and the text\n\
                     and lines are inked to read on it (as on white with none).\n\
                     [default: the theme's background]"
    )]
    pub plot_background: Option<super::sheet::Backdrop>,

    #[arg(
        long,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --pair: draw its threshold-response curve, not the map (as --plot curve)"
    )]
    pub curve: bool,

    #[arg(
        long,
        value_enum,
        ignore_case = true,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --pair: draw a plot of the pair in place of the map: curve, propensity or dose; estimates, without --pair, draws every pair",
        long_help = "With --pair: draw a plot of the pair in place of the map.\n\
                     curve: its threshold-response curve, as the table holds it.\n\
                     propensity: each dose group's response against the propensity of\n\
                     exposure, smoothed, with a 95% band from a bootstrap over tiles\n\
                     (the --propensity-* settings).\n\
                     dose: its response by dose (Kennedy et al. 2017), doubly robust unless\n\
                     --lra-estimate asks for the outcome model or the weighted mean, with\n\
                     the mean at no dose as its own point at 0, dashed across the panel\n\
                     (the --dose-* settings).\n\
                     propensity and dose fit the pair again here: nothing of them is\n\
                     stored with the run.\n\
                     estimates (no --pair): two of the tables' estimates against each other\n\
                     over every pair, a panel per table (the --estimates-* settings): each\n\
                     table's pooled rows with both p values, each p Holm-adjusted over\n\
                     those rows of its table, a pair coloured by which pass at 0.05; the y-only pairs\n\
                     labelled, and the x-only pairs of smallest x p."
    )]
    pub plot: Option<PairPlotShown>,

    #[arg(
        long,
        value_name = "H",
        value_parser = crate::lr_activity::args::positive_number,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot propensity or dose: the smoother's bandwidth on its x-axis [default: by leave-one-tile-out cross-validation]"
    )]
    pub bandwidth: Option<f64>,

    #[arg(
        long,
        value_name = "K",
        value_parser = clap::value_parser!(u8).range(2..=6),
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot propensity: dose groups, 2 to 6 [default: 2]",
        long_help = "With --plot propensity: how many dose groups. Two (the default)\n\
                     draws one panel per threshold. More draws one panel with a curve per\n\
                     group against the mean propensity of a dose above each cutoff: the\n\
                     groups cut at the K - 1 --propensity-cutoffs given, else where the\n\
                     response less the outcome model's prediction without exposure differs\n\
                     most between groups, among tenths of the positive exposures (chosen\n\
                     from the data drawn, so its band is descriptive, not a test)."
    )]
    pub propensity_groups: Option<u8>,

    #[arg(
        long,
        value_name = "Q,Q,...",
        value_delimiter = ',',
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot propensity: the cutoffs, as quantiles in [0, 1) of the positive exposures [default: the table's curve thresholds]",
        long_help = "With --plot propensity: the exposure cutoffs, as quantiles in [0, 1)\n\
                     of the receivers' positive exposures; 0 is any ligand on a neighbour.\n\
                     With two groups, one panel per cutoff (default: the thresholds the\n\
                     table's curve holds for the pair); with K groups, the K - 1 cutoffs\n\
                     between them."
    )]
    pub propensity_cutoffs: Option<Vec<f64>>,

    #[arg(
        long,
        value_enum,
        ignore_case = true,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot propensity: what each dose group's curve smooths: aipw (doubly robust potential outcomes) or observed (the group's own responses) [default: aipw]"
    )]
    pub propensity_curves: Option<PropensityCurvesShown>,

    #[arg(
        long,
        value_name = "TYPE",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot propensity: only receivers of this cell type [default: all]"
    )]
    pub propensity_receiver_type: Option<String>,

    #[arg(
        long,
        value_name = "FILE",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot propensity: also write its curves as a table (TSV)"
    )]
    pub propensity_tsv: Option<String>,

    #[arg(
        long,
        value_enum,
        ignore_case = true,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: the dose's scale, along which it is drawn and smoothed: log (log(1 + dose)), sqrt or raw [default: sqrt]"
    )]
    pub dose_scale: Option<DoseScaleShown>,

    #[arg(
        long,
        value_name = "N",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: dose bins of equal count drawn as points, 0 for none [default: 20]"
    )]
    pub dose_bins: Option<usize>,

    #[arg(
        long,
        value_name = "N",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: the fewest dosed receivers a panel's curve is drawn for [default: 200]"
    )]
    pub dose_min_dosed: Option<usize>,

    #[arg(
        long,
        value_name = "all|K,K,...",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: a panel per link community beside the table's own (all, or the ones listed)",
        long_help = "With --plot dose: beside the table's own panel, one per link\n\
                     community, each fitted as pinto lra --link-community fits it: a\n\
                     receiver's dose through that community's links alone, its receivers\n\
                     alone. all: every community the run records. Up to four are\n\
                     fitted at once, each holding its own copy of the tissue, so memory\n\
                     grows with them."
    )]
    pub dose_communities: Option<String>,

    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: leave out the unadjusted curve (=false keeps it)"
    )]
    pub dose_hide_unadjusted: Option<bool>,

    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: leave out the marginal dose density (ticks at the dosed receivers' doses) (=false keeps it)"
    )]
    pub dose_hide_density: Option<bool>,

    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: also draw the mean with no dose as a point at dose 0, each panel's dose axis then starting there; without it, the axis starts at the smallest dose and the mean is the dashed line alone, drawn where it falls on the axis the estimate sets (=false leaves it out)"
    )]
    pub dose_show_zero: Option<bool>,

    #[arg(
        long,
        value_enum,
        ignore_case = true,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: the response axis's scale, sign kept: linear, sqrt or log1p (sign(y) log(1 + |y|)); drawn only, nothing refitted [default: linear]"
    )]
    pub dose_y_scale: Option<DoseYScale>,

    #[arg(
        long,
        value_name = "FILE",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot dose: also write its curves, points and bins as a table (TSV)"
    )]
    pub dose_tsv: Option<String>,

    #[arg(
        long,
        value_name = "TABLE,TABLE,...",
        value_delimiter = ',',
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: the contact-effect tables, a panel each, in this order [default: the run's]"
    )]
    pub estimates_tables: Option<Vec<String>>,

    #[arg(
        long,
        value_enum,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: the estimate across, any of the table's with a p [default: marginal_cor]"
    )]
    pub estimates_x: Option<super::estimates::EstimateColumn>,

    #[arg(
        long,
        value_enum,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: the estimate up [default: effect_outcome]"
    )]
    pub estimates_y: Option<super::estimates::EstimateColumn>,

    #[arg(
        long,
        value_name = "COLSxROWS",
        value_parser = parse_grid,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: the panels' grid, e.g. 4x1 [default: as square as fits, wider than tall]"
    )]
    pub estimates_panels: Option<(usize, usize)>,

    #[arg(
        long,
        value_enum,
        ignore_case = true,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: each panel's axes its own (panel), or one range for all (shared) [default: panel]"
    )]
    pub estimates_axes: Option<EstimatesAxes>,

    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: also draw the y = x diagonal, for two estimates on one scale (=false leaves it out)"
    )]
    pub estimates_diagonal: Option<bool>,

    #[arg(
        long,
        value_name = "CLASS=#RRGGBB,...",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: the classes' colours (both, y-only, x-only, neither); a class left out keeps its own"
    )]
    pub estimates_colours: Option<super::estimates::ClassInks>,

    #[arg(
        long,
        value_name = "N",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: label the N x-only pairs of smallest x p, and every pair tied with the Nth; every y-only pair is labelled [default: 3]"
    )]
    pub estimates_label_top_x: Option<usize>,

    #[arg(
        long,
        value_name = "FILE",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --plot estimates: also write every point as a table (TSV): its table, pair, both estimates and p, Holm-adjusted, class, and whether labelled, for a tie at the cut too"
    )]
    pub estimates_tsv: Option<String>,

    #[arg(
        long,
        value_name = "FILE",
        value_hint = clap::ValueHint::FilePath,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "Cell types (cell, cell_type) for a pair's links by type [default: the table's]",
        long_help = "A cell-type table (TSV, CSV or parquet: a `cell` and a `cell_type`\n\
                     column) that a pair's links are grouped by, sender type to receiver\n\
                     type, in place of the table's own: its --cell-types when that file\n\
                     is still there, else the run's newest lupin round."
    )]
    pub lra_cell_types: Option<String>,

    #[arg(
        long,
        value_name = "SENDER>RECEIVER",
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --pair: draw only the links from one cell type to another",
        long_help = "With --pair and --edges: draw only the pair's links from the first\n\
                     cell type to the second (\"B cell > T cell\"), of the table's cell\n\
                     types or --lra-cell-types."
    )]
    pub type_pair: Option<String>,

    #[arg(
        long,
        help_heading = "Ligand-receptor pairs (pinto lra)",
        help = "With --pair: draw its links by cell type as a heatmap, not the map (--png/--pdf)",
        long_help = "With --pair: draw the pair's links by cell type, not the map: a row\n\
                     per receiver type, a column per sender type, shaded by the share of\n\
                     the responders' exposure (exposed receptor+ receivers) the sender\n\
                     type gives, relative to the largest. Prints the type pairs too."
    )]
    pub type_heatmap: bool,

    #[arg(
        long,
        value_name = "FILE",
        conflicts_with = "pair",
        value_hint = clap::ValueHint::FilePath,
        help_heading = "Donor deviation (pinto apply donor-deviation)",
        help = "Stage 2 of this run: its -o prefix or its .donor_deviation.json",
        long_help = "Stage 2 of this run (`pinto apply donor-deviation`): its -o prefix or\n\
                     its {prefix}.donor_deviation.json. Colours cells by --deviation-layer;\n\
                     a cell takes the mean of the cell pairs it is an end of. The run's\n\
                     prefix may itself be the .donor_deviation.json: the stage-1 run it\n\
                     names is opened with it. With --summary, lists the genes ranked by\n\
                     their largest |log gain| or |z| (--rank-by) over each donor's state in\n\
                     each stage-1 community, with both and the pairs each stands on."
    )]
    pub deviation: Option<Box<str>>,

    #[arg(
        long,
        value_enum,
        help_heading = "Donor deviation (pinto apply donor-deviation)",
        help = "What of stage 2 colours cells [default: gain with --gene, else positive-gain]",
        long_help = "What of stage 2 colours cells, each cell the mean of its pairs:\n\
                     \x20 donor-share               stage 1: the share of the pair's community\n\
                     \x20                           held by the pair's own donor\n\
                     \x20 positive-gain             the pair's log gains summed over the genes\n\
                     \x20                           where positive, against its matched\n\
                     \x20                           other-donor pairs\n\
                     \x20 gain                      --gene's log gain (diverging)\n\
                     \x20 gain-z                    that log gain over its section-jackknife\n\
                     \x20                           standard error (diverging)\n\
                     \x20 matched-distance          mean distance to the matched other-donor\n\
                     \x20                           pairs: large where no other donor has the state\n\
                     \x20 nearest-matched-distance  distance to the nearest of them\n\
                     Default: gain with --gene, else positive-gain."
    )]
    pub deviation_layer: Option<super::deviation::DeviationLayer>,

    #[arg(
        long,
        value_name = "DONOR",
        help_heading = "Donor deviation (pinto apply donor-deviation)",
        help = "With --gene: this donor's deviation drawn at every pair's state",
        long_help = "With --gene and --deviation: this donor's deviation drawn at every\n\
                     pair's state (\"if this were donor D\"), not each pair's own donor's;\n\
                     with --summary, the genes ranked over this donor's states alone."
    )]
    pub donor: Option<Box<str>>,

    #[arg(
        long,
        value_enum,
        default_value = "log-gain",
        help_heading = "Donor deviation (pinto apply donor-deviation)",
        help = "What orders stage 2's genes (--summary, n N): log-gain or z",
        long_help = "What orders stage 2's genes, in --summary and as n N step them: the\n\
                     largest |log gain| (log-gain) or the largest section-jackknife |z| (z)\n\
                     over each donor's mean state in each stage-1 community. Every row\n\
                     gives both, and the pairs it stands on."
    )]
    pub rank_by: super::deviation::RankBy,

    #[command(flatten)]
    pub session: legume_tui::cli::SessionArgs,
}

/// Which links a round's grouping draws, by the groups of their two ends
/// (`--edges-shown`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum EdgesShown {
    /// Both, heterotypic on top.
    #[default]
    All,
    /// Only links between two groups.
    Heterotypic,
    /// Only links within one group.
    Isotypic,
}

impl EdgesShown {
    /// Whether links between two groups (`heterotypic`), or within one,
    /// are drawn.
    pub fn draws(self, heterotypic: bool) -> bool {
        match self {
            EdgesShown::All => true,
            EdgesShown::Heterotypic => heterotypic,
            EdgesShown::Isotypic => !heterotypic,
        }
    }
}

/// What groups the cells on the map (`--show`).
#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Show {
    /// The level's communities.
    Communities,
    /// A lupin round's cell types.
    Types,
    /// A lupin round's clusters.
    Clusters,
}

impl ViewArgs {
    /// The figure `--figure-size`, `--font-size` and `--title` ask for.
    pub fn figure(&self) -> super::sheet::Figure {
        super::sheet::Figure {
            size_pt: self.figure_size,
            font_pt: self.font_size,
            title: self.title.clone(),
            background: self.plot_background,
        }
    }

    /// The figure's look its flags ask for.
    pub fn look(&self) -> FigureLook {
        FigureLook {
            heterotypic: self.heterotypic_colour,
            edge_width: self.edge_width,
            point_alpha: self.point_alpha,
        }
    }

    /// The run, once [`run_view`](super::run_view) has made sure there is one.
    pub fn prefix(&self) -> &str {
        self.prefix.as_deref().expect("run_view picks a run first")
    }
}

/// Percentiles `--clip` takes.
const CLIPS: std::ops::RangeInclusive<f32> = 50.0..=100.;

fn parse_clip(s: &str) -> Result<f32, String> {
    s.parse::<f32>()
        .ok()
        .and_then(|p| check_clip(p).ok())
        .ok_or_else(|| format!("{s:?}: a percentile from 50 to 100"))
}

pub(super) fn check_clip(p: f32) -> Result<f32, String> {
    in_range(p, &CLIPS, "a percentile")
}

pub(super) fn check_point_size(x: f32) -> Result<f32, String> {
    in_range(x, &POINT_SIZES, "a size")
}

/// `x` when `range` holds it; else what it should be.
fn in_range(x: f32, range: &std::ops::RangeInclusive<f32>, what: &str) -> Result<f32, String> {
    if range.contains(&x) {
        Ok(x)
    } else {
        Err(format!(
            "{x}: {what} from {} to {}",
            range.start(),
            range.end()
        ))
    }
}

/// Smallest and largest `--point-size`.
pub(super) const POINT_SIZES: std::ops::RangeInclusive<f32> = 0.25..=8.;

/// Edge widths, × the default, as `--edge-width` takes them.
const EDGE_WIDTHS: std::ops::RangeInclusive<f32> = 0.25..=8.;

/// Cell opacities, as `--point-alpha` takes them.
const POINT_ALPHAS: std::ops::RangeInclusive<f32> = 0.0..=1.;

pub(super) fn check_edge_width(x: f32) -> Result<f32, String> {
    in_range(x, &EDGE_WIDTHS, "a width")
}

pub(super) fn check_point_alpha(x: f32) -> Result<f32, String> {
    in_range(x, &POINT_ALPHAS, "an opacity")
}

fn parse_edge_width(s: &str) -> Result<f32, String> {
    parse_in(s, &EDGE_WIDTHS, "a width")
}

fn parse_point_alpha(s: &str) -> Result<f32, String> {
    parse_in(s, &POINT_ALPHAS, "an opacity")
}

/// `s` as a number `range` holds; else what it should be.
pub(super) fn parse_in(
    s: &str,
    range: &std::ops::RangeInclusive<f32>,
    what: &str,
) -> Result<f32, String> {
    s.parse::<f32>()
        .ok()
        .and_then(|x| in_range(x, range, what).ok())
        .ok_or_else(|| format!("{s:?}: {what} from {} to {}", range.start(), range.end()))
}

pub(super) fn parse_colour(s: &str) -> Result<Rgb, String> {
    super::color::parse_hex(s).ok_or_else(|| format!("{s:?}: a colour as #rrggbb"))
}

/// `NAME=#rrggbb,...` as a colour per name of `keys`, in their order: the
/// ones not given `None`.
pub(super) fn named_colours(s: &str, keys: &[&str]) -> Result<Vec<Option<Rgb>>, String> {
    let mut c = vec![None; keys.len()];
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (name, value) = part
            .split_once('=')
            .ok_or_else(|| format!("{part}: not NAME=#rrggbb"))?;
        let k = keys
            .iter()
            .position(|k| *k == name.trim())
            .ok_or_else(|| format!("{name}: not one of {}", keys.join(", ")))?;
        c[k] = Some(parse_colour(value)?);
    }
    Ok(c)
}

/// `colours` as [`named_colours`] reads them: the ones given alone.
pub(super) fn show_named_colours(colours: &[Option<Rgb>], keys: &[&str]) -> String {
    let set: Vec<String> = keys
        .iter()
        .zip(colours)
        .filter_map(|(k, c)| Some(format!("{k}={}", super::color::hex((*c)?))))
        .collect();
    set.join(",")
}

/// A figure's look beyond what it shows: the heterotypic links' colour,
/// the edges' width and the cells' opacity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FigureLook {
    pub heterotypic: Option<Rgb>,
    pub edge_width: f32,
    pub point_alpha: f32,
}

impl Default for FigureLook {
    fn default() -> Self {
        FigureLook {
            heterotypic: None,
            edge_width: 1.,
            point_alpha: 1.,
        }
    }
}

impl FigureLook {
    /// The colour heterotypic links are drawn in on `theme`'s page.
    pub fn heterotypic_on(self, theme: Theme) -> Rgb {
        self.heterotypic.unwrap_or_else(|| theme.text())
    }
}

fn parse_point_size(s: &str) -> Result<f32, String> {
    parse_in(s, &POINT_SIZES, "a size")
}

/// `--propensity-curves`: what `--plot propensity` smooths per dose group.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PropensityCurvesShown {
    /// The doubly robust (AIPW) potential outcomes.
    #[default]
    Aipw,
    /// The group's own observed responses.
    Observed,
}

/// `--plot`: what is drawn of an lra pair in place of the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum PairPlotShown {
    /// Its threshold-response curve.
    Curve,
    /// Each dose group's response against the propensity of exposure.
    Propensity,
    /// Its response by dose, doubly robust unless another estimate is asked.
    Dose,
    /// Two estimates against each other over every pair, a panel per table.
    Estimates,
}

/// `--estimates-axes`: each panel's range its own, or one for all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum EstimatesAxes {
    #[default]
    Panel,
    Shared,
}

/// `COLSxROWS`, each at least 1.
pub fn parse_grid(s: &str) -> Result<(usize, usize), String> {
    let bad = || format!("{s:?}: COLSxROWS, as 4x3");
    let lower = s.trim().to_ascii_lowercase();
    let (c, r) = lower.split_once('x').ok_or_else(bad)?;
    let n = |v: &str| {
        v.trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(bad)
    };
    Ok((n(c)?, n(r)?))
}

/// `--dose-y-scale`: how the response axis is drawn, each scale keeping the
/// sign so a negative response stays below zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DoseYScale {
    /// the response itself
    #[default]
    Linear,
    /// sign(y) √|y|
    Sqrt,
    /// sign(y) log(1 + |y|)
    Log1p,
}

impl DoseYScale {
    /// `y` on this scale.
    pub fn apply(self, y: f64) -> f64 {
        match self {
            Self::Linear => y,
            Self::Sqrt => y.signum() * y.abs().sqrt(),
            Self::Log1p => y.signum() * y.abs().ln_1p(),
        }
    }

    /// The response a value on this scale stands for.
    pub fn invert(self, v: f64) -> f64 {
        match self {
            Self::Linear => v,
            Self::Sqrt => v.signum() * v * v,
            Self::Log1p => v.signum() * v.abs().exp_m1(),
        }
    }

    /// The response axis's title.
    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "response",
            Self::Sqrt => "response, sqrt scale",
            Self::Log1p => "response, log1p scale",
        }
    }
}

/// `--dose-scale`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DoseScaleShown {
    /// log(1 + dose)
    Log,
    /// √dose
    #[default]
    Sqrt,
    /// the dose itself
    Raw,
}

impl DoseScaleShown {
    pub fn scale(self) -> crate::lr_activity::ligand_effect::dose_response::DoseScale {
        use crate::lr_activity::ligand_effect::dose_response::DoseScale;
        match self {
            Self::Log => DoseScale::Log,
            Self::Sqrt => DoseScale::Sqrt,
            Self::Raw => DoseScale::Raw,
        }
    }
}

impl PropensityCurvesShown {
    pub fn mode(self) -> crate::lr_activity::ligand_effect::propensity_curves::PropensityCurveMode {
        use crate::lr_activity::ligand_effect::propensity_curves::PropensityCurveMode;
        match self {
            Self::Aipw => PropensityCurveMode::Aipw,
            Self::Observed => PropensityCurveMode::Observed,
        }
    }
}
