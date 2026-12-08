//! The tools `pinto mcp` lists, with their JSON schemas.

use super::MAX_SIDE;
use legume_mcp::ToolSpec;
use serde_json::{json, Value};

pub(super) fn specs() -> Vec<ToolSpec> {
    let spec = ToolSpec::new;
    let group = json!({
        "type": ["string", "integer"],
        "description": "C3 or 3 for a community, or its name when the level names them; a lupin cluster id (K3 or 3) or a cell type when a round is shown",
    });
    vec![
        spec(
            "view_open",
            "Open a pinto run and summarize it: cells, coordinates, bounds, batches, \
             levels, the level's groups with their map colours, data files and lupin rounds. \
             Opening another run closes the one open.",
            json!({
                "type": "object",
                "properties": {
                    "prefix": {"type": "string", "description": "Output prefix of the run (the -o it was fit with) or its .pinto.json; or stage 2's {out}.donor_deviation.json (pinto apply donor-deviation), which opens the stage-1 run it names with stage 2 drawn"},
                    "level": {"type": "string", "description": "Level tag to show (L1, L2, …, final) [default: the last]"},
                },
                "required": ["prefix"],
                "additionalProperties": false,
            }),
        ),
        spec(
            "view_map",
            "Draw the map as a PNG, with the state and legend as JSON. Every argument is \
             optional and stays set until changed; with none, the same view is drawn again.",
            json!({
                "type": "object",
                "properties": {
                    "level": {"type": "string", "description": "Level tag; shows its communities"},
                    "round": {"type": "string", "description": "A lupin round ({out}.lupin.json); shows its clusters unless show says otherwise"},
                    "show": {"enum": ["communities", "types", "clusters"], "description": "What groups the cells; types and clusters are the round's (the newest round when none is given)"},
                    "layer": {
                        "anyOf": [
                            {"enum": ["argmax", "soft", "entropy"]},
                            {"type": "string", "pattern": "^[Cc]?[0-9]+$"},
                        ],
                        "description": "argmax (most likely group), soft (colours mixed by propensity), entropy (propensity entropy / ln K), or C<k> (one community's propensity, e.g. C3)",
                    },
                    "focus": {"type": "array", "items": group, "description": "Groups to show; the rest are dimmed. [] shows every group"},
                    "gene": {"type": "string", "description": "Colour cells by one feature, by symbol or full name; \"\" shows the groups again"},
                    "source": {"enum": ["observed", "expected"], "description": "The gene's observed log1p CP10k (ln(1 + 1e4 * count / the cell's total count)), or the model's expected level"},
                    "clip": {"type": "number", "minimum": 50, "maximum": 100, "description": "Top of the gene's colour ramp, a percentile of its positive values [default: 99]"},
                    "edges": {"type": "boolean", "description": "Draw adjacent cell pairs, where zoomed in far enough: by link community, or, on a round's types or clusters, a link within one group (isotypic) in its colour and one between two (heterotypic) in the page's text colour, on top"},
                    "edges_shown": {"enum": ["all", "heterotypic", "isotypic"], "description": "On a round's types or clusters, which links edges draws [default: all]; the reply's links counts both kinds on the tissue and in the window"},
                    "heterotypic_colour": {"type": "string", "description": "Heterotypic links' colour as #rrggbb (e.g. #d7191c); \"\" for the page's text colour"},
                    "pair_colours": {"type": "string", "description": "The lra pair map's class colours (view_lra show classes), NAME=#rrggbb,... as pinto view --pair-colours takes them, in the map, its legend and view_export's PNG and PDF; a class left out keeps its own, \"\" sets every class back. Names: sender (ligand+), exposed (exposed, receptor+), exposed-neg (exposed, receptor-), unexposed (unexposed, receptor+), unexposed-neg (unexposed, receptor-), nolink (cells drawn as no receiver: outside the table's link community, or no receiver of the run's; on the map and as the reply's no_receiver, as no legend lists those cells)"},
                    "edge_width": {"type": "number", "minimum": 0.25, "maximum": 8, "description": "Edge line width, × the default [default: 1]"},
                    "point_size": {"type": "number", "minimum": 0.25, "maximum": 8, "description": "Cell disc size, × the default"},
                    "point_alpha": {"type": "number", "minimum": 0, "maximum": 1, "description": "Cell opacity, 0 to 1: below 1 cells fade towards the page and edges under them show [default: 1]"},
                    "theme": {"enum": ["dark", "light"], "description": "Map colours for a dark or light background [default: dark]"},
                    "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "World window [x0, y0, x1, y1]"},
                    "fit": {"type": "boolean", "description": "true: the whole tissue"},
                    "batch": {"type": "string", "description": "Fit one batch, by the name view_open lists"},
                    "center": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": "Move the window's centre to this world point"},
                    "zoom": {"type": "number", "exclusiveMinimum": 0, "description": "Magnify the window about its centre: 2 zooms in, 0.5 out"},
                    "width": {"type": "integer", "minimum": 1, "maximum": MAX_SIDE, "description": "Image width in pixels, this call only [default: 1024]"},
                    "curve": {"type": "boolean", "description": "Also return the selected lra pair's threshold-response curve (view_lra pair) as a second image, as the terminal draws it under the map; this call only"},
                    "type_heatmap": {"type": "boolean", "description": "Also return the drawn lra pair's links by cell type as a heatmap image: a row per receiver type, a column per sender type, shaded by the share of responders' exposure (view_lra map.cell_types holds the numbers); this call only"},
                    "deviation": {"type": "string", "description": "Stage 2 of this run (pinto apply donor-deviation): its -o prefix or its .donor_deviation.json; colours each cell by the mean of the cell pairs it is an end of. \"\" shows the groups again"},
                    "deviation_layer": {"enum": ["donor-share", "positive-gain", "gain", "gain-z", "matched-distance", "nearest-matched-distance"], "description": "What of stage 2 colours cells: donor-share (stage 1: the share of the pair's community held by its donor), positive-gain (log gains summed over the genes where positive, against matched other-donor pairs), gain (gene's log gain), gain-z (that log gain over its section-jackknife standard error), matched-distance (mean distance to the matched other-donor pairs), nearest-matched-distance [default: gain with gene, else positive-gain]"},
                    "donor": {"type": "string", "description": "With a gene's gain: this donor's deviation at every pair's state (\"if this were donor D\"); \"\" for each pair's own"},
                    "rank_by": {"enum": ["log-gain", "z"], "description": "What orders stage 2's ranked genes in the reply: the largest |log gain| or the largest section-jackknife |z| over each donor's state in each stage-1 community; every row gives both and its pairs [default: log-gain]"},
                },
                "additionalProperties": false,
            }),
        ),
        spec(
            "view_markers",
            "A group's top marker features, by fold over the other groups.",
            json!({
                "type": "object",
                "properties": {
                    "group": group,
                    "n": {"type": "integer", "minimum": 1, "description": "How many [default: 12]"},
                },
                "required": ["group"],
                "additionalProperties": false,
            }),
        )
        .read_only(),
        spec(
            "view_cell",
            "The cell nearest a pixel of the last map, a world point, or by name: \
             its batch, position, group, strongest propensities and entropy.",
            json!({
                "type": "object",
                "properties": {
                    "px": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": "[column, row] pixel of the last view_map image"},
                    "at": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": "[x, y] world point"},
                    "name": {"type": "string", "description": "Cell name"},
                },
                "additionalProperties": false,
            }),
        )
        .read_only(),
        spec(
            "view_lra",
            "The run's ligand-receptor tables (pinto lra: the full table and any --only \
             subsets) and their pooled pairs: how many have an estimate, and a list searched by \
             gene, sorted by p, effect or name, each with its change (percent, exp(effect) - 1, \
             with 95% CI) and p. With pair, returns that pair's row (effect, SE, p, the effect \
             minus the receptor-negative control with its p, co-expression's local fdr, \
             warnings, threshold, receivers) and view_map draws it from then on: senders (ligand+), \
             receivers exposed or not (contact exposure above the table's threshold) and \
             receptor-competent or not, as lra computed them (show: exposure draws the \
             exposure itself). Arguments stay set until changed. lra judges nothing. A subset's \
             co-expression lfdr is fitted within the subset only (q_scope). view_export curve: true writes the pair's \
             threshold-response curve. mark, unmark, mark_shown and clear_marks keep a set of \
             marked pairs (listed as marked); start runs pinto lra --only on them (or on the \
             pair selected when none is marked) with the shown table's options, as a background \
             job (job_status follows it; view_lra table then opens the subset), as space, M \
             and ctrl+r do in the terminal.",
            json!({
                "type": "object",
                "properties": {
                    "table": {"type": "string", "description": "full, a subset by its --only list (L1,L2), a table by its label (link community 3), or a table's path, read even when the run records none (one merged elsewhere: its options from the merge record beside it, else the run's) [default: the full table]"},
                    "search": {"type": "string", "description": "Genes: each word must be in the ligand's or receptor's name; \"\" for all"},
                    "sort": {"enum": ["p", "effect", "name"], "description": "Order of the list [default: p]"},
                    "estimate": {"enum": ["dr", "outcome", "ipw"], "description": "Which estimate of the competent effect the list shows and sorts by, and the pair's change: outcome (the outcome regression alone), dr (doubly robust) or ipw (overlap weights alone: the Hajek overlap-weighted contrast, not inverse-probability weighting) [default: outcome; none above another, the reader chooses]; selected.curve follows it (no ipw curve); selected.estimates holds all three"},
                    "limit": {"type": "integer", "minimum": 0, "description": "Pairs listed, this call only [default: 20]"},
                    "pair": {"type": "string", "description": "LIGAND:RECEPTOR to select and draw on the map; \"\" draws groups again"},
                    "show": {"enum": ["classes", "exposure", "response", "if-unexposed", "if-exposed", "effect", "individual", "individual-smoothed", "individual-by-section"], "description": "What the pair's map shows: classes (senders, exposed or not, receptor+ or not), exposure (contact exposure), or each competent receiver's potential outcome by estimate (lra's fits for the pair made again, at the threshold its average leans on most, tau_top; refused where lra has no estimate there): response (observed), if-unexposed (Y(0)), if-exposed (Y(1)), effect (Y(1) − Y(0), diverging), individual (each responder's (exposed, receptor-competent) individual effect: its response observed less the outcome model's had it been unexposed, y − m0; the same whatever the estimate; red above, blue below, non-responders white; carries the responder's own residual noise), individual-smoothed (each averaged with its responding neighbours within two rings, a responder with few pulled towards the mean over all), individual-by-section (each section on its own scale, 1 its 95th percentile) [default: classes]. The outcome model's values drawn are averaged over its cross-fitting folds, so no fold tiles show"},
                    "mark": {"type": "array", "items": {"type": "string"}, "description": "LIGAND:RECEPTOR pairs to mark, in the table shown"},
                    "unmark": {"type": "array", "items": {"type": "string"}, "description": "LIGAND:RECEPTOR pairs to unmark"},
                    "mark_shown": {"type": "boolean", "description": "Mark every pair the list shows (after search)"},
                    "clear_marks": {"type": "boolean", "description": "Unmark every pair first"},
                    "start": {"type": "boolean", "description": "Start pinto lra --only on the marked pairs (else the selected one) as a background job"},
                    "cell_types": {"type": "string", "description": "A cell-type table (cell, cell_type; TSV, CSV or parquet) read in place of the table's own (its --cell-types, else the run's newest lupin round); \"\" for theirs again"},
                    "type_pair": {"type": "string", "description": "SENDER > RECEIVER, two cell types: the pair's links drawn are left to those from the first type to the second; \"\" for all"},
                    "together": {"type": "boolean", "description": "true: view_map draws the marked pairs (mark; at most 10) together: each responder in the colour of the pair it is most exposed to (by exposure quantile), each link in the colour of the pair it carries most (share times the responder's quantile); false: the selected pair alone again"},
                },
                "additionalProperties": false,
            }),
        ),
        spec(
            "view_export",
            "Write the current view as a PNG and/or a one-page PDF figure (title, scale \
             bar, legend, focused groups' markers); with curve, the selected lra pair's \
             threshold-response curve instead, and with plot a plot of it. Refuses to replace \
             a file unless overwrite.",
            with_properties(json!({
                "type": "object",
                "properties": {
                    "png": {"type": "string", "description": "PNG path, ending .png"},
                    "pdf": {"type": "string", "description": "PDF path, ending .pdf"},
                    "width": {"type": "integer", "minimum": 1, "maximum": MAX_SIDE, "description": "Image width in pixels [default: 2400]"},
                    "overwrite": {"type": "boolean", "description": "Replace files that exist"},
                    "curve": {"type": "boolean", "description": "Write the selected lra pair's threshold-response curve (view_lra pair) instead of the map; as plot curve"},
                    "plot": {"type": "string", "enum": ["curve", "propensity", "dose", "estimates"], "description": "Write a plot of the selected lra pair (view_lra pair) instead of the map; estimates needs no pair. estimates: two of the tables' estimates against each other over every pair, a panel per table in the order given, each table's pooled rows with both p values, each p Holm-adjusted within its table and a pair coloured by which pass at 0.05 (both, y-only, x-only, neither, neither small and light, underneath), zero lines on both axes, every y-only pair labelled and the x-only pairs of smallest x p (all of a tie at the cut), the key naming only the classes drawn. curve: its threshold-response curve (as curve: true). propensity: each dose group's response against the receivers' propensity of exposure, one panel per exposure threshold, each group's curve smoothed (local linear) with a pointwise 95% tile-bootstrap band, the outcome model's curves dashed; the pair is fitted again at each threshold. dose: its response by dose (Kennedy et al. 2017), by the estimate dose_estimate asks for (dr, outcome or ipw), as --lra-estimate draws it; without dose_estimate, view_lra's estimate when dr or ipw, and doubly robust when it is outcome, the list's default, as the command line draws doubly robust with no --lra-estimate; the outcome model and the dose's density cross-fitted on lra's design and tiles, a pointwise 95% tile-bootstrap band, dose-bin means as points and the mean with no dose as its own point; the pair is fitted again for each panel. Each plot's settings are prefixed by its name and refused without it"},
                    "bandwidth": {"type": "number", "exclusiveMinimum": 0, "description": "With plot propensity or dose: the smoother's bandwidth on its x-axis [default: leave-one-tile-out cross-validation]"},
                    "propensity_groups": {"type": "integer", "minimum": 2, "maximum": 6, "description": format!("With plot propensity: dose groups [default: {}]. Above 2: one panel, a curve per group against the mean propensity of a dose above each cutoff, the groups cut at propensity_cutoffs (K - 1 of them) or, without them, where the response less the outcome model's prediction without exposure differs most between groups (descriptive: chosen from the data drawn)", super::super::pair_plot::PROPENSITY_GROUPS)},
                    "propensity_cutoffs": {"type": "array", "items": {"type": "number", "minimum": 0, "exclusiveMaximum": 1}, "description": "With plot propensity: the exposure cutoffs as quantiles of the positive exposures (0: any ligand on a neighbour) [default: the table's curve thresholds]"},
                    "propensity_curves": {"type": "string", "enum": ["aipw", "observed"], "description": "With plot propensity: smooth each group's doubly robust potential outcomes (aipw, default) or its observed responses"},
                    "propensity_receiver_type": {"type": "string", "description": "With plot propensity: only receivers of this cell type"},
                    "propensity_tsv": {"type": "string", "description": "With plot propensity: also write its curves as a TSV (cutoffs, quantiles, searched, group, curve, score, value, lo, hi, n, bandwidth)"},
                    "dose_scale": {"type": "string", "enum": ["log", "sqrt", "raw"], "description": format!("With plot dose: the dose's scale, along which it is drawn and smoothed: log (log(1 + dose)), sqrt (√dose) or raw [default: {}]", crate::util::cli::value_name(&crate::view::args::DoseScaleShown::default()))},
                    "dose_bins": {"type": "integer", "minimum": 0, "description": format!("With plot dose: dose bins of equal count drawn as points, 0 for none [default: {}]", crate::lr_activity::ligand_effect::dose_response::DOSE_BINS)},
                    "dose_min_dosed": {"type": "integer", "minimum": 1, "description": format!("With plot dose: the fewest dosed receivers a panel's curve is drawn for [default: {}]", crate::lr_activity::ligand_effect::dose_response::MIN_DOSED)},
                    "dose_communities": {"type": "string", "description": "With plot dose: a panel per link community beside the table's own, each fitted as pinto lra --link-community fits it (up to four at once, each holding its own copy of the tissue): all, or a comma-separated list"},
                    "dose_unadjusted": {"type": "boolean", "description": "With plot dose: draw the unadjusted curve, dashed [default: true]"},
                    "dose_density": {"type": "boolean", "description": "With plot dose: the marginal dose density, ticks at a sample of the dosed receivers' doses [default: true]"},
                    "dose_y_scale": {"type": "string", "enum": ["linear", "sqrt", "log1p"], "description": format!("With plot dose: the response axis's scale, the sign kept (sqrt: sign(y) sqrt|y|; log1p: sign(y) log(1 + |y|)); drawn only, nothing refitted [default: {}]", crate::util::cli::value_name(&crate::view::args::DoseYScale::default()))},
                    "dose_zero": {"type": "boolean", "description": format!("With plot dose: the mean with no dose as its own point at dose 0; without it, each panel's dose axis starts at its smallest dose and the mean is the dashed line alone, drawn where it falls on the axis the estimate sets [default: {}]", crate::view::dose_plot::DoseShow::default().zero)},
                    "dose_tsv": {"type": "string", "description": "With plot dose: also write its curves, points and bins as a TSV (scope, part, dose, value, lo, hi, n, dosed, capped, bandwidth, estimate)"},
                    "figure_size": {"type": "string", "description": "With plot: the figure's page, WxH with a unit (pt, cm, mm, in), e.g. 86x86pt or 3x3cm; the plot is laid out for it, square too. The PDF is all vector (paths and text) at that size; the PNG is it at 600 dpi and width is not read [default: 7 in wide, the plot's own shape]"},
                    "font_size": {"type": "number", "description": "With plot: the text's size in points, PDF and PNG alike [default: 8.1]"},
                    "title": {"type": "string", "description": "With plot: the title in place of the plot's own (which names the run and the pair); \"\" for none, its room given to the plot"},
                    "plot_background": {"type": "string", "description": "With plot: the page's fill in place of the theme's background: none (transparent in the PDF and the PNG), white, or #rrggbb. Hollow points are filled with it (white with none), and text and lines are inked to read on it (as on white with none) [default: the theme's background, light or dark as view_map theme set it]"},
                    "dose_estimate": {"type": "string", "enum": ["dr", "outcome", "ipw"], "description": "With plot dose: the estimate it draws, recorded as --lra-estimate: dr (doubly robust), outcome (the outcome model) or ipw (the weighted mean, Hajek) [default: view_lra's estimate when dr or ipw; dr when it is outcome, the list's default]"},
                    "outcomes": {"type": "string", "description": "TSV path: also write the drawn lra pair's receivers' potential outcomes, every estimate (cell, exposure, exposed, competent, observed, m0, m1, propensity, then y0, y1 and effect by dr, outcome and ipw, then pooled_m0, pooled_m1, individual and individual_smoothed: the outcome model averaged over its folds and each responder's individual effect, alone and as the map smooths it)"},
                },
                "additionalProperties": false,
            }), estimates_properties()),
        ),
    ]
}

/// `schema` with `more`'s properties added to its own.
fn with_properties(mut schema: Value, more: Value) -> Value {
    if let (Some(own), Value::Object(more)) = (schema["properties"].as_object_mut(), more) {
        own.extend(more);
    }
    schema
}

/// view_export's `plot: estimates` settings, each its `--estimates-*` flag:
/// apart from the rest of its schema, which in one `json!` passes the
/// macro's recursion limit.
fn estimates_properties() -> Value {
    use crate::util::cli::choices;
    use crate::view::args::EstimatesAxes;
    use crate::view::estimates::EstimateColumn;
    let columns = choices::<EstimateColumn>();
    json!({
        "estimates_tables": {"type": "array", "items": {"type": "string"}, "description": "With plot estimates: the contact-effect tables (parquet paths), a panel each, in this order [default: the run's]"},
        "estimates_x": {"type": "string", "enum": columns, "description": "With plot estimates: the estimate across [default: marginal_cor]"},
        "estimates_y": {"type": "string", "enum": columns, "description": "With plot estimates: the estimate up [default: effect_outcome]"},
        "estimates_panels": {"type": "string", "description": "With plot estimates: the panels' grid as COLSxROWS, e.g. 4x1 [default: as square as fits, wider than tall]"},
        "estimates_axes": {"type": "string", "enum": choices::<EstimatesAxes>(), "description": "With plot estimates: each panel's axes its own, or one range for all [default: panel]"},
        "estimates_diagonal": {"type": "boolean", "description": "With plot estimates: also draw the y = x diagonal; refused unless both estimates are on one scale"},
        "estimates_colours": {"type": "string", "description": "With plot estimates: the classes' colours as CLASS=#RRGGBB,... (both, y-only, x-only, neither); a class left out keeps its own"},
        "estimates_label_top_x": {"type": "integer", "minimum": 0, "description": "With plot estimates: label the N x-only pairs of smallest x p, and every pair tied with the Nth [default: 3]"},
        "estimates_tsv": {"type": "string", "description": "With plot estimates: also write every point as a TSV (table, panel, ligand, receptor, x_estimate, x, x_p, x_holm, y_estimate, y, y_p, y_holm, class, labelled, tied)"}
    })
}
