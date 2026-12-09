//! `--plot estimates`: two of a contact-effect table's estimates against
//! each other over all its pairs, a panel per table. Each panel's points
//! are its pooled rows (section `all`) with both p values; each estimate's
//! p is Holm-adjusted within the table, and a pair is classed by which of
//! the two pass. The pairs passing by y alone are labelled, and the x-only
//! pairs with the smallest x p, all of those tied at the cut.

use super::color::Rgb;
use crate::lr_activity::ligand_effect::output::PooledRow;

/// The family-wise level a Holm-adjusted p passes at.
pub const HOLM_LEVEL: f64 = 0.05;

/// The x-only pairs labelled by default, by their smallest x p.
pub const LABEL_TOP_X: usize = 3;

/// An estimate of a contact-effect table, with a p, that the plot can put
/// on an axis; named on the command line as its column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
#[value(rename_all = "snake_case")]
pub enum EstimateColumn {
    MarginalCor,
    EffectUnadj,
    EffectOutcome,
    EffectDr,
    EffectIpw,
    EffectDrIncompetent,
    EffectDrContrast,
    EffectDrVsRest,
    CellphonedbScore,
    SpatialdmMoranI,
    NichesContactScore,
    CoexpressionLogOdds,
    /// The field methods' response form (`--field-methods-read
    /// response`): each published statistic on the receivers' response
    /// program in the receptor's place, an adapted method.
    CellphonedbRespScore,
    SpatialdmRespMoranI,
    NichesRespContactScore,
    CoexpressionRespLogOdds,
}

/// What the plot needs to know of an estimate.
struct About {
    /// Its column in the table, and its p's.
    column: &'static str,
    p: &'static str,
    /// Its name in words, for its axis.
    words: &'static str,
    /// Its short name, for a class in the key: `{short} only`.
    short: &'static str,
    /// Whether it is a log rate ratio: two such share a diagonal.
    log_rate_ratio: bool,
}

impl EstimateColumn {
    fn about(self) -> About {
        use EstimateColumn::*;
        let (column, p, words, short, log_rate_ratio) = match self {
            MarginalCor => (
                "marginal_cor",
                "marginal_cor_p",
                "marginal correlation (unadjusted)",
                "marginal",
                false,
            ),
            EffectUnadj => (
                "effect_unadj",
                "effect_unadj_p",
                "unadjusted effect (log rate ratio)",
                "unadjusted",
                true,
            ),
            EffectOutcome => (
                "effect_outcome",
                "effect_outcome_p",
                "outcome regression effect (log rate ratio)",
                "outcome regression",
                true,
            ),
            EffectDr => (
                "effect_dr",
                "effect_dr_p",
                "doubly robust effect (log rate ratio)",
                "doubly robust",
                true,
            ),
            EffectIpw => (
                "effect_ipw",
                "effect_ipw_p",
                "weighted (IPW) effect (log rate ratio)",
                "weighted (IPW)",
                true,
            ),
            EffectDrIncompetent => (
                "effect_dr_incompetent",
                "effect_dr_incompetent_p",
                "doubly robust effect, receptor-negative (log rate ratio)",
                "receptor-negative",
                true,
            ),
            EffectDrContrast => (
                "effect_dr_contrast",
                "effect_dr_contrast_p",
                "doubly robust effect over receptor-negative (log rate ratio)",
                "over receptor-negative",
                true,
            ),
            EffectDrVsRest => (
                "effect_dr_vs_rest",
                "effect_dr_vs_rest_p",
                "doubly robust effect against the rest (log rate ratio)",
                "against the rest",
                true,
            ),
            CellphonedbScore => (
                "cellphonedb_score",
                "cellphonedb_p",
                "CellPhoneDB mean (type pair of smallest p)",
                "CellPhoneDB",
                false,
            ),
            SpatialdmMoranI => (
                "spatialdm_moran_i",
                "spatialdm_p",
                "SpatialDM global Moran's I",
                "SpatialDM",
                false,
            ),
            NichesContactScore => (
                "niches_contact_score",
                "niches_p",
                "NICHES neighbourhood-to-cell, receiver mean",
                "NICHES",
                false,
            ),
            CoexpressionLogOdds => (
                "coexpression_log_odds",
                "coexpression_p",
                "co-expression log odds (pinto's)",
                "co-expression",
                false,
            ),
            CellphonedbRespScore => (
                "cellphonedb_resp_score",
                "cellphonedb_resp_p",
                "CellPhoneDB-style score on the target program (adapted)",
                "CellPhoneDB on program",
                false,
            ),
            SpatialdmRespMoranI => (
                "spatialdm_resp_moran_i",
                "spatialdm_resp_p",
                "SpatialDM-style Moran's I on the target program (adapted)",
                "SpatialDM on program",
                false,
            ),
            NichesRespContactScore => (
                "niches_resp_contact_score",
                "niches_resp_p",
                "NICHES-style score on the target program (adapted)",
                "NICHES on program",
                false,
            ),
            CoexpressionRespLogOdds => (
                "coexpression_resp_log_odds",
                "coexpression_resp_p",
                "co-expression log odds on the target program (adapted)",
                "co-expression on program",
                false,
            ),
        };
        About {
            column,
            p,
            words,
            short,
            log_rate_ratio,
        }
    }

    /// Its column in the table.
    pub fn column(self) -> &'static str {
        self.about().column
    }

    /// Its p's column.
    pub fn p_column(self) -> &'static str {
        self.about().p
    }

    /// The same field method in its other form (the published one reading
    /// the receptor, the adapted one reading the response); `None` for
    /// lra's estimators.
    pub fn other_form(self) -> Option<Self> {
        use EstimateColumn::*;
        let pairs = [
            (CellphonedbScore, CellphonedbRespScore),
            (SpatialdmMoranI, SpatialdmRespMoranI),
            (NichesContactScore, NichesRespContactScore),
            (CoexpressionLogOdds, CoexpressionRespLogOdds),
        ];
        pairs.into_iter().find_map(|(a, b)| match self {
            s if s == a => Some(b),
            s if s == b => Some(a),
            _ => None,
        })
    }

    /// Whether it has a test: NICHES gives none, its p NaN on every row.
    pub fn has_test(self) -> bool {
        !matches!(
            self,
            Self::NichesContactScore | Self::NichesRespContactScore
        )
    }

    /// Its name in words, for its axis.
    pub fn words(self) -> &'static str {
        self.about().words
    }

    /// Its short name, for a class in the key: `{short} only`.
    pub fn short(self) -> &'static str {
        self.about().short
    }

    /// Whether `self` and `other` are on one scale, to share a diagonal.
    pub fn shares_scale(self, other: Self) -> bool {
        self == other || (self.about().log_rate_ratio && other.about().log_rate_ratio)
    }
}

/// A pair's class: which of the two estimates pass Holm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    Neither,
    XOnly,
    YOnly,
    Both,
}

impl Class {
    /// Drawn in this order, the most telling last.
    pub const ALL: [Class; 4] = [Class::Neither, Class::XOnly, Class::YOnly, Class::Both];

    /// Its name, as `--estimates-colours` and the table give it.
    pub fn key(self) -> &'static str {
        CLASS_INK_KEYS[self as usize]
    }

    fn of(x_passes: bool, y_passes: bool) -> Self {
        match (x_passes, y_passes) {
            (true, true) => Class::Both,
            (false, true) => Class::YOnly,
            (true, false) => Class::XOnly,
            (false, false) => Class::Neither,
        }
    }
}

/// The classes' colours: as asked, else these.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassInks(pub [Option<Rgb>; 4]);

/// The classes' names, in [`Class::ALL`]'s order (and their values').
pub const CLASS_INK_KEYS: [&str; 4] = ["neither", "x-only", "y-only", "both"];

impl std::str::FromStr for ClassInks {
    type Err = String;

    /// `NAME=#rrggbb,...`, a name of [`CLASS_INK_KEYS`] each.
    fn from_str(s: &str) -> Result<Self, String> {
        super::args::named_colours(s, &CLASS_INK_KEYS).map(|c| ClassInks(c.try_into().unwrap()))
    }
}

impl std::fmt::Display for ClassInks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&super::args::show_named_colours(&self.0, &CLASS_INK_KEYS))
    }
}

impl ClassInks {
    /// `class`'s colour.
    pub fn of(&self, class: Class) -> Rgb {
        let own = match class {
            Class::Neither => [0xcf, 0xcf, 0xcf],
            Class::XOnly => [0x7b, 0x32, 0x94],
            Class::YOnly => [0x01, 0x66, 0x5e],
            Class::Both => [0xe6, 0x61, 0x01],
        };
        self.0[class as usize].unwrap_or(own)
    }
}

/// One pair's point.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub ligand: Box<str>,
    pub receptor: Box<str>,
    pub x: f64,
    pub y: f64,
    pub x_p: f64,
    pub y_p: f64,
    /// The p values Holm-adjusted within the table.
    pub x_holm: f64,
    pub y_holm: f64,
    pub class: Class,
    pub labelled: bool,
    /// Labelled for its x p's tie with the last x-only pair that makes the
    /// cut, the tie running past it.
    pub tied: bool,
}

impl Point {
    /// `LIGAND→RECEPTOR`.
    pub fn label(&self) -> String {
        format!("{}→{}", self.ligand, self.receptor)
    }
}

/// One table's panel.
#[derive(Clone, Debug, PartialEq)]
pub struct Panel {
    /// The table's name (`link community K`).
    pub title: String,
    /// Its path, as given (the run's own as it records them).
    pub table: String,
    pub points: Vec<Point>,
}

/// The plot: its panels, in the order of their tables, and what is drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct EstimatesPlot {
    pub title: String,
    pub x: EstimateColumn,
    pub y: EstimateColumn,
    pub panels: Vec<Panel>,
    /// Columns and rows; [`grid`] by default.
    pub grid: (usize, usize),
    /// One axis range for every panel, else each its own.
    pub shared: bool,
    pub diagonal: bool,
    pub inks: ClassInks,
}

/// A grid for `n` panels: as square as can be, wider than tall.
pub fn grid(n: usize) -> (usize, usize) {
    let cols = (n.max(1) as f64).sqrt().ceil() as usize;
    (cols, n.max(1).div_ceil(cols))
}

/// Holm's step-down adjustment of `p` (as R's `p.adjust(p, "holm")`):
/// the k-th smallest p times the number not yet passed, kept from
/// falling, at most 1.
pub fn holm(p: &[f64]) -> Vec<f64> {
    let n = p.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let mut out = vec![f64::NAN; n];
    let mut run = 0f64;
    for (k, &i) in order.iter().enumerate() {
        run = run.max(((n - k) as f64 * p[i]).min(1.0));
        out[i] = run;
    }
    out
}

/// The points of one table's pooled rows with both p values: each
/// classed by Holm within the table, the y-only pairs labelled, and the
/// `top_x` x-only pairs of smallest x p, all of those tied with the last.
/// An estimate without a test (`tested` false for x, y; NICHES) is drawn
/// by its value, never significant.
pub fn points(
    rows: Vec<PooledRow<[f64; 4]>>,
    top_x: usize,
    (x_tested, y_tested): (bool, bool),
) -> Vec<Point> {
    let rows: Vec<_> = rows
        .into_iter()
        .filter(|(_, _, [x, x_p, y, y_p])| {
            !x.is_nan() && !y.is_nan() && !(x_tested && x_p.is_nan()) && !(y_tested && y_p.is_nan())
        })
        .collect();
    // an untested estimate's NaN p stays NaN, so never below the level
    let adjusted = |k: usize, tested: bool| {
        let p: Vec<f64> = rows.iter().map(|r| r.2[k]).collect();
        if tested {
            holm(&p)
        } else {
            p
        }
    };
    let (x_holm, y_holm) = (adjusted(1, x_tested), adjusted(3, y_tested));
    let mut out: Vec<Point> = rows
        .into_iter()
        .zip(x_holm.into_iter().zip(y_holm))
        .map(|((ligand, receptor, [x, x_p, y, y_p]), (xh, yh))| Point {
            ligand,
            receptor,
            x,
            y,
            x_p,
            y_p,
            x_holm: xh,
            y_holm: yh,
            class: Class::of(xh < HOLM_LEVEL, yh < HOLM_LEVEL),
            labelled: false,
            tied: false,
        })
        .collect();
    for p in out.iter_mut().filter(|p| p.class == Class::YOnly) {
        p.labelled = true;
    }
    let mut x_only: Vec<usize> = (0..out.len())
        .filter(|&i| out[i].class == Class::XOnly)
        .collect();
    x_only.sort_by(|&a, &b| out[a].x_p.total_cmp(&out[b].x_p));
    if top_x > 0 {
        // the cut: the top_x-th smallest x p, every x-only pair when fewer
        let cut = x_only.get(top_x - 1).map(|&i| out[i].x_p);
        let within: Vec<usize> = x_only
            .iter()
            .copied()
            .take_while(|&i| cut.is_none_or(|c| out[i].x_p <= c))
            .collect();
        let past = within.len() > top_x;
        for i in within {
            out[i].labelled = true;
            out[i].tied = past && Some(out[i].x_p) == cut;
        }
    }
    out
}

/// The pooled rows of the table at `path` (section `all`), with `x`'s and
/// `y`'s values and p: ligand, receptor and `[x, x_p, y, y_p]`.
pub fn read_rows(
    path: &str,
    x: EstimateColumn,
    y: EstimateColumn,
) -> anyhow::Result<Vec<PooledRow<[f64; 4]>>> {
    use crate::lr_activity::ligand_effect::output::read_pooled_columns;
    use anyhow::Context;
    let wanted = [x.column(), x.p_column(), y.column(), y.p_column()];
    // a field method's column in the form the table was not made with:
    // named with the one it holds
    let names = legume_numeric::matrix::parquet::peek_parquet_field_names(path)
        .with_context(|| format!("reading {path} as a contact-effect table (pinto lra)"))?;
    let has = |c: &str| names.iter().any(|n| &**n == c);
    for (c, other) in [x, y].map(|e| (e.column(), e.other_form())) {
        if let Some(other) = other
            .map(EstimateColumn::column)
            .filter(|o| !has(c) && has(o))
        {
            anyhow::bail!(
                "{path} has no {c}: its field methods were read in the other form \
                 (--field-methods-read); it holds {other}"
            );
        }
    }
    let rows = read_pooled_columns(path, &wanted)
        .with_context(|| format!("reading {path} as a contact-effect table (pinto lra)"))?;
    Ok(rows
        .into_iter()
        .map(|(l, r, v)| (l, r, [v[0], v[1], v[2], v[3]]))
        .collect())
}

/// The plot `e` asks for of `run`: a panel per table, in the order given
/// (the run's own when none are), each titled by its table's name.
pub fn plot_of(
    run: &super::data::Run,
    e: &super::pair_plot::EstimatesSettings,
) -> anyhow::Result<EstimatesPlot> {
    // each table, with its path as given (the run's as it records them)
    let (tables, given): (Vec<super::lra::TableRef>, Vec<String>) = match &e.tables {
        Some(paths) => paths
            .iter()
            .map(|p| {
                let p = p.trim();
                (
                    super::lra::TableRef::at(std::path::Path::new(p), run),
                    p.to_string(),
                )
            })
            .unzip(),
        None => run
            .tables()
            .into_iter()
            .map(|t| {
                let path = t.path.to_string_lossy().into_owned();
                (t, path)
            })
            .unzip(),
    };
    anyhow::ensure!(
        !tables.is_empty(),
        "--plot estimates: the run has no lra table; give --estimates-tables"
    );
    let grid = e.panels.unwrap_or_else(|| grid(tables.len()));
    anyhow::ensure!(
        grid.0 * grid.1 >= tables.len(),
        "--estimates-panels {}x{}: {} panels, for {} tables",
        grid.0,
        grid.1,
        grid.0 * grid.1,
        tables.len()
    );
    // each panel titled by its table's name, or its file's where two share one
    let labels: Vec<String> = tables.iter().map(super::lra::TableRef::label).collect();
    let title = |i: usize| {
        let t = &tables[i];
        let shared = labels.iter().filter(|l| **l == labels[i]).count() > 1;
        let stem = || t.path.file_stem().map(|s| s.to_string_lossy().into_owned());
        shared
            .then(stem)
            .flatten()
            .unwrap_or_else(|| labels[i].clone())
    };
    let panels = tables
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let rows = read_rows(&t.path.to_string_lossy(), e.x, e.y)?;
            Ok(Panel {
                title: title(i),
                table: given[i].clone(),
                points: points(rows, e.label_top_x, (e.x.has_test(), e.y.has_test())),
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(EstimatesPlot {
        title: format!("{} against {}: {}", e.y.short(), e.x.short(), run.name()),
        x: e.x,
        y: e.y,
        panels,
        grid,
        shared: e.axes == super::args::EstimatesAxes::Shared,
        diagonal: e.diagonal,
        inks: e.colours,
    })
}

/// Every point of `plot` as a table: its table, the pair, both estimates
/// and their p, Holm-adjusted too, its class, and whether it is labelled
/// and for a tie at the cut.
pub fn write_tsv(plot: &EstimatesPlot, path: &std::path::Path) -> anyhow::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "table\tpanel\tligand\treceptor\tx_estimate\tx\tx_p\tx_holm\ty_estimate\ty\ty_p\ty_holm\tclass\tlabelled\ttied"
    )?;
    let yes = |b: bool| if b { "yes" } else { "no" };
    for panel in &plot.panels {
        for p in &panel.points {
            writeln!(
                f,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                panel.table,
                panel.title,
                p.ligand,
                p.receptor,
                plot.x.column(),
                p.x,
                p.x_p,
                p.x_holm,
                plot.y.column(),
                p.y,
                p.y_p,
                p.y_holm,
                p.class.key(),
                yes(p.labelled),
                yes(p.tied),
            )?;
        }
    }
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(l: &str, r: &str, v: [f64; 4]) -> (Box<str>, Box<str>, [f64; 4]) {
        (l.into(), r.into(), v)
    }

    /// Holm by hand: sorted p 0.01, 0.02, 0.03, 0.5 times 4, 3, 2, 1,
    /// running maximum, at most 1; in the input's order.
    #[test]
    fn holm_is_the_step_down_maximum() {
        let got = holm(&[0.03, 0.01, 0.5, 0.02]);
        let want = [0.06, 0.04, 0.5, 0.06];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-12, "{got:?}");
        }
        assert_eq!(holm(&[0.4, 0.9]), vec![0.8, 0.9]);
        assert_eq!(holm(&[0.6, 0.7]), vec![1.0, 1.0]);
    }

    /// Eleven pairs, one with a NaN p, left out before adjusting: Holm
    /// over the other ten.
    fn fixture() -> Vec<(Box<str>, Box<str>, [f64; 4])> {
        vec![
            row("GENE1", "GENE2", [0.5, 1e-4, 0.1, 1e-4]),  // both
            row("GENE3", "GENE4", [0.1, 0.5, -0.2, 1e-5]),  // y-only
            row("GENE5", "GENE6", [0.4, 1e-6, 0.0, 0.9]),   // x-only, 1st
            row("GENE5", "GENE7", [0.4, 1e-5, 0.0, 0.9]),   // x-only, 2nd
            row("GENE8", "GENE9", [0.3, 2e-4, 0.0, 0.9]),   // x-only, tied
            row("GENE8", "GENE10", [0.3, 2e-4, 0.0, 0.9]),  // x-only, tied
            row("GENE11", "GENE12", [0.2, 3e-4, 0.0, 0.9]), // x-only, 5th
            row("GENE13", "GENE14", [0.0, 0.2, 0.0, 0.2]),  // neither
            row("GENE15", "GENE16", [0.0, 0.02, 0.0, 0.9]), // neither: 7th, 0.02 x 4
            row("GENE17", "GENE18", [0.0, f64::NAN, 0.0, 0.1]),
            row("GENE19", "GENE20", [0.0, 0.3, 0.0, 0.3]), // neither
        ]
    }

    fn count(points: &[Point], c: Class) -> usize {
        points.iter().filter(|p| p.class == c).count()
    }

    #[test]
    fn classes_count_by_holm_within_the_table() {
        let ps = points(fixture(), 3, (true, true));
        assert_eq!(ps.len(), 10, "the NaN row is left out");
        assert_eq!(
            [Class::Both, Class::YOnly, Class::XOnly, Class::Neither].map(|c| count(&ps, c)),
            [1, 1, 5, 3]
        );
        let g15 = ps.iter().find(|p| &*p.ligand == "GENE15").unwrap();
        assert!((g15.x_holm - 0.08).abs() < 1e-12, "{}", g15.x_holm);
        assert_eq!(g15.class, Class::Neither);
    }

    /// Every y-only pair is labelled, and the x-only pairs of the N
    /// smallest x p; pairs tied at the Nth are all labelled and flagged,
    /// none other is.
    #[test]
    fn labels_take_the_top_x_and_every_tie_at_the_cut() {
        let labelled = |ps: &[Point]| -> Vec<String> {
            ps.iter().filter(|p| p.labelled).map(Point::label).collect()
        };
        let tied = |ps: &[Point]| -> Vec<String> {
            ps.iter().filter(|p| p.tied).map(Point::label).collect()
        };
        let ps = points(fixture(), 3, (true, true));
        assert_eq!(
            labelled(&ps),
            [
                "GENE3→GENE4",
                "GENE5→GENE6",
                "GENE5→GENE7",
                "GENE8→GENE9",
                "GENE8→GENE10"
            ]
        );
        assert_eq!(tied(&ps), ["GENE8→GENE9", "GENE8→GENE10"]);
        let ps = points(fixture(), 2, (true, true));
        assert_eq!(labelled(&ps), ["GENE3→GENE4", "GENE5→GENE6", "GENE5→GENE7"]);
        assert!(tied(&ps).is_empty());
        let ps = points(fixture(), 4, (true, true));
        assert_eq!(labelled(&ps).len(), 5);
        assert!(tied(&ps).is_empty(), "the tie fits in 4: no tie at the cut");
        let ps = points(fixture(), 0, (true, true));
        assert_eq!(labelled(&ps), ["GENE3→GENE4"]);
        let ps = points(fixture(), 50, (true, true));
        assert_eq!(labelled(&ps).len(), 6);
    }

    /// An estimate without a test (NICHES: its p NaN on every row) is drawn
    /// by its value: every row kept, each classed by the other estimate's
    /// p alone. A tested estimate's NaN p still leaves its row out.
    #[test]
    fn an_estimate_without_a_test_is_drawn_by_its_value() {
        let rows: Vec<_> = fixture()
            .into_iter()
            .map(|(l, r, [x, x_p, y, _])| (l, r, [x, x_p, y, f64::NAN]))
            .collect();
        let ps = points(rows, 3, (true, false));
        assert_eq!(ps.len(), 10, "only the row without an x p is left out");
        assert!(ps.iter().all(|p| p.y_holm.is_nan()));
        assert_eq!(count(&ps, Class::YOnly) + count(&ps, Class::Both), 0);
        assert_eq!(count(&ps, Class::XOnly), 6);
    }

    /// Each estimate is named on the command line as its column.
    #[test]
    fn an_estimate_is_named_as_its_column() {
        use clap::ValueEnum;
        for e in EstimateColumn::value_variants() {
            assert_eq!(crate::view::value_name(e), e.column());
        }
        assert!(EstimateColumn::EffectDr.shares_scale(EstimateColumn::EffectOutcome));
        assert!(!EstimateColumn::MarginalCor.shares_scale(EstimateColumn::EffectOutcome));
        assert!(EstimateColumn::MarginalCor.shares_scale(EstimateColumn::MarginalCor));
    }

    #[test]
    fn grid_is_as_square_as_fits() {
        assert_eq!(grid(1), (1, 1));
        assert_eq!(grid(4), (2, 2));
        assert_eq!(grid(5), (3, 2));
        assert_eq!(grid(12), (4, 3));
    }
}
