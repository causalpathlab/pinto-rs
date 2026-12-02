//! The text summaries printed after a run.

use super::scenarios::scenario_groups;
use super::Estimator;
use crate::lr_activity::ligand_effect::inference::Estimate;
use crate::lr_activity::ligand_effect::rows::{EffectRow, Moments};
use crate::lr_activity::ligand_effect::simulate::{GroupKind, GroupRole, SimRow, StratumRead};

/// Decimals to print a percent change and its interval with, from the
/// largest of them: two under a percent (whole percents would read +0% to
/// +0%), one under ten, none above.
fn percent_digits(pct: f64, lo: f64, hi: f64) -> usize {
    match pct.abs().max(lo.abs()).max(hi.abs()) {
        m if m < 1.0 => 2,
        m if m < 10.0 => 1,
        _ => 0,
    }
}

/// `x` percent at `d` decimals, signed; one that rounds to zero reads `+0`,
/// never `-0`.
fn signed_percent(x: f64, d: usize) -> String {
    let text = format!("{x:+.d$}");
    match text.strip_prefix('-') {
        Some(digits) if digits.chars().all(|c| c == '0' || c == '.') => format!("+{digits}%"),
        _ => format!("{text}%"),
    }
}

/// `s`, a number, without the trailing zeros of its decimals (nor a bare
/// point): `6.030` → `6.03`, `2.000` → `2`.
pub fn strip_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

/// A percent change and its 95% interval, as the summaries word them.
pub fn percent_text(pct: f64, lo: f64, hi: f64) -> String {
    let d = percent_digits(pct, lo, hi);
    let [l, h] = [lo, hi].map(|x| signed_percent(x, d));
    format!("{} (95% CI {l} to {h})", percent_short(pct, lo, hi))
}

/// A percent change alone, at the digits [`percent_text`] gives it; `—`
/// when it is not finite.
pub fn percent_short(pct: f64, lo: f64, hi: f64) -> String {
    if pct.is_finite() {
        signed_percent(pct, percent_digits(pct, lo, hi))
    } else {
        "—".into()
    }
}

/// The few lines a run ends with: how many pooled pairs have an estimate
/// by [`Estimator::default`], those with its smallest p, each line naming
/// the estimator, the table's path, and a pointer to `pinto lra simulate`
/// when this run has no simulation.
pub fn console_summary(rows: &[EffectRow], path: &str, power_check: Option<&str>) -> String {
    let estimator = Estimator::default();
    let pooled: Vec<PooledEffect> = rows
        .iter()
        .filter(|r| &*r.section == crate::lr_activity::ligand_effect::tissue::ALL_SECTIONS)
        .map(|r| PooledEffect::of_row(r, estimator))
        .collect();
    let ranked = rank_pooled(&pooled);
    let column = estimator.column();
    let mut out = format!(
        "lra: {} pairs, {} with an {column} estimate\n",
        pooled.len(),
        ranked.len()
    );
    let top: Vec<String> = ranked
        .iter()
        .take(5)
        .map(|r| {
            format!(
                "{}-{} {} p {:.1e}",
                r.ligand,
                r.receptor,
                percent_text(r.pct, r.pct_lo, r.pct_hi),
                r.p
            )
        })
        .collect();
    if !top.is_empty() {
        let first = format!("  smallest {column} p: ");
        out += &format!("{first}{}\n", top[..top.len().min(3)].join("; "));
        if top.len() > 3 {
            // the rest under the first
            let under = " ".repeat(first.len());
            out += &format!("{under}{}\n", top[3..].join("; "));
        }
    }
    out += &format!(
        "  table: {path} (effect_dr, effect_outcome, effect_ipw, effect_unadj side by side; \
         warnings name each estimator without an estimate and why)"
    );
    match power_check {
        Some(p) => out += &format!("\n  simulation: {p}"),
        None => {
            out += "\n  no simulation for this tissue yet: `pinto lra simulate` with the same \
                    input plants effects of known size here, to read lra's estimates against"
        }
    }
    out
}

/// An estimate of the planted region's row read against that region's
/// truths; NaN without a planted region. `vs_rest` shares them: nothing is
/// planted outside the region.
fn on_region(r: &SimRow, pick: fn(&StratumRead) -> Estimate) -> Read {
    against(
        r.planted_region()
            .map(|g| (pick(g), g.truth, g.truth_exposed)),
    )
}

/// An estimate against its truth and its truth among the exposed; NaN for
/// none.
fn against(read: Option<(Estimate, f64, f64)>) -> Read {
    let nan = f64::NAN;
    read.map_or((nan, nan, nan, nan), |(e, truth, truth_exposed)| {
        (e.theta, e.se, truth, truth_exposed)
    })
}

/// An estimate read against the pooled row's truths.
fn est(e: &Estimate, r: &SimRow) -> Read {
    (e.theta, e.se, r.truth(), r.truth_exposed())
}

/// (estimate, se, truth, truth among the exposed).
type Read = (f64, f64, f64, f64);
type View = fn(&SimRow) -> Read;

/// What a line of a scenario needs to be shown.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Always,
    /// A planted region's row.
    UnderRegion,
}

/// The lines pooling every run's group reads by their role
/// ([`GroupRole`]), each read on its effect's sign. A group line: its name
/// and the estimate it reads.
type GroupView = (&'static str, fn(&StratumRead) -> Estimate);

const GROUP_VIEWS: [GroupView; 2] = [("", |c| c.estimate()), ("_or", |c| c.outcome())];

/// The lines of a scenario, in print order, each with what it needs to be
/// shown.
const VIEWS: [(&str, View, Shown); 9] = [
    ("dr", |r| est(&r.estimate(), r), Shown::Always),
    (
        "region",
        |r| on_region(r, |g| g.estimate()),
        Shown::UnderRegion,
    ),
    (
        "vs_rest",
        |r| on_region(r, |g| g.row.effects.versus_rest),
        Shown::UnderRegion,
    ),
    ("unadj", |r| est(&r.unadj(), r), Shown::Always),
    ("ipw", |r| est(&r.ipw(), r), Shown::Always),
    ("outcome", |r| est(&r.outcome(), r), Shown::Always),
    ("section", |r| est(&r.steps()[0], r), Shown::Always),
    ("spatial", |r| est(&r.steps()[1], r), Shown::Always),
    ("identity", |r| est(&r.steps()[2], r), Shown::Always),
];

/// What the columns mean, and the column headings.
fn sim_legend() -> String {
    let mut out = String::from(
        "Numbers only, over the runs with an estimate: `estim` the share of runs with \
         one; `mean` the mean estimate and `truth` the mean truth (the realized effect \
         contrasted between the arms the estimator sees, averaged over thresholds by \
         its weights); `bias` mean estimate minus truth and `bias_x` minus the mean \
         effect among the truly exposed; `se` the mean SE and `sd` the estimates' \
         spread across runs; `ratio` mean estimate / mean effect among the exposed. \
         Every run's estimate, SE, p and truths are in the tables. \
         section/spatial/identity are the partial adjustments (the by-stratum \
         table's whole-tissue effect_dr_section, _spatial, _identity); `region` is the estimate on the \
         planted region's row and `vs_rest` the region minus the rest, both \
         against that region's truths. Under an effect planted in link \
         communities or cell types, every run is read on both kinds the input has, \
         each group fitted on its own as stratified lra fits it: `lc_` its link \
         communities, `type_` its receiver cell types (`_or` the outcome \
         regression), each read against the truths of its own arms and pooled by \
         role: `causal` the groups the effect was planted in, reached (some \
         competent receiver truly responds) and identifiable (a defined, nonzero \
         truth of the planted sign); `reached` the others some of whose receivers \
         respond (a cell type overlapping a causal link community, a community \
         sharing receivers with a causal one, or a group planted in and reached \
         whose truth is not identifiable: zero, undefined or of the other sign); \
         `untouched` those none of whose receivers respond (every group of a run \
         with no effect drawn). Each \
         causal read is taken on its planted sign and each reached one on its \
         truth's before pooling, so effects of both signs (--effect-sign-mix) do \
         not cancel.\n",
    );
    out += &format!(
        "  {:<15} {:>5}  {:>7} {:>7}  {:>7} {:>7}  {:>6} {:>6}  {:>6}\n",
        "", "estim", "mean", "truth", "bias", "bias_x", "se", "sd", "ratio"
    );
    out
}

/// A scenario's title line: runs and misclassified exposure.
fn scenario_title(key: &str, g: &[&SimRow]) -> String {
    let miscl = g.iter().map(|r| r.misclassified).sum::<f64>() / g.len() as f64;
    format!(
        "{key}: {} runs, misclassified exposure {miscl:.2}\n",
        g.len(),
    )
}

/// One estimator's line in a scenario: the share of runs with an estimate,
/// then over those, the mean estimate and truth, the bias against both
/// truths, the mean SE, the estimates' spread and the mean estimate over the
/// mean effect among the exposed.
fn view_line(name: &str, reads: &[Read]) -> String {
    let ok: Vec<Read> = reads
        .iter()
        .copied()
        .filter(|&(th, se, truth, _)| th.is_finite() && se.is_finite() && truth.is_finite())
        .collect();
    let estim = ok.len() as f64 / reads.len().max(1) as f64;
    if ok.is_empty() {
        return format!("  {name:<15} {estim:>5.2}  (not estimable)\n");
    }
    let mean = |f: fn(&Read) -> f64| -> f64 {
        let v: Vec<f64> = ok.iter().map(f).filter(|x| x.is_finite()).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let estimate = mean(|o| o.0);
    let truth = mean(|o| o.2);
    let exposed = mean(|o| o.3);
    let bias = mean(|o| o.0 - o.2);
    let bias_x = mean(|o| o.0 - o.3);
    let se = mean(|o| o.1);
    let sd = if ok.len() > 1 {
        let ss = ok.iter().map(|o| (o.0 - estimate).powi(2)).sum::<f64>();
        (ss / (ok.len() - 1) as f64).sqrt()
    } else {
        f64::NAN
    };
    let ratio = if exposed.is_finite() && exposed.abs() > 1e-12 {
        format!("{:.2}", estimate / exposed)
    } else {
        "-".to_string()
    };
    format!(
        "  {name:<15} {estim:>5.2}  {estimate:>+7.3} {truth:>+7.3}  {bias:>+7.3} {bias_x:>+7.3}  \
         {se:>6.3} {sd:>6.3}  {ratio:>6}\n"
    )
}

/// Per scenario: a title line (runs and misclassified exposure), then one
/// line each for the estimate, the unadjusted difference and the partial
/// adjustments, with their numbers ([`view_line`]). The planted region, if
/// any, goes by its name `planted`.
pub fn sim_summary(rows: &[SimRow], planted: Option<&str>) -> String {
    let mut out = sim_legend();
    for (key, idx) in scenario_groups(rows, |r| &r.scenario, planted) {
        let g: Vec<&SimRow> = idx.iter().map(|&i| &rows[i]).collect();
        out += &scenario_title(&key, &g);
        for (name, view, shown) in VIEWS {
            if shown == Shown::UnderRegion && g[0].scenario.region.is_none() {
                continue;
            }
            let reads: Vec<Read> = g.iter().map(|r| view(r)).collect();
            out += &view_line(name, &reads);
        }
        for kind in GroupKind::ALL {
            for role in GroupRole::ALL {
                for (suffix, pick) in GROUP_VIEWS {
                    let reads: Vec<Read> = g
                        .iter()
                        .flat_map(|r| kind.reads(r).filter(|c| c.role() == role))
                        .map(|c| {
                            // each read on the sign of the effect it carries
                            // (a causal one's planted sign, a reached one's
                            // truth's), so effects of both signs pool into
                            // bias and attenuation
                            let s = match role {
                                GroupRole::Causal => c.sign,
                                _ if c.truth < 0.0 => -1.0,
                                _ => 1.0,
                            };
                            let e = pick(c);
                            let aligned = Estimate {
                                theta: s * e.theta,
                                ..e
                            };
                            against(Some((aligned, s * c.truth, s * c.truth_exposed)))
                        })
                        .collect();
                    if reads.is_empty() {
                        continue;
                    }
                    let name = format!("{}_{}{suffix}", kind.prefix(), role.name());
                    out += &view_line(&name, &reads);
                }
            }
        }
    }
    out
}

/// A pooled row of `{out}.lra.parquet` as a summary reads it: one
/// estimator's competent effect, its p and percent change with its 95%
/// interval.
#[derive(Clone, Debug, PartialEq)]
pub struct PooledEffect {
    pub ligand: Box<str>,
    pub receptor: Box<str>,
    /// The estimator read, which the summary names.
    pub estimator: Estimator,
    pub effect: f64,
    pub p: f64,
    pub pct: f64,
    pub pct_lo: f64,
    pub pct_hi: f64,
}

impl PooledEffect {
    /// The row `r` as a summary reads it by `estimator`.
    pub fn of_row(r: &EffectRow, estimator: Estimator) -> Self {
        let e = estimator.of(&r.effects);
        let m = Moments::of(&e);
        Self {
            ligand: r.ligand.clone(),
            receptor: r.receptor.clone(),
            estimator,
            effect: e.theta,
            p: e.p(),
            pct: m.pct,
            pct_lo: m.pct_lo,
            pct_hi: m.pct_hi,
        }
    }
}

/// Whether a pooled row has an estimate by the estimator read: an effect
/// and its p. What the run summary, `run_lra` and `view_lra` all count.
pub fn has_estimate(effect: f64, p: f64) -> bool {
    effect.is_finite() && p.is_finite()
}

/// The pooled rows ranked as the run summary ranks them: those with an
/// estimate by the estimator read, by its p.
pub fn rank_pooled(rows: &[PooledEffect]) -> Vec<&PooledEffect> {
    let mut v: Vec<&PooledEffect> = rows
        .iter()
        .filter(|r| has_estimate(r.effect, r.p))
        .collect();
    v.sort_by(|a, b| a.p.total_cmp(&b.p));
    v
}
