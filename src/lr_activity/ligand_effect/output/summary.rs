//! The text summaries printed after a run.

use super::compare::{comparison, is_null, scenario_groups};
use crate::lr_activity::ligand_effect::inference::Estimate;
use crate::lr_activity::ligand_effect::rows::{EffectRow, Moments};
use crate::lr_activity::ligand_effect::simulate::{CommunityRead, RegionRead, SimRow};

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

/// The few lines a run ends with: how many pooled pairs have an estimate,
/// those with the smallest p, the table's path, and a
/// pointer to `pinto lra simulate` when this run has no power check.
pub fn console_summary(rows: &[EffectRow], path: &str, power_check: Option<&str>) -> String {
    let pooled: Vec<PooledEffect> = rows
        .iter()
        .filter(|r| &*r.section == crate::lr_activity::ligand_effect::tissue::ALL_SECTIONS)
        .map(PooledEffect::from)
        .collect();
    let ranked = rank_pooled(&pooled);
    let mut out = format!(
        "lra: {} pairs, {} with an estimate\n",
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
        let first = "  smallest p (outcome regression): ";
        out += &format!("{first}{}\n", top[..top.len().min(3)].join("; "));
        if top.len() > 3 {
            // the rest under the first
            let under = " ".repeat(first.len());
            out += &format!("{under}{}\n", top[3..].join("; "));
        }
    }
    out += &format!("  table: {path} (warnings say why a pair has no estimate)");
    match power_check {
        Some(p) => out += &format!("\n  power check: {p}"),
        None => {
            out += "\n  no power check for this tissue yet: run `pinto lra simulate` with the \
                    same input to see which effect sizes it can detect"
        }
    }
    out
}

/// The share of `v` that holds, or `-` for none to take it over.
fn share(v: &[bool]) -> String {
    if v.is_empty() {
        "-".into()
    } else {
        format!(
            "{:.2}",
            v.iter().filter(|&&b| b).count() as f64 / v.len() as f64
        )
    }
}

/// An estimate of the planted region's row read against that region's
/// truths; NaN without a planted region. `vs_rest` shares them: nothing is
/// planted outside the region.
fn on_region(r: &SimRow, pick: fn(&RegionRead) -> Estimate) -> Read {
    let nan = f64::NAN;
    r.region.as_ref().map_or((nan, nan, nan, nan, nan), |g| {
        let e = pick(g);
        (e.theta, e.se, e.crit(), g.truth, g.truth_exposed)
    })
}

/// An estimate of a link-community read (the planted community's, or with
/// `planted` false the other one's) against that read's truths; NaN without
/// a planted link community.
fn on_community(r: &SimRow, planted: bool, pick: fn(&CommunityRead) -> Estimate) -> Read {
    let nan = f64::NAN;
    r.link_communities
        .iter()
        .find(|c| c.planted == planted)
        .map_or((nan, nan, nan, nan, nan), |c| {
            let e = pick(c);
            (e.theta, e.se, e.crit(), c.truth, c.truth_exposed)
        })
}

/// An estimate read against the pooled row's truths.
fn est(e: &Estimate, r: &SimRow) -> Read {
    (e.theta, e.se, e.crit(), r.truth, r.truth_exposed)
}

/// (estimate, se, two-sided 5% critical value of its t reference, truth,
/// truth among the exposed).
type Read = (f64, f64, f64, f64, f64);
type View = fn(&SimRow) -> Read;

/// What a line of a scenario needs to be shown.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Always,
    /// A planted region's row.
    UnderRegion,
    /// A planted link community's reads.
    UnderLinkCommunity,
}

/// The lines of a scenario, in print order, each with what it needs to be
/// shown.
const VIEWS: [(&str, View, Shown); 13] = [
    ("dr", |r| est(&r.estimate, r), Shown::Always),
    (
        "region",
        |r| on_region(r, |g| g.estimate),
        Shown::UnderRegion,
    ),
    (
        "vs_rest",
        |r| on_region(r, |g| g.versus_rest),
        Shown::UnderRegion,
    ),
    (
        "planted_lc",
        |r| on_community(r, true, |c| c.estimate),
        Shown::UnderLinkCommunity,
    ),
    (
        "planted_lc_or",
        |r| on_community(r, true, |c| c.outcome),
        Shown::UnderLinkCommunity,
    ),
    (
        "other_lc",
        |r| on_community(r, false, |c| c.estimate),
        Shown::UnderLinkCommunity,
    ),
    (
        "other_lc_or",
        |r| on_community(r, false, |c| c.outcome),
        Shown::UnderLinkCommunity,
    ),
    ("unadj", |r| est(&r.unadj, r), Shown::Always),
    ("ipw", |r| est(&r.ipw, r), Shown::Always),
    ("outcome", |r| est(&r.outcome, r), Shown::Always),
    ("section", |r| est(&r.steps[0], r), Shown::Always),
    ("spatial", |r| est(&r.steps[1], r), Shown::Always),
    ("identity", |r| est(&r.steps[2], r), Shown::Always),
];

/// What the columns mean, and the column headings.
fn sim_legend() -> String {
    let mut out = String::from(
        "`truth` is the realized effect contrasted between the arms the estimator \
         sees, averaged over thresholds by its weights; `_x` columns use the mean \
         effect among the truly exposed. \
         `estim` is the share of runs with a reported estimate; `reject` the share \
         significant at 5%: type I error where nothing is planted, power elsewhere; `atten` mean estimate / mean effect among the \
         exposed under a planted effect. section/spatial/identity are the partial adjustments; `region` is the estimate on the planted region's row and `vs_rest` the region minus the rest, both against that region's truths; `planted_lc` and `other_lc` (`_or` the outcome regression) are the run read as --link-community reads the planted community and another one, each against the truths of its own arms (`reach`: other_lc's rejections under an effect planted elsewhere).\n",
    );
    out += &format!(
        "  {:<15} {:>5}  {:>7} {:>7}  {:>5} {:>7}  {:<6} {:>6}  {:>6}\n",
        "", "estim", "bias", "bias_x", "cover", "cover_x", "rate", "reject", "atten"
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

/// One estimator's line in a scenario: estimable share, bias and coverage
/// against both truths, rejection rate and attenuation.
fn view_line(name: &str, view: View, g: &[&SimRow], rate: &str) -> String {
    let null = rate != "power";
    let ok: Vec<(f64, f64, f64, f64, f64)> = g
        .iter()
        .filter_map(|r| {
            let (th, se, crit, truth, truth_x) = view(r);
            (th.is_finite() && se.is_finite() && crit.is_finite() && truth.is_finite())
                .then_some((th, se, truth, truth_x, crit))
        })
        .collect();
    let estim = ok.len() as f64 / g.len() as f64;
    if ok.is_empty() {
        return format!("  {name:<15} {estim:>5.2}  (not estimable)\n");
    }
    let n = ok.len() as f64;
    let bias = ok.iter().map(|o| o.0 - o.2).sum::<f64>() / n;
    let wv: Vec<f64> = ok
        .iter()
        .filter(|o| o.3.is_finite())
        .map(|o| o.0 - o.3)
        .collect();
    let bias_x = if wv.is_empty() {
        f64::NAN
    } else {
        wv.iter().sum::<f64>() / wv.len() as f64
    };
    let cover: Vec<bool> = ok.iter().map(|o| (o.0 - o.2).abs() <= o.4 * o.1).collect();
    let cover_x: Vec<bool> = ok
        .iter()
        .filter(|o| o.3.is_finite())
        .map(|o| (o.0 - o.3).abs() <= o.4 * o.1)
        .collect();
    let reject: Vec<bool> = ok.iter().map(|o| (o.0 / o.1).abs() > o.4).collect();
    let mean_exposed = ok.iter().map(|o| o.3).sum::<f64>() / n;
    let atten = if null || mean_exposed.is_nan() || mean_exposed.abs() < 1e-12 {
        "-".to_string()
    } else {
        format!(
            "{:.2}",
            ok.iter().map(|o| o.0).sum::<f64>() / n / mean_exposed
        )
    };
    format!(
        "  {name:<15} {estim:>5.2}  {bias:>+7.3} {bias_x:>+7.3}  {:>5} {:>7}  {:<6} {:>6}  {atten:>6}\n",
        share(&cover),
        share(&cover_x),
        rate,
        share(&reject),
    )
}

/// Per scenario: a title line (runs and misclassified exposure), then one
/// line each for the estimate, the unadjusted difference and the partial
/// adjustments, with estimable share, bias and coverage against both truths, rejection rate (type I error or power)
/// and, under a planted effect, attenuation. Then the comparison
/// ([`super::compare::comparison`]). The planted region, if any, goes by
/// its name `planted`.
pub fn sim_summary(rows: &[SimRow], planted: Option<&str>) -> String {
    let mut out = sim_legend();
    for (key, idx) in scenario_groups(rows, |r| &r.scenario, planted) {
        let g: Vec<&SimRow> = idx.iter().map(|&i| &rows[i]).collect();
        let null = is_null(&g[0].scenario);
        out += &scenario_title(&key, &g);
        for (name, view, shown) in VIEWS {
            let skip = match shown {
                Shown::Always => false,
                Shown::UnderRegion => g[0].scenario.region.is_none(),
                Shown::UnderLinkCommunity => g[0].link_communities.is_empty(),
            };
            if skip {
                continue;
            }
            // under a planted effect, nothing was planted through the other
            // community's links: its rejections are what reaches it
            let rate = match (null, name.starts_with("other_lc")) {
                (true, _) => "type I",
                (false, true) => "reach",
                (false, false) => "power",
            };
            out += &view_line(name, view, &g, rate);
        }
    }
    out.push_str(&comparison(rows, planted));
    out
}

/// A pooled row of `{out}.lra.parquet` as a summary reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct PooledEffect {
    pub ligand: Box<str>,
    pub receptor: Box<str>,
    /// The headline, the outcome regression's effect (`effect_outcome`),
    /// its p and percent change with its 95% interval.
    pub effect: f64,
    pub p: f64,
    pub pct: f64,
    pub pct_lo: f64,
    pub pct_hi: f64,
}

impl From<&EffectRow> for PooledEffect {
    fn from(r: &EffectRow) -> Self {
        let outcome = &r.effects.outcome;
        let m = Moments::of(outcome);
        Self {
            ligand: r.ligand.clone(),
            receptor: r.receptor.clone(),
            effect: outcome.theta,
            p: outcome.p(),
            pct: m.pct,
            pct_lo: m.pct_lo,
            pct_hi: m.pct_hi,
        }
    }
}

/// Whether a pooled row has an estimate: an effect and its p. What the run
/// summary, `run_lra` and `view_lra` all count.
pub fn has_estimate(effect: f64, p: f64) -> bool {
    effect.is_finite() && p.is_finite()
}

/// The pooled rows ranked as the run summary ranks them: those with an
/// estimate, by p.
pub fn rank_pooled(rows: &[PooledEffect]) -> Vec<&PooledEffect> {
    let mut v: Vec<&PooledEffect> = rows
        .iter()
        .filter(|r| has_estimate(r.effect, r.p))
        .collect();
    v.sort_by(|a, b| a.p.total_cmp(&b.p));
    v
}
