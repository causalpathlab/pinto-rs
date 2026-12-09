//! Reading the tables back, for the viewer and for `pinto run`.

use super::summary::PooledEffect;
use super::write::{refuse_q_value_columns, sim_cols, COEXPRESSION_LFDR_BEFORE_0_17_44};
use super::Estimator;
use crate::lr_activity::ligand_effect::field_methods::FieldMethodsForm;
use crate::lr_activity::ligand_effect::simulate::{
    Competence, Composition, ConfoundShape, ConfounderKind, Scenario,
};

/// The effect against one negative control: the effect minus the
/// control's (log rate ratio), and the two-sided p of that difference, so a
/// small p can also mean the effect falls short of the control; NaN for a
/// control that could not be checked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Control {
    pub over: f64,
    pub p: f64,
}

/// One negative control as the viewer reads it.
pub struct ControlSpec {
    /// Its name in the panel.
    pub short: &'static str,
    /// Its name for agents.
    pub key: &'static str,
    /// The columns of the effect minus it, and of that difference's p.
    pub column: &'static str,
    pub column_p: &'static str,
}

/// The negative controls of [`PairRow::controls`], in its order.
pub const CONTROLS: [ControlSpec; 1] = [ControlSpec {
    short: "receptor−",
    key: "receptor_negative",
    column: "effect_dr_contrast",
    column_p: "effect_dr_contrast_p",
}];

/// A pooled row of `{out}.lra.parquet` as the viewer lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct PairRow {
    pub ligand: Box<str>,
    pub receptor: Box<str>,
    /// `ligand` and `receptor` in upper case: what the list searches and
    /// sorts by.
    pub key: (Box<str>, Box<str>),
    pub warnings: Box<str>,
    /// Co-expression's local fdr (under the null fitted to the bulk), in
    /// the published form (reading the receptor) and in the response form
    /// (`coexpression_resp_lfdr`); `None` where the table does not hold
    /// that form (`--field-methods-read`).
    pub coexpression_lfdr: Option<f64>,
    pub coexpression_resp_lfdr: Option<f64>,
    /// The pair's own exposure threshold τ (`exposure_threshold`): the one
    /// the counts and the sensitivity fits read.
    pub threshold: f64,
    /// The threshold the average over thresholds leans on most, and its
    /// weight.
    pub tau_top: f64,
    pub tau_top_weight: f64,
    /// The effect against each negative control, in [`CONTROLS`] order.
    pub controls: [Control; 1],
    pub n_receivers: usize,
    pub n_competent: usize,
    pub n_exposed: usize,
    /// The competent effect by each estimator, read alike from its column,
    /// `_se`, `_p`, `_lo` and `_hi`, its percent change and interval mapped
    /// from them: doubly robust (`effect_dr`), by the outcome regression
    /// alone (`effect_outcome`) and by overlap weights alone (`effect_ipw`),
    /// as the table holds them (NaN where it does not).
    pub dr: EstimateRead,
    pub outcome: EstimateRead,
    pub ipw: EstimateRead,
}

/// One estimate of a pair's competent effect (a log rate ratio), its SE,
/// p and 95% interval, and the same as a percent change, `exp(x) − 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EstimateRead {
    pub effect: f64,
    pub se: f64,
    pub p: f64,
    pub pct: f64,
    pub pct_lo: f64,
    pub pct_hi: f64,
}

impl EstimateRead {
    /// No estimate: what a table without the column gives.
    #[cfg(test)]
    pub const NOT_READ: EstimateRead = EstimateRead {
        effect: f64::NAN,
        se: f64::NAN,
        p: f64::NAN,
        pct: f64::NAN,
        pct_lo: f64::NAN,
        pct_hi: f64::NAN,
    };

    /// From a log rate ratio `effect` with its SE, p and interval.
    fn of_log_ratio(effect: f64, se: f64, p: f64, (lo, hi): (f64, f64)) -> Self {
        use crate::lr_activity::ligand_effect::rows::percent_change;
        Self {
            effect,
            se,
            p,
            pct: percent_change(effect),
            pct_lo: percent_change(lo),
            pct_hi: percent_change(hi),
        }
    }
}

impl PairRow {
    /// `LIGAND:RECEPTOR`.
    pub fn name(&self) -> String {
        format!("{}:{}", self.ligand, self.receptor)
    }

    /// The estimate `estimator` reads.
    pub fn estimate(&self, estimator: Estimator) -> EstimateRead {
        match estimator {
            Estimator::Dr => self.dr,
            Estimator::Outcome => self.outcome,
            Estimator::Ipw => self.ipw,
        }
    }

    /// The row as a summary reads it by `estimator`.
    pub fn pooled_effect(&self, estimator: Estimator) -> PooledEffect {
        let e = self.estimate(estimator);
        PooledEffect {
            ligand: self.ligand.clone(),
            receptor: self.receptor.clone(),
            estimator,
            effect: e.effect,
            p: e.p,
            pct: e.pct,
            pct_lo: e.pct_lo,
            pct_hi: e.pct_hi,
        }
    }
}

/// The pooled rows of a contact-effect table, in table order, and which
/// pairs co-expression's local fdr was fitted over (its `q_scope`: [`super::Q_SCOPE_ALL`],
/// or a `--only` subset's words).
pub fn read_pair_rows(path: &str) -> anyhow::Result<(Vec<PairRow>, Box<str>)> {
    use legume_numeric::matrix::parquet::read_table_columns;
    let strings = ["section", "ligand", "receptor", "warnings", "q_scope"];
    let names = legume_numeric::matrix::parquet::peek_parquet_field_names(path)?;
    refuse_q_value_columns(names.iter().map(|n| &**n))?;
    let numbers = [
        "exposure_threshold",
        "n_receivers",
        "n_competent",
        "n_exposed",
        "tau_top",
        "tau_top_weight",
    ];
    // the controls' columns follow the named ones, tau_top's two last
    let n = numbers.len();
    let numbers: Vec<&str> = numbers
        .into_iter()
        .chain(CONTROLS.iter().flat_map(|c| [c.column, c.column_p]))
        .collect();
    let (s, mut x) = read_table_columns(path, &strings, &numbers)?;
    // each form's co-expression lfdr where the table holds it (a table
    // before 0.17.44 names the receptor's as it was)
    let has = |c: &str| names.iter().any(|n| &**n == c);
    let receptor_name = ["coexpression_lfdr", COEXPRESSION_LFDR_BEFORE_0_17_44]
        .into_iter()
        .find(|c| has(c));
    let response_name =
        Some(FieldMethodsForm::Response.column("coexpression_lfdr")).filter(|c| has(c));
    // every estimator alike, each with its SE, p and interval, read where
    // the table has them, and those lfdr
    const READ: [Estimator; 3] = [Estimator::Dr, Estimator::Outcome, Estimator::Ipw];
    const SUFFIXES: [&str; 5] = ["", "_se", "_p", "_lo", "_hi"];
    let estimator_columns: Vec<String> = READ
        .iter()
        .flat_map(|e| SUFFIXES.map(|s| format!("{}{s}", e.column())))
        .collect();
    let present: Vec<&str> = (estimator_columns.iter())
        .map(String::as_str)
        .filter(|c| has(c))
        .chain(receptor_name)
        .chain(response_name.as_deref())
        .collect();
    let (_, estimates) = read_table_columns(path, &[], &present)?;
    let column = |c: Option<&str>| {
        let at = present.iter().position(|p| Some(*p) == c)?;
        Some(&estimates[at])
    };
    let (receptor_lfdr, response_lfdr) = (column(receptor_name), column(response_name.as_deref()));
    // each estimator column's place among those read, once: none where absent
    let read_at: Vec<Option<usize>> = estimator_columns
        .iter()
        .map(|c| present.iter().position(|p| p == c))
        .collect();
    let estimate = |e: Estimator, i: usize| {
        let first = SUFFIXES.len() * READ.iter().position(|&p| p == e).expect("an estimator");
        let value = |k: usize| read_at[first + k].map_or(f64::NAN, |at| estimates[at][i]);
        EstimateRead::of_log_ratio(value(0), value(1), value(2), (value(3), value(4)))
    };
    let q_scope = s[4]
        .first()
        .cloned()
        .unwrap_or_else(|| super::Q_SCOPE_ALL.into());
    // Each control's difference and its p, after tau_top and its weight.
    let controls = x.split_off(n);
    let controls: Vec<&[Vec<f64>]> = controls.chunks(2).collect();
    let (tau_top, tau_top_weight) = (&x[n - 2], &x[n - 1]);
    let count = |v: f64| {
        if v.is_finite() && v > 0. {
            v as usize
        } else {
            0
        }
    };
    let rows = (0..s[0].len())
        .filter(|&i| &*s[0][i] == crate::lr_activity::ligand_effect::tissue::ALL_SECTIONS)
        .map(|i| PairRow {
            ligand: s[1][i].clone(),
            receptor: s[2][i].clone(),
            key: (s[1][i].to_uppercase().into(), s[2][i].to_uppercase().into()),
            warnings: s[3][i].clone(),
            coexpression_lfdr: receptor_lfdr.map(|v| v[i]),
            coexpression_resp_lfdr: response_lfdr.map(|v| v[i]),
            threshold: x[0][i],
            n_receivers: count(x[1][i]),
            n_competent: count(x[2][i]),
            n_exposed: count(x[3][i]),
            tau_top: tau_top[i],
            tau_top_weight: tau_top_weight[i],
            controls: std::array::from_fn(|c| Control {
                over: controls[c][0][i],
                p: controls[c][1][i],
            }),
            dr: estimate(Estimator::Dr, i),
            outcome: estimate(Estimator::Outcome, i),
            ipw: estimate(Estimator::Ipw, i),
        })
        .collect();
    Ok((rows, q_scope))
}

/// A pooled row as read: its ligand, its receptor, and its values.
pub type PooledRow<T> = (Box<str>, Box<str>, T);

/// The pooled rows of a contact-effect table (section `all`), in table
/// order: each one's ligand, receptor and the `numbers` columns' values.
pub fn read_pooled_columns(
    path: &str,
    numbers: &[&str],
) -> anyhow::Result<Vec<PooledRow<Vec<f64>>>> {
    use legume_numeric::matrix::parquet::read_table_columns;
    let (s, v) = read_table_columns(path, &["section", "ligand", "receptor"], numbers)?;
    Ok((0..s[0].len())
        .filter(|&i| &*s[0][i] == crate::lr_activity::ligand_effect::tissue::ALL_SECTIONS)
        .map(|i| {
            (
                s[1][i].clone(),
                s[2][i].clone(),
                v.iter().map(|c| c[i]).collect(),
            )
        })
        .collect())
}

/// The pooled rows of `{out}.lra.parquet` (section `all`) as a summary
/// reads them by `estimator`, in table order.
pub fn read_pooled_effects(path: &str, estimator: Estimator) -> anyhow::Result<Vec<PooledEffect>> {
    Ok(read_pair_rows(path)?
        .0
        .iter()
        .map(|r| r.pooled_effect(estimator))
        .collect())
}

/// One point of a pair's effects at its exposure thresholds, as
/// `{out}.lra.thresholds.parquet` holds it (log rate ratios): the doubly
/// robust effect with its pointwise interval and simultaneous band, and the
/// outcome regression's with its interval (NaN from an older run's
/// `.lra.curve.parquet`, which has the doubly robust one alone).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveRow {
    pub tau: f64,
    pub quantile: f64,
    pub effect: f64,
    pub lo: f64,
    pub hi: f64,
    pub band_lo: f64,
    pub band_hi: f64,
    pub outcome: f64,
    pub outcome_lo: f64,
    pub outcome_hi: f64,
}

impl CurveRow {
    /// The point by `estimator`: its effect and pointwise interval, and the
    /// simultaneous band, which is the doubly robust one's alone (NaN for
    /// the others); NaN for an estimate the table does not hold (IPW).
    pub fn by(&self, estimator: Estimator) -> CurveRow {
        let nan = (f64::NAN, f64::NAN, f64::NAN);
        let (effect, lo, hi) = match estimator {
            Estimator::Dr => return *self,
            Estimator::Outcome => (self.outcome, self.outcome_lo, self.outcome_hi),
            Estimator::Ipw => nan,
        };
        CurveRow {
            effect,
            lo,
            hi,
            band_lo: f64::NAN,
            band_hi: f64::NAN,
            ..*self
        }
    }
}

/// A pair's thresholds table rows `points` by the estimate `chosen`
/// ([`CurveRow::by`]), and the estimate they are by: the doubly robust one
/// where they hold none by `chosen` (an older run's curve table, or IPW) but
/// hold that.
pub fn curve_by(points: &[CurveRow], chosen: Estimator) -> (Estimator, Vec<CurveRow>) {
    let holds = |e: Estimator| points.iter().any(|p| p.by(e).effect.is_finite());
    let drawn = if holds(chosen) || !holds(Estimator::Dr) {
        chosen
    } else {
        Estimator::Dr
    };
    (drawn, points.iter().map(|p| p.by(drawn)).collect())
}

/// Each pair's thresholds table rows, by (ligand, receptor).
pub type Curves = std::collections::HashMap<(Box<str>, Box<str>), Vec<CurveRow>>;

/// The effects at each threshold in `path`: a thresholds table, or an
/// older run's curve table (the doubly robust effect alone, under its
/// older column names).
pub fn read_curves(path: &str) -> anyhow::Result<Curves> {
    use legume_numeric::matrix::parquet::{peek_parquet_field_names, read_table_columns};
    let names = peek_parquet_field_names(path)?;
    let thresholds = names.iter().any(|n| &**n == "effect_dr");
    let columns: &[&str] = if thresholds {
        &[
            "tau",
            "quantile",
            "effect_dr",
            "effect_dr_lo",
            "effect_dr_hi",
            "band_lo",
            "band_hi",
            "effect_outcome",
            "effect_outcome_lo",
            "effect_outcome_hi",
        ]
    } else {
        &[
            "tau", "quantile", "effect", "lo", "hi", "band_lo", "band_hi",
        ]
    };
    let (s, x) = read_table_columns(path, &["ligand", "receptor"], columns)?;
    let at = |k: usize, i: usize| x.get(k).map_or(f64::NAN, |c| c[i]);
    let mut out = Curves::default();
    for i in 0..s[0].len() {
        out.entry((s[0][i].clone(), s[1][i].clone()))
            .or_default()
            .push(CurveRow {
                tau: at(0, i),
                quantile: at(1, i),
                effect: at(2, i),
                lo: at(3, i),
                hi: at(4, i),
                band_lo: at(5, i),
                band_hi: at(6, i),
                outcome: at(7, i),
                outcome_lo: at(8, i),
                outcome_hi: at(9, i),
            });
    }
    Ok(out)
}

/// The number columns of `{out}.lra-simulate.parquet` read back.
const SIM_NUMBERS: [&str; 11] = {
    use sim_cols::*;
    [
        EFFECT_PVE,
        LIGAND_FIELD_PVE,
        RESPONSE_FIELD_PVE,
        SCALE,
        HETEROGENEOUS,
        MARKER,
        REP,
        ESTIMABLE,
        DOSE_RESPONSE,
        DOSE_MIDPOINT,
        DOSE_ORDER,
    ]
};

/// The table keeps f32: back to the value as written (0.3, not
/// 0.30000001), so a scenario reads as the run's summary words it.
fn as_written(v: f64) -> f64 {
    let v = v as f32;
    v.to_string().parse().unwrap_or(f64::from(v))
}

/// `{out}.lra-simulate.parquet` as read: confounder and shape,
/// [`SIM_NUMBERS`] and `region`, and the columns of later keys where the
/// table has them.
struct SimTable<'p> {
    path: &'p str,
    /// The string columns the table has, by name.
    strings: Vec<(&'static str, Vec<Box<str>>)>,
    /// The number columns the table has, by name.
    numbers: Vec<(&'static str, Vec<f64>)>,
}

impl<'p> SimTable<'p> {
    /// The table at `path`, in one read. A table from an earlier version
    /// lacks columns read here and is refused.
    fn read(path: &'p str) -> anyhow::Result<Self> {
        use anyhow::Context;
        use sim_cols::*;
        // the later keys' columns where the table has them (a table before
        // a key reads as its default)
        let fields =
            legume_numeric::matrix::parquet::peek_parquet_field_names(path).unwrap_or_default();
        let with = |required: &[&'static str], later: &[&'static str]| -> Vec<&'static str> {
            let has = |c: &&str| fields.iter().any(|n| &**n == *c);
            let later = later.iter().copied().filter(has);
            required.iter().copied().chain(later).collect()
        };
        let string_names = with(&[CONFOUNDER, SHAPE], &[COMPOSITION, COMPETENCE]);
        let number_names = with(
            &[&SIM_NUMBERS[..], &[REGION]].concat(),
            &[RECEPTOR_EFFECT_PVE],
        );
        let (strings, numbers) =
            legume_numeric::matrix::parquet::read_table_columns(path, &string_names, &number_names)
                .with_context(|| {
                    format!("{path} is not a table this version of lra-simulate wrote")
                })?;
        Ok(Self {
            path,
            strings: string_names.into_iter().zip(strings).collect(),
            numbers: number_names.into_iter().zip(numbers).collect(),
        })
    }

    /// The number column `name`; `None` where the table lacks it.
    fn numbers(&self, name: &str) -> Option<&[f64]> {
        let found = self.numbers.iter().find(|(n, _)| *n == name);
        found.map(|(_, c)| c.as_slice())
    }

    /// Row `i`'s value of the string column `name`, parsed; `None` where
    /// the table lacks the column.
    fn parsed<T: std::str::FromStr<Err = anyhow::Error>>(
        &self,
        name: &str,
        i: usize,
    ) -> anyhow::Result<Option<T>> {
        let Some((_, column)) = self.strings.iter().find(|(n, _)| *n == name) else {
            return Ok(None);
        };
        let path = self.path;
        (column[i].parse().map(Some)).map_err(|e: anyhow::Error| anyhow::anyhow!("{path}: {e}"))
    }

    fn col(&self, name: &str) -> &[f64] {
        self.numbers(name).expect("a column read")
    }

    fn num(&self, name: &str, i: usize) -> f64 {
        as_written(self.col(name)[i])
    }

    fn flag(&self, name: &str, i: usize) -> bool {
        self.col(name)[i] != 0.0
    }

    /// Row `i`'s scenario.
    fn scenario(&self, i: usize) -> anyhow::Result<Scenario> {
        use sim_cols::*;
        let required = || anyhow::anyhow!("{}: a column read", self.path);
        let confounder: ConfounderKind = self.parsed(CONFOUNDER, i)?.ok_or_else(required)?;
        let shape: ConfoundShape = self.parsed(SHAPE, i)?.ok_or_else(required)?;
        let composition: Composition = self.parsed(COMPOSITION, i)?.unwrap_or_default();
        let competence: Competence = self.parsed(COMPETENCE, i)?.unwrap_or_default();
        let region = self.col(REGION)[i];
        Ok(Scenario {
            effect_pve: self.num(EFFECT_PVE, i),
            ligand_field_pve: self.num(LIGAND_FIELD_PVE, i),
            response_field_pve: self.num(RESPONSE_FIELD_PVE, i),
            scale: self.num(SCALE, i),
            confounder,
            shape,
            composition,
            receptor_effect_pve: self
                .numbers(RECEPTOR_EFFECT_PVE)
                .map_or(0.0, |c| as_written(c[i])),
            competence,
            heterogeneous: self.flag(HETEROGENEOUS, i),
            marker: self.flag(MARKER, i),
            rep: self.col(REP)[i] as usize,
            dose_response: self.flag(DOSE_RESPONSE, i),
            dose_midpoint: self.num(DOSE_MIDPOINT, i),
            dose_order: self.col(DOSE_ORDER)[i] as i32,
            region: region.is_finite().then_some(region as u32),
            // the table keeps no noise of its own: a row reads as its PVE's
            noise_effect_pve: None,
            withheld_receptor_effect_pve: None,
        })
    }

    /// Row `i` as a run.
    fn run(&self, i: usize) -> anyhow::Result<SimRun> {
        let scenario = self.scenario(i)?;
        Ok(SimRun {
            scenario,
            estimable: self.flag(sim_cols::ESTIMABLE, i),
        })
    }
}

/// One run of `{out}.lra-simulate.parquet`: its scenario, and whether its
/// estimate was reported.
#[derive(Clone, Copy, Debug)]
pub struct SimRun {
    pub scenario: Scenario,
    pub estimable: bool,
}

/// The region the runs of `{out}.lra-simulate.parquet` were planted in, by
/// name; `None` where they were planted everywhere.
pub fn read_planted_region(path: &str) -> Option<Box<str>> {
    let (mut s, _) =
        legume_numeric::matrix::parquet::read_table_columns(path, &[sim_cols::PLANTED_REGION], &[])
            .ok()?;
    s.pop()?.into_iter().find(|n| !n.is_empty())
}

/// The runs of `{out}.lra-simulate.parquet`, each column by its name
/// ([`super::sim_cols`]).
pub fn read_sim_runs(path: &str) -> anyhow::Result<Vec<SimRun>> {
    let table = SimTable::read(path)?;
    (0..table.col(sim_cols::REGION).len())
        .map(|i| table.run(i))
        .collect()
}

/// One group's runs at one effect size in a simulation's table of stratum
/// reads ([`super::write_sim_strata`]), per role
/// ([`crate::lr_activity::ligand_effect::simulate::GroupRole`], indexed as
/// `GroupRole::ALL`): how many runs read it in that role with a doubly
/// robust estimate, their mean estimate and mean truth, each read on its
/// effect's sign as the summary pools them. Numbers only; no call.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupNumbers {
    pub effect_pve: f64,
    pub group: Box<str>,
    pub runs: [usize; 3],
    pub mean_estimate: [f64; 3],
    pub mean_truth: [f64; 3],
}

/// Each group's [`GroupNumbers`] at each effect size, for each kind of
/// stratum the table of stratum reads at `path` has (cell types, link
/// communities), by effect size then group; the table read once. The whole
/// tissue's and the planted region's lines (`link_community` `all`,
/// `receiver_type` `*`) are no group's, and are left out.
pub fn read_group_numbers(
    path: &str,
) -> anyhow::Result<
    Vec<(
        crate::lr_activity::ligand_effect::simulate::GroupKind,
        Vec<GroupNumbers>,
    )>,
> {
    use crate::lr_activity::ligand_effect::simulate::{GroupKind, GroupRole};
    use anyhow::Context;
    let numbers_of = [
        sim_cols::EFFECT_PVE,
        "effect_dr",
        "effect_dr_se",
        "truth",
        "sign",
    ];
    let keys = GroupKind::ALL.map(|kind| kind.stratum_column().0);
    let strings_of = ["role", keys[0], keys[1]];
    let (strings, numbers) =
        legume_numeric::matrix::parquet::read_table_columns(path, &strings_of, &numbers_of)
            .with_context(|| format!("{path} is not a table this version of lra-simulate wrote"))?;
    let mut kinds = Vec::new();
    for (axis, kind) in GroupKind::ALL.into_iter().enumerate() {
        // a stratum of another kind (or the whole tissue, or the planted
        // region) reads `not_one` here
        let (key, not_one) = (&strings[1 + axis], kind.stratum_column().1);
        let mut out: Vec<GroupNumbers> = Vec::new();
        for (i, role) in strings[0].iter().enumerate() {
            if &*key[i] == not_one {
                continue;
            }
            let Some(r) = GroupRole::ALL.iter().position(|g| g.name() == &**role) else {
                continue;
            };
            let (pve, estimate, se, truth) =
                (numbers[0][i], numbers[1][i], numbers[2][i], numbers[3][i]);
            // a read without an estimate (a fit that failed) is left out
            if !(estimate.is_finite() && se.is_finite()) {
                continue;
            }
            // on its effect's sign: a causal read's planted one, another's
            // truth's, so effects of both signs do not cancel
            let sign = match GroupRole::ALL[r] {
                GroupRole::Causal => numbers[4][i],
                _ if truth < 0.0 => -1.0,
                _ => 1.0,
            };
            let k = match out
                .iter()
                .position(|g| g.effect_pve == pve && g.group == key[i])
            {
                Some(k) => k,
                None => {
                    out.push(GroupNumbers {
                        effect_pve: pve,
                        group: key[i].clone(),
                        runs: [0; 3],
                        mean_estimate: [0.0; 3],
                        mean_truth: [0.0; 3],
                    });
                    out.len() - 1
                }
            };
            // sums here, means below
            out[k].runs[r] += 1;
            out[k].mean_estimate[r] += sign * estimate;
            out[k].mean_truth[r] += sign * truth;
        }
        for g in &mut out {
            for r in 0..GroupRole::ALL.len() {
                let n = g.runs[r] as f64;
                g.mean_estimate[r] /= n;
                g.mean_truth[r] /= n;
            }
        }
        out.sort_by(|a, b| {
            let numeric = |g: &GroupNumbers| g.group.parse::<f64>().ok();
            a.effect_pve
                .total_cmp(&b.effect_pve)
                .then_with(|| match (numeric(a), numeric(b)) {
                    (Some(x), Some(y)) => x.total_cmp(&y),
                    _ => a.group.cmp(&b.group),
                })
        });
        if !out.is_empty() {
            kinds.push((kind, out));
        }
    }
    Ok(kinds)
}
