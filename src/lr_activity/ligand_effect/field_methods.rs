//! The accepted field methods for a ligand–receptor pair, estimated on the
//! same stratum as lra's own estimators and written to the same table line.
//!
//! Terms, used in these senses only:
//! - **cell**: one segmented cell (or spot) of the tissue;
//! - **receiver**: a cell whose response program is modelled;
//! - **sender**: a cell in contact with a receiver;
//! - **stratum** ([`Stratum`]): the receivers one estimate is made on, and
//!   the contacts their exposure is read through: the whole tissue, a
//!   section, a region, a link community, a receiver cell type, or a sender
//!   type → receiver type pair;
//! - **table line**: one ligand–receptor pair on one stratum, holding every
//!   method's [`MethodResult`].
//!
//! None adjusts for a confounder; each asks whether the pair interacts, with
//! a one-sided p (more co-expression than chance). They read the counts the
//! estimator reads: the detected (possibly shifted) ligand and the
//! receptor, as depth-normalized `log1p(x / sf)` (detection for the
//! co-expression log odds). They read every receiver of the stratum, as
//! their published definitions do, where lra's estimators read its
//! receptor-competent receivers. The stratum's **cells**
//! ([`cells_of`]) are its receivers and the senders in contact with
//! them through its contacts: every cell for the whole tissue. Every p is
//! analytic, so reading them costs one pass over the stratum's cells and
//! contacts: the cell-type test, Moran's I and the contact score from their
//! permutation nulls' moments, the co-expression log odds on t from its
//! tile-clustered SE.
//!
//! - **Cell-type test** (CellPhoneDB v2, Efremova et al. 2020; CellChat,
//!   Jin et al. 2021): the score of sender type A and receiver type B is
//!   CellChat's law-of-mass-action product, mean ligand in A × mean
//!   receptor in B, tested where the ligand is detected in at least
//!   [`MIN_DETECTED`] of A and the receptor in as many of B (CellPhoneDB's
//!   threshold). Null: cell-type labels permuted among the stratum's cells.
//!   Each type pair's p is the normal tail at its score's z, from the
//!   null's exact mean and a normal-theory variance of the product of the
//!   two type means (whose own variances and covariance are exact,
//!   [`type_pair_z`]); a pair whose null cannot move has p = 1. The
//!   stratum's result is its most significant pair's score and p,
//!   Bonferroni-corrected over the tested pairs. A sender type → receiver
//!   type stratum tests its own pair alone, a receiver type (a cell-type
//!   stratum or a `type:X` line) every sender type into it. Types are the
//!   run's ([`TypeLabels::of`]), else the identity bins' leading bits;
//!   `unassigned` cells are permuted but never tested.
//! - **Bivariate Moran's I** (SpatialDM, Li et al. 2023): the global
//!   bivariate Moran's I of ligand in senders and receptor in the stratum's
//!   receivers over the row-standardized contacts, on the correlation scale
//!   ([`moran_and_contact_score`]; SpatialDM's
//!   `I = (n / S0) Σ_ij w_ij L̃_i R̃_j / √(Σ L̃² Σ R̃²)` on the whole tissue).
//!   Null: ligand permuted among the stratum's cells within each section;
//!   its p is SpatialDM's z-score test on the null's exact moments
//!   ([`within_section_z`]).
//! - **Contact score** (NICHES, Raredon et al. 2022; COMMOT, Cang et al.
//!   2023, without its optimal transport): `Σ_contacts L_i R_j` to the
//!   stratum's receivers, the same null and test.
//! - **Co-expression log odds** ([`coexpression`]): the Jeffreys log odds of
//!   ligand detected in the sender and receptor detected in the receiver,
//!   its SE tile-clustered as every lra SE is, its p on t.

use super::contacts::Contacts;
use super::inference::{deletion_shift, t_upper_p, tile_deletion_sd, upper_normal_p, Estimate};
use super::tissue::Tissue;
use crate::lr_activity::edge_scores::jeffreys_log_odds;
use crate::lr_activity::input::UNASSIGNED;

/// Leading identity bits kept as cell types (at most `2^3 = 8` types).
const TYPE_BITS: usize = 3;

/// Least detection share of the ligand in the sender type and of the
/// receptor in the receiver type for a type pair to be tested
/// (CellPhoneDB's default threshold).
const MIN_DETECTED: f64 = 0.1;

/// A stratum, what every method of a table line is estimated on: its
/// receivers' rows (`receiver_rows`; every cell for the whole tissue), the
/// contacts their exposure is summed over
/// (`exposure_contacts`: the tissue's, or a link community's or cell-type
/// stratum's own), and for a cell-type stratum its (sender, receiver) type
/// codes, the sender `None` for any.
#[derive(Clone, Copy)]
pub struct Stratum<'a> {
    pub exposure_contacts: &'a Contacts,
    pub receiver_rows: &'a [u32],
    pub sender_receiver_type_pair: Option<(Option<u32>, u32)>,
}

/// What a cell is to a stratum ([`Stratum::roles`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CellRole {
    Outside,
    /// In contact with one of the stratum's receivers, not one itself.
    Sender,
    Receiver,
}

impl Stratum<'_> {
    /// Each of the tissue's `n` cells' role in the stratum: one of its
    /// receivers, a sender in contact with one through the exposure contacts,
    /// or outside it. One pass over the receivers' contacts.
    pub fn roles(&self, n: usize) -> Vec<CellRole> {
        let mut roles = vec![CellRole::Outside; n];
        for &r in self.receiver_rows {
            for &s in &self.exposure_contacts.adj[r as usize] {
                roles[s as usize] = CellRole::Sender;
            }
        }
        for &r in self.receiver_rows {
            roles[r as usize] = CellRole::Receiver;
        }
        roles
    }
}

/// The stratum's cells, those `roles` places in it, in row order: its
/// receivers and the senders in contact with them (every cell for the whole
/// tissue). The field methods' nulls move labels and ligand among these
/// cells alone.
pub(super) fn cells_of(roles: &[CellRole]) -> Vec<usize> {
    (roles.iter().enumerate())
        .filter(|(_, &role)| role != CellRole::Outside)
        .map(|(i, _)| i)
        .collect()
}

/// One method's result on one stratum: its statistic, its standard error and
/// that error's degrees of freedom where the method has them (NaN where
/// not: a method tested on its permutation null's moments has no sampling
/// SE, so NaN by definition), and its p value.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct MethodResult {
    pub statistic: f64,
    pub standard_error: f64,
    pub degrees_of_freedom: f64,
    pub p_value: f64,
}

/// An lra estimator's result: its estimate, its SE and df, and its two-sided
/// p on the t reference ([`Estimate::p`]).
impl From<Estimate> for MethodResult {
    fn from(e: Estimate) -> Self {
        Self {
            statistic: e.theta,
            standard_error: e.se,
            degrees_of_freedom: e.df,
            p_value: e.p(),
        }
    }
}

impl MethodResult {
    pub const NONE: Self = Self {
        statistic: f64::NAN,
        standard_error: f64::NAN,
        degrees_of_freedom: f64::NAN,
        p_value: f64::NAN,
    };

    /// A statistic with its p and no SE: a method whose p is a normal tail
    /// on its permutation null's moments (the cell-type test, Moran's I,
    /// the contact score), which has no sampling SE, so its SE and df are
    /// NaN by definition.
    fn statistic_and_p(statistic: f64, p_value: f64) -> Self {
        Self {
            statistic,
            p_value,
            ..Self::NONE
        }
    }
}

/// One pair's ligand and receptor as the field methods read them, once per
/// pair: depth-normalized `log1p(x / sf)` per cell (positive exactly where
/// the gene is detected).
pub struct PairExpression {
    pub ligand: Vec<f64>,
    pub receptor: Vec<f64>,
}

impl PairExpression {
    pub fn new(tissue: &Tissue, ligand_counts: &[f64], receptor_counts: &[f64]) -> Self {
        let sf = &tissue.size_factor;
        let log1p = |x: &[f64]| x.iter().zip(sf).map(|(c, s)| (c / s).ln_1p()).collect();
        Self {
            ligand: log1p(ligand_counts),
            receptor: log1p(receptor_counts),
        }
    }
}

/// The field methods' results on one stratum ([`field_method_results`]).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct FieldMethodResults {
    /// The cell-type test (`cellphonedb_*`): CellChat's law-of-mass-action
    /// score, mean ligand in the sender type × mean receptor in the
    /// receiver type (not CellPhoneDB's mean of the two means), under
    /// CellPhoneDB's cell-type label permutation and its 10% detection
    /// threshold. The score of the most significant tested sender type →
    /// receiver type pair, and that pair's p (a normal tail on the null's
    /// moments) Bonferroni-corrected over the tested pairs; SE and df NaN
    /// by definition.
    pub cellphonedb_celltype_test: MethodResult,
    /// Sender type × receiver type pairs the cell-type test tested.
    pub cellphonedb_type_pairs_tested: usize,
    /// SpatialDM bivariate Moran's I, its p a normal tail on its
    /// permutation null's moments; SE and df NaN by definition.
    pub spatialdm_bivariate_moran: MethodResult,
    /// NICHES/COMMOT contact co-expression score, its p a normal tail on
    /// its permutation null's moments; SE and df NaN by definition.
    pub niches_contact_score: MethodResult,
    /// Jeffreys co-expression log odds, with its tile-clustered SE and df.
    pub coexpression_log_odds: MethodResult,
}

impl FieldMethodResults {
    /// No method read: a null draw's line, which the null table does not
    /// hold them on ([`super::estimate::LinesFor::NullDraw`]), or a line
    /// built by hand in a test.
    pub const NONE: Self = Self {
        cellphonedb_celltype_test: MethodResult::NONE,
        cellphonedb_type_pairs_tested: 0,
        spatialdm_bivariate_moran: MethodResult::NONE,
        niches_contact_score: MethodResult::NONE,
        coexpression_log_odds: MethodResult::NONE,
    };
}

/// Every field method on one pair's `expression`, read on `stratum` with
/// the cell types `labels`, at the cost of the stratum's cells and contacts.
pub fn field_method_results(
    tissue: &Tissue,
    stratum: &Stratum<'_>,
    expression: &PairExpression,
    labels: &TypeLabels,
) -> FieldMethodResults {
    let (xl, xr) = (&expression.ligand[..], &expression.receptor[..]);
    let roles = stratum.roles(tissue.n());
    let cells = cells_of(&roles);
    let moments = Moments::over(&cells, xl, xr);
    let (cellphonedb_celltype_test, cellphonedb_type_pairs_tested) =
        cellphonedb_celltype_test(labels, stratum, (&cells, &moments), (xl, xr));
    let (spatialdm_bivariate_moran, niches_contact_score) =
        moran_and_contact_score(tissue, stratum, (&roles, &cells, &moments), (xl, xr));
    FieldMethodResults {
        cellphonedb_celltype_test,
        cellphonedb_type_pairs_tested,
        spatialdm_bivariate_moran,
        niches_contact_score,
        coexpression_log_odds: coexpression(tissue, stratum, expression),
    }
}

/// The cell types the cell-type test permutes: a code per cell, a name
/// per code, and which codes may be a tested sender or receiver type.
#[derive(Clone, Debug)]
pub struct TypeLabels<'a> {
    /// The tissue's own cell-type codes, borrowed; the identity bins', made.
    pub codes: std::borrow::Cow<'a, [u32]>,
    pub names: Vec<Box<str>>,
    pub testable: Vec<bool>,
}

impl<'a> TypeLabels<'a> {
    /// The benchmark's types: each cell's identity bin's [`TYPE_BITS`]
    /// leading bits, all `2^TYPE_BITS` of them testable.
    pub fn identity_bins(tissue: &Tissue) -> Self {
        let k = 1 << TYPE_BITS;
        let codes: Vec<u32> = (tissue.identity_bin.iter())
            .map(|&b| (b & (k - 1)) as u32)
            .collect();
        Self {
            codes: codes.into(),
            names: (0..k).map(|b| format!("bin{b}").into()).collect(),
            testable: vec![true; k],
        }
    }

    /// The run's cell types when it has any (`unassigned` never tested, so a
    /// run whose cells are all unassigned tests nothing), else
    /// [`TypeLabels::identity_bins`]. A cell-type stratum's and a `type:X`
    /// line's type codes are the run's, so they always name these types.
    pub fn of(tissue: &'a Tissue) -> Self {
        let Some(codes) = &tissue.cell_type else {
            return Self::identity_bins(tissue);
        };
        let k = codes.iter().max().map_or(0, |&c| c as usize + 1);
        let names: Vec<Box<str>> = (0..k.max(tissue.cell_type_names.len()))
            .map(|c| {
                tissue
                    .cell_type_names
                    .get(c)
                    .cloned()
                    .unwrap_or_else(|| c.to_string().into())
            })
            .collect();
        let testable: Vec<bool> = names.iter().map(|n| &**n != UNASSIGNED).collect();
        Self {
            codes: codes.as_slice().into(),
            names,
            testable,
        }
    }
}

// * Cell-type test

/// The cell-type test on the stratum's cells `cells` ([`cells_of`]) of
/// ligand and receptor moments `moments`, labels `labels` permuted among them: each tested type pair's score and
/// its p ([`type_pair_z`]). The stratum's result is the most significant
/// tested pair's score (the larger score among equal p) and its p,
/// Bonferroni-corrected over the tested pairs, and how many were tested. A
/// cell-type stratum, or a receiver type's line, tests its own pairs alone
/// ([`Stratum::sender_receiver_type_pair`]).
fn cellphonedb_celltype_test(
    labels: &TypeLabels<'_>,
    stratum: &Stratum<'_>,
    (cells, moments): (&[usize], &Moments),
    (xl, xr): (&[f64], &[f64]),
) -> (MethodResult, usize) {
    let k = labels.names.len();
    if cells.len() < 2 {
        return (MethodResult::NONE, 0);
    }
    // per type: cells, detections, sums; over the stratum's cells: moments of L and R
    let (mut size, mut dl, mut dr) = (vec![0usize; k], vec![0usize; k], vec![0usize; k]);
    let (mut sl, mut sr) = (vec![0.0; k], vec![0.0; k]);
    for &i in cells {
        let t = labels.codes[i] as usize;
        size[t] += 1;
        dl[t] += usize::from(xl[i] > 0.0);
        dr[t] += usize::from(xr[i] > 0.0);
        sl[t] += xl[i];
        sr[t] += xr[i];
    }
    let detected = |d: usize, t: usize| {
        labels.testable[t] && size[t] > 0 && d as f64 >= MIN_DETECTED * size[t] as f64
    };
    let in_pair = |a: usize, b: usize| {
        stratum
            .sender_receiver_type_pair
            .is_none_or(|(sender, receiver)| {
                b == receiver as usize && sender.is_none_or(|s| a == s as usize)
            })
    };
    // the most significant pair so far: its p and its score
    let (mut most, mut tested) = ((f64::INFINITY, f64::NEG_INFINITY), 0usize);
    for a in 0..k {
        for b in 0..k {
            if !(detected(dl[a], a) && detected(dr[b], b) && in_pair(a, b)) {
                continue;
            }
            let score = sl[a] / size[a] as f64 * sr[b] / size[b] as f64;
            let z = type_pair_z(moments, (size[a] as f64, size[b] as f64), a == b, score);
            // a null that cannot move (one type holding every cell) is a point
            // mass at the score: p = 1, as the permutations would give
            let p = if z.is_nan() { 1.0 } else { upper_normal_p(z) };
            if p < most.0 || (p == most.0 && score > most.1) {
                most = (p, score);
            }
            tested += 1;
        }
    }
    if tested == 0 {
        return (MethodResult::NONE, 0);
    }
    (
        MethodResult::statistic_and_p(most.1, (most.0 * tested as f64).min(1.0)),
        tested,
    )
}

/// Population moments of ligand and receptor over the cell-type test's
/// cells: their count, means, variances (over `n`) and covariance.
pub(super) struct Moments {
    n: f64,
    mean: (f64, f64),
    var: (f64, f64),
    cov: f64,
}

impl Moments {
    /// The moments of `xl` and `xr` over the cells `cells`.
    pub(super) fn over(cells: &[usize], xl: &[f64], xr: &[f64]) -> Self {
        let n = cells.len() as f64;
        let ml = cells.iter().map(|&i| xl[i]).sum::<f64>() / n;
        let mr = cells.iter().map(|&i| xr[i]).sum::<f64>() / n;
        let (mut vl, mut vr, mut cov) = (0.0, 0.0, 0.0);
        for &i in cells {
            let (a, b) = (xl[i] - ml, xr[i] - mr);
            vl += a * a;
            vr += b * b;
            cov += a * b;
        }
        Self {
            n,
            mean: (ml, mr),
            var: (vl / n, vr / n),
            cov: cov / n,
        }
    }
}

/// The z of a type pair's score `m̄_L(A) m̄_R(B)` under the labels
/// permuted among the cells (`a`, `b` the types' sizes, `same` whether A
/// is B). Each type's mean is a sample without replacement:
/// `Var m̄ = σ² / a · (n − a) / (n − 1)`; their covariance is
/// `−σ_LR / (n − 1)` for two types (disjoint samples) and
/// `σ_LR / a · (n − a) / (n − 1)` for one. The score's mean is exactly
/// `μ_L μ_R + cov`, its variance that of a product of jointly normal
/// means, `μ_L² σ_R² + μ_R² σ_L² + 2 μ_L μ_R σ_LR + σ_L² σ_R² + σ_LR²` in
/// the means' moments. NaN where nothing can move.
pub(super) fn type_pair_z(m: &Moments, (a, b): (f64, f64), same: bool, score: f64) -> f64 {
    let n = m.n;
    if n < 2.0 {
        return f64::NAN;
    }
    let shrink = |size: f64| (n - size) / (n - 1.0) / size;
    let (var_l, var_r) = (m.var.0 * shrink(a), m.var.1 * shrink(b));
    let cov = if same {
        m.cov * shrink(a)
    } else {
        -m.cov / (n - 1.0)
    };
    let (mu_l, mu_r) = m.mean;
    let mean = mu_l * mu_r + cov;
    let var = mu_l * mu_l * var_r
        + mu_r * mu_r * var_l
        + 2.0 * mu_l * mu_r * cov
        + var_l * var_r
        + cov * cov;
    if var > 0.0 {
        (score - mean) / var.sqrt()
    } else {
        f64::NAN
    }
}

// * Contact statistics

/// Moran's I and the contact score on `stratum`, whose cells are `cells`
/// ([`cells_of`]). Each is the ligand's dot product with a vector
/// fixed under the null (the stratum's receivers' row-standardized lag of
/// receptor; their receptor summed over contacts), and its p the upper tail
/// of the normal at its z under permutations of the ligand among the
/// stratum's cells within each section ([`within_section_z`]): SpatialDM's
/// z-score test, on the exact moments of the permutation null the two
/// share. Moran's I is on the correlation scale on every stratum: the
/// ligand centred and scaled over the stratum's cells, the receptor over its
/// receivers, `I = (Σ_ij w_ij L̃_i R̃_j / S0) / √(Σ L̃² / n_cells · Σ R̃² / n_receivers)`,
/// SpatialDM's `(n / S0) Σ w L̃ R̃ / √(Σ L̃² Σ R̃²)` on the whole tissue.
fn moran_and_contact_score(
    tissue: &Tissue,
    stratum: &Stratum<'_>,
    (roles, cells, moments): (&[CellRole], &[usize], &Moments),
    (xl, xr): (&[f64], &[f64]),
) -> (MethodResult, MethodResult) {
    let nan = (MethodResult::NONE, MethodResult::NONE);
    // the receivers the statistics read (every cell for the whole tissue) and
    // the links they read them through
    let (contacts, receivers) = (stratum.exposure_contacts, stratum.receiver_rows);
    let (n_in, n_cells) = (receivers.len(), cells.len());
    // the ligand over the stratum's cells, the receptor over its receivers
    let (ml, ssl) = (moments.mean.0, moments.var.0 * moments.n);
    let mr = receivers.iter().map(|&i| xr[i as usize]).sum::<f64>() / n_in.max(1) as f64;
    let ssr: f64 = (receivers.iter())
        .map(|&i| (xr[i as usize] - mr).powi(2))
        .sum();
    if !(ssl > 0.0 && ssr > 0.0) {
        return nan;
    }
    // Per stratum cell (in `cells`' order): the row-standardized lag of the
    // receivers' centred receptor over its contacts, and their receptor
    // summed over them. Each statistic is a dot product with ligand, both
    // vectors 0 on every cell outside the stratum.
    let (mut lag, mut around) = (vec![0.0; n_cells], vec![0.0; n_cells]);
    let mut s0 = 0usize;
    for (k, &i) in cells.iter().enumerate() {
        let (mut reached, mut centred) = (0usize, 0.0);
        for &j in (contacts.adj[i].iter()).filter(|&&j| roles[j as usize] == CellRole::Receiver) {
            reached += 1;
            centred += xr[j as usize] - mr;
            around[k] += xr[j as usize];
        }
        if reached > 0 {
            lag[k] = centred / reached as f64;
            s0 += 1;
        }
    }
    let ligand: Vec<f64> = cells.iter().map(|&i| xl[i]).collect();
    let moran_scale = (n_cells as f64 * n_in as f64).sqrt() / s0.max(1) as f64 / (ssl * ssr).sqrt();
    // Centring ligand is a shift by its mean, unchanged by permutation, so
    // Moran's I is an increasing affine map of its dot product: the same z.
    let lag_total: f64 = lag.iter().sum();
    let dot = |v: &[f64]| ligand.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
    let (i_dot, c_obs) = (dot(&lag), dot(&around));
    let i_obs = moran_scale * (i_dot - ml * lag_total);
    let sections = tissue.section_names.len().max(1);
    // the ligand is permuted among the stratum's cells of each section
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); sections];
    for (k, &i) in cells.iter().enumerate() {
        rows[tissue.section[i] as usize].push(k);
    }
    let p = |v: &[f64], obs: f64| upper_normal_p(within_section_z(&ligand, v, &rows, obs));
    (
        MethodResult::statistic_and_p(i_obs, p(&lag, i_dot)),
        MethodResult::statistic_and_p(c_obs, p(&around, c_obs)),
    )
}

/// The z of `obs = x · v` under permutations of `x` within each section
/// (the rows of `rows`), from the exact moments of that null: each section
/// `s` of `m` rows adds `m x̄ v̄` to the mean and `S_x S_v / (m − 1)` to the
/// variance (`S` the sum of squares about the section's mean), the
/// sections permuted independently. NaN where nothing can move (every
/// section constant in `x` or in `v`).
pub(super) fn within_section_z(x: &[f64], v: &[f64], rows: &[Vec<usize>], obs: f64) -> f64 {
    let (mut mean, mut var) = (0.0, 0.0);
    for r in rows.iter().filter(|r| !r.is_empty()) {
        let m = r.len() as f64;
        let xm = r.iter().map(|&i| x[i]).sum::<f64>() / m;
        let vm = r.iter().map(|&i| v[i]).sum::<f64>() / m;
        mean += m * xm * vm;
        if r.len() > 1 {
            let sx: f64 = r.iter().map(|&i| (x[i] - xm).powi(2)).sum();
            let sv: f64 = r.iter().map(|&i| (v[i] - vm).powi(2)).sum();
            var += sx * sv / (m - 1.0);
        }
    }
    if var > 0.0 {
        (obs - mean) / var.sqrt()
    } else {
        f64::NAN
    }
}

/// The co-expression log odds of the stratum's receivers with their senders,
/// read as their exposure is: through the stratum's contacts, those it is
/// summed over (every contact, or a link community's or cell-type
/// stratum's own, [`Tissue::exposure_contacts`]), one oriented instance per
/// receiver and sender (every contact, both ways, over the whole tissue).
/// The Jeffreys log odds ratio of ligand detected in the sender and
/// receptor detected in the receiver, its SE clustered by the receiver's
/// tile as every lra SE is, and the SE's df (read on t, as they are): the delta method's influence of an
/// instance in cell `ab` is `±1 / (n_ab + ½)` (+ on the diagonal), summed
/// within tiles. With every instance a cluster of its own this is Woolf's
/// variance; contacts sharing a cell, and detection correlated in space,
/// are counted by the clustering instead of assumed away. Its p is on t.
fn coexpression(
    tissue: &Tissue,
    stratum: &Stratum<'_>,
    expression: &PairExpression,
) -> MethodResult {
    let contacts = stratum.exposure_contacts;
    let (ligand, receptor) = (&expression.ligand, &expression.receptor);
    // per tile, its 2 × 2 table: instances in each of [11, 10 (ligand only),
    // 01, 00]; a gene is detected where its log1p is positive
    let tiles = tissue.cf.n_clusters();
    let mut tables = vec![[0usize; 4]; tiles];
    for &j in stratum.receiver_rows {
        let j = j as usize;
        let r = receptor[j] > 0.0;
        let tile = &mut tables[tissue.cf.cluster[j] as usize];
        for &i in &contacts.adj[j] {
            // sender i, receiver j
            let l = ligand[i as usize] > 0.0;
            tile[match (l, r) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            }] += 1;
        }
    }
    let (statistic, standard_error, degrees_of_freedom) = tile_clustered_log_odds(&tables);
    MethodResult {
        statistic,
        standard_error,
        degrees_of_freedom,
        p_value: t_upper_p(statistic / standard_error, degrees_of_freedom),
    }
}

/// The Jeffreys log odds of the instances counted per tile in `tiles`
/// (each `[11, 10, 01, 00]`: ligand and receptor detected, ligand only,
/// receptor only, neither), its tile-clustered SE and the SE's df, the
/// effective tiles less one ([`coexpression`]); NaN where the table is
/// refused or empty.
pub(super) fn tile_clustered_log_odds(tiles: &[[usize; 4]]) -> (f64, f64, f64) {
    let total = tiles.iter().fold([0usize; 4], |mut t, c| {
        (0..4).for_each(|k| t[k] += c[k]);
        t
    });
    let n: usize = total.iter().sum();
    if n == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let (n11, nl, nr) = (total[0], total[0] + total[1], total[0] + total[2]);
    let (lor, _) = jeffreys_log_odds(n, n11, nl, nr);
    if !lor.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    // each cell's influence on the log odds, and each tile's sum of them
    // less its share of the total (the shrunk cells leave it near, not at, 0)
    let slope: [f64; 4] = std::array::from_fn(|k| {
        let s = if k == 0 || k == 3 { 1.0 } else { -1.0 };
        s / (total[k] as f64 + 0.5)
    });
    let influence = |c: &[usize; 4]| (0..4).map(|k| slope[k] * c[k] as f64).sum::<f64>();
    let per_instance = influence(&total) / n as f64;
    // each tile's delete-one shift: its sum over one less its share of the
    // instances
    let shifts: Vec<f64> = tiles
        .iter()
        .filter(|c| c.iter().any(|&x| x > 0))
        .map(|c| {
            let m = c.iter().sum::<usize>() as f64;
            deletion_shift(influence(c) - per_instance * m, m / n as f64)
        })
        .collect();
    let (se, df) = tile_deletion_sd(&shifts);
    (lor as f64, se, df)
}
