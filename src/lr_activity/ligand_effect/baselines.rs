//! Co-expression baselines for the `pinto lra simulate` benchmark, of which
//! [`coexpression`] is also the column `pinto lra` reports, and all of which
//! `pinto lra --marginal-baselines` reports beside it ([`marginals`]): the ligand–receptor
//! statistics in common use, none of which adjusts for a confounder, each
//! asked the same question as the estimator ("is the pair interacting?"),
//! each with its one-sided p (more co-expression than chance). They see
//! what the estimator sees: the detected (possibly
//! shifted) ligand and the receptor, as depth-normalized `log1p(x / sf)`
//! (detection for the co-expression log odds).
//!
//! - **Cell-type label permutation** (CellPhoneDB v2, Efremova et al. 2020;
//!   CellChat, Jin et al. 2021). In the benchmark, cell types are the
//!   identity bins coarsened to their three leading bits (bit `k` of a bin
//!   is the sign of the `k`-th singular direction of the identity
//!   projection, so `bin & 7` splits the receivers along the three strongest
//!   axes: at most 8 types); `pinto lra` uses the run's own cell types when
//!   it has any, and these bins only when it has none ([`TypeLabels::of`]).
//!   Cells of the `unassigned` type are permuted with the rest but never
//!   form a tested type. The score
//!   of sender type A and receiver type B is CellChat's law-of-mass-action
//!   product, mean ligand in A × mean receptor in B (CellPhoneDB's mean of
//!   the two means would call a pair whenever either partner alone is
//!   type-specific). As in CellPhoneDB, a type pair is tested only when the
//!   ligand is detected in at least [`MIN_DETECTED`] of A and the receptor
//!   in as many of B. Null: cell-type labels permuted across cells
//!   ([`PERMUTATIONS`] times by default). The pair's p is the smallest
//!   type-pair p, Bonferroni-corrected over the tested type pairs; each
//!   type pair's own score and p are kept too ([`CellTypeTest`]).
//! - **Bivariate Moran's I** (SpatialDM, Li et al. 2023): the global
//!   bivariate Moran's I of ligand in senders and receptor in receivers over
//!   the row-standardized contact graph, `I = (n / S0) Σ_ij w_ij L̃_i R̃_j /
//!   √(Σ L̃² Σ R̃²)`. Null: ligand permuted across cells within each section.
//!   SpatialDM weights pairs by a Gaussian kernel of distance; here the
//!   contact graph is the kernel. Its p is SpatialDM's z-score test:
//!   the normal's upper tail at the statistic's z under that permutation
//!   null, from the null's exact mean and variance (no permutations run).
//! - **Contact co-expression score** (NICHES, Raredon et al. 2022; COMMOT,
//!   Cang et al. 2023, without its optimal transport): `Σ_contacts L_i R_j`
//!   over both orientations of every contact. Null: ligand permuted across
//!   cells within each section, its p the same z-score test.
//! - The co-expression log odds ratio `pinto lra` reports
//!   ([`coexpression`], Jeffreys), with its tile-clustered SE and its p on t.
//!
//! The cell-type test's p is `(1 + #{null ≥ observed}) / (1 + permutations run)`.
//! Permutations run in seeded chunks, a round of chunks in parallel, so a
//! run is reproducible whatever the thread count.
//!
//! **Cost.** The cell-type test's permutations stop early once every type
//! pair has [`STOP_EXCEEDANCES`] exceedances (the stopping rule of Besag &
//! Clifford 1991, Biometrika 78:301, checked at the end of each round; the
//! p is read as `(1 + e) / (1 + n)` over the `n` run, a little above their
//! `h / n`): each p is then estimated to about
//! the same relative precision wherever it falls, with no level built in,
//! and a strong pair still runs every permutation. Moran's I and the
//! contact score run none: one pass over the contacts gives their z.

use super::inference::{t_upper_p, upper_normal_p};
use super::tissue::Tissue;
use crate::lr_activity::edge_scores::jeffreys_log_odds;
use crate::lr_activity::input::UNASSIGNED;
use crate::util::common::*;
use legume_numeric::matrix::rand_util::mix_seed;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

/// Permutations of every permutation baseline, unless asked otherwise.
/// Bonferroni over up to 64 type pairs needs `64 / (1 + P) < 0.05`, so
/// `P ≥ 1280`; more types need more.
pub const PERMUTATIONS: usize = 2000;

/// Permutations per chunk, each chunk with its own seed.
const CHUNK: usize = 100;

/// Chunks per round of the early stop ([`permuted`]), run in parallel.
const ROUND: usize = 5;

/// Leading identity bits kept as cell types (at most `2^3 = 8` types).
const TYPE_BITS: usize = 3;

/// Least detection share of the ligand in the sender type and of the
/// receptor in the receiver type for a type pair to be tested
/// (CellPhoneDB's default threshold).
const MIN_DETECTED: f64 = 0.1;

/// Exceedances after which a permutation test's p is estimated well
/// enough (Besag & Clifford 1991): its relative error is about
/// `1 / √h` wherever p falls, whatever level a reader then reads it at.
const STOP_EXCEEDANCES: usize = 20;

/// One run's baselines: each statistic and its one-sided p (NaN where the
/// statistic is undefined, which never rejects).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug)]
pub struct Baselines {
    /// The largest tested type-pair score.
    pub celltype_score: f64,
    /// Bonferroni-corrected smallest type-pair p.
    pub celltype_p: f64,
    pub celltype_tested: usize,
    pub moran_i: f64,
    pub moran_p: f64,
    pub contact_score: f64,
    pub contact_p: f64,
    pub coexpr_log_or: f64,
    pub coexpr_se: f64,
    /// The co-expression SE's df: the effective tiles less one.
    pub coexpr_df: f64,
    pub coexpr_p: f64,
}

/// Where the cell-type baseline's types come from.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeSource {
    /// The run's cell types (`--cell-types` or its lupin round).
    CellTypes,
    /// The identity bins' [`TYPE_BITS`] leading bits.
    IdentityBins,
}

impl TypeSource {
    /// As the run's options and the per-type-pair table record it.
    pub fn name(self) -> &'static str {
        match self {
            Self::CellTypes => "cell-types",
            Self::IdentityBins => "identity-bins",
        }
    }
}

/// The cell types the cell-type baseline permutes: a code per row, a name
/// per code, and which codes may be a tested sender or receiver type.
#[derive(Clone, Debug)]
pub struct TypeLabels {
    pub codes: Vec<u32>,
    pub names: Vec<Box<str>>,
    pub testable: Vec<bool>,
    pub source: TypeSource,
}

impl TypeLabels {
    /// The benchmark's types: each row's identity bin's [`TYPE_BITS`]
    /// leading bits, all `2^TYPE_BITS` of them testable.
    pub fn identity_bins(tissue: &Tissue) -> Self {
        let k = 1 << TYPE_BITS;
        Self {
            codes: tissue
                .identity_bin
                .iter()
                .map(|&b| (b & (k - 1)) as u32)
                .collect(),
            names: (0..k).map(|b| format!("bin{b}").into()).collect(),
            testable: vec![true; k],
            source: TypeSource::IdentityBins,
        }
    }

    /// The run's cell types when it has any besides `unassigned`, else
    /// [`TypeLabels::identity_bins`].
    pub fn of(tissue: &Tissue) -> Self {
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
        if !codes.iter().any(|&c| testable[c as usize]) {
            return Self::identity_bins(tissue);
        }
        Self {
            codes: codes.clone(),
            names,
            testable,
            source: TypeSource::CellTypes,
        }
    }

    /// Where the types of [`TypeLabels::of`]`(tissue)` came from, for the
    /// run's log, and the testable types that hold cells: with the identity
    /// bins, whether the run had no cell types or its cell types labelled
    /// none of the rows.
    pub fn note(&self, tissue: &Tissue) -> String {
        let from = match (self.source, tissue.cell_type.is_some()) {
            (TypeSource::CellTypes, _) => "the run's cell types",
            (TypeSource::IdentityBins, false) => "the identity bins, the run having no cell types",
            (TypeSource::IdentityBins, true) => {
                "the identity bins, the run's cell types labelling none of the receivers"
            }
        };
        let mut held = vec![false; self.names.len()];
        for &c in &self.codes {
            held[c as usize] = true;
        }
        let types: Vec<&str> = self
            .names
            .iter()
            .zip(&self.testable)
            .zip(&held)
            .filter(|((_, &t), &h)| t && h)
            .map(|((n, _), _)| &**n)
            .collect();
        format!("{from} ({} types: {})", types.len(), types.join(", "))
    }
}

/// `null ≥ observed`, forgiving the rounding of a sum taken in another
/// order: a tie (common with sparse counts) counts against the observed.
fn at_least(null: f64, observed: f64) -> bool {
    null >= observed - 1e-9 * observed.abs() - 1e-12
}

fn perm_p(exceed: usize, perms: usize) -> f64 {
    (1 + exceed) as f64 / (1 + perms) as f64
}

/// Run `total` permutations in chunks, a round of [`ROUND`] at a time in
/// parallel: `f(rng, k)` handles `k` permutations and returns its
/// exceedance counts, which are summed. After each round, `settled(counts)`
/// says whether every p is estimated well enough; then the rest are
/// skipped. Returns the counts and the permutations run.
fn permuted<F>(
    seed: u64,
    len: usize,
    total: usize,
    settled: impl Fn(&[usize]) -> bool,
    f: F,
) -> (Vec<usize>, usize)
where
    F: Fn(&mut SmallRng, usize) -> Vec<usize> + Sync,
{
    let chunks = total.div_ceil(CHUNK);
    let (mut counts, mut done) = (vec![0usize; len], 0usize);
    for round in (0..chunks).collect::<Vec<_>>().chunks(ROUND) {
        let part = round
            .par_iter()
            .map(|&c| {
                let k = CHUNK.min(total - c * CHUNK);
                (
                    f(&mut SmallRng::seed_from_u64(mix_seed(seed, c as u64)), k),
                    k,
                )
            })
            .collect::<Vec<_>>();
        for (hits, k) in part {
            for (x, y) in counts.iter_mut().zip(hits) {
                *x += y;
            }
            done += k;
        }
        if done < total && settled(&counts) {
            break;
        }
    }
    (counts, done)
}

/// Every baseline on one pair's ligand and receptor counts, as the
/// benchmark scores them: types from the identity bins, [`PERMUTATIONS`]
/// permutations.
pub fn baselines(
    tissue: &Tissue,
    ligand_counts: &[f64],
    receptor_counts: &[f64],
    seed: u64,
) -> Baselines {
    let labels = TypeLabels::identity_bins(tissue);
    marginals(
        tissue,
        ligand_counts,
        receptor_counts,
        seed,
        &labels,
        PERMUTATIONS,
        true,
    )
    .0
}

/// Every baseline on one pair's counts, the cell-type test on `labels` and
/// each permutation test on up to `permutations` permutations, and the
/// cell-type test with each of its type pairs. With `early_stop` the
/// cell-type test stops once every type pair has [`STOP_EXCEEDANCES`]
/// exceedances, which the summary's p needs no more than; without it
/// every type pair gets every permutation, as a per-type-pair p and q need.
pub fn marginals(
    tissue: &Tissue,
    ligand_counts: &[f64],
    receptor_counts: &[f64],
    seed: u64,
    labels: &TypeLabels,
    permutations: usize,
    early_stop: bool,
) -> (Baselines, CellTypeTest) {
    let n = tissue.n();
    let sf = &tissue.size_factor;
    let xl: Vec<f64> = (0..n).map(|i| (ligand_counts[i] / sf[i]).ln_1p()).collect();
    let xr: Vec<f64> = (0..n)
        .map(|i| (receptor_counts[i] / sf[i]).ln_1p())
        .collect();
    let types = celltype(
        labels,
        &xl,
        &xr,
        mix_seed(seed, 1),
        permutations,
        early_stop,
    );
    let (celltype_score, celltype_p, celltype_tested) = types.summary();
    let (moran_i, moran_p, contact_score, contact_p) = spatial(tissue, &xl, &xr);
    let all = vec![true; n];
    let (coexpr_log_or, coexpr_se, coexpr_df) =
        coexpression(tissue, ligand_counts, receptor_counts, &all);
    let b = Baselines {
        celltype_score,
        celltype_p,
        celltype_tested,
        moran_i,
        moran_p,
        contact_score,
        contact_p,
        coexpr_log_or,
        coexpr_se,
        coexpr_df,
        coexpr_p: t_upper_p(coexpr_log_or / coexpr_se, coexpr_df),
    };
    (b, types)
}

// * Cell-type label permutation

/// Per-type sums of ligand and receptor under labels `ty`.
fn type_sums(ty: &[u32], xl: &[f64], xr: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut sl, mut sr) = (vec![0.0; k], vec![0.0; k]);
    for i in 0..ty.len() {
        sl[ty[i] as usize] += xl[i];
        sr[ty[i] as usize] += xr[i];
    }
    (sl, sr)
}

/// One tested sender type × receiver type of the cell-type test: the codes,
/// cells of each, mean `log1p` ligand in the sender and receptor in the
/// receiver with their detection shares (the reason it is tested), the
/// score (their product) and its permutation p.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug)]
pub struct TypePair {
    pub sender: u32,
    pub receiver: u32,
    pub n_sender: usize,
    pub n_receiver: usize,
    pub mean_ligand: f64,
    pub mean_receptor: f64,
    pub ligand_detected: f64,
    pub receptor_detected: f64,
    pub score: f64,
    pub p: f64,
}

/// The cell-type test of one pair: every tested type pair, and the
/// permutations run.
#[derive(Clone, Debug, Default)]
pub struct CellTypeTest {
    pub pairs: Vec<TypePair>,
    pub permutations: usize,
}

impl CellTypeTest {
    /// (largest tested score, Bonferroni p, type pairs tested); NaN and 0
    /// when none is tested.
    pub fn summary(&self) -> (f64, f64, usize) {
        let m = self.pairs.len();
        if m == 0 {
            return (f64::NAN, f64::NAN, 0);
        }
        let p_min = self.pairs.iter().map(|t| t.p).fold(f64::INFINITY, f64::min);
        let best = self
            .pairs
            .iter()
            .map(|t| t.score)
            .fold(f64::NEG_INFINITY, f64::max);
        (best, (p_min * m as f64).min(1.0), m)
    }

    /// Benjamini–Hochberg q of each type pair, within this pair's type pairs.
    pub fn q(&self) -> Vec<f64> {
        bh(&self.pairs.iter().map(|t| t.p).collect::<Vec<_>>())
    }
}

fn celltype(
    labels: &TypeLabels,
    xl: &[f64],
    xr: &[f64],
    seed: u64,
    permutations: usize,
    early_stop: bool,
) -> CellTypeTest {
    let ty = &labels.codes;
    let k = labels.names.len();
    let mut cells = vec![0usize; k];
    let (mut dl, mut dr) = (vec![0usize; k], vec![0usize; k]);
    for i in 0..ty.len() {
        let t = ty[i] as usize;
        cells[t] += 1;
        dl[t] += (xl[i] > 0.0) as usize;
        dr[t] += (xr[i] > 0.0) as usize;
    }
    let share = |d: usize, t: usize| {
        labels.testable[t] && cells[t] > 0 && d as f64 >= MIN_DETECTED * cells[t] as f64
    };
    let tested: Vec<(usize, usize)> = (0..k)
        .flat_map(|a| (0..k).map(move |b| (a, b)))
        .filter(|&(a, b)| share(dl[a], a) && share(dr[b], b))
        .collect();
    if tested.is_empty() {
        return CellTypeTest::default();
    }
    let scores = |sl: &[f64], sr: &[f64]| -> Vec<f64> {
        tested
            .iter()
            .map(|&(a, b)| sl[a] / cells[a] as f64 * sr[b] / cells[b] as f64)
            .collect()
    };
    let (sl, sr) = type_sums(ty, xl, xr, k);
    let obs = scores(&sl, &sr);
    let m = tested.len();
    let settled = |c: &[usize]| early_stop && c.iter().all(|&e| e >= STOP_EXCEEDANCES);
    let (exceed, perms) = permuted(seed, m, permutations, settled, |rng, perms| {
        let mut lab = ty.clone();
        let mut hit = vec![0usize; m];
        for _ in 0..perms {
            lab.shuffle(rng);
            let (sl, sr) = type_sums(&lab, xl, xr, k);
            for (h, (s, o)) in hit.iter_mut().zip(scores(&sl, &sr).iter().zip(&obs)) {
                *h += at_least(*s, *o) as usize;
            }
        }
        hit
    });
    let pairs = tested
        .iter()
        .zip(obs.iter().zip(&exceed))
        .map(|(&(a, b), (&score, &e))| TypePair {
            sender: a as u32,
            receiver: b as u32,
            n_sender: cells[a],
            n_receiver: cells[b],
            mean_ligand: sl[a] / cells[a] as f64,
            mean_receptor: sr[b] / cells[b] as f64,
            ligand_detected: dl[a] as f64 / cells[a] as f64,
            receptor_detected: dr[b] as f64 / cells[b] as f64,
            score,
            p: perm_p(e, perms),
        })
        .collect();
    CellTypeTest {
        pairs,
        permutations: perms,
    }
}

// * Contact statistics

/// (Moran's I, its p, contact score, its p). Each statistic is the
/// ligand's dot product with a vector fixed under the null (the receptor's
/// row-standardized lag; the receptor summed over contacts), and its p is
/// the upper tail of the normal at its z under permutations of the ligand
/// within sections ([`within_section_z`]): SpatialDM's z-score test, on the
/// exact moments of the permutation null these ports share.
fn spatial(tissue: &Tissue, xl: &[f64], xr: &[f64]) -> (f64, f64, f64, f64) {
    let n = tissue.n();
    let nan = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n.max(1) as f64;
    let (ml, mr) = (mean(xl), mean(xr));
    let ssl: f64 = xl.iter().map(|x| (x - ml).powi(2)).sum();
    let ssr: f64 = xr.iter().map(|x| (x - mr).powi(2)).sum();
    if ssl <= 0.0 || ssr <= 0.0 {
        return nan;
    }
    // Row-standardized lag of the centred receptor, and the receptor
    // summed over contacts: each statistic is a dot product with ligand.
    let rc: Vec<f64> = xr.iter().map(|x| x - mr).collect();
    let lag_sum = tissue.contacts.sum(&rc);
    let s0 = (0..n).filter(|&i| tissue.contacts.degree(i) > 0).count() as f64;
    let lag: Vec<f64> = (0..n)
        .map(|i| match tissue.contacts.degree(i) {
            0 => 0.0,
            d => lag_sum[i] / d as f64,
        })
        .collect();
    let around = tissue.contacts.sum(xr);
    let moran_scale = n as f64 / s0.max(1.0) / (ssl * ssr).sqrt();
    // Centring ligand is a shift by its mean, unchanged by permutation, so
    // Moran's I is an increasing affine map of its dot product: the same z.
    let lag_total: f64 = lag.iter().sum();
    let dot = |v: &[f64]| xl.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
    let (i_dot, c_obs) = (dot(&lag), dot(&around));
    let i_obs = moran_scale * (i_dot - ml * lag_total);
    let sections = tissue.section.iter().max().map_or(1, |&s| s as usize + 1);
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); sections];
    for i in 0..n {
        rows[tissue.section[i] as usize].push(i);
    }
    let p = |v: &[f64], obs: f64| upper_normal_p(within_section_z(xl, v, &rows, obs));
    (i_obs, p(&lag, i_dot), c_obs, p(&around, c_obs))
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

/// The co-expression log odds of the scope's receivers (`inside`) with
/// their senders, read as their exposure is: through the contacts it is
/// summed over ([`Tissue::exposure_contacts`]: every contact, or a link
/// community's or cell-type stratum's own), one oriented instance per
/// receiver and sender (every contact, both ways, over the whole tissue).
/// The Jeffreys log odds ratio of ligand detected in the sender and
/// receptor detected in the receiver, its SE clustered by the receiver's
/// tile as every lra SE is, and the SE's df (read on t, as they are): the delta method's influence of an
/// instance in cell `ab` is `±1 / (n_ab + ½)` (+ on the diagonal), summed
/// within tiles. With every instance a cluster of its own this is Woolf's
/// variance; contacts sharing a cell, and detection correlated in space,
/// are counted by the clustering instead of assumed away.
pub fn coexpression(
    tissue: &Tissue,
    ligand_counts: &[f64],
    receptor_counts: &[f64],
    inside: &[bool],
) -> (f64, f64, f64) {
    // per tile: instances in each cell, [11, 10 (ligand only), 01, 00]
    let tiles = tissue
        .cf
        .cluster
        .iter()
        .max()
        .map_or(0, |&c| c as usize + 1);
    let mut cells = vec![[0usize; 4]; tiles];
    for (j, adj) in tissue.exposure_contacts().adj.iter().enumerate() {
        if !inside[j] {
            continue;
        }
        let r = receptor_counts[j] > 0.0;
        let tile = &mut cells[tissue.cf.cluster[j] as usize];
        for &i in adj {
            // sender i, receiver j
            let l = ligand_counts[i as usize] > 0.0;
            tile[match (l, r) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            }] += 1;
        }
    }
    tile_clustered_log_odds(&cells)
}

/// The Jeffreys log odds of the instances counted per tile in `cells`
/// (each `[11, 10, 01, 00]`: ligand and receptor detected, ligand only,
/// receptor only, neither), its tile-clustered SE and the SE's df, the
/// effective tiles less one ([`coexpression`]); NaN where the table is
/// refused or empty.
pub(super) fn tile_clustered_log_odds(cells: &[[usize; 4]]) -> (f64, f64, f64) {
    let total = cells.iter().fold([0usize; 4], |mut t, c| {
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
    let shifts: Vec<f64> = cells
        .iter()
        .filter(|c| c.iter().any(|&x| x > 0))
        .map(|c| {
            let m = c.iter().sum::<usize>() as f64;
            super::inference::deletion_shift(influence(c) - per_instance * m, m / n as f64)
        })
        .collect();
    let (se, df) = super::inference::tile_deletion_sd(&shifts);
    (lor as f64, se, df)
}

/// Benjamini–Hochberg q-values, as the cell-type baseline's published
/// method corrects its type pairs. Non-finite p are left out of the count
/// and get NaN.
pub fn bh(p: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..p.len()).filter(|&i| p[i].is_finite()).collect();
    idx.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let m = idx.len() as f64;
    let mut q = vec![f64::NAN; p.len()];
    let mut run = 1.0f64;
    for (r, &i) in idx.iter().enumerate().rev() {
        run = run.min(p[i] * m / (r + 1) as f64);
        q[i] = run;
    }
    q
}
