//! CellPhoneDB's statistical analysis (Efremova et al. 2020; the algorithm
//! of CellPhoneDB 5.0.1's `cpdb_statistical_analysis_method`), on the
//! expression it is given, per ordered (sender cluster, receiver cluster)
//! pair:
//!
//! - each gene's cluster mean, and its detection share (`x > 0`; the
//!   receiving side's above the threshold it is given, 0 for the
//!   receptor, the response form's its receivers' median);
//! - a complex's cluster mean is the least of its subunits' cluster means,
//!   its detection share the least of theirs;
//! - the mean of the pair, `(m_L(A) + m_R(B)) / 2`, set to 0 where either
//!   mean is 0;
//! - tested where the ligand's share in A and the receptor's in B both
//!   exceed [`THRESHOLD`] (strictly);
//! - its p the share of [`PERMUTATIONS`] shuffles of the cluster labels
//!   among the cells whose mean exceeds the real mean (strictly; no +1, so
//!   it can be 0), the detection rule not re-read on the shuffles;
//! - p = 1 where untested or where the real mean is 0.
//!
//! An interaction whose ligand or receptor (any subunit of a complex) is
//! zero in every cell is not tested at all ([`cluster_pairs`] gives none).
//! Clusters are the labels present among the cells, every one of them
//! (CellPhoneDB tests an `unassigned` label like any other).

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// Shuffles of the labels (CellPhoneDB's default `iterations`).
pub const PERMUTATIONS: usize = 1000;

/// The detection share a gene must exceed in its cluster (CellPhoneDB's
/// default `threshold`).
pub const THRESHOLD: f64 = 0.1;

/// One ordered cluster pair's result: the ligand's (sender) cluster and
/// the receptor's (receiver) cluster, the pair's mean, whether both shares
/// passed [`THRESHOLD`], and its p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterPair {
    pub sender: u32,
    pub receiver: u32,
    pub mean: f64,
    pub passed: bool,
    pub p: f64,
}

/// A gene or complex: each subunit's expression on every row of the tissue.
pub type Subunits<'a> = &'a [&'a [f64]];

/// A gene's or complex's per-subunit sums over each cluster's cells.
struct Sums {
    /// Per subunit, per cluster.
    sum: Vec<Vec<f64>>,
}

impl Sums {
    fn zeros(subunits: usize, k: usize) -> Self {
        Self {
            sum: vec![vec![0.0; k]; subunits],
        }
    }

    fn clear(&mut self) {
        self.sum.iter_mut().for_each(|s| s.fill(0.0));
    }

    /// Add each subunit's `f` of its value at `at` to cluster `c`.
    fn add<G: AsRef<[f64]>>(&mut self, genes: &[G], at: usize, c: usize, f: impl Fn(f64) -> f64) {
        for (s, g) in self.sum.iter_mut().zip(genes) {
            s[c] += f(g.as_ref()[at]);
        }
    }

    /// The complex's mean in each cluster of `size` (0 in an empty one).
    fn means(&self, size: &[usize]) -> Vec<f64> {
        (0..size.len())
            .map(|c| {
                if size[c] > 0 {
                    self.mean(c, size[c])
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// The complex's mean in cluster `c` of `size` cells: its scarcest
    /// subunit's.
    fn mean(&self, c: usize, size: usize) -> f64 {
        (self.sum.iter())
            .map(|s| s[c] / size as f64)
            .fold(f64::INFINITY, f64::min)
    }
}

/// CellPhoneDB's mean of a ligand cluster mean and a receptor cluster mean.
fn pair_mean(l: f64, r: f64) -> f64 {
    if l > 0.0 && r > 0.0 {
        (l + r) / 2.0
    } else {
        0.0
    }
}

/// Every ordered cluster pair `wanted` admits (`wanted(sender, receiver)`
/// on the codes), among the clusters present on `cells` (rows of the
/// tissue) under the labels `codes` (a code per row, `k` codes), for the
/// ligand and receptor `(ligand, receptor)`, the receptor detected where
/// it is above `detected_above` (0 as published), its p from
/// `permutations` shuffles drawn from `seed`. `None` where CellPhoneDB would not test the
/// interaction: no cells, or a subunit zero in every cell.
pub fn cluster_pairs(
    codes: &[u32],
    k: usize,
    cells: &[usize],
    (ligand, receptor, detected_above): (Subunits<'_>, Subunits<'_>, f64),
    wanted: impl Fn(u32, u32) -> bool,
    permutations: usize,
    seed: u64,
) -> Option<Vec<ClusterPair>> {
    let all_zero = |s: &[f64]| cells.iter().all(|&i| s[i] == 0.0);
    if cells.is_empty() || ligand.iter().chain(receptor).any(|s| all_zero(s)) {
        return None;
    }
    let mut size = vec![0usize; k];
    let zeros = || (Sums::zeros(ligand.len(), k), Sums::zeros(receptor.len(), k));
    let ((mut real_l, mut real_r), (mut det_l, mut det_r)) = (zeros(), zeros());
    let value = |x: f64| x;
    let detected = |x: f64| f64::from(u8::from(x > 0.0));
    let detected_r = |x: f64| f64::from(u8::from(x > detected_above));
    for &i in cells {
        let c = codes[i] as usize;
        size[c] += 1;
        real_l.add(ligand, i, c, value);
        real_r.add(receptor, i, c, value);
        det_l.add(ligand, i, c, detected);
        det_r.add(receptor, i, c, detected_r);
    }
    let present: Vec<u32> = (0..k as u32).filter(|&c| size[c as usize] > 0).collect();
    let mut pairs: Vec<ClusterPair> = Vec::new();
    for &a in &present {
        for &b in &present {
            if !wanted(a, b) {
                continue;
            }
            let (a_, b_) = (a as usize, b as usize);
            let passed =
                det_l.mean(a_, size[a_]) > THRESHOLD && det_r.mean(b_, size[b_]) > THRESHOLD;
            pairs.push(ClusterPair {
                sender: a,
                receiver: b,
                mean: pair_mean(real_l.mean(a_, size[a_]), real_r.mean(b_, size[b_])),
                passed,
                p: 1.0,
            });
        }
    }
    let tested: Vec<usize> = (0..pairs.len())
        .filter(|&j| pairs[j].passed && pairs[j].mean != 0.0)
        .collect();
    if tested.is_empty() {
        return Some(pairs);
    }
    // the cells some subunit is non-zero on (the others add nothing to
    // any cluster's sum), their values gathered in the cells' order
    let active: Vec<usize> = cells
        .iter()
        .copied()
        .filter(|&i| ligand.iter().chain(receptor).any(|g| g[i] != 0.0))
        .collect();
    let gather = |genes: Subunits<'_>| -> Vec<Vec<f64>> {
        (genes.iter())
            .map(|g| active.iter().map(|&i| g[i]).collect())
            .collect()
    };
    let (act_l, act_r) = (gather(ligand), gather(receptor));
    let mut greater = vec![0usize; tested.len()];
    let mut labels: Vec<u32> = cells.iter().map(|&i| codes[i]).collect();
    let mut rng = SmallRng::seed_from_u64(seed);
    let (mut perm_l, mut perm_r) = zeros();
    for _ in 0..permutations {
        perm_l.clear();
        perm_r.clear();
        // The labels shuffled among the cells: the t-th active cell takes
        // the label at place t of a uniform permutation of `labels`, whose
        // first `active.len()` places a partial Fisher-Yates draws (uniform
        // from any starting order, so `labels` is not reset).
        let m = labels.len();
        for t in 0..active.len() {
            labels.swap(t, rng.random_range(t..m));
            let c = labels[t] as usize;
            perm_l.add(&act_l, t, c, value);
            perm_r.add(&act_r, t, c, value);
        }
        let (ml, mr) = (perm_l.means(&size), perm_r.means(&size));
        for (n, &j) in tested.iter().enumerate() {
            let (a, b) = (pairs[j].sender as usize, pairs[j].receiver as usize);
            greater[n] += usize::from(pair_mean(ml[a], mr[b]) > pairs[j].mean);
        }
    }
    for (n, &j) in tested.iter().enumerate() {
        pairs[j].p = greater[n] as f64 / permutations as f64;
    }
    Some(pairs)
}

/// One number per stratum from its cluster pairs: the pair with the
/// smallest p (the larger mean among equal p), how CellPhoneDB's output is
/// read to call a ligand-receptor pair found (in some cluster pair), with
/// no correction for the pairs looked at. Its mean and p, and how many
/// pairs passed the detection rule. `None` without pairs.
pub fn smallest_p(pairs: &[ClusterPair]) -> Option<(f64, f64, usize)> {
    let best = pairs
        .iter()
        .min_by(|x, y| x.p.total_cmp(&y.p).then(y.mean.total_cmp(&x.mean)))?;
    Some((best.mean, best.p, pairs.iter().filter(|c| c.passed).count()))
}
