//! SpatialDM's global bivariate Moran's I and its z-score test (Li et al.
//! 2023; the algorithm of SpatialDM 0.3.1's `weight_matrix` and
//! `spatialdm_global` at its default `method='z-score'`), on the expression
//! it is given:
//!
//! - weights: a radial basis `exp(−d² / 2l²)` over each cell's nearest
//!   cells, the cell itself among them. [`Kernel::Secreted`] (SpatialDM's
//!   `weight`, for secreted signalling): the [`NEIGHBORS`] nearest, weights
//!   below [`CUTOFF`] set to 0. [`Kernel::Contact`] (its
//!   `nearest_neighbors`, for cell-cell contact and ECM-receptor pairs): the
//!   [`NEIGHBOR_LAYERS`] nearest, no cutoff. The diagonal is 1, or 0 for
//!   single-cell data (`single_cell`). The whole matrix is scaled to sum to
//!   the number of cells `N`;
//! - a complex is the arithmetic mean of its subunits;
//! - `I = Σ_ab W_ab L̂_b R̂_a`, the receptor's cell `a` the row, with `L̂`
//!   and `R̂` centred and scaled to unit length over the cells;
//! - its z `I / σ`, `σ² = (N² Σ W∘Wᵀ − 2N Σ_k colsum_k rowsum_k + S0²) /
//!   (N² (N − 1)²)`, from the weights alone; p the upper normal tail, NaN
//!   read as 1;
//! - a pair whose ligand or receptor sums to 0 over the cells is not tested.
//!
//! SpatialDM reads one coordinate frame. Sections, which do not share one,
//! are each their own block (as if laid far apart): a cell's neighbours
//! are in its own section. A section of fewer than [`NEIGHBORS`] cells
//! gives each cell all of them, where SpatialDM would refuse.

use super::nearest::Rows;

/// SpatialDM's `cutoff`: the least secreted-kernel weight kept.
pub const CUTOFF: f64 = 0.1;

/// SpatialDM's `n_nearest_neighbors`: the contact kernel's neighbours, the
/// cell itself among them.
pub const NEIGHBOR_LAYERS: usize = 6;

/// SpatialDM's default `n_neighbors`, `n_nearest_neighbors × 31`: the
/// secreted kernel's neighbours, the cell itself among them.
pub const NEIGHBORS: usize = NEIGHBOR_LAYERS * 31;

/// Which of SpatialDM's two weight matrices a pair reads, by its
/// CellChatDB annotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kernel {
    /// `Secreted Signaling`: SpatialDM's `weight`.
    Secreted,
    /// `Cell-Cell Contact` and `ECM-Receptor`: its `nearest_neighbors`.
    Contact,
}

/// SpatialDM's weights over `N` cells, by row (the receptor's cell), and
/// the null SD of `I` they give.
pub struct Weights {
    rows: Rows<(u32, f64)>,
    sd: f64,
}

/// How the weights are built: the kernel, its length scale `l`, how many
/// nearest cells a row reads (the cell itself among them), and whether the
/// cells are single cells (diagonal 0).
#[derive(Clone, Copy, Debug)]
pub struct WeightOpts {
    pub kernel: Kernel,
    pub l: f64,
    pub neighbors: usize,
    pub single_cell: bool,
}

impl WeightOpts {
    /// SpatialDM's defaults for `kernel` at length scale `l`.
    pub fn new(kernel: Kernel, l: f64, single_cell: bool) -> Self {
        Self {
            kernel,
            l,
            neighbors: match kernel {
                Kernel::Secreted => NEIGHBORS,
                Kernel::Contact => NEIGHBOR_LAYERS,
            },
            single_cell,
        }
    }
}

impl Weights {
    /// The weights over the cells at `points`, each cell's neighbours read
    /// within its group of `group` (a section).
    pub fn new(points: &[(f64, f64)], group: &[u32], opts: WeightOpts) -> Self {
        let n = points.len();
        let two_l2 = 2.0 * opts.l * opts.l;
        // beyond the cutoff's distance a secreted weight is 0: the nearest
        // cells within it are the rows' (a hair past it, the weight itself
        // deciding)
        let reach = match opts.kernel {
            Kernel::Secreted => Some(-two_l2 * CUTOFF.ln() * (1.0 + 1e-9)),
            Kernel::Contact => None,
        };
        // within a section: each cell's nearest cells, the cell first
        let mut rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        for members in &super::nearest::by_group(group) {
            let index = super::nearest::Grid::new(points, members);
            for &a in members {
                for (b, d2) in index.nearest(points, a, opts.neighbors, reach) {
                    // a zero distance between two cells is no entry of
                    // SpatialDM's sparse distance graph: its weight stays 0
                    let w = if b == a && !opts.single_cell {
                        1.0
                    } else if b == a || d2 == 0.0 {
                        0.0
                    } else {
                        (-d2 / two_l2).exp()
                    };
                    let kept = match opts.kernel {
                        Kernel::Secreted => w >= CUTOFF,
                        Kernel::Contact => w != 0.0,
                    };
                    if kept {
                        rows[a].push((b as u32, w));
                    }
                }
            }
        }
        let total: f64 = rows.iter().flatten().map(|&(_, w)| w).sum();
        if total > 0.0 {
            let scale = n as f64 / total;
            rows.iter_mut().flatten().for_each(|(_, w)| *w *= scale);
        }
        for r in &mut rows {
            r.sort_unstable_by_key(|&(b, _)| b);
        }
        let rows = Rows::pack(rows);
        let sd = null_sd(&rows);
        Self { rows, sd }
    }

    /// The bytes it holds.
    pub fn bytes(&self) -> usize {
        self.rows.bytes()
    }
}

/// SpatialDM's `Moran_R_std` from the weights alone.
fn null_sd(rows: &Rows<(u32, f64)>) -> f64 {
    let n = rows.n() as f64;
    let mut colsum = vec![0.0; rows.n()];
    let mut s0 = 0.0;
    let mut symmetric = 0.0;
    for (a, row) in rows.iter().enumerate() {
        for &(b, w) in row {
            colsum[b as usize] += w;
            s0 += w;
            // W_ab W_ba
            let back = rows.row(b as usize);
            if let Ok(k) = back.binary_search_by_key(&(a as u32), |&(c, _)| c) {
                symmetric += w * back[k].1;
            }
        }
    }
    let rowcol: f64 = (rows.iter().zip(&colsum))
        .map(|(r, c)| r.iter().map(|&(_, w)| w).sum::<f64>() * c)
        .sum();
    let var = (n * n * symmetric - 2.0 * n * rowcol + s0 * s0) / (n * n * (n - 1.0) * (n - 1.0));
    var.sqrt()
}

/// `x` centred and scaled to unit length; `None` when it is constant.
fn standardised(x: &[f64]) -> Option<Vec<f64>> {
    let m = x.iter().sum::<f64>() / x.len() as f64;
    let ss: f64 = x.iter().map(|v| (v - m).powi(2)).sum();
    (ss > 0.0).then(|| {
        let s = ss.sqrt();
        x.iter().map(|v| (v - m) / s).collect()
    })
}

/// A complex as SpatialDM reads it: its subunits' arithmetic mean, on the
/// cells `cells` (rows of the tissue).
pub fn subunit_mean(subunits: &[&[f64]], cells: &[usize]) -> Vec<f64> {
    let k = subunits.len() as f64;
    cells
        .iter()
        .map(|&i| subunits.iter().map(|s| s[i]).sum::<f64>() / k)
        .collect()
}

/// SpatialDM's global I of `ligand` and `receptor` (one value per cell of
/// `w`), its z and its p. `None` where SpatialDM would not test the pair
/// (either sums to 0); a constant ligand or receptor has a NaN I and z and
/// p = 1.
pub fn global_test(w: &Weights, ligand: &[f64], receptor: &[f64]) -> Option<(f64, f64, f64)> {
    if ligand.iter().sum::<f64>() <= 0.0 || receptor.iter().sum::<f64>() <= 0.0 {
        return None;
    }
    let (Some(l), Some(r)) = (standardised(ligand), standardised(receptor)) else {
        return Some((f64::NAN, f64::NAN, 1.0));
    };
    let i: f64 = (w.rows.iter().enumerate())
        .map(|(a, row)| r[a] * row.iter().map(|&(b, x)| x * l[b as usize]).sum::<f64>())
        .sum();
    let z = i / w.sd;
    let p = super::upper_normal_p(z);
    Some((i, z, if p.is_nan() { 1.0 } else { p }))
}
