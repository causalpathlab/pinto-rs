//! NICHES's neighbourhood-to-cell signalling (Raredon et al. 2022; the
//! algorithm of NICHES 1.2's `ComputeEdgelist` and `RunNeighborhoodToCell`
//! at their defaults), on the expression it is given:
//!
//! - edges: mutual nearest neighbours, each cell's [`K`] nearest others
//!   (its `k + 1` nearest, itself first), an edge where each is among the
//!   other's, and every cell's edge to itself;
//! - a complex is the product of its subunits;
//! - each receiving cell `j`'s value is `R_j · mean_{i → j} L_i` over its
//!   incoming edges, itself among them (`blend = "mean"`).
//!
//! NICHES gives one value per cell and no test. Its neighbours are found
//! within each section (sections laid far apart).

use super::nearest::{by_group, Grid, Rows};

/// NICHES's default `k`.
pub const K: usize = 4;

/// Each cell's incoming edges: the cells that send to it, itself among
/// them.
pub struct Neighbourhoods {
    incoming: Rows<u32>,
}

impl Neighbourhoods {
    /// The mutual `k` nearest neighbours of the cells at `points`, within
    /// their groups of `group` (sections).
    pub fn new(points: &[(f64, f64)], group: &[u32], k: usize) -> Self {
        let n = points.len();
        let mut nearest: Vec<Vec<u32>> = vec![Vec::new(); n];
        for members in &by_group(group) {
            let grid = Grid::new(points, members);
            for &a in members {
                let mut near: Vec<u32> = (grid.nearest(points, a, k + 1, None).into_iter())
                    .map(|(b, _)| b as u32)
                    .collect();
                near.sort_unstable();
                nearest[a] = near;
            }
        }
        let among = |a: usize, b: u32| nearest[a].binary_search(&b).is_ok();
        let incoming = (0..n)
            .map(|j| {
                (nearest[j].iter().copied())
                    .filter(|&i| among(i as usize, j as u32))
                    .collect()
            })
            .collect();
        Self {
            incoming: Rows::pack(incoming),
        }
    }

    /// The bytes it holds.
    pub fn bytes(&self) -> usize {
        self.incoming.bytes()
    }
}

/// A complex as NICHES reads it: its subunits' product, on the cells
/// `cells` (rows of the tissue).
pub fn subunit_product(subunits: &[&[f64]], cells: &[usize]) -> Vec<f64> {
    cells
        .iter()
        .map(|&i| subunits.iter().map(|s| s[i]).product())
        .collect()
}

/// Each cell's neighbourhood-to-cell value: its receptor times the mean
/// ligand over its incoming edges (one value per cell of `n`).
pub fn neighborhood_to_cell(n: &Neighbourhoods, ligand: &[f64], receptor: &[f64]) -> Vec<f64> {
    (n.incoming.iter().enumerate())
        .map(|(j, from)| {
            let mean = from.iter().map(|&i| ligand[i as usize]).sum::<f64>() / from.len() as f64;
            receptor[j] * mean
        })
        .collect()
}
