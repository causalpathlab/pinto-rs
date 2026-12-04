//! How ligands are grouped for their batched propensity fits: a ligand of
//! many pairs may keep a full set of propensities per pair, each at its own
//! threshold, and takes that share of the memory budget.

use super::super::memory::{ligand_chunks, ligand_share_memory};
use super::simulate::fixture;

#[test]
fn a_ligand_of_many_pairs_takes_its_pairs_share_of_the_budget() {
    let tissue = &fixture().tissue;
    let own = crate::lr_activity::ligand_effect::fits::ligand_col_count(tissue);
    let sizes = |c: Vec<&[Vec<usize>]>| c.iter().map(|x| x.len()).collect::<Vec<_>>();
    let one_pair: Vec<Vec<usize>> = (0..25).map(|k| vec![k]).collect();
    // no bound but the batch: at most 48 ligands a chunk
    let many: Vec<Vec<usize>> = (0..100).map(|k| vec![k]).collect();
    assert_eq!(
        sizes(ligand_chunks(&many, tissue, Some(usize::MAX), 3)),
        [48, 48, 4]
    );
    // half the budget holds ten one-pair ligands
    let budget = 2 * 10 * ligand_share_memory(1, own, tissue, 3);
    assert_eq!(
        sizes(ligand_chunks(&one_pair, tissue, Some(budget), 3)),
        [10, 10, 5]
    );
    // a ligand of thirty pairs holds more than that alone: a chunk of its own
    let mut groups = vec![(100..130).collect::<Vec<usize>>()];
    groups.extend(one_pair);
    assert!(ligand_share_memory(30, own, tissue, 3) > budget / 2);
    assert_eq!(
        sizes(ligand_chunks(&groups, tissue, Some(budget), 3)),
        [1, 10, 10, 5]
    );
    assert!(ligand_chunks(&[], tissue, Some(budget), 3).is_empty());
}
