//! Pair resolution: complexes split into subunits before gene matching,
//! the scarcest-subunit rule, and deduplication and program lookup on the
//! matched genes.

use super::super::pairs::{resolve_pairs, subunit_genes};
use super::super::targets::TargetSets;
use crate::util::common::*;
use data_beans::utilities::name_matching::GeneIndex;

fn panel(genes: &[&str]) -> (Vec<Box<str>>, GeneIndex) {
    let names: Vec<Box<str>> = genes.iter().map(|g| (*g).into()).collect();
    let index = GeneIndex::build(&names);
    (names, index)
}

#[test]
fn a_complex_matches_every_subunit_not_its_trailing_one() {
    let (names, index) = panel(&["SUBA4", "SUBB1", "LIGV1"]);
    assert_eq!(
        subunit_genes("SUBA4_SUBB1", &names, &index),
        Some(vec![0, 1])
    );
    assert_eq!(
        subunit_genes("suba4+subb1", &names, &index),
        Some(vec![0, 1])
    );
    assert_eq!(subunit_genes("LIGV1", &names, &index), Some(vec![2]));
}

#[test]
fn a_complex_with_a_missing_subunit_is_absent() {
    let (names, index) = panel(&["SUBB1", "LIGV1"]);
    assert_eq!(subunit_genes("SUBA4_SUBB1", &names, &index), None);
}

#[test]
fn a_panel_gene_with_an_underscore_is_one_gene() {
    let (names, index) = panel(&["ENSG0001_FOO_BAR", "FOO", "BAR"]);
    assert_eq!(subunit_genes("FOO_BAR", &names, &index), Some(vec![0]));
}

fn program() -> TargetSets {
    let mut s = TargetSets::default();
    s.add_table(
        "receptor\ttarget\nSUBA4_SUBB1\tT1\nSUBA4_SUBB1\tT2\nSUBA4_SUBB1\tT3\n\
         SUBA4_SUBB1\tT4\nSUBA4_SUBB1\tT5\nSUBA4_SUBB1\tSUBA4\n",
        false,
    )
    .unwrap();
    s
}

#[test]
fn pairs_resolve_complex_ligands_and_receptors_and_dedup_on_genes() {
    let (names, index) = panel(&[
        "SUBC1", "SUBC2", "SUBA4", "SUBB1", "T1", "T2", "T3", "T4", "T5",
    ]);
    let raw: Vec<(Box<str>, Box<str>)> = vec![
        ("SUBC1_SUBC2".into(), "SUBA4_SUBB1".into()),
        // The same genes spelt otherwise: kept once.
        ("subc2+subc1".into(), "SUBB1_SUBA4".into()),
        // A subunit absent from the data: dropped.
        ("SUBC1".into(), "SUBA4_SUBB7".into()),
    ];
    let programs = program().by_panel_genes(|n| subunit_genes(n, &names, &index));
    let pairs = resolve_pairs(raw, &names, &index, &programs, &HashMap::default());
    assert_eq!(pairs.len(), 1);
    let p = &pairs[0];
    assert_eq!(p.ligand_genes, [0, 1]);
    assert_eq!(p.receptor_genes, [2, 3]);
    // The receptor subunit listed as a target is purged.
    let targets: Vec<usize> = p.targets.iter().map(|t| t.0).collect();
    assert_eq!(targets, [4, 5, 6, 7, 8]);
}

/// `raw` resolved on `genes` with the response programs `sets`.
fn resolved(
    genes: &[&str],
    raw: &[(&str, &str)],
    sets: TargetSets,
) -> (Vec<super::super::pairs::Pair>, GeneIndex) {
    let (names, index) = panel(genes);
    let programs = sets.by_panel_genes(|n| subunit_genes(n, &names, &index));
    let raw = raw
        .iter()
        .map(|(l, r)| ((*l).into(), (*r).into()))
        .collect();
    let pairs = resolve_pairs(raw, &names, &index, &programs, &HashMap::default());
    (pairs, index)
}

#[test]
fn a_user_pair_program_reaches_the_pair_listed_under_another_spelling() {
    // The reference lists the complex as SUBA4_SUBB1 with a receptor-keyed
    // program; the user lists it as SUBA4+SUBB1 with a pair-keyed one.
    let mut sets = program();
    sets.add_table(
        "ligand\treceptor\ttarget\nLIGV1\tSUBA4+SUBB1\tU1\nLIGV1\tSUBA4+SUBB1\tU2\n\
         LIGV1\tSUBA4+SUBB1\tU3\nLIGV1\tSUBA4+SUBB1\tU4\nLIGV1\tSUBA4+SUBB1\tU5\n",
        false,
    )
    .unwrap();
    let genes = [
        "LIGV1", "SUBA4", "SUBB1", "T1", "T2", "T3", "T4", "T5", "U1", "U2", "U3", "U4", "U5",
    ];
    let (pairs, index) = resolved(
        &genes,
        &[("LIGV1", "SUBA4_SUBB1"), ("LIGV1", "SUBA4+SUBB1")],
        sets,
    );
    assert_eq!(pairs.len(), 1, "one pair, its genes listed twice");
    assert_eq!(
        &*pairs[0].receptor, "SUBA4_SUBB1",
        "under its first spelling"
    );
    let user: Vec<usize> = ["U1", "U2", "U3", "U4", "U5"]
        .iter()
        .map(|g| index.match_gene(g).unwrap())
        .collect();
    let targets: Vec<usize> = pairs[0].targets.iter().map(|t| t.0).collect();
    assert_eq!(targets, user, "the pair's own program beats its receptor's");
}

#[test]
fn every_receptor_of_the_ligand_is_purged_whatever_its_spelling() {
    // RECY is a receptor of the ligand, listed under another spelling of it.
    let mut sets = TargetSets::default();
    sets.add_table(
        "receptor\ttarget\nRECX\tT1\nRECX\tT2\nRECX\tT3\nRECX\tT4\nRECX\tT5\nRECX\tRECY\n",
        false,
    )
    .unwrap();
    let genes = [
        "SUBC1", "SUBC2", "RECX", "RECY", "T1", "T2", "T3", "T4", "T5",
    ];
    let (pairs, _) = resolved(
        &genes,
        &[("SUBC1_SUBC2", "RECX"), ("subc2+subc1", "RECY")],
        sets,
    );
    assert_eq!(pairs.len(), 1, "RECY's pair has no program");
    let targets: Vec<usize> = pairs[0].targets.iter().map(|t| t.0).collect();
    assert_eq!(targets, [4, 5, 6, 7, 8]);
    assert_eq!(pairs[0].n_removed, 1);
}

#[test]
fn a_complex_counts_as_its_scarcest_subunit() {
    let cols = vec![vec![3.0, 0.0, 2.0], vec![1.0, 5.0, 4.0]];
    assert_eq!(
        super::super::pairs::scarcest_subunit(&cols),
        [1.0, 0.0, 2.0]
    );
}
