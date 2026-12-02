//! Response programs: formats, precedence, merging, the purge of
//! signalling genes, and lookup by the genes a key names.

use crate::lr_activity::ligand_effect::pairs::subunit_genes;
use crate::lr_activity::ligand_effect::targets::{ProgramsByGenes, TargetSet, TargetSets};
use data_beans::utilities::name_matching::GeneIndex;

fn names(set: &[(Box<str>, f32)]) -> Vec<&str> {
    set.iter().map(|(g, _)| g.as_ref()).collect()
}

/// The ligands and receptors the tests name, as the data's genes.
const PANEL: [&str; 16] = [
    "LIGB1", "LIGB2", "LIGD1", "LIGE1", "LIGV1", "RECB1", "RECB2", "RECB3", "RECD1", "RECE1",
    "SUBA4", "SUBB1", "R1", "R2", "R3", "GENE6",
];

/// `sets` on [`PANEL`], looked up by the names' genes.
struct OnPanel {
    names: Vec<Box<str>>,
    index: GeneIndex,
    programs: ProgramsByGenes,
}

impl OnPanel {
    fn new(sets: TargetSets) -> Self {
        let names: Vec<Box<str>> = PANEL.iter().map(|g| (*g).into()).collect();
        let index = GeneIndex::build(&names);
        let programs = sets.by_panel_genes(|n| subunit_genes(n, &names, &index));
        Self {
            names,
            index,
            programs,
        }
    }

    fn program(&self, ligand: &str, receptor: &str, banned: &[&str]) -> Option<(TargetSet, usize)> {
        let genes = |n: &str| subunit_genes(n, &self.names, &self.index).expect("on the panel");
        self.programs
            .for_pair(&genes(ligand), &genes(receptor), banned)
    }
}

#[test]
fn receptor_keyed_table_with_signed_weights() {
    let mut s = TargetSets::default();
    s.add_table(
        "receptor\ttarget\tweight\nRECB1\tGENE2\t0.8\nRECB1\tGENE3\t-0.4\nRECB1\tLIGB1\t0.5\n",
        false,
    )
    .unwrap();
    let (set, removed) = OnPanel::new(s)
        .program("LIGB1", "RECB1", &["LIGB1", "RECB1", "RECB2"])
        .unwrap();
    assert_eq!(names(&set), ["GENE2", "GENE3"]);
    assert_eq!(set[1].1, -0.4);
    assert_eq!(removed, 1, "the ligand listed as a target is purged");
}

#[test]
fn pair_beats_receptor_beats_ligand() {
    let mut s = TargetSets::default();
    s.add_gmt("LIGB1\tby ligand\tA\tB\nRECB1\tby receptor\tC\nLIGB1_RECB1\tby pair\tD\n");
    s.settle_gmt_names(&[]);
    let s = OnPanel::new(s);
    assert_eq!(names(&s.program("LIGB1", "RECB1", &[]).unwrap().0), ["D"]);
    assert_eq!(
        names(&s.program("LIGB1", "RECB3", &[]).unwrap().0),
        ["A", "B"]
    );
    assert!(s.program("LIGD1", "RECD1", &[]).is_none());
}

#[test]
fn files_merge_and_duplicates_sum() {
    let mut s = TargetSets::default();
    s.add_table("ligand,target,weight\nLIGE1,GENE1,1\n", true)
        .unwrap();
    s.add_table("ligand\ttarget\nLIGE1\tgene1\nLIGE1\tGENE4\n", false)
        .unwrap();
    let (set, _) = OnPanel::new(s).program("lige1", "RECE1", &[]).unwrap();
    assert_eq!(names(&set), ["GENE1", "GENE4"]);
    assert_eq!(
        set[0].1, 2.0,
        "a target listed twice keeps the sum of its weights"
    );
}

#[test]
fn every_receptor_of_the_ligand_is_purged() {
    let mut s = TargetSets::default();
    s.add_gmt("LIGB1\tx\tRECB2\tRECB3\tGENE5\n");
    let (set, removed) = OnPanel::new(s)
        .program("LIGB1", "RECB1", &["RECB2", "RECB3"])
        .unwrap();
    assert_eq!(names(&set), ["GENE5"]);
    assert_eq!(removed, 2);
}

#[test]
fn a_table_needs_a_key_and_a_target() {
    let mut s = TargetSets::default();
    assert!(s.add_table("gene\tweight\nA\t1\n", false).is_err());
    assert!(s.add_table("target\nA\n", false).is_err());
    assert!(s
        .add_table("ligand\ttarget\tweight\nA\tB\tlots\n", false)
        .is_err());
}

#[test]
fn hub_targets_score_low_specificity() {
    let mut s = TargetSets::default();
    s.add_gmt("R1\tx\tGENE6\tA\nR2\tx\tGENE6\tB\nR3\tx\tGENE6\tC\n");
    let spec = s.specificity();
    // GENE6 is in all 3 sets: ln(4/4) = 0; A in one: ln(4/2).
    assert!(spec["GENE6"].abs() < 1e-6);
    assert!((spec["A"] - (4.0f32 / 2.0).ln()).abs() < 1e-6);
}

fn pairs(list: &[(&str, &str)]) -> Vec<(Box<str>, Box<str>)> {
    list.iter()
        .map(|(l, r)| ((*l).into(), (*r).into()))
        .collect()
}

#[test]
fn a_gmt_name_used_whole_as_a_complex_keys_that_receptor() {
    let mut s = TargetSets::default();
    s.add_gmt("RECB1_RECB2\tcomplex\tGENE5\nLIGB1_RECB1_RECB2\tpair\tGENE2\n");
    s.settle_gmt_names(&pairs(&[
        ("LIGB1", "RECB1_RECB2"),
        ("LIGB2", "RECB1_RECB2"),
        ("RECB1", "RECB2"),
    ]));
    let s = OnPanel::new(s);
    // The complex's set keys the receptor, not the pair RECB1-RECB2.
    assert_eq!(
        names(&s.program("LIGB2", "RECB1_RECB2", &[]).unwrap().0),
        ["GENE5"]
    );
    assert!(s.program("RECB1", "RECB2", &[]).is_none());
    // A pair name splits where it names a listed pair.
    assert_eq!(
        names(&s.program("LIGB1", "RECB1_RECB2", &[]).unwrap().0),
        ["GENE2"]
    );
}

#[test]
fn an_unlisted_gmt_name_with_underscore_is_a_ligand_receptor_pair() {
    let mut s = TargetSets::default();
    s.add_gmt("LIGE1_RECE1\tpair\tGENE1\n");
    s.settle_gmt_names(&pairs(&[("LIGB1", "RECB1")]));
    assert_eq!(
        names(&OnPanel::new(s).program("LIGE1", "RECE1", &[]).unwrap().0),
        ["GENE1"]
    );
}

#[test]
fn a_set_is_found_by_the_genes_its_key_names_whatever_the_spelling() {
    let mut s = TargetSets::default();
    s.add_table(
        "ligand\treceptor\ttarget\nLIGV1\tSUBA4+SUBB1\tGENE1\n",
        false,
    )
    .unwrap();
    s.add_table("ligand,receptor,target\nligv1,subb1:suba4,GENE4\n", true)
        .unwrap();
    let s = OnPanel::new(s);
    // Two spellings of one complex merge as two files' sets do, and a
    // third finds them.
    assert_eq!(
        names(&s.program("LIGV1", "SUBB1_SUBA4", &[]).unwrap().0),
        ["GENE1", "GENE4"]
    );
}

#[test]
fn a_gmt_complex_name_matches_the_pair_list_whatever_the_spelling() {
    let mut s = TargetSets::default();
    s.add_gmt("SUBB1_SUBA4\tcomplex\tGENE5\n");
    s.settle_gmt_names(&pairs(&[("LIGV1", "SUBA4+SUBB1")]));
    // The receptor complex's set, not a pair SUBB1-SUBA4.
    let s = OnPanel::new(s);
    assert_eq!(
        names(&s.program("LIGV1", "SUBA4+SUBB1", &[]).unwrap().0),
        ["GENE5"]
    );
    assert!(s.program("SUBB1", "SUBA4", &[]).is_none());
}
