//! Region labels: their confounder columns and their scopes.

use crate::lr_activity::ligand_effect::confounders::region_levels;
use crate::lr_activity::ligand_effect::tissue::{scope_rows, section_label, Scope};

/// Within each section every region but the most common gets a column, so
/// a region that two sections share gets one in each.
#[test]
fn region_columns_are_per_section_without_the_commonest() {
    let section = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
    let region = [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 0];
    assert_eq!(region_levels(&section, &region), [(0, 1), (1, 0), (1, 2)]);
    // A tie goes to the smaller code as the reference.
    assert_eq!(region_levels(&[0, 0], &[3, 1]), [(0, 3)]);
    // One region everywhere: no column.
    assert!(region_levels(&[0, 1], &[4, 4]).is_empty());
}

#[test]
fn region_scopes_take_their_rows() {
    let scopes = [
        Scope::All,
        Scope::Region(1),
        Scope::Section(0),
        Scope::Region(0),
    ];
    let section = [0, 1, 0, 1];
    let region = [1, 1, 0, 2];
    let rows = scope_rows(&scopes, &section, None, Some(&region));
    assert_eq!(rows, [vec![0, 1, 2, 3], vec![0, 1], vec![0, 2], vec![2]]);
}

#[test]
fn a_section_named_like_a_region_row_is_prefixed() {
    assert_eq!(&*section_label("region:x"), "section:region:x");
    assert_eq!(&*section_label("S1"), "S1");
}

// * Planting in one region (`lra-simulate --plant-region`)

use super::lattice;
use crate::lr_activity::input::UNASSIGNED;
use crate::lr_activity::ligand_effect::effects::ScopeEffects;
use crate::lr_activity::ligand_effect::field_methods::FieldMethodResults;
use crate::lr_activity::ligand_effect::output::sim_summary;
use crate::lr_activity::ligand_effect::pipeline::planted_region;
use crate::lr_activity::ligand_effect::rows::EffectRow;
use crate::lr_activity::ligand_effect::simulate::{Scenario, SimRow, StratumKey, StratumRead};
use crate::lr_activity::ligand_effect::tissue::{Tissue, TissueInputs, TissueOpts};
use crate::util::common::Mat;

/// A grid, its left half region R1 and its right half R2.
fn region_tissue() -> Tissue {
    let side = 30;
    let n = side * side;
    let (coords, pairs) = lattice(side);
    let bin: Vec<usize> = (0..n).map(|i| (i / side) / 10).collect();
    let identity = Mat::from_fn(2, n, |k, i| bin[i] as f32 * (k as f32 + 1.0));
    let section: Vec<Box<str>> = vec!["s0".into(); n];
    let depth = vec![100f32.ln_1p(); n];
    let codes: Vec<u32> = (0..n).map(|i| u32::from(i % side >= side / 2)).collect();
    let names: Vec<Box<str>> = ["R1", "R2", UNASSIGNED].map(Into::into).to_vec();
    Tissue::build(
        &TissueInputs {
            coords: &coords,
            section: &section,
            pairs: &pairs,
            identity: &identity,
            identity_bin: &bin,
            log1p_depth: &depth,
            cell_type: None,
            region: Some((&codes, &names)),
            link_community: None,
        },
        &TissueOpts {
            folds: 4,
            tile: 6.0,
            ..TissueOpts::default()
        },
    )
    .unwrap()
}

/// `--plant-region` names a region of `--region`; the error for one that
/// is not lists the regions it could name, `unassigned` not among them.
#[test]
fn a_planted_region_is_one_of_the_regions_named() {
    let t = region_tissue();
    assert_eq!(planted_region(&t, Some("R2")).unwrap(), Some(1));
    assert_eq!(planted_region(&t, None).unwrap(), None);
    for wrong in ["nope", UNASSIGNED] {
        let e = planted_region(&t, Some(wrong)).unwrap_err().to_string();
        assert!(e.contains("(has R1, R2)"), "{e}");
    }
}

/// One benchmark run planted in region `code`, every estimate missing.
pub(super) fn planted_run(code: u32) -> SimRow {
    let nan = f64::NAN;
    SimRow {
        ligand: "GENE1".into(),
        receptor: "GENE2".into(),
        scenario: Scenario {
            effect_pve: 0.1,
            region: Some(code),
            ..Scenario::default()
        },
        misclassified: nan,
        seconds: 0.0,
        field_sha256: None,
        strata: vec![StratumRead {
            stratum: StratumKey::Whole,
            sign: 1.0,
            truth: nan,
            truth_exposed: nan,
            reached_share: nan,
            row: EffectRow::pending(ScopeEffects::none(), FieldMethodResults::NONE),
        }],
        causal_link_communities: Vec::new(),
    }
}

/// The planted region goes by its name in the run's summary.
#[test]
fn the_planted_region_is_printed_by_name() {
    let summary = sim_summary(&[planted_run(1)], Some("R2"));
    assert!(summary.contains("planted in region R2"), "{summary}");
    assert!(!summary.contains("region 1"), "{summary}");
}

/// The table names the planted region, and gives it back to the
/// comparison read from it.
#[cfg(feature = "view")]
#[test]
fn the_planted_region_is_written_by_name() {
    use crate::lr_activity::ligand_effect::output::{
        read_planted_region, read_sim_runs, scenario_counts, write_sim,
    };
    let rows = [planted_run(1)];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("o.lra-simulate.parquet");
    let path = path.to_str().unwrap();
    write_sim(
        path,
        &rows,
        Some("R2"),
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    let planted = read_planted_region(path);
    assert_eq!(planted.as_deref(), Some("R2"));
    let c = scenario_counts(&read_sim_runs(path).unwrap(), planted.as_deref());
    assert!(c[0].0.ends_with("planted in region R2"), "{}", c[0].0);
    // Planted everywhere, the table names no region.
    let everywhere = SimRow {
        scenario: Scenario {
            region: None,
            ..rows[0].scenario
        },
        ..rows[0].clone()
    };
    write_sim(
        path,
        &[everywhere],
        None,
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    assert_eq!(read_planted_region(path), None);
}

// * The planted region read as a stratum (`lra-simulate --plant-region`)

use super::simulate::opts;
use crate::lr_activity::ligand_effect::contacts::competence;
use crate::lr_activity::ligand_effect::simulate::{GroupRole, SimBase};

/// The real counts a run on [`region_tissue`] calibrates from: a ligand a
/// share of every identity bin detects, and a receptor that bins 0 and 1
/// detect in every cell and bin 2 in one of five, so bin 2 is not competent.
struct RegionPair {
    ligand: Vec<f64>,
    receptor: Vec<f64>,
    competent: Vec<bool>,
}

fn region_pair(t: &Tissue) -> RegionPair {
    let bin = &t.identity_bin;
    let ligand = (0..t.n())
        .map(|i| if i % 3 == 0 { 6.0 } else { 0.0 })
        .collect();
    let detected: Vec<bool> = (0..t.n()).map(|i| bin[i] < 2 || i % 5 == 0).collect();
    RegionPair {
        ligand,
        receptor: detected
            .iter()
            .map(|&d| 2.0 * f64::from(u8::from(d)))
            .collect(),
        competent: competence(bin, &detected, 0.5),
    }
}

/// One run of effect PVE `effect_pve` planted in region `region` (none:
/// everywhere), one program gene of three bin means.
fn region_run(t: &Tissue, p: &RegionPair, (effect_pve, region): (f64, Option<u32>)) -> SimRow {
    let base = SimBase {
        ligand: "L",
        receptor: "R",
        ligand_counts: &p.ligand,
        target_weights: &[1.0],
        target_bin_means: &[3.0, 2.0, 2.5],
        competent: &p.competent,
        receptor_counts: &p.receptor,
        receptor_subunits: None,
        confounder_gene: None,
        reference_position_of_target: None,
    };
    let scen = Scenario {
        effect_pve,
        region,
        rep: 1,
        ..Scenario::default()
    };
    super::run_sim(t, &base, &scen, &opts(), 7).unwrap()
}

/// Planted in a region, a run is read on the region as on any stratum: its
/// row of the pooled fit as `lra --region` writes it (`section`
/// `region:<name>`, its receivers, lra's estimators with their tile
/// jackknife, every field method on them), against the region's truths,
/// after the whole tissue's row, which carries the no-spill fit and its own
/// jackknife record as regular `lra`'s pooled row does.
#[test]
fn the_planted_region_is_a_stratum_with_every_method() {
    let t = region_tissue();
    let p = region_pair(&t);
    let r = region_run(&t, &p, (0.1, Some(1)));
    assert_eq!(r.strata[0].stratum, StratumKey::Whole);
    let region = r.planted_region().expect("the planted region's read");
    assert_eq!(region.stratum, StratumKey::PlantedRegion(1));
    assert_eq!(r.strata[1].stratum, StratumKey::PlantedRegion(1));
    assert_eq!(&*region.row.section, "region:R2");
    assert_eq!(region.row.n_receivers, t.region_rows(1).unwrap().len());
    assert_eq!((region.sign, region.role()), (1.0, GroupRole::Causal));
    assert!(region.reached_share > 0.0 && region.truth > 0.0);
    let e = region.estimate();
    assert!(e.theta.is_finite() && e.se.is_finite(), "{e:?}");
    assert!(region.row.jackknife.replicates > 0);
    assert!(region.row.jackknife.competent.is_finite());
    let fm = &region.row.field_methods;
    for m in [fm.spatialdm_bivariate_moran, fm.niches_contact_score] {
        assert!(m.statistic.is_finite(), "{m:?}");
    }
    // not the whole tissue's: the region's own receivers
    let whole = r.whole();
    assert_ne!(
        fm.niches_contact_score.statistic,
        whole.row.field_methods.niches_contact_score.statistic
    );
    assert!(whole.row.jackknife.replicates > 0);
    assert!(
        whole.row.effects.nospill.theta.is_finite(),
        "no-spill fit read"
    );
}

/// A null run (no effect drawn) reaches no receiver wherever it would have
/// been planted: every stratum reads as untouched, with no sign.
#[test]
fn a_null_run_reaches_no_receiver() {
    let t = region_tissue();
    let p = region_pair(&t);
    for region in [None, Some(1)] {
        let r = region_run(&t, &p, (0.0, region));
        assert_eq!(r.strata.len(), 1 + usize::from(region.is_some()));
        for s in &r.strata {
            assert_eq!(s.reached_share, 0.0, "{:?}", s.stratum);
            assert_eq!(s.sign, 0.0, "{:?}", s.stratum);
            assert_eq!(s.role(), GroupRole::Untouched, "{:?}", s.stratum);
        }
    }
}

/// The simulate table's `region_*` columns are the planted region's line of
/// the by-stratum table, which sits after the whole tissue's under the
/// same keys, told apart by `section`.
#[test]
fn the_region_columns_are_the_region_line_of_the_by_stratum_table() {
    use crate::lr_activity::ligand_effect::output::{write_sim, write_sim_strata};
    use legume_numeric::matrix::parquet::read_table_columns;
    let t = region_tissue();
    let p = region_pair(&t);
    let rows = [region_run(&t, &p, (0.1, Some(1)))];
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let table = format!("{out}.lra-simulate.parquet");
    write_sim(
        &table,
        &rows,
        Some("R2"),
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    let strata = write_sim_strata(
        &out,
        (&rows, None),
        &[],
        crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead::BOTH,
    )
    .unwrap();
    let keys = ["link_community", "receiver_type", "section"];
    let (s, x) = read_table_columns(&strata, &keys, &["effect_dr", "effect_dr_p"]).unwrap();
    let lines: Vec<[&str; 3]> = (0..s[0].len())
        .map(|i| [&*s[0][i], &*s[1][i], &*s[2][i]])
        .collect();
    assert_eq!(lines, [["all", "*", "all"], ["all", "*", "region:R2"]]);
    use super::stratum_kind::{assert_every_line_names_its_stratum_kind, kind_set};
    assert_eq!(
        assert_every_line_names_its_stratum_kind(&strata, &keys),
        kind_set(&["whole", "region"])
    );
    let (_, y) = read_table_columns(&table, &[], &["region_estimate", "region_p"]).unwrap();
    assert_eq!((y[0][0], y[1][0]), (x[0][1], x[1][1]));
    assert!(y[0][0].is_finite());
}
