//! Sequential adjustment: on a tissue where cell type drives both who is
//! exposed and how strongly a receiver responds, with no ligand effect at
//! all, the unadjusted difference, the section-only and spatial estimates are fooled and the
//! identity step is not. The nested designs share the full matrix.

use super::{estimate_pair, lattice, lattice_contacts, lattice_cut, overlap_terms};
use crate::lr_activity::ligand_effect::confounders::{
    depth_basis, freq_per_section, CONTACT_COUNT_COLS, DEPTH_COLS,
};
use crate::lr_activity::ligand_effect::crossfit::Design;
use crate::lr_activity::ligand_effect::estimate::PairData;
use crate::lr_activity::ligand_effect::folds::spatial_folds;
use crate::lr_activity::ligand_effect::options::EffectOpts;
use crate::lr_activity::ligand_effect::overlap::*;
use crate::lr_activity::ligand_effect::rows::EffectRow;
use crate::lr_activity::ligand_effect::tissue::{Tissue, TissueInputs, TissueOpts, STEP_NAMES};
use crate::util::common::Mat;
use nalgebra::DMatrix;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Gamma, Poisson, StandardNormal};

const SIDE: usize = 60;

struct World {
    tissue: Tissue,
    ligand: Vec<f64>,
    receptor: Vec<f64>,
    response: Vec<(u32, f32)>,
}

/// Two sections (left and right halves) of a grid whose cells touch their
/// four neighbours. Cell type comes in random 2×2 clumps, finer than any
/// spatial smooth: type 1 makes the ligand, so its receivers are more often
/// exposed, and responds more strongly on its own. The ligand does nothing.
/// The identity projection is pure noise; type enters only through
/// `cell_type`.
fn world(seed: u64) -> World {
    world_confounded_by(Confounder::Receiver, seed)
}

/// Whose cell type drives the response.
#[derive(Clone, Copy, PartialEq)]
enum Confounder {
    /// The receiver's own, in clumps ([`world`]).
    Receiver,
    /// The neighbours': type is drawn cell by cell, type 1 makes the ligand,
    /// and a receiver responds by the share of type 1 among its contacts,
    /// whatever its own type.
    Sender,
}

fn world_confounded_by(kind: Confounder, seed: u64) -> World {
    let mut rng = SmallRng::seed_from_u64(seed);
    let n = SIDE * SIDE;
    let half = SIDE / 2;
    // No contact crosses between the two halves.
    let (coords, pairs) = lattice_cut(SIDE, |i, j| j == i + 1 && j % SIDE == half);
    let section: Vec<Box<str>> = (0..n)
        .map(|i| if i % SIDE < half { "a" } else { "b" }.into())
        .collect();
    let clumps = SIDE / 2;
    let clump_type: Vec<u32> = (0..clumps * clumps)
        .map(|_| (rng.random::<f64>() < 0.5) as u32)
        .collect();
    let ty: Vec<u32> = (0..n)
        .map(|i| match kind {
            Confounder::Receiver => clump_type[(i / SIDE / 2) * clumps + (i % SIDE) / 2],
            Confounder::Sender => (rng.random::<f64>() < 0.5) as u32,
        })
        .collect();
    // Share of type 1 among each cell's contacts.
    let mut near = vec![(0.0f64, 0.0f64); n];
    for &(i, j) in &pairs {
        for (a, b) in [(i, j), (j, i)] {
            near[a].0 += ty[b] as f64;
            near[a].1 += 1.0;
        }
    }
    let identity = Mat::from_fn(4, n, |_, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        e as f32
    });
    // Receptor in identity bin 0 only, independent of type.
    let identity_bin: Vec<usize> = (0..n).map(|i| (i % 3 == 0) as usize).collect();
    let receptor: Vec<f64> = identity_bin
        .iter()
        .map(|&b| (b == 0) as u8 as f64)
        .collect();
    let log1p_depth = vec![(500.0f32).ln_1p(); n];
    let tissue = Tissue::build(
        &TissueInputs {
            coords: &coords,
            section: &section,
            pairs: &pairs,
            identity: &identity,
            identity_bin: &identity_bin,
            log1p_depth: &log1p_depth,
            cell_type: Some(&ty),
            region: None,
            link_community: None,
        },
        &TissueOpts {
            folds: 4,
            tile: 6.0,
            ..TissueOpts::default()
        },
    )
    .unwrap();
    assert_eq!(tissue.n(), n, "every cell has a contact");
    let ligand: Vec<f64> = ty
        .iter()
        .map(|&t| {
            let p = if t == 1 { 0.4 } else { 0.05 };
            if rng.random::<f64>() < p {
                3.0
            } else {
                0.0
            }
        })
        .collect();
    let response: Vec<(u32, f32)> = ty
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| {
            // Overdispersed, so a neighbour mean (the spillover column) is
            // a poor proxy for a receiver's type.
            let mean = match kind {
                Confounder::Receiver if t == 1 => 6.0,
                Confounder::Receiver => 1.5,
                Confounder::Sender => 1.5 + 4.5 * near[i].0 / near[i].1,
            };
            let rate: f64 = Gamma::new(1.0, mean).unwrap().sample(&mut rng);
            let x = Poisson::new(rate.max(1e-9)).unwrap().sample(&mut rng) as f32;
            (x > 0.0).then_some((i as u32, x))
        })
        .collect();
    World {
        tissue,
        ligand,
        receptor,
        response,
    }
}

/// The pooled row of a world's one pair.
fn pooled_effects(w: &World) -> Vec<EffectRow> {
    let targets = [(1.0, w.response.as_slice())];
    estimate_pair(
        &w.tissue,
        &PairData {
            ligand: "L",
            receptor: "R",
            ligand_counts: &w.ligand,
            receptor_counts: &w.receptor,
            subunits: Default::default(),
            shuffle_seed: 7,
            targets: &targets,
            reweighted: None,
            n_removed: 0,
        },
        &EffectOpts {
            threshold: Some(0.0),
            competences: &[0.5],
            nuisance: NuisanceOpts::default(),
            ..EffectOpts::default()
        },
    )
    .unwrap()
}

/// The unadjusted difference of the pooled row shows an effect where none is
/// planted, and the full adjustment removes it.
fn assert_fooled_then_adjusted(rows: &[EffectRow]) {
    let (unadj, full) = (rows[0].effects.unadj, rows[0].effects.competent);
    let report = format!(
        "unadj {:.3}, full {:.3} ± {:.3}",
        unadj.theta, full.theta, full.se
    );
    assert!(
        unadj.theta > 0.1,
        "unadjusted difference not fooled: {report}"
    );
    assert!(full.z().abs() < 3.0, "still biased: {report}");
    assert!(full.theta.abs() < 0.25 * unadj.theta, "{report}");
}

/// Sender cell type is a measured confounder: where the neighbours' type
/// drives both the exposure and the response, and the receiver's own type
/// and the identity projection say nothing of it, the neighbours' type
/// shares in the design remove what the unadjusted difference shows.
#[test]
fn sender_cell_type_confounding_is_removed() {
    let w = world_confounded_by(Confounder::Sender, 11);
    assert_fooled_then_adjusted(&pooled_effects(&w));
}

#[test]
fn cell_type_confounding_is_removed_by_the_identity_step() {
    let rows = pooled_effects(&world(7));
    assert_eq!(rows.len(), 3, "pooled plus two sections");
    let pooled = &rows[0];
    let steps = [
        pooled.effects.steps[0],
        pooled.effects.steps[1],
        pooled.effects.steps[2],
        pooled.effects.competent,
    ];
    let report = format!(
        "unadj {:.3}; {}",
        pooled.effects.unadj.theta,
        STEP_NAMES
            .iter()
            .chain(&["full"])
            .zip(&steps)
            .map(|(s, e)| format!("{s} {:.3} ± {:.3}", e.theta, e.se))
            .collect::<Vec<_>>()
            .join(", ")
    );
    assert!(
        pooled.effects.unadj.theta > 0.2,
        "unadjusted difference not fooled: {report}"
    );
    for (name, e) in STEP_NAMES.iter().zip(&steps).take(2) {
        assert!(e.z() > 3.0, "{name} step not fooled: {report}");
    }
    for e in &steps[2..] {
        assert!(e.z().abs() < 3.0, "identity step still biased: {report}");
        assert!(
            e.theta.abs() < 0.25 * pooled.effects.unadj.theta,
            "{report}"
        );
    }
    for r in &rows[1..] {
        assert!(r.effects.steps[0].theta.is_nan());
        assert!(r.effects.steps[1].se.is_nan());
        assert!(r.effects.steps[2].theta.is_nan());
        assert!(r.effects.competent.theta.is_finite());
    }
}

/// A section line's jackknife deletes the tiles of its own section, while
/// its contrast with the rest deletes every tile of the tissue, the rest's
/// too: its df counts more clusters than the section holds.
#[test]
fn the_contrast_with_the_rest_deletes_every_tile_of_the_tissue() {
    use crate::lr_activity::ligand_effect::fits::Rows;
    use crate::lr_activity::ligand_effect::jackknife::scope_tiles;
    let w = world(7);
    let tiles = scope_tiles(&w.tissue, Rows::cells(&w.tissue));
    assert_eq!(tiles.len(), 3, "pooled plus two sections");
    let mut both: Vec<u32> = [tiles[1].clone(), tiles[2].clone()].concat();
    both.sort_unstable();
    assert_eq!(tiles[0], both, "the pooled list is every tile, once");
    let rows = pooled_effects(&w);
    for k in 1..3 {
        let (line, own) = (&rows[k], tiles[k].len());
        assert_eq!(line.jackknife.replicates, own);
        let v = line.effects.versus_rest;
        assert!(
            v.se.is_finite() && v.df > (own - 1) as f64,
            "section {k}: vs-rest df {} over {own} own tiles",
            v.df
        );
    }
}

/// Two sections on the same coordinates (each slide has its own frame), with
/// opposite smooth fields that raise both the ligand and the response; the
/// ligand does nothing.
fn opposite_fields_world(seed: u64) -> World {
    let mut rng = SmallRng::seed_from_u64(seed);
    let side = 44;
    let per = side * side;
    let n = 2 * per;
    let at = |i: usize| ((i % per) % side, (i % per) / side);
    let (grid, _) = lattice(side);
    let coords = [grid.clone(), grid].concat();
    let section: Vec<Box<str>> = (0..n)
        .map(|i| if i < per { "a" } else { "b" }.into())
        .collect();
    let pairs = lattice_contacts(side, 2);
    let field: Vec<f64> = (0..n)
        .map(|i| {
            let wave = (std::f64::consts::TAU * at(i).0 as f64 / side as f64).sin();
            if i < per {
                wave
            } else {
                -wave
            }
        })
        .collect();
    let identity = Mat::from_fn(4, n, |_, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        e as f32
    });
    let identity_bin: Vec<usize> = (0..n).map(|i| (i % 3 == 0) as usize).collect();
    let receptor: Vec<f64> = identity_bin
        .iter()
        .map(|&b| (b == 0) as u8 as f64)
        .collect();
    let log1p_depth = vec![(500.0f32).ln_1p(); n];
    let tissue = Tissue::build(
        &TissueInputs {
            coords: &coords,
            section: &section,
            pairs: &pairs,
            identity: &identity,
            identity_bin: &identity_bin,
            log1p_depth: &log1p_depth,
            cell_type: None,
            region: None,
            link_community: None,
        },
        &TissueOpts {
            folds: 4,
            tile: 6.0,
            ..TissueOpts::default()
        },
    )
    .unwrap();
    let ligand: Vec<f64> = field
        .iter()
        .map(|&f| (rng.random::<f64>() < 0.05 + 0.15 * (f + 1.0)) as u8 as f64 * 3.0)
        .collect();
    let response: Vec<(u32, f32)> = field
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| {
            let rate: f64 = Gamma::new(1.0, 3.0 * f.exp()).unwrap().sample(&mut rng);
            let x = Poisson::new(rate.max(1e-9)).unwrap().sample(&mut rng) as f32;
            (x > 0.0).then_some((i as u32, x))
        })
        .collect();
    World {
        tissue,
        ligand,
        receptor,
        response,
    }
}

/// Each section has its own smooth field: one shared across sections that
/// overlap in coordinates would fit their average and leave the rest.
#[test]
fn a_smooth_field_is_adjusted_for_within_each_section() {
    assert_fooled_then_adjusted(&pooled_effects(&opposite_fields_world(13)));
}

/// The steps are nested column prefixes of the one matrix: each view
/// borrows `design.x` (no other `n × p` matrix exists; a step owns only its
/// `p × p` Grams), and the cell-type columns sit inside the identity step.
#[test]
fn steps_are_nested_prefixes_of_one_matrix() {
    let w = world(3);
    let t = &w.tissue;
    let o = TissueOpts::default();
    // Intercept and one section indicator; then each section's smooths,
    // the two sharing the frequencies of one; then receiver and neighbour
    // identity (4 + 4), one cell-type indicator and the neighbours' share
    // of that type; depth last.
    let section = 2;
    let spatial = section + o.scales.len() * 2 * freq_per_section(o.n_freq, 2);
    let identity = spatial + 4 + 4 + 1 + 1;
    let widths: Vec<usize> = t.steps.iter().map(|s| s.design.p()).collect();
    assert_eq!(widths, [section, spatial, identity]);
    assert_eq!(t.design.p(), identity + DEPTH_COLS + CONTACT_COUNT_COLS);
    for s in &t.steps {
        assert!(std::ptr::eq(s.design.view(&t.design).x, &*t.design.x));
    }
}

/// The overlap terms on a prefix, which reuses the full Grams' submatrix,
/// equal those of a design built from a copy of the prefix columns.
#[test]
fn prefix_terms_match_a_copied_design() {
    let n = 900;
    let mut rng = SmallRng::seed_from_u64(5);
    let coords: Vec<(f32, f32)> = (0..n).map(|i| ((i % 30) as f32, (i / 30) as f32)).collect();
    let cf = spatial_folds(&coords, &vec![0u32; n], &[6.0], 4, 5);
    let x = DMatrix::<f32>::from_fn(n, 5, |_, j| {
        if j == 0 {
            1.0
        } else {
            let e: f64 = StandardNormal.sample(&mut rng);
            e as f32
        }
    });
    let full = Design::new(x, &cf);
    let small = Design::new(full.x.columns(0, 3).clone_owned(), &cf);
    let t: Vec<bool> = (0..n)
        .map(|i| rng.random::<f64>() < 1.0 / (1.0 + (-full.x[(i, 1)] as f64).exp()))
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| full.x[(i, 1)] as f64 + 0.3 * t[i] as u8 as f64 + full.x[(i, 4)] as f64)
        .collect();
    let extra: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    let pair = PairInputs {
        t: &t,
        y: &y,
        extra: &[&extra],
        modifiers: &[],
    };
    let opts = NuisanceOpts::default();
    let prefix = full.prefix(3);
    let a = overlap_terms(prefix.view(&full), &cf, &pair, &opts).unwrap();
    let b = overlap_terms(small.view(), &cf, &pair, &opts).unwrap();
    let c = overlap_terms(full.view(), &cf, &pair, &opts).unwrap();
    for i in 0..n {
        assert!((a.h[i] - b.h[i]).abs() < 1e-6, "h at {i}");
        assert!((a.num[i] - b.num[i]).abs() < 1e-5, "num at {i}");
    }
    let differs = (0..n).any(|i| (a.num[i] - c.num[i]).abs() > 1e-3);
    assert!(differs, "dropping a confounder changes the fit");
}

/// The receiver's depth enters piecewise linearly: the log depth, then a
/// hinge at each knot that is zero up to it and rises with slope one past
/// it, so a curved effect of depth is adjusted for, not only its slope.
#[test]
fn depth_basis_is_hinged_at_its_quantiles() {
    let d: Vec<f64> = (0..101).map(|i| i as f64 / 10.0).collect();
    let basis = depth_basis(&d);
    assert_eq!(basis.len(), DEPTH_COLS - 1);
    assert_eq!(basis[0], d);
    for (col, knot) in basis[1..].iter().zip([2.0, 4.0, 6.0, 8.0]) {
        for (&v, &x) in col.iter().zip(&d) {
            assert!(
                (v - (x - knot).max(0.0)).abs() < 1e-9,
                "knot {knot} at {x}: {v}"
            );
        }
    }
    assert!(depth_basis(&[]).iter().all(|c| c.is_empty()));
}
