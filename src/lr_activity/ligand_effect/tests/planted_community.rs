//! `pinto lra simulate --plant-link-community K`: the effect carried only
//! through community K's links (a share of them), and each run read on the
//! whole tissue, on K and on another community, as `--link-community` reads
//! them.

use super::lattice;
use super::simulate::{base, fixture, opts};
use crate::lr_activity::ligand_effect::simulate::{
    calibrate_producers, plant_link_community, simulate, ConfounderKind, PlantLinkCommunity,
    Scenario, SimCommunities, SimRow, SimShared,
};
use crate::lr_activity::ligand_effect::tissue::Tissue;

const SIDE: usize = 60;

/// Each lattice contact's community: 3 within the bottom-right 20 × 20 corner,
/// 1 within the left half, 2 for every other.
fn communities() -> Vec<i64> {
    let (_, pairs) = lattice(SIDE);
    let corner = |c: usize| c % SIDE >= SIDE - 20 && c / SIDE >= SIDE - 20;
    let left = |c: usize| c % SIDE < SIDE / 2;
    pairs
        .iter()
        .map(
            |&(i, j)| match (corner(i) && corner(j), left(i) && left(j)) {
                (true, _) => 3,
                (_, true) => 1,
                _ => 2,
            },
        )
        .collect()
}

fn planted(tissue: &Tissue, link_share: f64, other: Option<i64>) -> SimCommunities {
    let (_, pairs) = lattice(SIDE);
    let plant = PlantLinkCommunity {
        planted: 1,
        other,
        link_share,
    };
    plant_link_community(tissue, &pairs, &communities(), plant, 1, 17).unwrap()
}

#[test]
fn the_planted_links_are_a_share_of_the_communitys_links() {
    let f = fixture();
    let all = planted(&f.tissue, 1.0, None);
    let k = &all.planted.community.exposure_contacts;
    for row in 0..f.tissue.n() {
        assert_eq!(all.planted_links.degree(row), k.degree(row), "row {row}");
    }
    let links = |c: &crate::lr_activity::ligand_effect::contacts::Contacts| {
        (0..f.tissue.n()).map(|r| c.degree(r)).sum::<usize>() / 2
    };
    let some = planted(&f.tissue, 0.3, None);
    for row in 0..f.tissue.n() {
        for &to in &some.planted_links.adj[row] {
            assert!(
                k.adj[row].contains(&to),
                "{row}–{to} is no community-1 link"
            );
        }
    }
    let share = links(&some.planted_links) as f64 / links(k) as f64;
    assert!((0.25..0.35).contains(&share), "{share}");
}

#[test]
fn the_other_community_is_the_largest_one_left_unless_named() {
    let f = fixture();
    let by_default = planted(&f.tissue, 1.0, None);
    assert_eq!(by_default.planted.community.link_community, 1);
    let other = by_default.other.as_ref().unwrap();
    assert_eq!(other.community.link_community, 2);
    let named = planted(&f.tissue, 1.0, Some(3));
    assert_eq!(named.other.as_ref().unwrap().community.link_community, 3);
    // the planted community is never the other one
    let (_, pairs) = lattice(SIDE);
    let plant = PlantLinkCommunity {
        planted: 1,
        other: Some(1),
        link_share: 1.0,
    };
    assert!(plant_link_community(&f.tissue, &pairs, &communities(), plant, 1, 17).is_err());
}

fn run(f: &super::simulate::Fixture, c: &SimCommunities, effect_pve: f64) -> SimRow {
    let b = base(f);
    let shared = SimShared {
        producers: calibrate_producers(&f.tissue, b.ligand_counts),
        gene_fields: &[],
        field: None,
        reference_data: None,
        communities: Some(c),
    };
    let scen = Scenario {
        effect_pve,
        ligand_field_pve: 0.0,
        response_field_pve: 0.0,
        confounder: ConfounderKind::Bumps,
        rep: 1,
        ..Scenario::default()
    };
    simulate(&f.tissue, &b, &shared, &scen, &opts(), 5).unwrap()
}

#[test]
fn each_run_is_read_on_the_planted_and_the_other_community() {
    let f = fixture();
    let c = planted(&f.tissue, 1.0, None);
    let null = run(&f, &c, 0.0);
    let ids: Vec<(i64, bool)> = null
        .link_communities
        .iter()
        .map(|r| (r.link_community, r.planted))
        .collect();
    assert_eq!(ids, [(1, true), (2, false)]);
    for r in &null.link_communities {
        assert_eq!(r.truth, 0.0, "community {}", r.link_community);
        assert!(
            r.estimate.theta.is_finite(),
            "community {}",
            r.link_community
        );
    }
    // planted through community 1's links: its receivers carry the effect;
    // community 2's receivers carry it only where they touch community 1 too
    let effect = run(&f, &c, 0.1);
    let (k, other) = (&effect.link_communities[0], &effect.link_communities[1]);
    assert!(k.truth > 0.0, "{}", k.truth);
    assert!(
        other.truth.abs() < k.truth,
        "{} vs {}",
        other.truth,
        k.truth
    );
}
