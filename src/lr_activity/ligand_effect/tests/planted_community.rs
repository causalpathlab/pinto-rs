//! `pinto lra simulate --causal-link-communities M`: each planted pair's
//! effect carried through a few link communities' links (a share of them),
//! calibrated within each community, and each run read on the whole tissue
//! and on every community as `--link-community` reads them.

use super::lattice;
use super::simulate::{base, fixture, opts, Fixture};
use super::{code, community_reads};
use crate::lr_activity::ligand_effect::receivers::receiver_rows;
use crate::lr_activity::ligand_effect::simulate::{
    calibrate_producers, combine_effect_terms, plant_link_communities, simulate,
    within_bin_variance, ConfounderKind, EffectTermOn, PlantLinkCommunities, Scenario,
    SimCommunities, SimRow, SimShared,
};
use crate::lr_activity::ligand_effect::tissue::Tissue;

const SIDE: usize = 60;

/// Each lattice contact's community: 3 within the bottom-right 20 × 20
/// corner, 1 within the left half, 2 for every other.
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

pub(super) fn planted(
    tissue: &Tissue,
    (max_causal, link_share, read_cap): (usize, f64, Option<usize>),
    min_receivers: usize,
) -> anyhow::Result<SimCommunities> {
    let (coords, pairs) = lattice(SIDE);
    let (_, row_of) = receiver_rows(&coords, &pairs);
    let plant = PlantLinkCommunities {
        max_causal,
        link_share,
        read_cap,
    };
    plant_link_communities(
        tissue,
        (&pairs, &row_of),
        &communities(),
        Some(plant),
        min_receivers,
        17,
    )
}

#[test]
fn the_communities_come_largest_first_each_carrying_a_share_of_its_links() {
    let f = fixture();
    let all = planted(&f.tissue, (1, 1.0, None), 1).unwrap();
    let ids: Vec<i64> = all
        .communities
        .iter()
        .filter_map(|c| c.link_community())
        .collect();
    assert_eq!(ids, [1, 2, 3], "largest first");
    for c in &all.communities {
        let own = &c.view.community.exposure_contacts;
        assert_eq!(c.carrying.links(), own.links());
    }
    let some = planted(&f.tissue, (1, 0.3, None), 1).unwrap();
    let (mut carried, mut links) = (0, 0);
    for c in &some.communities {
        let own = &c.view.community.exposure_contacts;
        for row in 0..f.tissue.n() {
            for to in &c.carrying.adj[row] {
                assert!(own.adj[row].contains(to), "{row}–{to} is not its own link");
            }
        }
        (carried, links) = (carried + c.carrying.links(), links + own.links());
    }
    let share = carried as f64 / links as f64;
    assert!((0.27..0.33).contains(&share), "{share}");
    // a community with too few receivers is not one of them
    let large = planted(&f.tissue, (1, 1.0, None), 500).unwrap();
    assert_eq!(large.communities.len(), 2);
}

#[test]
fn a_planted_run_draws_one_to_m_causal_communities_and_reads_them_always() {
    let f = fixture();
    let c = planted(&f.tissue, (2, 1.0, Some(1)), 1).unwrap();
    let mut sizes = [0usize; 3];
    for seed in 0..200 {
        let causal = c.causal(true, seed);
        assert!((1..=2).contains(&causal.len()), "{causal:?}");
        assert!(causal.windows(2).all(|w| w[0] < w[1]), "{causal:?}");
        sizes[causal.len()] += 1;
        // the largest, and every causal one
        let read = c.read(&causal);
        assert!(read.contains(&0));
        assert!(causal.iter().all(|k| read.contains(k)));
    }
    assert!(sizes[1] > 50 && sizes[2] > 50, "{sizes:?}");
    assert!(
        c.causal(false, 3).is_empty(),
        "no effect, no causal community"
    );
}

/// Two terms on disjoint rows, one with twice the other's spread: each is
/// standardized among its own rows, so they explain equal shares, and their
/// sum explains `effect_pve` among the responders.
#[test]
fn each_community_term_is_standardized_among_its_own_receivers() {
    let n = 400;
    let bin: Vec<usize> = (0..n).map(|i| i % 2).collect();
    let first: Vec<bool> = (0..n).map(|i| i < n / 2).collect();
    let wave = |i: usize, size: f64| size * ((i * 7 % 13) as f64 - 6.0);
    let term = |inside: &[bool], size: f64| EffectTermOn {
        x: (0..n)
            .map(|i| if inside[i] { wave(i, size) } else { 0.0 })
            .collect(),
        among: inside.to_vec(),
    };
    let second: Vec<bool> = first.iter().map(|&a| !a).collect();
    let responds = vec![true; n];
    let pve = 0.04;
    let lift = combine_effect_terms(
        &[term(&first, 1.0), term(&second, 2.0)],
        &responds,
        &bin,
        pve,
    );
    let total = within_bin_variance(&lift, &responds, &bin);
    assert!((total - pve).abs() < 1e-9, "{total}");
    let on = |inside: &[bool]| within_bin_variance(&lift, inside, &bin);
    let (a, b) = (on(&first), on(&second));
    assert!((a - b).abs() < 1e-9 * a.max(b), "{a} vs {b}");
    // nothing off the responders
    let some: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
    let lift = combine_effect_terms(&[term(&first, 1.0)], &some, &bin, pve);
    assert!((0..n).filter(|&i| !some[i]).all(|i| lift[i] == 0.0));
}

fn run(f: &Fixture, c: &SimCommunities, effect_pve: f64) -> SimRow {
    let b = base(f);
    let shared = SimShared {
        producers: calibrate_producers(&f.tissue, b.ligand_counts),
        gene_fields: &[],
        field: None,
        reference_data: None,
        communities: Some(c),
        cell_types: None,
        effect_sign_mix: 0.0,
        export: None,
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
fn each_run_is_read_on_every_community_its_causal_ones_marked() {
    let f = fixture();
    let c = planted(&f.tissue, (1, 1.0, None), 1).unwrap();
    let null = run(&f, &c, 0.0);
    let read: Vec<i64> = community_reads(&null).iter().map(|r| code(r)).collect();
    assert_eq!(read, [1, 2, 3]);
    assert!(null.causal_link_communities.is_empty());
    for r in &community_reads(&null) {
        assert!(!r.causal());
        assert_eq!(r.truth, 0.0, "community {}", code(r));
    }
    // planted through one community: its read is the causal one, with the
    // effect; the others carry it only where they share its receivers
    let effect = run(&f, &c, 0.1);
    let [k] = effect.causal_link_communities[..] else {
        panic!("{:?}", effect.causal_link_communities)
    };
    let causal: Vec<_> = community_reads(&effect)
        .into_iter()
        .filter(|r| r.causal())
        .collect();
    assert_eq!(causal.len(), 1);
    assert_eq!(code(causal[0]), k);
    assert!(causal[0].truth > 0.0, "{}", causal[0].truth);
    for r in community_reads(&effect).iter().filter(|r| !r.causal()) {
        assert!(
            r.truth.abs() < causal[0].truth,
            "{} vs {}",
            r.truth,
            causal[0].truth
        );
    }
}
