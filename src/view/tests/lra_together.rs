//! Several lra pairs drawn together: each responder and each link takes
//! the pair the hand computation (exposure quantiles, shares) says, and
//! what the CLI's pair list, `view_lra together` and `view_map` return.

use super::lra::{lra_run, receivers};
use super::lra_links::{grid_pairs, links_on};
use crate::lr_activity::ligand_effect::frame::PairMap;
use crate::view::color::Theme;
use crate::view::data::NO_CLUSTER;
use crate::view::lra::{LraView, Together, MOST_PAIRS};
use crate::view::Base;

/// The pairs drawn together: two of the fixture's full table.
const PAIRS: [&str; 2] = ["L1:R1", "G1:R1"];

/// Row `r`'s exposure quantile for `map`, counted by hand.
fn quantile(map: &PairMap, r: usize) -> f64 {
    let scope: Vec<usize> = (0..map.n()).filter(|&i| map.in_scope(i)).collect();
    let below = scope
        .iter()
        .filter(|&&i| map.exposure[i] <= map.exposure[r])
        .count();
    below as f64 / scope.len() as f64
}

#[test]
fn pairs_together_colour_responders_and_links_by_quantile() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let mut v = LraView::new(base.run.tables()).unwrap().unwrap();
    v.receivers = Some(receivers(&base, contacts));
    assert!(v.draw_together(&base, 0).is_err(), "nothing marked");
    v.mark_names(&PAIRS[..1]).unwrap();
    let e = v.draw_together(&base, 0).unwrap_err().to_string();
    assert!(e.contains("two or more"), "one pair is drawn alone: {e}");
    v.mark_names(&PAIRS).unwrap();
    let rows = v.marked_rows();
    let names: Vec<String> = rows.iter().map(|r| r.name()).collect();
    assert_eq!(names, ["L1:R1", "G1:R1"], "in the table's order");
    let rx = v.receivers.as_ref().unwrap();
    let maps: Vec<PairMap> = rows
        .iter()
        .map(|r| {
            let t = r.threshold.is_finite().then_some(r.threshold);
            rx.frame.pair(&r.ligand, &r.receptor, t).unwrap()
        })
        .collect();
    let mut t = Together::new(&base, rx, &rows, 0, None).unwrap();

    // each responder: the pair it responds to at the highest quantile
    let row_of = |c: usize| rx.frame.cell.iter().position(|&x| x == c).unwrap();
    let mut responders = 0;
    for (c, &got) in t.classes.comm.cluster.iter().enumerate() {
        let r = row_of(c);
        // the first at the highest quantile, as the map takes it
        let want = (0..2)
            .filter(|&p| maps[p].exposed[r] && maps[p].competent[r])
            .fold(None, |best: Option<usize>, p| match best {
                Some(b) if quantile(&maps[b], r) >= quantile(&maps[p], r) => Some(b),
                _ => Some(p),
            });
        assert_eq!(got, want.map_or(NO_CLUSTER, |p| p as u16), "cell {c}");
        responders += want.is_some() as usize;
    }
    let legend = t.legend();
    assert_eq!(legend.iter().map(|l| l.2).sum::<usize>(), responders);
    assert!(responders > 0);

    // each link: the pair with the largest share times its receiver's quantile
    let pairs = grid_pairs();
    let links = links_on(&base, &pairs);
    let led = t.led_links(&links, rx);
    let pair_of = led.pair_of.as_ref().unwrap();
    let mut active = 0;
    for (e, &(i, j)) in pairs.iter().enumerate() {
        let (a, b) = (row_of(i), row_of(j));
        let weight = |p: usize, from, to| maps[p].share(from, to) * quantile(&maps[p], to);
        // the first strictly largest, as the map takes it
        let best = (0..2)
            .flat_map(|p| [(weight(p, a, b), p), (weight(p, b, a), p)])
            .fold((0., 0), |best, w| if w.0 > best.0 { w } else { best });
        assert!(led.in_scope[e]);
        if best.0 > 0. {
            active += 1;
            assert_eq!(pair_of[e] as usize, best.1, "link {i}-{j}");
        }
    }
    assert_eq!(led.counts.1, active);
    assert!(active > 0);
}

#[test]
fn too_many_pairs_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let rx = receivers(&base, contacts);
    let v = LraView::new(base.run.tables()).unwrap().unwrap();
    let row = v.rows()[0].clone();
    let rows = vec![row; MOST_PAIRS + 1];
    let e = Together::new(&base, &rx, &rows, 0, None)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("at most"), "{e}");
}

#[test]
fn view_lra_draws_the_marked_pairs_together_and_view_map_says_so() {
    use crate::view::mcp::{LraArgs, MapArgs, Open};
    use legume_mcp::Content;
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let mut open = Open::new(&prefix, None).unwrap();
    let lra = |open: &mut Open, a: serde_json::Value| {
        let a: LraArgs = serde_json::from_value(a).unwrap();
        open.lra_with(a, &|_| {})
    };
    lra(&mut open, json!({})).unwrap();
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    open.lra.as_mut().unwrap().receivers = Some(receivers(&base, contacts));

    // nothing marked: said why, nothing drawn together
    let r = lra(&mut open, json!({"together": true})).unwrap();
    assert!(r["together"]["error"]
        .as_str()
        .unwrap()
        .contains("two or more"));

    let r = lra(&mut open, json!({"mark": PAIRS, "together": true})).unwrap();
    let pairs = r["together"]["pairs"].as_array().unwrap();
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0]["pair"], "L1:R1");
    let a: MapArgs = serde_json::from_value(json!({})).unwrap();
    let out = open.map(a).unwrap();
    let Content::Text(state) = &out[1] else {
        panic!("the state after the image")
    };
    let state: serde_json::Value = serde_json::from_str(state).unwrap();
    assert_eq!(state["pairs"].as_array().unwrap().len(), 2, "{state}");

    // a view_map of groups stays so through a view_lra that only lists
    let a: MapArgs = serde_json::from_value(json!({"show": "communities"})).unwrap();
    open.map(a).unwrap();
    lra(&mut open, json!({"search": "L1"})).unwrap();
    let a: MapArgs = serde_json::from_value(json!({})).unwrap();
    let out = open.map(a).unwrap();
    let Content::Text(state) = &out[1] else {
        panic!("the state after the image")
    };
    assert!(!state.contains("\"pairs\""), "groups again: {state}");

    let r = lra(&mut open, json!({"together": false, "pair": "L1:R1"})).unwrap();
    assert!(r["together"].is_null());
}

#[test]
fn a_link_community_table_is_named_and_picked_by_its_label() {
    use crate::view::mcp::{LraArgs, Open};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    // a community's table the manifest does not record, read by its path
    let path = format!("{prefix}.lra.link-community-3.parquet");
    std::fs::copy(format!("{prefix}.lra.parquet"), &path).unwrap();
    let mut open = Open::new(&prefix, None).unwrap();
    let lra = |open: &mut Open, a: serde_json::Value| {
        let a: LraArgs = serde_json::from_value(a).unwrap();
        open.lra_with(a, &|_| {})
    };
    let r = lra(&mut open, json!({"table": path})).unwrap();
    assert_eq!(r["table"], "link community 3");
    let r = lra(&mut open, json!({"table": "full"})).unwrap();
    assert_eq!(r["table"], "full table");
    let r = lra(&mut open, json!({"table": "Link Community 3"})).unwrap();
    assert_eq!(r["table"], "link community 3");
    // a pair list names the marginal run's subset, never a community's
    let r = lra(&mut open, json!({"table": "L1:R1"})).unwrap();
    assert_eq!(r["table"], "only L1:R1");
    let r = lra(&mut open, json!({"table": "link community 3"})).unwrap();
    assert_eq!(r["table"], "link community 3");
    // a pair it lacks: the error names the table
    let e = lra(&mut open, json!({"pair": "NOPE:X"}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("in link community 3;"), "{e}");
}
