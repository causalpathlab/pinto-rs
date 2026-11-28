//! view_lra's estimate and its potential-outcome shows: the estimate asked
//! for is the list's, and a pair whose fits cannot be made again leaves the
//! view as it was.

use super::lra::{lra_run, receivers};
use crate::view::color::Theme;
use crate::view::lra::PairShow;
use crate::view::mcp::{LraArgs, Open};
use crate::view::Base;
use serde_json::json;

#[test]
fn an_outcome_show_that_cannot_be_fitted_leaves_the_view_as_it_was() {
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

    let r = lra(&mut open, json!({"pair": "L1:R1", "estimate": "outcome"})).unwrap();
    assert_eq!(r["filter"]["estimate"], "outcome");
    assert_eq!(r["selected"]["pair"], "L1:R1");

    // the fixture's run has no lra inputs to fit again: refused, and the
    // pair, the show and the estimate stay as they were
    let e = lra(
        &mut open,
        json!({"pair": "G1:R1", "show": "effect", "estimate": "ipw"}),
    )
    .unwrap_err();
    assert!(!format!("{e:#}").is_empty());
    let v = open.lra.as_ref().unwrap();
    assert_eq!(v.show, PairShow::Classes);
    assert_eq!(v.table().rows[v.selected.unwrap()].name(), "L1:R1");
    let r = lra(&mut open, json!({})).unwrap();
    assert_eq!(r["filter"]["estimate"], "outcome");

    // classes asked for while an outcome show is not on: nothing fitted
    lra(&mut open, json!({"pair": "G1:R1", "show": "classes"})).unwrap();
}
