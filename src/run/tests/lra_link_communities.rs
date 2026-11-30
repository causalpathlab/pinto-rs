//! `run_lra_link_communities` lists the communities of the link-community
//! table the run records, as `pinto lra link-communities` does.

use super::*;

#[test]
fn each_link_community_comes_with_its_links_receivers_and_whether_it_is_fitted() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = run_with_link_communities(dir.path(), true);
    let prefix = manifest.trim_end_matches(".pinto.json").to_string();

    let reply = link_communities(LinkCommunitiesToolArgs {
        run: prefix,
        min_receivers: Some(3),
    })
    .unwrap();
    let Content::Json(v) = &reply[1] else {
        panic!("no JSON reply")
    };
    let rows: Vec<(i64, u64, u64, bool)> = v["link_communities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["link_community"].as_i64().unwrap(),
                r["links"].as_u64().unwrap(),
                r["receivers"].as_u64().unwrap(),
                r["fitted"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(rows, [(0, 2, 3, true), (1, 1, 2, false)]);
    assert_eq!(v["min_receivers"], 3);
}
