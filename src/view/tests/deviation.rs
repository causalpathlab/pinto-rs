//! Stage 2 (`pinto apply donor-deviation`) on the map: its tables read
//! back, each layer's pair values, and their means on the cells.

use super::fixture::synth_cells;
use crate::view::data::Geometry;
use crate::view::deviation::{donor_community_states, rank_genes, DeviationLayer, OnMap, Pick};
use legume_numeric::matrix::parquet::{write_named_table, Column};

fn boxed(v: &[&str]) -> Vec<Box<str>> {
    v.iter().map(|&s| s.into()).collect()
}

/// The four distinct pairs, each written `copies` times:
///
/// | pair | cells  | donor | community | state |
/// |------|--------|-------|-----------|-------|
/// | p0   | c0 c1  | D0    | k1        | 0     |
/// | p1   | c1 c2  | D0    | k1        | 1     |
/// | p2   | c2 c3  | D1    | k1        | −1    |
/// | p3   | c4 c5  | D1    | k2        | 0.5   |
///
/// and two genes' deviations (intercept, state axis): G0 is (1, 0) in D0
/// and 0 in D1; G1 is (−1, 2) in D0 and (0.5, 1) in D1. With `refits`,
/// three sections' refits of G0 in D0 at intercepts 1.1, 0.9 and 1.0, every
/// other deviation refitted as it is.
fn write_stage2(dir: &std::path::Path, copies: usize, refits: bool) -> String {
    write_stage2_on(dir, "c", copies, refits)
}

/// [`write_stage2`] on cells named `{cell}0`, `{cell}1`, …
pub(in crate::view) fn write_stage2_on(
    dir: &std::path::Path,
    cell: &str,
    copies: usize,
    refits: bool,
) -> String {
    let prefix = dir.join("s2").to_string_lossy().into_owned();
    let genes = boxed(&["G0", "G0", "G1", "G1"]);
    let donors = boxed(&["D0", "D1", "D0", "D1"]);
    let intercept = [1.0f32, 0.0, -1.0, 0.5];
    let axis = [0.0f32, 0.0, 2.0, 1.0];
    write_named_table(
        &format!("{prefix}.donor_gene_deviation.parquet"),
        "gene",
        &genes,
        &[
            ("donor".into(), Column::Str(&donors)),
            ("intercept".into(), Column::F32(&intercept)),
            ("state_axis_1".into(), Column::F32(&axis)),
        ],
    )
    .unwrap();
    if refits {
        let (mut g, mut d, mut s, mut i, mut a) = (vec![], vec![], vec![], vec![], vec![]);
        for (section, shift) in [("S0", 0.1f32), ("S1", -0.1), ("S2", 0.0)] {
            for r in 0..4 {
                g.push(genes[r].clone());
                d.push(donors[r].clone());
                s.push(section.into());
                i.push(intercept[r] + if r == 0 { shift } else { 0.0 });
                a.push(axis[r]);
            }
        }
        write_named_table(
            &format!("{prefix}.donor_gene_deviation_without_section.parquet"),
            "gene",
            &g,
            &[
                ("donor".into(), Column::Str(&d)),
                ("left_out_section".into(), Column::Str(&s)),
                ("intercept".into(), Column::F32(&i)),
                ("state_axis_1".into(), Column::F32(&a)),
            ],
        )
        .unwrap();
    }
    let pairs = [
        ("c0", "c1", "D0", "k1", 0.0f32, 1.0f32),
        ("c1", "c2", "D0", "k1", 1.0, 2.0),
        ("c2", "c3", "D1", "k1", -1.0, 3.0),
        ("c4", "c5", "D1", "k2", 0.5, 4.0),
    ];
    let mut cols: [Vec<Box<str>>; 5] = Default::default();
    let (mut state, mut mean, mut nearest) = (vec![], vec![], vec![]);
    for _ in 0..copies {
        for &(l, r, d, k, x, m) in &pairs {
            // D0 in two sections (p1 in S1), D1 in one
            let section_of = |l: &str| {
                if l.ends_with('1') && d == "D0" {
                    "S1"
                } else {
                    "S0"
                }
            };
            let (l, r) = (format!("{cell}{}", &l[1..]), format!("{cell}{}", &r[1..]));
            for (c, v) in cols
                .iter_mut()
                .zip([&*l, &*r, d, k, section_of(l.as_str())])
            {
                c.push(v.into());
            }
            state.push(x);
            mean.push(m);
            nearest.push(m / 2.0);
        }
    }
    let [left, right, donor, community, section] = cols;
    write_named_table(
        &format!("{prefix}.donor_pair_states.parquet"),
        "left_cell",
        &left,
        &[
            ("right_cell".into(), Column::Str(&right)),
            ("section".into(), Column::Str(&section)),
            ("donor".into(), Column::Str(&donor)),
            ("community".into(), Column::Str(&community)),
            ("nearest_matched_distance".into(), Column::F32(&nearest)),
            ("mean_matched_distance".into(), Column::F32(&mean)),
            ("state_axis_1".into(), Column::F32(&state)),
        ],
    )
    .unwrap();
    prefix
}

fn geom() -> Geometry {
    Geometry::from_cells(synth_cells(7, 1))
}

/// Each cell's mean of `layer` over its pairs, `None` where it has none.
fn on_cells(on: &OnMap, pick: &Pick) -> Vec<Option<f32>> {
    let (values, measured) = on.onto_cells(&on.pair_values(pick).unwrap(), 7);
    values
        .into_iter()
        .zip(measured)
        .map(|(v, m)| m.then_some(v))
        .collect()
}

fn close(got: &[Option<f32>], want: &[Option<f32>]) {
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(want) {
        match (g, w) {
            (Some(g), Some(w)) => assert!((g - w).abs() < 1e-5, "{got:?} vs {want:?}"),
            (g, w) => assert_eq!(g, w, "{got:?} vs {want:?}"),
        }
    }
}

#[test]
fn each_layer_is_its_pairs_value_averaged_onto_their_cells() {
    let dir = tempfile::tempdir().unwrap();
    let prefix = write_stage2(dir.path(), 1, false);
    let on = OnMap::open(&prefix, &geom()).unwrap();
    let pick = |layer, gene: Option<&str>, donor: Option<&str>| {
        Pick::new(&prefix, Some(layer), gene, donor)
    };

    // the positive gains, per pair: 1, 1 + 1, 0 (none positive), 1
    close(
        &on_cells(&on, &pick(DeviationLayer::PositiveGain, None, None)),
        &[
            Some(1.0),
            Some(1.5),
            Some(1.0),
            Some(0.0),
            Some(1.0),
            Some(1.0),
            None,
        ],
    );
    // k1 has two pairs of D0 and one of D1; k2 one of D1
    let (two, one) = (2.0 / 3.0, 1.0 / 3.0);
    close(
        &on_cells(&on, &pick(DeviationLayer::DonorShare, None, None)),
        &[
            Some(two),
            Some(two),
            Some(0.5),
            Some(one),
            Some(1.0),
            Some(1.0),
            None,
        ],
    );
    close(
        &on_cells(&on, &pick(DeviationLayer::MatchedDistance, None, None)),
        &[
            Some(1.0),
            Some(1.5),
            Some(2.5),
            Some(3.0),
            Some(4.0),
            Some(4.0),
            None,
        ],
    );
    close(
        &on_cells(
            &on,
            &pick(DeviationLayer::NearestMatchedDistance, None, None),
        ),
        &[
            Some(0.5),
            Some(0.75),
            Some(1.25),
            Some(1.5),
            Some(2.0),
            Some(2.0),
            None,
        ],
    );
    // G1 in each pair's own donor: −1, 1, −0.5, 1; without refits nothing fades
    close(
        &on_cells(&on, &pick(DeviationLayer::Gain, Some("G1"), None)),
        &[
            Some(-1.0),
            Some(0.0),
            Some(0.25),
            Some(-0.5),
            Some(1.0),
            Some(1.0),
            None,
        ],
    );
    // G1 as D1 at every pair's state: 0.5, 1.5, −0.5, 1
    close(
        &on_cells(&on, &pick(DeviationLayer::Gain, Some("G1"), Some("D1"))),
        &[
            Some(0.5),
            Some(1.0),
            Some(0.5),
            Some(-0.5),
            Some(1.0),
            Some(1.0),
            None,
        ],
    );
    let e = on
        .pair_values(&pick(DeviationLayer::Gain, Some("G9"), None))
        .unwrap_err();
    assert!(e.to_string().contains("G9 has no stage-2 deviation"), "{e}");
    let e = on
        .pair_values(&pick(DeviationLayer::Gain, Some("G1"), Some("D7")))
        .unwrap_err();
    assert!(e.to_string().contains("no donor D7"), "{e}");
}

#[test]
fn gain_z_is_the_section_jackknife_z_and_a_one_section_donor_is_said_not_hidden() {
    let dir = tempfile::tempdir().unwrap();
    let prefix = write_stage2(dir.path(), 1, true);
    let on = OnMap::open(&prefix, &geom()).unwrap();
    let s = &on.stage2;
    assert!(s.has_jackknife());
    // G0 in D0 at intercepts 1.1, 0.9, 1.0: se² = 2/3 · 0.02
    let se = (2.0f32 / 3.0 * 0.02).sqrt();
    let gain = s.gain(s.gene("G0").unwrap(), s.donor("D0").unwrap(), &[1.0, 0.0]);
    assert!((gain.log_gain - 1.0).abs() < 1e-5);
    assert!((gain.z - 1.0 / se).abs() < 1e-2, "{gain:?}");
    // a zero gain has z 0
    let g1 = s.gain(s.gene("G1").unwrap(), s.donor("D0").unwrap(), &[1.0, 0.5]);
    assert_eq!((g1.log_gain, g1.z), (0.0, 0.0));
    // the gain-z layer is that z per pair, the gain layer the gain as it is
    let pick = |layer| Pick::new(&prefix, Some(layer), Some("G0"), None);
    let z = on.pair_values(&pick(DeviationLayer::GainZ)).unwrap();
    assert!(
        (z[0] - 1.0 / se).abs() < 1e-2 && (z[1] - 1.0 / se).abs() < 1e-2,
        "{z:?}"
    );
    assert_eq!(&z[2..], [0.0, 0.0]);
    let raw = on.pair_values(&pick(DeviationLayer::Gain)).unwrap();
    assert_eq!(raw, [1.0, 1.0, 0.0, 0.0]);
    // D1's pairs are in one section: its z is computed all the same (its
    // refits all alike: infinite), and the fact is said beside it
    let d1 = s.gain(s.gene("G1").unwrap(), s.donor("D1").unwrap(), &[1.0, 0.5]);
    assert!(d1.z.is_infinite(), "{d1:?}");
    assert_eq!(s.donors_in_one_section(), ["D1"]);
    assert_eq!(s.pairs.sections_of_donor, [2, 1]);
    let note = crate::view::deviation::sections_note(s).unwrap();
    assert!(
        note.contains("1 of 2 donors") && note.contains("(D1)"),
        "{note}"
    );
}

#[test]
fn genes_rank_by_the_score_asked_over_each_donor_s_community_states() {
    use crate::view::deviation::RankBy;
    let dir = tempfile::tempdir().unwrap();
    let prefix = write_stage2(dir.path(), 10, false);
    let on = OnMap::open(&prefix, &geom()).unwrap();
    let s = &on.stage2;
    let states = donor_community_states(s);
    // (D0, k1) holds 20 pairs at mean state 0.5; (D1, k1) and (D1, k2) 10
    let pairs: Vec<usize> = states.iter().map(|st| st.pairs).collect();
    assert_eq!(pairs, [20, 10, 10]);
    let shown =
        |ranked: &[crate::view::deviation::Ranked]| -> Vec<(String, String, String, f32, usize)> {
            ranked
                .iter()
                .map(|r| {
                    (
                        s.genes[r.gene].to_string(),
                        s.donors[r.donor].to_string(),
                        s.pairs.community_names[r.community].to_string(),
                        r.gain.log_gain,
                        r.pairs,
                    )
                })
                .collect()
        };
    let as_rows =
        |v: &[(&str, &str, &str, f32, usize)]| -> Vec<(String, String, String, f32, usize)> {
            v.iter()
                .map(|&(g, d, k, x, n)| (g.into(), d.into(), k.into(), x, n))
                .collect()
        };
    // G0: 1 in D0 anywhere; G1: 1 in D1 at k2's state 0.5 (0 in D0 at 0.5)
    let by_gain = rank_genes(s, &states, None, RankBy::LogGain, 10);
    assert_eq!(
        shown(&by_gain),
        as_rows(&[("G0", "D0", "k1", 1.0, 20), ("G1", "D1", "k2", 1.0, 10)])
    );
    // D0's states alone: G1 is 0 there, listed last, not left out
    let d0 = rank_genes(
        s,
        &states,
        Some(s.donor("D0").unwrap()),
        RankBy::LogGain,
        10,
    );
    assert_eq!(
        shown(&d0),
        as_rows(&[("G0", "D0", "k1", 1.0, 20), ("G1", "D0", "k1", 0.0, 20)])
    );
    // without refits every z is NaN: ranked by z, the genes keep their order
    let by_z = rank_genes(s, &states, None, RankBy::Z, 10);
    assert_eq!(by_z.len(), 2);
    assert!(by_z.iter().all(|r| r.gain.z.is_nan()));
}

#[test]
fn a_stage2_record_opens_the_stage1_run_it_names_found_beside_it() {
    let dir = tempfile::tempdir().unwrap();
    let prefix = write_stage2(dir.path(), 1, false);
    let record = format!("{prefix}.donor_deviation.json");
    // named from another folder: not there as named, but beside the record
    std::fs::write(&record, r#"{"stage1_run": "elsewhere/s1"}"#).unwrap();
    let e = crate::view::deviation::stage1_run_of(&record).unwrap_err();
    assert!(e.to_string().contains("is not there"), "{e}");
    std::fs::write(dir.path().join("s1.pinto.json"), "{}").unwrap();
    let stage1 = crate::view::deviation::stage1_run_of(&record).unwrap();
    assert_eq!(stage1, dir.path().join("s1"));

    let args = super::view_args(&record, &["--gene", "G1"]);
    let opened = crate::view::deviation::opened_from_record(&args)
        .unwrap()
        .unwrap();
    assert_eq!(opened.prefix.as_deref(), Some(&*stage1.to_string_lossy()));
    assert_eq!(opened.deviation.as_deref(), Some(record.as_str()));
    let pick = crate::view::deviation::asked(&opened).unwrap();
    assert_eq!(pick.layer, DeviationLayer::Gain);
    assert_eq!(pick.gene.as_deref(), Some("G1"));
}

#[test]
fn a_still_of_a_stage2_layer_names_the_flags_that_draw_it_again() {
    let dir = tempfile::tempdir().unwrap();
    let prefix = write_stage2(dir.path(), 1, false);
    let geom = geom();
    let on = OnMap::open(&prefix, &geom).unwrap();
    let grid = crate::view::index::Grid::build(&geom.x, &geom.y, geom.bounds(), 6.0);
    let pick = Pick::new(&prefix, None, Some("G1"), Some("D1"));
    let map = on.map(&pick, 99.0, &grid, geom.n()).unwrap();
    assert_eq!(map.deviation.as_ref(), Some(&pick));
    assert!(
        map.title().contains("log gain of G1 in donor D1"),
        "{}",
        map.title()
    );
    assert!(map.scale.signed());
    // a share's ramp ends at 1 whatever the clip
    let share = Pick::new(&prefix, Some(DeviationLayer::DonorShare), None, None);
    assert_eq!(on.map(&share, 50.0, &grid, geom.n()).unwrap().top, 1.0);
}

/// The text part of a `view_map` reply, as JSON.
fn state_of(content: &[legume_mcp::Content]) -> serde_json::Value {
    content
        .iter()
        .find_map(|c| match c {
            legume_mcp::Content::Text(t) => serde_json::from_str(t).ok(),
            _ => None,
        })
        .expect("a state")
}

#[test]
fn view_open_takes_stage2_s_record_and_view_map_picks_its_layers() {
    use crate::view::mcp::{MapArgs, Open};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let (run, _) = super::lra::lra_run(dir.path());
    let prefix = write_stage2_on(dir.path(), "d_", 10, true);
    let record = format!("{prefix}.donor_deviation.json");
    std::fs::write(&record, json!({"stage1_run": run}).to_string()).unwrap();

    let mut open = Open::open_any(&record, None).unwrap();
    let summary = open.summary();
    assert_eq!(summary["deviation"]["layer"], "positive-gain", "{summary}");
    assert_eq!(summary["deviation"]["donors"], json!(["D0", "D1"]));
    let ranked = summary["deviation"]["ranked_genes"].as_array().unwrap();
    assert!(
        !ranked.is_empty()
            && ranked
                .iter()
                .all(|r| r["log_gain"].is_number() && r["pairs"].is_number())
    );

    let mut map = |a: serde_json::Value| {
        let a: MapArgs = serde_json::from_value(a).unwrap();
        open.map(a).map(|c| state_of(&c))
    };
    // a gene is its gain; a donor stays with it
    let s = map(json!({"gene": "G1"})).unwrap();
    assert_eq!(s["deviation"]["layer"], "gain");
    assert_eq!(s["deviation"]["gene"], "G1");
    assert!(s["gene"].is_null(), "a gain is no gene of the run's: {s}");
    assert!(s["legend"]["middle"].is_string(), "diverging: {s}");
    let s = map(json!({"donor": "D1"})).unwrap();
    assert_eq!(
        (&s["deviation"]["gene"], &s["deviation"]["donor"]),
        (&json!("G1"), &json!("D1"))
    );
    let e = map(json!({"donor": "D7"})).unwrap_err().to_string();
    assert!(e.contains("no donor D7"), "{e}");
    // a call that fails keeps the stage 2 shown
    let e = map(json!({"deviation": dir.path().join("none").to_string_lossy()}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("is not there"), "{e}");
    let s = map(json!({})).unwrap();
    assert_eq!(s["deviation"]["donor"], "D1", "{s}");
    let shown = s["deviation"]["stage2"].as_str().unwrap();
    assert!(shown.ends_with("s2.donor_deviation.json"), "{s}");
    let s = map(json!({"deviation_layer": "donor-share"})).unwrap();
    assert_eq!(s["deviation"]["layer"], "donor-share");
    assert!(s["deviation"]["gene"].is_null());
    assert_eq!(s["legend"]["top"], "1.00");
    // a community layer draws the groups again, and stage 2 is left
    let s = map(json!({"layer": "argmax"})).unwrap();
    assert!(s["deviation"].is_null() && s["gene"].is_null(), "{s}");
    let e = map(json!({"deviation_layer": "gain"}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("give deviation"), "{e}");
    let s = map(json!({"deviation": prefix, "deviation_layer": "matched-distance"})).unwrap();
    assert_eq!(s["deviation"]["layer"], "matched-distance");
}
