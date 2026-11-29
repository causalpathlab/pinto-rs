//! The individual effect as the map draws it: each responder averaged with
//! its responding neighbours, one with few pulled towards the mean over
//! all, and each section on its own scale.

use crate::view::data::Rect;
use crate::view::index::Grid;
use crate::view::lra::individual_effect::{
    neighbourhood_mean, scaled_by_section, SECTION_MIN_RESPONDERS,
};

/// A 5 × 5 lattice, one unit apart; cell `(col, row)` is `row * 5 + col`.
fn lattice() -> (Vec<f32>, Vec<f32>, Grid) {
    let (x, y): (Vec<f32>, Vec<f32>) = (0..25).map(|i| ((i % 5) as f32, (i / 5) as f32)).unzip();
    let grid = Grid::build(&x, &y, Rect::from_corners(0., 0., 4., 4.), 2.);
    (x, y, grid)
}

#[test]
fn a_responder_is_averaged_with_its_responding_neighbours() {
    let (x, y, grid) = lattice();
    let mut values = vec![0f32; 25];
    let mut measured = vec![false; 25];
    // two responders side by side, and one alone in the far corner
    for (i, v) in [(0, 2.), (1, 4.), (24, 10.)] {
        values[i] = v;
        measured[i] = true;
    }
    values[12] = 7.; // a cell without a value keeps it, and adds nothing
    let one_section = vec![0u16; 25];
    let cells = (x.as_slice(), y.as_slice(), one_section.as_slice(), &grid);

    // within one spacing, no pull: the pair share their mean, the lone one
    // keeps its own
    let plain = neighbourhood_mean(cells, (&values, &measured), (1.1, 0.));
    assert_eq!(
        (plain[0], plain[1], plain[24], plain[12]),
        (3., 3., 10., 7.)
    );

    // one prior cell at the mean over every responder, 16/3
    let pulled = neighbourhood_mean(cells, (&values, &measured), (1.1, 1.));
    let overall = 16. / 3.;
    assert!((pulled[24] - (10. + overall) / 2.).abs() < 1e-5);
    assert!((pulled[0] - (6. + overall) / 3.).abs() < 1e-5);
    assert_eq!(pulled[12], 7.);

    // the same two side by side but in two sections: never averaged
    let mut two_sections = vec![0u16; 25];
    two_sections[1] = 1;
    let cells = (x.as_slice(), y.as_slice(), two_sections.as_slice(), &grid);
    let apart = neighbourhood_mean(cells, (&values, &measured), (1.1, 0.));
    assert_eq!((apart[0], apart[1]), (2., 4.));
}

#[test]
fn each_section_is_put_on_its_own_scale() {
    // two sections with enough responders each: their own tops, 4 and 20
    let n = SECTION_MIN_RESPONDERS;
    let mut values: Vec<f32> = (0..n).map(|i| if i == 0 { 4. } else { 1. }).collect();
    values.extend((0..n).map(|i| if i == 0 { 20. } else { 10. }));
    let mut section = vec![0u16; n];
    section.extend(vec![1u16; n]);
    // and a third with one responder: the whole map's top, 20
    values.push(10.);
    section.push(2);
    let measured = vec![true; values.len()];
    let scaled = scaled_by_section((&values, &measured), &section, 100.);
    assert_eq!((scaled[0], scaled[1]), (1., 0.25));
    assert_eq!((scaled[n], scaled[n + 1]), (1., 0.5));
    assert_eq!(
        scaled[2 * n],
        0.5,
        "a thin section on the whole map's scale"
    );
}

#[test]
fn the_individual_effect_is_read_by_the_outcome_model_alone() {
    use crate::lr_activity::ligand_effect::output::Estimator;
    use crate::view::lra::PairShow;
    for show in [
        PairShow::Individual,
        PairShow::IndividualSmoothed,
        PairShow::IndividualBySection,
    ] {
        for chosen in [Estimator::Dr, Estimator::Outcome, Estimator::Ipw] {
            assert_eq!(show.read_by(chosen), Some(Estimator::Outcome));
        }
    }
    assert_eq!(PairShow::Effect.read_by(Estimator::Dr), Some(Estimator::Dr));
    assert_eq!(PairShow::Classes.read_by(Estimator::Dr), None);
}
