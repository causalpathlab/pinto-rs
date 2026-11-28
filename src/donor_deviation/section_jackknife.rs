//! The section jackknife: each gene's deviation refitted without each
//! section in turn.
//!
//! Sections are the replicates, so the spread of these refits is the
//! deviation's jackknife uncertainty. Downstream evaluates any quantity (a
//! domain's mean gain, say) on each and takes
//! `(sections − 1) / sections · Σ_s (value_without_s − mean)²` as its
//! variance.
//!
//! A refit is exact but cheap: the same FISTA, on the loss with the
//! section's pairs left out (`contrast_fit::fit_together`), started from
//! the full fit, which differs from the refit's optimum by one section's
//! worth of data. The problem is convex, so the start changes the
//! iterations, not the answer. This is how `lra`'s region jackknife refits
//! its nuisance models (`lr_activity::ligand_effect::jackknife`), after
//! Giordano, Stephenson, Liu, Jordan & Broderick (2019, "A Swiss army
//! infinitesimal jackknife", AISTATS, PMLR 89:1139). Each refit stops at
//! its own optimum (`ContrastFitSettings::gradient_mapping_tolerance`). The
//! refits run together (`contrast_fit::fit_together`): each iteration is one
//! pass over the gene's sets for every refit still running, so a member's
//! coordinates are read once for all of them.
//!
//! One approximation: each gene's same-section factor is estimated once,
//! from every section, and kept for the refits. The left-out section's
//! pairs still enter the other sections' factors as matches, so the
//! replicates are not wholly free of it and the variance can come out a
//! little small.

use super::contrast_fit::{
    fit_together, ContrastFitSettings, ContrastSetsOfGene, FitOfGene, GatheredSets, PairStates,
};

/// A gene's full fit, from 0, then its refits without each section from
/// it, all on one gathering of its sets.
pub fn fit_with_section_jackknife(
    sets: &ContrastSetsOfGene,
    states: &PairStates,
    section_index_of_pair: &[usize],
    number_of_sections: usize,
    settings: &ContrastFitSettings,
) -> (FitOfGene, Vec<FitOfGene>) {
    let gathered = GatheredSets::new(sets, states, section_index_of_pair);
    let size = states.number_of_donors * states.coordinates_per_pair;
    let full = fit_together(&gathered, &vec![0f32; size], &[None], settings)
        .pop()
        .expect("one fit");
    let refits =
        refit_without_each_section(&gathered, &full.deviation, number_of_sections, settings);
    (full, refits)
}

/// The gene's deviation without each section in turn (section index
/// order), each refitted from its full fit `deviation`, all together: one
/// pass over the gene's sets per iteration serves every refit still running.
pub fn refit_without_each_section(
    gathered: &GatheredSets,
    deviation: &[f32],
    number_of_sections: usize,
    settings: &ContrastFitSettings,
) -> Vec<FitOfGene> {
    let left_outs: Vec<Option<u32>> = (0..number_of_sections as u32).map(Some).collect();
    fit_together(gathered, deviation, &left_outs, settings)
}
