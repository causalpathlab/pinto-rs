//! Simulated runs grouped by scenario: the summary's and the long table's
//! grouping key.

use crate::lr_activity::ligand_effect::simulate::{Competence, Composition, Scenario};

/// A scenario in words, without its replicate: the summary's grouping key.
/// A planted region goes by its name, `planted`, when the run gives it.
pub(super) fn describe(s: &Scenario, planted: Option<&str>) -> String {
    let mut d = format!("effect PVE={}", s.effect_pve);
    if s.ligand_field_pve != 0.0 || s.response_field_pve != 0.0 {
        d += &format!(
            " field PVE ligand={} response={} {}/{}@{}",
            s.ligand_field_pve,
            s.response_field_pve,
            s.confounder.label(),
            s.shape.label(),
            s.scale
        );
    } else {
        d += " no hidden field";
    }
    if s.composition == Composition::Off {
        d += " composition off";
    }
    // competence is reread only from a lifted receptor
    if s.receptor_effect_pve > 0.0 {
        d += &format!(" receptor PVE={}", s.receptor_effect_pve);
        if s.competence == Competence::Reread {
            d += " competence reread";
        }
    }
    if s.dose_response {
        d += " dose";
    }
    if s.heterogeneous {
        d += " heterogeneous";
    }
    if s.marker {
        d += " marker";
    }
    if let Some(r) = s.region {
        let name = planted.map_or_else(|| r.to_string(), String::from);
        d += &format!(" planted in region {name}");
    }
    d
}

/// Indices of `items` grouped by scenario ([`describe`], the planted
/// region named `planted`), groups in the order their scenario first
/// appears; one pass with a map.
pub(super) fn scenario_groups<T>(
    items: &[T],
    scenario: impl Fn(&T) -> &crate::lr_activity::ligand_effect::simulate::Scenario,
    planted: Option<&str>,
) -> Vec<(String, Vec<usize>)> {
    let mut at: std::collections::HashMap<String, usize> = Default::default();
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (i, r) in items.iter().enumerate() {
        let d = describe(scenario(r), planted);
        let k = *at.entry(d.clone()).or_insert_with(|| {
            groups.push((d, Vec::new()));
            groups.len() - 1
        });
        groups[k].1.push(i);
    }
    groups
}

#[cfg(feature = "view")]
/// Per scenario of `runs` (in words, [`describe`], the planted region named
/// `planted`), in the order they first appear: its runs and the share with
/// an estimate.
pub fn scenario_counts(runs: &[super::SimRun], planted: Option<&str>) -> Vec<(String, usize, f64)> {
    scenario_groups(runs, |r| &r.scenario, planted)
        .into_iter()
        .map(|(key, idx)| {
            let estimable = idx.iter().filter(|&&i| runs[i].estimable).count();
            (key, idx.len(), estimable as f64 / idx.len() as f64)
        })
        .collect()
}
