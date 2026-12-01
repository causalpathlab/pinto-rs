//! Stage 2 from `pinto view`'s flags: its record as the run, what
//! `--deviation` asks for, and what `--summary` prints.

use super::{stage1_run_of, DonorDeviation, OnMap, Pick, RankBy, RECORD_SUFFIX};
use crate::view::args::ViewArgs;

/// `args` opened on a stage-2 record (`{prefix}.donor_deviation.json` as
/// the run): the stage-1 run the record names, with that stage 2 drawn.
/// `None` when the run is no such record.
pub fn opened_from_record(args: &ViewArgs) -> anyhow::Result<Option<ViewArgs>> {
    let Some(record) = args
        .prefix
        .as_deref()
        .filter(|p| p.ends_with(RECORD_SUFFIX))
    else {
        return Ok(None);
    };
    let stage1 = stage1_run_of(record)?;
    log::info!(
        "{record} is stage 2 of {}: opening that run with it",
        stage1.display()
    );
    Ok(Some(ViewArgs {
        prefix: Some(stage1.to_string_lossy().into()),
        deviation: Some(args.deviation.clone().unwrap_or_else(|| record.into())),
        ..args.clone()
    }))
}

/// What `args` asks stage 2 to draw, when it names stage 2.
pub fn asked(args: &ViewArgs) -> Option<Pick> {
    args.deviation.as_deref().map(|path| {
        Pick::new(
            path,
            args.deviation_layer,
            args.gene.as_deref(),
            args.donor.as_deref(),
        )
    })
}

/// A fact about stage 2's jackknife a reader needs beside each z: which
/// donors' pairs are in one section alone. Leaving out that section leaves
/// such a donor no pairs, so its refit is 0 whatever its data, and its z
/// sits near 1 by construction. `None` when every donor has two sections
/// or more.
pub fn sections_note(s: &DonorDeviation) -> Option<String> {
    let alone = s.donors_in_one_section();
    (!alone.is_empty()).then(|| {
        format!(
            "{} of {} donors have their pairs in one section alone ({}): leaving out that \
             section leaves the donor no pairs, so its refit is 0 and its jackknife z sits \
             near 1 whatever its data",
            alone.len(),
            s.donors.len(),
            alone.join(", ")
        )
    })
}

/// Genes `--summary` lists.
const SUMMARY_GENES: usize = 20;

/// Stage 2 for `--summary`: its donors and their sections, its pairs, and
/// the genes ranked by `by` (`donor`'s alone, when named), each with its
/// log gain, z and the pairs it stands on.
pub fn print_summary(on: &OnMap, donor: Option<&str>, by: RankBy) -> anyhow::Result<()> {
    let s = &on.stage2;
    println!(
        "stage 2  {}: {} donors, {} genes, {} cell pairs ({} off the map), {} state axes, {}",
        s.prefix,
        s.donors.len(),
        s.genes.len(),
        s.pairs.len(),
        on.off_map,
        s.width() - 1,
        if s.has_jackknife() {
            "section jackknife"
        } else {
            "no jackknife refits"
        }
    );
    if let Some(note) = sections_note(s) {
        println!("         {note}");
    }
    let donor = donor.map(|d| s.donor(d)).transpose()?;
    let ranked = on.ranked(donor, by);
    println!(
        "genes    by their largest {} over each donor's mean state in each stage-1 community",
        match by {
            RankBy::LogGain => "|log gain|",
            RankBy::Z => "|z|",
        }
    );
    for r in ranked.iter().take(SUMMARY_GENES) {
        println!(
            "  {:<16} log gain {:>+8.3}  z {:>+7.2}  donor {} in {} (pairs {}, sections {})",
            s.genes[r.gene],
            r.gain.log_gain,
            r.gain.z,
            s.donors[r.donor],
            s.pairs.community_names[r.community],
            r.pairs,
            s.pairs.sections_of_donor[r.donor],
        );
    }
    Ok(())
}
