//! Stage 2 (`pinto apply donor-deviation`) through `view_map`: `deviation`
//! opens it (its prefix or `.donor_deviation.json`), `deviation_layer`,
//! `gene` and `donor` pick what of it colours the cells, as `pinto view
//! --deviation` does ([`crate::view::deviation`]).

use super::{value_enum, MapArgs, Open};
use crate::mcp::shown_path;
use crate::view::deviation::{sections_note, DeviationLayer, OnMap, Pick};
use crate::view::gene::GeneMap;
use serde_json::{json, Value};
use std::path::Path;

/// Genes the reply ranks.
const RANKED_IN_REPLY: usize = 10;

/// What a `view_map` call asks of stage 2.
pub(super) enum DeviationNext {
    /// Nothing: the gene, if any, is the run's own.
    NotAsked,
    /// The stage-2 map shown already.
    Unchanged,
    /// This stage-2 map from now on, and the stage 2 it was drawn from when
    /// newly opened: kept only once the whole call is.
    Map(Box<GeneMap>, Option<Box<OnMap>>),
}

impl MapArgs {
    /// Whether it asks for stage 2 (opened, or another of its layers).
    pub(super) fn asks_deviation(&self) -> bool {
        self.deviation.is_some() || self.deviation_layer.is_some() || self.donor.is_some()
    }
}

impl Open {
    /// The stage-2 pick shown, when the map is one.
    pub(super) fn deviation_shown(&self) -> Option<&Pick> {
        self.gene.as_ref().and_then(GeneMap::stage2)
    }

    /// The stage-2 map `a` asks for at `clip`. Stage 2 stays shown until a
    /// call names a community `layer`, `gene: ""` or `deviation: ""`. A
    /// stage 2 newly opened is returned, not kept: a call that fails
    /// later leaves the view as it was.
    pub(super) fn deviation_next(
        &mut self,
        a: &MapArgs,
        clip: f32,
    ) -> anyhow::Result<DeviationNext> {
        let current = self.deviation_shown().cloned();
        let leaving = a.deviation.as_deref() == Some("")
            || a.gene.as_deref() == Some("")
            || a.layer.is_some();
        // from the root, so a follower elsewhere opens it too
        let path = match a.deviation.as_deref() {
            Some("") => None,
            Some(p) => Some(shown_path(Path::new(p))),
            None if leaving => None,
            None => current.as_ref().map(|c| c.path.clone()),
        };
        let Some(path) = path else {
            anyhow::ensure!(
                a.deviation_layer.is_none() && a.donor.as_deref().is_none_or(str::is_empty),
                "deviation_layer, donor: they draw stage 2; give deviation (its prefix or \
                 .donor_deviation.json)"
            );
            return Ok(DeviationNext::NotAsked);
        };
        let same = current.as_ref().filter(|c| c.path == path);
        let layer: Option<DeviationLayer> = match a.deviation_layer.as_deref() {
            Some(l) => Some(value_enum(l, "deviation_layer")?),
            // a gene asked for is its gain
            None if a.gene.is_some() => None,
            None => same.map(|c| c.layer),
        };
        let gene = a
            .gene
            .as_deref()
            .or_else(|| same.and_then(|c| c.gene.as_deref()));
        let donor = match a.donor.as_deref() {
            Some("") => None,
            Some(d) => Some(d),
            None => same.and_then(|c| c.donor.as_deref()),
        };
        let pick = Pick::new(&path, layer, gene, donor);
        // a donor share's ramp ends at 1 whatever the clip
        let clipped_alike = pick.layer == DeviationLayer::DonorShare
            || self.gene.as_ref().is_some_and(|g| g.clip == clip);
        if same == Some(&pick) && clipped_alike {
            return Ok(DeviationNext::Unchanged);
        }
        let opened = match self.deviation.as_ref() {
            Some(on) if on.path == path => None,
            _ => Some(Box::new(OnMap::open(&path, &self.base.geom)?)),
        };
        let on = opened
            .as_deref()
            .or(self.deviation.as_deref())
            .expect("open");
        let map = on.map(&pick, clip, &self.base.grid, self.base.geom.n())?;
        Ok(DeviationNext::Map(Box::new(map), opened))
    }

    /// Stage 2 in the reply: what is drawn, its donors and layers, and the
    /// genes ranked by their largest departure (the drawn donor's alone,
    /// when one is).
    pub(super) fn deviation_state(&self) -> Option<Value> {
        let pick = self.deviation_shown()?;
        let on = self.deviation.as_ref()?;
        let s = &on.stage2;
        let donor = pick.donor.as_deref().and_then(|d| s.donor(d).ok());
        let ranked: Vec<Value> = on
            .ranked(donor, self.rank_by)
            .iter()
            .take(RANKED_IN_REPLY)
            .map(|r| {
                json!({
                    "gene": s.genes[r.gene],
                    "log_gain": r.gain.log_gain,
                    "z": r.gain.z,
                    "pairs": r.pairs,
                    "sections": s.pairs.sections_of_donor[r.donor],
                    "donor": s.donors[r.donor],
                    "community": s.pairs.community_names[r.community],
                })
            })
            .collect();
        Some(json!({
            "stage2": pick.path,
            "stage1_run": s.stage1_run,
            "layer": pick.layer.name(),
            "gene": pick.gene,
            "donor": pick.donor,
            "layers": DeviationLayer::ALL.map(DeviationLayer::name),
            "donors": s.donors,
            "cell_pairs": s.pairs.len(),
            "ranked_genes": ranked,
            "jackknife": s.has_jackknife(),
            "sections_note": sections_note(s),
            "rank_by": self.rank_by.name(),
            "ranked_by": "each gene at the donor-community state where its rank_by score is largest: its log gain, jackknife z and the pairs it stands on; rank_by log-gain or z reorders",
            "note": "a cell is the mean of the cell pairs it is an end of; gene picks a gene's gain or gain-z, donor draws that donor's deviation at every pair's state; no value is cut or faded",
        }))
    }

    /// `view_open`'s run: a run, or stage 2's record, which opens the
    /// stage-1 run it names with stage 2's positive gain drawn.
    pub(in crate::view) fn open_any(prefix: &str, level: Option<&str>) -> anyhow::Result<Self> {
        if !prefix.ends_with(crate::view::deviation::RECORD_SUFFIX) {
            return Open::new(prefix, level);
        }
        let stage1 = crate::view::deviation::stage1_run_of(prefix)?;
        let mut open = Open::new(&stage1.to_string_lossy(), level)?;
        let asked = MapArgs {
            deviation: Some(prefix.to_string()),
            ..Default::default()
        };
        if let DeviationNext::Map(map, opened) = open.deviation_next(&asked, open.clip)? {
            open.gene = Some(*map);
            open.deviation = opened.or(open.deviation.take());
        }
        Ok(open)
    }
}
