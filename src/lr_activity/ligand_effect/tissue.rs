//! The tissue as every ligand-receptor pair sees it, built once per run:
//! which cells are receivers, who touches whom (and whom their contacts
//! touch), the confounder matrix with its cross-fitting folds, size
//! factors and identity bins.
//!
//! Besides the full design it keeps the nested designs of the sequential
//! adjustment, which show how much of an apparent effect each confounder
//! group explains: (a) section, (b) + spatial smooth, (c) + cell identity
//! (receiver and neighbour identity, and when cell types are given the
//! receiver's type and the share of each type among its neighbours, and
//! when regions are given the receiver's region within its section); the
//! full design adds depth and contact count (the confounder groups after
//! identity, in the order [`confounders::build`] lays them out). Each is a
//! column prefix of the one standardized matrix and owns only its small
//! per-fold Grams.

use super::confounders::{self, ConfounderInputs, Group};
use super::contacts::{median_contact_length, Contacts};
use super::crossfit::{CrossFit, Design, DesignPrefix, MIN_TILES_PER_FOLD};
use super::field_methods::FieldMethodSetup;
use super::folds::spatial_folds;
use super::link_community_scope::{
    community_scope, restrict_folds_to_community, warn_of_few_tiles, CommunityScope,
    LinkCommunityInputs, StratumKind,
};
use super::receivers::{receiver_contacts, size_factors};
use super::INTERNALS;
use super::LOG_TARGET;
use crate::lr_activity::input::UNASSIGNED;
use crate::util::common::*;
use crate::util::feature_axis::FeatureAxis;
use data_beans::alg::random_projection::{binary_sort_columns, RandProjOps};

/// The section label of the pooled row.
pub const ALL_SECTIONS: &str = "all";

/// Where an estimand is summed: the whole tissue, one section, one
/// receiver cell type, or one region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    All,
    Section(u32),
    CellType(u32),
    Region(u32),
}

/// Each scope with its row label, pooled first, as [`Tissue::scopes`] holds
/// them.
pub type LabelledScopes = Vec<(Box<str>, Scope)>;

/// Settings that shape the tissue, shared by estimation and simulation.
#[derive(Clone, Debug)]
pub struct TissueOpts {
    /// Smooth length scales, in contact lengths.
    pub scales: Vec<f64>,
    /// Fourier features per scale.
    pub n_freq: usize,
    /// Tile width for folds and clusters, in contact lengths.
    pub tile: f64,
    pub folds: usize,
    pub seed: u64,
}

impl Default for TissueOpts {
    fn default() -> Self {
        Self {
            scales: vec![8.0, 32.0],
            n_freq: 64,
            tile: super::TILE_WIDTH,
            folds: 5,
            seed: 42,
        }
    }
}

pub struct Tissue {
    /// Data column of each row.
    pub cell: Vec<usize>,
    pub coords: Vec<(f32, f32)>,
    pub section: Vec<u32>,
    pub section_names: Vec<Box<str>>,
    /// Median contact length per section.
    pub unit: Vec<f64>,
    pub contacts: Contacts,
    /// Second-order neighbours: contacts of contacts that are neither the
    /// row nor one of its own contacts.
    pub second: Vec<Vec<u32>>,
    pub cf: CrossFit,
    pub design: Design,
    /// The design's confounder groups, each its columns, in order
    /// ([`confounders::build`]).
    pub groups: Vec<Group>,
    /// Nested adjustment steps, coarsest first, all short of the full
    /// design: section, spatial, identity.
    pub steps: Vec<AdjustmentStep>,
    /// Depth over the median depth.
    pub size_factor: Vec<f64>,
    /// Identity bin of each row ([`identity_bins`]), which receptor
    /// competence is read from ([`super::contacts::competence`]).
    pub identity_bin: Vec<usize>,
    /// Cell-type code of each row, when given ([`TissueInputs::cell_type`]).
    pub cell_type: Option<Vec<u32>>,
    /// Name of each cell-type code. Empty unless set after [`Tissue::build`]
    /// ([`Tissue::with_cell_type_names`]); with names, every pair also gets
    /// one row per receiver cell type (`section` = `type:<name>`), never for
    /// [`UNASSIGNED`], which is no type.
    pub cell_type_names: Vec<Box<str>>,
    /// With named cell types, one indicator per type among the fitted
    /// receivers but their most common: the outcome model's effect
    /// modifiers beside competence, so its effect `m₁ − m₀` is each type's
    /// own and a `type:` row's outcome regression reads that type's effect,
    /// not the pooled one ([`cell_type_modifiers`]). Unlabelled receivers
    /// ([`UNASSIGNED`]) are a level of their own here, so they never pool
    /// into a named type's effect. Empty without named types.
    pub type_modifiers: Vec<Vec<f64>>,
    /// Where each pair's estimands are summed, with their row labels
    /// ([`Tissue::scopes`]), pooled first, and each scope's rows.
    pub scopes: Vec<(Box<str>, Scope)>,
    pub scope_rows: Vec<Vec<u32>>,
    /// Region code of each row and the regions' names, when given
    /// ([`TissueInputs::region`]); every pair then gets one row per named
    /// region (`section` = `region:<name>`).
    pub region: Option<(Vec<u32>, Vec<Box<str>>)>,
    /// What the field methods read beyond a pair: SpatialDM's settings and
    /// each stratum's geometry ([`FieldMethodSetup`]).
    pub field_methods: FieldMethodSetup,
    /// `--link-community`: the community whose links carry the exposure and
    /// whose receivers alone are fitted and reported
    /// ([`super::link_community_scope`]); `None` for the marginal run.
    pub community: Option<CommunityScope>,
}

/// What the fits read of a tissue beyond its rows: its cross-fitting
/// folds, design and adjustment steps, and its scopes with their rows.
pub struct FitParts {
    pub cf: CrossFit,
    pub design: Design,
    pub steps: Vec<AdjustmentStep>,
    pub scopes: Vec<(Box<str>, Scope)>,
    pub scope_rows: Vec<Vec<u32>>,
    /// The outcome model's per-type effect modifiers over these receivers
    /// ([`cell_type_modifiers`]): none within one receiving type.
    pub type_modifiers: Vec<Vec<f64>>,
}

/// A tissue's [`FitParts`] under one link community, beside the tissue
/// ([`Tissue::community_view`]).
pub struct CommunityView {
    pub community: CommunityScope,
    pub parts: FitParts,
}

impl CommunityView {
    /// Its rows as the fits read them.
    pub fn rows(&self) -> super::fits::Rows<'_> {
        let p = &self.parts;
        super::fits::Rows {
            design: &p.design,
            steps: &p.steps,
            cf: &p.cf,
            scope_rows: &p.scope_rows,
            share: None,
            jackknife: None,
            type_modifiers: &p.type_modifiers,
        }
    }
}

/// One nested adjustment set: a column prefix of [`Tissue::design`].
pub struct AdjustmentStep {
    pub name: &'static str,
    pub design: DesignPrefix,
}

/// The step names, in the order of [`Tissue::steps`].
pub const STEP_NAMES: [&str; 3] = ["section", "spatial", "identity"];

/// Prefix width of each step: the end of the last group the step admits.
fn step_widths(groups: &[Group]) -> [usize; 3] {
    let end_of = |admit: &dyn Fn(&str) -> bool| {
        groups
            .iter()
            .filter(|g| admit(&g.name))
            .map(|g| g.cols.end)
            .max()
            .unwrap_or(1)
    };
    let section = end_of(&|g| g == "intercept" || g == "section");
    let spatial = end_of(&|g| g.starts_with("smooth@")).max(section);
    let identity = end_of(&|g| {
        matches!(
            g,
            "identity" | "neighbour identity" | "cell type" | "neighbour cell type" | "region"
        )
    })
    .max(spatial);
    [section, spatial, identity]
}

pub struct TissueInputs<'a> {
    /// Coordinates per data column; `None` for a cell without coordinates.
    pub coords: &'a [Option<(f32, f32)>],
    /// Section label per data column.
    pub section: &'a [Box<str>],
    /// Spatial contacts between data columns.
    pub pairs: &'a [(usize, usize)],
    /// Identity projection, `K × n_cells`.
    pub identity: &'a Mat,
    /// Identity bin per data column.
    pub identity_bin: &'a [usize],
    /// `log1p(total count)` per data column.
    pub log1p_depth: &'a [f32],
    /// Optional cell-type code per data column; joins the identity group.
    pub cell_type: Option<&'a [u32]>,
    /// Optional region code per data column and each code's name: a region
    /// indicator per section joins the identity group, and each named region
    /// (not [`UNASSIGNED`]) gets rows of its own.
    pub region: Option<(&'a [u32], &'a [Box<str>])>,
    /// `--link-community`: the community, its links and the fewest receivers
    /// to fit it.
    pub link_community: Option<&'a LinkCommunityInputs>,
}

impl Tissue {
    pub fn build(inp: &TissueInputs<'_>, opts: &TissueOpts) -> anyhow::Result<Self> {
        let (cell, row_of, contacts) = receiver_contacts(inp.coords, inp.pairs);
        anyhow::ensure!(
            cell.len() >= 50,
            "too few cells with spatial contacts ({})",
            cell.len()
        );
        let second = second_neighbours(&contacts);

        let coords: Vec<(f32, f32)> = cell
            .iter()
            .map(|&c| inp.coords[c].expect("filtered"))
            .collect();
        let mut section_names: Vec<Box<str>> = Vec::new();
        let mut section_id: HashMap<Box<str>, u32> = HashMap::default();
        let section: Vec<u32> = cell
            .iter()
            .map(|&c| {
                let s = &inp.section[c];
                *section_id.entry(s.clone()).or_insert_with(|| {
                    section_names.push(s.clone());
                    section_names.len() as u32 - 1
                })
            })
            .collect();
        let n_sections = section_names.len();
        let (unit, overall_unit) = median_contact_length(&coords, &section, n_sections, &contacts);

        // A small tissue holds few tiles of the requested width. Narrow the
        // tiles until every fold gets at least `MIN_TILES_PER_FOLD`, down to
        // `MIN_TILE` contact lengths; below that the tiles stop separating
        // neighbourhoods and the variance clusters stop meaning anything.
        // Decided on the whole tissue, so every stratum read from it shares
        // its tiles and can hold fewer in a fold ([`warn_of_few_tiles`]).
        const MIN_TILE: f64 = super::MIN_TILE_WIDTH;
        let mut tile = opts.tile;
        let cf = loop {
            let side: Vec<f64> = unit.iter().map(|u| u * tile).collect();
            let cf = spatial_folds(&coords, &section, &side, opts.folds, opts.seed);
            if cf.fewest_tiles_per_fold() >= MIN_TILES_PER_FOLD {
                break cf;
            }
            anyhow::ensure!(
                tile / 1.5 >= MIN_TILE,
                "the tissue is too small for {} cross-fitting folds of {MIN_TILES_PER_FOLD} \
                 tiles each, even at {tile:.1} contact lengths per tile (--tile-width; the \
                 folds are an internal setting, see outputs.lra.settings in the manifest)",
                opts.folds
            );
            tile /= 1.5;
        };
        if tile < opts.tile {
            info!(
                "Narrowed cross-fitting tiles to {tile:.1} contact lengths (from {}) so each \
                 of {} folds holds at least {MIN_TILES_PER_FOLD} tiles",
                opts.tile, opts.folds
            );
        }

        // `--link-community`: only the community's receivers are fitted; every
        // other row stays in the tissue (its neighbours' means read it) but
        // out of every fold, before the design's fold Grams are built
        let community = inp
            .link_community
            .as_ref()
            .map(|lc| community_scope(lc, &row_of, &contacts))
            .transpose()?;
        let cf = match &community {
            Some(c) => {
                let restricted = restrict_folds_to_community(&cf, c)?;
                warn_of_few_tiles(&restricted, c);
                restricted
            }
            None => cf,
        };

        let log_depth: Vec<f64> = cell.iter().map(|&c| inp.log1p_depth[c] as f64).collect();
        let size_factor = size_factors(&log_depth);

        let identity = inp.identity.select_columns(&cell);
        let identity_bin: Vec<usize> = cell.iter().map(|&c| inp.identity_bin[c]).collect();
        let cell_type: Option<Vec<u32>> = inp
            .cell_type
            .map(|ct| cell.iter().map(|&c| ct[c]).collect());
        let region: Option<(Vec<u32>, Vec<Box<str>>)> = inp
            .region
            .map(|(r, names)| (cell.iter().map(|&c| r[c]).collect(), names.to_vec()));

        let (x, groups) = confounders::build(&ConfounderInputs {
            coords: &coords,
            section: &section,
            n_sections,
            unit: &unit,
            contacts: &contacts,
            identity: &identity,
            log_depth: &log_depth,
            cell_type: cell_type.as_deref(),
            region: region.as_ref().map(|(r, _)| r.as_slice()),
            scales: &opts.scales,
            n_freq: opts.n_freq,
            seed: opts.seed,
        });
        info!(
            "Ligand effect: {} receivers over {} sections, {} tiles in {} folds; confounders {}",
            cell.len(),
            n_sections,
            cf.n_clusters(),
            opts.folds,
            groups
                .iter()
                .map(|g| format!("{}×{}", g.name, g.cols.len()))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let design = Design::new(x, &cf);
        let steps: Vec<AdjustmentStep> = STEP_NAMES
            .iter()
            .zip(step_widths(&groups))
            .map(|(&name, p)| AdjustmentStep {
                name,
                design: design.prefix(p),
            })
            .collect();
        info!(
            "Sequential adjustment over the first {} of {} confounder columns",
            steps
                .iter()
                .map(|s| format!("{} ({})", s.design.p(), s.name))
                .collect::<Vec<_>>()
                .join(", "),
            design.p()
        );

        let field_methods = FieldMethodSetup::new(overall_unit);
        let mut tissue = Self {
            field_methods,
            cell,
            coords,
            section,
            section_names,
            unit,
            contacts,
            second,
            cf,
            design,
            groups,
            steps,
            size_factor,
            identity_bin,
            cell_type,
            cell_type_names: Vec::new(),
            type_modifiers: Vec::new(),
            scopes: Vec::new(),
            scope_rows: Vec::new(),
            region,
            community,
        };
        tissue.set_scopes();
        Ok(tissue)
    }

    /// The scopes of every pair with their row labels: pooled, each section
    /// when there are several, each receiver cell type when types are
    /// named (never [`UNASSIGNED`], which is no type: its cells count in
    /// every pooled, section and region row), and each named region (never
    /// [`UNASSIGNED`] either); and each scope's rows, as reported
    /// ([`reported_scopes`]), under a stratum among its receivers alone.
    fn set_scopes(&mut self) {
        let mut out: Vec<(Box<str>, Scope)> = vec![(ALL_SECTIONS.into(), Scope::All)];
        if self.section_names.len() > 1 {
            for (s, name) in self.section_names.iter().enumerate() {
                out.push((section_label(name), Scope::Section(s as u32)));
            }
        }
        if let (Some(ct), false) = (&self.cell_type, self.cell_type_names.is_empty()) {
            out.extend(labelled_scopes(
                ct,
                &self.cell_type_names,
                "type",
                Scope::CellType,
            ));
        }
        if let Some((codes, names)) = &self.region {
            out.extend(labelled_scopes(codes, names, "region", Scope::Region));
        }
        let scopes: Vec<Scope> = out.iter().map(|(_, s)| *s).collect();
        let rows = scope_rows(
            &scopes,
            &self.section,
            self.cell_type.as_deref(),
            self.region.as_ref().map(|(r, _)| r.as_slice()),
        );
        (self.scopes, self.scope_rows) = reported_scopes(&out, &rows, self.community.as_ref());
    }

    /// The outcome model's per-type effect modifiers over the receivers
    /// `fitted` ([`cell_type_modifiers`]); none without named cell types.
    fn type_modifiers_over(&self, fitted: &[u32]) -> Vec<Vec<f64>> {
        match (&self.cell_type, self.cell_type_names.is_empty()) {
            (Some(codes), false) => cell_type_modifiers(codes, fitted),
            _ => Vec::new(),
        }
    }

    /// The tissue's folds, design, scopes and per-type effect modifiers under
    /// the stratum `community` (a link community or a cell-type stratum), as
    /// [`Tissue::build`] with it would make them from the same inputs: the
    /// rows outside it out of every fold (the design's Grams on those folds,
    /// its matrix shared) and of every scope ([`reported_scopes`]), the
    /// modifiers those of its receivers. The tissue itself is left whole, so
    /// runs reading it at once can each read the stratum too; nothing is read
    /// again.
    pub fn community_view(&self, community: CommunityScope) -> anyhow::Result<CommunityView> {
        anyhow::ensure!(
            self.community.is_none(),
            "{}: the tissue is under {} already",
            community.name,
            self.community.as_ref().map_or("", |c| c.name.as_str())
        );
        let cf = restrict_folds_to_community(&self.cf, &community)?;
        let design = self.design.with_folds(&cf);
        let steps = self
            .steps
            .iter()
            .map(|s| AdjustmentStep {
                name: s.name,
                design: design.prefix(s.design.p()),
            })
            .collect();
        let (scopes, scope_rows) =
            reported_scopes(&self.scopes, &self.scope_rows, Some(&community));
        let type_modifiers = self.type_modifiers_over(&community.receiver_rows);
        Ok(CommunityView {
            community,
            parts: FitParts {
                cf,
                design,
                steps,
                scopes,
                scope_rows,
                type_modifiers,
            },
        })
    }

    /// The tissue under link community `community` ([`Tissue::community_view`]),
    /// its whole folds, design and scopes handed back for
    /// [`Tissue::leave_community`].
    pub fn enter_community(&mut self, community: CommunityScope) -> anyhow::Result<FitParts> {
        let CommunityView { community, parts } = self.community_view(community)?;
        let whole = FitParts {
            cf: std::mem::replace(&mut self.cf, parts.cf),
            design: std::mem::replace(&mut self.design, parts.design),
            steps: std::mem::replace(&mut self.steps, parts.steps),
            scopes: std::mem::replace(&mut self.scopes, parts.scopes),
            scope_rows: std::mem::replace(&mut self.scope_rows, parts.scope_rows),
            type_modifiers: std::mem::replace(&mut self.type_modifiers, parts.type_modifiers),
        };
        self.community = Some(community);
        Ok(whole)
    }

    /// The whole tissue again, from what [`Tissue::enter_community`] handed
    /// back.
    pub fn leave_community(&mut self, whole: FitParts) {
        let FitParts {
            cf,
            design,
            steps,
            scopes,
            scope_rows,
            type_modifiers,
        } = whole;
        (self.cf, self.design, self.steps) = (cf, design, steps);
        (self.scopes, self.scope_rows) = (scopes, scope_rows);
        self.type_modifiers = type_modifiers;
        self.community = None;
    }

    /// Under `--link-community`, whether each row is a receiver of the community
    /// (every other row is out of the folds and scopes); `None` for the
    /// marginal run, where every row is in.
    pub fn rows_in_community(&self) -> Option<&[bool]> {
        self.community
            .as_ref()
            .map(|community| community.in_community.as_slice())
    }

    /// The contacts a receiver's exposure dose is summed over: the community's
    /// links under `--link-community`, else every contact.
    pub fn exposure_contacts(&self) -> &Contacts {
        self.community
            .as_ref()
            .map_or(&self.contacts, |community| &community.exposure_contacts)
    }

    pub fn n(&self) -> usize {
        self.cell.len()
    }

    /// The rows of region `code`'s scope; an error when it has none (no
    /// `--region`, or the region has no named row).
    pub fn region_rows(&self, code: u32) -> anyhow::Result<&[u32]> {
        self.region_scope(code).map(|(_, rows)| rows)
    }

    /// Region `code`'s line label (`region:<name>`) and its scope's rows;
    /// an error when it has none ([`Self::region_rows`]).
    pub fn region_scope(&self, code: u32) -> anyhow::Result<(&str, &[u32])> {
        self.scopes
            .iter()
            .position(|(_, s)| *s == Scope::Region(code))
            .map(|k| (&*self.scopes[k].0, self.scope_rows[k].as_slice()))
            .ok_or_else(|| anyhow::anyhow!("region code {code} has no row in this tissue"))
    }

    /// Each row's membership of `rows`, ascending rows of this tissue.
    pub fn mask(&self, rows: &[u32]) -> Vec<bool> {
        let mut m = vec![false; self.n()];
        for &i in rows {
            m[i as usize] = true;
        }
        m
    }

    /// Name the cell-type codes given in [`TissueInputs::cell_type`]
    /// (`names[code]`), which turns on the per-type rows and the per-type
    /// effect modifiers over the receivers fitted: every row, or under
    /// `--link-community` the community's receivers, as
    /// [`Tissue::community_view`] makes them. Ignored without cell types.
    pub fn with_cell_type_names(mut self, names: Vec<Box<str>>) -> Self {
        if self.cell_type.is_some() {
            self.cell_type_names = names;
            let fitted: Vec<u32> = match &self.community {
                Some(community) => community.receiver_rows.clone(),
                None => (0..self.n() as u32).collect(),
            };
            self.type_modifiers = self.type_modifiers_over(&fitted);
            self.set_scopes();
        }
        self
    }

    /// Mean of `v` over each row's second-order neighbours; 0 for a row
    /// without any.
    pub fn second_mean(&self, v: &[f64]) -> Vec<f64> {
        self.second
            .par_iter()
            .map(|r| {
                if r.is_empty() {
                    0.0
                } else {
                    r.iter().map(|&j| v[j as usize]).sum::<f64>() / r.len() as f64
                }
            })
            .collect()
    }
}

/// Contacts of contacts, without the row itself or its own contacts.
fn second_neighbours(contacts: &Contacts) -> Vec<Vec<u32>> {
    let adj = &contacts.adj;
    adj.par_iter()
        .enumerate()
        .map(|(i, own)| {
            let mut out: Vec<u32> = own
                .iter()
                .flat_map(|&j| adj[j as usize].iter().copied())
                .filter(|&k| k as usize != i && own.binary_search(&k).is_err())
                .collect();
            out.sort_unstable();
            out.dedup();
            out
        })
        .collect()
}

/// A section's row label: its name, unless the name reads as the pooled
/// row's ([`ALL_SECTIONS`]), a cell type's (`type:…`) or a region's
/// (`region:…`), which gets a `section:` prefix so no two kinds of row share
/// a label.
pub fn section_label(name: &str) -> Box<str> {
    if name == ALL_SECTIONS
        || ["type:", "region:", "section:"]
            .iter()
            .any(|p| name.starts_with(p))
    {
        format!("section:{name}").into()
    } else {
        name.into()
    }
}

/// The scopes a pair reports of `scopes` (with their rows `scope_rows`)
/// under `stratum` (`None`: the whole tissue): each over the stratum's
/// receivers, a scope none of them is in dropped (it has nothing to
/// report). Within a cell-type stratum, whose receivers are all of one type
/// and whose own type pair every line's field methods test, a `type:` scope
/// could only repeat the pooled line, so none is reported.
fn reported_scopes(
    scopes: &[(Box<str>, Scope)],
    scope_rows: &[Vec<u32>],
    stratum: Option<&CommunityScope>,
) -> (LabelledScopes, Vec<Vec<u32>>) {
    let one_receiving_type = stratum.is_some_and(|s| matches!(s.kind, StratumKind::CellTypes(_)));
    scopes
        .iter()
        .zip(scope_rows)
        .filter(|((_, scope), _)| !(one_receiving_type && matches!(scope, Scope::CellType(_))))
        .map(|(scope, rows)| {
            let inside: Vec<u32> = match stratum {
                Some(s) => rows
                    .iter()
                    .copied()
                    .filter(|&r| s.in_community[r as usize])
                    .collect(),
                None => rows.clone(),
            };
            (scope.clone(), inside)
        })
        .filter(|(_, rows)| !rows.is_empty())
        .unzip()
}

/// One row per label present in `codes`, ascending by code: `prefix:name`
/// with its scope, a code without a name read as its number, the
/// [`UNASSIGNED`] label (cells with none) left out.
fn labelled_scopes(
    codes: &[u32],
    names: &[Box<str>],
    prefix: &str,
    scope: fn(u32) -> Scope,
) -> Vec<(Box<str>, Scope)> {
    let mut present = codes.to_vec();
    present.sort_unstable();
    present.dedup();
    present
        .into_iter()
        .filter_map(|c| {
            let name = names
                .get(c as usize)
                .map_or_else(|| c.to_string(), |n| n.to_string());
            (name != UNASSIGNED).then(|| (format!("{prefix}:{name}").into(), scope(c)))
        })
        .collect()
}

/// The outcome model's per-type effect modifiers over the receivers
/// `fitted` (rows of `codes`, each row's cell-type code): one indicator per
/// type among them but their most common (the reference, its effect the
/// outcome model's own `T` term; ties to the smaller code), in code order,
/// each written over every row. Built from the fitted receivers alone, so a
/// type none of them has gets no column and the reference is one they have:
/// no indicator is constant on the rows fitted, and none is the sum of the
/// others. None with fewer than two types among them. `--link-community K`
/// and the stratified run's community K fit the same modifiers so.
pub fn cell_type_modifiers(codes: &[u32], fitted: &[u32]) -> Vec<Vec<f64>> {
    let mut count: std::collections::BTreeMap<u32, usize> = Default::default();
    for &row in fitted {
        *count.entry(codes[row as usize]).or_default() += 1;
    }
    let reference = count
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .map(|(&c, _)| c);
    count
        .keys()
        .filter(|&&c| Some(c) != reference)
        .map(|&c| codes.iter().map(|&x| f64::from(u8::from(x == c))).collect())
        .collect()
}

/// The rows (ascending) inside each scope, given each row's section, cell
/// type and region.
pub fn scope_rows(
    scopes: &[Scope],
    section: &[u32],
    cell_type: Option<&[u32]>,
    region: Option<&[u32]>,
) -> Vec<Vec<u32>> {
    let mut at: HashMap<Scope, Vec<usize>> = HashMap::default();
    for (k, &s) in scopes.iter().enumerate() {
        at.entry(s).or_default().push(k);
    }
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); scopes.len()];
    for i in 0..section.len() {
        let own = [
            Some(Scope::All),
            Some(Scope::Section(section[i])),
            cell_type.map(|ct| Scope::CellType(ct[i])),
            region.map(|r| Scope::Region(r[i])),
        ];
        for s in own.iter().flatten() {
            for &k in at.get(s).into_iter().flatten() {
                out[k].push(i as u32);
            }
        }
    }
    out
}

/// The receivers' identity projection and its bins (`identity_bits` of
/// it), every row of an `excluded` gene weighted out, so a receiver's
/// identity is not partly its own outcome.
pub fn identity_bins(
    data: &SparseIoVec,
    axis: &FeatureAxis,
    excluded: &HashSet<usize>,
    cell_section: &[Box<str>],
) -> anyhow::Result<(Mat, Vec<usize>)> {
    let k = INTERNALS;
    let row_weights: Vec<f32> = (0..data.num_rows())
        .map(|r| {
            if excluded.contains(&axis.feature_of_row(r)) {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    let n_excluded = row_weights.iter().filter(|&&w| w == 0.0).count();
    if 2 * n_excluded > row_weights.len() {
        warn!(
            target: LOG_TARGET,
            "Receiver identity leaves out {n_excluded} of {} rows (signalling and \
             program genes); on a small panel it rests on few genes",
            row_weights.len()
        );
    }
    let identity =
        data.project_columns_weighted(k.identity_dim, None, Some(cell_section), &row_weights)?;
    let bits = k.identity_bits.min(k.identity_dim);
    let bins = binary_sort_columns(&identity.proj, bits)?;
    Ok((identity.proj, bins))
}
