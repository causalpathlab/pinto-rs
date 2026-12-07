//! The lra charts fitted on demand, the response by propensity and the
//! response by dose, each split in two: a request read from the table on
//! the screen's thread at once ([`super::LraView::propensity_request`],
//! [`super::LraView::dose_request`]), owned and sendable, and its fit,
//! which refits the pair and can run on a thread of its own.

use crate::lr_activity::input::Contacts as RunContacts;
use crate::lr_activity::ligand_effect::dose_response::{DoseOpts, DoseScale};
use crate::lr_activity::ligand_effect::output::Estimator;
use crate::lr_activity::ligand_effect::potential_outcomes::{
    dose_group_outcomes_of_run, dose_response_of_run, load_run_contacts,
    receiver_outcomes_of_run_at, DoseCutoffs, ReceiverOutcomes, ThresholdAt,
};
use crate::lr_activity::ligand_effect::propensity_curves::{
    PropensityCurveMode, PropensityCurveOpts,
};
use crate::util::metadata::LraOptions;
use crate::view::dose_plot::{DosePanel, DosePlot, DoseShow};
use crate::view::fit_pool::{fit_pool, on_fit_pool};
use crate::view::propensity_plot::{self, PropensityPanel, PropensityPlot};
use std::path::PathBuf;

/// Scopes of a response by dose fitted at once, on the run's contacts read
/// once for them: each fit builds its own tissue, so the memory is about
/// this many tissues beside one reading of the contacts, while the fits
/// inside share the cores.
const SCOPES_AT_ONCE: usize = 4;

/// One panel of a response by dose: its name and the options it is fitted
/// with (the table's, or a link community's).
#[derive(Clone, Debug, PartialEq)]
pub struct DoseScope {
    pub name: crate::view::dose_plot::Scope,
    pub options: LraOptions,
}

/// A pair's response by dose, as asked: everything its fit needs.
#[derive(Clone, Debug)]
pub struct DoseRequest {
    pub manifest: PathBuf,
    pub pair: String,
    pub scale: DoseScale,
    pub opts: DoseOpts,
    pub show: DoseShow,
    /// The table's own scope first, then each link community asked for.
    pub scopes: Vec<DoseScope>,
}

impl DoseRequest {
    /// One scope's panel, on the run's contacts read for it.
    fn fit_scope(&self, scope: &DoseScope, contacts: &RunContacts) -> DosePanel {
        let curve = dose_response_of_run(
            &self.manifest,
            &scope.options,
            &self.pair,
            self.scale,
            &self.opts,
            Some(contacts),
        );
        DosePanel {
            scope: scope.name.clone(),
            curve: curve.map_err(|e| format!("{e:#}")),
        }
    }

    /// Every scope's panel, in the scopes' order, on the fit pool: the
    /// scopes that can share a reading of the run's contacts
    /// ([`DoseRequest::scopes_by_reading`]) fitted together on one, up to
    /// [`SCOPES_AT_ONCE`] side by side, and that reading let go before the
    /// next group's.
    pub fn fit(&self) -> DosePlot {
        on_fit_pool(|| {
            let mut panels: Vec<Option<DosePanel>> = self.scopes.iter().map(|_| None).collect();
            for (reader, group) in self.scopes_by_reading() {
                let read = load_run_contacts(&self.manifest, &self.scopes[reader].options);
                for (k, panel) in group.iter().copied().zip(self.fit_group(&group, read)) {
                    panels[k] = Some(panel);
                }
            }
            self.plot(
                panels
                    .into_iter()
                    .map(|p| p.expect("every scope fitted"))
                    .collect(),
            )
        })
    }

    /// The panels of the scopes at `group`, on their one reading of the
    /// run's contacts, `read`; each says why not when it could not be read.
    pub fn fit_group(&self, group: &[usize], read: anyhow::Result<RunContacts>) -> Vec<DosePanel> {
        match read {
            Ok(contacts) => in_parallel(fit_pool(), group, SCOPES_AT_ONCE, |&k| {
                self.fit_scope(&self.scopes[k], &contacts)
            })
            .into_iter()
            .zip(group)
            .map(|(panel, &k)| {
                // a scope whose fit panicked says so in its own panel
                panel.unwrap_or_else(|why| DosePanel {
                    scope: self.scopes[k].name.clone(),
                    curve: Err(format!("the fit stopped: {why}")),
                })
            })
            .collect(),
            Err(e) => {
                let why = format!("{e:#}");
                group
                    .iter()
                    .map(|&k| DosePanel {
                        scope: self.scopes[k].name.clone(),
                        curve: Err(why.clone()),
                    })
                    .collect()
            }
        }
    }

    /// The scopes' positions, grouped to share one reading of the run's
    /// contacts, each with the scope whose options read it: the same cell
    /// types and the same regions file, so a file one scope cannot read
    /// fails only the scopes that read it. Groups in the order their first
    /// scope comes.
    fn scopes_by_reading(&self) -> Vec<(usize, Vec<usize>)> {
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for (k, scope) in self.scopes.iter().enumerate() {
            let options = &scope.options;
            let shares = |reader: usize| {
                let read = &self.scopes[reader].options;
                read.cell_types == options.cell_types && read.region == options.region
            };
            match groups.iter_mut().find(|(reader, _)| shares(*reader)) {
                Some((_, at)) => at.push(k),
                None => groups.push((k, vec![k])),
            }
        }
        groups
    }

    /// The plot of `panels`, fitted for this request.
    pub fn plot(&self, panels: Vec<DosePanel>) -> DosePlot {
        DosePlot {
            title: format!(
                "{}  response by dose, {}",
                self.pair,
                self.opts.estimator.name()
            ),
            estimator: self.opts.estimator,
            scale: self.scale,
            show: self.show,
            panels,
        }
    }
}

/// The estimate a dose plot draws: the one asked for, doubly robust when
/// none is.
pub fn dose_estimate(asked: Option<Estimator>) -> Estimator {
    asked.unwrap_or(Estimator::Dr)
}

/// The estimate the list shows as asked: none when it is its default,
/// which `--lra-estimate` leaves out, so a plot drawn from it draws what
/// its command draws.
pub fn list_asked(list: Estimator) -> Option<Estimator> {
    Some(list).filter(|e| *e != Estimator::default())
}

/// `fit` of each of `items`, in their order, at most `at_once` at a time,
/// as tasks of `pool`, so each fit's own parallel work runs on the same
/// threads, and a pool of one thread fits them one after another; an item
/// whose fit panicked gives the text it panicked with, and the others
/// their values.
fn in_parallel<I: Sync, T: Send>(
    pool: &rayon::ThreadPool,
    items: &[I],
    at_once: usize,
    fit: impl Fn(&I) -> T + Sync,
) -> Vec<Result<T, String>> {
    use rayon::prelude::*;
    pool.install(|| {
        items
            .chunks(at_once.max(1))
            .flat_map(|chunk| {
                chunk
                    .par_iter()
                    .map(|item| crate::view::panics::caught(|| fit(item)))
                    .collect::<Vec<_>>()
            })
            .collect()
    })
}

/// Where a response by propensity is drawn: a panel per exposure
/// threshold (two groups), or one panel of several dose groups.
#[derive(Clone, Debug, PartialEq)]
pub enum PropensityCut {
    Thresholds(Vec<ThresholdAt>),
    Groups(DoseCutoffs),
}

/// A receiver type asked for that the run's lra does not have.
#[derive(Debug)]
pub struct UnknownReceiverType {
    pub name: String,
    /// The run's cell types; none when its lra has none.
    pub known: Vec<String>,
}

impl std::fmt::Display for UnknownReceiverType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.known.as_slice() {
            [] => write!(
                f,
                "receiver type {}: the run's lra has no cell types",
                self.name
            ),
            known => write!(
                f,
                "receiver type {} is not among the cell types: {}",
                self.name,
                known.join(", ")
            ),
        }
    }
}

impl std::error::Error for UnknownReceiverType {}

/// A pair's response by propensity, as asked: everything its fit needs.
#[derive(Clone, Debug)]
pub struct PropensityRequest {
    pub manifest: PathBuf,
    pub pair: String,
    pub options: LraOptions,
    pub cut: PropensityCut,
    /// Only receivers of this cell type, when given.
    pub receiver_type: Option<String>,
    pub mode: PropensityCurveMode,
    pub opts: PropensityCurveOpts,
}

impl PropensityRequest {
    /// The pair refitted at each threshold, or into its dose groups, and
    /// each group's curves drawn.
    pub fn fit(&self) -> anyhow::Result<PropensityPlot> {
        on_fit_pool(|| {
            // the run read once: its cell types are the ones the refits select
            // receivers by, so the type is checked against them before any fit
            let contacts = load_run_contacts(&self.manifest, &self.options)?;
            if let Some(name) = &self.receiver_type {
                type_code(cell_types_read(&contacts), name)?;
            }
            let receiver_type = self.receiver_type.as_deref();
            let scope =
                receiver_type.map_or("all receivers".to_string(), |t| format!("receivers: {t}"));
            let mode_name = propensity_plot::mode_name(self.mode);
            let (title, panels) = match &self.cut {
                PropensityCut::Groups(how) => {
                    let d = dose_group_outcomes_of_run(
                        &self.manifest,
                        &self.options,
                        &self.pair,
                        how,
                        Some(&contacts),
                    )?;
                    let panel =
                        propensity_plot::group_panel(&d, receiver_type, self.mode, &self.opts)?;
                    ("response by dose group", vec![panel])
                }
                PropensityCut::Thresholds(at) => {
                    let reads = receiver_outcomes_of_run_at(
                        &self.manifest,
                        &self.options,
                        &self.pair,
                        at,
                        Some(&contacts),
                    )?;
                    let panels = reads
                        .into_iter()
                        .map(|r| threshold_panel(r, receiver_type, self.mode, &self.opts))
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    ("response by propensity", panels)
                }
            };
            Ok(PropensityPlot {
                title: format!("{}  {title}, {mode_name}  ({scope})", self.pair),
                mode: self.mode,
                panels,
            })
        })
    }
}

/// The cell types a refit of the run reads, as its `contacts` hold them:
/// the table's `--cell-types`, else the run's newest lupin round, over the
/// cells of the data (`unassigned` among them when a cell has none). What a
/// receiver type is checked against, and what the refit selects by.
fn cell_types_read(contacts: &RunContacts) -> &[Box<str>] {
    contacts.cell_type.as_ref().map_or(&[], |(_, names)| names)
}

/// The code of the cell type `name` among `names` (any case), or refused.
pub fn type_code(names: &[Box<str>], name: &str) -> Result<usize, UnknownReceiverType> {
    names
        .iter()
        .position(|n| n.eq_ignore_ascii_case(name))
        .ok_or_else(|| UnknownReceiverType {
            name: name.to_string(),
            known: names.iter().map(|n| n.to_string()).collect(),
        })
}

/// One threshold's panel from its `read`: an empty panel saying why where
/// the threshold could not be read or drawn, but a receiver type its
/// receivers lack is an error, never an empty panel.
pub fn threshold_panel(
    read: Result<ReceiverOutcomes, String>,
    receiver_type: Option<&str>,
    mode: PropensityCurveMode,
    opts: &PropensityCurveOpts,
) -> anyhow::Result<PropensityPanel> {
    let r = match read {
        Ok(r) => r,
        Err(why) => return Ok(propensity_plot::empty_panel(why)),
    };
    match propensity_plot::panel(&r, receiver_type, mode, opts) {
        Ok(panel) => Ok(panel),
        Err(e) if e.is::<UnknownReceiverType>() => Err(e),
        Err(e) => Ok(propensity_plot::empty_panel(format!("{e:#}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::in_parallel;

    #[test]
    fn scopes_share_a_reading_only_with_the_same_regions() {
        use super::{DoseRequest, DoseScope};
        use crate::util::metadata::LraOptions;
        let scope = |name: &str, region: Option<&str>| DoseScope {
            name: name.into(),
            options: LraOptions {
                region: region.map(String::from),
                ..LraOptions::default()
            },
        };
        let request = DoseRequest {
            manifest: "run.pinto.json".into(),
            pair: "L1:R1".into(),
            scale: crate::lr_activity::ligand_effect::dose_response::DoseScale::Log,
            opts: Default::default(),
            show: Default::default(),
            scopes: vec![
                scope("own", Some("regions.tsv")),
                scope("link community 1", None),
                scope("link community 2", None),
            ],
        };
        // a regions file that cannot be read fails the own scope alone
        assert_eq!(
            request.scopes_by_reading(),
            vec![(0, vec![0]), (1, vec![1, 2])]
        );
    }

    #[test]
    fn fits_whose_own_work_is_parallel_finish_on_a_pool_of_one_thread() {
        use rayon::prelude::*;
        // a fit pool of one thread, as --max-threads 1 makes it: each
        // item's own work is parallel too, as a scope's fit is
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pool = crate::view::fit_pool::fit_pool_of(1);
            let items: Vec<u64> = (0..6).collect();
            // called from the pool's own thread, as a chart's fit is
            let out = pool.install(|| {
                in_parallel(&pool, &items, 4, |&k| {
                    (0..1000u64).into_par_iter().map(|x| x * k).sum::<u64>()
                })
            });
            let _ = done.send(out);
        });
        let out = finished
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the fits on a pool of one thread never finished");
        let want: Vec<Result<u64, String>> = (0..6u64).map(|k| Ok(k * 499_500)).collect();
        assert_eq!(out, want);
    }

    #[test]
    fn an_item_that_panics_gives_its_text_and_the_others_their_values() {
        let items: Vec<u32> = (0..6).collect();
        let out = in_parallel(crate::view::fit_pool::fit_pool(), &items, 3, |&k| {
            if k == 2 {
                panic!("scope {k} has no tissue")
            }
            k * 10
        });
        assert_eq!(out.len(), 6);
        for (k, v) in out.iter().enumerate() {
            match k {
                2 => assert_eq!(v, &Err("scope 2 has no tissue".into())),
                _ => assert_eq!(v, &Ok(k as u32 * 10)),
            }
        }
    }
}
