//! The contact dose each receiver gets, the exposure called from it at a
//! threshold, and how much of it neighbour identity explains.

use super::contacts::Contacts;
use super::link_community_scope::CommunityScope;
use super::options::EffectOpts;
use super::tissue::Tissue;
use std::borrow::Cow;
use std::sync::Arc;

/// The exposure side of a pair's per-row quantities: the same under every
/// weighting of its program.
#[derive(Clone)]
pub struct Exposure {
    /// The exposure threshold `t` is read at. As built from a ligand
    /// ([`Exposure::build`]) it is [`choose_threshold`] over every receiver
    /// of the stratum, before any receptor is known; a pair reads its own
    /// own threshold over its competent receivers
    /// ([`super::thresholds::pair_exposure`]).
    pub tau: f64,
    pub t: Vec<bool>,
    /// `log1p` of the receiver's own ligand / size factor.
    pub own: Vec<f64>,
    /// `log1p` of the mean ligand / size factor over second-order
    /// neighbours.
    pub niche: Vec<f64>,
    /// Ligand / size factor summed over each row's contacts, which the
    /// threshold is read from.
    pub dose: Vec<f64>,
    /// The count of the contacts the dose is summed over, in the design's
    /// basis ([`super::confounders::contact_count_basis`]), where it differs
    /// from the design's own contact count for some receiver of the stratum
    /// ([`CommunityScope::exposure_contact_count_differs`]: a link community,
    /// or a sender → receiver type stratum): what exposure grows with there,
    /// which the design's count does not carry. `None` over the tissue's own
    /// contacts, and for a receiving type over every sender, whose receivers'
    /// count is the design's; shared by every threshold's exposure.
    pub stratum_contact_count: Option<Arc<[Vec<f64>; super::confounders::CONTACT_COUNT_COLS]>>,
}

impl Exposure {
    /// The exposure side from the ligand counts the estimator sees: under a
    /// stratum ([`Tissue::community`]) the dose runs through its links and
    /// the threshold is read from its receivers' doses alone.
    pub fn build(tissue: &Tissue, ligand_counts: &[f64], opts: &EffectOpts) -> Self {
        let stratum = tissue.community.as_ref();
        let contacts = stratum.map_or(&tissue.contacts, |s| &s.exposure_contacts);
        let (lnorm, dose) = contact_dose(contacts, &tissue.size_factor, ligand_counts);
        let own = lnorm.iter().map(|v| v.ln_1p()).collect();
        Self::of_dose(dose, (own, niche_ligand(tissue, &lnorm)), stratum, opts)
    }

    /// This exposure's ligand `ligand_counts` seen through `stratum`'s links
    /// instead, its threshold read from its receivers' doses, as
    /// [`Self::build`] makes it on the tissue under `stratum`
    /// ([`super::tissue::CommunityView`]): the own and niche ligand, which no
    /// contacts change, kept rather than computed again.
    pub fn through(
        &self,
        tissue: &Tissue,
        stratum: &CommunityScope,
        ligand_counts: &[f64],
        opts: &EffectOpts,
    ) -> Self {
        let contacts = &stratum.exposure_contacts;
        let (_, dose) = contact_dose(contacts, &tissue.size_factor, ligand_counts);
        let own_and_niche = (self.own.clone(), self.niche.clone());
        Self::of_dose(dose, own_and_niche, Some(stratum), opts)
    }

    /// The exposure side of the contact `dose` with the receiver's own and
    /// niche ligand `(own, niche)`, under `stratum` (`None`: the tissue): the
    /// threshold read from the stratum's receivers' doses, and the stratum's
    /// contact count where it differs from the design's.
    fn of_dose(
        dose: Vec<f64>,
        (own, niche): (Vec<f64>, Vec<f64>),
        stratum: Option<&CommunityScope>,
        opts: &EffectOpts,
    ) -> Self {
        let inside = stratum.map(|s| s.in_community.as_slice());
        let tau = choose_threshold(&receiver_doses(&dose, inside), opts);
        Self {
            tau,
            t: exposed(&dose, tau),
            own,
            niche,
            dose,
            stratum_contact_count: stratum_contact_count(stratum),
        }
    }

    /// The same exposure read at another threshold.
    pub fn at(&self, tau: f64) -> Self {
        Self {
            tau,
            t: exposed(&self.dose, tau),
            own: self.own.clone(),
            niche: self.niche.clone(),
            dose: self.dose.clone(),
            stratum_contact_count: self.stratum_contact_count.clone(),
        }
    }
}

/// Whether an exposure under `stratum` (`None`: the tissue) carries the
/// count of its contacts itself: only where that count differs from the
/// design's ([`CommunityScope::exposure_contact_count_differs`]).
pub(super) fn counts_stratum_contacts(stratum: Option<&CommunityScope>) -> bool {
    stratum.is_some_and(|s| s.exposure_contact_count_differs)
}

/// The count of `stratum`'s exposure contacts in the design's basis, where
/// it differs from the design's ([`Exposure::stratum_contact_count`]).
fn stratum_contact_count(
    stratum: Option<&CommunityScope>,
) -> Option<Arc<[Vec<f64>; super::confounders::CONTACT_COUNT_COLS]>> {
    stratum
        .filter(|s| s.exposure_contact_count_differs)
        .map(|s| {
            Arc::new(super::confounders::contact_count_basis(
                &s.exposure_contacts,
            ))
        })
}

/// The doses the threshold is read from: a stratum's receivers' (`inside`
/// each row's), else every row's. The viewer reads them so too.
pub fn receiver_doses<'a>(dose: &'a [f64], inside: Option<&[bool]>) -> Cow<'a, [f64]> {
    match inside {
        Some(inside) => dose
            .iter()
            .zip(inside)
            .filter(|&(_, &is_inside)| is_inside)
            .map(|(&d, _)| d)
            .collect(),
        None => Cow::Borrowed(dose),
    }
}

pub fn exposed(a: &[f64], tau: f64) -> Vec<bool> {
    a.iter().map(|&v| v > tau).collect()
}

/// The exposure threshold over the doses `a`: the requested τ, else 0 (any
/// ligand on a neighbour) when that leaves `min_arm` of `a` on each side,
/// else the median of `a`; 0 when `a` is empty. An abundant ligand reaches
/// nearly every receiver, and its contrast is then high against low
/// exposure rather than some against none. A pair's own threshold reads it over
/// the doses of the receivers its arms are counted on: the stratum's
/// receivers competent at the middle competence threshold
/// ([`super::thresholds::pair_exposure`]).
pub fn choose_threshold(a: &[f64], opts: &EffectOpts) -> f64 {
    if let Some(t) = opts.threshold {
        return t;
    }
    if a.is_empty() {
        return 0.0;
    }
    let pos = a.iter().filter(|&&v| v > 0.0).count();
    if pos >= opts.min_arm && a.len() - pos >= opts.min_arm {
        return 0.0;
    }
    let mut s = a.to_vec();
    s.sort_by(|x, y| x.total_cmp(y));
    // Strictly-above split: step below the median when ties at the median
    // would leave the exposed arm empty.
    let med = s[s.len() / 2];
    if a.iter().filter(|&&v| v > med).count() >= opts.min_arm {
        med
    } else {
        s.iter().rev().copied().find(|&v| v < med).unwrap_or(0.0)
    }
}

/// Each row's ligand over its size factor, and its contact dose: that
/// summed over its contacts, which the exposure threshold reads.
pub fn contact_dose(
    contacts: &Contacts,
    size_factor: &[f64],
    ligand_counts: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let lnorm: Vec<f64> = ligand_counts
        .iter()
        .zip(size_factor)
        .map(|(c, s)| c / s)
        .collect();
    let a = contacts.sum(&lnorm);
    (lnorm, a)
}

/// `log1p` of the mean of `lnorm` (ligand / size factor) over each row's
/// second-order neighbours.
pub fn niche_ligand(tissue: &Tissue, lnorm: &[f64]) -> Vec<f64> {
    tissue
        .second_mean(lnorm)
        .into_iter()
        .map(f64::ln_1p)
        .collect()
}
