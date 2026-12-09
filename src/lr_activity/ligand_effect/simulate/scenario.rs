//! What to simulate: the scenarios, the built-in grid, and the single
//! scenario a sweep asks for by its keys.

use serde::Deserialize as _;

/// The largest log-rate coefficient an effect is planted with: an
/// `e^2` (about 7.4-fold) lift of the program's rate on exposure. Where
/// nearly every responder is exposed the exposure term barely varies, and
/// the coefficient that would explain `effect_pve` of it grows without
/// bound (thousands-fold lifts, and draws that take hours).
pub const MAX_EFFECT_COEF: f64 = 2.0;

/// A scenario key's enum of labelled variants: its `label`, parsed back by
/// [`FromStr`](std::str::FromStr) (the error naming `what` and every label),
/// and (de)serialized as the label.
macro_rules! labelled {
    (
        $(#[$doc:meta])*
        $name:ident, $what:literal,
        [$($(#[$vdoc:meta])* $variant:ident => $label:literal),+ $(,)?]
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        #[serde(try_from = "String", into = "&'static str")]
        pub enum $name {
            $($(#[$vdoc])* $variant),+
        }

        impl $name {
            pub fn label(self) -> &'static str {
                match self {
                    $(Self::$variant => $label),+
                }
            }
        }

        impl std::str::FromStr for $name {
            type Err = anyhow::Error;

            /// A value by its [`label`](Self::label).
            fn from_str(s: &str) -> anyhow::Result<Self> {
                [$(Self::$variant),+]
                    .into_iter()
                    .find(|k| k.label() == s)
                    .ok_or_else(|| {
                        let labels = [$($label),+].join(", ");
                        anyhow::anyhow!("unknown {} {s:?} (one of {labels})", $what)
                    })
            }
        }

        impl TryFrom<String> for $name {
            type Error = anyhow::Error;

            fn try_from(s: String) -> anyhow::Result<Self> {
                s.parse()
            }
        }

        impl From<$name> for &'static str {
            fn from(k: $name) -> Self {
                k.label()
            }
        }
    };
}

labelled!(
    /// The hidden confounder's spatial form.
    ConfounderKind, "confounder",
    [
        /// Random Fourier features, the adjustment smooth's own basis
        Fourier => "fourier",
        /// Random Gaussian bumps of width `scale` contact lengths, random signs
        Bumps => "bumps",
        /// A real gene outside the benchmarked pairs, smoothed by a Gaussian of
        /// width `scale` contact lengths
        RealGene => "realgene",
    ]
);

labelled!(
    /// How the hidden field enters ligand production and response.
    ConfoundShape, "confound shape",
    [
        /// Z
        Linear => "linear",
        /// Z² − 1
        Quadratic => "quadratic",
    ]
);

labelled!(
    /// Whether the program's baseline follows the receiver's identity bin,
    /// as the real gene's does (`keep`, the default), or is one baseline
    /// pooled over the competent receivers (`off`). The bin's baseline is
    /// composition confounding: identity sets both who makes the ligand and
    /// the response, and neighbours' identities are correlated, so the seen
    /// exposure and the baseline response share the bin with no effect and
    /// no hidden field. `off` removes that path and keeps the ligand as
    /// calibrated, per bin.
    #[derive(Default)]
    Composition, "composition",
    [
        #[default]
        Keep => "keep",
        Off => "off",
    ]
);

labelled!(
    /// Whose receptor lra reads competence from under a receptor effect
    /// ([`Scenario::receptor_effect_pve`]): the receptor before the lift
    /// (`pre`, the default), so the run tests lra's estimate alone, or the
    /// lifted one (`reread`), as lra reads real data where the ligand
    /// induces its receptor: competence then follows exposure, a selection
    /// on what the exposure did. Who responds is the competence before the
    /// lift either way.
    #[derive(Default)]
    Competence, "competence",
    [
        #[default]
        Pre => "pre",
        Reread => "reread",
    ]
);

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug)]
pub struct Scenario {
    /// Share of each program gene's log-rate variance (beyond the receiver's
    /// cell type) that the contact effect explains: the effect is
    /// `√pve / sd(x)` times the exposure term `x` (true exposure × the bin's
    /// share × the dose share), its variance taken over responding receivers
    /// within their identity bins. Effect, field and log-rate noise share a
    /// variance `V`, 1, or the reference cells' log-mean variance within
    /// their groups under reference data
    /// ([`super::reference_data::ReferenceProgramGenes::log_mean_variance_within`]),
    /// so the PVE also sets the noise and hence power. The
    /// effect's log-rate coefficient is capped at [`MAX_EFFECT_COEF`]: where
    /// nearly every responder is exposed, the PVE asked is then not reached.
    pub effect_pve: f64,
    /// The effect PVE the log-rate noise makes room for, when not
    /// `effect_pve`: a single scenario's null pairs take their planted
    /// pairs', so the two labels differ by the effect alone.
    #[serde(default)]
    pub noise_effect_pve: Option<f64>,
    /// The receptor effect's PVE on the program's scale: in every exposed
    /// receiver the effect is planted in, competent or not, the planted
    /// effect's exposure terms, calibrated as the program's are to a
    /// log-rate variance of this times `V` (the variance the program's
    /// effect and noise share, not the receptor's own), lift the real
    /// receptor's counts (an added Poisson count for a rise, binomial
    /// thinning for a fall), so the field methods' receptor form has an
    /// effect to find; it needs that form read. 0 leaves the real receptor
    /// bit for bit.
    #[serde(default)]
    pub receptor_effect_pve: f64,
    /// A single scenario's null pair's withheld receptor effect: its
    /// planted pairs' [`Self::receptor_effect_pve`], so the two read as one
    /// scenario ([`Self::planted_pairs_scenario`]).
    #[serde(default)]
    pub withheld_receptor_effect_pve: Option<f64>,
    /// Whose receptor lra reads competence from under a receptor effect.
    #[serde(default)]
    pub competence: Competence,
    /// Share of the producer log odds' variance (beyond the cell type) that
    /// the hidden field explains; the rest is noise.
    pub ligand_field_pve: f64,
    /// Share of each program gene's log-rate variance (beyond the cell
    /// type) that the hidden field explains, signed: negative pushes the
    /// response against the ligand. Effect, field and noise share the
    /// variance, so `effect_pve + |response_field_pve| ≤ 1`.
    pub response_field_pve: f64,
    /// Hidden field's length scale, in contact lengths.
    pub scale: f64,
    pub confounder: ConfounderKind,
    pub shape: ConfoundShape,
    /// The program's baseline per identity bin, or pooled ([`Composition`]).
    #[serde(default)]
    pub composition: Composition,
    /// The effect varies by identity bin, scaled by `u_b ~ U[0.5, 1.5]`.
    pub heterogeneous: bool,
    /// Ligand, response and program baseline confined to a marker type.
    pub marker: bool,
    /// The planted effect grows with the true dose (a Hill curve) rather than
    /// being a step at any exposure.
    pub dose_response: bool,
    /// Where the dose response is half way, as a quantile of the positive true
    /// doses, and how sharply it rises (the Hill order).
    pub dose_midpoint: f64,
    pub dose_order: i32,
    /// The effect is planted only on receivers of this region code
    /// ([`crate::lr_activity::ligand_effect::tissue::Tissue::region`]), and read on that
    /// region's row beside the pooled one; `None` plants it everywhere.
    pub region: Option<u32>,
    pub rep: usize,
}

impl Scenario {
    /// Effect, field and noise share one variance: each PVE at least 0,
    /// the response's two summing to at most 1, the ligand's below 1. The
    /// field's scale is positive, the dose response's midpoint a quantile and
    /// its order at least 1.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.effect_pve >= 0.0
                && self.effect_pve + self.response_field_pve.abs() <= 1.0
                && (0.0..1.0).contains(&self.ligand_field_pve),
            "PVE out of range: effect {}, response field {}, ligand field {} (each a share \
             of variance; effect and |response field| sum to at most 1, ligand field below 1)",
            self.effect_pve,
            self.response_field_pve,
            self.ligand_field_pve
        );
        anyhow::ensure!(
            (0.0..1.0).contains(&self.receptor_effect_pve),
            "receptor_effect_pve {} out of range (a share of variance, below 1)",
            self.receptor_effect_pve
        );
        anyhow::ensure!(
            self.scale.is_finite() && self.scale > 0.0,
            "confound_scale {} is not a positive length",
            self.scale
        );
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.dose_midpoint) && self.dose_order >= 1,
            "dose response out of range: midpoint {} (a quantile, 0 to 1), order {} (at least 1)",
            self.dose_midpoint,
            self.dose_order
        );
        Ok(())
    }

    /// A receptor effect lifts what only the field methods' receptor form
    /// reads (`read`): without it the run would show it nowhere, so the
    /// scenario is refused.
    pub fn check_reads(
        &self,
        read: crate::lr_activity::ligand_effect::field_methods::FieldMethodsRead,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.receptor_effect_pve == 0.0 || read.receptor,
            "receptor_effect_pve lifts the receptor, which only the field methods' receptor \
             form reads: give --field-methods-read receptor (or response,receptor)"
        );
        Ok(())
    }

    /// The scenario of the planted pairs this run is benchmarked beside: a
    /// single-scenario call's null pair (its effect withheld,
    /// [`Self::noise_effect_pve`] the planted pairs' effect PVE) gives back
    /// its call's planted scenario, so planted and null pairs of one call
    /// read as one scenario; any other scenario (a planted pair's, every
    /// grid scenario's, a null grid scenario's included) is itself.
    pub fn planted_pairs_scenario(&self) -> Scenario {
        Scenario {
            effect_pve: self.noise_effect_pve.unwrap_or(self.effect_pve),
            noise_effect_pve: None,
            receptor_effect_pve: (self.withheld_receptor_effect_pve)
                .unwrap_or(self.receptor_effect_pve),
            withheld_receptor_effect_pve: None,
            ..*self
        }
    }

    /// This scenario's null pair: its effects withheld, all else alike, the
    /// planted pairs' kept to make room for the same noise and to read as
    /// one scenario with them.
    pub fn withheld(&self) -> Scenario {
        Scenario {
            effect_pve: 0.0,
            noise_effect_pve: Some(self.effect_pve),
            receptor_effect_pve: 0.0,
            withheld_receptor_effect_pve: Some(self.receptor_effect_pve),
            ..*self
        }
    }
}

/// A scenario as `lra-simulate --set` names it: each key the
/// `{out}.lra-simulate.parquet` column that records it, so a sweep's axis is
/// a column of the table. Unset keys keep [`Scenario::default`]; the planted
/// region is `--plant-region`'s.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScenarioKeys {
    pub effect_pve: f64,
    pub ligand_field_pve: f64,
    pub response_field_pve: f64,
    pub confound_scale: f64,
    pub confounder: ConfounderKind,
    pub confound_shape: ConfoundShape,
    /// A scenario recorded before the key reads as `keep`.
    pub composition: Composition,
    pub receptor_effect_pve: f64,
    pub competence: Competence,
    #[serde(deserialize_with = "flag")]
    pub heterogeneous: bool,
    #[serde(deserialize_with = "flag")]
    pub marker: bool,
    #[serde(deserialize_with = "flag")]
    pub dose_response: bool,
    pub dose_midpoint: f64,
    pub dose_order: i32,
    pub rep: usize,
}

/// A flag as given or as its 0/1 column records it.
fn flag<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    use serde::de::Error;
    match serde_json::Value::deserialize(d)? {
        serde_json::Value::Bool(b) => Ok(b),
        serde_json::Value::Number(n) if n.as_u64() == Some(0) => Ok(false),
        serde_json::Value::Number(n) if n.as_u64() == Some(1) => Ok(true),
        v => Err(D::Error::custom(format!(
            "expected true, false, 0 or 1, got {v}"
        ))),
    }
}

impl Default for ScenarioKeys {
    fn default() -> Self {
        Self::from(&Scenario::default())
    }
}

impl From<&Scenario> for ScenarioKeys {
    fn from(s: &Scenario) -> Self {
        Self {
            effect_pve: s.effect_pve,
            ligand_field_pve: s.ligand_field_pve,
            response_field_pve: s.response_field_pve,
            confound_scale: s.scale,
            confounder: s.confounder,
            confound_shape: s.shape,
            composition: s.composition,
            receptor_effect_pve: s.receptor_effect_pve,
            competence: s.competence,
            heterogeneous: s.heterogeneous,
            marker: s.marker,
            dose_response: s.dose_response,
            dose_midpoint: s.dose_midpoint,
            dose_order: s.dose_order,
            rep: s.rep,
        }
    }
}

impl ScenarioKeys {
    /// Set keys by `key=value`, as `srt-simulate --set` sets its parameters
    /// ([`crate::simulate::set_fields`]).
    pub fn with_overrides(self, sets: &[String]) -> anyhow::Result<Self> {
        crate::simulate::set_fields(&self, sets, "scenario key")
    }

    /// The scenario, planted everywhere.
    pub fn scenario(&self) -> Scenario {
        Scenario {
            effect_pve: self.effect_pve,
            ligand_field_pve: self.ligand_field_pve,
            response_field_pve: self.response_field_pve,
            scale: self.confound_scale,
            confounder: self.confounder,
            shape: self.confound_shape,
            composition: self.composition,
            receptor_effect_pve: self.receptor_effect_pve,
            competence: self.competence,
            heterogeneous: self.heterogeneous,
            marker: self.marker,
            dose_response: self.dose_response,
            dose_midpoint: self.dose_midpoint,
            dose_order: self.dose_order,
            region: None,
            rep: self.rep,
            noise_effect_pve: None,
            withheld_receptor_effect_pve: None,
        }
    }
}

/// `lra-simulate`'s single-scenario mode: one scenario, its effect planted on
/// `planted` pairs and withheld (effect 0, all else alike) on `null` further
/// pairs, so one call can be scored by AUROC and AUPRC.
#[derive(Clone, Debug)]
pub struct SingleScenario {
    pub scenario: Scenario,
    pub planted: usize,
    pub null: usize,
    /// How the planted and null pairs are chosen.
    pub assignment: PairAssignment,
}

/// How a single-scenario call chooses its planted and null pairs.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PairAssignment {
    /// The top pairs by ligand abundance, the labels interleaved by rank:
    /// the same pairs for every seed and rep
    #[default]
    InterleavedRank,
    /// Pairs drawn at random from every pair with the receivers to
    /// benchmark on, from the seed and rep: other pairs for each replicate
    Random,
}

impl PairAssignment {
    /// The rule, as the single scenario's sidecar records it.
    pub fn rule(self) -> &'static str {
        match self {
            Self::InterleavedRank => {
                "pairs ranked by ligand abundance among those with the receivers to benchmark \
                 on, the top planted + null of them labelled: the fewer label (null when equal) \
                 at rank floor((k + 1/2) m / few) for its k-th of few pairs over m ranks, the \
                 other label at the rest; planted pairs take effect_pve and receptor_effect_pve \
                 as set, null pairs both 0 with the planted pairs' log-rate noise"
            }
            Self::Random => {
                "pairs ranked by ligand abundance among those with the receivers to benchmark \
                 on, all of them eligible, ordered by mix_seed(draw_seed, rank): the first \
                 planted of the order planted, the next null null; planted pairs take \
                 effect_pve and receptor_effect_pve as set, null pairs both 0 with the \
                 planted pairs' log-rate noise"
            }
        }
    }
}

impl SingleScenario {
    /// Planted and null pairs a call asks for when not told.
    pub const PAIRS: usize = 10;

    /// The scenario `sets` makes of the defaults, checked
    /// ([`Scenario::validate`]), on `planted` and `null` pairs, at least
    /// one each.
    pub fn new(sets: &[String], planted: usize, null: usize) -> anyhow::Result<Self> {
        let scenario = ScenarioKeys::default().with_overrides(sets)?.scenario();
        scenario.validate()?;
        // the grid's scenarios read competence before any lift
        anyhow::ensure!(
            scenario.competence == Competence::Pre || scenario.receptor_effect_pve > 0.0,
            "competence=reread reads competence from the lifted receptor: it needs \
             receptor_effect_pve above 0"
        );
        anyhow::ensure!(
            planted >= 1 && null >= 1,
            "a single-scenario call needs a planted and a null pair at least (asked {planted} \
             and {null})"
        );
        Ok(Self {
            scenario,
            planted,
            null,
            assignment: PairAssignment::default(),
        })
    }
}

impl Default for Scenario {
    /// No effect, no hidden field, no departure (composition kept: the
    /// program's baseline follows the bin, so composition still confounds
    /// the unadjusted difference). The confounder kind only
    /// matters once a field PVE is set: Fourier, the original field, unless
    /// a scenario names another (the grids name theirs).
    fn default() -> Self {
        Self {
            effect_pve: 0.0,
            ligand_field_pve: 0.0,
            response_field_pve: 0.0,
            scale: 32.0,
            confounder: ConfounderKind::Fourier,
            shape: ConfoundShape::Linear,
            composition: Composition::Keep,
            receptor_effect_pve: 0.0,
            withheld_receptor_effect_pve: None,
            competence: Competence::Pre,
            heterogeneous: false,
            marker: false,
            dose_response: false,
            dose_midpoint: 0.5,
            dose_order: 2,
            region: None,
            rep: 0,
            noise_effect_pve: None,
        }
    }
}

/// The built-in benchmark: the choices its grid is built from, its
/// replicates, and how many pairs it runs on.
#[derive(Debug)]
pub struct GridOpts {
    /// Planted effects as PVE of the program genes' log rates
    /// ([`Scenario::effect_pve`]); each runs beside no effect.
    pub effect_pve: Vec<f64>,
    /// PVE of the hidden field on ligand production and on the response
    /// in confounded scenarios ([`Scenario::response_field_pve`]).
    pub field_pve: f64,
    /// Replicates of every scenario.
    pub reps: usize,
    /// Pairs benchmarked: the most abundant distinct ligands.
    pub pairs: usize,
    pub confounders: Vec<ConfounderKind>,
    /// Confounder length scales, in contact lengths; the first is the one
    /// the nonlinear shapes use.
    pub scales: Vec<f64>,
    pub shapes: Vec<ConfoundShape>,
    /// Ligand, response and program confined to one cell type.
    pub marker: bool,
    /// An effect varying by identity bin (planted effects only).
    pub heterogeneous: bool,
    /// Planted effects grow with the true dose.
    pub dose_response: bool,
    /// Where it is half way, as a quantile of the positive true doses.
    pub dose_midpoint: f64,
    /// How sharply it rises (the Hill order).
    pub dose_order: i32,
}

impl Default for GridOpts {
    fn default() -> Self {
        Self {
            effect_pve: vec![0.02],
            field_pve: 0.25,
            reps: 3,
            pairs: 3,
            confounders: vec![ConfounderKind::Bumps, ConfounderKind::RealGene],
            scales: vec![32.0, 4.0],
            shapes: vec![ConfoundShape::Linear, ConfoundShape::Quadratic],
            marker: true,
            heterogeneous: true,
            dose_response: false,
            dose_midpoint: 0.5,
            dose_order: 2,
        }
    }
}

/// The grid: no effect and each planted one, each with
///
/// - no confounding;
/// - per confounder kind: linear confounding at every scale, same-sign and
///   opposite-sign (field PVE `field_pve`, response sign ±), and each nonlinear shape at the
///   first scale, same-sign;
/// - a heterogeneous effect (planted effects only);
/// - the marker type, unconfounded.
pub fn default_grid(g: &GridOpts) -> Vec<Scenario> {
    let mut out = Vec::new();
    let thetas = std::iter::once(0.0).chain(g.effect_pve.iter().copied().filter(|&t| t != 0.0));
    for theta in thetas {
        for rep in 0..g.reps {
            let plain = Scenario {
                effect_pve: theta,
                dose_response: g.dose_response && theta != 0.0,
                dose_midpoint: g.dose_midpoint,
                dose_order: g.dose_order,
                rep,
                ..Scenario::default()
            };
            out.push(plain);
            for &confounder in &g.confounders {
                let conf = Scenario {
                    confounder,
                    ligand_field_pve: g.field_pve,
                    response_field_pve: g.field_pve,
                    ..plain
                };
                for (k, &scale) in g.scales.iter().enumerate() {
                    for &shape in &g.shapes {
                        if shape == ConfoundShape::Linear {
                            out.push(Scenario { scale, ..conf });
                            out.push(Scenario {
                                scale,
                                response_field_pve: -g.field_pve,
                                ..conf
                            });
                        } else if k == 0 {
                            out.push(Scenario {
                                scale,
                                shape,
                                ..conf
                            });
                        }
                    }
                }
            }
            if theta != 0.0 && g.heterogeneous {
                out.push(Scenario {
                    heterogeneous: true,
                    ..plain
                });
            }
            if g.marker {
                out.push(Scenario {
                    marker: true,
                    ..plain
                });
            }
        }
    }
    out
}
