//! What a `view_map` call changes the view to ([`Next`]), made in full
//! before any of it is kept, then kept ([`Open::commit`]).

use super::deviation::DeviationNext;
use super::*;

impl Open {
    /// The view `a` asks for, made in full before any of it is kept: what
    /// it loads is cached, but a call that fails leaves the view as it was.
    pub(super) fn next(&mut self, a: &MapArgs) -> anyhow::Result<Next> {
        let mut show = a
            .show
            .as_deref()
            .map(|s| value_enum(s, "show"))
            .transpose()?;
        let mut round = None;
        if let Some(path) = &a.round {
            let path = Path::new(path);
            if !self
                .round
                .as_ref()
                .is_some_and(|r| lupin::same_file(&r.path, path))
            {
                round = Some(self.base.round(path)?);
            }
            // A round given is a round to look at.
            show = show.or(Some(Show::Clusters));
        }
        let mut at = self.at;
        if let Some(tag) = &a.level {
            at = self.base.run.level_index(Some(tag))?;
            show = show.or(Some(Show::Communities));
        }
        let show = show.unwrap_or(self.show);
        if show != Show::Communities && round.is_none() && self.round.is_none() {
            let newest = self.base.rounds();
            let path = newest.first().ok_or_else(|| {
                anyhow::anyhow!(
                    "show {}: no lupin round of this run; give round",
                    super::super::value_name(&show)
                )
            })?;
            round = Some(self.base.round(path)?);
        }
        if self.levels[at].is_none() {
            self.levels[at] = Some(self.base.level(at, false)?);
        }
        let regrouped = drawn(show, at, round.as_ref().or(self.round.as_ref()))
            != drawn(self.show, self.at, self.round.as_ref());
        let clip = match a.clip {
            Some(c) => super::super::check_clip(c).map_err(anyhow::Error::msg)?,
            None => self.clip,
        };
        let deviation = self.deviation_next(a, clip)?;

        let level = super::super::shown_mut(
            &mut self.levels,
            round.as_mut().or(self.round.as_mut()),
            show,
            at,
        );
        let edges = a.edges.unwrap_or(self.edges);
        if edges {
            self.base.load_edges(level)?;
        }
        let edges_shown = match &a.edges_shown {
            Some(s) => value_enum(s, "edges_shown")?,
            None => self.edges_shown,
        };
        let look = next_look(self.look, a)?;
        let comm = &level.comm;
        let mut layer = if regrouped {
            self.layer.fit(comm)
        } else {
            self.layer
        };
        if let Some(asked) = &a.layer {
            layer = asked.parse()?;
            layer.check(comm)?;
        }
        let focus = match &a.focus {
            Some(ids) => {
                let ids = ids
                    .iter()
                    .map(group_id)
                    .collect::<anyhow::Result<Vec<_>>>()?;
                super::super::parse_focus(&ids, comm, level.grouping)?
            }
            None if regrouped => vec![false; comm.k],
            None => self.focus.clone(),
        };
        let point = match a.point_size {
            Some(p) => super::super::check_point_size(p).map_err(anyhow::Error::msg)?,
            None => self.point,
        };
        let source = match &a.source {
            Some(s) => value_enum(s, "source")?,
            None => self.source,
        };

        let feature = match a.gene.as_deref() {
            Some("") => None,
            Some(feature) => Some(feature),
            // A layer asked for is drawn in place of the gene, as `1`–`4` do.
            None if a.layer.is_some() => None,
            // a stage-2 map left is no gene of the run's
            None => self.gene.as_ref().and_then(GeneMap::expression_feature),
        };
        // A map made is kept unless its source or clip changed, or it is
        // the model's expected level of a grouping no longer shown.
        let kept = feature.is_some_and(|f| {
            self.gene.as_ref().is_some_and(|g| {
                g.expression_feature()
                    .is_some_and(|e| e == f || markers::symbol(e) == f)
                    && (g.source, g.clip) == (source, clip)
                    && !(regrouped && g.source == Source::Expected)
            })
        });
        let mut opened = None;
        let gene = match (deviation, feature) {
            (DeviationNext::Map(map, on), _) => {
                opened = on;
                Some(Some(*map))
            }
            (DeviationNext::Unchanged, _) => None,
            _ if kept => None,
            (_, Some(f)) => Some(Some(self.base.gene(level, f, source, clip)?)),
            (_, None) => Some(None),
        };

        let theme = a
            .theme
            .as_deref()
            .map(|t| value_enum(t, "theme"))
            .transpose()?;
        Ok(Next {
            at,
            show,
            round,
            theme,
            layer,
            focus,
            edges,
            edges_shown,
            look,
            point,
            source,
            clip,
            gene,
            deviation: opened,
            rank_by: a
                .rank_by
                .as_deref()
                .map(|r| value_enum(r, "rank_by"))
                .transpose()?,
            window: self.window(a)?,
        })
    }

    pub(super) fn commit(&mut self, n: Next) {
        (self.at, self.show) = (n.at, n.show);
        if let Some(round) = n.round {
            self.round = Some(round);
        }
        if let Some(theme) = n.theme {
            super::super::repalette(&self.base, theme, &mut self.levels, self.round.as_mut());
        }
        (self.layer, self.focus, self.point) = (n.layer, n.focus, n.point);
        (self.edges, self.edges_shown, self.look) = (n.edges, n.edges_shown, n.look);
        (self.source, self.clip) = (n.source, n.clip);
        if let Some(gene) = n.gene {
            self.gene = gene;
        }
        if let Some(by) = n.rank_by {
            self.rank_by = by;
        }
        if let Some(on) = n.deviation {
            self.deviation = Some(on);
        }
        self.window = n.window;
    }
}

/// What a `view_map` call changes the view to.
pub(super) struct Next {
    at: usize,
    show: Show,
    /// A round newly read, shown from now on.
    round: Option<Round>,
    theme: Option<Theme>,
    layer: Layer,
    focus: Vec<bool>,
    edges: bool,
    edges_shown: EdgesShown,
    look: FigureLook,
    point: f32,
    source: Source,
    clip: f32,
    /// The gene map from now on, when it is another.
    gene: Option<Option<GeneMap>>,
    /// Stage 2 newly opened for the gene map, kept with it.
    deviation: Option<Box<crate::view::deviation::OnMap>>,
    /// What orders stage 2's ranked genes from now on, when another.
    rank_by: Option<crate::view::deviation::RankBy>,
    window: Rect,
}
