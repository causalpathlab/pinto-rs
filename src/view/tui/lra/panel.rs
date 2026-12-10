//! The lra layer's panel: the table, the filter, the pairs (each
//! clickable), the selected pair's row and map key, or the pairs drawn
//! together, and the job.

use super::*;

impl App<'_> {
    /// The layer's panel: the table, the filter, the pairs (each
    /// clickable), the selected pair's row, the map's key, and the job.
    pub(in crate::view::tui) fn lra_lines(
        &self,
        room: usize,
    ) -> Vec<(Line<'static>, Option<Pick>)> {
        let (bold, dim) = (style::bold(), style::dim());
        let width = usize::from(self.side.width).saturating_sub(2).max(20);
        let mut out: Vec<(Line<'static>, Option<Pick>)> = vec![(Line::raw(""), None)];
        let job: Vec<(Line<'static>, Option<Pick>)> = self
            .lra_job
            .iter()
            .flat_map(|j| {
                [
                    (
                        Line::styled(
                            format!(
                                " {}  X stops",
                                style::middle(&j.what, width.saturating_sub(10))
                            ),
                            bold,
                        ),
                        None,
                    ),
                    (Line::raw(format!(" {}", j.queue.row(0, width))), None),
                ]
            })
            .collect();
        let Some(v) = self.lra.as_ref() else {
            out.push((Line::styled(" ligand-receptor pairs", bold), None));
            out.push((Line::raw(" no lra table for this run"), None));
            out.push((
                Line::styled(
                    format!(" {RUN_KEY} runs pinto lra on it (contact effect)"),
                    dim,
                ),
                None,
            ));
            out.extend(job);
            return out;
        };
        let table = v.table();
        let rows = &table.rows;
        let subset = table.subset_fitted();
        out.push((
            Line::from(vec![
                Span::styled(" pairs ", bold),
                Span::raw(format!(
                    "{} · {}",
                    style::middle(&v.tables[v.at].label(), LABEL_WIDTH),
                    rows.len()
                )),
                Span::styled(
                    if v.tables.len() > 1 {
                        format!("  T {}/{}", v.at + 1, v.tables.len())
                    } else {
                        String::new()
                    },
                    dim,
                ),
            ]),
            None,
        ));
        if subset {
            out.push((
                Line::styled(" subset-fitted: coexpr lfdr within this subset", dim),
                None,
            ));
        }
        if !v.marked.is_empty() {
            out.push((
                Line::styled(
                    format!(" {} marked  {RUN_KEY} runs them", v.marked.len()),
                    dim,
                ),
                None,
            ));
        }
        let filter = v.filter();
        let search = match &self.lra_search {
            Some(f) => format!("{}▏", f.text),
            None if filter.search.is_empty() => "—".into(),
            None => filter.search.clone(),
        };
        out.push((
            Line::from(vec![
                Span::styled(" sort ", dim),
                Span::raw(filter.sort.name()),
                Span::styled("  o   genes ", dim),
                Span::raw(search),
                Span::styled("  /", dim),
            ]),
            None,
        ));

        // The selected pair's lines, the key and the job: what the list
        // leaves room for.
        let mut tail: Vec<(Line<'static>, Option<Pick>)> = Vec::new();
        if let Some(row) = v.selected_row() {
            tail.push((Line::raw(""), None));
            tail.push((
                Line::from(vec![Span::styled(
                    format!(" {} → {}", row.ligand, row.receptor),
                    bold,
                )]),
                None,
            ));
            // Prose, wrapped between words to the panel, at most `most`
            // lines, a cut marked.
            let mut prose = |text: &str, style: TStyle, most: usize| {
                let wrapped = legume_tui::cli::wrap(text, width);
                let lines: Vec<&str> = wrapped.lines().collect();
                for (k, l) in lines.iter().take(most).enumerate() {
                    let cut = k + 1 == most && lines.len() > most;
                    // A word longer than the panel is cut too.
                    let l = if cut {
                        style::short(&format!("{l}…"), width)
                    } else {
                        style::short(l, width)
                    };
                    tail.push((Line::styled(format!(" {l}"), style), None));
                }
            };
            let plain = TStyle::default();
            let estimator = v.filter().estimator;
            let shown_estimate = row.estimate(estimator);
            // the estimate shown named, whichever it is: none above another
            let by = super::super::super::value_name(&estimator);
            prose(&format!("{by} · {}", change(row, estimator)), plain, 2);
            let fitted_within = if subset { " (subset-fitted)" } else { "" };
            // each form of co-expression the table holds: the published
            // one, and the adapted one on the response program
            let lfdrs: String = [
                ("coexpr", row.coexpression_lfdr),
                ("coexpr-on-program", row.coexpression_resp_lfdr),
            ]
            .into_iter()
            .filter_map(|(name, l)| Some(format!(" · {name} lfdr {}", probability_text(l?))))
            .collect();
            prose(
                &format!(
                    "p {}{lfdrs}{fitted_within}",
                    probability_text(shown_estimate.p),
                ),
                plain,
                2,
            );
            if row.tau_top.is_finite() {
                prose(
                    &format!(
                        "weighs τ {} most ({:.0}%)",
                        tau_text(row.tau_top),
                        100.0 * row.tau_top_weight
                    ),
                    plain,
                    2,
                );
            }
            prose(
                &format!(
                    "{} receivers · {} competent · {} exposed (τ {})",
                    row.n_receivers,
                    row.n_competent,
                    row.n_exposed,
                    tau_text(row.threshold)
                ),
                plain,
                2,
            );
            // The effect against the control, signed, with its p.
            if row.controls.iter().any(|c| c.p.is_finite()) {
                let each: Vec<String> = CONTROLS
                    .iter()
                    .zip(&row.controls)
                    .map(|(spec, c)| {
                        let name = spec.short;
                        if c.over.is_finite() && c.p.is_finite() {
                            let pct = curve::pct(c.over);
                            let change = percent_short(pct, pct, pct);
                            format!("{name} {change} p {}", probability_text(c.p))
                        } else {
                            format!("{name} —")
                        }
                    })
                    .collect();
                prose(&format!("effect − control: {}", each.join(" · ")), plain, 3);
            }
            // The pair's own warnings in full.
            prose(&row.warnings, dim, WHY_LINES);
            if v.together {
                tail.extend(together_lines(v, width));
            }
            match (v.shown().filter(|_| !v.together), v.show) {
                (Some(on), PairShow::Classes) => {
                    tail.push((Line::styled(" map  e: exposure, outcomes", dim), None));
                    for (name, colour, n) in on.legend() {
                        tail.push((
                            Line::from(vec![
                                Span::raw(" "),
                                Span::styled("██", TStyle::default().fg(rgb(colour))),
                                Span::raw(format!(" {name:<21} {n:>7}")),
                            ]),
                            None,
                        ));
                    }
                }
                (Some(on), show) => {
                    let gene = on.gene(self.base, show, v.filter().estimator);
                    if let (None, Some(e)) = (gene, on.outcomes_error()) {
                        let why = style::short(&format!("classes drawn: {e}"), width);
                        tail.push((Line::styled(format!(" {why}"), dim), None));
                    }
                    if let Some(gene) = gene {
                        let title = format!("{}  e: next", gene.title());
                        let theme = self.base.theme();
                        for l in super::super::gene_legend(gene, theme, &title) {
                            tail.push((l, None));
                        }
                    }
                }
                (None, _) => {}
            }
            if let Ok((_, types)) = v.shown_types() {
                tail.push((Line::styled(" links by type: share  y: next", dim), None));
                let focus = v.look.focus.as_ref();
                for c in types.cells.iter().take(TYPE_LINES) {
                    let at = focus == Some(&types.names_of(c));
                    let label_w = width.saturating_sub(9).max(8);
                    let label = style::middle(&types.label(c), label_w);
                    let text = format!(" {label:<label_w$} {:>7.1}", c.share);
                    tail.push((Line::styled(text, if at { bold } else { plain }), None));
                }
            }
        }
        for (kind, groups) in &v.simulate_by_group {
            tail.extend(simulate_by_group_lines(*kind, groups));
        }
        tail.extend(job);

        let shown = v.visible();
        let fit = room.saturating_sub(out.len() + tail.len()).max(3);
        // The window of the list that holds the cursor.
        let first = style::first_row(self.lra_cursor, fit, shown.len());
        for (k, &i) in shown.iter().enumerate().skip(first).take(fit) {
            let r = &rows[i];
            let at = v.selected == Some(i);
            let mark = if v.marked.contains(&r.name()) {
                "*"
            } else {
                " "
            };
            // The columns first, the name in what they leave of the line
            // (`width + 1`, as the lines starting with a space).
            let e = r.estimate(v.filter().estimator);
            let right = format!(
                " {:>7} {:>7}",
                percent_short(e.pct, e.pct_lo, e.pct_hi),
                probability_text(e.p),
            );
            let name_w = (width + 1).saturating_sub(2 + right.chars().count()).max(8);
            let name = style::middle(&r.name(), name_w);
            let text = format!("{}{mark}{name:<name_w$}{right}", if at { "▸" } else { " " },);
            let style = if at { bold } else { TStyle::default() };
            out.push((Line::styled(text, style), Some(Pick::Pair(k))));
        }
        if shown.is_empty() {
            out.push((Line::styled(" no pair matches", dim), None));
        } else if shown.len() > fit {
            out.push((
                Line::styled(
                    format!(
                        " {}–{} of {}",
                        first + 1,
                        (first + fit).min(shown.len()),
                        shown.len()
                    ),
                    dim,
                ),
                None,
            ));
        }
        out.extend(tail);
        out
    }
}

/// Type pairs the panel lists under the pair, the largest share first.
const TYPE_LINES: usize = 5;

/// The panel's lines of the `lra simulate` numbers by groups of `kind`: per
/// group and effect size, in each role ([`GroupRole`]), the mean estimate
/// and mean truth over its runs (and their count). Numbers only; the reader
/// makes the call.
fn simulate_by_group_lines(
    kind: crate::lr_activity::ligand_effect::simulate::GroupKind,
    groups: &[crate::lr_activity::ligand_effect::output::GroupNumbers],
) -> Vec<(Line<'static>, Option<Pick>)> {
    use crate::lr_activity::ligand_effect::simulate::GroupRole;
    // the group column's width, its names cut to it
    const NAME_W: usize = 12;
    // a role's cell: mean estimate / mean truth (runs)
    const CELL_W: usize = 21;
    let (bold, dim) = (style::bold(), style::dim());
    let heads: Vec<String> = GroupRole::ALL
        .iter()
        .map(|r| format!("{:<CELL_W$}", format!("{} est/truth (runs)", r.name())))
        .collect();
    let mut out = vec![
        (Line::raw(""), None),
        (
            Line::styled(format!(" simulate by {}", kind.label()), bold),
            None,
        ),
        (
            Line::styled(
                format!(" {:<5} {:<NAME_W$} {}", "pve", "group", heads.join(" · ")),
                dim,
            ),
            None,
        ),
    ];
    for g in groups {
        let name = style::middle(&g.group, NAME_W);
        let cells: Vec<String> = (0..GroupRole::ALL.len())
            .map(|r| match g.runs[r] {
                0 => format!("{:<CELL_W$}", "-"),
                n => format!(
                    "{:<CELL_W$}",
                    format!("{:+.3}/{:+.3} ({n})", g.mean_estimate[r], g.mean_truth[r])
                ),
            })
            .collect();
        out.push((
            Line::raw(format!(
                " {:<5.2} {name:<NAME_W$} {}",
                g.effect_pve,
                cells.join(" · ")
            )),
            None,
        ));
    }
    out
}

/// The panel's lines for the marked pairs drawn together: each pair with
/// its colour, responders and links, or why none are drawn.
fn together_lines(v: &LraView, width: usize) -> Vec<(Line<'static>, Option<Pick>)> {
    let dim = style::dim();
    let Some(t) = v.together_shown() else {
        let why = " no pairs drawn together: mark two or more (v: one)";
        return vec![(Line::styled(why, dim), None)];
    };
    let mut out = vec![(
        Line::styled(" pairs together: responders · links  v: one", dim),
        None,
    )];
    let name_w = width.saturating_sub(18).max(8);
    for (name, colour, n, led) in t.legend() {
        let name = style::middle(&name, name_w);
        let text = format!(" {name:<name_w$} {n:>6} {led:>6}");
        out.push((
            Line::from(vec![
                Span::raw(" "),
                Span::styled("██", TStyle::default().fg(rgb(colour))),
                Span::raw(text),
            ]),
            None,
        ));
    }
    out
}
