use super::super::data::Communities;
use super::draw::error_lines;
use super::*;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::text::Line;

#[test]
fn an_error_popup_wraps_its_message_to_fit() {
    let msg = format!(
        "lupin annotate: {} is unreadable\nsecond line",
        "x/".repeat(60)
    );
    let lines: Vec<String> = error_lines(&msg, 40)
        .iter()
        .map(ToString::to_string)
        .collect();
    assert!(lines.iter().all(|l| l.chars().count() <= 38), "{lines:?}");
    let text: String = lines.iter().map(|l| l.trim_start()).collect();
    assert!(text.contains(&"x/".repeat(60)), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("second line")));
    assert!(lines.last().unwrap().contains("closes"));
}

/// The lra layer on screen: `I` opens it, the pair list fills the panel,
/// a pair picked is drawn in its classes and its curve goes under the
/// map, and the list searches by genes.
#[test]
fn the_lra_layer_lists_pairs_and_draws_the_one_picked() {
    use super::super::tests::lra::{lra_run, receivers, WARNING};
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let args = super::super::tests::view_args(&prefix, &[]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let level = base.level(0, false).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(&base, level, &args, gfx, &session);
    app.map = Rect::new(0, 0, 80, 48);
    app.canvas = app.map;
    app.side = Rect::new(80, 0, WIDE_PANEL, 48);
    let key = |c: KeyCode| KeyEvent::new(c, KeyModifiers::NONE);
    let text =
        |app: &App| -> Vec<String> { app.panel(48).0.iter().map(ToString::to_string).collect() };

    app.toggle_lra(None).unwrap();
    assert!(app.lra_on && app.wide());
    let lines = text(&app);
    let all = lines.join("\n");
    assert!(all.contains("pairs full table · 3"), "{all}");
    assert!(all.contains("T 1/2"), "{all}");
    assert!(all.contains("L1:R1") && all.contains("0.010"), "{all}");
    assert!(all.contains("I or Esc leave"), "{all}");
    // The list is clickable, a row per pair.
    let (_, picks) = app.panel(48);
    let pairs = picks
        .iter()
        .filter(|(_, p)| matches!(p, Pick::Pair(_)))
        .count();
    assert_eq!(pairs, 3);
    // Its columns line up: the change and the p, each 7 wide after a space,
    // end every row.
    let (lines, _) = app.panel(48);
    for (at, _) in picks.iter().filter(|(_, p)| matches!(p, Pick::Pair(_))) {
        let row: Vec<char> = lines[*at].to_string().chars().collect();
        let n = row.len();
        assert!(row[n - 16] == ' ' && row[n - 8] == ' ', "{row:?}");
    }
    assert!(app.lra_drawn().is_none(), "nothing picked yet");

    // ↓ picks the first pair, by p; it is drawn in its classes.
    app.lra.as_mut().unwrap().receivers = Some(receivers(&base, contacts));
    assert!(app.lra_key(key(KeyCode::Down), None).unwrap());
    // Drawn with the map, not by the key.
    assert!(app.lra_drawn().is_none());
    app.draw_pending_pair(None);
    assert!(app.error.is_none(), "{:?}", app.error);
    let all = text(&app).join("\n");
    assert!(
        all.contains("▸ L1:R1") || all.contains("▸L1:R1") || all.contains("▸ L1"),
        "{all}"
    );
    assert!(all.contains("L1 → R1"), "{all}");
    assert!(all.contains("+25% (95% CI +20% to +30%)"), "{all}");
    assert!(all.contains("sender (ligand+)"), "{all}");
    // Every line fits the panel, its words whole: the pair's reasons read
    // in full, and which threshold the average leans on.
    let room = usize::from(app.side.width) - 1;
    for l in text(&app) {
        assert!(l.chars().count() <= room, "{l:?} is wider than {room}");
    }
    let flat = all.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(WARNING), "{all}");
    assert!(flat.contains("weighs τ 2 most (80%)"), "{all}");
    // The effect against the control, signed: a small p can mean it
    // falls short of it, as here of the receptor-negative receivers.
    assert!(
        flat.contains("effect − control: receptor− -4.9% p 0.010") && !flat.contains("background"),
        "{all}"
    );
    let (level, style) = app.drawn();
    assert_eq!(level.comm.tag, "L1:R1");
    let vp = app.viewport();
    let frame = base.render(level, &style, app.drawn_gene(), &vp);
    let sender = super::super::lra::class_palette(Theme::Dark, &Default::default())[0];
    assert!(
        frame.rgba.chunks(4).any(|p| p[..3] == sender),
        "senders are drawn in their colour"
    );

    // e: the exposure; c: the curve under the map, taller frame.
    app.lra_key(key(KeyCode::Char('e')), None).unwrap();
    assert!(app.drawn_gene().is_some());
    assert!(text(&app).join("\n").contains("L1 contact exposure"));
    app.lra_key(key(KeyCode::Char('c')), None).unwrap();
    assert!(app.lra_chart_shows());
    let frame = base.render(level_of(&app), &app.drawn().1, app.drawn_gene(), &vp);
    let h = frame.h;
    app.canvas = Rect::new(0, 0, 80, 64);
    let tall = app.with_lra_chart(frame);
    assert!(tall.h > h && tall.rgba.len() == tall.w * tall.h * 4);
    // c again: the links by cell type, none on a run without types, so no
    // band and the map alone; y says why it leaves the links
    app.lra_key(key(KeyCode::Char('c')), None).unwrap();
    assert!(!app.lra_chart_shows() && app.status.contains("no cell types"));
    let frame = base.render(level_of(&app), &app.drawn().1, app.drawn_gene(), &vp);
    assert_eq!(app.with_lra_chart(frame).h, h);
    app.lra_key(key(KeyCode::Char('y')), None).unwrap();
    assert!(app.status.contains("no cell types"), "{}", app.status);
    assert!(app.lra.as_ref().unwrap().look.focus.is_none());
    // c past the responses by propensity and by dose (fitted only when
    // drawn): nothing under the map; c again, the curve
    for _ in 0..3 {
        app.lra_key(key(KeyCode::Char('c')), None).unwrap();
    }
    assert!(!app.lra_chart_shows());
    app.lra_key(key(KeyCode::Char('c')), None).unwrap();

    // / genes, typed and kept.
    app.lra_key(key(KeyCode::Char('/')), None).unwrap();
    for c in "g0".chars() {
        app.lra_key(key(KeyCode::Char(c)), None).unwrap();
    }
    app.lra_key(key(KeyCode::Enter), None).unwrap();
    assert_eq!(app.lra.as_ref().unwrap().visible().len(), 1);
    // space marks the pair under the cursor for `pinto lra --only`.
    app.lra_key(key(KeyCode::Down), None).unwrap();
    app.lra_key(key(KeyCode::Char(' ')), None).unwrap();
    assert!(app.lra.as_ref().unwrap().marked.contains("L1:G0"));
    assert!(text(&app).join("\n").contains("*L1:G0"));
    // v: the marked pairs (two or more) together on the map, their legend in
    // the panel; v again: the selected pair alone
    app.lra.as_mut().unwrap().marked.insert("L1:R1".into());
    app.lra_key(key(KeyCode::Char('v')), None).unwrap();
    app.draw_pending_pair(None);
    assert!(app.error.is_none(), "{:?}", app.error);
    let (level, ..) = app.lra_drawn().expect("drawn together");
    assert_eq!(level.comm.tag, "lra pairs");
    assert!(text(&app).join("\n").contains("pairs together"));
    let still = app.still_pair().expect("drawn together");
    assert_eq!(still.name, "L1:G0,L1:R1");
    app.lra_key(key(KeyCode::Char('y')), None).unwrap();
    assert!(app.status.contains("one pair"), "{}", app.status);
    app.lra_key(key(KeyCode::Char('v')), None).unwrap();
    app.draw_pending_pair(None);
    assert_ne!(app.lra_drawn().unwrap().0.comm.tag, "lra pairs");

    // T: the subset table, co-expression's lfdr fitted within the subset.
    app.lra_key(key(KeyCode::Char('/')), None).unwrap();
    app.lra_key(key(KeyCode::Esc), None).unwrap();
    app.lra_key(key(KeyCode::Char('T')), None).unwrap();
    let all = text(&app).join("\n");
    assert!(all.contains("only L1:R1"), "{all}");
    assert!(all.contains("subset-fitted"), "{all}");
    // The export's redraw command names the pair and its table.
    app.lra.as_mut().unwrap().select("L1:R1").unwrap();
    app.draw_pair(None);
    let still = app.still_pair().expect("a pair is drawn");
    assert_eq!(still.name, "L1:R1");
    assert!(still.table.is_some());

    // I leaves the layer: the groups are drawn again.
    app.lra_key(key(KeyCode::Char('I')), None).unwrap();
    assert!(!app.lra_on && app.lra_drawn().is_none() && !app.lra_chart_shows());
}

/// The layer's keys at the edges: Ctrl and Alt chords are the viewer's
/// (Ctrl+C quits) but Ctrl+R, which runs lra; space marks successive pairs from none selected, `T`
/// draws the pair it keeps, and the curve is saved at a still's size
/// whatever room the screen gives it.
#[test]
fn the_lra_layers_keys_mark_in_turn_and_leave_chords_alone() {
    use super::super::tests::lra::{lra_run, receivers};
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let args = super::super::tests::view_args(&prefix, &[]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let level = base.level(0, false).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(&base, level, &args, gfx, &session);
    app.map = Rect::new(0, 0, 80, 12);
    app.canvas = app.map;
    app.side = Rect::new(80, 0, WIDE_PANEL, 48);
    let key = |c: KeyCode| KeyEvent::new(c, KeyModifiers::NONE);
    app.toggle_lra(None).unwrap();
    app.lra.as_mut().unwrap().receivers = Some(receivers(&base, contacts));

    // Ctrl+C is not `c`, Ctrl+L not `L`: the viewer's to handle.
    for c in ['c', 'l', 'L'] {
        let chord = KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL);
        assert!(!app.lra_key(chord, None).unwrap(), "ctrl+{c}");
    }
    let alt = KeyEvent::new(KeyCode::Char('e'), KeyModifiers::ALT);
    assert!(!app.lra_key(alt, None).unwrap());
    assert!(app.lra_below == super::lra::Below::Nothing && app.lra_job.is_none());

    // Ctrl+R runs lra, the suite's run key; with no pair chosen it asks for
    // one and starts nothing. `L` is the viewer's again: the level.
    let run = KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL);
    assert!(app.lra_key(run, None).unwrap());
    assert!(app.lra_job.is_none() && app.status.contains("ctrl+r runs it"));
    assert!(!app.lra_key(key(KeyCode::Char('L')), None).unwrap());

    // Space from no pair selected marks the first, then the second.
    let v = app.lra.as_ref().unwrap();
    assert!(v.selected.is_none());
    let order: Vec<String> = v.visible().iter().map(|&i| v.rows()[i].name()).collect();
    app.lra_key(key(KeyCode::Char(' ')), None).unwrap();
    app.lra_key(key(KeyCode::Char(' ')), None).unwrap();
    let marked: Vec<&String> = app.lra.as_ref().unwrap().marked.iter().collect();
    let mut want = vec![&order[0], &order[1]];
    want.sort();
    assert_eq!(marked, want);

    // M marks all the filter shows; again, it unmarks them.
    app.lra_key(key(KeyCode::Char('M')), None).unwrap();
    let v = app.lra.as_ref().unwrap();
    assert_eq!(v.marked.len(), v.visible().len());
    let lines = app.lra_lines(40);
    let said = |l: &Line| {
        l.spans
            .iter()
            .map(|s| s.content.as_ref())
            .collect::<String>()
    };
    assert!(lines
        .iter()
        .any(|(l, _)| said(l).contains("marked  ctrl+r runs them")));
    app.lra_key(key(KeyCode::Char('M')), None).unwrap();
    assert!(app.lra.as_ref().unwrap().marked.is_empty());
    // With none marked, ctrl+r runs the pair under the cursor.
    app.lra.as_mut().unwrap().select("L1:R1").unwrap();
    assert_eq!(app.pairs_to_run(), vec!["L1:R1".to_string()]);
    app.lra.as_mut().unwrap().marked.insert("L1:G0".into());
    assert_eq!(app.pairs_to_run(), vec!["L1:G0".to_string()]);
    app.lra.as_mut().unwrap().marked.clear();

    // T keeps the pair selected and queues it to be drawn.
    app.lra.as_mut().unwrap().select("L1:R1").unwrap();
    app.draw_pair(None);
    app.pair_pending = false;
    app.lra_key(key(KeyCode::Char('T')), None).unwrap();
    assert_eq!(app.lra.as_ref().unwrap().at, 1);
    assert!(app.pair_pending, "the pair is drawn in the new table");
    app.draw_pending_pair(None);
    assert!(app.lra_drawn().is_some());

    // The curve's export, with no room under a 12-row map.
    app.lra_key(key(KeyCode::Char('c')), None).unwrap();
    assert!(app.lra_chart_shows() && app.bars.height == 0);
    app.lra.as_mut().unwrap().load(0).unwrap();
    let stem = dir.path().join("fig-curve");
    app.export_lra_chart(&stem.to_string_lossy()).unwrap();
    // The IHDR's width and height, big-endian after the signature.
    let png = std::fs::read(format!("{}.png", stem.display())).unwrap();
    let be = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().unwrap());
    let w = (super::super::curve::STILL_WIDTH * args.export_scale.max(1)) as u32;
    assert_eq!((be(16), be(20)), (w, w * 3 / 5));
}

fn level_of<'a>(app: &'a App) -> &'a Level {
    app.drawn().0
}

/// A key whose action fails shows why in the popup and the viewer goes
/// on: `e` on a level with no edges written leaves edges off.
#[test]
fn a_key_that_fails_shows_the_error_and_the_viewer_goes_on() {
    use super::super::tests::lra::lra_run;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let args = super::super::tests::view_args(&prefix, &[]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let level = base.level(0, false).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(&base, level, &args, gfx, &session);
    app.map = Rect::new(0, 0, 80, 48);
    app.canvas = app.map;
    let key = |c: KeyCode| KeyEvent::new(c, KeyModifiers::NONE);

    app.key(key(KeyCode::Char('e')), None);
    let error = app.error.clone().expect("the failure is shown");
    assert!(error.contains("no link_community output"), "{error}");
    assert!(!app.edges, "edges stay off when they cannot load");
    assert!(!app.quit);
    // Any key closes the popup; the viewer takes keys again after it.
    app.key(key(KeyCode::Char('x')), None);
    assert!(app.error.is_none());
    app.key(key(KeyCode::Char('H')), None);
    assert!(app.structure);
}

/// `u` lays the cells out by the level's propensity, through every layout
/// and back to the tissue: each one made on its thread, drawn with the
/// level loaded on it, then kept.
#[test]
fn u_steps_through_the_layouts_and_back_to_the_tissue() {
    use super::super::tests::lra::lra_run;
    use crate::view::layout::Method;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let args = super::super::tests::view_args(&prefix, &[]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let level = base.level(0, false).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(&base, level, &args, gfx, &session);
    app.map = Rect::new(0, 0, 80, 48);
    app.canvas = app.map;
    let key = |c: KeyCode| KeyEvent::new(c, KeyModifiers::NONE);
    let made = |app: &mut App| {
        let start = std::time::Instant::now();
        while app.laying.is_some() {
            assert!(start.elapsed().as_secs() < 60, "{}", app.status);
            std::thread::sleep(std::time::Duration::from_millis(10));
            app.poll_layout();
        }
    };
    for m in Method::ALL {
        app.key(key(KeyCode::Char('u')), None);
        made(&mut app);
        assert_eq!(app.laid_out, Some((0, m)), "{}", app.status);
        assert!(!std::ptr::eq(app.base, app.tissue));
        assert_eq!(app.base.geom.n(), app.tissue.geom.n(), "{}", m.name());
        assert!(app.levels[app.cur].is_some(), "the level is loaded on it");
    }
    app.key(key(KeyCode::Char('u')), None);
    assert_eq!(app.laid_out, None);
    assert!(std::ptr::eq(app.base, app.tissue));
    // A layout made once is shown again at once.
    app.key(key(KeyCode::Char('u')), None);
    assert!(app.laying.is_none() && app.laid_out == Some((0, Method::Umap)));
    // r on a layout: back to the start level, loaded on it
    app.key(key(KeyCode::Char('r')), None);
    assert!(app.levels[app.home].is_some(), "{}", app.status);
    // a layout that could not be made: u goes on past it
    app.asked = Some(Method::Tumap);
    app.key(key(KeyCode::Char('u')), None);
    assert_eq!(app.laid_out, Some((0, Method::Tsne)), "{}", app.status);
}

/// Esc in the structure plot under the map goes back to the map alone.
#[test]
fn esc_leaves_the_structure_plot() {
    use super::super::tests::lra::lra_run;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let args = super::super::tests::view_args(&prefix, &[]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let level = base.level(0, false).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(&base, level, &args, gfx, &session);
    let key = |c: KeyCode| KeyEvent::new(c, KeyModifiers::NONE);

    app.key(key(KeyCode::Char('H')), None);
    assert!(app.view == plots::View::Map && app.structure);
    app.key(key(KeyCode::Esc), None);
    assert!(app.view == plots::View::Map && !app.structure);
}

/// A level that fails to load leaves the view as it was: the error shows,
/// and the level, grouping and structure pick stay.
#[test]
fn a_level_that_fails_to_load_leaves_the_view_as_it_was() {
    use super::super::tests::lra::lra_run;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    // A coarser level whose propensity is gone.
    let manifest = format!("{prefix}.pinto.json");
    let mut meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest).unwrap()).unwrap();
    meta["levels"] = serde_json::json!([
        {"tag": "L1", "level_index": 0, "propensity": format!("{prefix}.L1.parquet")},
        {"tag": "final", "level_index": 1, "propensity": format!("{prefix}.propensity.parquet")},
    ]);
    std::fs::write(&manifest, meta.to_string()).unwrap();
    let args = super::super::tests::view_args(&prefix, &[]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let level = base.level(1, false).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(&base, level, &args, gfx, &session);
    assert_eq!(app.cur, 1);
    app.bar_focus = Some(0);

    app.key(KeyEvent::new(KeyCode::Char('L'), KeyModifiers::NONE), None);
    assert!(app.error.is_some(), "the failure is shown");
    assert_eq!((app.cur, app.bar_focus), (1, Some(0)));
}

/// Long names sharing a prefix, as a simulation names its domains.
fn long_names() -> Communities {
    let names = [
        "shared_domain_1",
        "shared_domain_11",
        "D1_specific_domain_1",
        "D1_specific_domain_11",
    ];
    Communities::from_groups(
        "t",
        vec![0, 1, 2, 3],
        names.iter().map(|&n| n.into()).collect(),
    )
}

/// Each long name, as `cut` fits it in `n` characters, is cut in the
/// middle (keeping its start and end), and no two come out the same.
fn cut_in_the_middle(n: usize, cut: impl Fn(&Communities, usize) -> String) {
    let comm = long_names();
    let cuts: Vec<String> = (0..comm.k).map(|c| cut(&comm, c)).collect();
    for (c, got) in cuts.iter().enumerate() {
        assert_eq!(
            *got,
            crate::tui::style::middle(&comm.name(c), n),
            "{cuts:?}"
        );
    }
    let distinct: std::collections::HashSet<&String> = cuts.iter().collect();
    assert_eq!(distinct.len(), cuts.len(), "{cuts:?}");
}

/// The legend cuts a long name in the middle, so names sharing a long
/// prefix stay apart.
#[test]
fn legend_names_keep_their_start_and_end() {
    use super::draw::LEGEND_NAME;
    cut_in_the_middle(LEGEND_NAME, |comm, c| {
        let text: String = legend_text(comm, c, 1)
            .chars()
            .skip(1)
            .take(LEGEND_NAME)
            .collect();
        text.trim_end().to_string()
    });
}

/// The heatmap writes a long name down its column cut in the middle, so
/// columns of names sharing a prefix differ.
#[test]
fn heatmap_column_names_keep_their_start_and_end() {
    cut_in_the_middle(plots::NAME_ROWS, |comm, c| {
        plots::column_name(comm, c).into_iter().collect()
    });
}

#[test]
fn a_switches_the_grids_zoom_keys_to_every_batch_and_back() {
    use super::super::tests::lra::lra_run;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let args = super::super::tests::view_args(&prefix, &[]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let level = base.level(0, false).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(&base, level, &args, gfx, &session);
    let a = KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE);
    assert!(!app.grid.all);
    assert!(app.grid_key(a));
    assert!(app.grid.all && app.status.contains("every batch"));
    assert!(app.grid_key(a));
    assert!(!app.grid.all);
}

/// Stage 2 on screen: `--deviation` draws its positive gain, `d` steps the
/// layers and back to the groups, `n` the ranked genes' gains, `y` the
/// donor a gain is drawn in.
#[test]
fn d_n_and_y_step_stage_2_s_layers_genes_and_donors() {
    use super::super::deviation::DeviationLayer;
    use super::super::tests::lra::lra_run;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, _) = lra_run(dir.path());
    let stage2 = super::super::tests::deviation::write_stage2_on(dir.path(), "d_", 10, false);
    let args = super::super::tests::view_args(&prefix, &["--deviation", &stage2]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let level = base.level(0, false).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(&base, level, &args, gfx, &session);
    app.open_deviation(&stage2);
    let key = |c: KeyCode| KeyEvent::new(c, KeyModifiers::NONE);
    let pick = |app: &App| app.gene.as_ref().and_then(|g| g.deviation.clone());

    assert_eq!(pick(&app).unwrap().layer, DeviationLayer::PositiveGain);
    app.key(key(KeyCode::Char('d')), None);
    let p = pick(&app).unwrap();
    assert_eq!(p.layer, DeviationLayer::Gain);
    // the gene ranked first: G0, 1 in D0
    assert_eq!(p.gene.as_deref(), Some("G0"));
    assert!(app.status.contains("#1 of 2"), "{}", app.status);
    app.key(key(KeyCode::Char('n')), None);
    assert_eq!(pick(&app).unwrap().gene.as_deref(), Some("G1"));
    app.key(key(KeyCode::Char('y')), None);
    assert_eq!(pick(&app).unwrap().donor.as_deref(), Some("D0"));
    app.key(key(KeyCode::Char('y')), None);
    app.key(key(KeyCode::Char('y')), None);
    assert_eq!(
        pick(&app).unwrap().donor,
        None,
        "after the last, each pair's own"
    );
    // p redraws the gain at the other clip, still stage 2
    app.key(key(KeyCode::Char('p')), None);
    assert_eq!(pick(&app).unwrap().gene.as_deref(), Some("G1"));
    // D back past the first layer: the groups
    for _ in 0..3 {
        app.key(key(KeyCode::Char('D')), None);
    }
    assert!(app.gene.is_none(), "{:?}", pick(&app));
}

/// What is under the map is one key, `c`, through every chart and back to
/// none; each chart's setting has its own key, that chart's only: `+` and
/// `-` the dose groups by propensity, `S` the dose scale and `a` every link
/// community by dose.
#[test]
fn c_cycles_the_charts_under_the_map_and_their_settings_have_their_own_keys() {
    use super::lra::Below;
    // a pair selected and room under the map, so a chart is drawn there
    let fixture = ChartRun::new();
    let mut app = fixture.app();
    let key = |c: char| KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE);

    let mut seen = Vec::new();
    for _ in 0..5 {
        assert!(app.lra_key(key('c'), None).unwrap());
        seen.push(app.lra_below);
    }
    // the drawn charts first, the two fitted on demand last
    assert_eq!(
        seen,
        [
            Below::Curve,
            Below::Types,
            Below::Propensity,
            Below::Dose,
            Below::Nothing
        ]
    );
    // C steps back while a chart shows; with none it is the viewer's
    assert!(!app.lra_key(key('C'), None).unwrap());
    for _ in 0..4 {
        app.lra_key(key('c'), None).unwrap();
    }
    assert_eq!(app.lra_below, Below::Dose);
    app.lra_key(key('C'), None).unwrap();
    assert_eq!(app.lra_below, Below::Propensity);

    // by propensity: + and - (or _) step the dose groups within 2 to 6
    app.lra_key(key('-'), None).unwrap();
    assert_eq!(app.lra_propensity_groups, 2);
    for _ in 0..6 {
        app.lra_key(key('+'), None).unwrap();
    }
    assert_eq!(app.lra_propensity_groups, 6);
    app.lra_key(key('_'), None).unwrap();
    assert_eq!(app.lra_propensity_groups, 5);
    // the dose chart's keys are not this chart's
    let scale = app.lra_dose_scale;
    assert!(!app.lra_key(key('S'), None).unwrap());
    assert_eq!(app.lra_dose_scale, scale);

    // by dose: S steps the scale, a every link community
    app.lra_key(key('c'), None).unwrap();
    assert_eq!(app.lra_below, Below::Dose);
    app.lra_key(key('S'), None).unwrap();
    assert_ne!(app.lra_dose_scale, scale);
    assert!(app.lra_dose_communities.is_none());
    app.lra_key(key('a'), None).unwrap();
    // the run's link communities, read once now, or why there are none
    assert!(
        app.lra_dose_communities.is_some() || app.status.contains("link communities"),
        "{}",
        app.status
    );
    let groups = app.lra_propensity_groups;
    assert!(!app.lra_key(key('+'), None).unwrap());
    assert_eq!(app.lra_propensity_groups, groups);
}

/// `h` by dose toggles the unadjusted curve, shown at first, and `O` the
/// point with no dose, hidden at first (the dose axis then starts at the
/// smallest dose), with no refit. Neither is another chart's key, and the
/// chart saved says what was toggled.
#[test]
fn h_and_capital_o_by_dose_toggle_their_layer() {
    use super::super::dose_plot::DoseShow;
    use super::lra::Below;
    let layers = [
        ('h', true, "--dose-hide-unadjusted"),
        ('O', false, "--dose-show-zero"),
    ];
    for (c, at_first, flag) in layers {
        let shown = |s: &DoseShow| if c == 'h' { s.unadjusted } else { s.zero };
        let says = |on: bool| format!("{c} {}", if on { "hides" } else { "shows" });
        let fixture = ChartRun::new();
        let dir = &fixture.dir;
        let mut app = fixture.app();
        let k = KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE);
        assert_eq!(shown(&app.lra_dose_show), at_first, "{c}");

        app.lra_below = Below::Propensity;
        assert!(!app.lra_key(k, None).unwrap());
        assert_eq!(shown(&app.lra_dose_show), at_first, "{c}");

        app.lra_below = Below::Dose;
        assert!(app.lra_key(k, None).unwrap());
        assert_eq!(shown(&app.lra_dose_show), !at_first, "{c}");
        assert!(app.status.contains(&says(!at_first)), "{}", app.status);
        // off screen, the chart is not saved: the answer gives its command
        let height = app.bars.height;
        app.bars.height = 0;
        let said = app
            .export_lra_chart(&dir.path().join("fig").to_string_lossy())
            .unwrap();
        assert!(said.contains(flag), "{said}");
        app.bars.height = height;

        assert!(app.lra_key(k, None).unwrap());
        assert_eq!(shown(&app.lra_dose_show), at_first, "{c}");
        assert!(app.status.contains(&says(at_first)), "{}", app.status);
    }
}

/// `Y` by dose steps the response axis through linear, sqrt and log1p,
/// with no refit; the chart saved says which.
#[test]
fn capital_y_by_dose_steps_the_response_axis_scale() {
    use super::super::args::DoseYScale;
    use super::lra::Below;
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let mut app = fixture.app();
    let y = KeyEvent::new(KeyCode::Char('Y'), KeyModifiers::NONE);
    assert_eq!(app.lra_dose_show.y_scale, DoseYScale::Linear);

    app.lra_below = Below::Propensity;
    assert!(!app.lra_key(y, None).unwrap());
    assert_eq!(app.lra_dose_show.y_scale, DoseYScale::Linear);

    app.lra_below = Below::Dose;
    let mut seen = Vec::new();
    for _ in 0..3 {
        assert!(app.lra_key(y, None).unwrap());
        seen.push(app.lra_dose_show.y_scale);
    }
    assert_eq!(
        seen,
        [DoseYScale::Sqrt, DoseYScale::Log1p, DoseYScale::Linear]
    );
    app.lra_key(y, None).unwrap();
    assert!(app.status.contains("sqrt"), "{}", app.status);
    app.bars.height = 0;
    let said = app
        .export_lra_chart(&dir.path().join("fig").to_string_lossy())
        .unwrap();
    assert!(said.contains("--dose-y-scale=sqrt"), "{said}");
}

/// The app on the small lra run, the layer open and its first pair drawn.
fn app_on_a_pair<'a>(
    base: &'a Base,
    args: &'a ViewArgs,
    session: &'a legume_tui::Session,
    contacts: crate::lr_activity::input::Contacts,
) -> App<'a> {
    let level = base.level(0, false).unwrap();
    let gfx = (Gfx::Cells(Glyphs::HalfBlocks, None), (8., 16.));
    let mut app = App::new(base, level, args, gfx, session);
    app.map = Rect::new(0, 0, 80, 12);
    app.canvas = Rect::new(0, 0, 80, 64);
    // the room under the map, as the layout leaves it for a chart
    app.bars = Rect::new(0, 12, 80, 52);
    app.side = Rect::new(80, 0, WIDE_PANEL, 48);
    app.toggle_lra(None).unwrap();
    app.lra.as_mut().unwrap().receivers = Some(super::super::tests::lra::receivers(base, contacts));
    let down = KeyEvent::new(KeyCode::Down, KeyModifiers::NONE);
    app.lra_key(down, None).unwrap();
    app.draw_pending_pair(None);
    app
}

/// `C` steps the charts back only while one is under the map: with none,
/// it is the viewer's own key (the grouping, one back); in the heatmap,
/// the chart's keys are the heatmap's.
#[test]
fn the_charts_own_keys_are_theirs_only_while_a_chart_shows_on_the_map() {
    use super::lra::Below;
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = super::super::tests::lra::lra_run(dir.path());
    let args = super::super::tests::view_args(&prefix, &[]);
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    let session = legume_tui::Session::plain(&crate::tui::TOOL);
    let mut app = app_on_a_pair(&base, &args, &session, contacts);
    let key = |c: char| KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE);

    assert_eq!(app.lra_below, Below::Nothing);
    assert!(!app.lra_key(key('C'), None).unwrap(), "C is the viewer's");
    assert_eq!(app.lra_below, Below::Nothing);
    app.lra_key(key('c'), None).unwrap();
    assert!(app.lra_key(key('C'), None).unwrap(), "C steps back");
    assert_eq!(app.lra_below, Below::Nothing);

    // the heatmap's + and - are its own, even with a chart chosen
    app.lra_below = Below::Propensity;
    app.view = super::plots::View::Heatmap;
    let groups = app.lra_propensity_groups;
    assert!(!app.lra_key(key('+'), None).unwrap());
    assert_eq!(app.lra_propensity_groups, groups);
    assert!(!app.lra_key(key('C'), None).unwrap());
    app.view = super::plots::View::Map;
    assert!(app.lra_key(key('+'), None).unwrap());
}

/// A chart test's run, and what an app on it borrows.
struct ChartRun {
    dir: tempfile::TempDir,
    prefix: String,
    base: Base,
    args: ViewArgs,
    session: legume_tui::Session,
    /// Handed to the one app made on the run.
    contacts: std::cell::Cell<Option<crate::lr_activity::input::Contacts>>,
}

impl ChartRun {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let (prefix, contacts) = super::super::tests::lra::lra_run(dir.path());
        Self {
            base: Base::load(&prefix, "auto", Theme::Dark).unwrap(),
            args: super::super::tests::view_args(&prefix, &[]),
            session: legume_tui::Session::plain(&crate::tui::TOOL),
            contacts: std::cell::Cell::new(Some(contacts)),
            dir,
            prefix,
        }
    }

    /// The app on the run, its first pair selected (one per run).
    fn app(&self) -> App<'_> {
        let contacts = self.contacts.take().expect("one app per run");
        app_on_a_pair(&self.base, &self.args, &self.session, contacts)
    }
}

/// Poll the app's chart fits until `done` or two minutes.
fn poll_until(app: &mut App, mut done: impl FnMut(&App) -> bool) {
    let started = std::time::Instant::now();
    while !done(app) && started.elapsed() < std::time::Duration::from_secs(120) {
        app.poll_lra_charts();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// The chart under the map asked for at the app's fixed time, then drawn
/// again once it has stayed its moment: its fit starts.
fn ask_and_stay(app: &mut App, base: &Base) -> super::Frame {
    let now = *app
        .lra_fixed_now
        .get_or_insert_with(std::time::Instant::now);
    app.with_lra_chart(map_frame(base, app));
    app.lra_fixed_now = Some(now + super::chart_cache::FIT_AFTER);
    app.poll_lra_charts();
    assert!(app.need_map || app.lra_propensity_charts.busy() || app.lra_dose_panels.busy());
    app.with_lra_chart(map_frame(base, app))
}

/// The map as the app draws it now.
fn map_frame(base: &Base, app: &App) -> super::Frame {
    let vp = app.viewport();
    base.render(level_of(app), &app.drawn().1, app.drawn_gene(), &vp)
}

/// A chart fitted on demand never holds up the screen: asked for, the map
/// is drawn alone and the status says it is fitting; its answer, picked up
/// between frames, is drawn under the map, or its why said.
#[test]
fn a_chart_fits_off_the_screen_and_is_drawn_once_its_answer_comes() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let base = &fixture.base;
    let mut app = fixture.app();
    for chart in [Below::Propensity, Below::Dose] {
        app.lra_below = chart;
        let h = map_frame(base, &app).h;
        // asked for: it waits its moment, then fits; the screen is told
        // when the moment ends, though no key is pressed
        app.lra_fixed_now = Some(std::time::Instant::now());
        app.with_lra_chart(map_frame(base, &app));
        assert!(app.status.contains("once it stays shown"), "{}", app.status);
        app.need_map = false;
        app.lra_fixed_now = app.lra_fixed_now.map(|t| t + super::chart_cache::FIT_AFTER);
        app.poll_lra_charts();
        assert!(
            app.need_map,
            "{chart:?}: not drawn again when its moment ended"
        );
        let drawn = app.with_lra_chart(map_frame(base, &app));
        assert_eq!(drawn.h, h, "{chart:?}: the map alone while it fits");
        assert!(
            app.status.starts_with("fitting"),
            "{chart:?}: {}",
            app.status
        );
        // drawn again while it fits: a key's own status said meanwhile is
        // not written over by the same fitting one
        app.status = "sorted by p".into();
        assert_eq!(app.with_lra_chart(map_frame(base, &app)).h, h);
        assert_eq!(app.status, "sorted by p", "{chart:?}: said again");
        // the export says it is not saved yet
        let stem = dir.path().join(format!("{chart:?}"));
        let said = app.export_lra_chart(&stem.to_string_lossy()).unwrap();
        assert!(said.contains("not saved"), "{chart:?}: {said}");
        app.need_map = false;
        poll_until(&mut app, |app| app.need_map);
        assert!(app.need_map, "{chart:?}: no answer");
        app.status.clear();
        let drawn = app.with_lra_chart(map_frame(base, &app));
        // drawn under the map, or the chart's why said in its place
        let why = format!(
            "response by {}",
            if chart == Below::Dose {
                "dose"
            } else {
                "propensity"
            }
        );
        assert!(
            drawn.h > h || app.status.starts_with(&why),
            "{chart:?}: neither drawn nor why: {}",
            app.status
        );
        assert!(!app.status.contains("fitting"), "{chart:?}: {}", app.status);
    }
}

/// A fit that panics answers with what it said, kept: drawn again it is
/// not fitted again, and the export says the chart is not saved and why;
/// leaving the layer lets it fit again, and a fit in flight goes on.
#[test]
fn a_fit_that_panics_is_said_kept_and_not_fitted_again_until_the_layer_is_left() {
    use super::lra::Below;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let base = &fixture.base;
    let mut app = fixture.app();
    app.lra_below = Below::Propensity;
    let key = app.propensity_key().expect("a pair");
    let tries = Arc::new(AtomicUsize::new(0));
    let counted = tries.clone();
    app.lra_propensity_charts
        .start(vec![key.clone()], "the response by propensity", move || {
            counted.fetch_add(1, Ordering::SeqCst);
            panic!("no tissue")
        });
    app.need_map = false;
    poll_until(&mut app, |app| app.need_map);
    for _ in 0..3 {
        app.with_lra_chart(map_frame(base, &app));
        app.poll_lra_charts();
    }
    assert!(app.status.contains("no tissue"), "{}", app.status);
    assert!(
        !app.lra_propensity_charts.busy(),
        "fitted again by a redraw"
    );
    assert_eq!(tries.load(Ordering::SeqCst), 1);
    let stem = dir.path().join("stopped");
    let said = app.export_lra_chart(&stem.to_string_lossy()).unwrap();
    assert!(
        said.contains("not saved") && said.contains("no tissue"),
        "{said}"
    );
    // the layer left: the failure goes, and asked again it fits again
    app.forget_lra();
    assert_eq!(
        app.lra_propensity_charts
            .missing(std::slice::from_ref(&key)),
        vec![key]
    );
}

/// What a chart answers is said only while it is the chart under the map.
#[test]
fn an_answer_is_said_only_for_the_chart_under_the_map() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let base = &fixture.base;
    let mut app = fixture.app();
    app.lra_below = Below::Curve;
    let key = app.propensity_key().expect("a pair");
    app.lra_propensity_charts
        .start(vec![key], "the response by propensity", || {
            panic!("no tissue")
        });
    app.status = "sorted by p".into();
    poll_until(&mut app, |app| !app.lra_propensity_charts.busy());
    app.poll_lra_charts();
    app.with_lra_chart(map_frame(base, &app));
    assert_eq!(app.status, "sorted by p");
}

/// The cursor moved to another pair while a batch of panels fits: once it
/// answers the chart is drawn again, which starts the new pair's batch,
/// with no key; it is drawn when that answers.
#[test]
fn moving_on_while_a_batch_fits_fits_the_new_pair_next() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let base = &fixture.base;
    let mut app = fixture.app();
    app.lra_below = Below::Dose;
    ask_and_stay(&mut app, base);
    assert!(app.lra_dose_panels.busy(), "the first pair's batch");
    let first = app.lra.as_ref().unwrap().selected;
    let down = KeyEvent::new(KeyCode::Down, KeyModifiers::NONE);
    app.lra_key(down, None).unwrap();
    app.draw_pending_pair(None);
    assert_ne!(app.lra.as_ref().unwrap().selected, first, "another pair");
    // the new pair stays under the map while the first batch fits
    let now = app.lra_fixed_now.unwrap();
    app.with_lra_chart(map_frame(base, &app));
    assert!(app.status.contains("once it stays shown"), "{}", app.status);
    app.lra_fixed_now = Some(now + 2 * super::chart_cache::FIT_AFTER);
    app.with_lra_chart(map_frame(base, &app));
    assert!(
        app.status.contains("waits for the fit of"),
        "{}",
        app.status
    );
    // the first batch answers: the chart is drawn again, which starts the
    // new pair's batch
    app.need_map = false;
    poll_until(&mut app, |app| app.need_map);
    assert!(app.need_map, "the first batch answered");
    app.with_lra_chart(map_frame(base, &app));
    assert!(app.lra_dose_panels.busy(), "the new pair's batch started");
    app.need_map = false;
    poll_until(&mut app, |app| app.need_map);
    app.status.clear();
    let map = map_frame(base, &app);
    let h = map.h;
    let drawn = app.with_lra_chart(map);
    assert!(
        drawn.h > h || app.status.starts_with("response by dose"),
        "{}",
        app.status
    );
}

/// Charts passed through fit nothing; a chart that stays fits, one at a
/// time of either kind, the other saying whose fit it waits for.
#[test]
fn charts_passed_through_fit_nothing_and_one_chart_fits_at_a_time() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let base = &fixture.base;
    let mut app = fixture.app();
    let t0 = std::time::Instant::now();
    let at = |ms: u64| Some(t0 + std::time::Duration::from_millis(ms));
    // c through by propensity and by dose, each for less than its moment
    for (ms, chart) in [
        (0, Below::Propensity),
        (150, Below::Dose),
        (300, Below::Nothing),
    ] {
        app.lra_fixed_now = at(ms);
        app.lra_below = chart;
        app.with_lra_chart(map_frame(base, &app));
        app.poll_lra_charts();
    }
    app.lra_fixed_now = at(5_000);
    app.poll_lra_charts();
    assert!(
        !app.lra_propensity_charts.busy() && !app.lra_dose_panels.busy(),
        "a chart passed through started a fit"
    );
    // by propensity stays: it fits
    app.lra_below = Below::Propensity;
    ask_and_stay(&mut app, base);
    assert!(app.lra_propensity_charts.busy());
    // by dose stays while it fits: it waits, and says whose fit
    app.lra_below = Below::Dose;
    ask_and_stay(&mut app, base);
    assert!(!app.lra_dose_panels.busy(), "two charts fit at once");
    assert!(
        app.status
            .contains("waits for the fit of the response by propensity of"),
        "{}",
        app.status
    );
    // the propensity fit answers: drawn again, by dose starts
    app.need_map = false;
    poll_until(&mut app, |app| app.need_map);
    app.with_lra_chart(map_frame(base, &app));
    assert!(app.lra_dose_panels.busy(), "by dose did not start after");
}

/// Keep an answer for `key` in the propensity charts at once.
fn keep_propensity_answer(app: &mut App, key: &super::lra::PropensityKey) {
    app.lra_propensity_charts
        .start(vec![key.clone()], "the response by propensity", || {
            vec![Err("kept".into())]
        });
    poll_until(app, |app| !app.lra_propensity_charts.busy());
    app.poll_lra_charts();
    assert!(app
        .lra_propensity_charts
        .missing(std::slice::from_ref(key))
        .is_empty());
}

/// How many of the polls from `from_ms` to 5 s after `t0`, a quarter
/// second apart, asked for the map drawn again.
fn redraws_asked(app: &mut App, t0: std::time::Instant, from_ms: u64) -> usize {
    let mut asked = 0;
    for ms in (from_ms..5_000).step_by(250) {
        app.lra_fixed_now = Some(t0 + std::time::Duration::from_millis(ms));
        app.need_map = false;
        app.poll_lra_charts();
        asked += usize::from(app.need_map);
    }
    asked
}

/// A chart left within its moment, to nothing under the map or to a
/// chart kept, leaves no dwell behind that draws the map again and again.
#[test]
fn a_chart_left_within_its_moment_draws_the_map_again_at_most_once() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let base = &fixture.base;
    let mut app = fixture.app();
    let t0 = std::time::Instant::now();
    // by propensity asked, then c past by dose to nothing: the map with
    // nothing under it is drawn without the chart
    app.lra_fixed_now = Some(t0);
    app.lra_below = Below::Propensity;
    app.with_lra_chart(map_frame(base, &app));
    app.lra_below = Below::Nothing;
    assert!(
        redraws_asked(&mut app, t0, 300) <= 1,
        "the map is drawn again and again"
    );
    // a pair not yet fitted asked, then a pair kept drawn from what is kept
    let kept = app.propensity_key().expect("a pair");
    keep_propensity_answer(&mut app, &kept);
    let other = {
        let v = app.lra.as_ref().unwrap();
        v.rows()
            .iter()
            .map(|r| r.name())
            .find(|n| *n != kept.pair)
            .expect("a second pair")
    };
    app.lra.as_mut().unwrap().select(&other).unwrap();
    app.lra_below = Below::Propensity;
    app.lra_fixed_now = Some(t0);
    app.with_lra_chart(map_frame(base, &app));
    app.lra.as_mut().unwrap().select(&kept.pair).unwrap();
    app.lra_fixed_now = Some(t0 + std::time::Duration::from_millis(100));
    app.with_lra_chart(map_frame(base, &app));
    assert!(
        redraws_asked(&mut app, t0, 300) <= 1,
        "the map is drawn again and again"
    );
    assert!(!app.lra_propensity_charts.busy(), "a pair left was fitted");
}

/// With an error popup over the map, the chart under it is not drawn, so
/// it is not asked for: no fit starts and the map is not asked again and
/// again.
#[test]
fn a_chart_under_an_error_popup_is_not_asked_for() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let base = &fixture.base;
    let mut app = fixture.app();
    let t0 = std::time::Instant::now();
    app.lra_fixed_now = Some(t0);
    app.lra_below = Below::Propensity;
    app.with_lra_chart(map_frame(base, &app));
    app.error = Some("an error over the map".into());
    assert!(
        redraws_asked(&mut app, t0, 3000) <= 1,
        "the map is asked again and again under the popup"
    );
    assert!(
        !app.lra_propensity_charts.busy(),
        "a chart under the popup was fitted"
    );
}

/// Leaving the layer and coming back says the chart's status again, not
/// the layer's opening line over it.
#[test]
fn coming_back_to_the_layer_says_the_charts_status_again() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let base = &fixture.base;
    let mut app = fixture.app();
    app.lra_fixed_now = Some(std::time::Instant::now());
    app.lra_below = Below::Propensity;
    app.with_lra_chart(map_frame(base, &app));
    let said = app.status.clone();
    assert!(said.contains("response by propensity"), "{said}");
    let layer = KeyEvent::new(KeyCode::Char('I'), KeyModifiers::NONE);
    app.lra_key(layer, None).unwrap();
    app.toggle_lra(None).unwrap();
    app.with_lra_chart(map_frame(base, &app));
    assert_eq!(app.status, said, "the chart's status was not said again");
}

/// With no room under the map, a chart fitted on demand is never drawn,
/// so `s` says it is not on screen and how to see it, not to press s again.
#[test]
fn saving_a_chart_with_no_room_under_the_map_says_how_to_see_it() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let mut app = fixture.app();
    app.bars.height = 0;
    for (chart, plot) in [(Below::Propensity, "propensity"), (Below::Dose, "dose")] {
        app.lra_below = chart;
        let stem = dir.path().join(format!("fig-{plot}"));
        let said = app.export_lra_chart(&stem.to_string_lossy()).unwrap();
        assert!(said.contains("not on screen"), "{said}");
        assert!(said.contains("no room under the map"), "{said}");
        assert!(said.contains(&format!("--plot={plot}")), "{said}");
        assert!(!said.contains("s again"), "{said}");
    }
    // room enough, but an error over the map: that is why, not the room
    app.bars.height = 12;
    app.error = Some("a test error".into());
    let said = app
        .export_lra_chart(&dir.path().join("fig-err").to_string_lossy())
        .unwrap();
    assert!(said.contains("an error is over the map"), "{said}");
    assert!(!said.contains("taller"), "{said}");
}

/// A round on disk beside `manifest`, made from `source`, written `age`
/// seconds before now (newest is youngest).
fn write_round(
    dir: &std::path::Path,
    name: &str,
    source: &std::path::Path,
    age: u64,
) -> std::path::PathBuf {
    let path = dir.join(format!("{name}.lupin.json"));
    let body = serde_json::json!({"annotate": {"source": source.to_string_lossy()}});
    std::fs::write(&path, body.to_string()).unwrap();
    let when = std::time::SystemTime::now() - std::time::Duration::from_secs(age);
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(when)
        .unwrap();
    path
}

/// The charts kept go when the newest round on disk changes, looked at
/// at each poll while a fitted chart is under the map; the rounds the
/// viewer steps through are left as they were.
#[test]
fn the_charts_kept_go_when_the_newest_round_on_disk_changes() {
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let prefix = &fixture.prefix;
    let manifest = std::path::PathBuf::from(format!("{prefix}.pinto.json"));
    let r1 = write_round(dir.path(), "r1", &manifest, 100);
    let mut app = fixture.app();
    app.lra_below = super::lra::Below::Propensity;
    let key = app.propensity_key().expect("a pair");
    let missing = |app: &App<'_>| {
        app.lra_propensity_charts
            .missing(std::slice::from_ref(&key))
            .len()
    };
    // the first look notes r1 and lets nothing go
    keep_propensity_answer(&mut app, &key);
    assert_eq!(missing(&app), 0);
    let rounds = app.rounds.clone();
    // a relabel of r1 written: at the next look the newest changed, and
    // the charts kept go
    write_round(dir.path(), "r2", &r1, 10);
    app.poll_lra_charts();
    assert_eq!(missing(&app), 1, "a new newest round kept the charts");
    assert_eq!(app.rounds, rounds, "the rounds stepped through changed");
    // kept again, nothing new on disk: they stay
    keep_propensity_answer(&mut app, &key);
    app.poll_lra_charts();
    assert_eq!(missing(&app), 0, "an unchanged newest round let them go");
}

/// With no fitted chart under the map the disk is not looked at.
#[test]
fn the_newest_round_is_looked_at_only_under_a_fitted_chart() {
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let prefix = &fixture.prefix;
    let manifest = std::path::PathBuf::from(format!("{prefix}.pinto.json"));
    write_round(dir.path(), "r1", &manifest, 100);
    let mut app = fixture.app();
    app.lra_below = super::lra::Below::Curve;
    app.poll_lra_charts();
    assert!(app.lra_round_seen.is_none(), "looked at under the curve");
    app.lra_below = super::lra::Below::Dose;
    app.poll_lra_charts();
    assert!(
        app.lra_round_seen.is_some(),
        "not looked at under the dose chart"
    );
}

/// The run's link communities, read once for the run, outlast a refresh
/// of the charts (a new round, a reload), and so does `a`'s asking; with
/// none to draw, the chart's status claims no panels.
#[test]
fn the_link_communities_read_for_the_run_outlast_a_refresh() {
    let fixture = ChartRun::new();
    let mut app = fixture.app();
    app.lra_dose_communities_on = true;
    app.lra_dose_communities = Some(vec![7]);
    app.forget_lra_charts();
    assert!(app.lra_dose_communities_on, "the asking was let go");
    assert_eq!(
        app.lra_dose_communities,
        Some(vec![7]),
        "the list was let go"
    );
    app.lra_dose_communities = None;
    app.lra_below = super::lra::Below::Dose;
    assert!(
        !app.below_status().contains("in every link community"),
        "{}",
        app.below_status()
    );
}

/// `a` asks for the link communities already read without reading them
/// again: this run records none, so a read would turn `a` back off.
#[test]
fn a_uses_the_link_communities_already_read() {
    let fixture = ChartRun::new();
    let mut app = fixture.app();
    app.lra_below = super::lra::Below::Dose;
    app.lra_dose_communities = Some(vec![7]);
    let a = KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE);
    app.lra_key(a, None).unwrap();
    assert!(app.lra_dose_communities_on, "read again, and found none");
    assert_eq!(app.lra_dose_communities, Some(vec![7]));
}

/// Leaving the layer and coming back keeps what was kept, the fit running
/// and the link communities asked for: nothing they were fitted from
/// changed.
#[test]
fn leaving_the_layer_and_coming_back_keeps_the_charts_and_the_fit_running() {
    let fixture = ChartRun::new();
    let mut app = fixture.app();
    let kept = app.propensity_key().expect("a pair");
    keep_propensity_answer(&mut app, &kept);
    let running = super::lra::PropensityKey {
        groups: kept.groups + 1,
        ..kept.clone()
    };
    let (release, wait) = std::sync::mpsc::channel::<()>();
    app.lra_propensity_charts.start(
        vec![running.clone()],
        "the response by propensity",
        move || {
            wait.recv().ok();
            vec![Err("fitted".into())]
        },
    );
    app.lra_dose_communities = Some(vec![1, 2]);
    let layer = KeyEvent::new(KeyCode::Char('I'), KeyModifiers::NONE);
    app.lra_key(layer, None).unwrap();
    assert!(!app.lra_on);
    app.toggle_lra(None).unwrap();
    assert!(app.lra_on);
    assert!(
        app.lra_propensity_charts.busy(),
        "the fit running was dropped"
    );
    assert!(app
        .lra_propensity_charts
        .missing(&[kept.clone(), running.clone()])
        .is_empty());
    assert_eq!(app.lra_dose_communities, Some(vec![1, 2]));
    release.send(()).unwrap();
    poll_until(&mut app, |app| !app.lra_propensity_charts.busy());
    assert!(app
        .lra_propensity_charts
        .get(&running)
        .is_some_and(|a| a.as_ref().is_err_and(|e| e == "fitted")));
}

/// A chart asked for while a fit started before the tables changed still
/// runs says it waits for an earlier fit to end, not for that fit.
#[test]
fn a_chart_waiting_on_a_fit_from_before_a_reload_says_so() {
    use super::lra::Below;
    let fixture = ChartRun::new();
    let base = &fixture.base;
    let mut app = fixture.app();
    let key = app.propensity_key().expect("a pair");
    let (release, wait) = std::sync::mpsc::channel::<()>();
    app.lra_propensity_charts.start(
        vec![key],
        "the response by propensity of an old table",
        move || {
            wait.recv().ok();
            vec![Err("old".into())]
        },
    );
    app.forget_lra_charts();
    app.lra_below = Below::Propensity;
    ask_and_stay(&mut app, base);
    assert!(
        app.status.contains("waits for an earlier fit to end"),
        "{}",
        app.status
    );
    assert!(!app.status.contains("of an old table"), "{}", app.status);
    release.send(()).unwrap();
}

/// Two tables made with the same options draw at their own thresholds:
/// the response by propensity of one is never the other's.
#[test]
fn a_response_by_propensity_is_kept_by_the_table_it_was_drawn_from() {
    let fixture = ChartRun::new();
    let mut app = fixture.app();
    let first = app.propensity_key().expect("a pair");
    let v = app.lra.as_mut().unwrap();
    let at = v.at;
    v.tables[at].path = v.tables[at].path.with_extension("rerun.parquet");
    assert_ne!(app.propensity_key().expect("a pair"), first);
}

/// A response by dose draws link-community panels only for communities
/// the run records; an empty list, or none read, says why instead.
#[test]
fn only_recorded_link_communities_are_drawn() {
    use super::lra::communities_to_draw;
    assert_eq!(communities_to_draw(Ok(vec![2, 5])), Ok(vec![2, 5]));
    assert_eq!(
        communities_to_draw(Ok(vec![])),
        Err("the run records none".into())
    );
    let unread = communities_to_draw(Err(anyhow::anyhow!("no table")));
    assert_eq!(unread, Err("no table".into()));
}

/// `a` acts on what the chart shows: asked for earlier but none drawable
/// now (the run records none), one press tries again and says why there
/// are none, never a silent turn-off.
#[test]
fn a_acts_on_what_the_dose_chart_shows() {
    let fixture = ChartRun::new();
    let mut app = fixture.app();
    app.lra_below = super::lra::Below::Dose;
    // asked for before; this fixture's run records none, so none drawn
    app.lra_dose_communities_on = true;
    app.lra_dose_communities = None;
    let key = KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE);
    app.lra_key(key, None).unwrap();
    assert!(
        app.status.contains("no link communities to draw"),
        "one press said nothing of why: {}",
        app.status
    );
    assert!(!app.lra_dose_communities_on);
}

/// A chart kept is never saved, or brought back with `c`, as fitted on a
/// round older than the newest on disk, whenever that round was written.
#[test]
fn a_chart_is_saved_and_brought_back_only_as_fitted_on_the_newest_round() {
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let prefix = &fixture.prefix;
    let manifest = std::path::PathBuf::from(format!("{prefix}.pinto.json"));
    let r1 = write_round(dir.path(), "r1", &manifest, 100);
    let mut app = fixture.app();
    app.lra_below = super::lra::Below::Propensity;
    app.lra_fixed_now = Some(std::time::Instant::now());
    let key = app.propensity_key().expect("a pair");
    let missing = |app: &App<'_>| {
        app.lra_propensity_charts
            .missing(std::slice::from_ref(&key))
            .len()
    };
    keep_propensity_answer(&mut app, &key);
    // `s` at once after a new round, before any poll looks
    write_round(dir.path(), "r2", &r1, 10);
    let said = app
        .export_lra_chart(&dir.path().join("fig").to_string_lossy())
        .unwrap();
    assert_eq!(missing(&app), 1, "saved as fitted on the older round");
    assert!(said.contains("not saved"), "{said}");
    // brought back with `c` after another new round
    keep_propensity_answer(&mut app, &key);
    app.lra_below = super::lra::Below::Types;
    write_round(dir.path(), "r3", &r1, 1);
    let c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE);
    app.lra_key(c, None).unwrap();
    assert_eq!(app.lra_below, super::lra::Below::Propensity);
    // the chart under the map, drawn (or polled) again
    app.with_lra_chart(map_frame(&fixture.base, &app));
    assert_eq!(
        missing(&app),
        1,
        "brought back as fitted on the older round"
    );
}

/// A chart not on screen is not saved; the answer says why and gives the
/// command that draws it, with its pair and the settings on screen.
#[test]
fn a_chart_off_screen_says_the_command_that_draws_it() {
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let mut app = fixture.app();
    let pair = app.lra.as_ref().unwrap().selected_row().unwrap().name();
    app.bars.height = 0;
    app.lra_below = super::lra::Below::Propensity;
    app.lra_propensity_groups = 3;
    let said = app
        .export_lra_chart(&dir.path().join("fig").to_string_lossy())
        .unwrap();
    for want in [
        format!("--pair={pair}"),
        "--plot=propensity".into(),
        "--propensity-groups=3".into(),
    ] {
        assert!(said.contains(&want), "{want} missing: {said}");
    }
    app.lra_below = super::lra::Below::Dose;
    app.lra_dose_scale = super::super::args::DoseScaleShown::Log;
    let said = app
        .export_lra_chart(&dir.path().join("fig").to_string_lossy())
        .unwrap();
    assert!(said.contains("--dose-scale=log"), "{said}");
}

/// The rounds are read again only when the run's folder changed.
#[test]
fn the_rounds_are_read_only_when_their_files_changed() {
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let prefix = &fixture.prefix;
    let manifest = std::path::PathBuf::from(format!("{prefix}.pinto.json"));
    write_round(dir.path(), "r1", &manifest, 100);
    let mut app = fixture.app();
    app.check_newest_round();
    // a mark no read of the folder would leave: a later look with the
    // folder unchanged keeps it, so the rounds were not read
    let marked = Some(Some(std::path::PathBuf::from("not-a-round")));
    app.lra_round_seen = marked.clone();
    app.check_newest_round();
    assert_eq!(
        app.lra_round_seen, marked,
        "read with the round files unchanged"
    );
}

/// A round written within the folder's time resolution (the folder's time
/// then unchanged, as on a file system with whole-second times) is seen.
#[test]
fn a_new_round_is_seen_though_the_folders_time_is_unchanged() {
    let fixture = ChartRun::new();
    let dir = &fixture.dir;
    let manifest = std::path::PathBuf::from(format!("{}.pinto.json", fixture.prefix));
    let r1 = write_round(dir.path(), "r1", &manifest, 100);
    let mut app = fixture.app();
    app.check_newest_round();
    let folder_time = std::fs::metadata(dir.path()).unwrap().modified().unwrap();
    write_round(dir.path(), "r2", &r1, 1);
    std::fs::File::open(dir.path())
        .unwrap()
        .set_modified(folder_time)
        .unwrap();
    app.check_newest_round();
    let seen = app.lra_round_seen.clone().flatten().expect("a round seen");
    assert!(seen.ends_with("r2.lupin.json"), "{seen:?}");
}

/// The chart's keys are the chart's only while it is drawn: with no room
/// under the map, + and C are the viewer's.
#[test]
fn a_charts_keys_are_its_only_while_it_is_drawn() {
    let fixture = ChartRun::new();
    let mut app = fixture.app();
    app.lra_below = super::lra::Below::Propensity;
    let key = |c: char| KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE);
    app.bars.height = 0;
    assert!(
        !app.lra_key(key('+'), None).unwrap(),
        "+ taken with no chart drawn"
    );
    assert!(
        !app.lra_key(key('C'), None).unwrap(),
        "C taken with no chart drawn"
    );
    app.bars.height = 12;
    let groups = app.lra_propensity_groups;
    assert!(app.lra_key(key('+'), None).unwrap());
    assert_eq!(app.lra_propensity_groups, groups + 1);
}

/// The command a chart off screen says draws it names the view's own
/// cell types (and table), not only the pair and the plot.
#[test]
fn a_chart_off_screen_names_the_cell_types_it_is_drawn_with() {
    let fixture = ChartRun::new();
    let mut app = fixture.app();
    let types = fixture.dir.path().join("types.tsv");
    std::fs::write(&types, "cell\tcell_type\n").unwrap();
    let file = types.display().to_string();
    app.lra
        .as_mut()
        .unwrap()
        .set_cell_types(Some(file.clone()))
        .unwrap();
    app.bars.height = 0;
    app.lra_below = super::lra::Below::Propensity;
    let said = app
        .export_lra_chart(&fixture.dir.path().join("fig").to_string_lossy())
        .unwrap();
    assert!(said.contains(&format!("--lra-cell-types={file}")), "{said}");
}
