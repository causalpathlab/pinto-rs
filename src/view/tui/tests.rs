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
    use clap::Parser;
    #[derive(Parser)]
    struct Args {
        #[command(flatten)]
        view: ViewArgs,
    }
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let args = Args::parse_from(["view", prefix.as_str()]).view;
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
    let sender = super::super::lra::class_palette(Theme::Dark)[0];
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
    // band and the map alone; y says why it leaves the links; c: nothing
    app.lra_key(key(KeyCode::Char('c')), None).unwrap();
    assert!(!app.lra_chart_shows() && app.status.contains("no cell types"));
    let frame = base.render(level_of(&app), &app.drawn().1, app.drawn_gene(), &vp);
    assert_eq!(app.with_lra_chart(frame).h, h);
    app.lra_key(key(KeyCode::Char('y')), None).unwrap();
    assert!(app.status.contains("no cell types"), "{}", app.status);
    assert!(app.lra.as_ref().unwrap().look.focus.is_none());
    app.lra_key(key(KeyCode::Char('c')), None).unwrap();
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
    let still = app.still_pair(false).expect("drawn together");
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
    let still = app.still_pair(false).expect("a pair is drawn");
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
    use clap::Parser;
    #[derive(Parser)]
    struct Args {
        #[command(flatten)]
        view: ViewArgs,
    }
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let args = Args::parse_from(["view", prefix.as_str()]).view;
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
