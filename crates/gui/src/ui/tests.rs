use std::sync::{Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant, SystemTime};

use nsh_core::prelude::*;
use nsh_core::{Checked, MountItem, ViewKind};
use nsh_engine::{Clock, EngineConfig, Environment, Idiom, Os, Root};
use nsh_testing::{Headless, LayoutNode, windowed_root};

use super::Ui;
use crate::settings::{GameMode, Language, Settings};

static LOCALE_LOCK: Mutex<()> = Mutex::new(());

fn lock_locale() -> MutexGuard<'static, ()> {
    LOCALE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[component]
fn TestApp() -> impl IntoElement {
    let settings = Settings {
        game_mode: GameMode::Human,
        language: Language::English,
        hash_size: 16,
        ai_level: 4,
        timed: false,
        hint_level: 1,
        hints: false,
        analysis_level: 4,
        analysis_open: false,
        ..Settings::default()
    };
    let ui = Ui::with_settings(settings, None, |_| Ok(()));
    view()
        .relative()
        .size_full()
        .flex_col()
        .child(ui.render())
        .child(when(
            move || ui.read(|app| app.session.is_ready() && app.session.activity().is_none()),
            || {
                view()
                    .absolute()
                    .bottom_0()
                    .right_0()
                    .size(px(1.))
                    .pointer_events(PointerEvents::None)
                    .test_id("test-engine-idle")
            },
        ))
}

fn headless_config() -> EngineConfig {
    headless_config_with_motion(windowed_root::<TestApp>(), true)
}

fn headless_config_with_motion(root: Root, reduce_motion: bool) -> EngineConfig {
    EngineConfig {
        viewport: size(px(1100.), px(920.)),
        clock: Clock::manual(SystemTime::UNIX_EPOCH),
        environment: Environment {
            os: Os::Windows,
            idiom: Idiom::Desktop,
            reduce_motion,
            ..Environment::default()
        },
        ..EngineConfig::new(root)
    }
}

fn wait_for_engine(app: &mut Headless, selector: &str, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        app.run_for(Duration::from_millis(40))?;
        if app.screen().matches(selector)? {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return app.wait_for_within(selector, Duration::ZERO);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn headless_play_setup_solver_and_history_preserve_user_flows() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
    app.hover("role:button[Settings]")?;
    app.wait_for("text:Settings")?;
    app.hover("role:button[New Game]")?;
    app.wait_for_gone("text:Settings", Duration::from_secs(2))?;
    assert_eq!(app.screen().count("label:Board >> role:cell")?, 64);
    assert_eq!(
        app.screen()
            .count("label:/^[A-H][1-8] Empty Legal move$/")?,
        4
    );

    app.press("role:button[New Game]")?;
    app.press("role:tab[vs Human]")?;
    assert!(app.screen().selected("role:tab[vs Human]")?);
    app.press("role:button[Start Game]")?;
    app.wait_for_gone("role:button[Start Game]", Duration::from_secs(2))?;
    wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(5))?;
    app.press("id:board-cell-19")?;
    app.wait_for("label:/^D3 Black/")?;
    app.wait_for("label:/^D4 Black/")?;
    assert_eq!(app.screen().count("label:/^[A-H][1-8] Black/")?, 4);
    assert_eq!(app.screen().count("label:/^[A-H][1-8] White/")?, 1);
    app.press("role:button[Copy transcript through this move]")?;
    assert_eq!(app.screen().clipboard(), Some("d3"));

    app.press("role:button[Previous move]")?;
    app.wait_for("label:D3 Empty Legal move")?;
    app.press("role:button[Next move]")?;
    app.wait_for("label:/^D3 Black/")?;
    app.press("role:button[Previous move]")?;
    app.press("id:board-cell-44")?;
    app.wait_for("label:/^E6 Black/")?;
    assert!(!app.screen().enabled("role:button[Next move]")?);
    app.press("role:button[Copy transcript through this move]")?;
    assert_eq!(app.screen().clipboard(), Some("e6"));

    app.press("role:button[New Game]")?;
    app.press("role:button[Board Setup]")?;
    app.press("role:tab[Transcript]")?;
    app.type_text("label:Transcript", "z9")?;
    app.wait_for("text:Invalid move notation found")?;
    assert!(!app.screen().enabled("role:button[Start Game]")?);
    app.clear("label:Transcript")?;
    app.type_text("label:Transcript", "D3C3")?;
    app.wait_for_gone("text:Invalid move notation found", Duration::from_secs(2))?;
    assert!(app.screen().enabled("role:button[Start Game]")?);
    app.press("role:button[Cancel]")?;
    app.wait_for("label:/^E6 Black/")?;
    app.press("role:button[Copy transcript through this move]")?;
    assert_eq!(app.screen().clipboard(), Some("e6"));

    app.press("role:button[New Game]")?;
    app.press("role:button[Board Setup]")?;
    app.press("role:tab[Transcript]")?;
    app.type_text("label:Transcript", "D3C3")?;
    app.press("role:button[Start Game]")?;
    app.wait_for_gone("role:button[Start Game]", Duration::from_secs(2))?;
    wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(5))?;
    app.wait_for("label:/^D3 Black/")?;
    app.wait_for("label:/^C3 White/")?;
    assert!(
        !app.screen()
            .enabled("role:button[Copy transcript through this move]")?
    );
    app.press("id:board-cell-26")?;
    app.wait_for("label:/^C4 Black/")?;
    app.press("role:button[Copy transcript through this move]")?;
    assert_eq!(app.screen().clipboard(), Some("c4"));

    app.press("role:button[Solver]")?;
    app.press("role:tab[Board String]")?;
    let position = format!("-OXOOOOO{}", "O".repeat(56));
    app.type_text("label:Board String", &position)?;
    app.press("role:radio[Black]")?;
    app.press("role:radio[100%]")?;
    app.press("role:radio[Best move only]")?;
    app.press("role:button[Start Solver]")?;
    wait_for_engine(&mut app, "label:/^[aA]1 -58/", Duration::from_secs(10))?;
    app.hover("label:/^[aA]1 -58/")?;
    app.wait_for("id:board-cell-0 >> text:1")?;
    app.press("id:board-cell-0")?;
    app.wait_for("label:/^A1 Black/")?;
    assert!(!app.screen().matches("id:solver-pv-move")?);
    app.press("role:button[Undo]")?;
    app.wait_for("label:A1 Empty Legal move")?;
    app.press("role:button[Exit Solver]")?;
    app.wait_for("label:/^D3 Black/")?;
    app.wait_for("label:/^C4 Black/")?;
    app.press("role:button[Copy transcript through this move]")?;
    assert_eq!(app.screen().clipboard(), Some("c4"));

    app.press("role:button[New Game]")?;
    app.press_key("escape")?;
    app.wait_for_gone("role:button[Start Game]", Duration::from_secs(2))?;
    app.press_key("enter")?;
    app.wait_for("role:button[Start Game]")?;
    app.press("role:button[Cancel]")?;
    app.press("role:button[Settings]")?;
    app.press("text:Language")?;
    app.press("text:日本語")?;
    app.wait_for("role:button[新規ゲーム]")?;
    app.wait_for("text:ヒント")?;
    app.wait_for("role:button[AI分析]")?;
    app.press_key("enter")?;
    app.wait_for("text:言語")?;
    app.press("text:言語")?;
    app.press("text:English")?;
    app.wait_for("text:Hint")?;
    app.wait_for("role:button[AI Analysis]")?;
    app.set_viewport(size(px(480.), px(620.)))?;
    app.wait_for("role:button[New Game]")?;
    app.press("role:button[New Game]")?;
    app.wait_for("role:button[Start Game]")?;
    app.press("role:button[Cancel]")?;
    app.wait_for("label:/^C4 Black/")?;
    Ok(())
}

#[test]
fn headless_solver_hover_previews_candidates_without_playing_them() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|e| e.to_string())?;
    wait_for_engine(&mut app, "role:button[Solver]", Duration::from_secs(60))?;
    app.press("role:button[Solver]")?;
    app.press("role:tab[Board String]")?;
    // Either move forces White to pass, so both numbered discs should be black.
    app.type_text(
        "label:Board String",
        &format!("XO-{}XO-XXXXX", "X".repeat(53)),
    )?;
    app.press("role:radio[All moves (MultiPV)]")?;
    app.press("role:button[Start Solver]")?;
    wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(10))?;
    let c1 = "label:/^c1 /";
    let c8 = "label:/^c8 /";
    app.hover(c1)?;
    app.wait_for("id:board-cell-2 >> text:1")?;
    app.wait_for("id:board-cell-58 >> text:2")?;
    for index in [2, 58] {
        let marker = format!("id:board-cell-{index} >> id:solver-pv-move");
        assert_eq!(
            app.screen().view_style(&marker)?.unwrap().background_color,
            Some(super::BACKGROUND << 8 | 0xff)
        );
        assert!(!app.screen().layout(&marker)?.unwrap().clipped);
    }
    assert!(!app.screen().enabled("role:button[Undo]")?);
    app.hover(c8)?;
    app.wait_for("id:board-cell-58 >> text:1")?;
    app.wait_for("id:board-cell-2 >> text:2")?;
    app.hover("text:CANDIDATES")?;
    assert!(!app.screen().matches("id:solver-pv-move")?);
    app.wait_for("id:board-cell-2 >> text:+64")?;
    app.wait_for("label:C1 Empty Legal move")?;
    app.hover(c1)?;
    app.press(c1)?;
    app.wait_for("label:C1 Black")?;
    app.wait_for("label:C8 Empty Legal move")?;
    assert!(!app.screen().matches("id:solver-pv-move")?);
    Ok(())
}

#[test]
fn headless_history_pairs_moves_by_color_and_keeps_passes_selectable() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
    app.wait_for("text:History")?;
    app.wait_for("text:0 moves")?;
    app.wait_for("text:To move")?;
    let footer = app.screen().layout("role:button[Previous move]")?.unwrap();
    app.press("id:board-cell-19")?;
    app.wait_for("text:1 move")?;
    app.press("id:board-cell-18")?;
    app.wait_for("text:2 moves")?;
    let black = app
        .screen()
        .layout("role:button[1. Black d3]")?
        .unwrap()
        .bounds;
    let white = app
        .screen()
        .layout("role:button[2. White c3]")?
        .unwrap()
        .bounds;
    assert_eq!(black.origin.y, white.origin.y);
    assert!(black.origin.x < white.origin.x);
    assert_eq!(
        app.screen().layout("role:button[Previous move]")?,
        Some(footer)
    );
    app.press("role:button[1. Black d3]")?;
    app.wait_for("text:1 / 2")?;
    assert!(app.screen().selected("role:button[1. Black d3]")?);
    app.press("role:button[2. White c3]")?;
    app.wait_for("label:/^C3 White/")?;

    app.press("role:button[New Game]")?;
    app.press("role:button[Board Setup]")?;
    app.press("role:tab[Board String]")?;
    app.type_text(
        "label:Board String",
        &format!("OX{}OX------", "-".repeat(54)),
    )?;
    app.press("role:radio[White]")?;
    app.press("role:button[Start Game]")?;
    app.wait_for_gone("role:button[Start Game]", Duration::from_secs(2))?;
    wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(5))?;
    app.wait_for("label:C1 Empty Legal move")?;
    app.press("id:board-cell-2")?;
    app.wait_for("role:button[2. Black Pass]")?;
    app.wait_for("text:1 move")?;
    let first = app
        .screen()
        .layout("role:button[1. White c1]")?
        .unwrap()
        .bounds;
    let pass = app
        .screen()
        .layout("role:button[2. Black Pass]")?
        .unwrap()
        .bounds;
    assert_eq!(first.origin.x, white.origin.x);
    assert_eq!(pass.origin.x, black.origin.x);
    assert!(pass.origin.y > first.origin.y);
    app.press("id:board-cell-58")?;
    app.wait_for("text:2 moves")?;
    app.press("role:button[2. Black Pass]")?;
    assert!(app.screen().selected("role:button[2. Black Pass]")?);
    app.press("role:button[Copy transcript through this move]")?;
    assert_eq!(app.screen().clipboard(), Some("c1"));
    app.set_viewport(size(px(856.), px(960.)))?;
    app.wait_for("role:button[2. Black Pass]")?;
    let selected = app.screen().layout("role:button[2. Black Pass]")?.unwrap();
    let next = app.screen().layout("role:button[Next move]")?.unwrap();
    assert!(!selected.clipped && !next.clipped);
    assert!(next.bounds.origin.y + next.bounds.size.height <= selected.bounds.origin.y);
    Ok(())
}

#[test]
fn headless_splitters_show_grips_only_on_hover_or_drag() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|e| e.to_string())?;
    wait_for_engine(
        &mut app,
        "role:button[AI Analysis]",
        Duration::from_secs(60),
    )?;
    app.press("role:button[AI Analysis]")?;
    for (splitter, grip, by) in [
        (
            "id:right-splitter",
            "id:right-grip",
            point(px(-30.), px(0.)),
        ),
        (
            "id:bottom-splitter",
            "id:bottom-grip",
            point(px(0.), px(-30.)),
        ),
    ] {
        let before = app.screen().layout(splitter)?.unwrap().bounds;
        let idle = app.screen().view_style(splitter)?.unwrap().background_color;
        assert!(!app.screen().matches(grip)?);
        let handle = format!("{splitter} >> id:resize-handle");
        app.hover(&handle)?;
        assert!(app.screen().matches(grip)?);
        app.hover("id:board-cell-27")?;
        assert!(!app.screen().matches(grip)?);
        app.drag_and_hold(&handle, by, Default::default())?;
        assert!(app.screen().matches(grip)?);
        assert_ne!(
            app.screen().layout(splitter)?.unwrap().bounds.origin,
            before.origin
        );
        assert_eq!(
            app.screen().view_style(splitter)?.unwrap().background_color,
            Some(super::ACCENT << 8 | 0xff)
        );
        app.drop_held()?;
        assert_eq!(
            app.screen().view_style(splitter)?.unwrap().background_color,
            idle
        );
        assert!(!app.screen().matches(grip)?);
    }
    Ok(())
}

#[test]
fn headless_analysis_stays_as_chosen_across_moves_and_new_games() -> Result<(), String> {
    #[component]
    fn RememberedAnalysisApp() -> impl IntoElement {
        let settings = Settings {
            game_mode: GameMode::Human,
            language: Language::English,
            hash_size: 16,
            analysis_open: true,
            ..Settings::default()
        };
        Ui::with_settings(settings, None, |_| Ok(())).render()
    }

    let _locale = lock_locale();
    let mut app = Headless::start(headless_config_with_motion(
        windowed_root::<RememberedAnalysisApp>(),
        true,
    ))
    .map_err(|e| e.to_string())?;
    wait_for_engine(
        &mut app,
        "role:button[AI Analysis]",
        Duration::from_secs(60),
    )?;
    let tab = "role:tab[Evaluation]";
    assert!(app.screen().matches(tab)?);
    let initial = app.screen().layout("id:board-grid")?.unwrap().bounds.size;
    app.press("id:board-cell-19")?;
    assert!(app.screen().matches(tab)?);
    assert_eq!(
        app.screen().layout("id:board-grid")?.unwrap().bounds.size,
        initial
    );
    app.press("role:button[First position]")?;
    assert!(app.screen().matches(tab)?);
    app.press("role:button[New Game]")?;
    app.press("role:button[Start Game]")?;
    app.wait_for_gone("role:button[Start Game]", Duration::from_secs(2))?;
    assert!(app.screen().matches(tab)?);
    app.set_viewport(size(px(480.), px(620.)))?;
    assert!(app.screen().matches(tab)?);
    app.press("role:button[AI Analysis]")?;
    assert!(!app.screen().matches(tab)?);
    app.set_viewport(size(px(1100.), px(920.)))?;
    assert!(!app.screen().matches(tab)?);
    app.press("id:board-cell-19")?;
    assert!(!app.screen().matches(tab)?);
    app.press("role:button[New Game]")?;
    app.press("role:button[Start Game]")?;
    app.wait_for_gone("role:button[Start Game]", Duration::from_secs(2))?;
    assert!(!app.screen().matches(tab)?);
    Ok(())
}

#[test]
fn headless_compact_layout_keeps_board_navigation_and_analysis_visible() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
    app.set_viewport(size(px(480.), px(620.)))?;
    app.press("id:board-cell-19")?;
    app.press("id:board-cell-18")?;
    let bounds = |app: &Headless, selector: &str| {
        let node = app.screen().layout(selector).unwrap().unwrap();
        assert!(!node.clipped, "{selector} is clipped");
        node.bounds
    };
    let board = bounds(&app, "id:board-grid");
    let previous = bounds(&app, "role:button[Previous move]");
    let first = bounds(&app, "role:button[1. Black d3]");
    assert!(board.size.width.0 >= 304.);
    assert!(previous.origin.y >= board.origin.y + board.size.height);
    assert!(first.origin.y >= previous.origin.y + previous.size.height);
    for (width, height) in [(480., 620.), (640., 620.), (800., 740.), (960., 720.)] {
        app.set_viewport(size(px(width), px(height)))?;
        let board = bounds(&app, "id:board-grid");
        let history = bounds(&app, "role:button[2. White c3]");
        if width >= 640. {
            assert!(history.origin.x >= board.origin.x + board.size.width);
            assert!(board.size.width.0 >= 380.);
        }
        app.press("role:button[AI Analysis]")?;
        let chart = bounds(&app, "role:tab[Evaluation]");
        let analyze = bounds(&app, "role:button[Analyze]");
        assert!(analyze.origin.x + analyze.size.width <= px(width));
        assert!(chart.origin.y + chart.size.height < px(height - 40.));
        bounds(&app, "id:board-grid");
        app.press("role:tab[Evaluation]")?;
        app.press("role:button[Previous move]")?;
        app.wait_for("text:1 / 2")?;
        app.press("role:button[Next move]")?;
        app.press("role:button[AI Analysis]")?;
        bounds(&app, "role:button[2. White c3]");
    }
    app.set_viewport(size(px(480.), px(620.)))?;
    for cell in [26, 34, 41, 42] {
        app.press(&format!("id:board-cell-{cell}"))?;
    }
    app.wait_for("text:6 moves")?;
    app.press("role:button[AI Analysis]")?;
    app.press("role:button[Previous move]")?;
    app.press("role:button[AI Analysis]")?;
    app.run_for(Duration::from_millis(40))?;
    bounds(&app, "role:button[5. Black b6]");
    Ok(())
}

#[test]
fn headless_primary_actions_share_colors_and_corners() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    let new_game = "role:button[New Game]";
    let start = "role:button[Start Game]";
    wait_for_engine(&mut app, new_game, Duration::from_secs(60))?;
    let appearance = |app: &Headless, selector: &str| -> Result<_, String> {
        let screen = app.screen();
        let id = screen.id(selector)?;
        let corners = screen
            .layout_nodes()
            .into_iter()
            .find(|n| n.id == id)
            .unwrap()
            .corners;
        Ok((
            screen.view_style(selector)?.unwrap().background_color,
            corners,
        ))
    };
    let normal = appearance(&app, new_game)?;
    app.hover(new_game)?;
    let hovered = appearance(&app, new_game)?;
    assert_ne!(normal.0, hovered.0);
    app.press(new_game)?;
    app.wait_for(start)?;
    assert_eq!(appearance(&app, start)?, normal);
    app.hover(start)?;
    assert_eq!(appearance(&app, start)?, hovered);
    app.press("role:button[Cancel]")?;
    app.press("id:board-cell-19")?;
    app.hover("id:board-cell-27")?;
    assert_ne!(appearance(&app, new_game)?.0, normal.0);
    Ok(())
}

#[test]
fn headless_new_game_vs_ai_tab_preserves_white_selection() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
    app.press("role:button[New Game]")?;
    app.press("role:tab[vs AI]")?;
    app.press("role:radio[White]")?;
    let white_selected = |app: &Headless| -> Result<bool, String> {
        Ok(app
            .screen()
            .accessibility_state("role:radio[White]")?
            .checked
            == Some(Checked::True))
    };
    assert!(white_selected(&app)?);
    app.press("role:tab[vs AI]")?;
    assert!(white_selected(&app)?);
    // Focus the other tab without activating it, then move back with the arrow key.
    app.press_key("tab")?;
    app.press_key("left")?;
    assert!(white_selected(&app)?);
    app.press("role:tab[vs Human]")?;
    app.wait_for("text:Take turns on this device. Black moves first.")?;
    assert!(!app.screen().matches("role:radio[White]")?);
    app.press("role:tab[vs AI]")?;
    assert!(white_selected(&app)?);
    Ok(())
}

#[test]
fn headless_new_game_shows_turn_order_and_ai_settings_at_minimum_size() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|e| e.to_string())?;
    app.set_viewport(size(px(480.), px(620.)))?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
    app.press("role:button[New Game]")?;
    app.press("role:tab[vs AI]")?;
    for selector in [
        "role:radio[Black] >> text:Moves first",
        "role:radio[White] >> text:Moves second",
        "text:Lv.4",
        "text:1 · Easy",
        "text:30 · Hard",
        "role:button[Board Setup]",
        "role:button[Start Game]",
    ] {
        let node = app.screen().layout(selector)?.ok_or(selector)?;
        assert!(!node.clipped, "{selector}");
    }
    app.press("role:tab[Timed]")?;
    app.wait_for("text:1m")?;
    app.press_key("tab")?;
    app.press_key("tab")?;
    app.press_key("right")?;
    app.wait_for("text:1m 30s")?;
    app.press("role:tab[AI Level]")?;
    app.wait_for("text:Lv.4")?;
    app.press("role:tab[Timed]")?;
    app.wait_for("text:1m 30s")?;
    Ok(())
}

#[test]
fn headless_analysis_guides_review_and_navigates_opening_moves() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|e| e.to_string())?;
    wait_for_engine(
        &mut app,
        "role:button[AI Analysis]",
        Duration::from_secs(60),
    )?;
    app.press("role:button[AI Analysis]")?;
    app.wait_for("text:Play a move to begin analysis.")?;
    app.press("id:board-cell-19")?;
    app.press("id:board-cell-18")?;
    app.press("role:tab[Evaluation]")?;
    app.wait_for("text:Select Analyze to evaluate the moves in this game.")?;
    app.press("role:button[Analyze]")?;
    wait_for_engine(&mut app, "id:evaluation-chart", Duration::from_secs(10))?;
    wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(10))?;
    app.wait_for("text:Black’s perspective")?;
    app.press("role:tab[Thinking Log]")?;
    app.wait_for("text:Open Evaluation to review the analyzed moves.")?;
    app.press("role:tab[Evaluation]")?;
    app.press_at("id:evaluation-chart", point(px(52.), px(40.)))?;
    app.wait_for("text:1 / 2")?;
    let width = app
        .screen()
        .layout("id:evaluation-chart")?
        .unwrap()
        .bounds
        .size
        .width;
    app.press_at(
        "id:evaluation-chart",
        point(px(52.) + (width - px(70.)) / 9., px(40.)),
    )?;
    app.wait_for("text:2 moves")?;
    Ok(())
}

#[test]
fn headless_review_links_mistakes_to_chart_and_skips_forced_passes() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|e| e.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
    app.press("role:button[New Game]")?;
    app.press("role:button[Board Setup]")?;
    app.press("role:tab[Board String]")?;
    app.type_text(
        "label:Board String",
        "OOXOOOOOOOOOOOOOO--OOO-OOOOOXOOOO-XOOOXOXXOOOOOOOOOXOOOOOOO-XOOX",
    )?;
    app.press("role:button[Start Game]")?;
    wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(5))?;
    // g3 loses 16 discs. White's b5 loses 6 and forces Black to pass.
    for cell in [22, 59, 18, 33, 17] {
        app.press(&format!("id:board-cell-{cell}"))?;
    }
    app.run_for(Duration::from_secs(6))?;
    let prev = "role:button[Previous mistake]";
    let next = "role:button[Next mistake]";
    let first = "role:button[1. Black g3]";
    let fourth = "role:button[4. White b5]";
    let last = "role:button[6. White b3]";
    assert!(!app.screen().matches(prev)?);
    app.press("role:button[AI Analysis]")?;
    app.press("role:button[Analyze]")?;
    wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(10))?;
    app.wait_for("id:mistake-0")?;
    for (selector, tint) in [("id:mistake-0", super::RED), ("id:mistake-3", super::GOLD)] {
        assert_eq!(
            app.screen().view_style(selector)?.unwrap().background_color,
            Some(tint << 8 | 0xff)
        );
    }
    assert!(!app.screen().matches("id:mistake-4")?);
    assert!(
        app.screen()
            .matches("role:button[4. White b5] >> text:-38.0")?
    );
    assert!(!app.screen().enabled(next)?);
    app.press(prev)?;
    app.wait_for("text:4 / 5")?;
    assert!(
        app.screen()
            .matches("role:button[4. White b5] >> id:history-selection")?
    );
    app.press(prev)?;
    assert!(app.screen().selected(first)?);
    assert!(!app.screen().enabled(prev)?);
    app.hover(fourth)?;
    app.wait_for("text:Best: b3")?;
    app.wait_for("text:Loss: 6.0")?;
    app.wait_for("text:#4   -38.0")?;
    assert!(app.screen().selected(first)?);
    let before = app.screen().view_style(last)?.unwrap().background_color;
    app.hover("id:evaluation-chart")?;
    app.wait_for("text:#5")?;
    assert_ne!(
        app.screen().view_style(last)?.unwrap().background_color,
        before
    );
    assert!(app.screen().selected(first)?);
    app.hover("text:History")?;
    assert_eq!(
        app.screen().view_style(last)?.unwrap().background_color,
        before
    );
    app.press(next)?;
    app.wait_for("text:4 / 5")?;
    assert!(!app.screen().enabled(next)?);
    app.press("role:button[AI Analysis]")?;
    app.hover(first)?;
    app.wait_for("text:Best: d8")?;
    app.wait_for("text:Loss: 16.0")?;
    app.hover("text:History")?;
    app.wait_for_gone("text:Loss: 16.0", Duration::from_secs(1))?;
    for width in [1100., 1024., 640., 480.] {
        app.set_viewport(size(px(width), px(620.)))?;
        app.press("role:button[AI Analysis]")?;
        for selector in [prev, next, "role:button[Previous move]"] {
            let node = app.screen().layout(selector)?.unwrap();
            assert!(!node.clipped, "{selector} clipped at width {width}");
        }
        app.press(prev)?;
        app.run_for(Duration::from_millis(40))?;
        if width >= 640. {
            assert!(!app.screen().layout(first)?.unwrap().clipped);
        }
        app.press("role:button[AI Analysis]")?;
        app.press(next)?;
        app.run_for(Duration::from_millis(40))?;
        assert!(!app.screen().layout(fourth)?.unwrap().clipped);
    }
    app.press("role:button[Previous move]")?;
    app.press("id:board-cell-17")?;
    assert!(!app.screen().matches(prev)?);
    assert!(!app.screen().matches("id:mistake-0")?);
    Ok(())
}

fn game_with_search_log() -> Result<Headless, String> {
    let mut app = Headless::start(headless_config()).map_err(|e| e.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
    app.press("role:button[New Game]")?;
    app.press("role:tab[vs AI]")?;
    app.press("role:radio[Black]")?;
    app.press("role:button[Start Game]")?;
    app.wait_for_gone("role:button[Start Game]", Duration::from_secs(2))?;
    wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(5))?;
    app.press("id:board-cell-19")?;
    wait_for_engine(&mut app, "text:2 moves", Duration::from_secs(10))?;
    app.press("role:button[AI Analysis]")?;
    app.wait_for("text:Best move")?;
    Ok(app)
}

#[test]
fn headless_history_and_chart_share_the_ai_search_perspective() -> Result<(), String> {
    let _locale = lock_locale();
    // A1 and H8 in either order leave White ahead 56 to 8.
    let board = format!("-OXXXXXX{}OOOOOOX-", "O".repeat(48));
    for (human, ai, cell, first, second, score) in [
        ("Black", "White", 0, "Black a1", "White h8", "+48"),
        ("White", "Black", 63, "White h8", "Black a1", "-48"),
    ] {
        let mut app = Headless::start(headless_config()).map_err(|e| e.to_string())?;
        wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
        app.press("role:button[New Game]")?;
        app.press("role:tab[vs AI]")?;
        app.press(&format!("role:radio[{human}]"))?;
        app.press("role:button[Board Setup]")?;
        app.press("role:tab[Board String]")?;
        app.type_text("label:Board String", &board)?;
        app.press(&format!("role:radio[{human}]"))?;
        app.press("role:button[Start Game]")?;
        wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(5))?;
        app.press(&format!("id:board-cell-{cell}"))?;
        wait_for_engine(&mut app, "text:2 moves", Duration::from_secs(10))?;
        app.run_for(Duration::from_secs(6))?;
        assert!(
            app.screen()
                .matches(&format!("role:button[AI Analysis] >> text:{score}"))?
        );
        let reply = format!("role:button[2. {second}] >> text:{score}.0");
        assert!(app.screen().matches(&reply)?, "{reply}");
        app.press("role:button[AI Analysis]")?;
        app.press("role:tab[Evaluation]")?;
        app.wait_for(&format!("text:AI view ({ai})"))?;
        app.wait_for(&format!("text:#2   {score}.0"))?;
        app.press("role:button[Analyze]")?;
        wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(10))?;
        assert!(app.screen().matches(&reply)?);
        let opening = format!("role:button[1. {first}]");
        assert!(
            app.screen()
                .matches(&format!("{opening} >> text:{score}.0"))?
        );
        app.hover(&opening)?;
        app.wait_for(&format!("text:#1   {score}.0"))?;
    }
    Ok(())
}

#[test]
fn headless_removing_a_hovered_pv_cell_ends_its_preview() -> Result<(), String> {
    #[component]
    fn ChangingLine() -> impl IntoElement {
        use reversi_core::search::result::PvStep::Move;
        use reversi_core::square::Square::{C3, D3};

        let ui = Ui::with_settings(Settings::default(), None, |_| Ok(()));
        let line = computed(|| {
            if super::current_viewport().width.0 > 800. {
                vec![Move(D3), Move(C3)]
            } else {
                vec![Move(D3)]
            }
        });
        view()
            .size_full()
            .flex_col()
            .child(text(move || {
                if ui.read(|app| app.analysis_view.pv_hover.is_some()) {
                    "Preview"
                } else {
                    "Live"
                }
            }))
            .child(
                view()
                    .h(px(28.))
                    .flex_row()
                    .child(super::analysis::pv_cells(ui, 0, line)),
            )
    }

    let _locale = lock_locale();
    let mut app = Headless::start(headless_config_with_motion(
        windowed_root::<ChangingLine>(),
        true,
    ))
    .map_err(|e| e.to_string())?;
    app.wait_for("id:pv-0-1")?;
    app.hover("id:pv-0-1")?;
    app.wait_for("text:Preview")?;
    app.set_viewport(size(px(700.), px(600.)))?;
    app.wait_for_gone("id:pv-0-1", Duration::from_secs(1))?;
    assert!(app.screen().matches("text:Live")?);
    app.set_viewport(size(px(1100.), px(920.)))?;
    app.wait_for("id:pv-0-1")?;
    assert!(app.screen().matches("text:Live")?);
    Ok(())
}

#[test]
fn headless_pv_hover_replays_from_the_search_root_and_restores_history() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = game_with_search_log()?;
    let discs = "label:/^[A-H][1-8] (Black|White)/";
    app.wait_for("text:AI")?;
    app.wait_for("text:Lv.4")?;
    app.hover("id:pv-0-1")?;
    app.wait_for("id:pv-preview")?;
    assert_eq!(app.screen().count(discs)?, 7);
    assert!(app.screen().matches("text:2 moves")?);
    app.hover("id:pv-0-0")?;
    assert_eq!(app.screen().count(discs)?, 6);
    app.hover("text:Best move")?;
    assert!(!app.screen().matches("id:pv-preview")?);
    assert_eq!(app.screen().count(discs)?, 6);
    app.press("role:button[First position]")?;
    app.hover("id:pv-0-1")?;
    assert_eq!(app.screen().count(discs)?, 7);
    app.hover("text:Best move")?;
    assert_eq!(app.screen().count(discs)?, 4);
    Ok(())
}

#[test]
fn headless_analysis_bar_names_the_searched_move_only_while_browsing() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = game_with_search_log()?;
    assert!(!app.screen().matches("text:Last AI search")?);
    assert_eq!(app.screen().count("text:Best move")?, 1);
    app.press("role:button[First position]")?;
    app.wait_for("text:Move 2 search")?;
    app.press("role:button[AI Analysis]")?;
    app.wait_for("text:Move 2 search")?;
    app.set_viewport(size(px(480.), px(620.)))?;
    assert!(
        !app.screen()
            .layout("text:AI view (White)")?
            .unwrap()
            .clipped
    );
    assert!(!app.screen().layout("text:/^Depth [0-9]/")?.unwrap().clipped);
    app.press("role:button[Settings]")?;
    app.press("text:Language")?;
    app.press("text:日本語")?;
    app.wait_for("text:第2手の探索")?;
    assert!(!app.screen().layout("text:AI視点（白）")?.unwrap().clipped);
    app.press("role:button[最新局面へ戻る]")?;
    app.wait_for("role:button[AI分析] >> text:/^[a-h][1-8]$/")?;
    assert!(!app.screen().matches("text:最善手")?);
    assert!(!app.screen().matches("text:第2手の探索")?);
    assert!(!app.screen().matches("text:直近のAI探索")?);
    let depth = app.screen().layout("text:/^深さ [0-9]/")?.unwrap();
    assert!(!depth.clipped);
    Ok(())
}

#[test]
fn headless_search_summary_stays_visible_in_compact_windows() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = game_with_search_log()?;
    app.set_viewport(size(px(480.), px(620.)))?;
    for selector in [
        "text:Best move",
        "text:NPS",
        "text:PV Line",
        "id:latest-iteration",
    ] {
        assert!(
            !app.screen().layout(selector)?.unwrap().clipped,
            "{selector}"
        );
    }
    let rows = app.screen().layout("id:search-iterations")?.unwrap().bounds;
    let latest = app.screen().layout("id:latest-iteration")?.unwrap().bounds;
    assert!(rows.size.height >= latest.size.height * 2.);
    app.hover("id:pv-0-1")?;
    assert!(!app.screen().layout("id:pv-preview")?.unwrap().clipped);
    app.press("role:tab[Evaluation]")?;
    assert!(!app.screen().matches("id:pv-preview")?);
    Ok(())
}

#[test]
fn headless_analysis_expanded_state_and_about_tabs_work() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    wait_for_engine(
        &mut app,
        "role:button[AI Analysis]",
        Duration::from_secs(60),
    )?;
    assert_eq!(
        app.screen()
            .accessibility_state("role:button[AI Analysis]")?
            .expanded,
        Some(false)
    );
    app.press("role:button[AI Analysis]")?;
    app.wait_for("role:tab[Evaluation]")?;
    assert_eq!(
        app.screen()
            .accessibility_state("role:button[AI Analysis]")?
            .expanded,
        Some(true)
    );
    app.press("role:tab[Evaluation]")?;
    app.press("role:button[AI Analysis]")?;
    app.wait_for_gone("role:tab[Evaluation]", Duration::from_secs(2))?;
    assert_eq!(
        app.screen()
            .accessibility_state("role:button[AI Analysis]")?
            .expanded,
        Some(false)
    );

    app.press("role:button[Settings]")?;
    app.wait_for("text:About")?;
    app.press("text:About")?;
    app.wait_for("role:tab[Third-Party]")?;
    app.press("role:tab[Third-Party]")?;
    assert!(app.screen().selected("role:tab[Third-Party]")?);
    app.press_key("escape")?;
    app.wait_for_gone("role:tab[Third-Party]", Duration::from_secs(2))?;
    Ok(())
}

#[test]
fn headless_hover_previews_legal_moves_without_playing_them() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
    app.hover("id:board-cell-19")?;
    app.wait_for("id:board-cell-19 >> id:move-preview")?;
    app.wait_for("id:board-cell-27 >> id:flip-preview")?;
    assert_eq!(app.screen().count("id:flip-preview")?, 1);
    assert!(app.screen().matches("label:D3 Empty Legal move")?);
    assert!(app.screen().matches("text:0 moves")?);
    app.hover("id:board-cell-27")?;
    assert!(!app.screen().matches("id:move-preview")?);
    assert!(!app.screen().matches("id:flip-preview")?);
    app.hover("id:board-cell-19")?;
    app.press("id:board-cell-19")?;
    app.wait_for("label:/^D4 Black/")?;
    assert!(!app.screen().matches("id:move-preview")?);
    assert!(!app.screen().matches("id:flip-preview")?);
    app.press("role:switch[Hint]")?;
    let score = "id:board-cell-18 >> text:/^[+-]?[0-9]+$/";
    wait_for_engine(&mut app, score, Duration::from_secs(5))?;
    app.hover("id:board-cell-18")?;
    app.wait_for("id:board-cell-18 >> id:move-preview")?;
    app.wait_for("id:board-cell-27 >> id:flip-preview")?;
    assert!(app.screen().matches(score)?);
    Ok(())
}

#[test]
fn headless_thinking_glow_stays_concentric_with_the_marker() -> Result<(), String> {
    #[component]
    fn ThinkingCell() -> impl IntoElement {
        let side = computed(|| super::current_viewport().width.0 / 9.5);
        let active = computed(|| true);
        let pulse = super::board::thinking_pulse(active);
        view().size_full().child(
            view()
                .test_id("cell")
                .absolute()
                .left(move || px(3.75 * side.get()))
                .top(move || px(2.75 * side.get()))
                .size(move || px(side.get()))
                .items_center()
                .justify_center()
                .child(super::board::thinking_candidate(side, pulse, active)),
        )
    }
    for ratio in [1., 2.] {
        let mut config = headless_config_with_motion(windowed_root::<ThinkingCell>(), false);
        config.environment.pixel_ratio = ratio;
        let mut app = Headless::start(config).map_err(|e| e.to_string())?;
        for width in [304., 400., 523., 600., 784.] {
            app.set_viewport(size(px(width), px(800.)))?;
            app.run_for(Duration::from_millis(400))?;
            let screen = app.screen();
            let cell = screen.layout("id:cell")?.unwrap().bounds;
            let marker = screen.id("id:thinking")?;
            let layers: Vec<_> = screen
                .layout_nodes()
                .into_iter()
                .filter(|n| n.parent == marker)
                .map(|n| n.bounds)
                .collect();
            assert_eq!(layers.len(), 2);
            assert_eq!(layers[0].center(), layers[1].center());
            for layer in layers {
                assert_eq!(layer.size.width, layer.size.height);
                assert!((layer.center().x - cell.center().x).0.abs() <= 0.5 / ratio);
                assert!((layer.center().y - cell.center().y).0.abs() <= 0.5 / ratio);
            }
        }
    }
    Ok(())
}

#[test]
fn headless_thinking_candidates_crossfade_and_can_be_reselected() -> Result<(), String> {
    #[component]
    fn Candidates() -> impl IntoElement {
        let target = signal(0);
        let side = computed(|| 60.);
        let pulse = super::board::thinking_pulse(computed(|| true));
        view().flex_row().children([0, 1].map(move |index| {
            view()
                .test_id(&format!("target-{index}"))
                .size(px(60.))
                .on_press(move || target.set(index))
                .child(super::board::thinking_candidate(
                    side,
                    pulse,
                    computed(move || target.get() == index),
                ))
        }))
    }
    for reduced in [false, true] {
        let mut app = Headless::start(headless_config_with_motion(
            windowed_root::<Candidates>(),
            reduced,
        ))
        .map_err(|e| e.to_string())?;
        app.pause_clock()?;
        app.run_for(Duration::from_millis(160))?;
        let first = "id:target-0 >> id:thinking";
        let second = "id:target-1 >> id:thinking";
        assert!(app.screen().matches(first)?);
        app.press("id:target-1")?;
        app.run_for(Duration::from_millis(140))?;
        assert_eq!(app.screen().matches(first)?, !reduced);
        assert!(app.screen().matches(second)?);
        app.press("id:target-0")?;
        app.run_for(Duration::from_millis(200))?;
        assert!(app.screen().matches(first)?);
        assert_eq!(app.screen().matches(second)?, !reduced);
        app.run_for(Duration::from_millis(100))?;
        assert!(app.screen().matches(first)?);
        assert!(!app.screen().matches(second)?);
    }
    Ok(())
}

#[test]
fn headless_only_ai_placements_collapse_the_glow() -> Result<(), String> {
    let _locale = lock_locale();
    for reduced in [false, true] {
        let mut app = Headless::start(headless_config_with_motion(
            windowed_root::<TestApp>(),
            reduced,
        ))
        .map_err(|e| e.to_string())?;
        wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
        app.press("role:button[New Game]")?;
        app.press("role:tab[vs AI]")?;
        app.press("role:radio[Black]")?;
        app.press("role:button[Start Game]")?;
        wait_for_engine(&mut app, "id:test-engine-idle", Duration::from_secs(5))?;
        app.pause_clock()?;
        app.press("id:board-cell-19")?;
        assert!(!app.screen().matches("id:ai-landing")?);
        wait_for_engine(&mut app, "text:2 moves", Duration::from_secs(10))?;
        assert_eq!(
            app.screen()
                .matches("label:/^[A-H][1-8] White/ >> id:ai-landing")?,
            !reduced
        );
        app.run_for(Duration::from_millis(180))?;
        assert!(!app.screen().matches("id:ai-landing")?);
        assert_eq!(app.screen().count("label:/^[A-H][1-8] (Black|White)/")?, 6);
    }
    Ok(())
}

fn disc_image(app: &Headless, cell_selector: &str) -> Result<LayoutNode, String> {
    let cell_id = app.screen().id(cell_selector)?;
    let nodes = app.screen().layout_nodes();
    let disc = nodes
        .iter()
        .find(|node| node.parent == cell_id)
        .ok_or_else(|| format!("missing disc in `{cell_selector}`"))?;
    nodes
        .iter()
        .find(|node| node.parent == disc.id && node.kind == ViewKind::Image)
        .cloned()
        .ok_or_else(|| format!("missing disc image in `{cell_selector}`"))
}

#[test]
fn headless_black_and_white_discs_share_the_same_surface_layers() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|e| e.to_string())?;
    wait_for_engine(&mut app, "id:board-grid", Duration::from_secs(60))?;
    let white = disc_image(&app, "id:board-cell-27")?;
    let black = disc_image(&app, "id:board-cell-28")?;
    let nodes = app.screen().layout_nodes();
    let surface = |disc: &LayoutNode| {
        nodes
            .iter()
            .filter(|node| node.parent == disc.parent)
            .map(|node| (node.kind, node.bounds.size))
            .collect::<Vec<_>>()
    };
    assert_eq!(surface(&black), surface(&white));
    Ok(())
}

#[test]
fn headless_player_cards_use_board_discs_at_both_sizes() -> Result<(), String> {
    #[component]
    fn NarrowSidebar() -> impl IntoElement {
        let settings = Settings {
            right_panel_size: 18.,
            hash_size: 16,
            ..Settings::default()
        };
        Ui::with_settings(settings, None, |_| Ok(())).render()
    }
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config_with_motion(
        windowed_root::<NarrowSidebar>(),
        true,
    ))
    .map_err(|e| e.to_string())?;
    let (images, updates) = mpsc::channel();
    app.observe(move |_, batch| {
        for item in &batch.items {
            if let MountItem::Image { id, source, .. } = item {
                images.send((*id, source.clone())).unwrap();
            }
        }
    });
    wait_for_engine(&mut app, "id:board-grid", Duration::from_secs(60))?;
    let mut sources = std::collections::HashMap::new();
    for (width, side) in [(1400., 40.), (1100., 22.)] {
        app.set_viewport(size(px(width), px(920.)))?;
        sources.extend(updates.try_iter());
        let nodes = app.screen().layout_nodes();
        let bytes = |id| {
            sources
                .get(&id)
                .and_then(|s| s.as_ref()?.data.as_ref())
                .map(|d| d.bytes())
        };
        for cell in ["id:board-cell-27", "id:board-cell-28"] {
            let disc = disc_image(&app, cell)?;
            let source = bytes(disc.id).unwrap();
            assert!(
                nodes.iter().any(|node| {
                    node.kind == ViewKind::Image
                        && node.bounds.size == size(px(side), px(side))
                        && bytes(node.id) == Some(source)
                }),
                "missing {side}pt player disc matching {cell}"
            );
        }
    }
    Ok(())
}

#[component]
fn FlipModalTestApp() -> impl IntoElement {
    let settings = Settings {
        game_mode: GameMode::Human,
        language: Language::English,
        hash_size: 16,
        ..Settings::default()
    };
    let ui = Ui::with_settings(settings, None, |_| Ok(()));
    let modal_cycled = signal(false);
    let played = computed(move || ui.read(|app| app.session.game().history.len() == 1));
    effect(move || {
        if played.get() {
            set_timeout(Duration::from_millis(120), move || {
                ui.action(super::Action::NewGame);
                set_timeout(Duration::from_millis(80), move || {
                    ui.action(super::Action::Close);
                    modal_cycled.set(true);
                });
            });
        }
    });
    view()
        .relative()
        .size_full()
        .flex_col()
        .child(ui.render())
        .child(when(
            move || modal_cycled.get(),
            || {
                view()
                    .absolute()
                    .bottom_0()
                    .right_0()
                    .size(px(1.))
                    .pointer_events(PointerEvents::None)
                    .test_id("test-modal-cycled")
            },
        ))
}

#[test]
fn headless_disc_color_survives_opening_and_cancelling_modal() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config_with_motion(
        windowed_root::<FlipModalTestApp>(),
        false,
    ))
    .map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;

    let (images, updates) = mpsc::channel();
    app.observe(move |_, batch| {
        for item in &batch.items {
            if let MountItem::Image { id, source, .. } = item {
                images.send((*id, source.clone())).unwrap();
            }
        }
    });
    app.press("id:board-cell-19")?;
    app.wait_for("label:/^D4 Black/")?;
    app.wait_for("id:test-modal-cycled")?;
    app.run_for(Duration::from_millis(450))?;
    let d4 = disc_image(&app, "id:board-cell-27")?;
    let finished = d4.bounds.size;
    let last_image = updates.try_iter().filter(|(id, _)| *id == d4.id).last();
    assert!(
        last_image
            .and_then(|(_, source)| source?.data)
            .is_some_and(|data| data.bytes() == include_bytes!("../../assets/board/disc-black.png")),
        "D4 did not show the black disc after modal open/cancel"
    );
    assert!(
        (finished.height.0 - finished.width.0).abs() < 0.01,
        "expected a circular D4 disc after modal open/cancel, got {finished:?}"
    );
    Ok(())
}

#[component]
fn UnmountableBoardApp() -> impl IntoElement {
    let mounted = signal(true);
    let settings = Settings {
        game_mode: GameMode::Human,
        language: Language::English,
        hash_size: 16,
        ..Settings::default()
    };
    let ui = Ui::with_settings(settings, None, |_| Ok(()));
    view()
        .size_full()
        .flex_col()
        .child(
            nsh_base::button()
                .accessibility_label(Some(SharedString::from("Unmount Board")))
                .on_press(move || mounted.set(false))
                .child(text("Unmount Board")),
        )
        .child(when(
            move || mounted.get(),
            move || super::board::render_board(ui, computed(|| 400_f32)),
        ))
}

#[test]
fn headless_unmounting_board_does_not_panic() -> Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "NEURAL_REVERSI_BOARD_UNMOUNT_TEST_CHILD";
    // An empty libtest filter match also exits with 0.
    const UNMOUNTED: i32 = 42;
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "ui::tests::headless_unmounting_board_does_not_panic",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        assert_eq!(
            output.status.code(),
            Some(UNMOUNTED),
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }

    // NSH catches cleanup panics on its engine thread.
    std::panic::set_hook(Box::new(|info| {
        eprintln!("{info}");
        std::process::exit(1);
    }));
    let mut app = Headless::start(headless_config_with_motion(
        windowed_root::<UnmountableBoardApp>(),
        false,
    ))?;
    app.wait_for("id:board-grid")?;
    app.press("role:button[Unmount Board]")?;
    app.wait_for_gone("id:board-grid", Duration::from_secs(2))?;
    app.run_for(Duration::from_millis(50))?;
    drop(app);
    std::process::exit(UNMOUNTED);
}

#[test]
fn headless_hint_level_slider_allows_vertical_navigation() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[Settings]", Duration::from_secs(60))?;

    app.press("role:button[Settings]")?;
    app.wait_for("text:Hint Level")?;
    app.run_for(Duration::from_millis(20))?;

    app.press_key("right")?;
    app.wait_for("text:Lv.1")?;
    app.run_for(Duration::from_millis(20))?;
    app.press_key("right")?;
    app.wait_for("text:Lv.2")?;

    app.press_key("down")?;
    app.wait_for_gone("text:Lv.2", Duration::from_secs(2))?;
    app.press_key("right")?;
    app.wait_for("text:64 MB")?;

    app.press_key("left")?;
    app.wait_for_gone("text:64 MB", Duration::from_secs(2))?;
    app.press_key("up")?;
    app.press_key("right")?;
    app.wait_for("text:Lv.2")?;
    app.run_for(Duration::from_millis(20))?;

    app.press_key("up")?;
    app.wait_for_gone("text:Lv.2", Duration::from_secs(2))?;
    app.press_key("enter")?;
    app.wait_for("role:tab[License]")?;
    Ok(())
}

#[test]
fn headless_setup_tab_order_preserves_visual_order_after_switching_tabs() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config()).map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;

    app.press("role:button[New Game]")?;
    app.press("role:button[Board Setup]")?;
    app.wait_for("role:tab[Transcript]")?;

    // Unmount and remount `setup-clear` / `setup-initial` after footer buttons exist.
    app.press("role:tab[Transcript]")?;
    app.press("role:tab[Manual]")?;
    app.wait_for("role:button[Clear]")?;

    // From `setup-tab-manual`: Transcript -> Board -> Grid -> Black -> White -> Clear.
    for _ in 0..6 {
        app.press_key("tab")?;
    }
    app.press_key("enter")?;

    // Clear stays in the dialog and removes all four initial stones.
    app.wait_for("role:button[Start Game]")?;
    app.wait_for("label:D4 Empty")?;
    app.wait_for("label:E4 Empty")?;
    Ok(())
}

#[component]
fn SettingsLoadErrorApp() -> impl IntoElement {
    let settings = Settings {
        game_mode: GameMode::Human,
        language: Language::English,
        hash_size: 16,
        ..Settings::default()
    };
    let ui = Ui::with_settings(settings, Some("corrupt settings file".into()), |_| Ok(()));
    view().relative().size_full().flex_col().child(ui.render())
}

#[test]
fn headless_error_notification_survives_opening_and_closing_settings() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config_with_motion(
        windowed_root::<SettingsLoadErrorApp>(),
        true,
    ))
    .map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[Settings]", Duration::from_secs(60))?;
    app.wait_for("text:corrupt settings file")?;

    app.press("role:button[Settings]")?;
    app.wait_for("text:Language")?;
    app.press_key("escape")?;
    app.wait_for_gone("text:Language", Duration::from_secs(2))?;
    assert!(app.screen().matches("text:corrupt settings file")?);

    app.press("role:button[Close]")?;
    app.wait_for_gone("text:corrupt settings file", Duration::from_secs(2))?;
    Ok(())
}

#[component]
fn RapidFlipTestApp() -> impl IntoElement {
    let settings = Settings {
        game_mode: GameMode::Human,
        language: Language::English,
        hash_size: 16,
        ..Settings::default()
    };
    let ui = Ui::with_settings(settings, None, |_| Ok(()));
    let second_played = signal(false);
    let first_played = computed(move || ui.read(|app| app.session.game().history.len() == 1));
    effect(move || {
        if first_played.get() {
            set_timeout(Duration::from_millis(120), move || {
                ui.action(super::Action::Cell(reversi_core::square::Square::C3));
                second_played.set(true);
            });
        }
    });
    view()
        .relative()
        .size_full()
        .flex_col()
        .child(ui.render())
        .child(when(
            move || second_played.get(),
            || {
                view()
                    .absolute()
                    .bottom_0()
                    .right_0()
                    .size(px(1.))
                    .pointer_events(PointerEvents::None)
                    .test_id("test-second-played")
            },
        ))
}

#[test]
fn headless_rapid_second_move_cancels_previous_flip_animation() -> Result<(), String> {
    let _locale = lock_locale();
    let mut app = Headless::start(headless_config_with_motion(
        windowed_root::<RapidFlipTestApp>(),
        false,
    ))
    .map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;

    let (images, updates) = mpsc::channel();
    app.observe(move |_, batch| {
        for item in &batch.items {
            if let MountItem::Image { id, source, .. } = item {
                images.send((*id, source.clone())).unwrap();
            }
        }
    });

    // Move 1 (Black D3) flips D4 White -> Black; 120ms later Move 2 (White C3)
    // flips D4 Black -> White while Move 1's 400ms flip is still in flight.
    app.press("id:board-cell-19")?;
    app.wait_for("id:test-second-played")?;
    app.run_for(Duration::from_millis(450))?;

    let d4 = disc_image(&app, "id:board-cell-27")?;
    let colors: Vec<&str> = updates
        .try_iter()
        .filter(|(id, _)| *id == d4.id)
        .filter_map(|(_, source)| {
            let data = source?.data?;
            if data.bytes() == include_bytes!("../../assets/board/disc-black.png") {
                Some("black")
            } else if data.bytes() == include_bytes!("../../assets/board/disc-white.png") {
                Some("white")
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        colors.last().copied(),
        Some("white"),
        "D4 did not finish flipping to White: {colors:?}"
    );
    // Once Move 2 flips D4 from Black to White, a stale Move 1 task must never
    // oscillate it back to Black.
    let first_black = colors
        .iter()
        .position(|&c| c == "black")
        .ok_or_else(|| format!("expected D4 to show Black at start of Move 2: {colors:?}"))?;
    let flipped_to_white = colors[first_black..]
        .iter()
        .position(|&c| c == "white")
        .ok_or_else(|| format!("expected D4 to flip to White during Move 2: {colors:?}"))?;
    assert!(
        colors[first_black + flipped_to_white..]
            .iter()
            .all(|&c| c == "white"),
        "stale first-move animation oscillated D4 back to Black: {colors:?}"
    );
    assert!(
        (d4.bounds.size.height.0 - d4.bounds.size.width.0).abs() < 0.01,
        "expected D4 flip to settle circular, got {:?}",
        d4.bounds.size
    );
    Ok(())
}

#[test]
fn headless_flip_takes_400ms_unless_motion_is_reduced() -> Result<(), String> {
    let _locale = lock_locale();
    for reduced in [false, true] {
        let mut app = Headless::start(headless_config_with_motion(
            windowed_root::<TestApp>(),
            reduced,
        ))
        .map_err(|error| error.to_string())?;
        wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;
        let d4 = disc_image(&app, "id:board-cell-27")?;
        let e4 = disc_image(&app, "id:board-cell-28")?;
        let (frames, updates) = mpsc::channel();
        let (images, colors) = mpsc::channel();
        let (shadows, glow) = mpsc::channel();
        app.observe(move |_, batch| {
            for item in &batch.items {
                match item {
                    MountItem::ViewStyle { id, style } if *id == d4.parent || *id == e4.parent => {
                        frames
                            .send((*id, !style.transform.ops().is_empty()))
                            .unwrap();
                    }
                    MountItem::Image { id, source, .. } if *id == d4.id => {
                        images.send(source.clone()).unwrap();
                    }
                    MountItem::ViewStyle { id, style } => {
                        let shadow = style
                            .effects
                            .as_ref()
                            .is_some_and(|e| !e.box_shadows.is_empty());
                        shadows.send((*id, shadow)).unwrap();
                    }
                    _ => {}
                }
            }
        });
        app.pause_clock()?;
        let mut changes = Vec::new();
        app.press("id:board-cell-19")?;
        let ring = app.screen().id("id:last-move-ring")?;
        if !reduced {
            app.run_for(Duration::from_millis(380))?;
            changes.extend(updates.try_iter());
            assert_eq!(
                changes.iter().rfind(|(id, _)| *id == d4.parent),
                Some(&(d4.parent, true))
            );
            app.run_for(Duration::from_millis(40))?;
        }
        let image = colors.try_iter().last().flatten().and_then(|s| s.data);
        assert!(image.is_some_and(
            |data| data.bytes() == include_bytes!("../../assets/board/disc-black.png")
        ));
        changes.extend(updates.try_iter());
        let ring_shadows: Vec<_> = glow.try_iter().filter(|(id, _)| *id == ring).collect();
        assert_eq!(ring_shadows.contains(&(ring, true)), !reduced);
        assert_eq!(ring_shadows.last(), Some(&(ring, false)));
        assert!(!changes.contains(&(e4.parent, true)));
        if reduced {
            assert!(!changes.contains(&(d4.parent, true)));
        } else {
            assert_eq!(
                changes.iter().rfind(|(id, _)| *id == d4.parent),
                Some(&(d4.parent, false))
            );
        }
    }
    Ok(())
}

#[test]
fn clipboard_write_failure_does_not_mark_copied_and_shows_error() -> Result<(), String> {
    #[component]
    fn CopyFailureTestApp() -> impl IntoElement {
        let settings = Settings {
            game_mode: GameMode::Human,
            language: Language::English,
            hash_size: 16,
            ..Settings::default()
        };
        let ui = Ui::with_settings(settings, None, |_| Ok(()));
        view()
            .relative()
            .size_full()
            .flex_col()
            .child(ui.render())
            .child(
                view()
                    .absolute()
                    .top_0()
                    .left_0()
                    .size(px(10.))
                    .test_id("trigger-copy-written")
                    .on_press(move || ui.update(|app| app.finish_copy(ClipboardWrite::Written))),
            )
            .child(
                view()
                    .absolute()
                    .top_0()
                    .left(px(12.))
                    .size(px(10.))
                    .test_id("trigger-copy-failed")
                    .on_press(move || ui.update(|app| app.finish_copy(ClipboardWrite::Failed))),
            )
            .child(when(
                move || ui.read(|app| app.copied_until.is_some()),
                || {
                    view()
                        .absolute()
                        .bottom_0()
                        .right_0()
                        .size(px(1.))
                        .pointer_events(PointerEvents::None)
                        .test_id("copy-indicator-active")
                },
            ))
    }

    let _locale = lock_locale();
    let mut app = Headless::start(headless_config_with_motion(
        windowed_root::<CopyFailureTestApp>(),
        true,
    ))
    .map_err(|error| error.to_string())?;
    wait_for_engine(&mut app, "role:button[New Game]", Duration::from_secs(60))?;

    app.press("id:trigger-copy-written")?;
    app.wait_for("id:copy-indicator-active")?;

    app.press("id:trigger-copy-failed")?;
    app.wait_for_gone("id:copy-indicator-active", Duration::from_secs(2))?;
    app.wait_for("text:Failed to copy transcript to clipboard.")?;
    Ok(())
}
