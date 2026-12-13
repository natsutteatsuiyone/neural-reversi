use std::rc::Rc;
use std::time::{Duration, Instant};

use nsh_core::element::desktop;
use nsh_core::keymap::When;
use nsh_core::prelude::*;
use reversi_core::player_color::PlayerColor;
use reversi_core::square::Square;

use crate::engine::EngineError;
use crate::game::PlayError;
use crate::session::{Activity, Session, SessionError};
use crate::settings::{GameMode, Language, Settings};

macro_rules! tr {
    ($($args:tt)*) => {{
        if let Some(locale) = nsh_core::element::use_context::<crate::ui::LocaleRevision>() {
            locale.0.get();
        }
        nsh_core::element::SharedString::from(rust_i18n::t!($($args)*).to_string())
    }};
}

mod about;
mod analysis;
mod assets;
mod board;
mod chart;
mod controller;
mod dialogs;
mod format;
mod header;
mod layout;
mod new_game;
mod notification;
mod setup;
mod sidebar;
mod slider;
mod solver;
mod theme;
mod widgets;

use about::LicenseViewer;
use analysis::AnalysisView;
use notification::Notification;
use setup::{SetupEditor, SetupTab};
use slider::SliderKind;
use theme::{
    ACCENT, AI_COLOR, BACKGROUND, BLUE, CHART_FONT, GOLD, MONO_FONT, PANEL, RED, SANS_FONT,
    SECONDARY, color, rgba,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PanelDrag {
    Right,
    Bottom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Modal {
    NewGame,
    Setup,
    SolverSetup,
    Settings,
    About,
}

#[derive(Clone, Debug)]
enum Action {
    NewGame,
    Setup,
    Back,
    Start,
    Close,
    Settings,
    About,
    MenuSection(Option<usize>),
    License(bool),
    Mode(GameMode),
    Timed(bool),
    Hint,
    AnalyzeAndChart,
    AnalysisPanel,
    Hash(usize),
    Language(Language),
    Navigate(usize),
    Previous,
    Next,
    Latest,
    Copy,
    Pause,
    Solver,
    ExitSolver,
    Selectivity(usize),
    MultiPv(bool),
    SetupTab(SetupTab),
    Turn(PlayerColor),
    ClearBoard,
    InitialBoard,
    Cell(Square),
    Chart(bool),
    Slider(SliderKind, f32),
    SetupTranscript(String),
    SetupBoard(String),
    AnalysisLevelMenu(bool),
}

struct ReversiApp {
    settings: Settings,
    settings_writable: bool,
    save_settings: fn(&Settings) -> Result<(), String>,
    unwritable_notified: bool,
    draft: Settings,
    session: Session,
    history_scroll: ElementRef,
    log_scroll: ElementRef,
    analysis_view: AnalysisView,
    copied_until: Option<Instant>,
    modal: Option<Modal>,
    menu_section: Option<usize>,
    menu_hover_generation: u64,
    setup: SetupEditor,
    license: LicenseViewer,
    notification: Notification,
    board_cursor: usize,
    setup_cursor: usize,
    compact_layout: bool,
    compact_analysis_open: bool,
}

#[derive(Clone)]
struct FocusEntry {
    token: u64,
    id: String,
    scope: Option<Modal>,
    element: ElementRef,
    enabled: Rc<dyn Fn() -> bool>,
    activate: Rc<dyn Fn()>,
}

#[derive(Default)]
struct FocusRegistry {
    next_token: u64,
    entries: Vec<FocusEntry>,
    return_to: Option<String>,
}

#[derive(Clone, Copy)]
struct LocaleRevision(Signal<u64>);

#[derive(Clone, Copy)]
struct Ui {
    app: Stored<ReversiApp>,
    changed: Signal<u64>,
    locale_revision: Signal<u64>,
    focused: Signal<Option<String>>,
    keyboard_focus: Signal<bool>,
    mouse_position: Signal<Point<Points>>,
    focus_registry: Stored<FocusRegistry>,
    scope: Option<Modal>,
}

impl Ui {
    fn new() -> Self {
        let (settings, load_error) = match Settings::load() {
            Ok(settings) => (settings, None),
            Err(error) => (Settings::default(), Some(error)),
        };
        Self::with_settings(settings, load_error, Settings::save)
    }

    fn with_settings(
        mut settings: Settings,
        load_error: Option<String>,
        save_settings: fn(&Settings) -> Result<(), String>,
    ) -> Self {
        let locale_revision = signal(0);
        provide_context(LocaleRevision(locale_revision));
        let settings_writable = load_error.is_none();
        settings.game_mode = startup_game_mode(settings.game_mode);
        rust_i18n::set_locale(settings.locale());
        let mut notification = Notification::default();
        if let Some(error) = load_error {
            notification.show_error(tr!("settings_load_failed").to_string(), error);
        }
        let session = Session::new(&settings);
        let viewport = current_viewport();
        Self {
            app: stored(ReversiApp {
                draft: settings.clone(),
                settings,
                settings_writable,
                save_settings,
                unwritable_notified: false,
                session,
                history_scroll: element_ref(),
                log_scroll: element_ref(),
                analysis_view: AnalysisView::default(),
                copied_until: None,
                modal: None,
                menu_section: None,
                menu_hover_generation: 0,
                setup: SetupEditor::new(),
                license: LicenseViewer::new(),
                notification,
                board_cursor: 19,
                setup_cursor: 0,
                compact_layout: viewport.width.0 < 1024.,
                compact_analysis_open: false,
            }),
            changed: signal(0),
            locale_revision,
            focused: signal(None),
            keyboard_focus: signal(false),
            mouse_position: signal(point(px(0.), px(0.))),
            focus_registry: stored(FocusRegistry::default()),
            scope: None,
        }
    }

    fn scoped(self, scope: Option<Modal>) -> Self {
        Self { scope, ..self }
    }

    fn read<R>(self, read: impl FnOnce(&ReversiApp) -> R) -> R {
        self.changed.get();
        self.app.with(|app| read(app))
    }

    fn update<R>(self, update: impl FnOnce(&mut ReversiApp) -> R) -> R {
        let result = self.app.with(update);
        self.changed
            .update(|revision| *revision = revision.wrapping_add(1));
        result
    }

    fn is_focused(self, id: &str) -> bool {
        self.focused.with(|focused| focused.as_deref() == Some(id))
    }

    fn is_focus_visible(self, id: &str) -> bool {
        self.keyboard_focus.get() && self.is_focused(id)
    }

    fn focus(self, id: &str) {
        let entries = self
            .focus_registry
            .with(|registry| registry.entries.clone());
        let scope = self.read(|app| app.modal);
        let Some(entry) = entries
            .iter()
            .find(|entry| entry.id == id && entry.scope == scope && (entry.enabled)())
        else {
            return;
        };
        if let Some(previous) = self.focused.get_untracked()
            && previous != id
            && let Some(previous) = entries.iter().find(|entry| entry.id == previous)
        {
            previous.element.blur();
        }
        self.focused.set(Some(id.to_owned()));
        entry.element.focus();
        entry.element.set_accessibility_focus();
    }

    fn focus_step(self, backwards: bool) {
        let scope = self.read(|app| app.modal);
        let entries = self
            .focus_registry
            .with(|registry| registry.entries.clone());
        let mut entries: Vec<_> = entries
            .into_iter()
            .filter(|entry| entry.scope == scope && (entry.enabled)())
            .collect();
        if entries.is_empty() {
            return;
        }
        self.app.with(|app| {
            entries.sort_by_key(|entry| {
                let (group, sub) = focus_order(&entry.id, app);
                (group, sub, entry.token)
            });
        });
        let current = self.focused.get_untracked();
        let index = entries
            .iter()
            .position(|entry| Some(&entry.id) == current.as_ref());
        let next = match (index, backwards) {
            (Some(index), true) => (index + entries.len() - 1) % entries.len(),
            (Some(index), false) => (index + 1) % entries.len(),
            (None, true) => entries.len() - 1,
            (None, false) => 0,
        };
        self.focus(&entries[next].id);
    }

    fn activate_focused(self) {
        let current = self.focused.get_untracked();
        let entry = self.focus_registry.with(|registry| {
            registry
                .entries
                .iter()
                .find(|entry| Some(&entry.id) == current.as_ref())
                .cloned()
        });
        if let Some(entry) = entry
            && entry.scope == self.read(|app| app.modal)
            && (entry.enabled)()
        {
            (entry.activate)();
        }
    }

    fn bind_keys(self) {
        for (key, backwards) in [("tab", false), ("shift+tab", true)] {
            on_key_with(
                key,
                KeyOptions {
                    when: When::Always,
                    ..Default::default()
                },
                move |_| {
                    self.keyboard_focus.set(true);
                    if self.read(ReversiApp::analysis_level_menu_open) {
                        self.action(Action::AnalysisLevelMenu(false));
                    } else {
                        self.focus_step(backwards);
                    }
                },
            );
        }
        for key in ["enter", "space"] {
            on_key_with(
                key,
                KeyOptions {
                    when: When::NotEditing,
                    ..Default::default()
                },
                move |_| {
                    self.keyboard_focus.set(true);
                    if self.read(ReversiApp::analysis_level_menu_open) {
                        self.action(Action::AnalysisLevelMenu(false));
                    } else {
                        self.activate_focused();
                    }
                },
            );
        }
        on_key_with(
            "escape",
            KeyOptions {
                when: When::Always,
                ..Default::default()
            },
            move |_| {
                self.keyboard_focus.set(true);
                if self.read(ReversiApp::analysis_level_menu_open) {
                    self.action(Action::AnalysisLevelMenu(false));
                } else if self.read(|app| app.modal.is_some()) {
                    self.action(Action::Close);
                }
            },
        );
        for key in [
            "left",
            "right",
            "up",
            "down",
            "home",
            "end",
            "pageup",
            "pagedown",
            "shift+left",
            "shift+right",
            "shift+up",
            "shift+down",
        ] {
            on_key_with(
                key,
                KeyOptions {
                    when: When::NotEditing,
                    repeat: true,
                    over_focused: true,
                    ..Default::default()
                },
                move |key| {
                    self.keyboard_focus.set(true);
                    let (shift, key) = key
                        .strip_prefix("shift+")
                        .map_or((false, key), |key| (true, key));
                    if self.read(ReversiApp::analysis_level_menu_open) {
                        self.update(|app| SliderKind::AnalysisLevel.key(app, key, shift));
                        return;
                    }
                    if slider::focused_key(self, key, shift)
                        || analysis::focused_key(self, key)
                        || solver::focused_key(self, key)
                        || header::focused_key(self, key)
                        || dialogs::focused_key(self, key, shift)
                        || setup::focused_key(self, key)
                    {
                        return;
                    }
                    if self.read(|app| app.modal.is_none()) {
                        if self.is_focused("board-grid") {
                            board::board_key(self, key);
                        } else {
                            let cursor = self.read(|app| match key {
                                "left" if app.session.game().cursor > 0 => {
                                    Some(app.session.previous_cursor())
                                }
                                "right"
                                    if app.session.game().cursor
                                        < app.session.game().history.len() =>
                                {
                                    Some(app.session.game().cursor + 1)
                                }
                                _ => None,
                            });
                            if let Some(cursor) = cursor {
                                self.action(Action::Navigate(cursor));
                            }
                        }
                    }
                },
            );
        }
    }
}

pub(super) fn current_viewport() -> Size<Points> {
    // Use `window()` rather than `current_window().state()`: on Windows, window state
    // reports are suppressed while dragging a resize border and debounced afterward,
    // whereas `window()` updates on every `WM_SIZE`.
    window()
}

#[component]
pub fn App() -> impl IntoElement {
    desktop::window()
        .id("main")
        .title("Neural Reversi")
        .default_size(size(px(1100.), px(920.)))
        .content(|| Ui::new().render())
}

impl Ui {
    fn render(self) -> impl IntoElement {
        let ui = self;
        ui.bind_keys();
        set_interval(Duration::from_millis(40), move || ui.tick());
        let compact = computed(|| current_viewport().width.0 < 1024.);
        effect(move || {
            let is_compact = compact.get();
            if ui.app.with(|app| app.compact_layout != is_compact) {
                ui.update(|app| {
                    let was_open = app.analysis_open();
                    app.compact_layout = is_compact;
                    if !is_compact {
                        app.compact_analysis_open = false;
                    }
                    if was_open && !app.analysis_open() {
                        app.analysis_view.close();
                    }
                });
            }
        });
        layout::render(ui)
    }
}

pub fn run() -> impl std::process::Termination {
    #[cfg(target_os = "linux")]
    use nsh_platform_linux as platform;
    #[cfg(target_os = "macos")]
    use nsh_platform_macos as platform;
    #[cfg(target_os = "windows")]
    use nsh_platform_windows as platform;

    let root = platform::Root::of::<App>()
        .appearance(nsh_core::platform::Appearance::Dark)
        .font(include_bytes!("../assets/fonts/NotoSans-Regular.ttf").as_slice())
        .tokens(
            nsh_base::Theme::from_json(theme::TOKENS)
                .expect("valid GUI theme")
                .into_tokens(),
        );
    platform::run_app(
        platform::AppSource::Rust(root),
        platform::AppOptions {
            title: "Neural Reversi".to_owned(),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            app_id: "neural-reversi".to_owned(),
            size: (1100, 920),
            ..Default::default()
        },
    )
}

fn focus_order(id: &str, app: &ReversiApp) -> (u16, usize) {
    match id {
        // Main window
        "new-game" => (10, 0),
        "solver" => (11, 0),
        "hint-control" => (12, 0),
        "settings" => (13, 0),
        "notification-close" => (15, 0),
        "board-grid" => (20, 0),
        "ai-control-black" => (30, 0),
        "ai-control-white" => (31, 0),
        "copy" => (32, 0),
        "history-first" => (33, 0),
        "undo" => (34, 0),
        "redo" => (35, 0),
        "history-last" => (36, 0),
        "ai-resume" => (41, 0),
        "solver-exit" => (50, 0),
        "solver-back" => (51, 0),
        "solver-pause" => (52, 0),
        "solver-multi-false" => (60, 0),
        "solver-multi-true" => (61, 0),
        "analysis-panel" => (80, 0),
        "log-tab" => (81, 0),
        "chart-tab" => (82, 0),
        "analysis-level" => (83, 0),
        "slider-analysis-level" => (84, 0),
        "analyze" => (85, 0),
        // Modals
        "mode-ai" | "setup-tab-manual" | "menu-hint" | "license-main" => (10, 0),
        "mode-human" | "setup-tab-transcript" | "license-third-party" => (11, 0),
        "slider-hint-level" => (11, 0),
        "setup-tab-board" => (12, 0),
        "game-color-black" | "setup-grid" | "menu-hash" => (20, 0),
        "game-color-white" => (21, 0),
        "timed-mode" | "setup-transcript-input" | "menu-language" => (30, 0),
        "level-mode" | "setup-board-input" | "menu-language-auto" => (31, 0),
        "menu-language-english" => (32, 0),
        "menu-language-japanese" => (33, 0),
        "slider-game-time" | "slider-ai-level" | "setup-turn-black" | "menu-about" => (40, 0),
        "setup-turn-white" => (41, 0),
        "setup-clear" => (50, 0),
        "setup-initial" => (51, 0),
        "draft-multi-false" => (70, 0),
        "draft-multi-true" => (71, 0),
        "modal-cancel" | "modal-close" => (90, 0),
        "new-position" | "setup-back" => (91, 0),
        "modal-start" => (92, 0),
        _ => {
            if let Some(index) = id.strip_prefix("history-").and_then(|s| s.parse().ok()) {
                let group = if index < app.session.game().cursor {
                    40
                } else {
                    42
                };
                return (group, index);
            }
            if let Some(index) = id
                .strip_prefix("solver-selectivity-")
                .and_then(|s| s.parse().ok())
            {
                return (55, index);
            }
            if let Some(index) = id
                .strip_prefix("draft-selectivity-")
                .and_then(|s| s.parse().ok())
            {
                return (65, index);
            }
            if let Some(size) = id.strip_prefix("hash-size-").and_then(|s| s.parse().ok()) {
                return (21, size);
            }
            if let Some(square) = id
                .strip_prefix("candidate-")
                .and_then(|s| s.parse::<usize>().ok())
            {
                let rank = app
                    .session
                    .candidates()
                    .iter()
                    .position(|candidate| candidate.square.is_some_and(|s| s.index() == square))
                    .unwrap_or(square);
                return (70, rank);
            }
            (u16::MAX, 0)
        }
    }
}

fn startup_game_mode(mode: GameMode) -> GameMode {
    match mode {
        GameMode::AiBlack => GameMode::AiWhite,
        other => other,
    }
}

impl ReversiApp {
    fn analysis_level_menu_open(&self) -> bool {
        self.analysis_view.level_menu
            && self.modal.is_none()
            && self.analysis_open()
            && self.session.activity() != Some(Activity::Analysis)
    }

    fn color(&self, player: PlayerColor) -> SharedString {
        match player {
            PlayerColor::Black => tr!("black"),
            PlayerColor::White => tr!("white"),
        }
    }

    fn format_error(&self, error: &SessionError) -> (String, String) {
        match error {
            SessionError::Engine(EngineError::WorkerStart(detail)) => {
                (tr!("engine_start_failed").to_string(), detail.clone())
            }
            SessionError::Engine(EngineError::WorkerUnavailable) => {
                (tr!("engine_unavailable").to_string(), String::new())
            }
            SessionError::Engine(EngineError::AnalysisNoMove) => {
                (tr!("analysis_no_move").to_string(), String::new())
            }
            SessionError::Engine(EngineError::Other(detail)) => {
                (tr!("engine_error").to_string(), detail.clone())
            }
            SessionError::Play(PlayError::GameOver) => {
                (tr!("error_game_over").to_string(), String::new())
            }
            SessionError::Play(PlayError::IllegalMove(square)) => (
                tr!(
                    "error_illegal_move",
                    square = square.to_string().to_uppercase()
                )
                .to_string(),
                String::new(),
            ),
        }
    }

    fn game_result(&self, black: u32, white: u32) -> (String, String) {
        let message = if black == white {
            tr!("game_draw")
        } else {
            tr!(
                "game_win",
                winner = self.color(if black > white {
                    PlayerColor::Black
                } else {
                    PlayerColor::White
                })
            )
        };
        (
            message.to_string(),
            format!(
                "{}: {black} - {}: {white}",
                self.color(PlayerColor::Black),
                self.color(PlayerColor::White)
            ),
        )
    }

    fn save(&mut self) {
        if !self.settings_writable {
            if !self.unwritable_notified {
                self.unwritable_notified = true;
                self.notification
                    .show_error(tr!("settings_unwritable").to_string(), String::new());
            }
            return;
        }
        if let Err(error) = (self.save_settings)(&self.settings) {
            self.notification
                .show_error(tr!("settings_save_failed").to_string(), error);
        }
    }
}

#[cfg(test)]
mod tests;
