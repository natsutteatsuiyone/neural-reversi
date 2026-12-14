use std::time::Duration;

use nsh_base::{PopoverEvent, button, popover};
use nsh_core::prelude::*;
use reversi_core::score::Score;
use reversi_core::search::result::PvStep;

use super::assets::icon;
use super::chart::render_chart;
use super::format::{ScorePrecision, compact_number, display_depth, display_score, tenth_score};
use super::slider::{SliderKind, render_level_slider};
use super::theme;
use super::widgets::{focusable, single_line_text};
use super::{ACCENT, Action, BACKGROUND, BLUE, PANEL, RED, ReversiApp, SECONDARY, Ui, color, rgba};
use crate::engine::Progress;
use crate::session::Activity;

#[derive(Default)]
pub(super) struct AnalysisView {
    pub(super) chart: bool,
    pub(super) pv_hover: Option<(usize, usize)>,
    pub(super) level_menu: bool,
    pub(super) hover: Option<usize>,
    pub(super) pointer: Option<Point<Points>>,
}

impl AnalysisView {
    pub(super) fn close(&mut self) {
        *self = Self::default();
    }
}

pub(super) fn animated_icon(
    name: &'static str,
    side: f32,
    tint: u32,
    duration: Duration,
    rotate: bool,
) -> impl IntoElement {
    let value = animated_value(if rotate { 0. } else { 1. });
    let animation = if rotate {
        Animation::timing(
            &value,
            360.,
            Timing::new(duration.as_millis() as f32, Easing::Linear),
        )
        .looped(None)
    } else {
        Animation::sequence([
            Animation::timing(
                &value,
                0.5,
                Timing::new(
                    duration.as_millis() as f32 * 0.5,
                    Easing::Bezier(0.4, 0., 0.6, 1.),
                ),
            ),
            Animation::timing(
                &value,
                1.,
                Timing::new(
                    duration.as_millis() as f32 * 0.5,
                    Easing::Bezier(0.4, 0., 0.6, 1.),
                ),
            ),
        ])
        .looped(None)
    };
    let running = animation.clone();
    effect(move || {
        running.stop();
        if !reduce_motion() {
            drop(running.start());
        } else {
            value.set(if rotate { 0. } else { 1. });
        }
    });
    cleanup(move || animation.stop());
    view()
        .size(px(side))
        .flex_shrink_0()
        .when(rotate, |v| v.bind_rotate(&value))
        .when(!rotate, |v| v.bind_opacity(&value))
        .child(icon(name, side, tint))
}

pub(super) fn activity_icon(ui: Ui, activity: Activity) -> impl IntoElement {
    when(
        move || ui.read(|app| app.session.activity() == Some(activity)),
        move || animated_icon("activity.svg", 16., BLUE, Duration::from_secs(2), false),
    )
    .otherwise(|| icon("activity.svg", 16., SECONDARY))
}

pub(super) fn render_analysis_header(ui: Ui) -> impl IntoElement {
    let focus = focusable(
        ui,
        "analysis-panel",
        || true,
        move || ui.action(Action::AnalysisPanel),
    );
    view()
        .element_ref(&focus)
        .role(AccessibilityRole::Button)
        .label(move || tr!("ai_analysis"))
        .accessibility_state(move || AccessibilityState {
            expanded: Some(ui.read(|app| app.settings.analysis_open)),
            ..AccessibilityState::default()
        })
        .cursor_pointer()
        .h_10()
        .flex_shrink_0()
        .flex_row()
        .items_center()
        .gap_3()
        .px_4()
        .overflow_hidden()
        .border_t_1()
        .border_color(color(theme::DIVIDER))
        .bg(color(PANEL))
        .hover(|s| s.bg(theme::hover_bg()))
        .style_when(
            move || ui.is_focus_visible("analysis-panel"),
            |s| s.inset_ring(px(2.)).inset_ring_color(color(ACCENT)),
        )
        .on_press(move || {
            ui.focus("analysis-panel");
            ui.action(Action::AnalysisPanel);
        })
        .child(activity_icon(ui, Activity::Move))
        .child(
            single_line_text(move || tr!("ai_analysis"), 12. * 20. / 14.)
                .flex_shrink_0()
                .text_size(px(12.))
                .font_weight(FontWeight::MEDIUM),
        )
        .child(
            when(
                move || ui.read(|app| app.session.activity() == Some(Activity::Analysis)),
                move || analysis_progress(ui),
            )
            .otherwise(move || {
                when(
                    move || ui.read(|app| app.settings.analysis_open && app.analysis_view.chart),
                    move || super::chart::legend(ui),
                )
                .otherwise(move || search_status(ui))
            }),
        )
        .child(view().flex_1())
        .child(
            when(
                move || ui.read(|app| app.settings.analysis_open),
                || icon("chevron-down.svg", 16., SECONDARY),
            )
            .otherwise(|| icon("chevron-up.svg", 16., SECONDARY)),
        )
}

impl ReversiApp {
    pub(super) fn perspective_label(&self) -> SharedString {
        match self.settings.ai_color() {
            Some(ai) => tr!("ai_perspective", color = self.color(ai)),
            None => tr!("black_perspective"),
        }
    }
}

fn search_status(ui: Ui) -> View {
    let label = computed(move || {
        ui.read(|app| {
            let game = app.session.game();
            if game.cursor == game.history.len() || app.session.activity() == Some(Activity::Move) {
                return None;
            }
            let number = app.session.log_move_number()?;
            Some(tr!("search_for_move", number = number))
        })
    });
    view()
        .flex_row()
        .min_w_0()
        .gap_2()
        .items_center()
        .text_size(px(12.))
        .text_color(color(SECONDARY))
        .child(when(
            move || ui.read(|app| !app.session.log().is_empty()),
            move || single_line_text(move || ui.read(ReversiApp::perspective_label), 18.),
        ))
        .child(when(
            move || label.with(Option::is_some),
            move || text(move || label.get().unwrap_or_default()),
        ))
        .child(when(
            move || ui.read(|app| !app.settings.analysis_open && !app.session.log().is_empty()),
            move || {
                view()
                    .min_w_0()
                    .flex_row()
                    .gap_2()
                    .items_center()
                    .child(
                        text(move || log_value(ui, 0, best_move))
                            .font_weight(FontWeight::BOLD)
                            .text_color(color(ACCENT)),
                    )
                    .child(
                        text(move || {
                            log_value(ui, 0, |p| display_score(p.score, ScorePrecision::Raw))
                        })
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(move || log_color(ui, 0)),
                    )
                    .child(
                        text(move || {
                            let depth = log_value(ui, 0, |p| display_depth(p.depth, p.selectivity));
                            format!("{} {depth}", tr!("depth"))
                        })
                        .truncate(),
                    )
            },
        ))
}

fn analysis_progress(ui: Ui) -> View {
    let progress = computed(move || {
        ui.read(|app| {
            let total = app
                .session
                .game()
                .history
                .iter()
                .filter(|r| r.square.is_some())
                .count();
            (app.session.analyses().len(), total)
        })
    });
    view()
        .flex_row()
        .items_center()
        .gap_3()
        .child(
            text(move || {
                let (done, total) = progress.get();
                format!("{}  {done} / {total}", tr!("analyzing"))
            })
            .text_color(color(BLUE))
            .text_size(px(12.)),
        )
        .child(
            view()
                .w(px(96.))
                .h(px(4.))
                .rounded_full()
                .bg(color(theme::BORDER))
                .child(view().h_full().rounded_full().bg(color(BLUE)).w(move || {
                    let (done, total) = progress.get();
                    percentage(done as f32 / total.max(1) as f32)
                })),
        )
}

pub(super) fn render_analysis(ui: Ui, height: Memo<f32>) -> impl IntoElement {
    let analyzing =
        computed(move || ui.read(|app| app.session.activity() == Some(Activity::Analysis)));
    let can_analyze = move || {
        ui.read(|app| {
            !app.session.game().history.is_empty()
                && !matches!(
                    app.session.activity(),
                    Some(Activity::Initializing | Activity::Move)
                )
        })
    };
    view()
        .h(move || px(height.get()))
        .flex_shrink_0()
        .min_h_0()
        .flex_col()
        .px_4()
        .py_3()
        .gap_3()
        .style_when(
            move || ui.read(|app| app.compact_layout),
            |s| {
                s.p_2()
                    .gap_2()
                    .border_t_1()
                    .border_color(color(theme::DIVIDER))
            },
        )
        .bg(color(PANEL))
        .child(
            view()
                .flex_row()
                .flex_shrink_0()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    view()
                        .flex_row()
                        .h_9()
                        .p_1()
                        .rounded(theme::CARD_RADIUS)
                        .bg(color(theme::SURFACE))
                        .children(
                            [(false, "activity.svg"), (true, "chart.svg")]
                                .into_iter()
                                .map(move |(chart, image)| {
                                    let focus = focusable(
                                        ui,
                                        if chart { "chart-tab" } else { "log-tab" },
                                        || true,
                                        move || ui.action(Action::Chart(chart)),
                                    );
                                    button()
                                        .element_ref(&focus)
                                        .role(AccessibilityRole::Tab)
                                        .selected(move || {
                                            ui.read(|app| app.analysis_view.chart == chart)
                                        })
                                        .cursor_pointer()
                                        .h_7()
                                        .px(px(6.))
                                        .border_1()
                                        .border_color(rgba(0))
                                        .flex_row()
                                        .items_center()
                                        .gap(px(6.))
                                        .rounded(theme::ITEM_RADIUS)
                                        .text_size(px(12.))
                                        .line_height(nsh_core::LineHeight::Multiple(1.4285714))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(move || {
                                            ui.read(|app| {
                                                if app.analysis_view.chart == chart {
                                                    color(theme::TEXT)
                                                } else {
                                                    color(SECONDARY)
                                                }
                                            })
                                        })
                                        .bg(move || {
                                            ui.read(|app| {
                                                if app.analysis_view.chart == chart {
                                                    color(BACKGROUND)
                                                } else {
                                                    rgba(0)
                                                }
                                            })
                                        })
                                        .hover(|s| s.text_color(color(theme::TEXT)))
                                        .on_press(move || {
                                            ui.focus(if chart { "chart-tab" } else { "log-tab" });
                                            ui.action(Action::Chart(chart));
                                        })
                                        .style_when(
                                            move || {
                                                ui.is_focus_visible(if chart {
                                                    "chart-tab"
                                                } else {
                                                    "log-tab"
                                                })
                                            },
                                            |s| {
                                                s.inset_ring(px(2.)).inset_ring_color(color(ACCENT))
                                            },
                                        )
                                        .child(icon(image, 16., SECONDARY).text_color(move || {
                                            color(
                                                if ui.read(|app| app.analysis_view.chart == chart) {
                                                    ACCENT
                                                } else {
                                                    SECONDARY
                                                },
                                            )
                                        }))
                                        .child(single_line_text(
                                            move || {
                                                if chart {
                                                    tr!("evaluation")
                                                } else {
                                                    tr!("thinking_log")
                                                }
                                            },
                                            12. * 20. / 14.,
                                        ))
                                }),
                        ),
                )
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(
                            view()
                                .flex_row()
                                .items_center()
                                .gap(px(6.))
                                .text_size(px(12.))
                                .text_color(color(SECONDARY))
                                .child(when(
                                    || super::current_viewport().width.0 >= 560.,
                                    || text(move || tr!("analysis_level")),
                                ))
                                .child({
                                    let level_focus = focusable(
                                        ui,
                                        "analysis-level",
                                        move || !analyzing.get(),
                                        move || {
                                            ui.action(Action::AnalysisLevelMenu(
                                                !ui.read(|app| app.analysis_view.level_menu),
                                            ))
                                        },
                                    );
                                    popover()
                                        .open(move || {
                                            Some(ui.read(ReversiApp::analysis_level_menu_open))
                                        })
                                        .on_open_change(move |event: &PopoverEvent| {
                                            if let PopoverEvent::OpenChange(open, _) = event {
                                                if *open {
                                                    ui.focus("analysis-level");
                                                }
                                                ui.action(Action::AnalysisLevelMenu(*open));
                                            }
                                        })
                                        .placement(Placement::Bottom)
                                        .align(Align::End)
                                        .offset(px(4.))
                                        .popup_style(|s| {
                                            s.p_1()
                                                .rounded(theme::CARD_RADIUS)
                                                .bg(color(theme::POPOVER))
                                                .shadow(theme::popover_shadow())
                                                .text_size(px(12.))
                                        })
                                        .trigger(
                                            button()
                                                .element_ref(&level_focus)
                                                .on_press(move || ui.focus("analysis-level"))
                                                .accessibility_label(move || tr!("analysis_level"))
                                                .disabled(analyzing)
                                                .disabled_style(|s| s.opacity(0.5))
                                                .style_when(
                                                    move || !analyzing.get(),
                                                    |s| s.cursor_pointer(),
                                                )
                                                .style_when(
                                                    move || ui.is_focus_visible("analysis-level"),
                                                    |s| {
                                                        s.inset_ring(px(2.))
                                                            .inset_ring_color(color(ACCENT))
                                                    },
                                                )
                                                .h_6()
                                                .min_w(px(48.))
                                                .px_2()
                                                .flex_row()
                                                .items_center()
                                                .justify_between()
                                                .gap(px(6.))
                                                .rounded(theme::CONTROL_RADIUS)
                                                .border_1()
                                                .border_color(color(theme::DIVIDER))
                                                .bg(color(theme::SURFACE))
                                                .text_size(px(12.))
                                                .line_height(nsh_core::LineHeight::Multiple(1.5))
                                                .text_color(color(SECONDARY))
                                                .child(text(move || {
                                                    ui.read(|app| {
                                                        app.settings.analysis_level.to_string()
                                                    })
                                                }))
                                                .child(icon("chevron-down.svg", 16., SECONDARY)),
                                        )
                                        .child(when(
                                            move || ui.read(ReversiApp::analysis_level_menu_open),
                                            move || {
                                                render_level_slider(ui, SliderKind::AnalysisLevel)
                                            },
                                        ))
                                }),
                        )
                        .child(analysis_button(ui, analyzing, can_analyze)),
                ),
        )
        .child(
            when(
                move || ui.read(|app| app.analysis_view.chart),
                move || {
                    when(
                        move || {
                            ui.read(|app| {
                                !app.session.analyses().is_empty()
                                    || app.session.game().history.iter().any(|r| r.score.is_some())
                            })
                        },
                        move || render_chart(ui),
                    )
                    .otherwise(move || empty_panel(ui, true))
                },
            )
            .otherwise(move || {
                when(
                    move || ui.read(|app| !app.session.log().is_empty()),
                    move || render_thinking_log(ui, height),
                )
                .otherwise(move || empty_panel(ui, false))
            }),
        )
}

fn empty_panel(ui: Ui, chart: bool) -> View {
    view()
        .flex_1()
        .min_h_0()
        .items_center()
        .justify_center()
        .gap_1()
        .rounded(theme::CARD_RADIUS)
        .bg(color(theme::SURFACE))
        .text_size(px(13.))
        .text_color(color(SECONDARY))
        .child(icon(
            if chart { "chart.svg" } else { "activity.svg" },
            22.,
            SECONDARY,
        ))
        .child(text(move || {
            ui.read(|app| match app.session.activity() {
                Some(Activity::Analysis) => tr!("analyzing"),
                Some(Activity::Move) => SharedString::default(),
                _ if !chart && app.settings.ai_color().is_some() => tr!("thinking_log_empty"),
                _ if !app.session.analyses().is_empty() => tr!("analysis_results"),
                _ if app.session.game().history.is_empty() => tr!("analysis_first_move"),
                _ => tr!("analysis_prompt"),
            })
        }))
        .child(when(
            move || !chart && ui.read(|app| app.settings.ai_color().is_none()),
            || text(move || tr!("human_log")).text_size(px(12.)),
        ))
}

// Rows are numbered from the newest search iteration, even after reopening the panel.
fn log_value(ui: Ui, row: usize, format: fn(&Progress) -> String) -> String {
    ui.read(|app| {
        app.session
            .log()
            .iter()
            .rev()
            .nth(row)
            .map_or_else(String::new, format)
    })
}

fn log_color(ui: Ui, row: usize) -> Hsla {
    ui.read(|app| {
        app.session
            .log()
            .iter()
            .rev()
            .nth(row)
            .map_or(color(theme::TEXT), |p| score_color(p.score))
    })
}

fn best_move(p: &Progress) -> String {
    p.square.map_or_else(|| "—".to_owned(), |s| s.to_string())
}

fn metric(
    label: impl IntoReactive<SharedString>,
    value: impl Fn() -> String + 'static,
    inline: Memo<bool>,
) -> View {
    view()
        .flex_col()
        .min_w_0()
        .style_when(inline, |s| s.flex_row().items_center().justify_between())
        .child(
            single_line_text(label, 16.)
                .text_size(px(12.))
                .text_color(color(SECONDARY)),
        )
        .child(
            single_line_text(value, 20.)
                .truncate()
                .font_weight(FontWeight::SEMIBOLD),
        )
}

fn search_summary(ui: Ui, wide: Memo<bool>) -> View {
    let best = view()
        .flex_row()
        .items_center()
        .justify_between()
        .style_when(wide, |s| {
            s.pb_2().border_b_1().border_color(color(theme::DIVIDER))
        })
        .style_when(move || !wide.get(), |s| s.gap(px(44.)))
        .child(
            view()
                .child(
                    single_line_text(move || tr!("best_move"), 16.)
                        .text_size(px(12.))
                        .text_color(color(SECONDARY)),
                )
                .child(text(move || log_value(ui, 0, best_move)).text_color(color(ACCENT))),
        )
        .child(
            view()
                .style_when(wide, |s| s.items_end())
                .child(
                    single_line_text(move || tr!("score"), 16.)
                        .text_size(px(12.))
                        .text_color(color(SECONDARY)),
                )
                .child(
                    text(move || {
                        log_value(ui, 0, |p| display_score(p.score, ScorePrecision::Tenth))
                    })
                    .text_color(move || log_color(ui, 0)),
                ),
        );
    view()
        .flex_shrink_0()
        .flex_row()
        .justify_between()
        .rounded(theme::CARD_RADIUS)
        .bg(color(theme::SURFACE))
        .px_3()
        .py_1()
        .style_when(wide, |s| {
            s.flex_col().w(px(210.)).py_3().justify_center().gap_2()
        })
        .child(
            best.text_size(move || px(if wide.get() { 24. } else { 15. }))
                .line_height(nsh_core::LineHeight::Multiple(1.25))
                .font_weight(FontWeight::SEMIBOLD),
        )
        .child(metric(
            move || tr!("depth"),
            move || log_value(ui, 0, |p| display_depth(p.depth, p.selectivity)),
            wide,
        ))
        .child(metric(
            move || tr!("nodes"),
            move || log_value(ui, 0, |p| compact_number(p.nodes as f64, 2)),
            wide,
        ))
        .child(metric(
            "NPS",
            move || {
                log_value(ui, 0, |p| {
                    if p.nps > 0. {
                        compact_number(p.nps, 1)
                    } else {
                        "—".into()
                    }
                })
            },
            wide,
        ))
}

fn render_thinking_log(ui: Ui, height: Memo<f32>) -> View {
    let wide = computed(move || super::current_viewport().width.0 >= 760. && height.get() >= 244.);
    view()
        .flex_1()
        .min_h_0()
        .flex_col()
        .gap(px(6.))
        .style_when(wide, |s| s.flex_row().gap_3())
        .child(search_summary(ui, wide))
        .child(log_table(ui, height))
}

fn log_table(ui: Ui, height: Memo<f32>) -> View {
    let row_height = move || px(if height.get() < 200. { 21. } else { 26. });
    let depth_width = px(94.);
    let score_width = px(72.);
    view()
        .flex_1()
        .min_h_0()
        .min_w_0()
        .flex_col()
        .rounded(theme::CARD_RADIUS)
        .overflow_hidden()
        .border_1()
        .border_color(color(theme::DIVIDER))
        .bg(color(BACKGROUND))
        .text_size(px(12.))
        .child(
            view()
                .flex_row()
                .flex_shrink_0()
                .items_center()
                .h(row_height)
                .font_weight(FontWeight::MEDIUM)
                .text_color(color(SECONDARY))
                .bg(color(theme::SURFACE))
                .child(
                    single_line_text(move || tr!("depth"), 18.)
                        .w(depth_width)
                        .pl_3(),
                )
                .child(
                    single_line_text(move || tr!("score"), 18.)
                        .w(score_width)
                        .pl_2(),
                )
                .child(single_line_text(move || tr!("pv_line"), 18.).pl_2())
                .child(
                    single_line_text(move || tr!("pv_hint"), 18.)
                        .pl_2()
                        .min_w_0()
                        .truncate()
                        .text_size(px(11.))
                        .text_color(color(BLUE)),
                ),
        )
        .child(
            scroll()
                .test_id("search-iterations")
                .label(move || tr!("thinking_log"))
                .element_ref(&ui.app.with(|app| app.log_scroll))
                .flex_1()
                .min_h_0()
                .child(view().flex_col().child(each(
                    move || ui.read(|app| (0..app.session.log().len()).collect::<Vec<_>>()),
                    |index| *index,
                    move |index, _| {
                        let row = index.get_untracked();
                        view()
                            .flex_row()
                            .h(row_height)
                            .items_center()
                            .font_family(super::MONO_FONT)
                            .when(row == 0, |s| {
                                s.test_id("latest-iteration")
                                    .bg(theme::selected_bg())
                                    .font_weight(FontWeight::SEMIBOLD)
                            })
                            .child(
                                single_line_text(
                                    move || {
                                        log_value(ui, row, |p| {
                                            display_depth(p.depth, p.selectivity)
                                        })
                                    },
                                    18.,
                                )
                                .w(depth_width)
                                .pl_3(),
                            )
                            .child(
                                single_line_text(
                                    move || {
                                        log_value(ui, row, |p| {
                                            display_score(p.score, ScorePrecision::Raw)
                                        })
                                    },
                                    18.,
                                )
                                .w(score_width)
                                .pl_2()
                                .text_color(move || log_color(ui, row)),
                            )
                            .child(pv_line(ui, row))
                    },
                ))),
        )
}

fn pv_line(ui: Ui, row: usize) -> impl IntoElement {
    let line = computed(move || {
        ui.read(|app| {
            app.session
                .log()
                .iter()
                .rev()
                .nth(row)
                .map(|p| p.pv.clone())
                .unwrap_or_default()
        })
    });
    pv_cells(ui, row, line)
}

pub(super) fn pv_cells(ui: Ui, row: usize, line: Memo<Vec<PvStep>>) -> impl IntoElement {
    scroll().horizontal().flex_1().min_w_0().h_full().child(
        view().flex_row().items_center().px_1().child(each(
            move || line.with(|pv| pv.iter().copied().enumerate().collect::<Vec<_>>()),
            |(ply, _)| *ply,
            move |item, _| {
                let ply = item.get_untracked().0;
                let clear_hover = move || {
                    if ui
                        .app
                        .try_with(|app| app.analysis_view.pv_hover == Some((row, ply)))
                        == Some(true)
                    {
                        ui.update(|app| app.analysis_view.pv_hover = None);
                    }
                };
                // Removing a cell from a shorter line does not send MouseLeave.
                cleanup(clear_hover);
                view()
                    .test_id(&format!("pv-{row}-{ply}"))
                    .h_full()
                    .justify_center()
                    .px_1()
                    .rounded(theme::ITEM_RADIUS)
                    .text_color(color(if row == 0 { theme::TEXT } else { SECONDARY }))
                    .on_mouse_enter(move |_: &MouseEvent| {
                        ui.update(|app| app.analysis_view.pv_hover = Some((row, ply)));
                    })
                    .on_mouse_leave(move |_: &MouseEvent| clear_hover())
                    .hover(|s| s.bg(color(BLUE).opacity(0.2)).text_color(color(BLUE)))
                    .child(single_line_text(
                        move || crate::engine::format_pv_step(&item.get().1),
                        18.,
                    ))
            },
        )),
    )
}

pub(super) fn score_color(score: Score) -> Hsla {
    let tenth = tenth_score(score);
    if tenth > 0. {
        color(ACCENT)
    } else if tenth < 0. {
        color(RED)
    } else {
        color(theme::TEXT)
    }
}

fn analysis_button(
    ui: Ui,
    analyzing: Memo<bool>,
    enabled: impl Fn() -> bool + Copy + 'static,
) -> impl IntoElement {
    let focus = focusable(ui, "analyze", enabled, move || {
        ui.action(Action::AnalyzeAndChart)
    });
    button()
        .element_ref(&focus)
        .disabled(move || !enabled())
        .style_when(enabled, |s| s.cursor_pointer())
        .accessibility_label(move || {
            if analyzing.get() {
                tr!("abort")
            } else {
                tr!("analyze")
            }
        })
        .h_7()
        .px_3()
        .flex_row()
        .items_center()
        .gap(px(6.))
        .rounded(theme::CONTROL_RADIUS)
        .border_1()
        .border_color(rgba(0))
        .text_size(px(12.))
        .line_height(nsh_core::LineHeight::Multiple(1.5))
        .font_weight(FontWeight::MEDIUM)
        .bg(move || {
            if analyzing.get() {
                color(RED).opacity(0.16)
            } else {
                color(BLUE).opacity(0.16)
            }
        })
        .text_color(move || {
            if analyzing.get() {
                color(RED)
            } else {
                color(BLUE)
            }
        })
        .hover(move |s| {
            s.bg(move || {
                if analyzing.get() {
                    color(RED).opacity(0.24)
                } else {
                    color(BLUE).opacity(0.24)
                }
            })
        })
        .disabled_style(|s| s.opacity(0.5_f32))
        .style_when(
            move || ui.is_focus_visible("analyze"),
            |s| s.border_color(color(ACCENT)),
        )
        .on_press(move || {
            ui.focus("analyze");
            ui.action(Action::AnalyzeAndChart);
        })
        .child(
            when(move || analyzing.get(), || icon("square.svg", 14., RED))
                .otherwise(|| icon("search.svg", 14., BLUE)),
        )
        .child(text(move || {
            if analyzing.get() {
                tr!("abort")
            } else {
                tr!("analyze")
            }
        }))
}

pub(super) fn focused_key(ui: Ui, key: &str) -> bool {
    if !matches!(key, "left" | "right") {
        return false;
    }
    if ui.is_focused("log-tab") || ui.is_focused("chart-tab") {
        let chart = key == "right";
        ui.action(Action::Chart(chart));
        ui.focus(if chart { "chart-tab" } else { "log-tab" });
        return true;
    }
    false
}
