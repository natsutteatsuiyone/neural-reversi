use std::time::Duration;

use nsh_base::button;
use nsh_core::prelude::*;
use reversi_core::player_color::PlayerColor;

use super::analysis::animated_icon;
use super::assets::icon;
use super::board::disc_view;
use super::format::{ScorePrecision, display_score, tenth_score};
use super::theme;
use super::widgets::{control, flat_stone, focusable, single_line_text};
use super::{
    ACCENT, Action, BACKGROUND, BLUE, GOLD, PANEL, RED, ReversiApp, SECONDARY, Ui, color, rgba,
};
use crate::game::{Game, MoveRecord};
use crate::session::Activity;

pub(super) fn render_sidebar(ui: Ui, stacked: Memo<bool>, height: Memo<f32>) -> impl IntoElement {
    let compact = computed(move || ui.read(|app| app.compact_layout));
    let show_rows = computed(move || !stacked.get() || height.get() >= 168.);
    view()
        .flex_col()
        .size_full()
        .min_h_0()
        .bg(color(PANEL))
        .text_size(px(12.))
        .line_height(nsh_core::LineHeight::Multiple(1.4285714))
        .child(
            view()
                .flex_col()
                .style_when(stacked, |s| s.flex_row())
                .flex_shrink_0()
                .p_3()
                .style_when(compact, |s| s.p_2())
                .gap_2()
                .border_b_1()
                .border_color(color(theme::DIVIDER))
                .children([PlayerColor::Black, PlayerColor::White].map(move |player| {
                    player_card(ui, player)
                        .style_when(compact, |s| s.h(px(48.)))
                        .style_when(stacked, |s| s.flex_1())
                })),
        )
        .child(history_header(ui, stacked, show_rows))
        .child(when(show_rows, move || {
            ui.reveal_history_cursor();
            scroll()
                .element_ref(&ui.app.with(|app| app.history_scroll))
                .flex_1()
                .min_h_0()
                .w_full()
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .min_h(percentage(1_f32))
                        .child(when(
                            move || {
                                ui.read(|app| {
                                    app.session.game().history.is_empty()
                                        && app.ai_resume_label().is_none()
                                })
                            },
                            move || {
                                view()
                                    .flex_1()
                                    .min_h(percentage(1_f32))
                                    .items_center()
                                    .justify_center()
                                    .gap_2()
                                    .text_color(color(SECONDARY))
                                    .child(icon("list.svg", 20., SECONDARY))
                                    .child(text(move || tr!("no_moves_yet")))
                            },
                        ))
                        .child(each(
                            move || ui.read(|app| history_rows(app.session.game())),
                            |row| *row,
                            move |row, number| {
                                view()
                                    .flex_row()
                                    .items_center()
                                    .gap_1()
                                    .mb(px(2.))
                                    .child(
                                        text(move || (number.get() + 1).to_string())
                                            .w_6()
                                            .text_center()
                                            .text_color(color(SECONDARY)),
                                    )
                                    .children(row.get_untracked().map(|index| {
                                        view()
                                            .flex_1()
                                            .min_w_0()
                                            .child(index.map(|i| history_cell(ui, i)))
                                    }))
                            },
                        ))
                        .child(when(
                            move || {
                                ui.read(|app| {
                                    let game = app.session.game();
                                    game.history
                                        .last()
                                        .map_or(game.initial, |r| r.position)
                                        .game_over()
                                })
                            },
                            move || result_row(ui),
                        )),
                )
        }))
        .child(when(
            move || !stacked.get(),
            move || {
                view()
                    .flex_shrink_0()
                    .child(resume_button(ui))
                    .child(mistake_controls(ui, false))
                    .child(history_controls(ui, false))
            },
        ))
}

fn resume_button(ui: Ui) -> impl IntoElement {
    when(
        move || ui.read(|app| app.ai_resume_label().is_some()),
        move || {
            view().items_center().py_1().child(
                control(
                    ui,
                    "ai-resume",
                    "play.svg",
                    move || ui.read(|app| app.ai_resume_label().unwrap_or_default()),
                    Action::Pause,
                    || true,
                )
                .gap(px(6.))
                .border_color(color(ACCENT).opacity(0.6))
                .bg(theme::selected_bg())
                .text_color(color(ACCENT)),
            )
        },
    )
}

fn move_count(game: &Game) -> SharedString {
    let moves = |records: &[MoveRecord]| records.iter().filter(|r| r.square.is_some()).count();
    let total = moves(&game.history);
    if game.cursor < game.history.len() {
        let current = moves(&game.history[..game.cursor]);
        tr!("move_progress", current = current, total = total)
    } else if total == 1 {
        tr!("one_move")
    } else {
        tr!("move_count", count = total)
    }
}

fn history_header(ui: Ui, stacked: Memo<bool>, show_rows: Memo<bool>) -> View {
    view()
        .flex_col()
        .flex_shrink_0()
        .px_2()
        .pt_2()
        .style_when(stacked, |s| s.pt_0())
        .child(
            view()
                .flex_row()
                .items_center()
                .pl_2()
                .style_when(stacked, |s| s.h_9())
                .gap_2()
                .child(
                    text(move || tr!("move_history"))
                        .style_when(
                            move || stacked.get() && ui.read(|app| app.ai_resume_label().is_some()),
                            |s| s.hidden(),
                        )
                        .text_size(px(14.))
                        .font_weight(FontWeight::SEMIBOLD),
                )
                .child(
                    text(move || ui.read(|app| move_count(app.session.game())))
                        .flex_1()
                        .text_color(color(SECONDARY)),
                )
                .child(when(stacked, move || resume_button(ui)))
                .child(when(stacked, move || mistake_controls(ui, true)))
                .child(when(stacked, move || history_controls(ui, true)))
                .child(
                    view()
                        .relative()
                        .child(control(
                            ui,
                            "copy",
                            "copy.svg",
                            "",
                            Action::Copy,
                            move || ui.read(|app| app.session.game().cursor > 0),
                        ))
                        .child(when(
                            move || ui.read(|app| app.copied_until.is_some()),
                            move || {
                                view()
                                    .absolute()
                                    .inset_0()
                                    .pointer_events(PointerEvents::None)
                                    .items_center()
                                    .justify_center()
                                    .bg(color(PANEL))
                                    .child(icon("check.svg", 14., ACCENT))
                            },
                        )),
                ),
        )
        .child(when(
            move || show_rows.get() && ui.read(|app| !app.session.game().history.is_empty()),
            move || {
                view()
                    .flex_row()
                    .gap_1()
                    .py_1()
                    .text_color(color(SECONDARY))
                    .child(view().w_6())
                    .children([PlayerColor::Black, PlayerColor::White].map(move |player| {
                        view()
                            .flex_1()
                            .flex_row()
                            .items_center()
                            .gap_1()
                            .pl(px(6.))
                            .child(flat_stone(player == PlayerColor::Black, 16.))
                            .child(text(move || ui.read(|app| app.color(player))))
                    }))
            },
        ))
}

fn mistake_controls(ui: Ui, inline: bool) -> impl IntoElement {
    when(
        move || {
            ui.read(|app| {
                app.session
                    .analyses()
                    .keys()
                    .any(|&i| app.mistake_color(i).is_some())
            })
        },
        move || {
            let width = signal(0.);
            let icons_only = move || {
                inline || (width.get() < 272. && ui.read(|app| app.settings.locale() == "en"))
            };
            let row = view().flex_row().items_center().gap_1().justify_center();
            let row = if inline {
                row
            } else {
                row.border_t_1()
                    .border_color(color(theme::DIVIDER))
                    .py_1()
                    .on_layout(move |bounds: &Bounds<Points>| width.set(bounds.size.width.0))
            };
            let jump = move |id: &'static str, icon, action| {
                let forward = matches!(action, Action::NextMistake);
                control(
                    ui,
                    id,
                    icon,
                    move || {
                        if icons_only() {
                            SharedString::default()
                        } else if forward {
                            tr!("next_mistake")
                        } else {
                            tr!("previous_mistake")
                        }
                    },
                    action,
                    move || ui.read(|app| navigation(app) && app.mistake_target(forward).is_some()),
                )
                .px(px(2.))
                .text_size(px(12.))
                .when(forward, |s| s.flex_row_reverse())
            };
            row.child(jump(
                "previous-mistake",
                "chevron-left.svg",
                Action::PreviousMistake,
            ))
            .child(when(icons_only, || {
                view()
                    .size(px(6.))
                    .bg(color(GOLD))
                    .rotate(radians(std::f32::consts::FRAC_PI_4))
            }))
            .child(jump(
                "next-mistake",
                "chevron-right.svg",
                Action::NextMistake,
            ))
        },
    )
}

fn history_controls(ui: Ui, inline: bool) -> View {
    view()
        .flex_row()
        .flex_shrink_0()
        .items_center()
        .justify_center()
        .gap_1()
        .when(!inline, |s| {
            s.gap_3()
                .py_2()
                .border_t_1()
                .border_color(color(theme::DIVIDER))
        })
        .child(control(
            ui,
            "history-first",
            "chevron-first.svg",
            "",
            Action::Navigate(0),
            move || ui.read(|app| navigation(app) && app.session.game().cursor > 0),
        ))
        .child(control(
            ui,
            "undo",
            "chevron-left.svg",
            "",
            Action::Previous,
            move || ui.read(|app| navigation(app) && app.session.game().cursor > 0),
        ))
        .child(control(
            ui,
            "redo",
            "chevron-right.svg",
            "",
            Action::Next,
            move || {
                ui.read(|app| {
                    navigation(app) && app.session.game().cursor < app.session.game().history.len()
                })
            },
        ))
        .child(control(
            ui,
            "history-last",
            "chevron-last.svg",
            "",
            Action::Latest,
            move || {
                ui.read(|app| {
                    navigation(app) && app.session.game().cursor < app.session.game().history.len()
                })
            },
        ))
}

fn navigation(app: &ReversiApp) -> bool {
    !matches!(
        app.session.activity(),
        Some(Activity::Initializing | Activity::Move | Activity::Analysis)
    )
}

fn player_card(ui: Ui, player: PlayerColor) -> View {
    let ai = computed(move || ui.read(|app| app.settings.ai_color() == Some(player)));
    let active = computed(move || {
        ui.read(|app| {
            let position = app.session.game().position();
            player == position.turn && !position.game_over()
        })
    });
    let thinking = computed(move || {
        ai.get() && active.get() && ui.read(|app| app.session.activity() == Some(Activity::Move))
    });
    let narrow = signal(false);
    let timed = computed(move || ai.get() && ui.read(|app| app.settings.timed));
    let name = move || {
        ui.read(|app| match app.settings.ai_color() {
            None => app.color(player),
            Some(color) if color == player => "AI".into(),
            Some(_) => tr!("you"),
        })
    };
    let detail = move || {
        ui.read(|app| {
            if app.settings.ai_color() == Some(player) {
                return format!("Lv.{}", app.settings.ai_level);
            }
            let order = if player == app.session.game().initial.turn {
                tr!("plays_first")
            } else {
                tr!("plays_second")
            };
            if app.settings.ai_color().is_none() {
                order.to_string()
            } else {
                format!("{} · {order}", app.color(player))
            }
        })
    };
    view()
        .min_w_0()
        .flex_row()
        .items_center()
        .h(px(60.))
        .on_layout(move |bounds: &Bounds<Points>| {
            narrow.set(bounds.size.width.0 < 204.);
        })
        .gap(move || px(if narrow.get() { 4. } else { 8. }))
        .pr_2()
        .rounded(theme::CARD_RADIUS)
        .style_when(
            || !reduce_motion(),
            |s| s.transition_colors().duration(140.).ease_out(),
        )
        .bg(move || {
            if active.get() {
                theme::selected_bg()
            } else {
                color(theme::SURFACE)
            }
        })
        .child(
            view()
                .w(px(3.))
                .h(px(32.))
                .rounded(px(2.))
                .style_when(
                    || !reduce_motion(),
                    |s| s.transition_colors().duration(140.).ease_out(),
                )
                .bg(move || if active.get() { color(ACCENT) } else { rgba(0) }),
        )
        .child(
            disc_view(move || player.into()).size(move || px(if narrow.get() { 22. } else { 40. })),
        )
        .child(
            view()
                .flex_1()
                .min_w_0()
                .flex_col()
                .gap(px(2.))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .child(
                            single_line_text(name, 19.)
                                .truncate()
                                .text_size(px(14.))
                                .font_weight(FontWeight::SEMIBOLD),
                        )
                        .child(when(
                            move || active.get(),
                            move || {
                                when(thinking, move || {
                                    animated_icon(
                                        "loader-circle.svg",
                                        14.,
                                        BLUE,
                                        Duration::from_secs(1),
                                        true,
                                    )
                                })
                                .otherwise(move || {
                                    single_line_text(move || tr!("to_move"), 17.)
                                        .px(px(5.))
                                        .rounded(theme::ITEM_RADIUS)
                                        .text_size(px(11.))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(color(ACCENT))
                                        .bg(color(ACCENT).opacity(0.12))
                                })
                            },
                        )),
                )
                .child(when(timed, move || player_clock(ui)).otherwise(move || {
                    single_line_text(detail, 17.)
                        .truncate()
                        .text_size(px(11.))
                        .text_color(color(SECONDARY))
                })),
        )
        .child(when(
            move || thinking.get(),
            move || {
                control(
                    ui,
                    if player == PlayerColor::Black {
                        "ai-control-black"
                    } else {
                        "ai-control-white"
                    },
                    "stop-circle.svg",
                    "",
                    Action::Pause,
                    || true,
                )
                .border_color(color(RED).opacity(0.4))
                .bg(color(BACKGROUND))
                .text_color(color(RED))
            },
        ))
        .child(
            text(move || {
                ui.read(|app| {
                    let (black, white) = app.session.game().position().scores();
                    if player == PlayerColor::Black {
                        black
                    } else {
                        white
                    }
                    .to_string()
                })
            })
            .w(px(32.))
            .text_right()
            .tabular_nums()
            .text_size(px(24.))
            .line_height(nsh_core::LineHeight::Multiple(1.2))
            .font_weight(FontWeight::BOLD),
        )
}

fn player_clock(ui: Ui) -> View {
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .text_color(color(SECONDARY))
        .child(icon("clock.svg", 14., SECONDARY))
        .child(
            text(move || {
                ui.read(|app| {
                    let seconds = app.session.clock_ms() / 1000;
                    format!("{}:{:02}", seconds / 60, seconds % 60)
                })
            })
            .tabular_nums(),
        )
}

// Passes have their own cells. A game starting with White leaves the first black cell empty.
fn history_rows(game: &Game) -> Vec<[Option<usize>; 2]> {
    let mut rows: Vec<[Option<usize>; 2]> = Vec::new();
    for (index, record) in game.history.iter().enumerate() {
        match (record.player, rows.last_mut()) {
            (PlayerColor::Black, _) => rows.push([Some(index), None]),
            (PlayerColor::White, Some([_, white])) => *white = Some(index),
            (PlayerColor::White, None) => rows.push([None, Some(index)]),
        }
    }
    rows
}

fn history_cell(ui: Ui, index: usize) -> impl IntoElement {
    let marker = computed(move || ui.read(|app| app.mistake_color(index)));
    view()
        .on_mouse_enter(move |_: &MouseEvent| {
            ui.update(|app| {
                app.analysis_view.hover = Some(index);
                app.analysis_view.pointer = None;
            });
        })
        .on_mouse_leave(move |_: &MouseEvent| {
            ui.update(|app| {
                if app.analysis_view.hover == Some(index) && app.analysis_view.pointer.is_none() {
                    app.analysis_view.hover = None;
                }
            });
        })
        .child(history_button(ui, index, marker))
        .child(when(
            move || {
                marker.get().is_some()
                    && ui.read(|app| {
                        app.analysis_view.hover == Some(index)
                            && app.analysis_view.pointer.is_none()
                    })
            },
            move || {
                let details = computed(move || {
                    ui.read(|app| {
                        app.session
                            .analyses()
                            .get(&index)
                            .map(|a| {
                                (
                                    format!("{} {}", tr!("best"), a.best_move),
                                    format!("{} {:.1}", tr!("loss"), tenth_score(a.score_loss)),
                                )
                            })
                            .unwrap_or_default()
                    })
                });
                overlay()
                    .placement(Placement::Left)
                    .offset(px(6.))
                    .pointer_events(PointerEvents::None)
                    .child(
                        view()
                            .px_3()
                            .py_2()
                            .gap_1()
                            .rounded(theme::CONTROL_RADIUS)
                            .bg(color(theme::POPOVER))
                            .shadow(theme::popover_shadow())
                            .text_color(color(theme::TEXT))
                            .child(text(move || details.get().0).font_weight(FontWeight::SEMIBOLD))
                            .child(
                                text(move || details.get().1)
                                    .text_color(move || color(marker.get().unwrap_or(SECONDARY))),
                            ),
                    )
            },
        ))
}

fn history_button(ui: Ui, index: usize, marker: Memo<Option<u32>>) -> impl IntoElement {
    let current_move = move || {
        ui.read(|app| app.session.game().cursor > 0 && app.session.previous_cursor() == index)
    };
    let hovered = move || ui.read(|app| app.analysis_view.hover == Some(index));
    let selected = move || current_move() || ui.read(|app| app.session.game().cursor == index + 1);
    let id = format!("history-{index}");
    let enabled = move || ui.read(navigation);
    let activate = move || {
        ui.focus(&format!("history-{index}"));
        ui.action(Action::Navigate(index + 1));
    };
    let focus = focusable(ui, &id, enabled, activate);
    let focus_id = id;
    button()
        .element_ref(&focus)
        .disabled(move || !enabled())
        .style_when(enabled, |s| s.cursor_pointer())
        .accessibility_label(move || {
            ui.read(|app| {
                app.session
                    .game()
                    .history
                    .get(index)
                    .map_or_else(SharedString::default, |record| {
                        let square = record
                            .square
                            .map_or_else(|| tr!("pass").to_string(), |square| square.to_string());
                        format!("{}. {} {square}", index + 1, app.color(record.player)).into()
                    })
            })
        })
        .selected(selected)
        .relative()
        .w_full()
        .flex_row()
        .items_center()
        .justify_between()
        .pl(px(14.))
        .pr_1()
        .h(px(28.))
        .rounded(theme::ITEM_RADIUS)
        .bg(move || {
            if hovered() {
                theme::hover_bg()
            } else if selected() {
                theme::selected_bg()
            } else {
                rgba(0)
            }
        })
        .opacity(move || {
            if !hovered()
                && ui.read(|app| {
                    index >= app.session.game().cursor
                        && !app.session.analyses().contains_key(&index)
                })
            {
                0.45_f32
            } else {
                1_f32
            }
        })
        .style_when(
            move || ui.is_focus_visible(&focus_id),
            |s| s.inset_ring(px(2.)).inset_ring_color(color(ACCENT)),
        )
        .on_press(activate)
        .child(when(current_move, || {
            view()
                .test_id("history-selection")
                .absolute()
                .left_0()
                .top_1()
                .w(px(3.))
                .h(px(20.))
                .rounded_full()
                .bg(color(ACCENT))
        }))
        .child(when(
            move || marker.get().is_some(),
            move || {
                view()
                    .test_id(&format!("mistake-{index}"))
                    .absolute()
                    .left(px(6.))
                    .top(px(11.))
                    .size(px(6.))
                    .bg(move || color(marker.get().unwrap_or(SECONDARY)))
                    .style_when(move || marker.get() == Some(GOLD), |s| s.rounded_full())
                    .style_when(
                        move || marker.get() == Some(RED),
                        |s| s.rotate(radians(std::f32::consts::FRAC_PI_4)),
                    )
            },
        ))
        .child(
            single_line_text(
                move || {
                    ui.read(|app| {
                        app.session.game().history.get(index).map_or_else(
                            SharedString::default,
                            |r| {
                                r.square
                                    .map_or_else(|| tr!("pass"), |s| s.to_string().into())
                            },
                        )
                    })
                },
                18.,
            )
            .text_size(px(13.))
            .font_weight(FontWeight::SEMIBOLD),
        )
        .child(
            text(move || {
                ui.read(|app| {
                    app.review_score(index).map_or_else(String::new, |score| {
                        display_score(score, ScorePrecision::Tenth)
                    })
                })
            })
            .font_family(super::MONO_FONT)
            .text_size(px(12.))
            .text_color(color(SECONDARY)),
        )
}

fn result_row(ui: Ui) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .mb(px(2.))
        .opacity(move || {
            ui.read(|app| {
                if app.session.game().cursor < app.session.game().history.len() {
                    0.4_f32
                } else {
                    1_f32
                }
            })
        })
        .child(
            view()
                .flex_1()
                .min_w_0()
                .flex_row()
                .items_center()
                .gap(px(6.))
                .px_2()
                .py_1()
                .child(icon("trophy.svg", 16., GOLD))
                .child(
                    text(move || {
                        ui.read(|app| {
                            let game = app.session.game();
                            let position = game.history.last().map_or(game.initial, |r| r.position);
                            let (black, white) = position.scores();
                            let (message, score) = app.game_result(black, white);
                            format!("{message} {score}")
                        })
                    })
                    .truncate()
                    .font_weight(FontWeight::MEDIUM),
                ),
        )
}

impl ReversiApp {
    pub(super) fn mistake_target(&self, forward: bool) -> Option<usize> {
        let game = self.session.game();
        let flagged = |&i: &usize| self.mistake_color(i).is_some();
        // The cursor includes an automatic pass immediately after the selected move.
        let index = if forward {
            (game.cursor..game.history.len()).find(flagged)
        } else {
            (0..self.session.previous_cursor()).rfind(flagged)
        };
        index.map(|i| i + 1)
    }

    pub(super) fn ai_resume_label(&self) -> Option<SharedString> {
        let position = self.session.game().position();
        let waiting = !self.session.is_solving()
            && self.session.is_paused()
            && self.session.activity().is_none()
            && self.settings.ai_color() == Some(position.turn)
            && !position.game_over();
        if !waiting {
            return None;
        }
        let game = self.session.game();
        Some(if game.history.is_empty() {
            tr!("start")
        } else if game.cursor < game.history.len() {
            tr!("resume_position")
        } else {
            tr!("resume")
        })
    }
}
