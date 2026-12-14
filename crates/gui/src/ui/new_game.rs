use nsh_base::{radio, radio_group};
use nsh_core::prelude::*;
use reversi_core::level::MAX_LEVEL;
use reversi_core::player_color::PlayerColor;

use super::assets::icon;
use super::dialogs::{dialog_label, dialog_tab, dialog_tabs};
use super::slider::{SliderKind, render_slider};
use super::theme;
use super::widgets::{flat_stone, focusable, single_line_text};
use super::{ACCENT, Action, Ui, color};
use crate::settings::GameMode;

pub(super) fn render_new_game_dialog(ui: Ui) -> View {
    let human = move || ui.read(|a| a.draft.game_mode == GameMode::Human);
    view()
        .w_full()
        .min_w_0()
        .gap_5()
        .pb_1()
        .child(
            dialog_tabs()
                .h_11()
                .child(
                    dialog_tab(
                        ui,
                        "mode-ai",
                        move || tr!("vs_ai"),
                        Some("bot.svg"),
                        Action::VsAi,
                        move || !human(),
                    )
                    .text_size(px(14.)),
                )
                .child(
                    dialog_tab(
                        ui,
                        "mode-human",
                        move || tr!("vs_human"),
                        Some("users.svg"),
                        Action::Mode(GameMode::Human),
                        human,
                    )
                    .text_size(px(14.)),
                ),
        )
        .child(when(human, local_game).otherwise(move || {
            view()
                .gap_5()
                .child(
                    view()
                        .gap_2()
                        .child(dialog_label(move || tr!("you_play")))
                        .child(
                            radio_group()
                                .accessibility_label(move || Some(tr!("you_play")))
                                .flex_row()
                                .gap_3()
                                .child(player_color(ui, PlayerColor::Black))
                                .child(player_color(ui, PlayerColor::White)),
                        ),
                )
                .child(ai_settings(ui))
        }))
}

fn local_game() -> View {
    view()
        .flex_row()
        .items_center()
        .gap_4()
        .p_4()
        .rounded(theme::CARD_RADIUS)
        .bg(color(theme::SURFACE))
        .child(
            view()
                .flex_row()
                .child(flat_stone(true, 40.))
                .child(view().ml(px(-12.)).child(flat_stone(false, 40.))),
        )
        .child(
            view()
                .flex_1()
                .min_w_0()
                .gap_1()
                .child(
                    single_line_text(move || tr!("local_game"), 21.)
                        .text_size(px(15.))
                        .font_weight(FontWeight::SEMIBOLD),
                )
                .child(
                    text(move || tr!("local_game_hint"))
                        .line_height(px(18.))
                        .text_color(color(theme::SECONDARY)),
                ),
        )
}

fn player_color(ui: Ui, disc: PlayerColor) -> impl IntoElement {
    let black = disc == PlayerColor::Black;
    let (id, mode) = if black {
        ("game-color-black", GameMode::AiWhite)
    } else {
        ("game-color-white", GameMode::AiBlack)
    };
    let selected = move || ui.read(|a| a.draft.game_mode == mode);
    let reference = focusable(ui, id, || true, move || ui.action(Action::Mode(mode)));
    radio()
        .element_ref(&reference)
        .checked(selected)
        .accessibility_label(move || Some(ui.read(|a| a.color(disc))))
        .cursor_pointer()
        .on_change(move |checked: &bool| {
            if *checked {
                ui.focus(id);
                ui.action(Action::Mode(mode));
            }
        })
        .flex_1()
        .min_w_0()
        .flex_row()
        .items_center()
        .gap_3()
        .p_4()
        .rounded(theme::CARD_RADIUS)
        .border_1()
        .border_color(color(theme::DIVIDER))
        .bg(color(theme::SURFACE))
        .hover(|s| s.border_color(color(theme::BORDER_HOVER)))
        .style_when(selected, |s| {
            s.border_color(color(ACCENT)).bg(theme::selected_bg())
        })
        .style_when(
            move || ui.is_focus_visible(id),
            |s| s.inset_ring(px(2.)).inset_ring_color(color(ACCENT)),
        )
        .child(flat_stone(black, 40.))
        .child(
            view()
                .flex_1()
                .min_w_0()
                .gap_1()
                .child(
                    single_line_text(move || ui.read(|a| a.color(disc)), 20.)
                        .text_size(px(15.))
                        .font_weight(FontWeight::SEMIBOLD),
                )
                .child(
                    single_line_text(
                        move || {
                            if black {
                                tr!("plays_first")
                            } else {
                                tr!("plays_second")
                            }
                        },
                        16.,
                    )
                    .text_color(color(theme::SECONDARY)),
                ),
        )
        .child(when(selected, || icon("check.svg", 18., ACCENT)))
}

fn ai_settings(ui: Ui) -> View {
    let timed = move || ui.read(|a| a.draft.timed);
    view()
        .gap_3()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(dialog_label(move || tr!("ai_mode")))
                .child(
                    dialog_tabs()
                        .w(px(248.))
                        .child(dialog_tab(
                            ui,
                            "timed-mode",
                            move || tr!("timed"),
                            Some("timer.svg"),
                            Action::Timed(true),
                            timed,
                        ))
                        .child(dialog_tab(
                            ui,
                            "level-mode",
                            move || tr!("ai_level"),
                            Some("zap.svg"),
                            Action::Timed(false),
                            move || !timed(),
                        )),
                ),
        )
        .child(
            when(timed, move || ai_slider(ui, SliderKind::GameTime))
                .otherwise(move || ai_slider(ui, SliderKind::AiLevel)),
        )
}

fn ai_slider(ui: Ui, kind: SliderKind) -> View {
    let timed = kind == SliderKind::GameTime;
    let (min, max, _) = kind.range();
    view()
        .rounded(theme::CARD_RADIUS)
        .bg(color(theme::SURFACE))
        .px_4()
        .py_3()
        .gap_3()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    single_line_text(move || kind.label(), 20.)
                        .text_size(px(13.))
                        .font_weight(FontWeight::MEDIUM),
                )
                .child(
                    single_line_text(
                        move || {
                            ui.read(|a| {
                                if timed {
                                    game_time(a.draft.game_time_limit)
                                } else {
                                    format!("Lv.{}", a.draft.ai_level).into()
                                }
                            })
                        },
                        24.,
                    )
                    .text_size(px(18.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(color(ACCENT)),
                ),
        )
        .child(render_slider(ui, kind))
        .child(
            view()
                .relative()
                .flex_row()
                .justify_between()
                .text_color(color(theme::SECONDARY))
                .child(single_line_text(
                    move || {
                        if timed {
                            game_time(min as u64)
                        } else {
                            tr!("easy")
                        }
                    },
                    18.,
                ))
                .child(timed.then(|| {
                    single_line_text(move || game_time(300), 18.)
                        .absolute()
                        .left(relative((300. - min) / (max - min)))
                        .translate_x(relative(-0.5))
                }))
                .child(single_line_text(
                    move || {
                        if timed {
                            game_time(max as u64)
                        } else {
                            tr!("hard", max = MAX_LEVEL)
                        }
                    },
                    18.,
                )),
        )
}

fn game_time(seconds: u64) -> SharedString {
    match (seconds / 60, seconds % 60) {
        (0, s) => tr!("time_seconds", seconds = s),
        (m, 0) => tr!("time_minutes", minutes = m),
        (m, s) => tr!("time_minutes_seconds", minutes = m, seconds = s),
    }
}
