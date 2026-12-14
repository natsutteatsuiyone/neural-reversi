use std::time::{Duration, Instant};

use nsh_base::button;
use nsh_core::prelude::*;

use super::assets::icon;
use super::theme;
use super::widgets::focusable;
use super::{ACCENT, BLUE, GOLD, SECONDARY, Ui, color, rgba};

const TRANSITION_MS: u64 = 200;

pub(super) struct Notification {
    message: String,
    description: String,
    icon: &'static str,
    until: Option<Instant>,
    hover_remaining: Option<Duration>,
    remove_at: Option<Instant>,
    generation: u64,
}

impl Default for Notification {
    fn default() -> Self {
        Self {
            message: String::new(),
            description: String::new(),
            icon: "info.svg",
            until: None,
            hover_remaining: None,
            remove_at: None,
            generation: 0,
        }
    }
}

impl Notification {
    pub(super) fn is_visible(&self) -> bool {
        !self.message.is_empty()
    }

    pub(super) fn is_dismissible(&self) -> bool {
        self.is_visible()
            && self.until.is_none()
            && self.hover_remaining.is_none()
            && self.remove_at.is_none()
    }

    pub(super) fn clear(&mut self) {
        let generation = self.generation;
        *self = Self {
            generation,
            ..Self::default()
        };
    }

    pub(super) fn clear_transient(&mut self) {
        if !self.is_dismissible() {
            self.clear();
        }
    }

    pub(super) fn show_error(&mut self, message: String, description: String) {
        *self = Self {
            message,
            description,
            generation: self.generation.wrapping_add(1),
            ..Self::default()
        };
    }

    pub(super) fn show(
        &mut self,
        message: String,
        description: String,
        icon: &'static str,
        until: Instant,
    ) {
        *self = Self {
            message,
            description,
            icon,
            until: Some(until),
            generation: self.generation.wrapping_add(1),
            ..Self::default()
        };
    }

    pub(super) fn tick(&mut self, now: Instant) -> bool {
        let mut changed = false;
        if self.until.is_some_and(|until| now >= until) {
            self.until = None;
            self.remove_at = Some(now + Duration::from_millis(TRANSITION_MS));
            changed = true;
        }
        if self.remove_at.is_some_and(|remove_at| now >= remove_at) {
            self.message.clear();
            self.remove_at = None;
            changed = true;
        }
        changed
    }

    fn hover(&mut self, hovered: bool) {
        if self.remove_at.is_some() {
            return;
        }
        if hovered {
            if let Some(until) = self.until.take() {
                self.hover_remaining = Some(until.saturating_duration_since(Instant::now()));
            }
        } else if let Some(remaining) = self.hover_remaining.take() {
            self.until = Some(Instant::now() + remaining);
        }
    }
}

pub(super) fn render_notification(ui: Ui) -> impl IntoElement {
    when(
        move || ui.read(|app| app.notification.is_visible()),
        move || {
            let visible = animated_value(0.);
            let generation = stored(None::<u64>);
            let width = computed(|| {
                let width = super::current_viewport().width.0;
                if width <= 600. {
                    (width - 32.).max(0.)
                } else {
                    356.
                }
            });
            let transition = computed(move || {
                ui.read(|app| {
                    (
                        app.notification.generation,
                        app.notification.remove_at.is_some(),
                    )
                })
            });
            effect(move || {
                let (next, exiting) = transition.get();
                let first = generation.get() != Some(next);
                if first {
                    generation.replace(Some(next));
                    visible.set(0.);
                }
                let to = if exiting { 0. } else { 1. };
                if reduce_motion() {
                    visible.set(to);
                } else {
                    let easing = if exiting {
                        Easing::Bezier(0.4, 0., 1., 1.)
                    } else {
                        Easing::Bezier(0., 0., 0.2, 1.)
                    };
                    drop(visible.timing(to, TRANSITION_MS as f32, easing));
                }
            });
            view()
                .absolute()
                .left(percentage(0.5))
                .ml(move || px(-width.get() * 0.5))
                .w(move || px(width.get()))
                .top(|| {
                    px(if super::current_viewport().width.0 <= 600. {
                        16.
                    } else {
                        24.
                    })
                })
                .bind_opacity(&visible)
                .bind_translate_y(&visible.mul(10.).add(-10.))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap(px(6.))
                        .p_4()
                        .rounded(theme::CARD_RADIUS)
                        .bg(color(theme::POPOVER))
                        .text_color(color(theme::TEXT))
                        .text_size(px(13.))
                        .line_height(nsh_core::LineHeight::Multiple(1.5))
                        .shadow(theme::popover_shadow())
                        .on_mouse_enter(move |_: &MouseEvent| {
                            ui.update(|app| app.notification.hover(true))
                        })
                        .on_mouse_leave(move |_: &MouseEvent| {
                            ui.update(|app| app.notification.hover(false))
                        })
                        .child(
                            view()
                                .size_4()
                                .flex_shrink_0()
                                .flex_row()
                                .items_center()
                                .ml(px(-3.))
                                .mr_1()
                                .child(
                                    when(
                                        move || {
                                            ui.read(|app| app.notification.icon == "trophy.svg")
                                        },
                                        || icon("trophy.svg", 16., GOLD),
                                    )
                                    .otherwise(move || {
                                        when(
                                            move || {
                                                ui.read(|app| app.notification.icon == "bot.svg")
                                            },
                                            || icon("bot.svg", 16., BLUE),
                                        )
                                        .otherwise(|| icon("info.svg", 16., BLUE))
                                    }),
                                ),
                        )
                        .child(
                            view()
                                .flex_1()
                                .min_w_0()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    text(move || ui.read(|app| app.notification.message.clone()))
                                        .font_weight(FontWeight::MEDIUM),
                                )
                                .child(when(
                                    move || ui.read(|app| !app.notification.description.is_empty()),
                                    move || {
                                        text(move || {
                                            ui.read(|app| app.notification.description.clone())
                                        })
                                        .font_weight(FontWeight::NORMAL)
                                        .line_height(nsh_core::LineHeight::Multiple(1.4))
                                        .text_color(color(SECONDARY))
                                    },
                                )),
                        )
                        .child(when(
                            move || ui.read(|app| app.notification.is_dismissible()),
                            move || {
                                let focus = focusable(
                                    ui,
                                    "notification-close",
                                    move || ui.read(|app| app.notification.is_dismissible()),
                                    move || ui.update(|app| app.notification.clear()),
                                );
                                button()
                                    .element_ref(&focus)
                                    .accessibility_label(move || Some(tr!("close")))
                                    .cursor_pointer()
                                    .size_6()
                                    .flex_shrink_0()
                                    .items_center()
                                    .justify_center()
                                    .rounded(theme::ITEM_RADIUS)
                                    .bg(rgba(0))
                                    .hover(|s| s.bg(theme::hover_bg()))
                                    .style_when(
                                        move || ui.is_focus_visible("notification-close"),
                                        |s| s.inset_ring(px(2.)).inset_ring_color(color(ACCENT)),
                                    )
                                    .on_press(move || ui.update(|app| app.notification.clear()))
                                    .child(icon("x.svg", 14., SECONDARY))
                            },
                        )),
                )
        },
    )
}
