use nsh_core::desktop::WindowAttributes;
use nsh_core::element::View;
use nsh_core::element::desktop::current_window;
use nsh_core::prelude::*;

use super::assets::icon;
use super::theme;
use super::{BACKGROUND, PANEL, PanelDrag, SECONDARY, Ui, color, current_viewport, rgba};
use super::{analysis, board, dialogs, header, notification, sidebar, solver};

#[derive(Clone, Copy, PartialEq)]
struct LayoutInputs {
    solver: bool,
    analysis_open: bool,
    right_panel_size: f32,
    bottom_panel_size: f32,
}

#[derive(Clone, Copy, PartialEq)]
struct Geometry {
    desktop: bool,
    stacked: bool,
    solver: bool,
    board_side: f32,
    top_height: f32,
    analysis_height: f32,
    sidebar_width: f32,
    sidebar_height: f32,
    board_stage_height: f32,
}

const HEADER_HEIGHT: f32 = 48.;
const ANALYSIS_BAR_HEIGHT: f32 = 40.;

fn compute_geometry(viewport: Size<Points>, inputs: LayoutInputs) -> Geometry {
    let width = viewport.width.0;
    let height = viewport.height.0;
    let desktop = width >= 1024.;
    let solver = inputs.solver;
    let body_height =
        (height - HEADER_HEIGHT - if solver { 0. } else { ANALYSIS_BAR_HEIGHT }).max(0.);
    // Choose the arrangement before opening analysis so the board stays on the same side.
    let stacked = !desktop && (solver || width < 640. || width < body_height);
    let sidebar_width = if desktop {
        (width - 1.) * inputs.right_panel_size / 100.
    } else {
        (width * 0.28).clamp(228., 272.)
    };
    let analysis_height = if !inputs.analysis_open || solver {
        0.
    } else if desktop {
        ((body_height - 1.).max(0.) * inputs.bottom_panel_size / 100.).max(260.)
    } else {
        (body_height / 3.).clamp(176., 260.)
    };
    let padding = if desktop { 48. } else { 12. };
    let separator = if desktop && analysis_height > 0. {
        1.
    } else {
        0.
    };
    let mut top_height = body_height - analysis_height - separator;
    let (board_side, board_stage_height) = if stacked {
        let panel = if solver {
            252.
        } else if analysis_height > 0. {
            104.
        } else {
            204.
        };
        let side = (width.min(top_height - panel) - padding).max(0.);
        (side, side + padding)
    } else {
        let stage_width = width - sidebar_width - 1.;
        top_height = top_height.max(304. + padding);
        (
            (stage_width.min(top_height) - padding).max(304.),
            top_height,
        )
    };
    Geometry {
        desktop,
        stacked,
        solver,
        board_side,
        board_stage_height,
        top_height,
        analysis_height,
        sidebar_width,
        sidebar_height: if stacked {
            top_height - board_stage_height
        } else {
            top_height
        },
    }
}

pub(super) fn render(ui: Ui) -> impl IntoElement {
    let mut attributes = WindowAttributes::default();
    attributes.min_size = Some(Some(size(px(480.), px(620.))));
    current_window().set(attributes);
    let inputs = computed(move || {
        ui.read(|app| LayoutInputs {
            solver: app.session.is_solving(),
            analysis_open: app.settings.analysis_open,
            right_panel_size: app.settings.right_panel_size,
            bottom_panel_size: app.settings.bottom_panel_size,
        })
    });
    let geometry = computed(move || compute_geometry(current_viewport(), inputs.get()));
    let desktop = computed(move || geometry.get().desktop);
    let solver_mode = computed(move || geometry.get().solver);
    let board_side = computed(move || geometry.get().board_side);
    let top_height = computed(move || geometry.get().top_height);
    let analysis_height = computed(move || geometry.get().analysis_height);
    let analysis_visible = computed(move || analysis_height.get() > 0.);
    let stacked = computed(move || geometry.get().stacked);
    let board_stage_height = computed(move || geometry.get().board_stage_height);
    let sidebar_w = computed(move || geometry.get().sidebar_width);
    let sidebar_h = computed(move || geometry.get().sidebar_height);
    view()
        .relative()
        .flex_1()
        .size_full()
        .flex_col()
        .overflow_hidden()
        .on_touch(move |_: &nsh_core::TouchEvent| ui.keyboard_focus.set(false))
        .on_mouse_move(move |event: &MouseEvent| ui.mouse_position.set(event.page_position))
        .font_family(super::SANS_FONT)
        .text_size(px(13.))
        .line_height(nsh_core::LineHeight::Multiple(1.5))
        .text_color(color(theme::TEXT))
        .bg(color(BACKGROUND))
        .child(
            when(
                move || ui.read(|app| app.session.is_ready()),
                move || {
                    view()
                        .flex_1()
                        .min_h_0()
                        .flex_col()
                        .child(header::render_header(ui))
                        .child(
                            scroll().flex_1().min_h_0().child(
                                view()
                                    .flex_col()
                                    .child(
                                        view()
                                            .h(move || px(top_height.get()))
                                            .flex_shrink_0()
                                            .flex_row()
                                            .style_when(stacked, |s| s.flex_col())
                                            .child(
                                                view()
                                                    .flex_1()
                                                    .basis(move || {
                                                        if !stacked.get() {
                                                            px(0.).into()
                                                        } else {
                                                            Length::Auto
                                                        }
                                                    })
                                                    .min_w_0()
                                                    .items_center()
                                                    .justify_center()
                                                    .style_when(stacked, |s| s.flex_none())
                                                    .h(move || px(board_stage_height.get()))
                                                    .child(board::render_board(ui, board_side)),
                                            )
                                            .child(when(desktop, move || {
                                                splitter(ui, PanelDrag::Right)
                                            }))
                                            .child(when(
                                                move || !desktop.get() && !stacked.get(),
                                                || view().w(px(1.)).bg(color(theme::DIVIDER)),
                                            ))
                                            .child(
                                                view()
                                                    .flex_shrink_0()
                                                    .min_h_0()
                                                    .overflow_hidden()
                                                    .w(move || -> Length {
                                                        if !stacked.get() {
                                                            px(sidebar_w.get()).into()
                                                        } else {
                                                            relative(1.).into()
                                                        }
                                                    })
                                                    .h(move || px(sidebar_h.get()))
                                                    .child(
                                                        when(solver_mode, move || {
                                                            solver::render_solver(ui)
                                                        })
                                                        .otherwise(move || {
                                                            sidebar::render_sidebar(
                                                                ui, stacked, sidebar_h,
                                                            )
                                                        }),
                                                    ),
                                            ),
                                    )
                                    .child(when(analysis_visible, move || {
                                        view()
                                            .flex_col()
                                            .child(when(desktop, move || {
                                                splitter(ui, PanelDrag::Bottom)
                                            }))
                                            .child(analysis::render_analysis(ui, analysis_height))
                                    })),
                            ),
                        )
                        .child(when(
                            move || !solver_mode.get(),
                            move || analysis::render_analysis_header(ui),
                        ))
                },
            )
            .otherwise(move || initialization(ui)),
        )
        .child(notification::render_notification(ui))
        .child(dialogs::render_modal(ui))
}

fn initialization(ui: Ui) -> impl IntoElement {
    view()
        .flex_1()
        .items_center()
        .justify_center()
        .px_6()
        .child(
            when(
                move || ui.read(|app| app.session.initialization_failed()),
                move || {
                    view()
                        .max_w(px(448.))
                        .p_6()
                        .rounded(theme::DIALOG_RADIUS)
                        .border_1()
                        .border_color(color(theme::DIVIDER))
                        .bg(color(PANEL))
                        .gap_2()
                        .child(
                            text(move || tr!("engine_init_failed"))
                                .text_size(px(18.))
                                .line_height(nsh_core::LineHeight::Multiple(1.4))
                                .font_weight(FontWeight::SEMIBOLD),
                        )
                        .child(
                            text(move || tr!("unexpected_error"))
                                .text_size(px(12.))
                                .line_height(nsh_core::LineHeight::Multiple(1.4285714))
                                .text_color(color(SECONDARY)),
                        )
                },
            )
            .otherwise(move || {
                let angle = animated_value(0.);
                let spin = Animation::timing(&angle, 360., Timing::new(1000., Easing::Linear))
                    .looped(None);
                let running = spin.clone();
                effect(move || {
                    if reduce_motion() {
                        running.stop();
                        angle.set(0.);
                    } else {
                        running.start();
                    }
                });
                cleanup(move || spin.stop());
                view()
                    .items_center()
                    .gap_4()
                    .child(icon("loader-circle.svg", 48., SECONDARY).bind_rotate(&angle))
                    .child(text(move || tr!("loading")).text_size(px(16.)))
            }),
        )
}

fn splitter(ui: Ui, axis: PanelDrag) -> View {
    let horizontal = axis == PanelDrag::Bottom;
    let hovered = signal(false);
    let dragging = signal(false);
    let finish = move |_: &ResponderEvent| {
        dragging.set(false);
        ui.update(super::ReversiApp::save);
    };
    view()
        .test_id(if horizontal {
            "bottom-splitter"
        } else {
            "right-splitter"
        })
        .relative()
        .z_index(1)
        .flex_shrink_0()
        .bg(move || {
            color(if dragging.get() {
                theme::ACCENT
            } else {
                theme::DIVIDER
            })
        })
        .w(move || -> Length {
            if horizontal {
                relative(1.).into()
            } else {
                px(1.).into()
            }
        })
        .h(move || -> Length {
            if horizontal {
                px(1.).into()
            } else {
                relative(1.).into()
            }
        })
        .child(
            view()
                .test_id("resize-handle")
                .absolute()
                .left(px(if horizontal { 0. } else { -4. }))
                .right(px(if horizontal { 0. } else { -4. }))
                .top(px(if horizontal { -4. } else { 0. }))
                .bottom(px(if horizontal { -4. } else { 0. }))
                .cursor(if horizontal {
                    Cursor::RowResize
                } else {
                    Cursor::ColResize
                })
                .on_mouse_enter(move |_: &MouseEvent| hovered.set(true))
                .on_mouse_leave(move |_: &MouseEvent| hovered.set(false))
                .claim_touches(TouchClaim::on_start())
                .on_responder_grant(move |event: &ResponderEvent| {
                    dragging.set(true);
                    resize(ui, axis, event.page);
                })
                .on_responder_move(move |event: &ResponderEvent| resize(ui, axis, event.page))
                .on_responder_release(finish)
                .on_responder_terminate(finish),
        )
        .child(when(
            move || (hovered.get() || dragging.get()) && ui.read(|app| app.modal.is_none()),
            move || {
                view()
                    .test_id(if horizontal {
                        "bottom-grip"
                    } else {
                        "right-grip"
                    })
                    .absolute()
                    .pointer_events(PointerEvents::None)
                    .left(relative(0.5))
                    .top(relative(0.5))
                    .w(px(if horizontal { 20. } else { 12. }))
                    .h(px(if horizontal { 12. } else { 20. }))
                    .ml(px(if horizontal { -10. } else { -6. }))
                    .mt(px(if horizontal { -6. } else { -10. }))
                    .rounded(theme::ITEM_RADIUS)
                    .border_1()
                    .border_color(rgba(0xffffff26))
                    .bg(rgba(0xffffff33))
                    .items_center()
                    .justify_center()
                    .child(icon("grip.svg", 10., SECONDARY).when(horizontal, |icon| {
                        icon.rotate(radians(std::f32::consts::FRAC_PI_2))
                    }))
            },
        ))
}

fn resize(ui: Ui, axis: PanelDrag, position: Point<Points>) {
    let viewport = current_viewport();
    ui.update(|app| {
        let width = viewport.width.0;
        let height = viewport.height.0;
        match axis {
            PanelDrag::Right => {
                app.settings.right_panel_size =
                    ((width - position.x.0) / (width - 1.).max(1.) * 100.).clamp(18., 45.)
            }
            PanelDrag::Bottom => {
                let body = (height
                    - HEADER_HEIGHT
                    - if app.session.is_solving() {
                        0.
                    } else {
                        ANALYSIS_BAR_HEIGHT
                    })
                .max(0.);
                app.settings.bottom_panel_size =
                    ((height - ANALYSIS_BAR_HEIGHT - position.y.0) / (body - 1.).max(1.) * 100.)
                        .clamp(18., 70.);
            }
        }
    });
}
