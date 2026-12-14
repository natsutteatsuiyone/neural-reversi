use super::theme::{layout_px, stroke_px};
use std::time::{Duration, Instant};

use nsh_core::element::{ImageSrc, View, image};
use nsh_core::prelude::*;
use reversi_core::disc::Disc;
use reversi_core::player_color::PlayerColor;
use reversi_core::search::result::PvStep;
use reversi_core::square::Square;

use super::assets;
use super::format::{ScorePrecision, display_score, whole_score};
use super::widgets::{focusable, move_board_cursor};
use super::{ACCENT, AI_COLOR, Action, BACKGROUND, BLUE, ReversiApp, Ui, color, rgba, theme};
use crate::engine::Progress;
use crate::game::Position;
use crate::session::Activity;

const TOTAL_SIZE: f32 = 9.5;
const BOARD_SIZE: f32 = 8.;
const RIM_CELLS: f32 = (TOTAL_SIZE - BOARD_SIZE) / 2.;
const FRAME_WIDTH: f32 = 0.095;
const BOARD_GRID: u32 = 0x063521;
const LAST_MOVE: u32 = 0xf4c577;
const FLIP_DURATION: Duration = Duration::from_millis(400);
const PLACEMENT_DURATION: Duration = Duration::from_millis(150);

#[derive(Clone, Debug, PartialEq)]
struct Candidate {
    label: String,
    progress: f32,
    best: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct Cell {
    disc: Disc,
    candidate: Option<Candidate>,
    pv_move: Option<(u8, PlayerColor)>,
    legal: bool,
    last: bool,
    thinking: bool,
    trail: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
struct BoardPresentation {
    position: Position,
    pv: Option<(usize, Square)>,
    cells: [Cell; 64],
    playable: bool,
    ai_waiting: bool,
    show_legal: bool,
    show_waiting: bool,
    complete: bool,
    before_move: Option<Position>,
    ai_placement: bool,
}

fn presentation(app: &ReversiApp) -> BoardPresentation {
    let game = app.session.game();
    let preview = app.analysis_view.pv_hover.and_then(|(row, ply)| {
        app.session
            .preview_line(row, ply)
            .map(|(position, square)| (position, ply, square))
    });
    let position = preview.map_or_else(|| game.position(), |(position, _, _)| position);
    let solver = app.session.is_solving();
    let mut pv_moves = [None; 64];
    let mut move_number = 0;
    if solver
        && let Some(square) = app.solver_hover
        && let Some(candidate) = app
            .session
            .candidates()
            .iter()
            .find(|p| p.square == Some(square))
    {
        let mut player = position.turn;
        for &step in &candidate.pv {
            if let PvStep::Move(target) = step {
                move_number += 1;
                pv_moves[target.index()] = Some((move_number, player));
            }
            player = player.opposite();
        }
    }
    let human_turn = app.settings.ai_color() != Some(position.turn);
    let legal = position.board.legal_moves().bits();
    let idle = preview.is_none()
        && !matches!(
            app.session.activity(),
            Some(Activity::Initializing | Activity::Analysis | Activity::Move)
        );
    let show_legal = move_number == 0 && preview.is_none() && (solver || human_turn);
    let show_candidates = show_legal && (solver || app.settings.hints) && idle;
    let mut candidates = [None; 64];
    let mut best_score = None;
    if show_candidates {
        for candidate in app.session.candidates() {
            if let Some(square) = candidate.square
                && legal & (1_u64 << square.index()) != 0
            {
                candidates[square.index()] = Some(candidate);
                let score = whole_score(candidate.score);
                best_score = Some(best_score.map_or(score, |best: i32| best.max(score)));
            }
        }
    }
    let thinking = (preview.is_none() && app.session.activity() == Some(Activity::Move))
        .then(|| {
            app.session
                .log()
                .iter()
                .rev()
                .find_map(|progress| progress.square)
        })
        .flatten();
    let mut trails = [None; 3];
    if let Some(current) = thinking {
        let mut count = 0;
        for square in app
            .session
            .log()
            .iter()
            .rev()
            .filter_map(|progress| progress.square)
        {
            if square != current && !trails.contains(&Some(square)) {
                trails[count] = Some(square);
                count += 1;
                if count == trails.len() {
                    break;
                }
            }
        }
    }
    let history = &game.history[..game.cursor];
    let last_move = history.iter().rposition(|record| record.square.is_some());
    let live = preview.is_none()
        && !solver
        && !app.session.is_paused()
        && game.cursor == game.history.len();
    let before_move = last_move
        .filter(|_| live)
        .map(|index| history[..index].last().map_or(game.initial, |r| r.position));
    let last_square = preview
        .map(|(_, _, square)| square)
        .or_else(|| last_move.and_then(|index| history[index].square));
    BoardPresentation {
        position,
        pv: preview.map(|(_, ply, square)| (ply, square)),
        cells: std::array::from_fn(|index| {
            let square = Square::from_u8(index as u8).expect("board cell index");
            Cell {
                disc: position.cell(index),
                pv_move: pv_moves[index],
                candidate: candidates[index].map(|candidate| Candidate {
                    label: display_score(candidate.score, ScorePrecision::Whole),
                    progress: candidate_progress(candidate),
                    best: Some(whole_score(candidate.score)) == best_score,
                }),
                legal: legal & (1_u64 << index) != 0,
                last: !solver && last_square == Some(square),
                thinking: thinking == Some(square),
                trail: trails.iter().position(|previous| *previous == Some(square)),
            }
        }),
        playable: app.modal.is_none() && idle && (solver || human_turn),
        ai_waiting: preview.is_none() && app.modal.is_none() && app.ai_resume_label().is_some(),
        show_legal,
        show_waiting: show_candidates
            && matches!(
                app.session.activity(),
                Some(Activity::Hint | Activity::Solver)
            )
            && !app.session.candidates().is_empty()
            && (!solver || app.settings.solver_multi_pv),
        complete: app.session.candidates_complete(),
        before_move,
        ai_placement: before_move.is_some_and(|p| app.settings.ai_color() == Some(p.turn)),
    }
}

fn move_progress(state: Memo<BoardPresentation>) -> Signal<f32> {
    let progress = signal(1.);
    let position = computed(move || state.with(|s| (s.position, s.before_move)));
    let previous = stored(None);
    let generation = stored(0_u64);
    effect(move || {
        let (current, before) = position.get();
        let last = previous.replace(Some(current));
        let id = generation.with(|n| {
            *n = n.wrapping_add(1);
            *n
        });
        if reduce_motion() || before.is_none() || before != last {
            progress.set(1.);
            return;
        }
        // One clock for every changed disc. A new move replaces the entire transition.
        let start = nsh_core::time::now();
        progress.set(0.);
        spawn(async move {
            loop {
                next_frame().await;
                if generation.get() != id {
                    return;
                }
                let elapsed = nsh_core::time::now().saturating_duration_since(start);
                progress.set(elapsed.div_duration_f32(FLIP_DURATION).min(1.));
                if elapsed >= FLIP_DURATION {
                    return;
                }
            }
        });
    });
    progress
}

pub(super) fn render_board(ui: Ui, side: Memo<f32>) -> View {
    let state = computed(move || ui.read(presentation));
    let progress = move_progress(state);
    let searching = computed(move || ui.read(|app| app.session.activity() == Some(Activity::Move)));
    let pulse = thinking_pulse(searching);
    let placement = computed(move || {
        (progress.get() * FLIP_DURATION.div_duration_f32(PLACEMENT_DURATION)).min(1.)
    });
    // Overlap the collapsing glow and the emerging AI disc within the normal placement time.
    let glow = computed(move || (1. - (placement.get() / 0.6).powi(2)).max(0.));
    let reveal = computed(move || {
        let t = placement.get();
        if state.with(|s| s.ai_placement) {
            ((t - 0.25) / 0.75).max(0.)
        } else {
            t
        }
    });
    let hovered = signal(None::<Square>);
    let preview = computed(move || {
        let square = hovered.get()?;
        state.with(|state| {
            if !state.playable || !state.cells[square.index()].legal {
                return None;
            }
            let board = state.position.board;
            // make_move swaps sides, so the new opponent owns the flipped discs.
            let flips = board.opponent() & board.make_move(square).opponent();
            Some((square, flips))
        })
    });
    let cell_side = computed(move || side.get() / TOTAL_SIZE);
    let groove = computed(move || stroke_px(cell_side.get() * 0.022).0);
    // Quantize disc and font sizes to whole points so discs stay circular under Taffy's
    // per-axis edge rounding and avoid redundant updates on sub-pixel resizes.
    let disc_size = computed(move || (cell_side.get() * 0.8).round());
    let ring = computed(move || {
        if state.with(|s| s.pv.is_some()) {
            stroke_px((cell_side.get() * 0.035).max(1.5))
        } else {
            stroke_px((cell_side.get() * 0.022).clamp(1., 2.))
        }
    });
    let score_font = computed(move || (cell_side.get() * 0.34).clamp(11., 18.).round());
    let label_font = computed(move || (cell_side.get() * 0.25).round().max(10.));
    let reference = focusable(
        ui,
        "board-grid",
        move || ui.read(|app| app.modal.is_none()),
        move || {
            board_key(ui, "enter");
        },
    );
    let mut board = view()
        .relative()
        .flex_shrink_0()
        .element_ref(&reference)
        .test_id("board-grid")
        .role(AccessibilityRole::Grid)
        .label(move || tr!("board"))
        .accessibility_description(move || tr!("board_keyboard_help"))
        .w(move || layout_px(side.get()))
        .h(move || layout_px(side.get()));
    let frame_inset = (RIM_CELLS - FRAME_WIDTH) / TOTAL_SIZE;
    let frame_span = (BOARD_SIZE + FRAME_WIDTH * 2.) / TOTAL_SIZE;
    board = board.child(
        view()
            .absolute()
            .left(percentage(frame_inset))
            .top(percentage(frame_inset))
            .w(percentage(frame_span))
            .h(percentage(frame_span))
            .bg_linear_to_b()
            .gradient_from(color(0x17241f))
            .gradient_to(color(0x0a110e))
            .border(move || stroke_px(cell_side.get() * 0.01))
            .border_color(move || {
                color(if state.with(|s| s.pv.is_some()) {
                    BLUE
                } else {
                    0x34433c
                })
            }),
    );
    let field_inset = RIM_CELLS / TOTAL_SIZE;
    let field_span = BOARD_SIZE / TOTAL_SIZE;
    let mut cells = view()
        .absolute()
        .left(percentage(field_inset))
        .top(percentage(field_inset))
        .w(percentage(field_span))
        .h(percentage(field_span))
        .bg(color(0x08613f))
        .child(
            image(assets::image("board/felt.png"))
                .absolute()
                .inset_0()
                .size_full()
                .opacity(0.55)
                .object_fit(ResizeMode::Stretch),
        );
    for line in 0..=8 {
        let fraction = line as f32 / BOARD_SIZE;
        cells = cells
            .child(
                view()
                    .absolute()
                    .left(percentage(fraction))
                    .ml(move || layout_px(-groove.get() / 2.))
                    .top_0()
                    .w(move || layout_px(groove.get()))
                    .h_full()
                    .bg(color(BOARD_GRID)),
            )
            .child(
                view()
                    .absolute()
                    .left_0()
                    .top(percentage(fraction))
                    .mt(move || layout_px(-groove.get() / 2.))
                    .w_full()
                    .h(move || layout_px(groove.get()))
                    .bg(color(BOARD_GRID)),
            );
    }
    cells = cells.child(
        view()
            .absolute()
            .inset_0()
            .pointer_events(PointerEvents::None)
            .shadow([BoxShadow {
                inset: true,
                blur: px(8.),
                color: rgba(0x001b123d).into(),
                ..BoxShadow::default()
            }]),
    );
    let star_span = 0.12 / BOARD_SIZE;
    for row in [2., 6.] {
        for column in [2., 6.] {
            cells = cells.child(
                view()
                    .absolute()
                    .left(percentage((column - 0.06) / BOARD_SIZE))
                    .top(percentage((row - 0.06) / BOARD_SIZE))
                    .w(percentage(star_span))
                    .h(percentage(star_span))
                    .rounded_full()
                    .bg(color(0x1a1a1a)),
            );
        }
    }
    let cell_pct = 1. / BOARD_SIZE;
    for index in 0..64 {
        let cell = computed(move || state.with(|state| state.cells[index].clone()));
        let clickable = move || state.with(|state| state.playable && state.cells[index].legal);
        let square = Square::from_u8(index as u8).expect("board cell index");
        let preview_here = move || preview.get().is_some_and(|(target, _)| target == square);
        let mut element = view()
            .absolute()
            .test_id(&format!("board-cell-{index}"))
            .role(AccessibilityRole::Cell)
            .label(move || {
                let (disc, legal) = cell.with(|cell| (cell.disc, cell.legal));
                let label = match PlayerColor::try_from(disc) {
                    Ok(player) => ui.read(|app| app.color(player)),
                    Err(_) => tr!("empty"),
                };
                if legal {
                    format!(
                        "{} {} {}",
                        square.to_string().to_uppercase(),
                        label,
                        tr!("legal_move")
                    )
                } else {
                    format!("{} {}", square.to_string().to_uppercase(), label)
                }
            })
            .accessibility_state(move || AccessibilityState {
                selected: ui.is_focused("board-grid") && ui.read(|app| app.board_cursor == index),
                ..AccessibilityState::default()
            })
            .left(percentage((index % 8) as f32 / BOARD_SIZE))
            .top(percentage((index / 8) as f32 / BOARD_SIZE))
            .w(percentage(cell_pct))
            .h(percentage(cell_pct))
            .items_center()
            .justify_center()
            .focusable(false)
            .on_mouse_enter(move |_: &MouseEvent| hovered.set(Some(square)))
            .on_mouse_leave(move |_: &MouseEvent| hovered.set(None))
            .style_when(clickable, |style| style.cursor_pointer())
            .style_when(
                move || {
                    ui.is_focus_visible("board-grid") && ui.read(|app| app.board_cursor == index)
                },
                |style| style.inset_ring(px(2.)).inset_ring_color(color(ACCENT)),
            )
            .on_press(move || {
                if clickable() {
                    ui.update(|app| app.board_cursor = index);
                    ui.focus("board-grid");
                    ui.action(Action::Cell(square));
                } else if state.with(|state| state.ai_waiting) {
                    ui.update(ReversiApp::show_ai_paused_hint);
                }
            });
        let changed_from = computed(move || {
            state.with(|s| {
                s.before_move
                    .map(|before| before.cell(index))
                    .filter(|from| *from != s.cells[index].disc)
            })
        });
        let ai_placement = move || state.with(|s| s.ai_placement && s.cells[index].last);
        let face = computed(move || match changed_from.get() {
            Some(from) if from != Disc::Empty && progress.get() < 0.5 => from,
            _ => cell.with(|cell| cell.disc),
        });
        // disc must remain the first child of each cell
        let disc = disc_view(move || face.get())
            .size(move || px(disc_size.get()))
            .style_when(move || face.get() == Disc::Empty, |style| style.hidden())
            .style_with(move |style| {
                let Some(from) = changed_from.get() else {
                    return style;
                };
                let t = if from == Disc::Empty {
                    reveal.get()
                } else {
                    progress.get()
                };
                if t >= 1. {
                    return style;
                }
                if ai_placement() {
                    return style.scale(1. - (1. - t).powi(3)).opacity((t * 3.).min(1.));
                }
                if from == Disc::Empty {
                    let lift = (1. - t).powi(3);
                    style
                        .translate_y(relative(-0.06 * lift))
                        .scale(1. + 0.05 * lift)
                } else {
                    let (rise, projection) = (std::f32::consts::PI * t).sin_cos();
                    style
                        .translate_y(relative(-0.04 * rise))
                        .scale_y(projection.hypot(0.16 * rise))
                }
            });
        element = element
            .child(disc)
            .child(when(
                move || cell.with(|c| c.pv_move.is_some()),
                move || {
                    let black =
                        move || cell.with(|c| matches!(c.pv_move, Some((_, PlayerColor::Black))));
                    view()
                        .test_id("solver-pv-move")
                        .absolute()
                        .size(move || px(disc_size.get()))
                        .rounded_full()
                        .items_center()
                        .justify_center()
                        .pointer_events(PointerEvents::None)
                        .bg(move || color(if black() { BACKGROUND } else { theme::TEXT }))
                        .text_color(move || color(if black() { theme::TEXT } else { BACKGROUND }))
                        .style_when(
                            move || cell.with(|c| matches!(c.pv_move, Some((1, _)))),
                            |s| s.inset_ring(px(2.)).inset_ring_color(color(BLUE)),
                        )
                        .child(
                            text(move || {
                                cell.with(|c| {
                                    c.pv_move.map_or_else(String::new, |(n, _)| n.to_string())
                                })
                            })
                            .text_size(move || px(score_font.get()))
                            .font_weight(FontWeight::BOLD),
                        )
                },
            ))
            .child(when(preview_here, move || {
                image(move || disc_image(state.with(|state| state.position.turn.into())))
                    .test_id("move-preview")
                    .absolute()
                    .size(move || px(disc_size.get()))
                    .opacity(move || {
                        if cell.with(|cell| cell.candidate.is_some()) {
                            0.16
                        } else {
                            0.54_f32
                        }
                    })
                    .pointer_events(PointerEvents::None)
            }))
            .child(when(
                move || {
                    preview
                        .get()
                        .is_some_and(|(_, flips)| flips.contains(square))
                },
                move || {
                    view()
                        .test_id("flip-preview")
                        .absolute()
                        .inset(move || px(groove.get() / 2.))
                        .bg(rgba(0xd4ffdd27))
                        .pointer_events(PointerEvents::None)
                },
            ))
            .child(
                view()
                    .absolute()
                    .inset_0()
                    .items_center()
                    .justify_center()
                    .gap(px(2.))
                    .style_when(
                        move || cell.with(|cell| cell.candidate.is_none()),
                        |style| style.hidden(),
                    )
                    .child(
                        text(move || {
                            cell.with(|cell| {
                                cell.candidate
                                    .as_ref()
                                    .map(|candidate| candidate.label.clone())
                                    .unwrap_or_default()
                            })
                        })
                        .text_size(move || px(score_font.get()))
                        .line_height(nsh_core::LineHeight::Multiple(1.4))
                        .font_weight(FontWeight::BOLD)
                        .text_color(move || {
                            color(
                                if cell.with(|cell| {
                                    cell.candidate
                                        .as_ref()
                                        .is_some_and(|candidate| candidate.best)
                                }) {
                                    0x86efb5
                                } else {
                                    0xffffff
                                },
                            )
                        }),
                    )
                    .child(
                        search_bar(move || {
                            cell.with(|cell| {
                                cell.candidate
                                    .as_ref()
                                    .map_or(0., |candidate| candidate.progress)
                            })
                        })
                        .style_when(
                            move || {
                                state.with(|state| state.complete)
                                    || cell.with(|cell| {
                                        cell.candidate
                                            .as_ref()
                                            .is_none_or(|candidate| candidate.progress >= 1.)
                                    })
                            },
                            |style| style.hidden(),
                        ),
                    ),
            )
            .child(
                view()
                    .rounded_full()
                    .bg(rgba(0xffffff70))
                    .w(percentage(0.175))
                    .h(percentage(0.175))
                    .style_when(
                        move || {
                            preview_here()
                                || !state.with(|state| {
                                    state.show_legal
                                        && !state.show_waiting
                                        && state.cells[index].legal
                                        && state.cells[index].disc == Disc::Empty
                                        && state.cells[index].candidate.is_none()
                                })
                        },
                        |style| style.hidden(),
                    ),
            )
            .child(
                view()
                    .absolute()
                    .inset_0()
                    .items_center()
                    .justify_center()
                    .pt(px(2.))
                    .style_when(
                        move || {
                            !state.with(|state| {
                                state.show_waiting
                                    && state.cells[index].legal
                                    && state.cells[index].disc == Disc::Empty
                                    && state.cells[index].candidate.is_none()
                            })
                        },
                        |style| style.hidden(),
                    )
                    .child(search_bar(|| 0.)),
            )
            .child(when(
                move || cell.with(|c| c.last),
                move || {
                    view()
                        .test_id("last-move-ring")
                        .absolute()
                        .rounded_full()
                        .w(percentage(0.88))
                        .h(percentage(0.88))
                        .border(move || ring.get())
                        .pointer_events(PointerEvents::None)
                        .style_with(move |style| {
                            if state.with(|s| s.pv.is_some()) {
                                return style.border_color(color(BLUE));
                            }
                            let style = style.border_color(color(LAST_MOVE));
                            let t = progress.get();
                            if t >= 1. {
                                return style;
                            }
                            let intensity = (std::f32::consts::PI * t).sin().powi(2);
                            style
                                .opacity(1. - (1. - reveal.get()).powi(2))
                                .shadow([BoxShadow {
                                    blur: px(5.),
                                    spread: px(0.5),
                                    color: color(LAST_MOVE).opacity(0.65 * intensity).into(),
                                    ..BoxShadow::default()
                                }])
                        })
                },
            ))
            .child(when(
                move || searching.get() && cell.with(|c| c.legal) && state.with(|s| s.pv.is_none()),
                move || {
                    let active = computed(move || cell.with(|c| c.thinking));
                    thinking_candidate(cell_side, pulse, active)
                },
            ))
            .child(when(
                move || ai_placement() && glow.get() > 0.,
                move || {
                    thinking(cell_side, pulse)
                        .test_id("ai-landing")
                        .scale(move || glow.get())
                        .opacity(move || glow.get())
                },
            ))
            .child(when(
                move || cell.with(|cell| cell.legal && !cell.thinking && cell.trail.is_some()),
                move || {
                    view()
                        .rounded_full()
                        .bg(color(AI_COLOR))
                        .size(move || layout_px(cell_side.get() * 0.16))
                        .opacity(move || {
                            0.7 - cell.with(|cell| cell.trail.unwrap_or(0)) as f32 * 0.15
                        })
                },
            ));
        cells = cells.child(element);
    }
    board = board.child(cells);
    let cell_fraction = 1. / TOTAL_SIZE;
    let label_offset = (RIM_CELLS - 0.50) / TOTAL_SIZE;
    let label_span = 0.3 / TOTAL_SIZE;
    for (index, (column, row)) in ["A", "B", "C", "D", "E", "F", "G", "H"]
        .into_iter()
        .zip(["1", "2", "3", "4", "5", "6", "7", "8"])
        .enumerate()
    {
        let offset = (RIM_CELLS + index as f32) / TOTAL_SIZE;
        board = board
            .child(
                board_label()
                    .left(percentage(offset))
                    .top(percentage(label_offset))
                    .w(percentage(cell_fraction))
                    .h(percentage(label_span))
                    .child(
                        text(column)
                            .font_family("Noto Sans")
                            .text_size(move || px(label_font.get()))
                            .line_height(move || px(label_font.get())),
                    ),
            )
            .child(
                board_label()
                    .left(percentage(label_offset))
                    .top(percentage(offset))
                    .w(percentage(label_span))
                    .h(percentage(cell_fraction))
                    .child(
                        text(row)
                            .font_family("Noto Sans")
                            .text_size(move || px(label_font.get()))
                            .line_height(move || px(label_font.get())),
                    ),
            );
    }
    board.child(when(
        move || state.with(|s| s.pv.is_some()),
        move || {
            view()
                .test_id("pv-preview")
                .absolute()
                .bottom_0()
                .w_full()
                .h(percentage(frame_inset))
                .items_center()
                .justify_center()
                .text_color(color(BLUE))
                .text_size(px(12.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(text(move || {
                    state.with(|s| {
                        s.pv.map_or_else(String::new, |(ply, square)| {
                            tr!(
                                "pv_preview",
                                ply = ply + 1,
                                square = square.to_string().to_uppercase()
                            )
                            .to_string()
                        })
                    })
                }))
        },
    ))
}

pub(super) fn board_key(ui: Ui, key: &str) -> bool {
    let index = ui.read(|app| app.board_cursor);
    if let Some(next) = move_board_cursor(index, key) {
        ui.update(|app| app.board_cursor = next);
        true
    } else if matches!(key, "enter" | "space") {
        let state = ui.read(presentation);
        if state.playable && state.cells[index].legal {
            let square = Square::from_u8(index as u8).expect("board cursor is a valid square");
            ui.action(Action::Cell(square));
        } else if state.ai_waiting {
            ui.update(ReversiApp::show_ai_paused_hint);
        }
        true
    } else {
        false
    }
}

pub(super) fn disc_view(face: impl Fn() -> Disc + 'static) -> View {
    view()
        .relative()
        .flex_shrink_0()
        .rounded_full()
        .shadow([
            BoxShadow {
                offset_y: px(1.),
                blur: px(1.8),
                color: color(0x000000).opacity(0.42).into(),
                ..BoxShadow::default()
            },
            BoxShadow {
                offset_x: px(1.4),
                offset_y: px(2.6),
                blur: px(4.5),
                spread: px(-0.8),
                color: color(0x000000).opacity(0.36).into(),
                ..BoxShadow::default()
            },
        ])
        .child(
            image(move || disc_image(face()))
                .absolute()
                .inset_0()
                .size_full()
                .object_fit(ResizeMode::Stretch),
        )
}

fn disc_image(disc: Disc) -> ImageSrc {
    assets::image(if disc == Disc::Black {
        "board/disc-black.png"
    } else {
        "board/disc-white.png"
    })
}

fn board_label() -> View {
    view()
        .absolute()
        .items_center()
        .justify_center()
        .text_color(color(0xaeb6c2))
}

// The search owns the clock so switching squares never restarts the pulse.
pub(super) fn thinking_pulse(searching: Memo<bool>) -> AnimatedValue {
    let pulse = animated_value(0.);
    let breath = Animation::sequence([
        Animation::timing(&pulse, 1., Timing::new(900., Easing::EaseInOut)),
        Animation::timing(&pulse, 0., Timing::new(900., Easing::EaseInOut)),
    ])
    .looped(None);
    let running = breath.clone();
    effect(move || {
        running.stop();
        if reduce_motion() {
            pulse.set(1.);
        } else if searching.get() {
            pulse.set(0.);
            drop(running.start());
        }
    });
    cleanup(move || breath.stop());
    pulse
}

pub(super) fn thinking_candidate(
    side: Memo<f32>,
    pulse: AnimatedValue,
    active: Memo<bool>,
) -> impl IntoElement {
    let visible = signal(false);
    let opacity = animated_value(0.);
    effect(move || {
        let on = active.get();
        if reduce_motion() {
            visible.set(on);
            opacity.set(if on { 1. } else { 0. });
        } else if on {
            visible.set(true);
            drop(opacity.timing(1., 120., Easing::EaseOut));
        } else if visible.get_untracked() {
            let fade = opacity.timing(0., 250., Easing::EaseOut);
            spawn(async move {
                if fade.await && !active.get_untracked() {
                    visible.set(false);
                }
            });
        }
    });
    when(
        move || visible.get(),
        move || {
            thinking(side, pulse)
                .test_id("thinking")
                .bind_opacity(&opacity)
        },
    )
}

fn thinking(cell_side: Memo<f32>, pulse: AnimatedValue) -> View {
    // Round one square so the halo and its core stay concentric.
    view()
        .absolute()
        .size(move || layout_px(cell_side.get() * 0.94))
        .pointer_events(PointerEvents::None)
        .child(
            view()
                .absolute()
                .inset_0()
                .bg_radial()
                .gradient_from(rgba(0xabfaffef))
                .gradient_via(rgba(0x64ebff70))
                .gradient_via_position(percentage(0.30))
                .gradient_to(rgba(0x64ebff00))
                .gradient_to_position(percentage(0.70))
                .bind_scale(&pulse.interpolate(&[0., 1.], &[0.72, 1.]))
                .bind_opacity(&pulse.interpolate(&[0., 1.], &[0.55, 1.])),
        )
        .child(
            view()
                .absolute()
                .inset(move || layout_px(cell_side.get() * 0.35))
                .rounded_full()
                .bg(color(0xb5faff))
                .bind_scale(&pulse.interpolate(&[0., 1.], &[0.84, 1.]))
                .bind_opacity(&pulse.interpolate(&[0., 1.], &[0.8, 1.])),
        )
}

fn candidate_progress(candidate: &Progress) -> f32 {
    if candidate.is_endgame {
        (candidate.selectivity.probability() as f32 / 100.).clamp(0., 1.)
    } else if candidate.target_depth == 0 {
        1.
    } else {
        (candidate.depth as f32 / candidate.target_depth as f32).min(1.)
    }
}

fn search_bar(progress: impl Fn() -> f32 + 'static) -> View {
    view()
        .w(percentage(0.7))
        .h(px(4.))
        .rounded_full()
        .overflow_hidden()
        .bg(color(0x000000).opacity(102. / 255.))
        .child(
            view()
                .h_full()
                .w(move || percentage(progress()))
                .rounded_full()
                .bg(color(BLUE)),
        )
}

impl ReversiApp {
    pub(super) fn show_ai_paused_hint(&mut self) {
        if let Some(label) = self.ai_resume_label() {
            self.notification.show(
                tr!("waiting_for_ai").to_string(),
                tr!("ai_paused_hint", action = label).to_string(),
                "bot.svg",
                Instant::now() + Duration::from_secs(3),
            );
        }
    }
}
