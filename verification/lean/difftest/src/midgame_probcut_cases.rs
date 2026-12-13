use std::io::{self, Write};

use crate::probcut::{self, MidgameNodeFeatures, MidgameWindow, Selectivity};
use crate::score::{DiscScore, Score};
use crate::search::Depth;

fn write_window(
    out: &mut impl Write,
    depth: Depth,
    beta: Score,
    margins: (f64, f64),
) -> io::Result<()> {
    let (verification, screen) = margins;
    let window = MidgameWindow::from_scaled_margins(beta, verification, screen);
    writeln!(
        out,
        "{depth} {} {} {} {} {} {} {} {}",
        probcut::probcut_depth(depth),
        beta.value(),
        verification.to_bits(),
        screen.to_bits(),
        verification.ceil() as i32,
        screen.floor() as i32,
        window.pc_beta.value(),
        window.screen_beta.value(),
    )
}

pub fn write_cases(out: &mut impl Write) -> io::Result<()> {
    let betas = [
        -Score::INF + 1,
        Score::MIN,
        Score::from_raw(-8289),
        Score::ZERO,
        Score::from_raw(5473),
        Score::MAX - 1,
        Score::MAX,
        Score::INF,
    ];
    for ply in (0..60).step_by(3) {
        for depth in [4, 5, 8, 12, 16, 20, 30, 59] {
            for selectivity in [Selectivity::Mid, Selectivity::Level1, Selectivity::Level4] {
                for cut_node in [false, true] {
                    let margins = MidgameWindow::scaled_margins(ply, depth, selectivity, cut_node);
                    for beta in betas {
                        write_window(out, depth, beta, margins)?;
                        let window = probcut::midgame_probcut_window(
                            ply,
                            depth,
                            selectivity,
                            cut_node,
                            beta,
                        );
                        writeln!(
                            out,
                            "fast {} {} {} {}",
                            u8::from(cut_node),
                            beta.value(),
                            probcut::midgame_fast_screen_floor(cut_node, beta).value(),
                            window.screen_beta.value(),
                        )?;
                    }
                    let feat = MidgameNodeFeatures {
                        total_mobility: 14,
                        empty_corners: 3,
                        exposed_x: 1,
                    };
                    let feat_margins = MidgameWindow::scaled_margins_with_features(
                        ply,
                        depth,
                        selectivity,
                        cut_node,
                        Score::ZERO,
                        Score::from_disc_diff(DiscScore::new(8)),
                        feat,
                    );
                    for beta in betas {
                        write_window(out, depth, beta, feat_margins)?;
                    }
                }
            }
        }
    }

    let verification_margins = [
        -0.0,
        f64::from_bits(1),
        1.0f64.next_down(),
        1.0,
        1.0f64.next_up(),
        f64::from(i32::MAX).next_down(),
        f64::from(i32::MAX),
        f64::from(i32::MAX).next_up(),
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
    ];
    let screen_margins = [
        f64::NEG_INFINITY,
        f64::from(i32::MIN).next_down(),
        f64::from(i32::MIN),
        f64::from(i32::MIN).next_up(),
        (-1.0f64).next_down(),
        -1.0,
        (-1.0f64).next_up(),
        -f64::from_bits(1),
        -0.0,
        0.0,
        1.0f64.next_down(),
        1.0,
        1.0f64.next_up(),
        f64::from(i32::MAX).next_up(),
        f64::INFINITY,
        -f64::NAN,
    ];
    for beta in betas {
        for verification in verification_margins {
            for screen in screen_margins {
                write_window(out, Depth::MAX, beta, (verification, screen))?;
            }
        }
    }
    Ok(())
}
