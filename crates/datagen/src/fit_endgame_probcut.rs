//! Fits the compact 4-parameter endgame ProbCut [`VerifyModel`] from [`TraceRow`] samples.
//!
//! - Verification ([`VerifyModel`]): `exact − score` fitted on attempts with
//!   `0 ≤ score − beta ≤` [`VERIFY_FIT_T_MAX`] using a hybrid asymmetric
//!   Student-t (`nu = 6`) + tail-weighted binary cross-entropy loss with the
//!   shared board-volatility prior [`VOLATILITY`].
//! - Screen margins: upper quantiles of `score − s0` at [`SCREEN_RATES`], one
//!   per node type (`[all_node, cut_node]`).
//!
//! Games in [`HOLDOUT_FOLD`] never enter the fit. The engine's decisions are
//! replayed on them and, with `--validate`, on a separate trace.

use std::path::Path;

use reversi_core::{
    eval::{EVAL_FILE_NAME, EVAL_SM_FILE_NAME, EvalMode},
    probcut::{
        ENDGAME_LEVELS, SCREEN_RATES, VERIFY_DEPTH, VERIFY_FIT_T_MAX, VOLATILITY, VerifyModel,
        endgame_tail_multiplier, uses_small_network,
    },
};

use crate::endgame_probcut::{self, TraceRow};
use crate::probcut::{HOLDOUT_FOLD, game_fold};

/// Minimum number of filtered fitting rows required to fit a 4-parameter model.
const MIN_FIT_SAMPLES: usize = 4;

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Fits the model of the small network (`small`) or the main network from
/// `input` and prints the Rust block; with `validate`, also replays the
/// engine's decisions on an `endgame-trace` file.
pub(crate) fn execute(input: &Path, validate: Option<&Path>, small: bool) -> anyhow::Result<()> {
    let eval_mode = if small {
        EvalMode::Small
    } else {
        EvalMode::Main
    };
    let read_rows = |path| -> anyhow::Result<Vec<TraceRow>> {
        let mut rows = endgame_probcut::read_trace_rows(path)?;
        rows.retain(|r| uses_small_network(r.empties) == small);
        Ok(rows)
    };
    let rows = read_rows(input)?;
    let (model, screen, holdout_rows) = fit_from_rows(&rows)?;

    if !holdout_rows.is_empty() {
        eprintln!("\n=== decisions replayed on the held-out games ===");
        replay(&model, &screen, &holdout_rows);
    }
    if let Some(validate) = validate {
        eprintln!("\n=== decisions replayed on the validation trace ===");
        let trace_rows = read_rows(validate)?;
        replay(&model, &screen, &trace_rows.iter().collect::<Vec<_>>());
    }
    emit(&model, &screen, eval_mode);
    Ok(())
}

fn fit_from_rows(rows: &[TraceRow]) -> anyhow::Result<(VerifyModel, [f64; 2], Vec<&TraceRow>)> {
    let (fit_rows, holdout_rows): (Vec<&TraceRow>, Vec<&TraceRow>) =
        rows.iter().partition(|r| game_fold(r.game) != HOLDOUT_FOLD);
    eprintln!(
        "{} rows: {} for fitting, {} held out",
        rows.len(),
        fit_rows.len(),
        holdout_rows.len()
    );

    anyhow::ensure!(!fit_rows.is_empty(), "no samples in the fitting folds");

    let mut screen = [0.0; 2];
    for (cut_node, margin) in screen.iter_mut().enumerate() {
        let mut gaps: Vec<f64> = fit_rows
            .iter()
            .filter(|r| usize::from(r.cut_node) == cut_node)
            .map(|r| r.score - r.eval)
            .collect();
        anyhow::ensure!(
            !gaps.is_empty(),
            "no samples with cut_node={cut_node} in the fitting folds"
        );
        gaps.sort_by(f64::total_cmp);
        let idx =
            (((1.0 - SCREEN_RATES[cut_node]) * gaps.len() as f64) as usize).min(gaps.len() - 1);
        *margin = gaps[idx];
    }
    let model = fit_verify(&fit_rows)?;
    Ok((model, screen, holdout_rows))
}

fn fit_verify(rows: &[&TraceRow]) -> anyhow::Result<VerifyModel> {
    struct Sample {
        u: f64,
        d0_pos: f64,
        vol_ln: f64,
        score: f64,
        exact: f64,
        beta: f64,
        wrong: f64,
    }

    let samples: Vec<Sample> = rows
        .iter()
        .copied()
        .filter(|r| (0.0..=VERIFY_FIT_T_MAX).contains(&(r.score - r.beta)))
        .map(|r| {
            let u = (r.beta * (1.0 / 32.0)).clamp(-2.0, 2.0);
            let d0_pos = ((r.eval - r.beta) * (1.0 / 16.0)).clamp(0.0, 1.0);
            let mob = r.features.total_mobility as f64 * 0.05;
            let ecorn = r.features.empty_corners as f64 * 0.25;
            let vol_ln = (VOLATILITY[0] * mob + VOLATILITY[1] * ecorn + VOLATILITY[2] * u * u)
                .clamp(-1.5, 1.5);
            Sample {
                u,
                d0_pos,
                vol_ln,
                score: r.score,
                exact: r.exact,
                beta: r.beta,
                wrong: f64::from(u8::from(r.exact < r.beta)),
            }
        })
        .collect();
    anyhow::ensure!(
        !samples.is_empty(),
        "no fitting samples with 0 <= score - beta <= {VERIFY_FIT_T_MAX}"
    );
    anyhow::ensure!(
        samples.len() >= MIN_FIT_SAMPLES,
        "insufficient fitting samples: need at least {MIN_FIT_SAMPLES}, got {}",
        samples.len()
    );

    let mut mean = [0.0; 3];
    let mut ln_sigma0 = 1.4_f64;
    let mut m = [0.0; 4];
    let mut v = [0.0; 4];
    let inv_n = 1.0 / samples.len() as f64;
    let nu = 6.0;

    for step in 1..=1500usize {
        let mut g = [0.0; 4];
        for s in &samples {
            let muv = mean[0] + mean[1] * s.u + mean[2] * s.d0_pos;
            let lsv = (ln_sigma0 + s.vol_ln).clamp(0.0, 2.5);
            let inv_sig = (-lsv).exp();

            let r_std = (s.exact - s.score - muv) * inv_sig;
            let asym = if r_std < 0.0 { 1.8 } else { 1.0 };
            let factor = (nu + 1.0) / (nu + r_std * r_std);
            let mut d_mu = asym * (-factor * r_std * inv_sig);
            let mut d_ls = asym * (1.0 - factor * r_std * r_std);

            let z = ((s.beta - (s.score + muv)) * inv_sig).clamp(-25.0, 25.0);
            let prob = sigmoid(z);
            let w_fp = if s.wrong > 0.5 && z < 0.0 { 6.0 } else { 1.0 };
            let d_z = 2.0 * w_fp * (prob - s.wrong);
            d_mu += d_z * (-inv_sig);
            d_ls += d_z * (-z);

            d_mu *= inv_n;
            d_ls *= inv_n;
            g[0] += d_mu;
            g[1] += d_mu * s.u;
            g[2] += d_mu * s.d0_pos;
            g[3] += d_ls;
        }
        g[1] += 1e-3 * mean[1];
        g[2] += 1e-3 * mean[2];

        let lr = if step < 400 {
            0.03
        } else if step < 1000 {
            0.01
        } else {
            0.002
        };
        let b1 = 1.0 - 0.9_f64.powi(step as i32);
        let b2 = 1.0 - 0.999_f64.powi(step as i32);
        for k in 0..4 {
            m[k] = 0.9 * m[k] + 0.1 * g[k];
            v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k];
            let upd = lr * (m[k] / b1) / ((v[k] / b2).sqrt() + 1e-8);
            if k < 3 {
                mean[k] -= upd;
            } else {
                ln_sigma0 -= upd;
            }
        }
    }

    Ok(VerifyModel {
        mean,
        sigma0: ln_sigma0.exp(),
    })
}

/// Replays the cut decisions (screen and verification) of every level on
/// `rows`, and prints attempts, cuts, and wrong cuts per level.
fn replay(model: &VerifyModel, screen: &[f64; 2], rows: &[&TraceRow]) {
    eprintln!("  level  attempts     cuts  wrong");
    for level in ENDGAME_LEVELS {
        let (mut cuts, mut wrong) = (0, 0);
        for r in rows {
            let w = endgame_tail_multiplier(level, r.empties);
            let margin = model.margin(r.beta, r.eval, r.features, w);
            let screened = r.eval >= r.beta + margin - screen[usize::from(r.cut_node)];
            if screened && r.score >= r.beta + margin {
                cuts += 1;
                wrong += usize::from(r.exact < r.beta);
            }
        }
        eprintln!(
            "  {:>5} {:>9} {cuts:>8} {wrong:>6}",
            level.as_u8(),
            rows.len()
        );
    }
}

fn emit(model: &VerifyModel, screen: &[f64; 2], eval_mode: EvalMode) {
    let (flag, network, weights_name, weights, suffix) = match eval_mode {
        EvalMode::Main => ("", "Main", "ENDGAME_PROBCUT_WEIGHTS", EVAL_FILE_NAME, ""),
        EvalMode::Small => (
            " --small",
            "Small",
            "ENDGAME_PROBCUT_SMALL_WEIGHTS",
            EVAL_SM_FILE_NAME,
            "_SMALL",
        ),
    };
    println!("// Generated by `datagen fit-endgame-probcut{flag}`.");
    println!("/// {network}-network weights the endgame model was fitted against.");
    println!("pub const {weights_name}: &str = \"{weights}\";");
    println!();
    println!("/// {network}-network depth-{VERIFY_DEPTH} verification model.");
    println!("const ENDGAME_VERIFY_MODEL{suffix}: VerifyModel = VerifyModel {{");
    println!("    mean: {},", coefficients(&model.mean));
    println!("    sigma0: {:.6},", model.sigma0);
    println!("}};");
    println!();
    println!(
        "// Empirical s{VERIFY_DEPTH} − s0 screen quantiles at SCREEN_RATES: {}",
        coefficients(screen)
    );
}

fn coefficients(values: &[f64]) -> String {
    let values: Vec<_> = values.iter().map(|v| format!("{v:.6}")).collect();
    format!("[{}]", values.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use reversi_core::probcut::EndgameNodeFeatures;

    #[test]
    fn fit_from_rows_rejects_missing_samples_in_fitting_folds() {
        let fit_game = (0..).find(|&game| game_fold(game) != HOLDOUT_FOLD).unwrap();
        let held_game = (0..).find(|&game| game_fold(game) == HOLDOUT_FOLD).unwrap();
        let row = |game, cut_node| TraceRow {
            game,
            empties: 20,
            eval: 0.0,
            score: 0.0,
            exact: -1.0,
            beta: 0.0,
            cut_node,
            features: EndgameNodeFeatures::default(),
        };
        for (rows, message) in [
            (vec![], "no samples in the fitting folds"),
            (
                vec![row(held_game, false)],
                "no samples in the fitting folds",
            ),
            (vec![row(fit_game, false)], "no samples with cut_node=1"),
            (vec![row(fit_game, true)], "no samples with cut_node=0"),
            (
                vec![row(fit_game, false), row(held_game, true)],
                "no samples with cut_node=1",
            ),
        ] {
            let error = fit_from_rows(&rows).unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    fn fitting_rows() -> Vec<TraceRow> {
        let mut rows = Vec::new();
        for empties in [14, 15, 18, 19] {
            for beta in [-16.0, 0.0, 16.0] {
                for gap in [-8.0, 0.0, 8.0] {
                    for cut_node in [false, true] {
                        for residual in [-2.0, 2.0] {
                            rows.push(TraceRow {
                                game: 0,
                                empties,
                                eval: beta + gap,
                                score: beta + 1.0,
                                exact: beta + 1.0 + residual,
                                beta,
                                cut_node,
                                features: EndgameNodeFeatures {
                                    total_mobility: 12,
                                    empty_corners: 2,
                                },
                            });
                        }
                    }
                }
            }
        }
        rows
    }

    #[test]
    fn fit_verify_produces_finite_positive_scale() {
        let rows = fitting_rows();
        let model = fit_verify(&rows.iter().collect::<Vec<_>>()).unwrap();
        assert!(model.sigma0.is_finite() && model.sigma0 > 0.0);
        for c in model.mean {
            assert!(c.is_finite(), "non-finite coefficient: {c}");
        }
    }

    #[test]
    fn fit_verify_rejects_too_few_and_filtered_samples() {
        let mut rows = fitting_rows();
        let error = fit_verify(&rows[..2].iter().collect::<Vec<_>>())
            .err()
            .unwrap();
        assert!(error.to_string().contains("insufficient fitting samples"));

        for row in &mut rows {
            row.score = row.beta - 1.0;
        }
        let error = fit_verify(&rows.iter().collect::<Vec<_>>()).err().unwrap();
        assert!(error.to_string().contains("no fitting samples with"));
    }
}
