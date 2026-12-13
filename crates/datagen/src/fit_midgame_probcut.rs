//! Fits the compact 11-parameter midgame ProbCut [`MidgameVerifyModel`] from
//! [`MidgameTraceRow`] samples.
//!
//! - Verification ([`MidgameVerifyModel`]): `deep − verify` fitted on attempts
//!   with `0 ≤ verify − beta ≤` [`MIDGAME_VERIFY_FIT_T_MAX`] using the same
//!   hybrid asymmetric Student-t (`nu = 6`) + tail-weighted binary cross-entropy
//!   loss as endgame ProbCut (`fit_endgame_probcut`).
//! - Screen margins: empirical upper quantiles of `verify − s0` at
//!   [`MIDGAME_SCREEN_RATES`] (on `probcut_depth(depth) > 0`), one per node type
//!   (`[all_node, cut_node]`).
//!
//! Games in [`HOLDOUT_FOLD`] never enter the fit. Cut decisions are replayed on
//! them and, with `--validate`, on a separate trace.

use std::path::Path;

use reversi_core::{
    constants::INITIAL_EMPTY_COUNT,
    eval::EVAL_FILE_NAME,
    probcut::{
        MIDGAME_NUM_MEAN_FEATURES, MIDGAME_NUM_SIGMA_FEATURES, MIDGAME_SCREEN_RATES,
        MIDGAME_VERIFY_FIT_T_MAX, MidgameVerifyModel, Selectivity, midgame_tail_multiplier,
        probcut_depth,
    },
};

use crate::midgame_probcut::{self, MidgameTraceRow};
use crate::probcut::{HOLDOUT_FOLD, game_fold};

/// Minimum number of filtered fitting rows required to fit an 11-parameter model.
const MIN_FIT_SAMPLES: usize = MIDGAME_NUM_MEAN_FEATURES + MIDGAME_NUM_SIGMA_FEATURES;

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

fn dot<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Fits the midgame verification model from `input` and prints the Rust block;
/// with `validate`, also replays cut decisions on another `midgame-trace` file.
pub(crate) fn execute(input: &Path, validate: Option<&Path>) -> anyhow::Result<()> {
    let rows = midgame_probcut::read_trace_rows(input)?;
    let (model, screen, holdout_rows) = fit_from_rows(&rows)?;

    if !holdout_rows.is_empty() {
        eprintln!("\n=== decisions replayed on the held-out games ===");
        replay(&model, &screen, &holdout_rows);
    }
    if let Some(validate) = validate {
        eprintln!("\n=== decisions replayed on the validation trace ===");
        let trace_rows = midgame_probcut::read_trace_rows(validate)?;
        replay(&model, &screen, &trace_rows.iter().collect::<Vec<_>>());
    }
    emit(&model, &screen);
    Ok(())
}

fn fit_from_rows(
    rows: &[MidgameTraceRow],
) -> anyhow::Result<(MidgameVerifyModel, [f64; 2], Vec<&MidgameTraceRow>)> {
    let (fit_rows, holdout_rows): (Vec<&MidgameTraceRow>, Vec<&MidgameTraceRow>) =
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
            .filter(|r| usize::from(r.cut_node) == cut_node && probcut_depth(r.depth) > 0)
            .map(|r| r.score - r.eval)
            .collect();
        anyhow::ensure!(
            !gaps.is_empty(),
            "no verified samples with cut_node={cut_node} in the fitting folds"
        );
        gaps.sort_by(f64::total_cmp);
        let idx = (((1.0 - MIDGAME_SCREEN_RATES[cut_node]) * gaps.len() as f64) as usize)
            .min(gaps.len() - 1);
        *margin = gaps[idx];
    }
    let model = fit_verify(&fit_rows)?;
    Ok((model, screen, holdout_rows))
}

fn fit_verify(rows: &[&MidgameTraceRow]) -> anyhow::Result<MidgameVerifyModel> {
    struct Sample {
        xm: [f64; MIDGAME_NUM_MEAN_FEATURES],
        xs: [f64; MIDGAME_NUM_SIGMA_FEATURES],
        score: f64,
        deep: f64,
        beta: f64,
        wrong: f64,
    }

    let samples: Vec<Sample> = rows
        .iter()
        .copied()
        .filter(|r| (0.0..=MIDGAME_VERIFY_FIT_T_MAX).contains(&(r.score - r.beta)))
        .map(|r| {
            let (xm, xs) = MidgameVerifyModel::features(
                r.ply, r.depth, r.cut_node, r.beta, r.eval, r.features,
            );
            Sample {
                xm,
                xs,
                score: r.score,
                deep: r.deep,
                beta: r.beta,
                wrong: f64::from(u8::from(r.deep < r.beta)),
            }
        })
        .collect();
    anyhow::ensure!(
        !samples.is_empty(),
        "no fitting samples with 0 <= score - beta <= {MIDGAME_VERIFY_FIT_T_MAX}"
    );
    anyhow::ensure!(
        samples.len() >= MIN_FIT_SAMPLES,
        "insufficient fitting samples: need at least {MIN_FIT_SAMPLES}, got {}",
        samples.len()
    );

    let mut mean = [0.0; MIDGAME_NUM_MEAN_FEATURES];
    let mut ln_sigma = [0.0; MIDGAME_NUM_SIGMA_FEATURES];
    ln_sigma[0] = 1.1;

    let mut mm = [0.0; MIDGAME_NUM_MEAN_FEATURES];
    let mut vm = [0.0; MIDGAME_NUM_MEAN_FEATURES];
    let mut ms = [0.0; MIDGAME_NUM_SIGMA_FEATURES];
    let mut vs = [0.0; MIDGAME_NUM_SIGMA_FEATURES];
    let inv_n = 1.0 / samples.len() as f64;
    let nu = 6.0;

    for step in 1..=2000usize {
        let mut gm = [0.0; MIDGAME_NUM_MEAN_FEATURES];
        let mut gs = [0.0; MIDGAME_NUM_SIGMA_FEATURES];
        for s in &samples {
            let muv = dot(&mean, &s.xm);
            let lsv = dot(&ln_sigma, &s.xs).clamp(-0.5, 2.5);
            let inv_sig = (-lsv).exp();

            let r_std = (s.deep - s.score - muv) * inv_sig;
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
            for j in 0..MIDGAME_NUM_MEAN_FEATURES {
                gm[j] += d_mu * s.xm[j];
            }
            for j in 0..MIDGAME_NUM_SIGMA_FEATURES {
                gs[j] += d_ls * s.xs[j];
            }
        }
        for j in 1..MIDGAME_NUM_MEAN_FEATURES {
            gm[j] += 1e-3 * mean[j];
        }
        for j in 1..MIDGAME_NUM_SIGMA_FEATURES {
            gs[j] += 1e-3 * ln_sigma[j];
        }

        let lr = if step < 500 {
            0.03
        } else if step < 1200 {
            0.01
        } else {
            0.002
        };
        let b1 = 1.0 - 0.9_f64.powi(step as i32);
        let b2 = 1.0 - 0.999_f64.powi(step as i32);
        for j in 0..MIDGAME_NUM_MEAN_FEATURES {
            mm[j] = 0.9 * mm[j] + 0.1 * gm[j];
            vm[j] = 0.999 * vm[j] + 0.001 * gm[j] * gm[j];
            mean[j] -= lr * (mm[j] / b1) / ((vm[j] / b2).sqrt() + 1e-8);
        }
        for j in 0..MIDGAME_NUM_SIGMA_FEATURES {
            ms[j] = 0.9 * ms[j] + 0.1 * gs[j];
            vs[j] = 0.999 * vs[j] + 0.001 * gs[j] * gs[j];
            ln_sigma[j] -= lr * (ms[j] / b1) / ((vs[j] / b2).sqrt() + 1e-8);
        }
    }

    Ok(MidgameVerifyModel { mean, ln_sigma })
}

fn replay(model: &MidgameVerifyModel, screen: &[f64; 2], rows: &[&MidgameTraceRow]) {
    type Band = (&'static str, fn(&MidgameTraceRow) -> bool);

    eprintln!("  band      attempts     cuts   wrong  wrong%  loss/node");
    let bands: [Band; 8] = [
        ("all", |_| true),
        ("d4-5", |r| r.depth <= 5),
        ("d6-8", |r| (6..=8).contains(&r.depth)),
        ("d9-11", |r| (9..=11).contains(&r.depth)),
        ("d12+", |r| r.depth >= 12),
        ("rem<=7", |r| {
            INITIAL_EMPTY_COUNT
                .saturating_sub(r.ply)
                .saturating_sub(r.depth as usize)
                <= 7
        }),
        ("cut=0", |r| !r.cut_node),
        ("cut=1", |r| r.cut_node),
    ];
    for (name, pred) in bands {
        let (mut attempts, mut cuts, mut wrong) = (0usize, 0usize, 0usize);
        let mut loss = 0.0;
        for &r in rows {
            if !pred(r) {
                continue;
            }
            attempts += 1;
            let w = midgame_tail_multiplier(Selectivity::Mid);
            let margin = model.margin(r.ply, r.depth, r.cut_node, r.beta, r.eval, r.features, w);
            let cut = if probcut_depth(r.depth) == 0 {
                r.eval >= r.beta + margin
            } else {
                let screened = r.eval >= r.beta + margin - screen[usize::from(r.cut_node)];
                screened && r.score >= r.beta + margin
            };
            if cut {
                cuts += 1;
                if r.deep < r.beta {
                    wrong += 1;
                    loss += r.beta - r.deep;
                }
            }
        }
        if attempts > 0 {
            let wrong_pct = if cuts > 0 {
                100.0 * wrong as f64 / cuts as f64
            } else {
                0.0
            };
            eprintln!(
                "  {name:<8} {attempts:>9} {cuts:>8} {wrong:>7} {wrong_pct:>6.2}%  {:>9.5}",
                loss / attempts as f64
            );
        }
    }
}

fn emit(model: &MidgameVerifyModel, screen: &[f64; 2]) {
    println!("// Generated by `datagen fit-midgame-probcut`.");
    println!("/// Main-network weights the midgame model was fitted against.");
    println!("pub const MIDGAME_PROBCUT_WEIGHTS: &str = \"{EVAL_FILE_NAME}\";");
    println!();
    println!("/// Midgame verification model at `probcut_depth(depth) = 2 * (depth / 6)`.");
    println!("const MIDGAME_VERIFY_MODEL: MidgameVerifyModel = MidgameVerifyModel {{");
    println!("    mean: {},", coefficients(&model.mean));
    println!("    ln_sigma: {},", coefficients(&model.ln_sigma));
    println!("}};");
    println!();
    println!(
        "// Empirical verify − s0 screen quantiles at MIDGAME_SCREEN_RATES: {}",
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
    use reversi_core::probcut::MidgameNodeFeatures;

    #[test]
    fn fit_from_rows_rejects_missing_samples_in_fitting_folds() {
        let fit_game = (0..).find(|&game| game_fold(game) != HOLDOUT_FOLD).unwrap();
        let held_game = (0..).find(|&game| game_fold(game) == HOLDOUT_FOLD).unwrap();
        let row = |game, cut_node| MidgameTraceRow {
            game,
            ply: 24,
            depth: 8,
            eval: 0.0,
            score: 1.0,
            deep: 0.0,
            beta: 0.0,
            cut_node,
            features: MidgameNodeFeatures::default(),
        };
        for (rows, message) in [
            (vec![], "no samples in the fitting folds"),
            (
                vec![row(held_game, false)],
                "no samples in the fitting folds",
            ),
            (
                vec![row(fit_game, false)],
                "no verified samples with cut_node=1",
            ),
            (
                vec![row(fit_game, true)],
                "no verified samples with cut_node=0",
            ),
            (
                vec![row(fit_game, false), row(held_game, true)],
                "no verified samples with cut_node=1",
            ),
        ] {
            let error = fit_from_rows(&rows).unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    fn fitting_rows() -> Vec<MidgameTraceRow> {
        let mut rows = Vec::new();
        for ply in [16, 28, 40] {
            for depth in [4, 7, 10, 12] {
                for cut_node in [false, true] {
                    for residual in [-2.0, 2.0] {
                        rows.push(MidgameTraceRow {
                            game: 0,
                            ply,
                            depth,
                            eval: 0.5,
                            score: 1.5,
                            deep: 1.5 + residual,
                            beta: 0.0,
                            cut_node,
                            features: MidgameNodeFeatures::default(),
                        });
                    }
                }
            }
        }
        rows
    }

    #[test]
    fn fit_verify_produces_finite_coefficients() {
        let rows = fitting_rows();
        let model = fit_verify(&rows.iter().collect::<Vec<_>>()).unwrap();
        for c in model.mean {
            assert!(c.is_finite(), "non-finite mean coefficient: {c}");
        }
        for c in model.ln_sigma {
            assert!(c.is_finite(), "non-finite ln_sigma coefficient: {c}");
        }
    }

    #[test]
    fn fit_verify_rejects_too_few_and_filtered_samples() {
        let mut rows = fitting_rows();
        let error = fit_verify(&rows[..4].iter().collect::<Vec<_>>())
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
