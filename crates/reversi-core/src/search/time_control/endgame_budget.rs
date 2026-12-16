const BASE_EMPTIES: i32 = 30;
const HANDOFF_CURVES: [(f64, f64); 4] = [
    (5.800, 1.150),
    (7.244, 1.125),
    (5.729, 1.030),
    (7.000, 1.100),
];
const DIRECT_CURVES: [(f64, f64); 4] = [
    (1.512, 1.114),
    (1.517, 1.107),
    (3.350, 1.055),
    (13.69, 1.205),
];

pub(super) fn factors(n_empties: u32, started_in_endgame: bool) -> [f64; 5] {
    let exponent = n_empties as i32 - BASE_EMPTIES;
    let curves = if started_in_endgame {
        DIRECT_CURVES
    } else {
        HANDOFF_CURVES
    };
    let [level1, level2, level3, level4] =
        curves.map(|(scale, growth)| scale.mul_add(growth.powi(exponent), 1.0));
    [level1, level2, level3, level4, f64::INFINITY]
}

pub(super) fn projected_time(elapsed_ms: u64, factor: f64) -> f64 {
    elapsed_ms as f64 * factor
}

pub(super) fn permits(elapsed_ms: u64, budget_ms: u64, factor: f64) -> bool {
    projected_time(elapsed_ms, factor) < budget_ms as f64
}
