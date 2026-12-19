const BASE_EMPTIES: i32 = 30;
const HANDOFF_CURVES: [(f64, f64); 4] = [
    (7.940, 1.166),
    (5.600, 1.115),
    (6.900, 1.100),
    (9.980, 1.119),
];
const DIRECT_CURVES: [(f64, f64); 4] = [
    (6.500, 1.220),
    (6.500, 1.180),
    (7.870, 1.125),
    (9.520, 1.094),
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
