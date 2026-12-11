#![cfg_attr(target_arch = "aarch64", feature(hint_prefetch, stdarch_neon_i8mm))]

use std::io::{self, Write};

use flip_scalar_difftest::synthetic::{i8_section, i16_section, i32_section, mix, table_sections};
use flip_scalar_difftest::{SplitMix64, run_buffered};

#[allow(dead_code, clippy::enum_variant_names)]
#[path = "../../../../../crates/reversi-core/src"]
mod engine {
    pub mod bitboard;
    pub mod constants;
    pub mod score;
    #[path = "search/side_to_move.rs"]
    pub mod side_to_move;
    pub mod square;
}

#[allow(dead_code, unused_imports)]
#[path = "../../../../../crates/reversi-core/src/eval"]
mod eval {
    pub mod feature_transformer;
    pub mod network;
    pub mod network_small;
    pub mod nrw1;
    pub mod pattern_feature;
    pub mod util;
}

#[allow(dead_code)]
#[path = "../../../../../crates/reversi-core/src/util"]
mod util {
    pub mod align;
    pub mod aligned_buffer;

    pub mod large_pages {
        use std::ptr::NonNull;

        pub fn alloc_zeroed(_size: usize) -> Option<NonNull<u8>> {
            None
        }

        pub unsafe fn free(_ptr: NonNull<u8>) {}
    }
}

mod search {
    pub use super::engine::side_to_move;
}

mod board {
    use super::bitboard::Bitboard;

    pub struct Board(pub Bitboard, pub Bitboard);

    impl Board {
        pub fn player(&self) -> Bitboard {
            self.0
        }

        pub fn opponent(&self) -> Bitboard {
            self.1
        }

        pub fn switch_players(&self) -> Board {
            Board(self.1, self.0)
        }
    }
}

use engine::bitboard::Bitboard;
use engine::{bitboard, constants, score, square};
use eval::network::Network;
use eval::network_small::{ENDGAME_END_PLY, ENDGAME_START_PLY, NetworkSmall};
use eval::nrw1::{NRW1_MAGIC, NRW1_VERSION_CRC};
use eval::pattern_feature::{INPUT_FEATURE_DIMS, PatternFeatures};

const BACKEND: &str = cfg_select! {
    all(target_arch = "x86_64", target_feature = "avx512bw") => "avx512",
    all(target_arch = "x86_64", target_feature = "avx2") => "avx2",
    all(target_arch = "aarch64", target_feature = "neon") => "neon",
    _ => "scalar",
};

/// Small weights keep the activations off their clamps and pass `pair_sums_fit_i16`; a full-range
/// layer does neither.
fn dense_weight(full: bool, salt: u64, stack: u64, index: u64) -> i8 {
    let h = mix(index, stack, salt);
    if full {
        (h >> 8) as u8 as i8
    } else {
        ((h >> 8) % 33) as i8 - 16
    }
}

fn dense_bias(salt: u64, stack: u64, row: u64) -> i32 {
    ((mix(row, stack, salt) >> 4) % 8001) as i32 - 4000
}

/// One in five heads starts next to the `i32` limits so the final addition wraps.
fn head_bias(salt: u64, head: u64) -> i32 {
    let h = mix(0, head, salt);
    match head % 10 {
        0 => i32::MAX - (h % 1000) as i32,
        1 => i32::MIN + (h % 1000) as i32,
        _ => ((h >> 4) % 200_001) as i32 - 100_000,
    }
}

fn head_weight(salt: u64, head: u64, index: u64) -> i16 {
    let h = mix(index, head, salt);
    if head % 6 == 0 {
        (h >> 8) as u16 as i16
    } else {
        ((h >> 8) % 401) as i16 - 200
    }
}

fn header() -> Vec<u8> {
    let mut data = NRW1_MAGIC.to_vec();
    data.extend_from_slice(&NRW1_VERSION_CRC.to_le_bytes());
    data
}

fn main_network() -> io::Result<Network> {
    let mut data = header();
    for salt in 0..7 {
        table_sections(&mut data, INPUT_FEATURE_DIMS as u64, 32, salt);
    }
    for stack in 0..60 {
        i32_section(&mut data, (0..16).map(|row| dense_bias(101, stack, row)));
        i8_section(
            &mut data,
            (0..16 * 64).map(|i| dense_weight(stack & 1 == 1, 100, stack, i)),
        );
        i32_section(&mut data, (0..32).map(|row| dense_bias(103, stack, row)));
        i8_section(
            &mut data,
            (0..32 * 32).map(|i| dense_weight(stack & 2 == 2, 102, stack, i)),
        );
        i32_section(&mut data, std::iter::once(head_bias(104, stack)));
        i16_section(&mut data, (0..160).map(|i| head_weight(105, stack, i)));
    }
    Network::from_bytes(&data)
}

fn small_network() -> io::Result<NetworkSmall> {
    let mut data = header();
    table_sections(&mut data, INPUT_FEATURE_DIMS as u64, 16, 10);
    for head in 0..(ENDGAME_END_PLY - ENDGAME_START_PLY) as u64 {
        i32_section(&mut data, std::iter::once(head_bias(106, head)));
        i16_section(&mut data, (0..16).map(|i| head_weight(107, head, i)));
    }
    NetworkSmall::from_bytes(&data)
}

fn write_cases(out: &mut impl Write) -> io::Result<()> {
    let network = main_network()?;
    let small = small_network()?;

    writeln!(out, "{BACKEND}")?;
    let mut rng = SplitMix64(0x5EED_57AC_4E7D_0002);
    for case in 0..600u64 {
        let (player, opponent) = match case {
            0 => (0, 0),
            1 => (u64::MAX, 0),
            2 => (0, u64::MAX),
            _ => {
                let occupied = match case % 4 {
                    0 => rng.next_u64() & rng.next_u64(),
                    1 => rng.next_u64(),
                    2 => rng.next_u64() | rng.next_u64(),
                    _ => u64::MAX,
                };
                let player = rng.next_u64() & occupied;
                (player, occupied & !player)
            }
        };
        let ply = (case % 60) as usize;
        let features = PatternFeatures::new(
            &board::Board(Bitboard::new(player), Bitboard::new(opponent)),
            ply,
        );
        let feature = features.p_feature(ply);
        let main_score = network.evaluate(feature, ply).value();
        let small_score = if (ENDGAME_START_PLY..ENDGAME_END_PLY).contains(&ply) {
            small.evaluate(feature, ply).value().to_string()
        } else {
            "-".to_owned()
        };
        writeln!(out, "{player} {opponent} {ply} {main_score} {small_score}")?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    run_buffered(write_cases)
}
