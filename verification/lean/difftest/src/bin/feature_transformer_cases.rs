#![cfg_attr(target_arch = "aarch64", feature(hint_prefetch))]

use std::io::{self, Write};
use std::mem::MaybeUninit;

use flip_scalar_difftest::synthetic::table_sections;
use flip_scalar_difftest::{SplitMix64, csv, run_buffered};

#[allow(dead_code, clippy::enum_variant_names)]
#[path = "../../../../../crates/reversi-core/src"]
mod engine {
    pub mod bitboard;
    pub mod constants;
    #[path = "search/side_to_move.rs"]
    pub mod side_to_move;
    pub mod square;
}

#[allow(dead_code, unused_imports)]
#[path = "../../../../../crates/reversi-core/src/eval"]
mod eval {
    pub mod feature_transformer;
    pub mod nrw1;
    pub mod pattern_feature;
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
use engine::{bitboard, constants, square};
use eval::feature_transformer::{CompactD4PairTable, OrbitD4SmallTable};
use eval::nrw1::{D4OrbitCanon, NRW1_MAGIC, NRW1_VERSION_CRC, NrwReader, d4_orbit_canon};
use eval::pattern_feature::{INPUT_FEATURE_DIMS, PatternFeature, PatternFeatures};
use util::align::Align64;

const BACKEND: &str = cfg_select! {
    all(target_arch = "x86_64", target_feature = "avx512bw") => "avx512",
    all(target_arch = "x86_64", target_feature = "avx2") => "avx2",
    all(target_arch = "aarch64", target_feature = "neon") => "neon",
    _ => "scalar",
};

fn main_forward(
    table: &CompactD4PairTable,
    canon: &D4OrbitCanon,
    feature: &PatternFeature,
) -> [u8; 64] {
    let mut out = Align64::<[MaybeUninit<u8>; 64]>::uninit();
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => {
            unsafe { table.forward_avx512_inline(canon, feature, &mut out) };
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            unsafe { table.forward_avx2(canon, feature, &mut out) };
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            use std::arch::aarch64::vst1q_u8;
            unsafe {
                let regs = table.forward_neon_regs(canon, feature);
                for (i, reg) in regs.into_iter().enumerate() {
                    vst1q_u8(out.0.as_mut_ptr().cast::<u8>().add(16 * i), reg);
                }
            }
        }
        _ => {
            table.forward_scalar(canon, feature, &mut out);
        }
    }
    unsafe { out.assume_init_ref() }.0
}

fn small_forward(table: &OrbitD4SmallTable, feature: &PatternFeature) -> [u8; 16] {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx512bw") => {
            let lanes: [i16; 16] =
                unsafe { std::mem::transmute(table.forward_avx512_16_i16_reg(feature)) };
            lanes.map(|lane| u8::try_from(lane).unwrap())
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            let lanes: [i16; 16] =
                unsafe { std::mem::transmute(table.forward_avx2_16_i16_reg(feature)) };
            lanes.map(|lane| u8::try_from(lane).unwrap())
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            let sums: [u16; 16] =
                unsafe { std::mem::transmute(table.forward_neon_16_pooled_u16_regs(feature)) };
            sums.map(|sum| u8::try_from((u32::from(sum) + 128) >> 8).unwrap())
        }
        _ => {
            let mut out = Align64::<[MaybeUninit<u8>; 16]>::uninit();
            table.forward_scalar(feature, &mut out);
            unsafe { out.assume_init_ref() }.0
        }
    }
}

fn write_cases(out: &mut impl Write) -> io::Result<()> {
    let mut data = NRW1_MAGIC.to_vec();
    data.extend_from_slice(&NRW1_VERSION_CRC.to_le_bytes());
    let rows = INPUT_FEATURE_DIMS as u64;
    table_sections(&mut data, rows, 32, 0);
    table_sections(&mut data, rows, 32, 1);
    table_sections(&mut data, rows, 16, 2);

    let mut reader = NrwReader::new(&data)?;
    let main = CompactD4PairTable::load_phases::<1>(&mut reader)?;
    let small = OrbitD4SmallTable::load(&mut reader)?;
    reader.expect_eof()?;
    drop(data);
    let canon = d4_orbit_canon();

    writeln!(out, "{BACKEND}")?;
    let mut rng = SplitMix64(0x5EED_F7A1_D4D4_0001);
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
        writeln!(
            out,
            "{player} {opponent} {} {}",
            csv(main_forward(&main[0], canon, feature)),
            csv(small_forward(&small, feature)),
        )?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    run_buffered(write_cases)
}
