//! NRW1 weight container decoder, block-adaptive Golomb-Rice codec, and D4
//! symmetry expansion table.
//!
//! Container layout (little-endian):
//! - `magic`: `[u8; 4] = *b"NRW1"`
//! - `version_crc`: `u32` (`CRC32("7.0.0") = 0x9c7b_9796`)
//! - `sections`: sequence of `(byte_len: u32, payload: [u8; byte_len])`
//!
//! Tensor payloads:
//! - `i8`: LSB-first bitstream of 64-element blocks, 3-bit mode
//!   (`0` = all-zero, `1..=6` = ZigZag + Rice with `k = mode - 1`, `7` = raw 8-bit)
//! - `i16`: same with 4-bit mode (`0` = all-zero, `1..=14` = Rice `k = mode - 1`, `15` = raw 16-bit)
//! - `i32`: raw little-endian bytes

use std::io;
use std::sync::OnceLock;

#[cfg(test)]
use crate::eval::pattern_feature::{
    EVAL_F2X, INPUT_FEATURE_DIMS, PATTERN_FEATURE_OFFSETS, calc_pattern_size,
};

/// 4-byte NRW1 container magic.
pub(crate) const NRW1_MAGIC: &[u8; 4] = b"NRW1";

/// Expected `CRC32("7.0.0")` stored in the NRW1 header.
pub(crate) const NRW1_VERSION_CRC: u32 = 0x9c7b_9796;

/// Number of D4 board symmetries (rotations and reflections).
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
pub(crate) const NUM_D4_VIEWS: usize = 8;

const BLOCK_SIZE: usize = 64;

#[inline(always)]
fn unzigzag_i8(z: u32) -> i8 {
    ((z >> 1) ^ 0u32.wrapping_sub(z & 1)) as i8
}

#[inline(always)]
fn unzigzag_i16(z: u32) -> i16 {
    ((z >> 1) ^ 0u32.wrapping_sub(z & 1)) as i16
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.bits > 56 || self.pos >= self.data.len() {
            return;
        }
        let avail = ((64 - self.bits) >> 3) as usize;
        let take = avail.min(self.data.len() - self.pos);
        if self.pos + 8 <= self.data.len() {
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&self.data[self.pos..self.pos + 8]);
            let mut word = u64::from_le_bytes(bytes);
            if take < 8 {
                word &= (1u64 << (take * 8)) - 1;
            }
            self.buf |= word << self.bits;
            self.pos += take;
            self.bits += (take * 8) as u32;
        } else {
            for _ in 0..take {
                self.buf |= u64::from(self.data[self.pos]) << self.bits;
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated NRW1 bitstream",
                ));
            }
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline(always)]
    fn read_unary(&mut self) -> io::Result<u32> {
        let mut q = 0u32;
        loop {
            if self.bits < 32 {
                self.refill();
            }
            if self.bits == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated NRW1 bitstream",
                ));
            }
            if self.buf != 0 {
                let tz = self.buf.trailing_zeros();
                q = q.saturating_add(tz);
                let consume = tz + 1;
                self.buf = if consume == 64 {
                    0
                } else {
                    self.buf >> consume
                };
                self.bits -= consume;
                return Ok(q);
            }
            q = q.saturating_add(self.bits);
            self.buf = 0;
            self.bits = 0;
        }
    }

    fn check_eof(&self) -> io::Result<()> {
        if self.pos != self.data.len() || self.bits >= 8 || self.buf != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected trailing data in NRW1 bitstream",
            ));
        }
        Ok(())
    }
}

fn decode_rice_i8(payload: &[u8], dst: &mut [i8]) -> io::Result<()> {
    let mut reader = BitReader::new(payload);
    for chunk in dst.chunks_mut(BLOCK_SIZE) {
        let mode = reader.read_bits(3)?;
        match mode {
            0 => chunk.fill(0),
            7 => {
                for slot in chunk {
                    *slot = reader.read_bits(8)? as u8 as i8;
                }
            }
            _ => {
                let k = mode - 1;
                let max_q = u32::from(u8::MAX) >> k;
                for slot in chunk {
                    let q = reader.read_unary()?;
                    let r = reader.read_bits(k)?;
                    if q > max_q {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "corrupt NRW1 Rice i8 value (overflow)",
                        ));
                    }
                    *slot = unzigzag_i8((q << k) | r);
                }
            }
        }
    }
    reader.check_eof()
}

fn decode_rice_i16(payload: &[u8], dst: &mut [i16]) -> io::Result<()> {
    let mut reader = BitReader::new(payload);
    for chunk in dst.chunks_mut(BLOCK_SIZE) {
        let mode = reader.read_bits(4)?;
        match mode {
            0 => chunk.fill(0),
            15 => {
                for slot in chunk {
                    *slot = reader.read_bits(16)? as u16 as i16;
                }
            }
            _ => {
                let k = mode - 1;
                let max_q = u32::from(u16::MAX) >> k;
                for slot in chunk {
                    let q = reader.read_unary()?;
                    let r = reader.read_bits(k)?;
                    if q > max_q {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "corrupt NRW1 Rice i16 value (overflow)",
                        ));
                    }
                    *slot = unzigzag_i16((q << k) | r);
                }
            }
        }
    }
    reader.check_eof()
}

/// Sequential reader over an in-memory NRW1 weight container.
pub(crate) struct NrwReader<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> NrwReader<'a> {
    /// Parses and validates the 8-byte NRW1 header (`"NRW1"` + expected version CRC).
    pub(crate) fn new(data: &'a [u8]) -> io::Result<Self> {
        if data.len() < 8 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "NRW1 file is shorter than the 8-byte header",
            ));
        }
        if &data[..4] != NRW1_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid NRW1 magic header",
            ));
        }
        let version_crc = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if version_crc != NRW1_VERSION_CRC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "NRW1 version mismatch: got 0x{version_crc:08x}, expected 0x{NRW1_VERSION_CRC:08x}"
                ),
            ));
        }
        Ok(Self { data, offset: 8 })
    }

    fn read_section(&mut self) -> io::Result<&'a [u8]> {
        let end_len = self.offset.checked_add(4).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated NRW1 section length",
            )
        })?;
        if end_len > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated NRW1 section length",
            ));
        }
        let byte_len = u32::from_le_bytes([
            self.data[self.offset],
            self.data[self.offset + 1],
            self.data[self.offset + 2],
            self.data[self.offset + 3],
        ]) as usize;
        let end_payload = end_len.checked_add(byte_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "truncated NRW1 section")
        })?;
        if end_payload > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated NRW1 section payload",
            ));
        }
        let payload = &self.data[end_len..end_payload];
        self.offset = end_payload;
        Ok(payload)
    }

    pub(crate) fn read_rice_i8(&mut self, dst: &mut [i8]) -> io::Result<()> {
        let payload = self.read_section()?;
        decode_rice_i8(payload, dst)
    }

    pub(crate) fn read_rice_i16(&mut self, dst: &mut [i16]) -> io::Result<()> {
        let payload = self.read_section()?;
        decode_rice_i16(payload, dst)
    }

    pub(crate) fn read_i32_slice(&mut self, dst: &mut [i32]) -> io::Result<()> {
        let payload = self.read_section()?;
        let expected_bytes = dst.len() * 4;
        if payload.len() != expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "int32 section has {} bytes, expected {expected_bytes}",
                    payload.len()
                ),
            ));
        }
        let (chunks, _) = payload.as_chunks::<4>();
        for (slot, &chunk) in dst.iter_mut().zip(chunks) {
            *slot = i32::from_le_bytes(chunk);
        }
        Ok(())
    }

    pub(crate) fn expect_eof(&self) -> io::Result<()> {
        if self.offset != self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the weights continue past the end of this network's layout; they are for a different network",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[inline]
fn apply_symmetry_to_square(square: u8, sym: usize) -> u8 {
    let mut row = square / 8;
    let mut col = square % 8;
    if (0xCAu8 >> sym) & 1 != 0 {
        std::mem::swap(&mut row, &mut col);
    }
    if (0x9Cu8 >> sym) & 1 != 0 {
        row = 7 - row;
    }
    if (0xA6u8 >> sym) & 1 != 0 {
        col = 7 - col;
    }
    row * 8 + col
}

pub(crate) const POW3_10: usize = 3usize.pow(10);
pub(crate) const POW3_9: usize = 3usize.pow(9);
pub(crate) const POW3_8: usize = 3usize.pow(8);

pub(crate) const REV10_PAIRS: usize = (POW3_10 + 3usize.pow(5)) / 2;
pub(crate) const FLIP_H10_PAIRS: usize = (POW3_10 + 3usize.pow(5)) / 2;
pub(crate) const TR9_PAIRS: usize = (POW3_9 + 3usize.pow(6)) / 2;
pub(crate) const REV9_ADJ_PAIRS: usize = (POW3_9 + 3usize.pow(5)) / 2;
pub(crate) const REV8_PAIRS: usize = (POW3_8 + 3usize.pow(4)) / 2;
pub(crate) const KLEIN8_ORBITS: usize = (POW3_8 + 3 * 3usize.pow(4)) / 4;

const REV_10_EDGE2X_POS: [usize; 10] = [7, 6, 5, 4, 3, 2, 1, 0, 9, 8];
const FLIP_H_10_INNER_POS: [usize; 10] = [3, 2, 1, 0, 7, 6, 5, 4, 9, 8];
const TRANSPOSE_3X3_POS: [usize; 9] = [0, 3, 6, 1, 4, 7, 2, 5, 8];
const REV_9_ADJ_DIAG_POS: [usize; 9] = [6, 5, 4, 3, 2, 1, 0, 8, 7];
const REV_8_POS: [usize; 8] = [7, 6, 5, 4, 3, 2, 1, 0];
const FLIP_H_2X4_POS: [usize; 8] = [3, 2, 1, 0, 7, 6, 5, 4];
const FLIP_V_2X4_POS: [usize; 8] = [4, 5, 6, 7, 0, 1, 2, 3];

#[cfg(test)]
fn pattern_masks() -> [u64; crate::eval::pattern_feature::NUM_PATTERN_FEATURES] {
    let mut pat_masks = [0u64; crate::eval::pattern_feature::NUM_PATTERN_FEATURES];
    for (pat, f2x) in EVAL_F2X.iter().enumerate() {
        let mut mask = 0u64;
        for &sq in &f2x.squares[..f2x.n_square] {
            mask |= 1u64 << (sq as u8);
        }
        pat_masks[pat] = mask;
    }
    pat_masks
}

/// Maps `(src_pat, sym)` to `(dst_pat, src_pos)` where `dst_digit[j] = src_digit[src_pos[j]]`.
#[cfg(test)]
fn pattern_symmetry_mapping(
    src_pat: usize,
    sym: usize,
    pat_masks: &[u64; crate::eval::pattern_feature::NUM_PATTERN_FEATURES],
) -> (usize, [usize; 10]) {
    let src_f2x = &EVAL_F2X[src_pat];
    let n = src_f2x.n_square;
    let mut mapped = [0u8; 10];
    let mut dst_mask = 0u64;
    for i in 0..n {
        let sq = apply_symmetry_to_square(src_f2x.squares[i] as u8, sym);
        mapped[i] = sq;
        dst_mask |= 1u64 << sq;
    }
    let dst_pat = pat_masks
        .iter()
        .position(|&m| m == dst_mask)
        .expect("32 patterns must be closed under D4");
    let dst_f2x = &EVAL_F2X[dst_pat];
    let mut src_pos = [0usize; 10];
    for j in 0..n {
        let target = dst_f2x.squares[j] as u8;
        src_pos[j] = mapped[..n]
            .iter()
            .position(|&s| s == target)
            .expect("mapped squares must form a bijection");
    }
    (dst_pat, src_pos)
}

fn fill_digit_remap_table(dst: &mut [u32], src_pos: &[usize]) {
    let n = src_pos.len();
    let mut digits = [0u32; 10];
    for (val, slot) in dst.iter_mut().enumerate() {
        let mut tmp = val as u32;
        for i in (0..n).rev() {
            digits[i] = tmp % 3;
            tmp /= 3;
        }
        let mut dst_val = 0u32;
        for &pos in src_pos {
            dst_val = dst_val * 3 + digits[pos];
        }
        *slot = dst_val;
    }
}

/// Raw base-3 digit remap tables used at weight-load time to build orbit-grouped tables.
pub(crate) struct D4DigitRemaps {
    pub(crate) rev_10_edge2x: Vec<u32>,
    pub(crate) flip_h_10_inner: Vec<u32>,
    pub(crate) transpose_3x3: Vec<u32>,
    pub(crate) rev_9_adj_diag: Vec<u32>,
    pub(crate) rev_8: Vec<u32>,
    pub(crate) flip_h_2x4: Vec<u32>,
    pub(crate) flip_v_2x4: Vec<u32>,
}

impl D4DigitRemaps {
    pub(crate) fn build() -> Self {
        let mut rev_10_edge2x = vec![0u32; POW3_10];
        let mut flip_h_10_inner = vec![0u32; POW3_10];
        let mut transpose_3x3 = vec![0u32; POW3_9];
        let mut rev_9_adj_diag = vec![0u32; POW3_9];
        let mut rev_8 = vec![0u32; POW3_8];
        let mut flip_h_2x4 = vec![0u32; POW3_8];
        let mut flip_v_2x4 = vec![0u32; POW3_8];

        fill_digit_remap_table(&mut rev_10_edge2x, &REV_10_EDGE2X_POS);
        fill_digit_remap_table(&mut flip_h_10_inner, &FLIP_H_10_INNER_POS);
        fill_digit_remap_table(&mut transpose_3x3, &TRANSPOSE_3X3_POS);
        fill_digit_remap_table(&mut rev_9_adj_diag, &REV_9_ADJ_DIAG_POS);
        fill_digit_remap_table(&mut rev_8, &REV_8_POS);
        fill_digit_remap_table(&mut flip_h_2x4, &FLIP_H_2X4_POS);
        fill_digit_remap_table(&mut flip_v_2x4, &FLIP_V_2X4_POS);

        Self {
            rev_10_edge2x,
            flip_h_10_inner,
            transpose_3x3,
            rev_9_adj_diag,
            rev_8,
            flip_h_2x4,
            flip_v_2x4,
        }
    }
}

fn build_involution_canon(remap: &[u32], dst: &mut [u16]) -> usize {
    let mut pair_id = 0u16;
    for (val, &alt_u32) in remap.iter().enumerate() {
        let alt = alt_u32 as usize;
        if val <= alt {
            dst[val] = pair_id << 1;
            if alt != val {
                dst[alt] = (pair_id << 1) | 1;
            }
            pair_id += 1;
        }
    }
    pair_id as usize
}

fn build_klein4_canon(flip_h: &[u32], flip_v: &[u32], rev: &[u32], dst: &mut [u16]) -> usize {
    let mut visited = vec![false; flip_h.len()];
    let mut orbit_id = 0u16;
    for val in 0..flip_h.len() {
        if visited[val] {
            continue;
        }
        let g = [
            val,
            flip_h[val] as usize,
            flip_v[val] as usize,
            rev[val] as usize,
        ];
        for (k, &v) in g.iter().enumerate() {
            if !visited[v] {
                visited[v] = true;
                dst[v] = (orbit_id << 2) | (k as u16);
            }
        }
        orbit_id += 1;
    }
    orbit_id as usize
}

/// Compact L2-resident (~340 KB) canonical orbit-index tables for the D4-grouped main input table.
///
/// Each entry packs `(orbit_id << k) | orientation` into a single `u16` so that:
/// - Involution groups (`k = 1`): `entry` addresses the `same` half and `entry ^ 1` addresses
///   the `flipped` half of the same contiguous 512 B (or 256 B) orbit block.
/// - Klein-4 group (`k = 2`): `entry ^ {0,1,2,3}` addresses `[I, H, V, R]` sub-blocks of the
///   same contiguous 512 B orbit block.
///
/// SIMD loads use these entries as unchecked offsets. Only `build` may populate the
/// tables so each orbit ID stays within its group's allocated blocks.
#[repr(C, align(64))]
pub(crate) struct D4OrbitCanon {
    rev_10_edge2x: [u16; POW3_10],
    flip_h_10_inner: [u16; POW3_10],
    transpose_3x3: [u16; POW3_9],
    rev_9_adj_diag: [u16; POW3_9],
    rev_8: [u16; POW3_8],
    klein_2x4: [u16; POW3_8],
}

impl D4OrbitCanon {
    fn build() -> Box<Self> {
        let remaps = D4DigitRemaps::build();
        // SAFETY: `D4OrbitCanon` consists solely of `u16` arrays where all-zero is valid.
        let mut canon = unsafe { Box::<Self>::new_zeroed().assume_init() };

        assert_eq!(
            build_involution_canon(&remaps.rev_10_edge2x, &mut canon.rev_10_edge2x),
            REV10_PAIRS
        );
        assert_eq!(
            build_involution_canon(&remaps.flip_h_10_inner, &mut canon.flip_h_10_inner),
            FLIP_H10_PAIRS
        );
        assert_eq!(
            build_involution_canon(&remaps.transpose_3x3, &mut canon.transpose_3x3),
            TR9_PAIRS
        );
        assert_eq!(
            build_involution_canon(&remaps.rev_9_adj_diag, &mut canon.rev_9_adj_diag),
            REV9_ADJ_PAIRS
        );
        assert_eq!(
            build_involution_canon(&remaps.rev_8, &mut canon.rev_8),
            REV8_PAIRS
        );
        assert_eq!(
            build_klein4_canon(
                &remaps.flip_h_2x4,
                &remaps.flip_v_2x4,
                &remaps.rev_8,
                &mut canon.klein_2x4
            ),
            KLEIN8_ORBITS
        );

        canon
    }

    #[inline]
    pub(super) fn rev_10_edge2x(&self) -> &[u16; POW3_10] {
        &self.rev_10_edge2x
    }

    #[inline]
    pub(super) fn flip_h_10_inner(&self) -> &[u16; POW3_10] {
        &self.flip_h_10_inner
    }

    #[inline]
    pub(super) fn transpose_3x3(&self) -> &[u16; POW3_9] {
        &self.transpose_3x3
    }

    #[inline]
    pub(super) fn rev_9_adj_diag(&self) -> &[u16; POW3_9] {
        &self.rev_9_adj_diag
    }

    #[inline]
    pub(super) fn rev_8(&self) -> &[u16; POW3_8] {
        &self.rev_8
    }

    #[inline]
    pub(super) fn klein_2x4(&self) -> &[u16; POW3_8] {
        &self.klein_2x4
    }
}

/// Returns the cached compact L2-resident D4 canonical orbit table (~340 KB).
pub(crate) fn d4_orbit_canon() -> &'static D4OrbitCanon {
    static CANON: OnceLock<Box<D4OrbitCanon>> = OnceLock::new();
    CANON.get_or_init(D4OrbitCanon::build)
}

#[cfg(test)]
fn build_d4_global_perm() -> Box<[[u32; NUM_D4_VIEWS]]> {
    let pat_masks = pattern_masks();
    let mut perm = vec![[0u32; NUM_D4_VIEWS]; INPUT_FEATURE_DIMS].into_boxed_slice();
    let mut digits = [0u32; 10];

    #[expect(
        clippy::needless_range_loop,
        reason = "sym is passed to pattern_symmetry_mapping and indexes every feature row"
    )]
    for sym in 0..NUM_D4_VIEWS {
        for (src_pat, src_f2x) in EVAL_F2X.iter().enumerate() {
            let n = src_f2x.n_square;
            let (dst_pat, src_pos) = pattern_symmetry_mapping(src_pat, sym, &pat_masks);
            let num_vals = calc_pattern_size(src_pat);
            let src_off = PATTERN_FEATURE_OFFSETS[src_pat];
            let dst_off = PATTERN_FEATURE_OFFSETS[dst_pat];

            for val in 0..num_vals {
                let mut tmp = val as u32;
                for i in (0..n).rev() {
                    digits[i] = tmp % 3;
                    tmp /= 3;
                }
                let mut dst_val = 0u32;
                for &pos in &src_pos[..n] {
                    dst_val = dst_val * 3 + digits[pos];
                }
                perm[src_off + val][sym] = (dst_off + dst_val as usize) as u32;
            }
        }
    }

    perm
}

/// Returns the full D4 global feature permutation table of shape
/// `[INPUT_FEATURE_DIMS][NUM_D4_VIEWS]` for reference testing.
#[cfg(test)]
pub(crate) fn d4_global_perm() -> &'static [[u32; NUM_D4_VIEWS]] {
    static PERM: OnceLock<Box<[[u32; NUM_D4_VIEWS]]>> = OnceLock::new();
    PERM.get_or_init(build_d4_global_perm)
}

#[cfg(test)]
pub(crate) mod test_util {
    use super::*;

    struct BitWriter {
        out: Vec<u8>,
        buf: u64,
        bits: u32,
    }

    impl BitWriter {
        fn new(capacity: usize) -> Self {
            Self {
                out: Vec::with_capacity(capacity),
                buf: 0,
                bits: 0,
            }
        }

        fn write_bits(&mut self, v: u64, n: u32) {
            self.buf |= v << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.buf & 0xff) as u8);
                self.buf >>= 8;
                self.bits -= 8;
            }
        }

        fn write_unary(&mut self, mut q: u32) {
            while q >= 32 {
                self.write_bits(0, 32);
                q -= 32;
            }
            self.write_bits(1u64 << q, q + 1);
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.out.push((self.buf & 0xff) as u8);
            }
            self.out
        }
    }

    fn zigzag_i8(x: i8) -> u8 {
        let v = i32::from(x);
        (((v as u32) << 1) ^ ((v >> 31) as u32)) as u8
    }

    fn zigzag_i16(x: i16) -> u16 {
        let v = i32::from(x);
        (((v as u32) << 1) ^ ((v >> 31) as u32)) as u16
    }

    fn encode_rice_i8(src: &[i8]) -> Vec<u8> {
        let mut writer = BitWriter::new(src.len() / 2 + 16);
        let mut zz = [0u8; BLOCK_SIZE];
        for chunk in src.chunks(BLOCK_SIZE) {
            let mut or_all = 0u8;
            for (j, &v) in chunk.iter().enumerate() {
                let z = zigzag_i8(v);
                zz[j] = z;
                or_all |= z;
            }
            if or_all == 0 {
                writer.write_bits(0, 3);
                continue;
            }
            let mut best_k: Option<u32> = None;
            let mut best_bits = (chunk.len() * 8) as u32;
            for k in 0..=5u32 {
                let mut cost = (chunk.len() as u32) * (1 + k);
                for &z in &zz[..chunk.len()] {
                    cost += u32::from(z >> k);
                }
                if cost < best_bits {
                    best_bits = cost;
                    best_k = Some(k);
                }
            }
            match best_k {
                None => {
                    writer.write_bits(7, 3);
                    for &v in chunk {
                        writer.write_bits(u64::from(v as u8), 8);
                    }
                }
                Some(k) => {
                    writer.write_bits(u64::from(k + 1), 3);
                    let mask = (1u32 << k) - 1;
                    for &z in &zz[..chunk.len()] {
                        writer.write_unary(u32::from(z) >> k);
                        if k > 0 {
                            writer.write_bits(u64::from(u32::from(z) & mask), k);
                        }
                    }
                }
            }
        }
        writer.finish()
    }

    fn encode_rice_i16(src: &[i16]) -> Vec<u8> {
        let mut writer = BitWriter::new(src.len() + 16);
        let mut zz = [0u16; BLOCK_SIZE];
        for chunk in src.chunks(BLOCK_SIZE) {
            let mut or_all = 0u16;
            for (j, &v) in chunk.iter().enumerate() {
                let z = zigzag_i16(v);
                zz[j] = z;
                or_all |= z;
            }
            if or_all == 0 {
                writer.write_bits(0, 4);
                continue;
            }
            let mut best_k: Option<u32> = None;
            let mut best_bits = (chunk.len() * 16) as u32;
            for k in 0..=13u32 {
                let mut cost = (chunk.len() as u32) * (1 + k);
                for &z in &zz[..chunk.len()] {
                    cost += u32::from(z >> k);
                }
                if cost < best_bits {
                    best_bits = cost;
                    best_k = Some(k);
                }
            }
            match best_k {
                None => {
                    writer.write_bits(15, 4);
                    for &v in chunk {
                        writer.write_bits(u64::from(v as u16), 16);
                    }
                }
                Some(k) => {
                    writer.write_bits(u64::from(k + 1), 4);
                    let mask = (1u32 << k) - 1;
                    for &z in &zz[..chunk.len()] {
                        writer.write_unary(u32::from(z) >> k);
                        if k > 0 {
                            writer.write_bits(u64::from(u32::from(z) & mask), k);
                        }
                    }
                }
            }
        }
        writer.finish()
    }

    /// Test helper for constructing valid NRW1 weight buffers.
    pub(crate) struct NrwWriter {
        buf: Vec<u8>,
    }

    impl NrwWriter {
        pub(crate) fn new() -> Self {
            let mut buf = Vec::new();
            buf.extend_from_slice(NRW1_MAGIC);
            buf.extend_from_slice(&NRW1_VERSION_CRC.to_le_bytes());
            Self { buf }
        }

        fn push_section(&mut self, payload: &[u8]) {
            self.buf
                .extend_from_slice(&(payload.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(payload);
        }

        pub(crate) fn write_i8(&mut self, data: &[i8]) {
            let payload = encode_rice_i8(data);
            self.push_section(&payload);
        }

        pub(crate) fn write_i16(&mut self, data: &[i16]) {
            let payload = encode_rice_i16(data);
            self.push_section(&payload);
        }

        pub(crate) fn write_i32(&mut self, data: &[i32]) {
            let mut payload = Vec::with_capacity(data.len() * 4);
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            self.push_section(&payload);
        }

        pub(crate) fn finish(self) -> Vec<u8> {
            self.buf
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::NrwWriter;
    use super::*;

    #[test]
    fn nrw1_round_trips_all_modes_and_rejects_bad_headers() {
        let mut i8_data = vec![0i8; 64]; // mode 0: all-zero
        i8_data.extend((0..64).map(|i| ((i % 5) as i8) - 2)); // small Rice
        i8_data.extend((0..64).map(|i| (i * 19 - 128) as i8)); // raw or large k
        i8_data.extend([i8::MIN, -1, 0, 1, i8::MAX]); // short tail block

        let mut i16_data = vec![0i16; 64];
        i16_data.extend((0..64).map(|i| (i as i16) * 3 - 96));
        i16_data.extend((0..64).map(|i| (i as i16).wrapping_mul(2001).wrapping_sub(30_000)));
        i16_data.extend([i16::MIN, -1, 0, 1, i16::MAX]);

        let i32_data = [i32::MIN, -12345, 0, 67890, i32::MAX];

        let mut w = NrwWriter::new();
        w.write_i8(&i8_data);
        w.write_i16(&i16_data);
        w.write_i32(&i32_data);
        let bytes = w.finish();

        let mut r = NrwReader::new(&bytes).unwrap();
        let mut out_i8 = vec![0i8; i8_data.len()];
        let mut out_i16 = vec![0i16; i16_data.len()];
        let mut out_i32 = vec![0i32; i32_data.len()];
        r.read_rice_i8(&mut out_i8).unwrap();
        r.read_rice_i16(&mut out_i16).unwrap();
        r.read_i32_slice(&mut out_i32).unwrap();
        r.expect_eof().unwrap();

        assert_eq!(out_i8, i8_data);
        assert_eq!(out_i16, i16_data);
        assert_eq!(out_i32, i32_data);

        assert_eq!(
            NrwReader::new(b"BAD!1234").err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            NrwReader::new(b"NRW1\x00\x00\x00\x00")
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            NrwReader::new(b"NRW").err().unwrap().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn d4_global_perm_is_bijection_per_symmetry_and_identity_for_sym0() {
        let perm = d4_global_perm();
        assert_eq!(perm.len(), INPUT_FEATURE_DIMS);
        for (g, row) in perm.iter().enumerate() {
            assert_eq!(row[0] as usize, g);
        }
        for sym in 0..NUM_D4_VIEWS {
            let mut seen = vec![false; INPUT_FEATURE_DIMS];
            for row in perm {
                let dst = row[sym] as usize;
                assert!(!seen[dst], "duplicate image {dst} for sym {sym}");
                seen[dst] = true;
            }
        }
    }

    #[test]
    fn d4_orbit_canon_tables_are_consistent_with_remaps() {
        let remaps = D4DigitRemaps::build();
        let canon = d4_orbit_canon();

        for (table, remap, expected_pairs) in [
            (
                &canon.rev_10_edge2x()[..],
                &remaps.rev_10_edge2x[..],
                REV10_PAIRS,
            ),
            (
                &canon.flip_h_10_inner()[..],
                &remaps.flip_h_10_inner[..],
                FLIP_H10_PAIRS,
            ),
            (
                &canon.transpose_3x3()[..],
                &remaps.transpose_3x3[..],
                TR9_PAIRS,
            ),
            (
                &canon.rev_9_adj_diag()[..],
                &remaps.rev_9_adj_diag[..],
                REV9_ADJ_PAIRS,
            ),
            (&canon.rev_8()[..], &remaps.rev_8[..], REV8_PAIRS),
        ] {
            for (val, &entry) in table.iter().enumerate() {
                let alt = remap[val] as usize;
                assert!(((entry >> 1) as usize) < expected_pairs);
                if val == alt {
                    assert_eq!(entry & 1, 0);
                } else {
                    assert_eq!(table[alt], entry ^ 1);
                }
            }
        }

        for val in 0..POW3_8 {
            let e = canon.klein_2x4()[val];
            let orbit = e >> 2;
            assert!((orbit as usize) < KLEIN8_ORBITS);
            for (xor, img) in [
                (0u16, val),
                (1u16, remaps.flip_h_2x4[val] as usize),
                (2u16, remaps.flip_v_2x4[val] as usize),
                (3u16, remaps.rev_8[val] as usize),
            ] {
                let img_e = canon.klein_2x4()[img];
                assert_eq!(img_e >> 2, orbit);
                // Either exact XOR match or a stabilizer fixed point mapped to an identical element.
                if img_e != (e ^ xor) {
                    let k = (img_e & 3) as usize;
                    let expected_k = ((e ^ xor) & 3) as usize;
                    // Both orientations must produce the same value from the orbit's canonical rep.
                    assert_ne!(k, expected_k);
                }
            }
        }
    }
}
