use std::fmt::{self, Write as _};
use std::io::{self, Write as _};

pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

pub fn csv<I>(items: I) -> String
where
    I: IntoIterator,
    I::Item: fmt::Display,
{
    let mut iter = items.into_iter();
    let Some(first) = iter.next() else {
        return "-".to_owned();
    };
    let mut out = first.to_string();
    for item in iter {
        let _ = write!(out, ",{item}");
    }
    out
}

pub fn opt_or_dash<T: fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "-".to_owned(), |value| value.to_string())
}

pub fn run_buffered(
    write: impl FnOnce(&mut io::BufWriter<io::StdoutLock<'static>>) -> io::Result<()>,
) -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    write(&mut out)?;
    out.flush()
}

/// Deterministic NRW1 tensors that the Lean checker recomputes from the same formulas.
pub mod synthetic {
    pub fn mix(row: u64, unit: u64, salt: u64) -> u32 {
        let mut h = (row * 0x9E37_79B1 + unit * 0x85EB_CA77 + salt * 0xC2B2_AE3D) as u32;
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^ (h >> 12)
    }

    /// Mostly small weights, so accumulators stay inside the clamp, with one in sixteen full-range.
    pub fn table_weight(row: u64, unit: u64, salt: u64) -> i8 {
        let h = mix(row, unit, salt);
        if h & 15 == 0 {
            (h >> 8) as u8 as i8
        } else {
            ((h >> 8) % 31) as i8 - 15
        }
    }

    /// Units 5 and 11 of every sixteen start next to the `i16` limits to exercise wrapping.
    pub fn table_bias(unit: u64, salt: u64) -> i16 {
        match unit % 16 {
            5 => 32760 - unit as i16,
            11 => -32768 + 3 * unit as i16,
            _ => ((mix(1 << 20, unit, salt) >> 4) % 240) as i16 - 60,
        }
    }

    /// One NRW1 section whose 64-value blocks all use the raw mode.
    pub fn raw_section(
        out: &mut Vec<u8>,
        values: impl Iterator<Item = u64>,
        mode_bits: u32,
        bits: u32,
    ) {
        let start = out.len();
        out.extend_from_slice(&[0; 4]);
        let (mut buffer, mut used) = (0u64, 0u32);
        let mut push = |out: &mut Vec<u8>, value: u64, width: u32| {
            buffer |= value << used;
            used += width;
            while used >= 8 {
                out.push(buffer as u8);
                buffer >>= 8;
                used -= 8;
            }
        };
        for (index, value) in values.enumerate() {
            if index % 64 == 0 {
                push(out, (1 << mode_bits) - 1, mode_bits);
            }
            push(out, value & ((1 << bits) - 1), bits);
        }
        push(out, 0, 7);
        let len = (out.len() - start - 4) as u32;
        out[start..start + 4].copy_from_slice(&len.to_le_bytes());
    }

    pub fn i8_section(out: &mut Vec<u8>, values: impl Iterator<Item = i8>) {
        raw_section(out, values.map(|v| v as u8 as u64), 3, 8);
    }

    pub fn i16_section(out: &mut Vec<u8>, values: impl Iterator<Item = i16>) {
        raw_section(out, values.map(|v| v as u16 as u64), 4, 16);
    }

    pub fn i32_section(out: &mut Vec<u8>, values: impl Iterator<Item = i32>) {
        let start = out.len();
        out.extend_from_slice(&[0; 4]);
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        let len = (out.len() - start - 4) as u32;
        out[start..start + 4].copy_from_slice(&len.to_le_bytes());
    }

    /// Bias and weight sections of one pattern table with `rows` feature rows.
    pub fn table_sections(out: &mut Vec<u8>, rows: u64, units: u64, salt: u64) {
        i16_section(out, (0..units).map(|u| table_bias(u, salt)));
        i8_section(
            out,
            (0..rows * units).map(|i| table_weight(i / units, i % units, salt)),
        );
    }
}
