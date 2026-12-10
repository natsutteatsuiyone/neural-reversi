use std::io::{self, Write};

use flip_scalar_difftest::{SplitMix64, csv, run_buffered};

#[allow(dead_code)]
#[path = "../../../../../crates/reversi-core/src/eval/nrw1.rs"]
mod nrw1;

use nrw1::{NRW1_MAGIC, NRW1_VERSION_CRC, NrwReader};

#[derive(Clone, Copy)]
enum Kind {
    I8,
    I16,
    I32,
}

impl Kind {
    fn tag(self) -> char {
        match self {
            Kind::I8 => 'b',
            Kind::I16 => 'w',
            Kind::I32 => 'd',
        }
    }

    fn value_bits(self) -> u32 {
        match self {
            Kind::I8 => 8,
            Kind::I16 => 16,
            Kind::I32 => 32,
        }
    }
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    used: u32,
}

impl BitWriter {
    fn put(&mut self, value: u64, width: u32) {
        for i in 0..width {
            if self.used == 0 {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= (((value >> i) & 1) as u8) << self.used;
            self.used = (self.used + 1) % 8;
        }
    }

    fn unary(&mut self, zeros: u32) {
        self.put(0, zeros.min(63));
        for _ in 63..zeros {
            self.put(0, 1);
        }
        self.put(1, 1);
    }
}

fn zigzag(value: i32) -> u32 {
    ((value << 1) ^ (value >> 31)) as u32
}

/// Encodes one tensor, picking a block mode at random. `inflate` writes one quotient past the
/// decoder's overflow limit.
fn encode(kind: Kind, values: &[i32], inflate: bool, rng: &mut SplitMix64) -> Vec<u8> {
    if let Kind::I32 = kind {
        return values.iter().flat_map(|v| v.to_le_bytes()).collect();
    }
    let (mode_bits, value_bits) = match kind {
        Kind::I8 => (3, 8),
        _ => (4, 16),
    };
    let raw_mode = (1u64 << mode_bits) - 1;
    let mut writer = BitWriter::default();
    let mut inflate = inflate;
    for block in values.chunks(64) {
        let choice = rng.next_u64() % 4;
        if block.iter().all(|&v| v == 0) && choice != 0 {
            writer.put(0, mode_bits);
        } else if choice == 1 {
            writer.put(raw_mode, mode_bits);
            for &value in block {
                writer.put(value as u32 as u64 & ((1 << value_bits) - 1), value_bits);
            }
        } else {
            // Keep quotients short: a small `k` on a wide value writes thousands of zero bits.
            let max_k = raw_mode as u32 - 2;
            let widest = block.iter().map(|&v| zigzag(v)).max().unwrap_or(0);
            let min_k = (32 - (widest >> 4).leading_zeros()).min(max_k);
            let k = if inflate {
                max_k
            } else {
                min_k + (rng.next_u64() % u64::from(max_k - min_k + 1)) as u32
            };
            writer.put(u64::from(k) + 1, mode_bits);
            for &value in block {
                let code = zigzag(value);
                let mut quotient = code >> k;
                if std::mem::take(&mut inflate) {
                    quotient = (((1u32 << value_bits) - 1) >> k) + 1 + (rng.next_u64() % 3) as u32;
                }
                writer.unary(quotient);
                writer.put(u64::from(code) & ((1 << k) - 1), k);
            }
        }
    }
    writer.bytes
}

fn section(payload: &[u8]) -> Vec<u8> {
    let mut out = (payload.len() as u32).to_le_bytes().to_vec();
    out.extend_from_slice(payload);
    out
}

fn header() -> Vec<u8> {
    let mut out = NRW1_MAGIC.to_vec();
    out.extend_from_slice(&NRW1_VERSION_CRC.to_le_bytes());
    out
}

fn load(fields: &[(Kind, usize)], data: &[u8]) -> io::Result<Vec<Vec<i32>>> {
    let mut reader = NrwReader::new(data)?;
    let mut tensors = Vec::new();
    for &(kind, count) in fields {
        tensors.push(match kind {
            Kind::I8 => {
                let mut values = vec![0x55i8; count];
                reader.read_rice_i8(&mut values)?;
                values.into_iter().map(i32::from).collect()
            }
            Kind::I16 => {
                let mut values = vec![0x5555i16; count];
                reader.read_rice_i16(&mut values)?;
                values.into_iter().map(i32::from).collect()
            }
            Kind::I32 => {
                let mut values = vec![0x5555_5555i32; count];
                reader.read_i32_slice(&mut values)?;
                values
            }
        });
    }
    reader.expect_eof()?;
    Ok(tensors)
}

fn write_case(out: &mut impl Write, fields: &[(Kind, usize)], data: &[u8]) -> io::Result<()> {
    let layout = if fields.is_empty() {
        "-".to_owned()
    } else {
        csv(fields
            .iter()
            .map(|(kind, count)| format!("{}{count}", kind.tag())))
    };
    let hex = if data.is_empty() {
        "-".to_owned()
    } else {
        data.iter().map(|byte| format!("{byte:02x}")).collect()
    };
    let outcome = match load(fields, data) {
        Ok(tensors) => {
            let rows: Vec<String> = tensors.iter().map(|tensor| csv(tensor.iter())).collect();
            format!("ok:{}", rows.join(";"))
        }
        Err(error) => match error.kind() {
            io::ErrorKind::UnexpectedEof => "eof".to_owned(),
            io::ErrorKind::InvalidData => "invalid".to_owned(),
            kind => panic!("unexpected NRW1 error: {kind:?}"),
        },
    };
    writeln!(out, "{layout} {hex} {outcome}")
}

fn random_value(kind: Kind, style: u64, rng: &mut SplitMix64) -> i32 {
    let bits = kind.value_bits();
    let word = rng.next_u64();
    match style {
        0 => 0,
        1 => (word % 7) as i32 - 3,
        2 if word % 4 == 0 => (word >> 8) as i32 % 50,
        2 => 0,
        _ => ((word as i64) << (64 - bits) >> (64 - bits)) as i32,
    }
}

fn write_cases(out: &mut impl Write) -> io::Result<()> {
    let mut rng = SplitMix64(0x4e52_5731_2d63_6173);
    let good = header();
    for len in 0..=good.len() {
        write_case(out, &[], &good[..len])?;
    }
    for index in 0..good.len() {
        let mut bad = good.clone();
        bad[index] ^= 1 << (index % 8);
        write_case(out, &[], &bad)?;
    }
    let mut trailing = good.clone();
    trailing.push(0);
    write_case(out, &[], &trailing)?;
    write_case(out, &[(Kind::I8, 0)], &good)?;

    const COUNTS: [usize; 8] = [0, 1, 2, 31, 63, 64, 65, 100];
    for case in 0..240 {
        let field_count = 1 + (rng.next_u64() % 3) as usize;
        let inflate_at = (case % 9 == 4).then(|| (rng.next_u64() as usize) % field_count);
        let mut fields = Vec::new();
        let mut data = header();
        let mut spans = Vec::new();
        for index in 0..field_count {
            let kind = [Kind::I8, Kind::I16, Kind::I32][(rng.next_u64() % 3) as usize];
            let count = COUNTS[(rng.next_u64() % COUNTS.len() as u64) as usize];
            let style = rng.next_u64() % 4;
            let values: Vec<i32> = (0..count)
                .map(|_| random_value(kind, style, &mut rng))
                .collect();
            let payload = encode(kind, &values, inflate_at == Some(index), &mut rng);
            spans.push((data.len(), payload.len()));
            data.extend(section(&payload));
            fields.push((kind, count));
        }
        write_case(out, &fields, &data)?;

        let (start, len) = spans[(rng.next_u64() as usize) % spans.len()];
        let mut mutants: Vec<Vec<u8>> = Vec::new();
        mutants.push(data[..8 + (rng.next_u64() as usize) % (data.len() - 7)].to_vec());
        mutants.push([data.as_slice(), &[0]].concat());
        let mut flipped = data.clone();
        let bit = (rng.next_u64() as usize) % (8 * (data.len() - 8));
        flipped[8 + bit / 8] ^= 1 << (bit % 8);
        mutants.push(flipped);
        // Same payload bytes, one fewer or one more claimed by the length prefix.
        for delta in [-1i64, 1] {
            let mut resized = data.clone();
            let claimed = (len as i64 + delta).max(0) as u32;
            resized[start..start + 4].copy_from_slice(&claimed.to_le_bytes());
            mutants.push(resized);
        }
        // A whole padding byte inside the section.
        let mut padded = data.clone();
        padded.insert(start + 4 + len, 0);
        padded[start..start + 4].copy_from_slice(&(len as u32 + 1).to_le_bytes());
        mutants.push(padded);
        if len > 0 {
            let mut dirty = data.clone();
            dirty[start + 4 + len - 1] |= 0x80;
            mutants.push(dirty);
        }
        let mut shifted = fields.clone();
        shifted[0].1 += 1;
        write_case(out, &shifted, &data)?;
        if fields[0].1 > 0 {
            shifted[0].1 -= 2;
            write_case(out, &shifted, &data)?;
        }
        for mutant in mutants {
            write_case(out, &fields, &mutant)?;
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    run_buffered(write_cases)
}
