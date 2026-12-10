use flip_scalar_difftest::{SplitMix64, csv, run_buffered};
use std::io::{self, Write};

include!(concat!(env!("OUT_DIR"), "/placement_source.rs"));

const L3_SIZES: [u32; 4] = [0, 32 << 20, 96 << 20, u32::MAX];

fn main() -> io::Result<()> {
    run_buffered(|out| {
        let mut rng = SplitMix64(0x7069_6e2d_6f72_6465);
        for case in 0..768u64 {
            let count = (rng.next_u64() % 33) as usize;
            let groups = 1 + rng.next_u64() % 3;
            let smt = 1 + (rng.next_u64() % 4) as u8;
            // `(group, index)` names one logical CPU, so it never repeats.
            let mut cpus: Vec<Cpu> = (0..count as u64)
                .map(|n| {
                    let index = (n / groups) as u8;
                    Cpu {
                        id: (rng.next_u64() % 1024) as u32,
                        group: (n % groups) as u16,
                        index,
                        core: if case % 4 == 0 {
                            (rng.next_u64() % 6) as u8
                        } else {
                            index / smt * smt
                        },
                        llc: (rng.next_u64() % 4) as u8,
                        l3_size: L3_SIZES[(rng.next_u64() % 4) as usize],
                    }
                })
                .collect();
            for i in (1..cpus.len()).rev() {
                cpus.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
            }
            let records: Vec<String> = cpus
                .iter()
                .map(|cpu| {
                    format!(
                        "{},{},{},{},{},{}",
                        cpu.id, cpu.group, cpu.index, cpu.core, cpu.llc, cpu.l3_size
                    )
                })
                .collect();
            let input = if records.is_empty() {
                "-".to_owned()
            } else {
                records.join(";")
            };
            writeln!(out, "{input}|{}", csv(fill_order(cpus)))?;
        }
        Ok(())
    })
}
