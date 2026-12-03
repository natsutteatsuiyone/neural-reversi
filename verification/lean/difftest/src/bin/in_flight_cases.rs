use std::io;

#[path = "../../../../../crates/reversi-core/src/search"]
mod search {
    #[allow(dead_code)]
    #[path = "threading/in_flight.rs"]
    mod in_flight;

    use std::collections::VecDeque;
    use std::io::{self, Write};

    use flip_scalar_difftest::SplitMix64;
    use in_flight::{Claim, FreshClaim, InFlightTable};

    const POOL: usize = 6;
    const BUCKETS: u64 = 1 << 14;

    #[derive(Clone, Copy)]
    enum Op {
        Fresh(usize),
        Enter(usize),
        Release(usize),
    }

    /// Five hashes of one bucket with distinct tags, and one hash with the
    /// tag of the first in another bucket.
    fn pool(base: u64) -> [u64; POOL] {
        std::array::from_fn(|k| {
            if k < POOL - 1 {
                base.wrapping_add(k as u64 * BUCKETS)
            } else {
                base ^ 1
            }
        })
    }

    /// Plays the operations `choose` picks from the liveness of the claims
    /// made so far, printing the outcome and every hash's count after each.
    fn play(
        out: &mut impl Write,
        hashes: [u64; POOL],
        mut choose: impl FnMut(&[bool]) -> Option<Op>,
    ) -> io::Result<()> {
        let table = InFlightTable::new();
        let mut claims: Vec<Option<Claim<'_>>> = Vec::new();
        let mut live: Vec<bool> = Vec::new();
        write!(out, "{}", hashes.map(|h| h.to_string()).join(" "))?;
        while let Some(op) = choose(&live) {
            let (code, operand, acquired) = match op {
                Op::Fresh(i) => match table.claim_fresh(hashes[i]) {
                    FreshClaim::Acquired(claim) => {
                        claims.push(Some(claim));
                        live.push(true);
                        ('F', i, 1)
                    }
                    FreshClaim::Busy => ('F', i, 0),
                },
                Op::Enter(i) => {
                    claims.push(Some(table.enter(hashes[i])));
                    live.push(true);
                    ('E', i, 1)
                }
                Op::Release(k) => {
                    let mut claim = claims[k].take().expect("live claim");
                    claim.release();
                    live[k] = false;
                    ('R', k, 1)
                }
            };
            write!(out, " {code} {operand} {acquired}")?;
            for hash in hashes {
                write!(out, " {}", table.active_count(hash))?;
            }
        }
        writeln!(out)
    }

    fn scripted(out: &mut impl Write, base: u64, ops: Vec<Op>) -> io::Result<()> {
        let mut ops = VecDeque::from(ops);
        play(out, pool(base), |_| ops.pop_front())
    }

    pub fn write_cases(out: &mut impl Write) -> io::Result<()> {
        use Op::{Enter, Fresh, Release};

        let bases = [
            0,
            1,
            42,
            0xff,
            0x100,
            0x3fff,
            0x4000,
            0xffff_ffff,
            1 << 63,
            u64::MAX,
            u64::MAX - 4 * BUCKETS,
        ];
        for base in bases {
            // A fifth tag finds the bucket full until a way is released.
            scripted(
                out,
                base,
                vec![
                    Fresh(0),
                    Fresh(0),
                    Enter(0),
                    Enter(1),
                    Enter(2),
                    Enter(3),
                    Enter(4),
                    Fresh(4),
                    Fresh(5),
                    Release(0),
                    Fresh(0),
                    Release(1),
                    Fresh(0),
                    Release(3),
                    Fresh(4),
                    Enter(4),
                    Release(2),
                    Release(4),
                    Release(5),
                    Release(6),
                    Release(7),
                    Release(8),
                    Release(9),
                ],
            )?;
        }

        // The count saturates: later searchers go untracked.
        let mut saturate: Vec<Op> = (0..257).map(|_| Enter(0)).collect();
        saturate.push(Fresh(0));
        saturate.push(Release(256));
        saturate.extend((0..256).map(Release));
        saturate.push(Fresh(0));
        scripted(out, 0x1234_5678_9abc_def0, saturate)?;

        let mut rng = SplitMix64(0x1f11_647);
        for _ in 0..400 {
            let base = rng.next_u64() >> (rng.next_u64() % 64);
            let mut steps = 48;
            play(out, pool(base), |live| {
                if steps == 0 {
                    return None;
                }
                steps -= 1;
                let pick = rng.next_u64();
                let hash = (pick >> 8) as usize % POOL;
                let held: Vec<usize> = (0..live.len()).filter(|&k| live[k]).collect();
                Some(match pick % 8 {
                    0..=2 => Fresh(hash),
                    3..=4 => Enter(hash),
                    _ if held.is_empty() => Enter(hash),
                    _ => Release(held[(pick >> 16) as usize % held.len()]),
                })
            })?;
        }
        Ok(())
    }
}

fn main() -> io::Result<()> {
    flip_scalar_difftest::run_buffered(search::write_cases)
}
