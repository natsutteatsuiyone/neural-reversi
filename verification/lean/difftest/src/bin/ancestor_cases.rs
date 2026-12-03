use std::io;

mod board {
    #[derive(Clone, Copy)]
    pub struct Board;

    impl Board {
        pub fn from_bitboards(_: u64, _: u64) -> Self {
            Self
        }
    }
}

mod probcut {
    #[derive(Clone, Copy)]
    pub enum Selectivity {
        None,
    }
}

mod score {
    #[derive(Clone, Copy, PartialEq, PartialOrd)]
    pub struct Score(pub i32);

    impl Score {
        pub const ZERO: Self = Self(0);
    }
}

mod types {
    pub type Depth = u32;
}

/// Stand-in for the transposition table: an entry cuts when its score
/// reaches beta.
mod transposition_table {
    use std::cell::RefCell;
    use std::collections::HashMap;

    use crate::board::Board;
    use crate::probcut::Selectivity;
    use crate::score::Score;
    use crate::types::Depth;

    #[derive(Default)]
    pub struct TranspositionTable(pub RefCell<HashMap<u64, Score>>);

    pub struct TTData(Score);

    impl TTData {
        pub fn can_cut(&self, beta: Score, _: Depth, _: Selectivity, _: bool) -> bool {
            self.0 >= beta
        }

        pub fn score(&self) -> Score {
            self.0
        }
    }

    impl TranspositionTable {
        pub fn lookup(&self, _: &Board, hash: u64) -> Option<TTData> {
            self.0.borrow().get(&hash).copied().map(TTData)
        }
    }
}

#[path = "../../../../../crates/reversi-core/src/search"]
mod search {
    #[allow(dead_code)]
    #[path = "endgame/ancestors.rs"]
    mod ancestors;

    use std::io::{self, Write};

    use ancestors::{AncestorMark, AncestorStack};
    use flip_scalar_difftest::SplitMix64;

    use crate::board::Board;
    use crate::probcut::Selectivity;
    use crate::score::Score;
    use crate::transposition_table::TranspositionTable;

    const CHECK_INTERVAL: u64 = 1024;

    fn pop(
        out: &mut impl Write,
        stack: &mut AncestorStack,
        frames: &mut Vec<Option<AncestorMark>>,
    ) -> io::Result<()> {
        let Some(frame) = frames.pop() else {
            return Ok(());
        };
        match stack.pop(frame) {
            Some(score) => write!(out, " O,{}", score.0),
            None => write!(out, " O,-"),
        }
    }

    /// Plays one well-nested history: frames are pushed and popped in LIFO
    /// order, and an unwinding search only pops.
    fn play(
        out: &mut impl Write,
        rng: &mut SplitMix64,
        steps: usize,
        pushes: u64,
    ) -> io::Result<()> {
        let tt = TranspositionTable::default();
        let mut stack = AncestorStack::default();
        stack.clear(0);
        let mut frames = Vec::new();
        let mut n_nodes = 0;
        write!(out, "A")?;
        for _ in 0..steps {
            if stack.is_unwinding() {
                pop(out, &mut stack, &mut frames)?;
                continue;
            }
            let pick = rng.next_u64();
            let hash = 1 + (pick >> 8) % 6;
            let score = ((pick >> 16) % 5) as i32 - 2;
            match pick % (pushes + 5) {
                0 => {
                    frames.push(None);
                    write!(out, " N")?;
                }
                1 => {
                    tt.0.borrow_mut().insert(hash, Score(score));
                    write!(out, " S,{hash},{score}")?;
                }
                2 => {
                    n_nodes += CHECK_INTERVAL;
                    for nodes in [n_nodes - 1, n_nodes] {
                        let due = stack.is_check_due(nodes);
                        let cut = due && stack.check_tt_due(nodes, &tt, Selectivity::None);
                        write!(out, " C,{nodes},{},{}", u8::from(due), u8::from(cut))?;
                        if cut {
                            break;
                        }
                    }
                }
                3 | 4 => pop(out, &mut stack, &mut frames)?,
                _ => {
                    let board = Board::from_bitboards(hash, 0);
                    let mark = stack.push(board, hash, 20, Score(score));
                    write!(out, " P,{hash},{score},{}", u8::from(mark.is_some()))?;
                    frames.push(mark);
                }
            }
        }
        while !frames.is_empty() {
            pop(out, &mut stack, &mut frames)?;
        }
        writeln!(out)
    }

    pub fn write_cases(out: &mut impl Write) -> io::Result<()> {
        for count in [0, 1, 7, 8, 32, 33] {
            for real_cut in [false, true] {
                let mut stack = AncestorStack::default();
                let mut frames = Vec::new();
                let tt = TranspositionTable::default();
                let board = Board::from_bitboards(1, 0);
                write!(out, "A")?;
                for _ in 0..count {
                    let mark = stack.push(board, 1, 20, Score(0));
                    write!(out, " P,1,0,{}", u8::from(mark.is_some()))?;
                    frames.push(mark);
                }
                if real_cut {
                    tt.0.borrow_mut().insert(1, Score(7));
                    let cut = stack.check_tt_due(CHECK_INTERVAL, &tt, Selectivity::None);
                    write!(out, " S,1,7 C,{CHECK_INTERVAL},1,{}", u8::from(cut))?;
                }
                stack.trigger_speculation_unwind();
                write!(out, " T,{}", u8::from(stack.is_unwinding()))?;
                while frames.len() > 1 {
                    pop(out, &mut stack, &mut frames)?;
                }
                stack.clear_speculation_unwind();
                write!(out, " F,{}", u8::from(stack.is_unwinding()))?;
                pop(out, &mut stack, &mut frames)?;
                writeln!(out)?;
            }
        }
        let mut rng = SplitMix64(0xa9ce_5704);
        for case in 0..600 {
            // Push-heavy histories reach the capacity of the stack.
            let pushes = if case % 4 == 0 { 12 } else { 3 };
            play(out, &mut rng, 96, pushes)?;
        }
        Ok(())
    }
}

fn main() -> io::Result<()> {
    flip_scalar_difftest::run_buffered(search::write_cases)
}
