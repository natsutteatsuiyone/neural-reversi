//! Iterators over generated move lists.

use super::{Move, MoveList};

impl MoveList {
    /// Returns an iterator that yields moves in order of decreasing value.
    ///
    /// Each yielded move is overwritten in the list, so the list no longer
    /// holds every move once a move has been taken.
    #[inline]
    pub fn best_first_iter(&mut self) -> BestFirstMoveIterator<'_> {
        BestFirstMoveIterator {
            moves: &mut self.moves,
            current: 0,
        }
    }
}

/// Lazy-sorting iterator that yields moves in order of decreasing evaluation value.
///
/// This iterator implements a selection-sort approach, finding the best remaining
/// move on each call to `next()`. This is more efficient than full sorting when
/// only the first few moves are needed, which is common in alpha-beta search
/// due to early cutoffs.
///
/// Ties go to the lowest remaining slot. The first remaining move takes the
/// slot of each yielded move, so that is not always the original order.
pub struct BestFirstMoveIterator<'a> {
    moves: &'a mut [Move],
    current: usize,
}

impl Iterator for BestFirstMoveIterator<'_> {
    type Item = Move;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let len = self.moves.len();
        let current = self.current;
        if current >= len {
            return None;
        }

        // SAFETY: `current < len`; all pointers stay within `0..len`.
        unsafe {
            let base_ptr = self.moves.as_mut_ptr();
            let current_ptr = base_ptr.add(current);

            let mut max_ptr = current_ptr;
            let mut max_val = (*current_ptr).value;

            let mut ptr = current_ptr.add(1);
            let end_ptr = base_ptr.add(len);

            while ptr < end_ptr {
                let val = (*ptr).value;
                if val > max_val {
                    max_val = val;
                    max_ptr = ptr;
                }
                ptr = ptr.add(1);
            }

            let result = *max_ptr;
            if max_ptr != current_ptr {
                *max_ptr = *current_ptr;
            }

            self.current = current + 1;
            Some(result)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.moves.len() - self.current;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for BestFirstMoveIterator<'_> {}
