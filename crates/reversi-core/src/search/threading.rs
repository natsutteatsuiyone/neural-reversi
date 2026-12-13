//! Search threads.
//!
//! Thread 0 is the main thread and runs the root search. In the midgame the
//! other threads run Lazy SMP helper searches on the same root: they share
//! results through the transposition table. In the endgame every thread
//! searches the same root as in Simplified ABDADA: the in-flight table keeps
//! threads off the children another thread is searching, and the root epoch
//! stops them all once one thread has completed the root.
//!
//! Reference: <https://github.com/official-stockfish/Stockfish/blob/5b555525d2f9cbff446b7461d1317948e8e21cd1/src/thread.cpp>

mod abort;
mod in_flight;
mod placement;
mod pool;
mod root_epoch;
mod thread;

pub(crate) use abort::AbortState;
pub(in crate::search) use in_flight::{Claim, FreshClaim};
pub(crate) use pool::{ThreadPool, TimerNotifier};
pub(in crate::search) use root_epoch::{RootEpoch, RootEpochState};
pub(in crate::search) use thread::HelperJob;
pub(crate) use thread::{SearchThread, Thread};
