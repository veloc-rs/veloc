#![no_std]
extern crate alloc;

pub mod dataflow;
mod dominance;
pub use dominance::Dominance;
pub mod graph;
pub mod liveness;
pub mod stack;

pub use liveness::*;

/// MIR dominance analysis; the graph algorithm is shared with IR validation.
pub type Dominators = graph::DominatorTree<veloc_mir::Block>;
