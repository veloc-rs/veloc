//! Optimization passes organized by category.

use cranelift_entity::SecondaryMap;
use std::collections::VecDeque;
use veloc_mir::Block;

pub mod affine;
pub mod bits;
pub mod cse;
pub mod cvp;
pub mod dce;
pub mod expression;
pub mod if_conversion;
pub mod inline;
pub mod licm;
pub mod load_cse;
pub mod loop_memory;
pub mod mem2reg;
pub mod memory;
pub mod params;
pub mod partial_inline;
pub mod predicates;
pub mod rotate;
pub mod sccp;
pub mod simplify;
pub mod simplify_cfg;
pub mod sroa;
pub mod strength;
pub mod threading;

pub use dce::DcePass;
pub use expression::ExpressionPass;
pub use memory::MemoryPass;
pub use simplify::SimplifyPass;

#[derive(Default)]
struct BlockWorklist {
    queue: VecDeque<Block>,
    queued: SecondaryMap<Block, bool>,
}

impl BlockWorklist {
    fn new(blocks: impl IntoIterator<Item = Block>) -> Self {
        let mut work = Self::default();
        for block in blocks {
            work.push(block);
        }
        work
    }

    fn push(&mut self, block: Block) {
        if !self.queued[block] {
            self.queued[block] = true;
            self.queue.push_back(block);
        }
    }

    fn pop(&mut self) -> Option<Block> {
        let block = self.queue.pop_front()?;
        self.queued[block] = false;
        Some(block)
    }
}
