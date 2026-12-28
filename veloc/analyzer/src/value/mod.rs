//! Sparse integer facts and contextual queries over immutable MIR.
pub mod bits;
mod edges;
mod fact;
mod path;
mod query;
pub mod range;
mod sparse;

pub use bits::KnownBits;
pub use edges::unique_successor;
pub use fact::Fact;
pub use path::PathFacts;
pub use query::ValueQuery;
use smallvec::SmallVec;
pub(crate) use sparse::ValueFacts;
use veloc_mir::{Inst, Opcode, ScalarConst, Value, dfg::DataFlowGraph};

/// A replacement for one instruction result. Operand indices refer to the
/// original argument order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fold {
    Operand(usize),
    Constant(ScalarConst),
}

/// The optimizer supplies its generated, effect- and trap-aware MIR rules.
/// Rules must be deterministic for a given implementation type, which keys
/// the analysis cache. A successful fold describes every result in order
/// and must permit erasing the instruction for the supplied constants.
pub trait Folding: 'static {
    fn can_fold(opcode: Opcode) -> bool;
    fn fold(
        dfg: &DataFlowGraph,
        inst: Inst,
        constant: impl FnMut(Value) -> Option<ScalarConst>,
    ) -> Option<SmallVec<[Fold; 2]>>;
}
