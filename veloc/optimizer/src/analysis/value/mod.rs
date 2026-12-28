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
pub(super) use sparse::ValueFacts;
