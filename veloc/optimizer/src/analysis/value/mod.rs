//! Sparse integer facts and contextual queries over immutable MIR.
pub mod bits;
mod edges;
mod fact;
mod info;
mod path;
mod query;
pub mod range;
mod sparse;

pub use bits::KnownBits;
pub use edges::unique_successor;
pub use fact::Fact;
pub use info::ValueInfo;
pub use path::PathFacts;
pub use query::ValueQuery;
pub(super) use sparse::ValueFacts;
pub(crate) use sparse::evaluate;

use veloc_mir::Type;

/// Scalar domains supported by range and known-bit propagation.
pub(crate) fn integer_width(ty: Type) -> Option<u32> {
    match ty {
        Type::BOOL | Type::I8 | Type::I16 | Type::I32 | Type::I64 => ty.element_bits(),
        _ => None,
    }
}

pub(crate) fn integer_mask(ty: Type) -> Option<u64> {
    Some(u64::MAX >> (64 - integer_width(ty)?))
}
