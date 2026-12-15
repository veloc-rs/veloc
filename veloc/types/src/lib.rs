//! Shared types, compact representation and interned signature storage.
//! No dependency on MIR entities, instruction containers or code generation.
#![no_std]
#![feature(const_trait_impl, const_cmp, derive_const)]

extern crate alloc;

mod comparison;
pub use comparison::{FloatCC, IntCC};

mod effects;
pub use effects::{MemFlags, MemoryEffect, OpTraits, Region};

mod signature;
pub use signature::{CallConv, SigId, Signature, Signatures};

mod layout;
pub use layout::{DataLayout, TypeLayout};
mod memory;
pub use memory::{MemoryLocation, ranges_may_overlap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scalar {
    Int(u32),
    Float(u32),
    Bool,
    Ptr,
}

impl Scalar {
    #[inline]
    pub const fn element_bits(self) -> Option<u32> {
        match self {
            Self::Int(bits) | Self::Float(bits) => Some(bits),
            Self::Bool => Some(1),
            Self::Ptr => None,
        }
    }
}

/// Minimum lanes and whether they are multiplied by runtime vscale.
pub type Shape = (u16, bool);

/// Maximum representable minimum lane count.
pub const MAX_VECTOR_LANES: u16 = 1 << 15;

mod r#type;
pub use r#type::{ScalarType, Type, TypeSet, VectorType};

/// Storage size in the IR's byte-addressed representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeSize {
    Fixed(u32),
    Scalable { min_bytes: u32 },
}

impl TypeSize {
    #[inline]
    pub const fn fixed_bytes(self) -> Option<u32> {
        match self {
            Self::Fixed(bytes) => Some(bytes),
            _ => None,
        }
    }
}

/// Logical bits, preserving runtime scale. Equal minima do not imply equal sizes.
#[derive(Debug, Clone, Copy)]
#[derive_const(PartialEq, Eq)]
pub enum TypeBits {
    Fixed(u32),
    Scalable { min_bits: u32 },
}

impl TypeBits {
    #[inline]
    pub const fn fixed_bits(self) -> Option<u32> {
        match self {
            Self::Fixed(bits) => Some(bits),
            _ => None,
        }
    }
    #[inline]
    pub const fn min_bits(self) -> u32 {
        match self {
            Self::Fixed(bits) | Self::Scalable { min_bits: bits } => bits,
        }
    }
}
