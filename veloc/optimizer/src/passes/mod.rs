//! Optimization passes organized by category.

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
