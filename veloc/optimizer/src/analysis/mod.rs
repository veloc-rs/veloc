//! Function-scoped analysis caches and MIR value propagation for optimizer passes.
mod manager;
pub mod value;

pub use manager::AnalysisManager;
