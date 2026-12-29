use super::{Fact, ValueFacts, range::IntRange};
use bitvec::vec::BitVec;
use cranelift_entity::SecondaryMap;
use veloc_mir::{
    Block, EdgeRef, FuncBody, Inst, InstView, IntCC, Successor, Value, dfg::DataFlowGraph,
};

fn selector_fact(view: InstView<'_>, mut fact: impl FnMut(Value) -> Fact) -> Fact {
    match view {
        InstView::Br { condition, .. } => fact(condition),
        InstView::BrTable { index, .. } => fact(index),
        _ => Fact::Varying,
    }
}

/// Yield positions in storage order. Clamping the upper bound includes the
/// default slot exactly when the index can exceed the last explicit case.
fn executable_successors(view: InstView<'_>, selector: Fact) -> impl Iterator<Item = usize> {
    let mut filter = None;
    let indices = match (view, selector) {
        (_, Fact::Unknown) => 0..0,
        (InstView::Br { .. }, Fact::Constant(c)) => {
            let i = usize::from(c.to_bits() == 0);
            i..i + 1
        }
        (InstView::BrTable { table, .. }, Fact::Constant(c)) => {
            let i = c.to_bits().min((table.len() - 1) as u64) as usize;
            i..i + 1
        }
        (InstView::BrTable { table, .. }, Fact::Integer { range, bits }) => {
            let default = table.len() - 1;
            let slot = |n: u64| n.min(default as u64) as usize;
            filter = Some((default, range, bits));
            slot(range.unsigned_min())..slot(range.unsigned_max()) + 1
        }
        _ => 0..view.successor_count(),
    };
    indices.filter(move |&i| {
        filter.is_none_or(|(default, range, bits)| {
            i == default || (range.contains(i as u64) && bits.allows(i as u64))
        })
    })
}

/// Snapshot the selector before propagation updates the solver. Advance the
/// MIR iterator once, including when the selected case numbers have gaps.
pub(super) fn executable_edges<'a>(
    f: &'a FuncBody,
    inst: Inst,
    facts: &ValueFacts,
) -> impl Iterator<Item = (EdgeRef, Successor<'a>)> + use<'a> {
    let view = f.dfg().inst(inst);
    let selector = selector_fact(view, |v| facts.fact(f, v));
    let mut edges = f.dfg().edges(inst);
    let mut next = 0;
    executable_successors(view, selector).map(move |index| {
        let edge = edges.nth(index - next).expect("valid successor index");
        next = index + 1;
        edge
    })
}

/// A unique occurrence is required even when parallel edges share a target.
pub fn unique_successor(view: InstView<'_>, fact: impl FnMut(Value) -> Fact) -> Option<usize> {
    let mut indices = executable_successors(view, selector_fact(view, fact));
    let first = indices.next()?;
    indices.next().is_none().then_some(first)
}

/// Allocate one contiguous run of bits per reachable terminator. Parallel
/// edges have separate positions even when their destination block is shared.
pub(super) struct ExecutableEdges {
    offsets: SecondaryMap<Block, usize>,
    active: BitVec,
}

const UNREACHED: usize = usize::MAX;

impl Default for ExecutableEdges {
    fn default() -> Self {
        Self {
            offsets: SecondaryMap::with_default(UNREACHED),
            active: BitVec::new(),
        }
    }
}

impl ExecutableEdges {
    pub fn is_executable(&self, block: Block) -> bool {
        self.offsets[block] != UNREACHED
    }

    pub fn enter(&mut self, f: &FuncBody, block: Block) -> bool {
        if self.is_executable(block) {
            return false;
        }
        let start = self.active.len();
        self.offsets[block] = start;
        self.active.resize(start + f.successor_count(block), false);
        true
    }

    fn bit_index(&self, source: Block, index: u32) -> usize {
        debug_assert!(self.is_executable(source));
        self.offsets[source] + index as usize
    }

    pub fn activate(&mut self, source: Block, index: u32) -> bool {
        let bit = self.bit_index(source, index);
        !self.active.replace(bit, true)
    }

    pub fn contains(&self, source: Block, index: u32) -> bool {
        self.is_executable(source) && self.active[self.bit_index(source, index)]
    }
}

/// Only literal comparison bounds are stable across solver iterations.
/// A bound inferred from another SSA value would need an extra use dependency.
pub(super) fn constraint(dfg: &DataFlowGraph, edge: EdgeRef, value: Value) -> Option<IntRange> {
    match dfg.inst(edge.inst) {
        InstView::Br { condition, .. } => {
            let truth = edge.index == 0;
            if condition == value {
                return IntRange::constant(truth.into());
            }
            let InstView::IntCompare { kind, args } = dfg.value_inst_view(condition)? else {
                return None;
            };
            let kind = if truth { kind } else { kind.complement() };
            let [lhs, rhs] = *args;
            if lhs == value {
                IntRange::constraint(kind, dfg.as_scalar_const(rhs)?)
            } else if rhs == value {
                IntRange::constraint(kind.swap(), dfg.as_scalar_const(lhs)?)
            } else {
                None
            }
        }
        InstView::BrTable { index, table } if value == index => {
            let kind = if edge.index as usize == table.len() - 1 {
                IntCC::GeU
            } else {
                IntCC::Eq
            };
            IntRange::constraint(kind, edge.index.into())
        }
        _ => None,
    }
}
