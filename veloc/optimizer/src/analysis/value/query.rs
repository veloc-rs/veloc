//! Bounded, demand-driven queries over a converged, immutable snapshot.
use super::{
    Fact, KnownBits, ValueFacts,
    bits::width_mask,
    range::{self, IntRange},
};
use crate::rewrite::{self, Fold};
use hashbrown::HashMap;
use smallvec::SmallVec;
use veloc_mir::{
    Block, EdgeRef, FuncBody, Inst, InstView, Opcode, ScalarConst, Successor, Value, ValueDef,
};

type Inputs<'a> = SmallVec<[(EdgeRef, Successor<'a>); 2]>;

pub struct ValueQuery<'a> {
    f: &'a FuncBody,
    facts: &'a ValueFacts,
    // Keep only the current block's projection. Consumers visit in layout order.
    inputs: Option<(Block, Inputs<'a>)>,
    local: HashMap<Value, Fact>,
}

impl<'a> ValueQuery<'a> {
    pub(in crate::analysis) fn new(f: &'a FuncBody, facts: &'a ValueFacts) -> Self {
        Self {
            f,
            facts,
            inputs: None,
            local: HashMap::new(),
        }
    }

    pub fn function(&self) -> &'a FuncBody {
        self.f
    }

    pub fn is_executable(&self, block: Block) -> bool {
        self.facts.is_executable(block)
    }

    pub fn is_edge_executable(&self, edge: EdgeRef) -> bool {
        self.facts.is_edge_executable(self.f, edge)
    }

    pub fn fact(&self, value: Value) -> Fact {
        self.facts.fact(self.f, value)
    }

    pub fn fact_on_edge(&self, value: Value, edge: EdgeRef) -> Fact {
        self.facts.fact_on_edge(self.f, value, edge)
    }

    /// Limit total successor visits, including other targets of large tables.
    /// An empty list means no local proof is available.
    fn inputs(&mut self, block: Block) -> &[(EdgeRef, Successor<'a>)] {
        const MAX_VISITS: usize = 32;
        if self.inputs.as_ref().is_none_or(|(b, _)| *b != block) {
            self.local.clear();
            let mut inputs = Inputs::new();
            let mut remaining = MAX_VISITS;
            'preds: for &pred in self.f.cfg().preds(block) {
                for (edge, dest) in self.f.outgoing_edges(pred) {
                    if remaining == 0 {
                        inputs.clear();
                        break 'preds;
                    }
                    remaining -= 1;
                    if dest.block == block && self.is_edge_executable(edge) {
                        inputs.push((edge, dest));
                    }
                }
            }
            self.inputs = Some((block, inputs));
        }
        &self.inputs.as_ref().unwrap().1
    }

    /// Entry constraints apply to definitions that dominate the block. Values
    /// defined in this block may have another incarnation on a loop backedge.
    pub fn fact_at(&mut self, value: Value, inst: Inst) -> Fact {
        let block = self.f.layout().inst_block(inst).unwrap();
        let global = self.fact(value);
        if matches!(global, Fact::Constant(_) | Fact::Unknown) {
            return global;
        }
        if self.inputs.as_ref().is_some_and(|(b, _)| *b == block)
            && let Some(&fact) = self.local.get(&value)
        {
            return fact;
        }
        let local = match self.f.dfg().value_def(value) {
            ValueDef::Inst(def) => self.f.layout().inst_block(def) == Some(block),
            ValueDef::BlockParam(b, _) => b == block,
            _ => false,
        };
        if local {
            return global;
        }
        let (f, facts) = (self.f, self.facts);
        let result = self
            .inputs(block)
            .iter()
            .map(|(edge, _)| facts.fact_on_edge(f, value, *edge))
            .reduce(Fact::join)
            .unwrap_or(global);
        self.local.insert(value, result);
        result
    }

    pub fn range_at(&mut self, value: Value, inst: Inst) -> Option<IntRange> {
        self.fact_at(value, inst)
            .range(self.f.dfg().value_type(value))
    }

    pub fn known_bits_at(&mut self, value: Value, inst: Inst) -> KnownBits {
        self.fact_at(value, inst).bits()
    }

    pub fn is_non_negative_at(&mut self, value: Value, inst: Inst) -> bool {
        let mask = width_mask(self.f, value);
        mask != 0 && self.known_bits_at(value, inst).zero & ((mask >> 1) + 1) != 0
    }

    pub fn is_non_zero_at(&mut self, value: Value, inst: Inst) -> bool {
        let fact = self.fact_at(value, inst);
        fact.range(self.f.dfg().value_type(value))
            .is_some_and(|r| !r.contains(0) || fact.bits().one != 0)
    }

    /// Evaluate an operation on each coherent tuple of block arguments.
    /// No instruction is speculated or cloned. All live edges must agree.
    pub fn constant_at(&mut self, inst: Inst) -> Option<ScalarConst> {
        let f = self.f;
        let facts = self.facts;
        let dfg = f.dfg();
        if dfg.inst_results(inst).len() != 1 || !rewrite::can_fold(dfg.opcode(inst)) {
            return None;
        }
        let block = f.layout().inst_block(inst)?;
        let args = dfg.operands(inst);
        let local_param = |v| match dfg.value_def(v) {
            ValueDef::BlockParam(b, index) if b == block => Some(index as usize),
            _ => None,
        };
        if !args.iter().any(|&v| local_param(v).is_some()) {
            if matches!(dfg.inst(inst), InstView::IntCompare { .. })
                || matches!(dfg.opcode(inst), Opcode::Select | Opcode::IEqz)
            {
                return range::evaluate(dfg, inst, |v| self.fact_at(v, inst))?.constant();
            }
            return None;
        }
        let mut common = None;
        for &(edge, dest) in self.inputs(block) {
            let constant = |v| {
                if let Some(i) = local_param(v) {
                    facts.fact_on_edge(f, dest.args[i], edge).constant()
                } else {
                    facts.fact(f, v).constant()
                }
            };
            let folds = rewrite::fold_with_args(dfg, inst, args, constant)?;
            let c = match folds.as_slice() {
                [Fold::Constant(c)] => *c,
                [Fold::Operand(i)] => constant(args[*i])?,
                _ => return None,
            };
            if common.is_some_and(|previous| previous != c) {
                return None;
            }
            common = Some(c);
        }
        common
    }
}
