//! SSA values and executable successor occurrences reach a joint fixed point.
use super::{Fact, KnownBits, edges, range};
use crate::Profile;
use crate::rewrite::{self, Fold};
use alloc::collections::VecDeque;
use cranelift_entity::SecondaryMap;
use veloc_mir::{Block, EdgeRef, FuncBody, Inst, InstView, Opcode, Value, ValueDef};

/// Results for one immutable function. The worklist and widening counters are
/// discarded before clients query these facts.
#[derive(Default)]
pub struct ValueFacts {
    values: SecondaryMap<Value, Fact>,
    edges: edges::ExecutableEdges,
}

impl ValueFacts {
    pub(in crate::analysis) fn compute(f: &FuncBody, profile: &Profile) -> Self {
        Solver::new(f).solve(profile)
    }

    pub fn is_executable(&self, block: Block) -> bool {
        self.edges.is_executable(block)
    }

    pub fn is_edge_executable(&self, f: &FuncBody, edge: EdgeRef) -> bool {
        let source = f
            .layout()
            .inst_block(edge.inst)
            .expect("attached terminator");
        self.edges.contains(source, edge.index)
    }

    pub fn fact(&self, f: &FuncBody, value: Value) -> Fact {
        match f.dfg().value_def(value) {
            ValueDef::Const(_) => f
                .dfg()
                .as_scalar_const(value)
                .map_or(Fact::Varying, Fact::Constant),
            ValueDef::StackSlot { .. } | ValueDef::FunctionParam(_) => Fact::Varying,
            _ => self.values[value],
        }
    }

    /// Refine a source operand before projecting it onto the target parameter.
    pub fn fact_on_edge(&self, f: &FuncBody, value: Value, edge: EdgeRef) -> Fact {
        let global = self.fact(f, value);
        if matches!(global, Fact::Unknown | Fact::Constant(_)) {
            return global;
        }
        let Some(allowed) = edges::constraint(f.dfg(), edge, value) else {
            return global;
        };
        let Some(range) = global.range(f.dfg().value_type(value)) else {
            return global;
        };
        let refined = range.intersect(&allowed);
        if refined.is_empty() || refined == range {
            return global;
        }
        Fact::integer(refined, global.bits())
    }
}

struct Solver<'f> {
    f: &'f FuncBody,
    facts: ValueFacts,
    extensions: SecondaryMap<Value, usize>,
    incoming: SecondaryMap<Block, usize>,
    // Only popped instructions may be rescheduled. Both unreachable and
    // already queued instructions stay false.
    ready: SecondaryMap<Inst, bool>,
    work: VecDeque<Inst>,
    evaluations: u64,
    updates: u64,
}

impl<'f> Solver<'f> {
    fn new(f: &'f FuncBody) -> Self {
        Self {
            f,
            facts: ValueFacts::default(),
            extensions: SecondaryMap::new(),
            incoming: SecondaryMap::new(),
            ready: SecondaryMap::new(),
            work: VecDeque::new(),
            evaluations: 0,
            updates: 0,
        }
    }

    fn solve(mut self, profile: &Profile) -> ValueFacts {
        self.activate(self.f.entry_block());
        while let Some(inst) = self.work.pop_front() {
            // A self-loop can wake its own terminator during propagation.
            self.ready[inst] = true;
            if self.f.dfg().opcode(inst).is_terminator() {
                self.visit_terminator(inst);
            } else {
                self.evaluations += 1;
                self.visit_inst(inst);
            }
        }
        profile.count("sccp.evaluations", self.evaluations);
        profile.count("sccp.updates", self.updates);
        self.facts
    }

    fn activate(&mut self, block: Block) {
        if self.facts.edges.enter(self.f, block) {
            self.work.extend(self.f.layout().block_insts(block));
        }
    }

    fn update(&mut self, value: Value, input: Fact) {
        if let Some(next) = self.facts.values[value].join_changed(input) {
            self.publish(value, next);
        }
    }

    fn update_param(&mut self, block: Block, value: Value, input: Fact) {
        let Some(mut next) = self.facts.values[value].join_changed(input) else {
            return;
        };
        // Loop feedback passes through parameters. Allow one range extension
        // per executable incoming occurrence plus one repeat before widening.
        if matches!(next, Fact::Integer { .. }) {
            let extensions = &mut self.extensions[value];
            if *extensions > self.incoming[block] {
                next = Fact::Varying;
            } else {
                *extensions += 1;
            }
        }
        self.publish(value, next);
    }

    fn publish(&mut self, value: Value, next: Fact) {
        self.facts.values[value] = next;
        self.updates += 1;
        for site in self.f.dfg().uses(value) {
            let inst = site.inst();
            if self.ready[inst] {
                self.ready[inst] = false;
                self.work.push_back(inst);
            }
        }
    }

    fn visit_terminator(&mut self, inst: Inst) {
        let f = self.f;
        let source = f.layout().inst_block(inst).unwrap();
        for (reference, edge) in edges::executable_edges(f, inst, &self.facts) {
            if self.facts.edges.activate(source, reference.index) {
                self.incoming[edge.block] += 1;
                self.activate(edge.block);
            }
            // Previously activated edges can carry new argument facts.
            for (&param, &arg) in f.dfg().block_params(edge.block).iter().zip(edge.args) {
                let input = self.facts.fact_on_edge(f, arg, reference);
                self.update_param(edge.block, param, input);
            }
        }
    }

    fn visit_inst(&mut self, inst: Inst) {
        let f = self.f;
        let dfg = f.dfg();
        let results = dfg.inst_results(inst);
        if results.is_empty() {
            return;
        }
        let args = dfg.operands(inst);
        let fact = |v| self.facts.fact(f, v);
        let next = if !rewrite::can_fold(dfg.opcode(inst)) {
            Fact::Varying
        } else if let Some(folds) = rewrite::fold_with_args(dfg, inst, args, |v| fact(v).constant())
        {
            for (&value, fold) in results.iter().zip(folds) {
                let result = match fold {
                    Fold::Operand(i) => self.facts.fact(f, args[i]),
                    Fold::Constant(c) => Fact::Constant(c),
                };
                self.update(value, result);
            }
            return;
        } else {
            evaluate(f, inst, fact)
        };
        for &value in results {
            self.update(value, next);
        }
    }
}

/// Infer a result when the generated folds cannot decide it.
fn evaluate(f: &FuncBody, inst: Inst, fact: impl Fn(Value) -> Fact) -> Fact {
    let dfg = f.dfg();
    let args = dfg.operands(inst);
    // A pending arm must not suppress facts from the other arm.
    if dfg.opcode(inst) == Opcode::Select {
        return fact(args[0]).select(fact(args[1]), fact(args[2]));
    }
    if args.iter().any(|&v| fact(v) == Fact::Unknown) {
        return Fact::Unknown;
    }
    // Multi-result operations may still fold once all inputs arrive.
    let &[result] = dfg.inst_results(inst) else {
        return Fact::Varying;
    };
    if let InstView::IntCompare { kind, args } = dfg.inst(inst)
        && matches!(kind, veloc_mir::IntCC::Eq | veloc_mir::IntCC::Ne)
    {
        let [a, b] = args.map(|v| fact(v).bits());
        if a.one & b.zero != 0 || b.one & a.zero != 0 {
            return Fact::Constant((kind == veloc_mir::IntCC::Ne).into());
        }
    }
    let output = range::evaluate(dfg, inst, &fact).unwrap_or(Fact::Varying);
    if let Some(bits) = KnownBits::evaluate(f, inst, result, |v| fact(v).bits())
        && let Some(range) = output.range(dfg.value_type(result))
    {
        return Fact::integer(range, bits);
    }
    output
}
