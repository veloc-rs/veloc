//! SSA values and executable successor occurrences reach a joint fixed point.
use super::{
    Fact, KnownBits, edges,
    range::{self, IntRange},
};
use crate::Profile;
use crate::rewrite::{self, Fold};
use alloc::collections::VecDeque;
use cranelift_entity::SecondaryMap;
use smallvec::{SmallVec, smallvec};
use veloc_mir::{Block, EdgeRef, FuncBody, Inst, InstView, IntCC, Opcode, Value, ValueDef};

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
        global.refine(allowed).unwrap_or(global)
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
        profile.count("analysis.values.evaluations", self.evaluations);
        profile.count("analysis.values.updates", self.updates);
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
        let results = f.dfg().inst_results(inst);
        let facts = evaluate(f, inst, |v| self.facts.fact(f, v));
        debug_assert_eq!(facts.len(), results.len());
        for (&value, input) in results.iter().zip(facts) {
            self.update(value, input);
        }
    }
}

/// Produce one fact per result, in MIR order, before publishing any of them.
pub(crate) fn evaluate(
    f: &FuncBody,
    inst: Inst,
    mut fact: impl FnMut(Value) -> Fact,
) -> SmallVec<[Fact; 2]> {
    let dfg = f.dfg();
    let results = dfg.inst_results(inst);
    if results.is_empty() {
        return SmallVec::new();
    }
    let opcode = dfg.opcode(inst);
    if !opcode.memory_effect().is_none() {
        return smallvec![Fact::Varying; results.len()];
    }
    let args = dfg.operands(inst);
    if let Some(folds) = rewrite::fold_inst(dfg, inst, |v| fact(v).constant()) {
        return folds
            .into_iter()
            .map(|fold| match fold {
                Fold::Operand(i) => fact(args[i]),
                Fold::Constant(c) => Fact::Constant(c),
            })
            .collect();
    }

    // A pending arm must not suppress facts from the other arm.
    if opcode == Opcode::Select {
        return smallvec![fact(args[0]).select(fact(args[1]), fact(args[2]))];
    }
    if args.iter().any(|&v| fact(v) == Fact::Unknown) {
        return smallvec![Fact::Unknown; results.len()];
    }
    match (opcode, results) {
        (_, &[result]) => smallvec![evaluate_integer(f, inst, result, fact)],
        (
            Opcode::IAddWithOverflow | Opcode::ISubWithOverflow | Opcode::IMulWithOverflow,
            &[result, _],
        ) => {
            let ty = dfg.value_type(result);
            let overflow = fact(args[0])
                .range(ty)
                .zip(fact(args[1]).range(ty))
                .and_then(|(a, b)| a.signed_overflow(opcode, &b));
            smallvec![evaluate_integer(f, inst, result, fact), boolean(overflow)]
        }
        _ => smallvec![Fact::Varying; results.len()],
    }
}

fn boolean(value: Option<bool>) -> Fact {
    value.map_or(Fact::Varying, |b| Fact::Constant(b.into()))
}

fn evaluate_integer(
    f: &FuncBody,
    inst: Inst,
    result: Value,
    mut fact: impl FnMut(Value) -> Fact,
) -> Fact {
    let dfg = f.dfg();
    let ty = dfg.value_type(result);
    let Some(full) = IntRange::full(ty) else {
        return Fact::Varying;
    };
    let view = dfg.inst(inst);
    match view {
        InstView::IntCompare { kind, args } => {
            let [a, b] = *args;
            return boolean(fact(a).compare(kind, fact(b), dfg.value_type(a)));
        }
        InstView::Unary {
            opcode: Opcode::IEqz,
            arg,
        } => {
            let ty = dfg.value_type(arg);
            let zero = IntRange::inclusive(ty, 0, 0);
            return boolean(
                fact(arg)
                    .range(ty)
                    .and_then(|a| a.compare(IntCC::Eq, &zero)),
            );
        }
        _ => {}
    }
    let range = range::evaluate(view, ty, |v| fact(v).range(dfg.value_type(v)));
    let bits = KnownBits::evaluate(f, inst, result, |v| fact(v).bits());
    Fact::integer(range.unwrap_or(full), bits.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use veloc_mir::Type;

    #[test]
    fn select_distinguishes_a_pending_condition_from_a_pending_arm() {
        let mut f = FuncBody::new(&[Type::BOOL, Type::I32, Type::I32]);
        let entry = f.entry_block();
        let args: [Value; 3] = f.params().try_into().unwrap();
        let inst = f
            .edit()
            .append_inst(entry, |w| w.ternary(Opcode::Select, args), &[Type::I32]);
        let yes = Fact::Constant(42i32.into());
        let select = |condition| {
            evaluate(&f, inst, |v| {
                if v == args[0] {
                    condition
                } else if v == args[1] {
                    yes
                } else {
                    Fact::Unknown
                }
            })[0]
        };
        assert!(select(Fact::Unknown) == Fact::Unknown);
        assert!(select(Fact::Varying) == yes);
        assert!(select(Fact::Constant(false.into())) == Fact::Unknown);
    }
}
