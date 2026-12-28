//! SSA values and executable successor occurrences reach a joint fixed point.
use super::{Fact, Fold, Folding, KnownBits, edges, range};
use alloc::collections::VecDeque;
use cranelift_entity::SecondaryMap;
use veloc_mir::{Block, EdgeRef, FuncBody, Inst, InstView, Opcode, Value, ValueDef};

/// Results for one immutable function. The worklist and widening counters are
/// discarded before clients query these facts.
#[derive(Default)]
pub struct ValueFacts {
    values: SecondaryMap<Value, Fact>,
    edges: edges::ExecutableEdges,
    #[cfg(feature = "profile")]
    pub(crate) evaluations: u64,
    #[cfg(feature = "profile")]
    pub(crate) updates: u64,
}

impl ValueFacts {
    pub(crate) fn compute<F: Folding>(f: &FuncBody) -> Self {
        let mut solver = Solver {
            f,
            facts: Self::default(),
            extensions: SecondaryMap::new(),
            incoming: SecondaryMap::new(),
            queued: SecondaryMap::new(),
            work: VecDeque::new(),
        };
        solver.activate(f.entry_block());
        while let Some(inst) = solver.work.pop_front() {
            solver.queued[inst] = false;
            if f.dfg().opcode(inst).is_terminator() {
                solver.visit_terminator(inst);
            } else {
                #[cfg(feature = "profile")]
                {
                    solver.facts.evaluations += 1;
                }
                solver.visit_inst::<F>(inst);
            }
        }
        solver.facts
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
    queued: SecondaryMap<Inst, bool>,
    work: VecDeque<Inst>,
}

impl Solver<'_> {
    fn enqueue(&mut self, inst: Inst) {
        if !self.queued[inst] {
            self.queued[inst] = true;
            self.work.push_back(inst);
        }
    }

    fn activate(&mut self, block: Block) {
        if self.facts.edges.enter(self.f, block) {
            for inst in self.f.layout().block_insts(block) {
                self.enqueue(inst);
            }
        }
    }

    fn update(&mut self, value: Value, fact: Fact) {
        let old = self.facts.values[value];
        if old == Fact::Varying || fact == Fact::Unknown {
            return;
        }
        let mut next = old.join(fact);
        if next == old {
            return;
        }
        // Loop feedback passes through parameters. Allow one range extension
        // per executable incoming occurrence plus one repeat before widening.
        if matches!(next, Fact::Integer { .. })
            && let ValueDef::BlockParam(block, _) = self.f.dfg().value_def(value)
        {
            let extensions = &mut self.extensions[value];
            if *extensions > self.incoming[block] {
                next = Fact::Varying;
            } else {
                *extensions += 1;
            }
        }
        self.facts.values[value] = next;
        #[cfg(feature = "profile")]
        {
            self.facts.updates += 1;
        }
        for site in self.f.dfg().uses(value) {
            let inst = site.inst();
            if self
                .f
                .layout()
                .inst_block(inst)
                .is_some_and(|b| self.facts.is_executable(b))
            {
                self.enqueue(inst);
            }
        }
    }

    fn visit_terminator(&mut self, inst: Inst) {
        let dfg = self.f.dfg();
        let source = self.f.layout().inst_block(inst).unwrap();
        let view = dfg.inst(inst);
        let selector = edges::selector_fact(view, |v| self.facts.fact(self.f, v));
        let mut edges = dfg.edges(inst);
        let mut next = 0;
        for index in edges::executable_successors(view, selector) {
            let (reference, edge) = edges.nth(index - next).unwrap();
            next = index + 1;
            if self.facts.edges.activate(source, reference.index) {
                self.incoming[edge.block] += 1;
                self.activate(edge.block);
            }
            // Previously activated edges can carry new argument facts.
            for (&param, &arg) in dfg.block_params(edge.block).iter().zip(edge.args) {
                let input = self.facts.fact_on_edge(self.f, arg, reference);
                self.update(param, input);
            }
        }
    }

    fn visit_inst<F: Folding>(&mut self, inst: Inst) {
        let f = self.f;
        let dfg = f.dfg();
        let results = dfg.inst_results(inst);
        if results.is_empty() {
            return;
        }
        let args = dfg.operands(inst);
        let opcode = dfg.opcode(inst);
        let fact = |v| self.facts.fact(f, v);
        let next = if !F::can_fold(opcode) {
            Fact::Varying
        } else if let Some(folds) = F::fold(dfg, inst, |v| fact(v).constant()) {
            for (&value, fold) in results.iter().zip(folds) {
                let result = match fold {
                    Fold::Operand(i) => self.facts.fact(f, args[i]),
                    Fold::Constant(c) => Fact::Constant(c),
                };
                self.update(value, result);
            }
            return;
        } else if opcode == Opcode::Select {
            // A pending arm must not suppress facts from the other arm.
            fact(args[0]).select(fact(args[1]), fact(args[2]))
        } else if args.iter().any(|&v| fact(v) == Fact::Unknown) {
            Fact::Unknown
        } else if let &[value] = results {
            evaluate(f, inst, value, fact)
        } else {
            Fact::Varying
        };
        for &value in results {
            self.update(value, next);
        }
    }
}

fn evaluate(f: &FuncBody, inst: Inst, result: Value, fact: impl Fn(Value) -> Fact) -> Fact {
    let dfg = f.dfg();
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
