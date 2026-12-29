//! Dominator-scoped facts from conditional edges. A fact is installed only at
//! a unique-predecessor successor and undone on leaving its dominator subtree.
//! This exposes path-specific constants without cloning code or changing CFG.
use crate::analysis::value::{Fact, PathFacts, ValueQuery, range};
use crate::{AnalysisManager, FunctionPass, OptConfig, PassOutcome, Profile};
use cranelift_entity::{EntitySet, SecondaryMap};
use veloc_analyzer::Dominators;
use veloc_mir::{Block, EdgeRef, Inst, InstView, ScalarConst, Value};

pub struct PredicatePass;

/// A unique predecessor can still send multiple case edges. Scan each table
/// once, even when it has a different destination for every case.
fn conditional_inputs(query: &ValueQuery<'_>) -> SecondaryMap<Block, Option<EdgeRef>> {
    let f = query.function();
    let mut seen = EntitySet::new();
    let mut inputs = SecondaryMap::new();
    for pred in f.layout().block_order() {
        let inst = f.terminator(pred);
        if !matches!(
            f.dfg().inst(inst),
            InstView::Br { .. } | InstView::BrTable { .. }
        ) {
            continue;
        }
        for (edge, dest) in f.dfg().edges(inst) {
            if query.is_edge_executable(edge) && f.cfg().preds(dest.block) == [pred] {
                inputs[dest.block] = seen.insert(dest.block).then_some(edge);
            }
        }
    }
    inputs
}

impl FunctionPass for PredicatePass {
    fn name(&self) -> &'static str {
        "PredicatePass"
    }
    fn run(&self, am: &mut AnalysisManager<'_>, _: &OptConfig, metrics: &Profile) -> PassOutcome {
        let dom = am.take_dominators();
        let edits = collect(am.values(), &dom);
        metrics.count("predicates.replaced_operands", edits.len() as u64);
        if edits.is_empty() {
            return PassOutcome::Unchanged;
        }
        let f = am.function_mut();
        for OperandEdit {
            inst,
            index,
            value,
            constant,
        } in edits
        {
            let new = constant.map_or(value, |c| f.edit().constant(c.into()));
            f.edit().set_operand(inst, index, new);
        }
        PassOutcome::Changed
    }
}

struct OperandEdit {
    inst: Inst,
    index: u32,
    value: Value,
    constant: Option<ScalarConst>,
}

fn collect(query: ValueQuery<'_>, dom: &Dominators) -> Vec<OperandEdit> {
    let f = query.function();
    let mut facts = PathFacts::new(&query);
    let inputs = conditional_inputs(&query);
    // Explicit enter/leave events avoid recursion on deeply nested CFGs.
    let mut work = vec![(f.entry_block(), None)];
    let mut edits = Vec::new();
    while let Some((block, checkpoint)) = work.pop() {
        if let Some(checkpoint) = checkpoint {
            facts.restore(checkpoint);
            continue;
        }
        if !query.is_executable(block) {
            continue;
        }
        let checkpoint = facts.checkpoint();
        if let Some(edge) = inputs[block]
            && !facts.assume_edge(edge)
        {
            facts.restore(checkpoint);
            continue;
        }
        for inst in f.layout().block_insts(block) {
            for (i, &value) in f.dfg().operands(inst).iter().enumerate() {
                if f.dfg().as_scalar_const(value).is_some() {
                    continue;
                }
                let new = facts.resolve(value);
                let constant = facts.fact(new).constant();
                if value != new || constant.is_some() {
                    edits.push(OperandEdit {
                        inst,
                        index: i as u32,
                        value: new,
                        constant,
                    });
                }
            }
            let fact = match f.dfg().inst(inst) {
                InstView::IntCompare { kind, args } => facts
                    .comparison(kind, *args)
                    .map(|truth| Fact::Constant(ScalarConst::from(truth))),
                _ => None,
            }
            .or_else(|| range::evaluate(f.dfg(), inst, |v| facts.fact(v)));
            match fact {
                Some(Fact::Constant(c)) => {
                    let result = f.dfg().first_result(inst).unwrap();
                    facts.bind_constant(result, c);
                }
                Some(Fact::Integer { range, .. }) => {
                    let result = f.dfg().first_result(inst).unwrap();
                    facts.refine(result, range);
                }
                _ => {}
            }
        }
        work.push((block, Some(checkpoint)));
        work.extend(dom.children(block).map(|child| (child, None)));
    }
    edits
}
