//! Dominator-scoped facts from conditional edges. A fact is installed only at
//! a unique-predecessor successor and undone on leaving its dominator subtree.
//! This exposes path-specific constants without cloning code or changing CFG.
use crate::{FunctionPass, OptConfig, PassOutcome, Profile};
use cranelift_entity::{EntitySet, SecondaryMap};
use veloc_analyzer::AnalysisManager;
use veloc_analyzer::value::{Fact, PathFacts, range};
use veloc_mir::{Block, EdgeRef, FuncBody, InstView, ScalarConst};

pub struct PredicatePass;

/// A unique predecessor can still send multiple case edges. Scan each table
/// once, even when it has a different destination for every case.
fn conditional_inputs(f: &FuncBody) -> SecondaryMap<Block, Option<EdgeRef>> {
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
            if f.cfg().preds(dest.block) == [pred] {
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
        let f = am.function_mut();
        let mut facts = PathFacts::default();
        let inputs = conditional_inputs(f);
        // Explicit enter/leave events avoid recursion on deeply nested CFGs.
        let mut work = vec![(f.entry_block(), None)];
        let mut changed = 0;
        while let Some((block, checkpoint)) = work.pop() {
            if let Some(checkpoint) = checkpoint {
                facts.restore(checkpoint);
                continue;
            }
            let checkpoint = facts.checkpoint();
            if let Some(edge) = inputs[block]
                && !facts.assume_edge(f.dfg(), edge)
            {
                facts.restore(checkpoint);
                continue;
            }
            let insts: Vec<_> = f.layout().block_insts(block).collect();
            for inst in insts {
                let operands = f.dfg().operands(inst).to_vec();
                for (i, value) in operands.into_iter().enumerate() {
                    let mut new = facts.resolve(value);
                    if let Some(c) = facts.fact(f.dfg(), new).constant() {
                        new = f.edit().constant(c.into());
                    }
                    if value != new {
                        f.edit().set_operand(inst, i as u32, new);
                        changed += 1;
                    }
                }
                let fact = match f.dfg().inst(inst) {
                    InstView::IntCompare { kind, args } => facts
                        .comparison(f.dfg(), kind, *args)
                        .map(|truth| Fact::Constant(ScalarConst::from(truth))),
                    _ => None,
                }
                .or_else(|| range::evaluate(f.dfg(), inst, |v| facts.fact(f.dfg(), v)));
                match fact {
                    Some(Fact::Constant(c)) => {
                        let result = f.dfg().first_result(inst).unwrap();
                        facts.bind_constant(result, c);
                    }
                    Some(Fact::Integer { range, .. }) => {
                        let result = f.dfg().first_result(inst).unwrap();
                        facts.refine(f.dfg(), result, range);
                    }
                    _ => {}
                }
            }
            work.push((block, Some(checkpoint)));
            work.extend(dom.children(block).map(|child| (child, None)));
        }
        metrics.count("predicates.replaced_operands", changed);
        PassOutcome::from(changed != 0)
    }
}
