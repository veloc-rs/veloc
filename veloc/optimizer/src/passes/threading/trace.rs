//! Thread an edge without cloning instructions. Facts never cross sibling edges.
use crate::analysis::value::{PathFacts, ValueQuery, unique_successor};
use crate::rewrite::{self, Fold};
use cranelift_entity::SecondaryMap;
use smallvec::SmallVec;
use veloc_mir::{Block, EdgeEdit, FuncBody, FuncDecls, Inst, InstView, ScalarConst, Successor};

pub(super) struct Redirects {
    term: Inst,
    edits: SmallVec<[EdgeEdit; 2]>,
    constants: SmallVec<[(usize, usize, ScalarConst); 2]>,
}

impl Redirects {
    pub(super) fn apply(mut self, f: &mut FuncBody) -> u64 {
        for (edit, arg, constant) in self.constants {
            self.edits[edit].dest.args[arg] = f.edit().constant(constant.into());
        }
        f.edit().apply_edge_edits(self.term, &self.edits);
        self.edits.len() as u64
    }
}

pub(super) fn collect(query: &ValueQuery<'_>, decls: &FuncDecls) -> Vec<Redirects> {
    let f = query.function();
    let mut facts = PathFacts::new(query);
    let mut seen = SecondaryMap::<Block, u64>::new();
    let mut stamp = 0;
    let mut plan = Vec::new();
    for source in f.layout().block_order() {
        if !query.is_executable(source) {
            continue;
        }
        let last = f.terminator(source);
        let mut edits = SmallVec::<[EdgeEdit; 2]>::new();
        let mut constants = SmallVec::<[_; 2]>::new();
        'edges: for (edge, dest) in f.outgoing_edges(source) {
            if !query.is_edge_executable(edge)
                || dest.block == source
                || f.cfg().succs(dest.block).is_empty()
            {
                continue;
            }
            facts.restore(0);
            if !facts.assume_edge(edge) {
                continue;
            }
            stamp += 1;
            seen[source] = stamp;
            let mut current = dest;
            loop {
                // Never peel a cycle, even if a prefix could be threaded.
                if seen[current.block] == stamp {
                    continue 'edges;
                }
                seen[current.block] = stamp;
                let checkpoint = facts.checkpoint();
                let Some(successor) = step(f, decls, current, &mut facts) else {
                    facts.restore(checkpoint);
                    break;
                };
                current = successor;
            }
            if current.block == dest.block {
                continue;
            }
            let mut target = current.into_owned();
            for (i, arg) in target.args.iter_mut().enumerate() {
                *arg = facts.resolve(*arg);
                if let Some(c) = facts.fact(*arg).constant() {
                    constants.push((edits.len(), i, c));
                }
            }
            edits.push(EdgeEdit {
                index: edge.index,
                dest: target,
            });
        }
        if !edits.is_empty() {
            plan.push(Redirects {
                term: last,
                edits,
                constants,
            });
        }
    }
    plan
}

fn step<'a>(
    f: &'a FuncBody,
    decls: &FuncDecls,
    edge: Successor<'_>,
    facts: &mut PathFacts<'_, '_>,
) -> Option<Successor<'a>> {
    let block = edge.block;
    let dfg = f.dfg();
    if f.cfg().succs(block).is_empty() {
        return None;
    }
    let mut insts = f.layout().block_insts(block);
    let term = dfg.inst(insts.next_back().unwrap());
    for (&param, &arg) in dfg.block_params(block).iter().zip(edge.args) {
        if rewrite::used_outside(f, block, param) {
            return None;
        }
        facts.bind(param, arg);
    }
    for inst in insts {
        if dfg
            .inst_results(inst)
            .iter()
            .any(|&v| rewrite::used_outside(f, block, v))
            || !fold_or_skip(f, decls, inst, facts)
        {
            return None;
        }
    }

    let index = unique_successor(term, |v| facts.fact(v))?;
    let dest = term.successors().nth(index)?;
    // A skipped definition may only reach the chosen edge via a replacement.
    for &arg in dest.args {
        let value = facts.resolve(arg);
        if dfg.value_inst(value).and_then(|i| f.layout().inst_block(i)) == Some(block)
            && facts.fact(value).constant().is_none()
        {
            return None;
        }
    }
    Some(dest)
}

fn fold_or_skip(
    f: &FuncBody,
    decls: &FuncDecls,
    inst: Inst,
    facts: &mut PathFacts<'_, '_>,
) -> bool {
    let dfg = f.dfg();
    if let InstView::IntCompare { kind, args } = dfg.inst(inst)
        && let Some(truth) = facts.comparison(kind, *args)
    {
        facts.bind_constant(dfg.first_result(inst).unwrap(), truth.into());
        return true;
    }
    let Some(folds) = rewrite::fold_with(
        dfg,
        inst,
        |v| facts.resolve(v),
        |v| facts.fact(v).constant(),
    ) else {
        return dfg.inst(inst).can_erase(decls);
    };
    for (&result, fold) in dfg.inst_results(inst).iter().zip(folds) {
        match fold {
            Fold::Operand(i) => facts.bind(result, dfg.operands(inst)[i]),
            Fold::Constant(c) => facts.bind_constant(result, c),
        }
    }
    true
}
