//! Promote initialized private stack cells to pruned SSA. SROA determines
//! the representation of overlapping accesses before promotion.
use crate::{FunctionPass, OptConfig, PassOutcome, Profile};
use cranelift_entity::{EntitySet, SecondaryMap};
use veloc_analyzer::{
    AnalysisManager, Dominators, graph::IteratedDominanceFrontier, stack::visit_partitions,
};
use veloc_mir::{Block, FuncBody, Inst, InstView, Opcode, Type, Value};

pub struct Mem2RegPass;

type Accesses = SecondaryMap<Block, Vec<(Inst, usize)>>;

struct Cell {
    ty: Type,
    defs: Vec<Block>,
    // Blocks that read the incoming value before their first store.
    uses: Vec<Block>,
}

impl FunctionPass for Mem2RegPass {
    fn name(&self) -> &'static str {
        "Mem2RegPass"
    }

    fn run(
        &self,
        am: &mut AnalysisManager<'_>,
        config: &OptConfig,
        metrics: &Profile,
    ) -> PassOutcome {
        let (cells, accesses) = collect(am.function(), &config.data_layout);

        // Store-only cells and reads satisfied within their block need no CFG analysis.
        let cross_block = cells
            .iter()
            .any(|c| !c.uses.is_empty() && !c.defs.is_empty());
        let dom = cross_block.then(|| am.take_dominators());
        let f = am.function();
        let mut idf = None;
        let mut merges = Vec::new();
        let mut promoted = vec![false; cells.len()];
        let mut changed = 0;
        for (id, cell) in cells.iter().enumerate() {
            if cell.defs.is_empty() {
                continue;
            }
            if !cell.uses.is_empty() {
                let Some(blocks) = cell.merge_blocks(f, dom.as_ref().unwrap(), &mut idf) else {
                    continue;
                };
                merges.extend(blocks.into_iter().map(|block| (block, id)));
            }
            promoted[id] = true;
            changed += 1;
        }
        metrics.count("mem2reg.cells", changed);
        if changed == 0 {
            return PassOutcome::Unchanged;
        }
        let f = am.function_mut();
        let mut params = SecondaryMap::<Block, Vec<(usize, Value)>>::new();
        for (block, id) in merges {
            let param = f.edit().append_block_param(block, cells[id].ty);
            params[block].push((id, param));
        }
        rename(f, dom.as_ref(), &accesses, &params, &promoted);
        PassOutcome::Changed
    }
}

fn collect(f: &FuncBody, layout: &veloc_types::DataLayout) -> (Vec<Cell>, Accesses) {
    let mut cells = Vec::new();
    let mut owner = SecondaryMap::<Inst, Option<usize>>::new();
    for &slot in f.stack_slots() {
        visit_partitions(f, slot, layout, |part| {
            if part.is_volatile() {
                return;
            }
            let Some(ty) = part.uniform_type() else {
                return;
            };
            for access in part.accesses {
                owner[access.inst] = Some(cells.len());
            }
            cells.push(Cell {
                ty,
                defs: Vec::new(),
                uses: Vec::new(),
            });
        });
    }

    let mut accesses = Accesses::new();
    if cells.is_empty() {
        return (cells, accesses);
    }
    // One layout walk gives every cell its accesses in program order.
    for block in f.layout().block_order() {
        for inst in f.layout().block_insts(block) {
            let Some(id) = owner[inst] else { continue };
            accesses[block].push((inst, id));
            let cell = &mut cells[id];
            if cell.defs.last() == Some(&block) {
                continue;
            }
            if f.dfg().opcode(inst) == Opcode::Store {
                cell.defs.push(block);
            } else if cell.uses.last() != Some(&block) {
                cell.uses.push(block);
            }
        }
    }

    (cells, accesses)
}

impl Cell {
    /// None rejects the cell before any block parameters or uses are changed.
    fn merge_blocks<'a>(
        &self,
        f: &'a FuncBody,
        dom: &'a Dominators,
        idf: &mut Option<IteratedDominanceFrontier<'a, Block>>,
    ) -> Option<Vec<Block>> {
        if self
            .defs
            .iter()
            .chain(&self.uses)
            .any(|&b| !dom.is_reachable(b))
        {
            return None;
        }
        // One defining block suffices if it strictly dominates every incoming read.
        if let &[def] = self.defs.as_slice() {
            return self
                .uses
                .iter()
                .all(|&b| b != def && dom.dominates(def, b))
                .then(Vec::new);
        }

        // Walk backwards from upward-exposed loads, stopping at definitions.
        let mut defs = EntitySet::new();
        defs.extend(self.defs.iter().copied());
        let mut live = EntitySet::new();
        let mut pending = self.uses.clone();
        while let Some(block) = pending.pop() {
            if !live.insert(block) {
                continue;
            }
            // MIR has no undef to supply on an uninitialized or unreachable edge.
            if f.cfg().preds(block).is_empty() {
                return None;
            }
            for &pred in f.cfg().preds(block) {
                if !dom.is_reachable(pred) {
                    return None;
                }
                if !defs.contains(pred) {
                    pending.push(pred);
                }
            }
        }
        let frontier = idf
            .get_or_insert_with(|| IteratedDominanceFrontier::new(f.cfg(), dom, f.entry_block()));
        Some(frontier.compute(&self.defs, &live))
    }
}

fn rename(
    f: &mut FuncBody,
    dom: Option<&Dominators>,
    accesses: &Accesses,
    params: &SecondaryMap<Block, Vec<(usize, Value)>>,
    promoted: &[bool],
) {
    let mut current = vec![None; promoted.len()];
    let mut undo = Vec::new();
    let mut dead = Vec::new();
    // Without a tree every block is independent. Unreachable blocks can
    // likewise only participate in block-local promotion.
    let mut pending = Vec::new();
    for &block in f.cfg().blocks() {
        if block == f.entry_block()
            || (!accesses[block].is_empty() && dom.is_none_or(|d| !d.is_reachable(block)))
        {
            pending.push((block, 0));
        }
    }
    while let Some((block, checkpoint)) = pending.pop() {
        // Restore the parent's definitions before entering a sibling subtree.
        while undo.len() > checkpoint {
            let (id, old) = undo.pop().unwrap();
            current[id] = old;
        }
        for &(id, param) in &params[block] {
            undo.push((id, current[id].replace(param)));
        }
        for &(inst, id) in &accesses[block] {
            if !promoted[id] {
                continue;
            }
            match f.dfg().inst(inst) {
                InstView::Store { value, .. } => undo.push((id, current[id].replace(value))),
                InstView::Load { .. } => {
                    let result = f.dfg().first_result(inst).unwrap();
                    f.edit().replace_all_uses(result, current[id].unwrap());
                }
                _ => unreachable!(),
            }
            dead.push(inst);
        }
        if f.cfg().succs(block).iter().any(|&b| !params[b].is_empty()) {
            let term = f.terminator(block);
            f.edit().rewrite_edges(term, |_, _, edge| {
                let added = &params[edge.block];
                if added.is_empty() {
                    return None;
                }
                let mut dest = edge.into_owned();
                dest.args
                    .extend(added.iter().map(|&(id, _)| current[id].unwrap()));
                Some(dest)
            });
        }
        if let Some(dom) = dom {
            pending.extend(dom.children(block).map(|child| (child, undo.len())));
        }
    }
    f.edit().erase_insts(&dead);
}
