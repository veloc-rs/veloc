//! Fold terminators and absorb linear jump chains before forwarding empty blocks.
use super::BlockWorklist;
use crate::rewrite;
use crate::{FunctionPass, OptConfig, PassOutcome, Profile};
use cranelift_entity::SecondaryMap;
use veloc_analyzer::AnalysisManager;
use veloc_mir::{Block, FuncBody, Inst, InstView, Successor, SuccessorData, Value};

pub struct SimplifyCfgPass;

impl FunctionPass for SimplifyCfgPass {
    fn reuse_key(&self) -> Option<core::any::TypeId> {
        Some(core::any::TypeId::of::<Self>())
    }

    fn name(&self) -> &'static str {
        "SimplifyCfgPass"
    }

    fn run(&self, am: &mut AnalysisManager<'_>, _: &OptConfig, metrics: &Profile) -> PassOutcome {
        let f = am.function_mut();
        let mut changed = false;
        loop {
            let (removed, order) = f.edit().remove_unreachable();
            changed |= removed;
            // Visit heads first, including chains exposed by folding branches.
            let mut work = BlockWorklist::new(order.into_iter().rev());
            let mut batch = Batch::default();
            while let Some(block) = work.pop() {
                batch.simplify(f, block, &mut work);
            }
            metrics.count("cfg.rewritten", batch.rewritten);
            metrics.count("cfg.forwarded", batch.forwarded);
            metrics.count("cfg.merged", batch.merged);
            changed |= batch.rewritten + batch.forwarded + batch.merged != 0;
            if !batch.lost_edges && batch.forwarded == 0 && batch.merged == 0 {
                break;
            }
        }
        PassOutcome::from(changed)
    }
}

#[derive(Default)]
struct Batch {
    rewritten: u64,
    forwarded: u64,
    merged: u64,
    lost_edges: bool,
    forwarding: Forwarding,
}

impl Batch {
    fn simplify(&mut self, f: &mut FuncBody, block: Block, work: &mut BlockWorklist) {
        // Earlier edits may have absorbed this block or bypassed its last incoming edge.
        if block != f.entry_block() && f.cfg().preds(block).is_empty() {
            return;
        }

        let before = f.cfg().succs(block).len();
        let mut edited = false;
        let last = loop {
            let last = f.terminator(block);
            edited |= self.fold(f, last);
            let merged = f.edit().absorb_jump_chain(block);
            if merged == 0 {
                break last;
            }
            self.merged += merged as u64;
            edited = true;
            // Substituting parameters can expose a fold in the new terminator.
        };
        self.lost_edges |= f.cfg().succs(block).len() < before;

        let count = f
            .edit()
            .rewrite_edges(last, |f, _, edge| self.forwarding.forward(f, edge));
        if count != 0 {
            self.forwarded += count as u64;
            edited = true;
            // Both arms may now agree. Propagate the jump back immediately.
            self.fold(f, last);
        }
        if edited
            && f.layout().first_inst(block) == Some(last)
            && matches!(f.dfg().inst(last), InstView::Jump { .. })
        {
            for &pred in f.cfg().preds(block) {
                work.push(pred);
            }
        }
    }

    fn fold(&mut self, f: &mut FuncBody, last: Inst) -> bool {
        let before = self.rewritten;
        while let Some(edit) = rewrite::find_rewrite(f, last) {
            edit.apply(f, last);
            self.rewritten += 1;
        }
        self.rewritten != before
    }
}

/// Cache successful checks for the current jump. Absorbing another block
/// replaces the jump and can expose nonlocal uses of the head's parameters.
#[derive(Default)]
struct Forwarding {
    checked: SecondaryMap<Block, Option<Inst>>,
    positions: SecondaryMap<Value, usize>,
}

impl Forwarding {
    fn forward(&mut self, f: &FuncBody, edge: Successor<'_>) -> Option<SuccessorData> {
        let jump = f.layout().first_inst(edge.block)?;
        let InstView::Jump { dest } = f.dfg().inst(jump) else {
            return None;
        };
        if dest.block == edge.block {
            return None;
        }
        let params = f.dfg().block_params(edge.block);
        if !params.is_empty() && self.checked[edge.block] != Some(jump) {
            if params
                .iter()
                .any(|&p| rewrite::used_outside(f, edge.block, p))
            {
                return None;
            }
            self.checked[edge.block] = Some(jump);
            for (index, &param) in params.iter().enumerate() {
                self.positions[param] = index;
            }
        }
        let mut target = dest.into_owned();
        for arg in &mut target.args {
            let i = self.positions[*arg];
            if params.get(i) == Some(arg) {
                *arg = edge.args[i];
            }
        }
        Some(target)
    }
}
