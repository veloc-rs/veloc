//! Fold terminators and absorb linear jump chains before forwarding empty blocks.
use crate::rewrite;
use crate::{AnalysisManager, FunctionPass, OptConfig, PassOutcome, Profile};
use cranelift_entity::SecondaryMap;
use veloc_collections::EntityWorklist;
use veloc_mir::{Block, FuncBody, Inst, InstView, Successor, SuccessorData, ValueDef};

pub struct SimplifyCfgPass;

impl FunctionPass for SimplifyCfgPass {
    fn reuse_key(&self) -> Option<core::any::TypeId> {
        Some(core::any::TypeId::of::<Self>())
    }

    fn name(&self) -> &'static str {
        "SimplifyCfgPass"
    }

    fn run(&self, am: &mut AnalysisManager<'_>, _: &OptConfig, _: &Profile) -> PassOutcome {
        let f = am.function_mut();
        let mut changed = false;
        loop {
            let (removed, order) = f.edit().remove_unreachable();
            // Visit heads first, including chains exposed by folding branches.
            let mut work: EntityWorklist<_> = order.into_iter().rev().collect();
            let mut batch = Batch::default();
            while let Some(block) = work.pop() {
                batch.simplify(f, block, &mut work);
            }
            changed |= removed || batch.changed;
            if !batch.revisit {
                break;
            }
        }
        PassOutcome::from(changed)
    }
}

#[derive(Default)]
struct Batch {
    changed: bool,
    // Merging, forwarding or losing successors can expose unreachable blocks.
    revisit: bool,
    // Absorbing another block replaces the jump and can expose nonlocal
    // uses of the head's parameters. Cache successful checks per jump.
    checked: SecondaryMap<Block, Option<Inst>>,
}

impl Batch {
    fn simplify(&mut self, f: &mut FuncBody, block: Block, work: &mut EntityWorklist<Block>) {
        // Earlier edits may have absorbed this block or bypassed its last incoming edge.
        if block != f.entry_block() && f.cfg().preds(block).is_empty() {
            return;
        }

        let before = f.cfg().succs(block).len();
        let mut edited = false;
        let last = loop {
            let last = f.terminator(block);
            edited |= Self::fold(f, last);
            if f.edit().absorb_jump_chain(block) == 0 {
                break last;
            }
            self.revisit = true;
            edited = true;
            // Substituting parameters can expose a fold in the new terminator.
        };
        self.revisit |= f.cfg().succs(block).len() < before;

        let forwarded = f
            .edit()
            .rewrite_edges(last, |f, _, edge| self.forward(f, edge));
        if forwarded != 0 {
            self.revisit = true;
            edited = true;
            // Both arms may now agree. Propagate the jump back immediately.
            Self::fold(f, last);
        }
        self.changed |= edited;
        if edited
            && f.layout().first_inst(block) == Some(last)
            && matches!(f.dfg().inst(last), InstView::Jump { .. })
        {
            for &pred in f.cfg().preds(block) {
                work.push(pred);
            }
        }
    }

    fn fold(f: &mut FuncBody, last: Inst) -> bool {
        let mut changed = false;
        while let Some(edit) = rewrite::find_rewrite(f, last) {
            edit.apply(f, last);
            changed = true;
        }
        changed
    }

    fn forward(&mut self, f: &FuncBody, edge: Successor<'_>) -> Option<SuccessorData> {
        let jump = f.layout().first_inst(edge.block)?;
        let InstView::Jump { dest } = f.dfg().inst(jump) else {
            return None;
        };
        if dest.block == edge.block {
            return None;
        }
        let params = f.dfg().block_params(edge.block);
        if params.is_empty() {
            return Some(dest.into_owned());
        }
        if self.checked[edge.block] != Some(jump) {
            if params
                .iter()
                .any(|&p| rewrite::used_outside(f, edge.block, p))
            {
                return None;
            }
            self.checked[edge.block] = Some(jump);
        }
        let mut target = dest.into_owned();
        for arg in &mut target.args {
            if let ValueDef::BlockParam(block, index) = f.dfg().value_def(*arg)
                && block == edge.block
            {
                *arg = edge.args[index as usize];
            }
        }
        Some(target)
    }
}
