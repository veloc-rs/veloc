//! Structural editing. Type contracts and dominance remain explicit validation.
use super::FuncBody;
use crate::{Block, Inst, InstWriter, Successor, SuccessorData, Type, Value};
use alloc::vec::Vec;
use core::borrow::Borrow;
use smallvec::SmallVec;

/// One successor occurrence, not a pair of adjacent blocks. This location is
/// invalidated when the instruction is erased or its successor order changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EdgeRef {
    pub inst: Inst,
    pub index: u32,
}

/// Replacement for one successor of the instruction being edited.
#[derive(Debug, Clone)]
pub struct EdgeEdit {
    pub index: u32,
    pub dest: SuccessorData,
}

pub struct FuncEditor<'a> {
    body: &'a mut FuncBody,
}

/// Insertion cursor for one block.
///
/// The cursor owns the structural editor for the function body, so generated
/// instruction constructors cannot accidentally bypass CFG/use-def updates.
/// SSA construction state remains on `SsaBuilder`; this type only exposes the
/// instruction-building surface at the current insertion point.
pub struct InstCursor<'ctx, 'body> {
    pub(crate) editor: FuncEditor<'body>,
    pub(crate) decls: &'ctx crate::FuncDecls,
    pub(crate) signatures: &'ctx veloc_types::Signatures,
    pub(crate) block: Block,
    // Stable anchor preserves emission order when inserting at block start.
    before: Option<Inst>,
}

impl<'a> FuncEditor<'a> {
    pub(super) fn new(body: &'a mut FuncBody) -> Self {
        Self { body }
    }

    pub fn body(&self) -> &FuncBody {
        self.body
    }

    /// Intern a position-independent literal, reusing its canonical Value.
    pub fn constant(&mut self, value: crate::Constant) -> Value {
        self.body.dfg.constant(value)
    }

    pub fn at_end<'ctx>(
        self,
        block: Block,
        decls: &'ctx crate::FuncDecls,
        signatures: &'ctx veloc_types::Signatures,
    ) -> InstCursor<'ctx, 'a> {
        assert!(self.body.layout.contains_block(block), "block not placed");
        InstCursor {
            editor: self,
            decls,
            signatures,
            block,
            before: None,
        }
    }

    /// Insert before the original first instruction, preserving emission order.
    pub fn at_start<'ctx>(
        self,
        block: Block,
        decls: &'ctx crate::FuncDecls,
        signatures: &'ctx veloc_types::Signatures,
    ) -> InstCursor<'ctx, 'a> {
        assert!(self.body.layout.contains_block(block), "block not placed");
        let before = self.body.layout.first_inst(block);
        InstCursor {
            editor: self,
            decls,
            signatures,
            block,
            before,
        }
    }

    pub fn create_block(&mut self) -> Block {
        self.body.dfg.create_block()
    }

    pub fn append_block(&mut self, block: Block) {
        assert!(self.body.dfg.blocks.get(block).is_some(), "unknown block");
        self.body.layout.append_block(block);
        self.body.cfg.add_block(block);
    }

    pub fn set_value_name(&mut self, value: Value, name: &str) {
        self.body.dfg.set_value_name(value, name);
    }

    /// Remove unreachable code as a closed set, including cyclic definitions.
    /// Return whether any blocks were removed and the live blocks in postorder.
    pub fn remove_unreachable(&mut self) -> (bool, Vec<Block>) {
        let (order, dead) = self.body.cfg.prune_unreachable(self.body.entry_block);
        if dead.is_empty() {
            return (false, order);
        }
        let insts: Vec<_> = dead
            .iter()
            .flat_map(|&b| self.body.layout.block_insts(b))
            .collect();
        self.body.dfg.remove_insts(&insts);
        self.body.layout.remove_insts(insts);
        for block in dead {
            self.body.layout.remove_block(block);
        }
        (true, order)
    }

    /// Move a maximal linear chain into its head. Absorbed blocks remain
    /// empty and isolated until the caller runs `remove_unreachable`.
    pub fn absorb_jump_chain(&mut self, head: Block) -> usize {
        let mut merged = 0;
        while let Some(last) = self.body.layout.last_inst(head) {
            let crate::InstView::Jump { dest } = self.body.dfg.inst(last) else {
                break;
            };
            let next = dest.block;
            if next == head || self.body.cfg.preds(next) != [head] {
                break;
            }
            let args = SmallVec::<[Value; 4]>::from_slice(dest.args);
            let params = core::mem::take(&mut self.body.dfg.blocks[next].params);
            for (param, arg) in params.into_iter().zip(args) {
                self.replace_all_uses(param, arg);
            }
            self.body.dfg.remove_insts([last]);
            self.body.layout.detach_inst(last);
            while let Some(inst) = self.body.layout.first_inst(next) {
                self.body.layout.detach_inst(inst);
                self.body.layout.append_inst(head, inst);
            }
            self.body.cfg.absorb_successor(head, next);
            merged += 1;
        }
        merged
    }

    /// Construction primitive: incoming arguments may be filled later.
    pub fn append_block_param(&mut self, block: Block, ty: Type) -> Value {
        self.body.dfg.append_block_param(block, ty)
    }

    /// Append a block parameter and supply its argument on every incoming edge.
    /// The callback is called separately for repeated edges from one predecessor.
    pub fn add_param(
        &mut self,
        block: Block,
        ty: Type,
        mut incoming: impl FnMut(EdgeRef) -> Value,
    ) -> Value {
        let arity = self.body.dfg.block_params(block).len();
        // Check all incoming values before altering the parameter list or any edge.
        let mut edits = Vec::new();
        let mut batches = Vec::new();
        for &pred in self.body.cfg.preds(block) {
            let start = edits.len();
            for (edge, old) in self.body.outgoing_edges(pred) {
                if old.block != block {
                    continue;
                }
                assert_eq!(old.args.len(), arity, "incoming argument count mismatch");
                let value = incoming(edge);
                assert_eq!(
                    self.body.dfg.value_type(value),
                    ty,
                    "argument type mismatch"
                );
                let mut dest = old.into_owned();
                dest.args.push(value);
                edits.push(EdgeEdit {
                    index: edge.index,
                    dest,
                });
            }
            batches.push((self.body.terminator(pred), start..edits.len()));
        }
        let param = self.body.dfg.append_block_param(block, ty);
        for (inst, range) in batches {
            self.apply_edge_edits(inst, &edits[range]);
        }
        param
    }

    /// Declare a fresh fixed stack object and return its function-wide pointer.
    pub fn stack_slot(&mut self, size: u32, align: u32) -> Value {
        assert!(
            size > 0 && align.is_power_of_two(),
            "invalid stack slot layout"
        );
        let value = self.body.dfg.values.push(crate::types::ValueData {
            ty: Type::PTR,
            def: crate::ValueDef::StackSlot { size, align },
        });
        self.body.stack_slots.push(value);
        value
    }

    pub(crate) fn bind_stack_slot(&mut self, value: Value, size: u32, align: u32) {
        self.body.dfg.values[value] = crate::types::ValueData {
            ty: Type::PTR,
            def: crate::ValueDef::StackSlot { size, align },
        };
        self.body.stack_slots.push(value);
    }

    pub fn remove_unused_stack_slots(&mut self) -> usize {
        let old_len = self.body.stack_slots.len();
        let dfg = &self.body.dfg;
        self.body.stack_slots.retain(|&v| !dfg.use_empty(v));
        old_len - self.body.stack_slots.len()
    }

    /// Extend the function inputs when constructing a new definition.
    /// The containing module must give this body a matching signature.
    pub fn append_function_param(&mut self, ty: Type) -> Value {
        let index = crate::ParamIndex(
            self.body
                .params
                .len()
                .try_into()
                .expect("too many parameters"),
        );
        let value = self.body.dfg.values.push(crate::types::ValueData {
            ty,
            def: crate::ValueDef::FunctionParam(index),
        });
        self.body.params.push(value);
        value
    }

    pub(crate) fn create_inst(&mut self, build: impl FnOnce(InstWriter<'_>) -> Inst) -> Inst {
        self.body.dfg.create_inst(build)
    }

    pub(crate) fn finish_parsed_inst(
        &mut self,
        block: Block,
        inst: Inst,
        results: &[(Value, Type)],
    ) {
        self.body.dfg.bind_results(inst, results);
        self.append_existing(block, inst);
    }

    pub(crate) fn reserve_value(&mut self, value: Value) {
        while self.body.dfg.values.len() <= value.0 as usize {
            self.body.dfg.values.push(crate::types::ValueData {
                ty: Type::INVALID,
                def: crate::ValueDef::BlockParam(self.body.entry_block, u32::MAX),
            });
        }
    }

    pub(crate) fn bind_param(&mut self, block: Block, value: Value, ty: Type) {
        let params = &mut self.body.dfg.blocks[block].params;
        self.body.dfg.values[value] = crate::types::ValueData {
            ty,
            def: crate::ValueDef::BlockParam(block, params.len() as u32),
        };
        params.push(value);
    }

    pub(crate) fn remap_functions(&mut self, map: &[crate::FuncId]) {
        self.body.dfg.remap_functions(map);
    }

    /// Inspect all original edges before committing any replacements.
    /// Return None to keep an edge. The result counts actual changes.
    pub fn rewrite_edges(
        &mut self,
        inst: Inst,
        mut rewrite: impl FnMut(&FuncBody, EdgeRef, Successor<'_>) -> Option<SuccessorData>,
    ) -> usize {
        let edits: SmallVec<[_; 2]> = self
            .body
            .dfg
            .edges(inst)
            .filter_map(|(edge, old)| {
                let dest = rewrite(self.body, edge, old)?;
                (dest.as_view() != old).then_some(EdgeEdit {
                    index: edge.index,
                    dest,
                })
            })
            .collect();
        self.apply_edge_edits(inst, &edits);
        edits.len()
    }

    /// Apply replacements in strictly increasing successor order. All indices
    /// refer to the original instruction. Only retargeting affects adjacency.
    pub fn apply_edge_edits(&mut self, inst: Inst, edits: &[EdgeEdit]) {
        if edits.is_empty() {
            return;
        }
        self.replace_edges(
            inst,
            edits.iter().map(|edit| (edit.index, edit.dest.as_view())),
        );
    }

    /// Redirect one occurrence without allocating a replacement argument list.
    pub fn redirect_edge(&mut self, edge: EdgeRef, target: Block, args: &[Value]) {
        let dest = Successor {
            block: target,
            args,
        };
        self.replace_edges(edge.inst, core::iter::once((edge.index, dest)));
    }

    fn replace_edges<'b>(
        &mut self,
        inst: Inst,
        edits: impl Iterator<Item = (u32, Successor<'b>)> + Clone,
    ) {
        let block = self
            .body
            .layout
            .inst_block(inst)
            .expect("instruction not placed");
        for (_, dest) in edits.clone() {
            assert!(
                self.body.dfg.blocks.get(dest.block).is_some(),
                "unknown target"
            );
        }
        if self.body.dfg.replace_edges(inst, edits) {
            self.sync_edges(block);
        }
    }

    /// Intern vector bytes without validation; the validator checks their layout.
    pub fn dense_constant(&mut self, ty: crate::VectorType, bytes: Vec<u8>) -> Value {
        self.constant(crate::VectorConst::dense(ty, bytes).into())
    }

    pub fn set_value_type(&mut self, value: Value, ty: Type) {
        self.body.dfg.set_value_type(value, ty);
    }

    pub fn set_operand(&mut self, inst: Inst, index: u32, value: Value) {
        self.body.dfg.set_operand(inst, index, value);
    }

    pub fn replace_all_uses(&mut self, old: Value, new: Value) {
        self.body.dfg.replace_all_uses(old, new);
    }

    /// Remove parameter positions and their incoming arguments together. The
    /// caller must remove all uses of discarded values in the complete edit.
    pub fn retain_block_params(&mut self, block: Block, keep: &[bool]) {
        assert_eq!(keep.len(), self.body.dfg.block_params(block).len());
        for &pred in self.body.cfg.preds(block) {
            let inst = self.body.terminator(pred);
            self.body.dfg.retain_edge_args(inst, block, keep);
        }
        let dfg = &mut self.body.dfg;
        let params = &mut dfg.blocks[block].params;
        let mut next = 0;
        for (index, &retain) in keep.iter().enumerate() {
            if !retain {
                continue;
            }
            if next != index {
                let param = params[index];
                params[next] = param;
                dfg.values[param].def = crate::ValueDef::BlockParam(block, next as u32);
            }
            next += 1;
        }
        params.truncate(next);
    }

    /// Rebind a conditional branch while preserving or swapping its original edges.
    pub fn rewrite_branch(&mut self, inst: Inst, condition: Value, swap_edges: bool) {
        debug_assert_eq!(self.body.dfg.value_type(condition), crate::Type::BOOL);
        let crate::InstView::Br {
            then_dest,
            else_dest,
            ..
        } = self.body.dfg.inst(inst)
        else {
            panic!("conditional branch required");
        };
        if !swap_edges || then_dest == else_dest {
            self.set_operand(inst, 0, condition);
            return;
        }
        let yes = else_dest.into_owned();
        let no = then_dest.into_owned();
        // A permutation of complete edges preserves CFG adjacency.
        self.body
            .dfg
            .replace_inst(inst, |w| w.br(condition, yes.as_view(), no.as_view()));
    }

    /// Replace a branch with a jump along the selected edge, retaining its args.
    pub fn fold_to_edge(&mut self, edge: EdgeRef) {
        let block = self
            .body
            .layout
            .inst_block(edge.inst)
            .expect("edge instruction not placed");
        self.body.dfg.fold_to_edge(edge);
        self.sync_edges(block);
    }

    pub(crate) fn append_existing(&mut self, block: Block, inst: Inst) {
        self.body.layout.append_inst(block, inst);
        if self.body.dfg.opcode(inst).is_terminator() || !self.body.cfg.succs(block).is_empty() {
            self.sync_edges(block);
        }
    }

    pub fn append_inst(
        &mut self,
        block: Block,
        data: impl FnOnce(InstWriter<'_>) -> Inst,
        types: &[Type],
    ) -> Inst {
        self.insert_at(block, None, data, types)
    }

    pub fn insert_after(
        &mut self,
        after: Inst,
        data: impl FnOnce(InstWriter<'_>) -> Inst,
        types: &[Type],
    ) -> Inst {
        let block = self
            .body
            .layout
            .inst_block(after)
            .expect("anchor not in layout");
        let before = self.body.layout.next_inst(after);
        self.insert_at(block, before, data, types)
    }

    /// Insert before a stable anchor without renumbering instructions.
    pub fn insert_before(
        &mut self,
        before: Inst,
        data: impl FnOnce(InstWriter<'_>) -> Inst,
        types: &[Type],
    ) -> Inst {
        let block = self
            .body
            .layout
            .inst_block(before)
            .expect("anchor not in layout");
        self.insert_at(block, Some(before), data, types)
    }

    fn insert_at(
        &mut self,
        block: Block,
        before: Option<Inst>,
        data: impl FnOnce(InstWriter<'_>) -> Inst,
        types: &[Type],
    ) -> Inst {
        let inst = self.create_inst(data);
        self.finish_inst(block, before, inst, types);
        inst
    }

    /// Shared by explicit insertion and constructors that infer result types.
    fn finish_inst(&mut self, block: Block, before: Option<Inst>, inst: Inst, types: &[Type]) {
        assert!(self.body.layout.contains_block(block), "block not placed");
        if let Some(anchor) = before {
            assert_eq!(
                self.body.layout.inst_block(anchor),
                Some(block),
                "anchor in another block"
            );
            assert!(
                !self.body.dfg.opcode(inst).is_terminator(),
                "cannot insert a terminator before another instruction"
            );
        } else {
            assert!(
                self.body
                    .layout
                    .last_inst(block)
                    .is_none_or(|last| !self.body.dfg.opcode(last).is_terminator()),
                "cannot append after a terminator"
            );
        }
        self.body.dfg.append_results(inst, types);
        if let Some(anchor) = before {
            self.body.layout.insert_before(anchor, inst);
        } else {
            self.append_existing(block, inst);
        }
    }

    /// Move placement only. Callers must preserve dominance and terminator rules.
    pub fn move_before(&mut self, inst: Inst, before: Inst) {
        self.body
            .layout
            .inst_block(before)
            .expect("anchor not in layout");
        if inst != before {
            self.detach_for_move(inst);
            self.body.layout.insert_before(before, inst);
        }
    }

    pub fn move_to_end(&mut self, inst: Inst, block: Block) {
        assert!(
            self.body.layout().contains_block(block),
            "destination not in layout"
        );
        if self.body.layout.last_inst(block) != Some(inst) {
            self.detach_for_move(inst);
            self.append_existing(block, inst);
        }
    }

    fn detach_for_move(&mut self, inst: Inst) {
        let block = self
            .body
            .layout
            .inst_block(inst)
            .expect("instruction not in layout");
        let was_last = self.body.layout.last_inst(block) == Some(inst);
        self.body.layout.detach_inst(inst);
        if was_last {
            self.sync_edges(block);
        }
    }

    /// Change physical block order; entry identity and CFG are unchanged.
    pub fn move_block_before(&mut self, block: Block, before: Block) {
        self.body.layout.move_block_before(block, before);
    }

    /// Rewrite the instruction while retaining its existing result identities.
    /// The caller must preserve the result contract, checked by validation.
    pub fn replace_inst(&mut self, inst: Inst, data: impl FnOnce(InstWriter<'_>) -> Inst) {
        let block = self
            .body
            .layout()
            .inst_block(inst)
            .expect("instruction not in layout");
        let control = self.body.dfg().opcode(inst).is_terminator();
        self.body.dfg.replace_inst(inst, data);
        if control || self.body.dfg().opcode(inst).is_terminator() {
            self.sync_edges(block);
        }
    }

    pub fn erase_inst(&mut self, inst: Inst) {
        self.erase_insts([inst]);
    }

    /// Erase a closed batch in any order. Each traversal must yield the same IDs.
    /// Borrow the collection so cloning its iterator does not copy the elements.
    pub fn erase_insts(&mut self, insts: impl IntoIterator<Item: Borrow<Inst>, IntoIter: Clone>) {
        let insts = insts.into_iter().map(|inst| *inst.borrow());
        let mut blocks = Vec::new();
        for inst in insts.clone() {
            let block = self.body.layout.inst_block(inst).expect("instruction not placed");
            if self.body.layout.last_inst(block) == Some(inst) {
                blocks.push(block);
            }
        }
        blocks.sort_unstable();
        blocks.dedup();
        self.body.dfg.remove_insts(insts.clone());
        self.body.layout.remove_insts(insts);
        for block in blocks {
            self.sync_edges(block);
        }
    }

    /// Replace all results and erase the old computation. Type/dominance
    /// compatibility remains the caller's responsibility until validation.
    pub fn replace_results(&mut self, inst: Inst, replacements: &[Value]) {
        let results = self.body.dfg.inst_results(inst).to_vec();
        assert_eq!(results.len(), replacements.len(), "result count mismatch");
        assert!(
            self.body.layout.inst_block(inst).is_some(),
            "instruction not placed"
        );
        for &value in replacements {
            assert!(
                self.body.dfg.values.get(value).is_some(),
                "unknown replacement"
            );
            assert!(
                !results.contains(&value),
                "replacement depends on erased result"
            );
        }
        for (old, &new) in results.into_iter().zip(replacements) {
            self.body.dfg.replace_all_uses(old, new);
        }
        self.erase_inst(inst);
    }

    fn sync_edges(&mut self, block: Block) {
        let mut successors = SmallVec::<[Block; 2]>::new();
        if let Some(inst) = self.body.layout().last_inst(block) {
            successors.extend(self.body.dfg.edges(inst).map(|(_, edge)| edge.block));
        }
        successors.sort_unstable();
        successors.dedup();
        self.body.cfg.set_successors(block, &successors);
    }
}

impl<'ctx, 'body> InstCursor<'ctx, 'body> {
    pub fn block(&self) -> Block {
        self.block
    }

    pub fn dfg(&self) -> &crate::dfg::DataFlowGraph {
        self.editor.body().dfg()
    }

    pub fn value_type(&self, value: Value) -> Type {
        self.dfg().value_type(value)
    }

    /// Name a value without changing SSA definitions or control flow.
    pub fn set_value_name(&mut self, value: Value, name: &str) {
        self.editor.set_value_name(value, name);
    }

    /// Insert an instruction with caller-supplied result types.
    pub fn insert(&mut self, data: impl FnOnce(InstWriter<'_>) -> Inst, types: &[Type]) -> Inst {
        self.editor.insert_at(self.block, self.before, data, types)
    }

    pub(crate) fn emit<const N: usize>(
        &mut self,
        data: impl FnOnce(InstWriter<'_>) -> Inst,
        types: [Type; N],
    ) -> [Value; N] {
        let inst = self.insert(data, &types);
        self.dfg()
            .inst_results(inst)
            .try_into()
            .expect("insert must create one result per supplied type")
    }

    pub fn dense_const(&mut self, bytes: Vec<u8>, ty: Type) -> Value {
        self.editor
            .dense_constant(ty.as_vector().expect("vector constant type"), bytes)
    }
}
