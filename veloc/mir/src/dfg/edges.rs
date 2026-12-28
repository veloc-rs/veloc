//! Edit installed edges through their metadata and shared operand storage.
use super::DataFlowGraph;
use crate::function::EdgeRef;
use crate::{Block, Inst, Opcode, Successor, Value};
use smallvec::SmallVec;

impl DataFlowGraph {
    /// Successor occurrences in storage order, including parallel edges.
    pub fn edges(&self, inst: Inst) -> impl Iterator<Item = (EdgeRef, Successor<'_>)> {
        self.inst(inst)
            .successors()
            .enumerate()
            .map(move |(index, dest)| {
                (
                    EdgeRef {
                        inst,
                        index: index as u32,
                    },
                    dest,
                )
            })
    }

    /// Destination parameters paired with their arguments, once per occurrence.
    pub fn edge_arguments(&self, inst: Inst) -> impl Iterator<Item = (Value, Value)> {
        self.edges(inst).flat_map(|(_, dest)| {
            self.block_params(dest.block)
                .iter()
                .copied()
                .zip(dest.args.iter().copied())
        })
    }

    /// Locate every edit against the original layout before changing any lengths.
    /// Only changes to destinations require a CFG update.
    pub(crate) fn replace_edges<'a>(
        &mut self,
        inst: Inst,
        edits: impl Iterator<Item = (u32, Successor<'a>)> + Clone,
    ) -> bool {
        let stored = &mut self.instructions[inst];
        let old = stored.operands;
        let mut targets_changed = false;
        let mut groups = SmallVec::<[_; 2]>::new();
        {
            let values = self.operands.get(old);
            let mut ranges = stored.fields.edge_ranges(old.len);
            let mut next = 0;
            for (index, dest) in edits.clone() {
                assert!(
                    index >= next,
                    "edge edits must have strictly increasing indices"
                );
                let (edge, args) = ranges
                    .nth((index - next) as usize)
                    .expect("successor position out of bounds");
                next = index + 1;
                targets_changed |= edge.block != dest.block;
                if &values[args.start as usize..args.end as usize] != dest.args {
                    groups.push((args, dest.args));
                }
            }
        }
        if !groups.is_empty() {
            stored.operands = self.operands.replace_groups(inst, old, &groups);
        }
        for (index, dest) in edits {
            stored.fields.set_edge_target(index as usize, dest.block);
            stored
                .fields
                .set_stored_edge_arg_count(index as usize, dest.args.len() as u32);
        }
        targets_changed
    }

    /// Filter every occurrence of the target, including repeated table cases.
    pub(crate) fn retain_edge_args(&mut self, inst: Inst, target: Block, keep: &[bool]) {
        let stored = &mut self.instructions[inst];
        let old = stored.operands;
        let mut selected = SmallVec::<[usize; 2]>::new();
        let count = keep.iter().filter(|&&retain| retain).count() as u32;
        stored.operands = self.operands.retain_groups(old, |groups| {
            for (index, (edge, args)) in stored.fields.edge_ranges(old.len).enumerate() {
                if edge.block == target {
                    assert_eq!(
                        edge.len as usize,
                        keep.len(),
                        "successor argument count mismatch"
                    );
                    groups.retain_range(args, |index| keep[index]);
                    selected.push(index);
                }
            }
        });
        // All old ranges have been consumed; only now change stored lengths.
        for index in selected {
            stored.fields.set_stored_edge_arg_count(index, count);
        }
    }

    /// Keep one branch edge and its existing uses, without an owned snapshot.
    pub(crate) fn fold_to_edge(&mut self, edge: EdgeRef) {
        assert!(matches!(
            self.opcode(edge.inst),
            Opcode::Jump | Opcode::Br | Opcode::BrTable
        ));
        let inst = &mut self.instructions[edge.inst];
        let (dest, args) = inst
            .fields
            .edge_ranges(inst.operands.len)
            .nth(edge.index as usize)
            .expect("successor position out of bounds");
        let operands = self.operands.keep_range(inst.operands, args);
        inst.replace_with_jump(dest.block, operands);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SuccessorData;

    #[test]
    fn repeated_edges_keep_argument_ranges_and_uses_after_editing() {
        let mut dfg = DataFlowGraph::new();
        let edges = [
            SuccessorData::new(Block(1), &[Value(1), Value(2)]),
            SuccessorData::new(Block(2), &[Value(3)]),
            SuccessorData::new(Block(1), &[Value(2), Value(1)]),
        ];
        let inst =
            dfg.create_inst(|w| w.br_table(Value(0), edges.iter().map(SuccessorData::as_view)));
        dfg.retain_edge_args(inst, Block(1), &[false, true]);
        let dest = Successor {
            block: Block(2),
            args: &[Value(3), Value(4)],
        };
        dfg.replace_edges(inst, core::iter::once((1, dest)));
        assert!(dfg.edges(inst).map(|(_, edge)| edge.args).eq([
            &[Value(2)][..],
            dest.args,
            &[Value(1)][..]
        ]));
        dfg.fold_to_edge(EdgeRef { inst, index: 2 });
        assert_eq!(dfg.opcode(inst), Opcode::Jump);
        assert_eq!(dfg.operands(inst), &[Value(1)]);
        assert_eq!(dfg.uses(Value(1)).count(), 1);
        for value in [Value(0), Value(2), Value(3), Value(4)] {
            assert_eq!(dfg.uses(value).count(), 0);
        }
    }
}
