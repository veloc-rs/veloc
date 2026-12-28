//! One authoritative, contiguous operand array, with parallel reverse links.
use super::DataFlowGraph;
use crate::{Inst, Value};
use alloc::vec::Vec;
use core::ops::Range;
use cranelift_entity::{EntityRef, SecondaryMap, packed_option::PackedOption};
use veloc_collections::{LinkId as Operand, Links};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OperandRange {
    pub start: u32,
    pub len: u32,
}

impl OperandRange {
    fn range(self) -> Range<usize> {
        self.start as usize..self.start as usize + self.len as usize
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Operands {
    values: Vec<Value>,
    links: Links<Inst>,
    heads: SecondaryMap<Value, PackedOption<Operand>>,
    // Power-of-two ranges are recycled as units. No per-use allocation.
    free: Vec<Vec<u32>>,
}

impl Operands {
    pub fn get(&self, range: OperandRange) -> &[Value] {
        &self.values[range.range()]
    }

    pub fn alloc(&mut self, owner: Inst, values: &[Value]) -> OperandRange {
        let range = self.reserve(owner, values.len());
        for (offset, &value) in values.iter().enumerate() {
            self.initialize(owner, range.start + offset as u32, value);
        }
        range
    }

    // Reserve detached slots; the caller initializes each logical operand.
    fn reserve(&mut self, owner: Inst, len: usize) -> OperandRange {
        if len == 0 {
            return OperandRange::default();
        }
        let capacity = len.checked_next_power_of_two().expect("too many operands");
        let class = capacity.trailing_zeros() as usize;
        self.free
            .resize_with(self.free.len().max(class + 1), Vec::new);
        let start = self.free[class].pop().unwrap_or_else(|| {
            let start = u32::try_from(self.values.len()).expect("too many operands");
            let end = self
                .values
                .len()
                .checked_add(capacity)
                .expect("too many operands");
            assert!(end < u32::MAX as usize, "too many operands");
            self.values.resize(end, Value::default());
            self.links.resize(end, owner);
            start
        });
        OperandRange {
            start,
            len: len.try_into().expect("too many operands"),
        }
    }

    fn initialize(&mut self, owner: Inst, slot: u32, value: Value) {
        let id = Operand::from_u32(slot);
        self.values[id.index()] = value;
        self.links.set_owner(id, owner);
        self.link(id);
    }

    /// Replace disjoint groups in original order. All offsets refer to the
    /// old range, including consecutive empty groups at the same offset.
    pub fn replace_groups(
        &mut self,
        owner: Inst,
        range: OperandRange,
        groups: &[(Range<u32>, &[Value])],
    ) -> OperandRange {
        let mut len = range.len as usize;
        let mut grows = false;
        for (group, values) in groups {
            let old = group.len();
            grows |= values.len() > old;
            len = (len - old)
                .checked_add(values.len())
                .expect("too many operands");
        }
        if !grows {
            for (group, values) in groups {
                for (i, &value) in values.iter().enumerate() {
                    self.set(
                        Operand::from_u32(range.start + group.start + i as u32),
                        value,
                    );
                }
            }
            if len == range.len as usize {
                return range;
            }
            return self.retain_groups(range, |compact| {
                for (group, values) in groups {
                    compact.retain_range(group.start + values.len() as u32..group.end, |_| false);
                }
            });
        }

        // Growth may overwrite an unread group. Stream the old gaps and new
        // arguments into one fresh allocation before releasing the old uses.
        let result = self.reserve(owner, len);
        let mut read = 0;
        let mut write = result.start;
        for (group, values) in groups {
            for i in read..group.start {
                let value = self.values[(range.start + i) as usize];
                self.initialize(owner, write, value);
                write += 1;
            }
            for &value in *values {
                self.initialize(owner, write, value);
                write += 1;
            }
            read = group.end;
        }
        for i in read..range.len {
            let value = self.values[(range.start + i) as usize];
            self.initialize(owner, write, value);
            write += 1;
        }
        debug_assert_eq!(write, result.start + result.len);
        self.release(range);
        result
    }

    /// Filter ordered groups in one traversal, preserving operands outside them.
    /// The callback uses original operand positions; compaction finishes on return.
    pub fn retain_groups(
        &mut self,
        range: OperandRange,
        filter: impl FnOnce(&mut OperandCompactor<'_>),
    ) -> OperandRange {
        let mut compact = OperandCompactor {
            operands: self,
            range,
            read: 0,
            write: 0,
        };
        filter(&mut compact);
        compact.finish()
    }

    /// Keep only this contiguous group, using original operand positions.
    pub fn keep_range(&mut self, range: OperandRange, group: Range<u32>) -> OperandRange {
        self.retain_groups(range, |groups| {
            groups.retain_range(0..group.start, |_| false);
            groups.retain_range(group.end..range.len, |_| false);
        })
    }

    fn truncate(&mut self, range: OperandRange, len: u32) -> OperandRange {
        assert!(len <= range.len);
        if len == 0 {
            self.release(range);
            return OperandRange::default();
        }
        for offset in len..range.len {
            self.unlink(Operand::from_u32(range.start + offset));
        }
        // Keep the allocation's capacity derivable from its logical length.
        // Split off unused upper halves into their respective recycle buckets.
        let mut capacity = range.len.next_power_of_two();
        let retained = len.next_power_of_two();
        while capacity > retained {
            capacity /= 2;
            self.free[capacity.trailing_zeros() as usize].push(range.start + capacity);
        }
        OperandRange { len, ..range }
    }

    fn link(&mut self, id: Operand) {
        let value = self.values[id.index()];
        self.links.attach(id, &mut self.heads[value]);
    }

    fn unlink(&mut self, id: Operand) {
        let value = self.values[id.index()];
        self.links.detach(id, &mut self.heads[value]);
    }

    pub fn release(&mut self, range: OperandRange) {
        if range.len == 0 {
            return;
        }
        for offset in 0..range.len {
            self.unlink(Operand::from_u32(range.start + offset));
        }
        self.free[range.len.next_power_of_two().trailing_zeros() as usize].push(range.start);
    }

    fn set(&mut self, id: Operand, value: Value) {
        if self.values[id.index()] == value {
            return;
        }
        self.unlink(id);
        self.values[id.index()] = value;
        self.link(id);
    }
}

/// Scoped group filtering provided by `Operands::retain_groups`.
pub(super) struct OperandCompactor<'a> {
    operands: &'a mut Operands,
    range: OperandRange,
    read: u32,
    write: u32,
}

impl OperandCompactor<'_> {
    fn advance(&mut self, keep: bool) {
        if keep {
            if self.read != self.write {
                let value = self.operands.values[(self.range.start + self.read) as usize];
                self.operands
                    .set(Operand::from_u32(self.range.start + self.write), value);
            }
            self.write += 1;
        }
        self.read += 1;
    }

    /// Groups must be non-overlapping and ordered by their original positions.
    /// The predicate receives the index within this group, starting at zero.
    pub fn retain_range(&mut self, group: Range<u32>, mut keep: impl FnMut(usize) -> bool) {
        assert!(
            self.read <= group.start && group.start <= group.end && group.end <= self.range.len
        );
        while self.read < group.start {
            self.advance(true);
        }
        while self.read < group.end {
            self.advance(keep((self.read - group.start) as usize));
        }
    }

    fn finish(mut self) -> OperandRange {
        while self.read < self.range.len {
            self.advance(true);
        }
        self.operands.truncate(self.range, self.write)
    }
}

/// A borrowed operand occurrence, not a stable handle across instruction edits.
///
/// ```compile_fail
/// use veloc_mir::{InstWriter, Opcode, Value};
/// use veloc_mir::dfg::DataFlowGraph;
/// let mut dfg = DataFlowGraph::new();
/// let inst = dfg.create_inst(|writer: crate::InstWriter<'_>| writer.unary(Opcode::INeg, Value(0)));
/// let site = dfg.uses(Value(0)).next().unwrap();
/// dfg.set_operand(inst, 0, Value(1));
/// assert_eq!(site.value(), Value(0)); // A borrowed use cannot cross the edit.
/// ```
#[derive(Clone, Copy)]
pub struct Use<'a> {
    dfg: &'a DataFlowGraph,
    id: Operand,
}

impl Use<'_> {
    pub fn inst(self) -> Inst {
        self.dfg.operands.links.owner(self.id)
    }
    pub fn index(self) -> u32 {
        self.id.as_u32() - self.dfg.instructions[self.inst()].operands.start
    }
    pub fn value(self) -> Value {
        self.dfg.operands.values[self.id.index()]
    }
}

pub struct Uses<'a> {
    dfg: &'a DataFlowGraph,
    next: PackedOption<Operand>,
}

impl<'a> Iterator for Uses<'a> {
    type Item = Use<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        let id = self.next.expand()?;
        self.next = self.dfg.operands.links.next(id);
        Some(Use { dfg: self.dfg, id })
    }
}

impl DataFlowGraph {
    pub fn operands(&self, inst: Inst) -> &[Value] {
        self.operands.get(self.instructions[inst].operands)
    }

    pub fn uses(&self, value: Value) -> Uses<'_> {
        Uses {
            dfg: self,
            next: self.operands.heads[value],
        }
    }

    pub fn use_empty(&self, value: Value) -> bool {
        self.operands.heads[value].is_none()
    }

    pub fn has_one_use(&self, value: Value) -> bool {
        self.operands.heads[value]
            .expand()
            .is_some_and(|id| self.operands.links.next(id).is_none())
    }

    pub fn set_operand(&mut self, inst: Inst, index: u32, value: Value) {
        let range = self.instructions[inst].operands;
        assert!(index < range.len, "operand index out of bounds");
        self.operands
            .set(Operand::from_u32(range.start + index), value);
    }

    pub fn replace_all_uses(&mut self, old: Value, new: Value) {
        if old == new {
            return;
        }
        while let Some(id) = self.operands.heads[old].expand() {
            self.operands.set(id, new);
        }
    }
}
