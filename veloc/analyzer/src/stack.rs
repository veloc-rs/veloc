//! Uses of a stack object, including pointers derived from it.
use alloc::vec::Vec;
use veloc_mir::{
    Block, FuncBody, Inst, InstView, MemFlags, Opcode, Type, Value, function::InstOrder,
};
use veloc_types::DataLayout;

/// Visit all attached memory accesses. Returns false if the pointer is used
/// as data or escapes the supported address operations. In that case callers
/// must discard any partial results. An unknown offset alone is not an escape.
pub fn visit_private_slot(f: &FuncBody, slot: Value, mut visit: impl FnMut(Inst)) -> bool {
    let dfg = f.dfg();
    debug_assert!(dfg.stack_slot_layout(slot).is_some());
    let mut pending = Vec::new();
    let mut ptr = slot;
    loop {
        for site in dfg.uses(ptr) {
            let inst = site.inst();
            if f.layout().inst_block(inst).is_none() {
                continue;
            }
            match dfg.inst(inst) {
                InstView::PtrOffset { .. } | InstView::PtrIndex { .. } => {
                    pending.extend_from_slice(dfg.inst_results(inst));
                }
                InstView::Load { .. } => visit(inst),
                InstView::Store { value, .. } if value != ptr => visit(inst),
                InstView::Lifetime { .. } => {}
                _ => return false,
            }
        }
        let Some(next) = pending.pop() else {
            return true;
        };
        ptr = next;
    }
}

/// A single explicit live interval entirely within one basic block. Ignore
/// unpaired or repeated markers and never infer a lifetime from a last use.
pub fn local_lifetime(
    f: &FuncBody,
    slot: Value,
    order: &mut InstOrder,
) -> Option<(Block, Inst, Inst)> {
    let mut start = None;
    let mut end = None;
    for site in f.dfg().uses(slot) {
        let inst = site.inst();
        if f.layout().inst_block(inst).is_none() {
            continue;
        }
        let boundary = match f.dfg().opcode(inst) {
            Opcode::LifetimeStart => &mut start,
            Opcode::LifetimeEnd => &mut end,
            _ => continue,
        };
        if boundary.replace(inst).is_some() {
            return None;
        }
    }
    let (start, end) = (start?, end?);
    let layout = f.layout();
    let block = layout.inst_block(start)?;
    if layout.inst_block(end) != Some(block) || !order.comes_before(layout, start, end) {
        return None;
    }
    let mut contained = true;
    let private = visit_private_slot(f, slot, |inst| {
        contained &= layout.inst_block(inst) == Some(block)
            && order.comes_before(layout, start, inst)
            && order.comes_before(layout, inst, end);
    });
    (private && contained).then_some((block, start, end))
}

/// One statically located access within a slot, in the half-open byte
/// interval [start, end). Only the operation has a type.
#[derive(Clone, Copy)]
pub struct SlotAccess {
    pub inst: Inst,
    pub ty: Type,
    pub start: u32,
    pub end: u32,
    pub flags: MemFlags,
}

impl SlotAccess {
    fn resolve(f: &FuncBody, slot: Value, inst: Inst, layout: &DataLayout) -> Option<Self> {
        let access = f.access(inst)?;
        let range = access.range(layout)?;
        let (size, _) = f.dfg().stack_slot_layout(slot)?;
        let start = u32::try_from(range.offset).ok()?;
        let end = start.checked_add(range.bytes)?;
        (range.base == slot && start < end && end <= size).then_some(Self {
            inst,
            ty: access.ty,
            start,
            end,
            flags: access.flags,
        })
    }

    pub fn bytes(self) -> u32 {
        self.end - self.start
    }
}

/// One connected component of overlapping accesses, independent of type.
pub struct Partition<'a> {
    pub accesses: &'a [SlotAccess],
    pub start: u32,
    pub end: u32,
}

impl Partition<'_> {
    pub fn is_volatile(&self) -> bool {
        self.accesses.iter().any(|a| a.flags.is_volatile())
    }

    /// A common type is sufficient only if all accesses cover the same bytes.
    pub fn uniform_type(&self) -> Option<Type> {
        let ty = self.accesses[0].ty;
        self.accesses
            .iter()
            .all(|a| a.start == self.start && a.end == self.end && a.ty == ty)
            .then_some(ty)
    }
}

/// Validate the whole object before yielding any partitions. In-bounds
/// ranges are linear after normalizing to the target pointer width.
pub fn visit_partitions(
    f: &FuncBody,
    slot: Value,
    layout: &DataLayout,
    mut visit: impl FnMut(Partition<'_>),
) {
    let mut accesses = Vec::new();
    let mut unknown = false;
    let private = visit_private_slot(f, slot, |inst| {
        match SlotAccess::resolve(f, slot, inst, layout) {
            Some(access) => accesses.push(access),
            None => unknown = true,
        }
    });
    if !private || unknown {
        return;
    }
    accesses.sort_unstable_by_key(|a| a.start);
    let mut rest = accesses.as_slice();
    while let Some(first) = rest.first() {
        // Compare against the entire component, not just the previous range.
        let mut end = first.end;
        let mut n = 1;
        while n < rest.len() && rest[n].start < end {
            end = end.max(rest[n].end);
            n += 1;
        }
        let (accesses, tail) = rest.split_at(n);
        visit(Partition {
            accesses,
            start: first.start,
            end,
        });
        rest = tail;
    }
}
