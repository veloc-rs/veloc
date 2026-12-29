//! SSA availability in MIR. The caller owns the block dominator tree.
use crate::Dominators;
use veloc_mir::{Block, FuncBody, Inst, Value, function::InstOrder};

/// Reuse the instruction-order cache across placements in a function.
/// Rebuild the dominator tree whenever control-flow topology changes.
pub struct Dominance<'a> {
    pub blocks: &'a Dominators,
    order: InstOrder,
}

impl<'a> Dominance<'a> {
    pub fn new(blocks: &'a Dominators) -> Self {
        Self {
            blocks,
            order: InstOrder::default(),
        }
    }

    /// Availability on outgoing edges, including definitions inside the block.
    pub fn available_at_end(&self, f: &FuncBody, value: Value, block: Block) -> bool {
        match f.value_block(value) {
            Some(def) => self.blocks.dominates(def, block),
            // A detached instruction cannot supply a value.
            None => f.dfg().value_inst(value).is_none(),
        }
    }

    /// A block parameter is available from the start of its block, but an
    /// instruction result becomes available only after its definition.
    pub fn available_before(&mut self, f: &FuncBody, value: Value, anchor: Inst) -> bool {
        if let Some(def) = f.dfg().value_inst(value) {
            return self.inst_dominates(f, def, anchor);
        }
        f.layout()
            .inst_block(anchor)
            .is_some_and(|block| self.available_at_end(f, value, block))
    }

    pub fn inst_dominates(&mut self, f: &FuncBody, def: Inst, anchor: Inst) -> bool {
        let layout = f.layout();
        let (Some(block), Some(at)) = (layout.inst_block(def), layout.inst_block(anchor)) else {
            return false;
        };
        if block == at {
            self.order.comes_before(layout, def, anchor)
        } else {
            self.blocks.dominates(block, at)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veloc_mir::{FuncId, ModuleParser};

    #[test]
    fn availability_respects_order_parameters_and_sibling_blocks() {
        let mut module = ModuleParser::new()
            .parse(
                "local function test(x: i32, cond: bool) -> i32
block0():
  a: i32 = iadd x, i32(1)
  b: i32 = iadd x, i32(2)
  br cond, block1(a), block2()
block1(p: i32):
  c: i32 = iadd p, b
  return c
block2():
  return a",
            )
            .unwrap();
        module.validate().unwrap();
        let f = module.body_mut(FuncId(0)).unwrap();
        let tree = Dominators::compute(f.cfg(), f.entry_block());
        let mut dom = Dominance::new(&tree);
        let first = |b| f.layout().first_inst(b).unwrap();
        let a = first(Block(0));
        let b = f.layout().next_inst(a).unwrap();
        let c = first(Block(1));
        let param = f.dfg().block_params(Block(1))[0];
        let result = f.dfg().first_result(a).unwrap();
        assert!(dom.available_before(f, f.params()[0], a));
        assert!(dom.available_before(f, f.dfg().operands(a)[1], a));
        assert!(!dom.available_before(f, result, a));
        assert!(dom.available_before(f, result, b));
        assert!(dom.available_before(f, param, c));
        assert!(dom.available_at_end(f, result, Block(2)));
        assert!(!dom.available_at_end(f, param, Block(2)));
        assert!(!dom.inst_dominates(f, c, first(Block(2))));
        f.edit().move_before(b, a);
        assert!(!dom.available_before(f, result, b));
        assert!(dom.inst_dominates(f, b, a));
        module.validate().unwrap();
    }
}
