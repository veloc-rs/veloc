//! Functions, block layout and structural editing.

use crate::dfg::DataFlowGraph;
use crate::{Block, Inst, Linkage, SigId, Value};
use alloc::string::String;

mod edit;
mod layout;
pub type ControlFlowGraph = veloc_collections::graph::ControlFlowGraph<Block>;
pub use edit::{EdgeRef, FuncEditor, InstCursor};
pub use layout::{InstOrder, Layout};

/// Module declarations indexed by the function IDs used in its bodies.
pub type FuncDecls = cranelift_entity::PrimaryMap<crate::FuncId, FuncDecl>;

/// Guarantees for the whole invocation, including any callees.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FuncEffects {
    /// Valid arguments guarantee the call cannot trigger a MIR trap.
    pub notrap: bool,
    /// The call preserves allocations that existed at entry, including across nested calls.
    pub nofree: bool,
    /// Upper bound on memory effects. An unspecified bound permits all effects.
    pub memory: veloc_types::MemoryEffect,
}

#[derive(Debug, Clone)]
pub struct FuncDecl {
    pub effects: FuncEffects,
    pub name: String,
    pub signature: SigId,
    pub linkage: Linkage,
}

/// Borrowed declaration and optional definition; never owns or duplicates either.
#[derive(Debug, Clone, Copy)]
pub struct FunctionRef<'a> {
    pub decl: &'a FuncDecl,
    pub body: Option<&'a FuncBody>,
}

impl<'a> FunctionRef<'a> {
    pub fn is_defined(&self) -> bool {
        self.body.is_some()
    }
    pub fn entry_block(&self) -> Option<Block> {
        self.body.map(FuncBody::entry_block)
    }
}

/// Function-local IR. Declarations and signatures belong to the module.
#[derive(Debug, Clone)]
pub struct FuncBody {
    dfg: DataFlowGraph,
    layout: Layout,
    cfg: ControlFlowGraph,
    entry_block: Block,
    params: alloc::vec::Vec<Value>,
    stack_slots: alloc::vec::Vec<Value>,
}

impl Default for FuncBody {
    fn default() -> Self {
        Self::new(&[])
    }
}

impl FuncBody {
    /// Create function inputs and a placed entry block without block parameters.
    pub fn new(params: &[crate::Type]) -> Self {
        Self::with_entry(params, Block(0))
    }

    /// The text parser preserves the entry block number from the input.
    pub(crate) fn with_entry(params: &[crate::Type], entry_block: Block) -> Self {
        let mut dfg = DataFlowGraph::new();
        while dfg.blocks.len() <= entry_block.0 as usize {
            dfg.create_block();
        }
        let mut layout = Layout::new();
        layout.append_block(entry_block);
        let mut body = Self {
            dfg,
            layout,
            cfg: ControlFlowGraph::new([entry_block]),
            entry_block,
            params: alloc::vec::Vec::new(),
            stack_slots: alloc::vec::Vec::new(),
        };
        for &ty in params {
            body.edit().append_function_param(ty);
        }
        body
    }
    pub fn edit(&mut self) -> FuncEditor<'_> {
        FuncEditor::new(self)
    }
    pub fn dfg(&self) -> &DataFlowGraph {
        &self.dfg
    }
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn cfg(&self) -> &ControlFlowGraph {
        &self.cfg
    }

    /// Last instruction of a complete MIR block.
    pub fn terminator(&self, block: Block) -> Inst {
        self.layout.last_inst(block).expect("terminated block")
    }

    /// Target of a non-self jump, if this block is its only predecessor.
    pub fn merge_target(&self, block: Block) -> Option<Block> {
        let last = self.layout.last_inst(block)?;
        let crate::InstView::Jump { dest } = self.dfg.inst(last) else {
            return None;
        };
        let next = dest.block;
        (next != block && self.cfg.preds(next) == [block]).then_some(next)
    }

    /// Function entry. Valid MIR has no control-flow edges into this block;
    /// it has no block parameters. Function inputs are stored separately.
    pub fn entry_block(&self) -> Block {
        self.entry_block
    }
    /// Stack object declarations in source or builder order.
    pub fn stack_slots(&self) -> &[Value] {
        &self.stack_slots
    }

    /// Only referenced slots need space in the frame.
    pub fn used_stack_slots(&self) -> impl Iterator<Item = (Value, u32, u32)> + '_ {
        self.stack_slots
            .iter()
            .copied()
            .filter(|&value| !self.dfg.use_empty(value))
            .map(|value| {
                let (size, align) = self
                    .dfg
                    .stack_slot_layout(value)
                    .expect("declared stack slot");
                (value, size, align)
            })
    }

    pub fn params(&self) -> &[Value] {
        &self.params
    }
}
