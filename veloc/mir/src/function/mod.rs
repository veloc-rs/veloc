//! Functions, block layout and structural editing.

use crate::dfg::DataFlowGraph;
use crate::{Block, Inst, Linkage, SigId, Successor, Value, ValueDef};
use alloc::string::String;

mod edit;
mod layout;
pub type ControlFlowGraph = veloc_collections::graph::ControlFlowGraph<Block>;
pub use edit::{EdgeEdit, EdgeRef, FuncEditor, InstCursor};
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

    /// Block containing the definition, if attached. Function inputs, constants
    /// and stack slots have no defining block.
    pub fn value_block(&self, value: Value) -> Option<Block> {
        match self.dfg.value_def(value) {
            ValueDef::Inst(inst) => self.layout.inst_block(inst),
            ValueDef::BlockParam(block, _) => Some(block),
            ValueDef::FunctionParam(_) | ValueDef::StackSlot { .. } | ValueDef::Const(_) => None,
        }
    }

    /// Last instruction of a complete MIR block.
    pub fn terminator(&self, block: Block) -> Inst {
        self.layout.last_inst(block).expect("terminated block")
    }

    /// Number of outgoing edges, counting repeated destinations separately.
    pub fn successor_count(&self, block: Block) -> usize {
        self.dfg.inst(self.terminator(block)).successor_count()
    }

    /// Outgoing edges in terminator order, including repeated destinations.
    pub fn outgoing_edges(&self, block: Block) -> impl Iterator<Item = (EdgeRef, Successor<'_>)> {
        self.dfg.edges(self.terminator(block))
    }

    /// Incoming edges grouped by predecessor, in successor order within each group.
    pub fn incoming_edges(&self, block: Block) -> impl Iterator<Item = (EdgeRef, Successor<'_>)> {
        self.cfg
            .preds(block)
            .iter()
            .flat_map(move |&pred| self.outgoing_edges(pred))
            .filter(move |(_, dest)| dest.block == block)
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
