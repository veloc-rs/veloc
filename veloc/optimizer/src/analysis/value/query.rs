//! Demand-driven queries over a converged, immutable snapshot.
use super::{Fact, ValueFacts, ValueInfo, evaluate};
use cranelift_entity::SecondaryMap;
use hashbrown::HashMap;
use smallvec::SmallVec;
use veloc_mir::{Block, EdgeRef, FuncBody, Inst, Successor, Value, ValueDef};

type Inputs<'a> = SmallVec<[(EdgeRef, Successor<'a>); 2]>;

#[derive(Default)]
struct BlockCache {
    block: Option<Block>,
    facts: HashMap<Value, Fact>,
}

pub struct ValueQuery<'a> {
    f: &'a FuncBody,
    facts: &'a ValueFacts,
    incoming: Option<SecondaryMap<Block, Inputs<'a>>>,
    local: BlockCache,
}

impl<'a> ValueQuery<'a> {
    pub(in crate::analysis) fn new(f: &'a FuncBody, facts: &'a ValueFacts) -> Self {
        Self {
            f,
            facts,
            incoming: None,
            local: BlockCache::default(),
        }
    }

    pub fn function(&self) -> &'a FuncBody {
        self.f
    }

    pub fn is_executable(&self, block: Block) -> bool {
        self.facts.is_executable(block)
    }

    pub fn is_edge_executable(&self, edge: EdgeRef) -> bool {
        self.facts.is_edge_executable(self.f, edge)
    }

    /// Facts valid at every use of the value.
    pub fn get(&self, value: Value) -> ValueInfo {
        ValueInfo::new(self.f, value, self.facts.fact(self.f, value))
    }

    /// Facts at the use, including constraints from executable incoming edges.
    pub fn at(&mut self, value: Value, inst: Inst) -> ValueInfo {
        let (f, facts) = (self.f, self.facts);
        let block = f.layout().inst_block(inst).unwrap();
        let global = self.get(value);
        if matches!(global.fact(), Fact::Constant(_) | Fact::Unknown) {
            return global;
        }
        // A backedge can refer to the previous iteration of a local definition.
        if f.value_block(value) == Some(block) {
            return global;
        }
        if self.local.block != Some(block) {
            self.local.facts.clear();
            self.local.block = Some(block);
        } else if let Some(&fact) = self.local.facts.get(&value) {
            return ValueInfo::new(f, value, fact);
        }
        let fact = self
            .inputs(block)
            .iter()
            .map(|(edge, _)| facts.fact_on_edge(f, value, *edge))
            .reduce(Fact::join)
            .unwrap_or(global.fact());
        self.local.facts.insert(value, fact);
        ValueInfo::new(f, value, fact)
    }

    /// Facts for a source value on one particular successor occurrence.
    pub fn on_edge(&self, value: Value, edge: EdgeRef) -> ValueInfo {
        ValueInfo::new(self.f, value, self.facts.fact_on_edge(self.f, value, edge))
    }

    /// Index each executable edge once, including parallel edges. Keep the
    /// borrowed arguments so looking up a table case never rescans the table.
    fn inputs(&mut self, block: Block) -> &[(EdgeRef, Successor<'a>)] {
        let (f, facts) = (self.f, self.facts);
        let incoming = self.incoming.get_or_insert_with(|| {
            let mut incoming =
                SecondaryMap::<Block, Inputs<'a>>::with_capacity(f.dfg().block_count());
            for source in f.layout().block_order() {
                if !facts.is_executable(source) {
                    continue;
                }
                for (edge, dest) in f.outgoing_edges(source) {
                    if facts.is_edge_executable(f, edge) {
                        incoming[dest.block].push((edge, dest));
                    }
                }
            }
            incoming
        });
        &incoming[block]
    }

    /// Yield all result facts in MIR order for each executable incoming edge.
    pub(crate) fn evaluate_on_edges(
        &mut self,
        inst: Inst,
    ) -> impl Iterator<Item = SmallVec<[Fact; 2]>> + '_ {
        let (f, facts) = (self.f, self.facts);
        let block = f.layout().inst_block(inst).unwrap();
        self.inputs(block).iter().map(move |&(edge, dest)| {
            evaluate(f, inst, |v| match f.dfg().value_def(v) {
                ValueDef::BlockParam(b, i) if b == block => {
                    facts.fact_on_edge(f, dest.args[i as usize], edge)
                }
                // A backedge constrains the previous iteration of a local definition.
                ValueDef::Inst(def) if f.layout().inst_block(def) == Some(block) => {
                    facts.fact(f, v)
                }
                _ => facts.fact_on_edge(f, v, edge),
            })
        })
    }
}
