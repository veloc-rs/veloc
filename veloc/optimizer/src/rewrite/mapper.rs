//! Copy MIR within a function. Bindings are simultaneous substitutions:
//! a backedge can exchange two parameters, so never chase a mapped value.
use hashbrown::HashMap;
use smallvec::SmallVec;
use veloc_mir::{Block, FuncBody, Inst, Successor, SuccessorData, Type, Value};

#[derive(Default)]
pub(crate) struct ValueMapper {
    values: HashMap<Value, Value>,
}

impl ValueMapper {
    pub fn for_edge(f: &FuncBody, edge: Successor<'_>) -> Self {
        let params = f.dfg().block_params(edge.block);
        debug_assert_eq!(params.len(), edge.args.len());
        Self {
            values: params
                .iter()
                .copied()
                .zip(edge.args.iter().copied())
                .collect(),
        }
    }

    pub fn bind(&mut self, old: Value, new: Value) {
        self.values.insert(old, new);
    }

    /// Unmapped values keep their identity, including external definitions.
    pub fn resolve(&self, value: Value) -> Value {
        self.values.get(&value).copied().unwrap_or(value)
    }

    pub fn map_successor(&self, mut edge: SuccessorData) -> SuccessorData {
        for arg in &mut edge.args {
            *arg = self.resolve(*arg);
        }
        edge
    }

    pub fn map_operands(&self, f: &FuncBody, inst: Inst) -> SmallVec<[Value; 4]> {
        f.dfg()
            .operands(inst)
            .iter()
            .map(|&v| self.resolve(v))
            .collect()
    }

    pub fn clone_before(&mut self, f: &mut FuncBody, inst: Inst, anchor: Inst) {
        let args = self.map_operands(f, inst);
        let types: SmallVec<[Type; 2]> = f.dfg().result_types(inst).collect();
        let new = f
            .edit()
            .insert_before(anchor, |w| w.copy_with_operands(inst, &args), &types);
        self.bind_results(f, inst, new);
    }

    /// Reuse the operands already prepared for an attempted fold.
    pub fn clone_into(&mut self, f: &mut FuncBody, inst: Inst, block: Block, args: &[Value]) {
        let types: SmallVec<[Type; 2]> = f.dfg().result_types(inst).collect();
        let new = f
            .edit()
            .append_inst(block, |w| w.copy_with_operands(inst, args), &types);
        self.bind_results(f, inst, new);
    }

    fn bind_results(&mut self, f: &FuncBody, old: Inst, new: Inst) {
        let dfg = f.dfg();
        for (&src, &dst) in dfg.inst_results(old).iter().zip(dfg.inst_results(new)) {
            self.bind(src, dst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veloc_mir::{FuncId, ModuleParser};

    #[test]
    fn swaps_parameters_and_maps_both_results_of_a_copy() {
        let mut module = ModuleParser::new()
            .parse(
                "local function test(x: i32, y: i32) -> (i32, bool)
block0():
  jump block1(x, y)
block1(a: i32, b: i32):
  (diff: i32, flag: bool) = isub-with-overflow a, b
  br flag, block1(b, a), block2(diff, flag)
block2(result: i32, overflow: bool):
  return result, overflow",
            )
            .unwrap();
        module.validate().unwrap();
        let f = module.body_mut(FuncId(0)).unwrap();
        let block = Block(1);
        let inst = f.layout().first_inst(block).unwrap();
        let term = f.terminator(block);
        let (mut map, exit) = {
            let mut edges = f.outgoing_edges(block);
            let back = edges.next().unwrap().1;
            (
                ValueMapper::for_edge(f, back),
                edges.next().unwrap().1.into_owned(),
            )
        };
        map.clone_before(f, inst, term);
        let copy = f.layout().prev_inst(term).unwrap();
        let &[a, b] = f.dfg().block_params(block) else {
            unreachable!()
        };
        assert_eq!(f.dfg().operands(copy), &[b, a]);
        assert!(f.dfg().result_types(copy).eq([Type::I32, Type::BOOL]));
        assert_eq!(
            map.map_successor(exit).args.as_slice(),
            f.dfg().inst_results(copy)
        );
        module.validate().unwrap();
    }
}
