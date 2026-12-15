//! Promote initialized, nonescaping stack cells to SSA. Disjoint fields of one
//! slot can be promoted independently after SROA selects their representation.
use crate::{FunctionPass, OptConfig, PassOutcome, Profile};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use veloc_analyzer::AnalysisManager;
use veloc_analyzer::stack::visit_partitions;
use veloc_mir::{Block, FuncBody, Inst, InstView, Opcode, Type, function::InstOrder};

pub struct Mem2RegPass;

struct Cell {
    ty: Type,
    accesses: BTreeMap<Block, Vec<Inst>>,
}

impl FunctionPass for Mem2RegPass {
    fn name(&self) -> &'static str {
        "Mem2RegPass"
    }

    fn run(
        &self,
        am: &mut AnalysisManager<'_>,
        config: &OptConfig,
        metrics: &Profile,
    ) -> PassOutcome {
        let f = am.function_mut();
        let mut cells = Vec::new();
        for &slot in f.stack_slots() {
            visit_partitions(f, slot, &config.data_layout, |part| {
                if part.is_volatile() {
                    return;
                }
                let Some(ty) = part.uniform_type() else {
                    return;
                };
                let mut accesses = BTreeMap::<Block, Vec<Inst>>::new();
                for field in part.accesses {
                    let block = f.layout().inst_block(field.inst).unwrap();
                    accesses.entry(block).or_default().push(field.inst);
                }
                cells.push(Cell { ty, accesses });
            });
        }
        let mut order = InstOrder::default();
        let mut changed = 0;
        for mut cell in cells {
            // DFG use lists can visit a load before an earlier store.
            for insts in cell.accesses.values_mut() {
                insts.sort_unstable_by(|&a, &b| order.cmp(f.layout(), a, b));
            }
            if promote(f, cell) {
                changed += 1;
            }
        }
        metrics.count("mem2reg.cells", changed);
        PassOutcome::from(changed != 0)
    }
}

fn promote(f: &mut FuncBody, mut cell: Cell) -> bool {
    let entry = f.entry_block();
    let is_store = |inst: Inst| f.dfg().opcode(inst) == Opcode::Store;
    let mut writes = HashSet::new();
    let mut pending = Vec::new();
    for (&block, insts) in &cell.accesses {
        if insts.iter().copied().any(is_store) {
            writes.insert(block);
        }
        if !is_store(insts[0]) {
            pending.push(block);
        }
    }
    let mut live_in = BTreeSet::new();
    let mut live_out = HashSet::new();
    // A load before the first store needs the incoming value. Carry it
    // backwards through predecessors until a store supplies it.
    while let Some(block) = pending.pop() {
        if live_in.insert(block) {
            // Reject before mutating the CFG if any incoming path lacks a
            // definition. Branch-local initializers need no entry store.
            if block == entry || f.cfg().preds(block).is_empty() {
                return false;
            }
            for &pred in f.cfg().preds(block) {
                if live_out.insert(pred) && !writes.contains(&pred) {
                    pending.push(pred);
                }
            }
        }
    }

    let mut params = BTreeMap::new();
    for block in live_in {
        params.insert(block, f.edit().append_block_param(block, cell.ty));
        cell.accesses.entry(block).or_default();
    }

    for (&block, insts) in &cell.accesses {
        let mut current = params.get(&block).copied();
        for &inst in insts {
            match f.dfg().inst(inst) {
                InstView::Store { value, .. } => current = Some(value),
                InstView::Load { .. } => {
                    let result = f.dfg().first_result(inst).unwrap();
                    f.edit().replace_all_uses(result, current.unwrap());
                }
                _ => unreachable!(),
            }
        }
        // Install edge uses now, so replacing a load in a later block also
        // updates values already forwarded from this block.
        if live_out.contains(&block) {
            let term = f.layout().last_inst(block).unwrap();
            let value = current.unwrap();
            f.edit().edit_successors(term, |edge| {
                if params.contains_key(&edge.block) {
                    edge.args.push(value);
                }
            });
        }
    }
    f.edit().erase_insts(cell.accesses.values().flatten());
    true
}
