//! Apply sparse propagation results only after the value and edge fixed point.
use crate::rewrite::MirFolding;
use crate::{FunctionPass, OptConfig, PassOutcome, Profile};
use veloc_analyzer::{AnalysisManager, value::ValueQuery};
use veloc_mir::{Block, EdgeEdit, EdgeRef, FuncBody, Inst, InstView, ScalarConst, Value};

pub struct SccpPass;

impl FunctionPass for SccpPass {
    fn reuse_key(&self) -> Option<core::any::TypeId> {
        Some(core::any::TypeId::of::<Self>())
    }

    fn name(&self) -> &'static str {
        "SccpPass"
    }

    fn run(&self, am: &mut AnalysisManager<'_>, _: &OptConfig, metrics: &Profile) -> PassOutcome {
        let plan = Plan::collect(am.values::<MirFolding>());
        metrics.count("sccp.constants", plan.constants.len() as u64);
        metrics.count("sccp.branches", plan.branches.len() as u64);
        if plan.constants.is_empty()
            && plan.folded.is_empty()
            && plan.branches.is_empty()
            && plan.tables.is_empty()
        {
            return PassOutcome::Unchanged;
        }
        plan.apply(am.function_mut());
        PassOutcome::Changed
    }
}

#[derive(Default)]
struct Plan {
    constants: Vec<(Value, ScalarConst)>,
    folded: Vec<Inst>,
    branches: Vec<EdgeRef>,
    tables: Vec<(Inst, Vec<EdgeEdit>)>,
}

impl Plan {
    fn collect(mut query: ValueQuery<'_, MirFolding>) -> Self {
        let mut plan = Self::default();
        let f = query.function();
        let dfg = f.dfg();
        for block in f.layout().block_order() {
            if !query.is_executable(block) {
                continue;
            }
            plan.branch(&query, block);
            for &param in dfg.block_params(block) {
                if !dfg.use_empty(param)
                    && let Some(c) = query.fact(param).constant()
                {
                    plan.constants.push((param, c));
                }
            }
            for inst in f.layout().block_insts(block) {
                let results = dfg.inst_results(inst);
                let mut folded = !results.is_empty();
                for &value in results {
                    let constant = query.fact(value).constant().or_else(|| {
                        if results.len() == 1 {
                            query.constant_at(inst)
                        } else {
                            None
                        }
                    });
                    if let Some(c) = constant {
                        if !dfg.use_empty(value) {
                            plan.constants.push((value, c));
                        }
                    } else {
                        folded = false;
                    }
                }
                if folded {
                    plan.folded.push(inst);
                }
            }
        }
        plan
    }

    fn branch(&mut self, query: &ValueQuery<'_, MirFolding>, block: Block) {
        let f = query.function();
        let inst = f.terminator(block);
        let view = f.dfg().inst(inst);
        if !matches!(view, InstView::Br { .. } | InstView::BrTable { .. }) {
            return;
        }
        let mut live = f
            .dfg()
            .edges(inst)
            .filter(|(edge, _)| query.is_edge_executable(*edge));
        let Some((first, dest)) = live.next() else {
            return;
        };
        // Parallel edges can differ in arguments whose parameters will be
        // replaced by constants. All other arguments must agree positionally.
        let params = f.dfg().block_params(dest.block);
        if live.all(|(_, other)| {
            other.block == dest.block
                && dest
                    .args
                    .iter()
                    .zip(other.args)
                    .zip(params)
                    .all(|((&a, &b), &param)| a == b || query.fact(param).constant().is_some())
        }) {
            self.branches.push(first);
        } else if matches!(view, InstView::BrTable { .. }) {
            // Preserve case numbers, including holes. Redirect infeasible slots
            // to an existing live edge without expanding a large operand list.
            let edits: Vec<_> = f
                .dfg()
                .edges(inst)
                .filter(|(edge, old)| {
                    !query.is_edge_executable(*edge)
                        && *old != dest
                        && dest.args.len() <= old.args.len()
                })
                .map(|(edge, _)| EdgeEdit {
                    index: edge.index,
                    dest: dest.into_owned(),
                })
                .collect();
            if !edits.is_empty() {
                self.tables.push((inst, edits));
            }
        }
    }

    fn apply(self, f: &mut FuncBody) {
        // Drop dead uses before replacing values. Edge positions refer to
        // the original terminator, so apply all table edits in one batch.
        for edge in self.branches {
            f.edit().fold_to_edge(edge);
        }
        for (inst, edits) in self.tables {
            f.edit().apply_edge_edits(inst, &edits);
        }
        for (value, constant) in self.constants {
            let literal = f.edit().constant(constant.into());
            f.edit().replace_all_uses(value, literal);
        }
        f.edit().erase_insts(&self.folded);
        f.edit().remove_unreachable();
    }
}
