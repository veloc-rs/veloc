//! Thread predictable edges without cloning, then specialize small dispatch
//! paths. Only closed, constant-fed table parameters seed block duplication.
mod ssa;
mod trace;

use super::BlockWorklist;
use crate::analysis::value::{Fact, unique_successor};
use crate::{AnalysisManager, FunctionPass, OptConfig, PassOutcome, Profile, rewrite};
use hashbrown::{HashMap, HashSet};
use smallvec::SmallVec;
use veloc_mir::{Block, EdgeEdit, FuncBody, Inst, InstView, Value, ValueDef};

pub struct ThreadingPass;

const MAX_BLOCK_INSTS: usize = 12;
const MAX_CLONED_INSTS: usize = 512;

fn state_parameters(f: &FuncBody) -> HashSet<Value> {
    let mut inputs = HashMap::<Value, Vec<Value>>::new();
    let mut selectors = Vec::new();
    for block in f.layout().block_order() {
        let inst = f.terminator(block);
        let view = f.dfg().inst(inst);
        if let InstView::BrTable { index, .. } = view {
            selectors.push(index);
        }
        for (param, arg) in f.dfg().edge_arguments(inst) {
            inputs.entry(param).or_default().push(arg);
        }
    }
    let mut states = HashSet::new();
    for selector in selectors {
        let mut seen = HashSet::new();
        let mut pending = vec![selector];
        let mut constants = HashSet::new();
        let mut closed = true;
        while let Some(value) = pending.pop() {
            if f.dfg().as_scalar_const(value).is_some() {
                constants.insert(value);
                continue;
            }
            if !seen.insert(value) {
                continue;
            }
            if let Some(args) = inputs.get(&value) {
                pending.extend(args);
            } else {
                closed = false;
                break;
            }
        }
        if closed && constants.len() >= 2 {
            states.extend(seen);
        }
    }
    states
}

#[derive(PartialEq, Eq, Hash)]
struct Version {
    block: Block,
    constants: Vec<(Value, Value)>,
}

impl FunctionPass for ThreadingPass {
    fn reuse_key(&self) -> Option<core::any::TypeId> {
        Some(core::any::TypeId::of::<Self>())
    }
    fn name(&self) -> &'static str {
        "ThreadingPass"
    }
    fn run(&self, am: &mut AnalysisManager<'_>, _: &OptConfig, profile: &Profile) -> PassOutcome {
        let decls = am.decls();
        let (redirects, dead) = {
            let query = am.values();
            let redirects = trace::collect(&query, decls);
            let f = query.function();
            // Unreachable definitions need not dominate their uses. Remove dead
            // blocks before walking parameter chains for specialization.
            let dead = redirects.is_empty()
                && f.cfg().blocks().iter().any(|&b| !query.is_executable(b))
                && f.cfg().compute_post_order(f.entry_block()).len() < f.cfg().blocks().len();
            (redirects, dead)
        };
        let mut changed = dead || !redirects.is_empty();
        if changed {
            let f = am.function_mut();
            let bypassed = redirects.into_iter().map(|r| r.apply(f)).sum();
            profile.count("threading.bypassed", bypassed);
            f.edit().remove_unreachable();
        }
        let mut states = state_parameters(am.function());
        if states.is_empty() {
            return PassOutcome::from(changed);
        }
        let f = am.function_mut();
        let initial = f
            .layout()
            .block_order()
            .map(|b| f.layout().block_insts(b).count())
            .sum::<usize>();
        // Pay for both code growth and compilation. A budget stop preserves
        // the unmodified dispatch path for all unhandled input combinations.
        let budget = initial.min(MAX_CLONED_INSTS);
        let mut remaining = budget;
        let transported = ssa::localize(f);
        changed |= !transported.is_empty();
        for (old, param) in transported {
            if states.contains(&old) {
                states.insert(param);
            }
        }
        let original: HashSet<_> = f.layout().block_order().collect();
        let mut work = BlockWorklist::new(f.layout().block_order());
        let mut versions = HashMap::<Version, Block>::new();
        let mut clones = 0;
        let mut folded = 0;
        while let Some(block) = work.pop() {
            if !original.contains(&block) {
                continue;
            }
            let params = f.dfg().block_params(block).to_vec();
            if !params.iter().any(|p| states.contains(p)) {
                continue;
            }
            let insts: Vec<_> = f.layout().block_insts(block).collect();
            if insts.len() > MAX_BLOCK_INSTS {
                continue;
            }
            // A clone can introduce a new predecessor of the same block.
            for pred in f.cfg().preds(block).to_vec() {
                let term = f.terminator(pred);
                let candidates: SmallVec<[_; 2]> = f
                    .outgoing_edges(pred)
                    .filter(|(_, dest)| dest.block == block)
                    .filter_map(|(edge, dest)| {
                        let constants: Vec<_> = params
                            .iter()
                            .copied()
                            .zip(dest.args.iter().copied())
                            .filter(|(p, v)| {
                                states.contains(p) && f.dfg().as_scalar_const(*v).is_some()
                            })
                            .collect();
                        (!constants.is_empty())
                            .then(|| (edge.index, dest.into_owned(), Version { block, constants }))
                    })
                    .collect();
                let mut edits = SmallVec::<[_; 2]>::new();
                for (index, mut dest, key) in candidates {
                    let clone = if let Some(&clone) = versions.get(&key) {
                        clone
                    } else {
                        let cost = insts.len().max(1);
                        if cost > remaining {
                            continue;
                        }
                        remaining -= cost;
                        let (clone, branches) = duplicate(f, &key, &params, &insts);
                        versions.insert(key, clone);
                        clones += 1;
                        folded += branches;
                        for &succ in f.cfg().succs(clone) {
                            work.push(succ);
                        }
                        clone
                    };
                    dest.block = clone;
                    edits.push(EdgeEdit { index, dest });
                }
                changed |= !edits.is_empty();
                f.edit().apply_edge_edits(term, &edits);
            }
        }
        f.edit().remove_unreachable();
        profile.count("threading.cloned_blocks", clones);
        profile.count("threading.folded_branches", folded);
        profile.count("threading.growth_cost", (budget - remaining) as u64);
        PassOutcome::from(changed)
    }
}

fn duplicate(
    f: &mut FuncBody,
    version: &Version,
    params: &[Value],
    insts: &[Inst],
) -> (Block, u64) {
    let block = f.edit().create_block();
    f.edit().append_block(block);
    let constants: HashMap<_, _> = version.constants.iter().copied().collect();
    let mut values = HashMap::new();
    for &param in params {
        let ty = f.dfg().value_type(param);
        let new = f.edit().append_block_param(block, ty);
        values.insert(param, constants.get(&param).copied().unwrap_or(new));
    }
    let mut branches = 0;
    for &inst in insts {
        let args: Vec<_> = f
            .dfg()
            .operands(inst)
            .iter()
            .map(|v| {
                values.get(v).copied().unwrap_or_else(|| {
                    debug_assert!(matches!(
                        f.dfg().value_def(*v),
                        ValueDef::Const(_)
                            | ValueDef::StackSlot { .. }
                            | ValueDef::FunctionParam(_)
                    ));
                    *v
                })
            })
            .collect();
        let results = f.dfg().inst_results(inst).to_vec();
        let types: Vec<_> = results.iter().map(|&v| f.dfg().value_type(v)).collect();
        if let Some(folds) = rewrite::fold(f.dfg().inst_fields(inst), &args, &types, |v| {
            f.dfg().as_scalar_const(v)
        }) {
            for (&old, fold) in results.iter().zip(folds) {
                let new = match fold {
                    rewrite::Fold::Operand(i) => args[i],
                    rewrite::Fold::Constant(c) => f.edit().constant(c.into()),
                };
                values.insert(old, new);
            }
            continue;
        }
        let view = f.dfg().inst(inst);
        if matches!(view, InstView::Br { .. } | InstView::BrTable { .. })
            && let Some(index) = unique_successor(view, |v| {
                f.dfg()
                    .as_scalar_const(values.get(&v).copied().unwrap_or(v))
                    .map_or(Fact::Varying, Fact::Constant)
            })
        {
            let mut dest = view.successors().nth(index).unwrap().into_owned();
            for arg in &mut dest.args {
                *arg = values.get(arg).copied().unwrap_or(*arg);
            }
            f.edit().append_inst(block, |w| w.jump(dest.as_view()), &[]);
            branches += 1;
        } else {
            let new = f
                .edit()
                .append_inst(block, |w| w.copy_with_operands(inst, &args), &types);
            for (&old, &new) in results.iter().zip(f.dfg().inst_results(new)) {
                values.insert(old, new);
            }
        }
    }
    (block, branches)
}
