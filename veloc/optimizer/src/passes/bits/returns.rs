//! Propagate proven result bits across direct calls within a bound module.
//! Like inlining, this assumes a definition binds calls using its FuncId.
//! Imports and indirect calls remain unknown. Recursive cycles start unknown
//! and gain only facts proved from their bodies, without optimistic assumptions.
use super::facts::{fact, known_bits_with_returns};
use super::{KnownBits, conversion};
use crate::{ModulePass, OptConfig, PassOutcome, Profile};
use cranelift_entity::SecondaryMap;
use veloc_collections::EntityWorklist;
use veloc_mir::{FuncId, InstView, Module};

pub struct ReturnBitsPass;

impl ModulePass for ReturnBitsPass {
    fn name(&self) -> &'static str {
        "ReturnBitsPass"
    }

    fn run(&self, module: &mut Module, _: &OptConfig, metrics: &Profile) -> PassOutcome {
        let mut summaries = SecondaryMap::<FuncId, Vec<KnownBits>>::new();
        let mut callers = SecondaryMap::<FuncId, Vec<FuncId>>::new();
        let mut pending = EntityWorklist::default();
        for (id, function) in module.functions() {
            let Some(body) = function.body else { continue };
            summaries[id] = vec![
                KnownBits::default();
                module.signatures()[function.decl.signature].returns().len()
            ];
            pending.push(id);
            for inst in body.layout().insts() {
                if let InstView::Call { func_id, .. } = body.dfg().inst(inst) {
                    callers[func_id].push(id);
                }
            }
        }
        while let Some(id) = pending.pop() {
            let body = module.function(id).body.unwrap();
            let facts = known_bits_with_returns(body, &summaries);
            let mut summary: Option<Vec<KnownBits>> = None;
            for inst in body.layout().insts() {
                if let InstView::Return { values } = body.dfg().inst(inst) {
                    let bits: Vec<_> = values.iter().map(|&v| fact(body, &facts, v)).collect();
                    if let Some(summary) = &mut summary {
                        for (result, bits) in summary.iter_mut().zip(bits) {
                            result.zero &= bits.zero;
                            result.one &= bits.one;
                        }
                    } else {
                        summary = Some(bits);
                    }
                }
            }
            let Some(summary) = summary else { continue };
            if summary == summaries[id] {
                continue;
            }
            summaries[id] = summary;
            pending.extend(callers[id].iter().copied());
        }
        let mut changed = 0;
        for (_, body) in module.bodies_mut() {
            let insts: Vec<_> = body.layout().insts().collect();
            let facts = known_bits_with_returns(body, &summaries);
            for &inst in insts.iter().rev() {
                if let Some(edit) = conversion(body, inst, |v| fact(body, &facts, v)) {
                    edit.apply(body, inst);
                    changed += 1;
                }
            }
        }
        metrics.count("return_bits.simplified", changed);
        PassOutcome::from(changed != 0)
    }
}
