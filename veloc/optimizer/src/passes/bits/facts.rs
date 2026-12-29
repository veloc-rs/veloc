//! Monotone known-bit propagation through values, block arguments and calls.
use super::{KnownBits, constant, width_mask};
use cranelift_entity::SecondaryMap;
use veloc_collections::EntityWorklist;
use veloc_mir::{FuncBody, Inst, Value};

pub(super) fn fact(
    f: &FuncBody,
    facts: &SecondaryMap<Value, KnownBits>,
    value: Value,
) -> KnownBits {
    match constant(f, value) {
        Some(bits) => KnownBits {
            zero: !bits & width_mask(f, value),
            one: bits,
        },
        None => facts[value],
    }
}

pub(super) fn known_bits_with_returns(
    f: &FuncBody,
    returns: &SecondaryMap<veloc_mir::FuncId, Vec<KnownBits>>,
) -> SecondaryMap<Value, KnownBits> {
    let mut facts = SecondaryMap::<Value, KnownBits>::new();
    let mut incoming = SecondaryMap::<Value, Vec<Value>>::new();
    let mut pending = EntityWorklist::default();
    for inst in f.layout().insts() {
        pending.push(inst);
        for (param, arg) in f.dfg().edge_arguments(inst) {
            incoming[param].push(arg);
        }
    }
    while let Some(inst) = pending.pop() {
        if f.dfg().opcode(inst).is_terminator() {
            // The meet already includes every incoming argument, even for parallel edges.
            let block = f.layout().inst_block(inst).unwrap();
            for &dest in f.cfg().succs(block) {
                for &param in f.dfg().block_params(dest) {
                    let mask = width_mask(f, param);
                    if mask == 0 {
                        continue;
                    }
                    let mut known = KnownBits {
                        zero: mask,
                        one: mask,
                    };
                    for &arg in &incoming[param] {
                        let input = fact(f, &facts, arg);
                        known.zero &= input.zero;
                        known.one &= input.one;
                    }
                    update_fact(f, param, known, &mut facts, &mut pending);
                }
            }
        }
        if let veloc_mir::InstView::Call { func_id, .. } = f.dfg().inst(inst) {
            for (&result, &known) in f.dfg().inst_results(inst).iter().zip(&returns[func_id]) {
                update_fact(f, result, known, &mut facts, &mut pending);
            }
            continue;
        }
        let Some(result) = f.dfg().first_result(inst) else {
            continue;
        };
        if let Some(known) = KnownBits::evaluate(f, inst, result, |v| fact(f, &facts, v)) {
            update_fact(f, result, known, &mut facts, &mut pending);
        }
    }
    facts
}

fn update_fact(
    f: &FuncBody,
    value: Value,
    known: KnownBits,
    facts: &mut SecondaryMap<Value, KnownBits>,
    pending: &mut EntityWorklist<Inst>,
) {
    if known == facts[value] {
        return;
    }
    facts[value] = known;
    pending.extend(f.dfg().uses(value).map(|site| site.inst()));
}
