//! Monotone known-bit propagation through values, block arguments and calls.
use super::{constant, width_mask};
use cranelift_entity::SecondaryMap;
use std::collections::VecDeque;
use veloc_mir::{FuncBody, Inst, Value};

pub(super) use veloc_analyzer::value::KnownBits;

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

pub(super) fn known_bits(f: &FuncBody, insts: &[Inst]) -> SecondaryMap<Value, KnownBits> {
    known_bits_with_returns(f, insts, &SecondaryMap::new())
}

pub(super) fn known_bits_with_returns(
    f: &FuncBody,
    insts: &[Inst],
    returns: &SecondaryMap<veloc_mir::FuncId, Vec<KnownBits>>,
) -> SecondaryMap<Value, KnownBits> {
    let mut facts = SecondaryMap::<Value, KnownBits>::new();
    let mut incoming = SecondaryMap::<Value, Vec<Value>>::new();
    for &inst in insts {
        for (param, arg) in f.dfg().edge_arguments(inst) {
            incoming[param].push(arg);
        }
    }
    let mut pending: VecDeque<_> = insts.iter().copied().collect();
    let mut queued = SecondaryMap::<Inst, bool>::new();
    for &inst in insts {
        queued[inst] = true;
    }
    while let Some(inst) = pending.pop_front() {
        queued[inst] = false;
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
                    update_fact(f, param, known, &mut facts, &mut pending, &mut queued);
                }
            }
        }
        if let veloc_mir::InstView::Call { func_id, .. } = f.dfg().inst(inst) {
            for (&result, &known) in f.dfg().inst_results(inst).iter().zip(&returns[func_id]) {
                update_fact(f, result, known, &mut facts, &mut pending, &mut queued);
            }
            continue;
        }
        let Some(result) = f.dfg().first_result(inst) else {
            continue;
        };
        if let Some(known) = KnownBits::evaluate(f, inst, result, |v| fact(f, &facts, v)) {
            update_fact(f, result, known, &mut facts, &mut pending, &mut queued);
        }
    }
    facts
}

fn update_fact(
    f: &FuncBody,
    value: Value,
    known: KnownBits,
    facts: &mut SecondaryMap<Value, KnownBits>,
    pending: &mut VecDeque<Inst>,
    queued: &mut SecondaryMap<Inst, bool>,
) {
    if known == facts[value] {
        return;
    }
    facts[value] = known;
    for user in f.dfg().uses(value) {
        let user = user.inst();
        if !queued[user] {
            queued[user] = true;
            pending.push_back(user);
        }
    }
}
