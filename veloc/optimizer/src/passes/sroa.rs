//! Partition private objects by intersecting byte ranges. Normalize the
//! representation of a partition before constructing SSA for it.
use crate::{FunctionPass, OptConfig, PassOutcome, Profile};
use veloc_analyzer::{
    AnalysisManager,
    stack::{SlotAccess, visit_partitions},
};
use veloc_mir::{FuncBody, InstView, Int, Opcode, Type, Value, function::InstOrder};

pub struct SroaPass;

impl FunctionPass for SroaPass {
    fn name(&self) -> &'static str {
        "SroaPass"
    }

    fn run(
        &self,
        am: &mut AnalysisManager<'_>,
        config: &OptConfig,
        metrics: &Profile,
    ) -> PassOutcome {
        let f = am.function_mut();
        let layout = &config.data_layout;
        let mut order = InstOrder::default();
        let mut plans = Vec::new();
        for &slot in f.stack_slots() {
            visit_partitions(f, slot, layout, |part| {
                if part.is_volatile() || part.uniform_type().is_some() {
                    return;
                }
                let bytes = part.end - part.start;
                let Some(ty) = integer_type(bytes) else {
                    return;
                };
                // Reject padding, pointers, predicates and target-specific
                // representations. Reinterpret is valid only for equal bits.
                if layout
                    .layout_of(ty)
                    .and_then(|l| l.store_size.fixed_bytes())
                    != Some(bytes)
                    || part.accesses.iter().any(|a| {
                        !a.ty.is_scalar()
                            || !(a.ty.is_float() || a.ty.is_integer())
                            || a.ty.element_bits() != Some(a.bytes() * 8)
                    })
                {
                    return;
                }
                // Partial updates read the untouched bytes. Only widen if a
                // complete store initializes them before any possible read.
                if part.accesses.iter().any(|a| a.bytes() != bytes) {
                    let first = part
                        .accesses
                        .iter()
                        .filter(|a| f.layout().inst_block(a.inst) == Some(f.entry_block()))
                        .min_by(|a, b| order.cmp(f.layout(), a.inst, b.inst));
                    if !first.is_some_and(|a| {
                        a.bytes() == bytes && f.dfg().opcode(a.inst) == Opcode::Store
                    }) {
                        return;
                    }
                }
                for &field in part.accesses {
                    if field.ty == ty && field.bytes() == bytes {
                        continue;
                    }
                    let shift = if layout.little_endian {
                        field.start - part.start
                    } else {
                        part.end - field.end
                    };
                    plans.push(Rewrite {
                        slot,
                        offset: part.start,
                        ty,
                        field,
                        shift: shift * 8,
                    });
                }
            });
        }
        metrics.count("sroa.accesses", plans.len() as u64);
        let changed = !plans.is_empty();
        for plan in plans {
            normalize(f, plan);
        }
        PassOutcome::from(changed)
    }
}

fn integer_type(bytes: u32) -> Option<Type> {
    Some(match bytes {
        1 => Type::I8,
        2 => Type::I16,
        4 => Type::I32,
        8 => Type::I64,
        _ => return None,
    })
}

struct Rewrite {
    slot: Value,
    offset: u32,
    ty: Type,
    field: SlotAccess,
    shift: u32,
}

fn normalize(f: &mut FuncBody, plan: Rewrite) {
    let Rewrite {
        slot,
        offset,
        ty,
        field,
        shift,
    } = plan;
    let inst = field.inst;
    let bits = integer_type(field.bytes()).unwrap();
    // A widened access can start at a different address. Keep its region,
    // but do not assume the narrower access's alignment at the new base.
    let flags = if field.start == offset {
        field.flags
    } else {
        field.flags.with_alignment(1)
    };
    // Narrow memory operations are supported even on backends that only
    // implement arithmetic in 32/64-bit registers.
    let word = if ty == Type::I16 { Type::I32 } else { ty };
    let unary = |f: &mut FuncBody, op, v, ty| {
        let i = f.edit().insert_before(inst, |w| w.unary(op, v), &[ty]);
        f.dfg().first_result(i).unwrap()
    };
    let binary = |f: &mut FuncBody, op, a, b| {
        let i = f
            .edit()
            .insert_before(inst, |w| w.binary(op, [a, b]), &[word]);
        f.dfg().first_result(i).unwrap()
    };
    let constant = |f: &mut FuncBody, n| f.edit().constant(Int::from_bits(word, n).unwrap().into());
    let load = |f: &mut FuncBody| {
        let i = f
            .edit()
            .insert_before(inst, |w| w.load(slot, offset, flags), &[ty]);
        let v = f.dfg().first_result(i).unwrap();
        if word == ty {
            v
        } else {
            unary(f, Opcode::ExtendU, v, word)
        }
    };
    match f.dfg().inst(inst) {
        InstView::Load { .. } => {
            let mut v = load(f);
            if shift != 0 {
                let amount = constant(f, u64::from(shift));
                v = binary(f, Opcode::IShrU, v, amount);
            }
            if bits != word {
                v = unary(f, Opcode::Wrap, v, bits);
            }
            if bits != field.ty {
                v = unary(f, Opcode::Reinterpret, v, field.ty);
            }
            f.edit().replace_results(inst, &[v]);
        }
        InstView::Store { value, .. } => {
            let mut v = value;
            if bits != field.ty {
                v = unary(f, Opcode::Reinterpret, v, bits);
            }
            if bits != word {
                v = unary(f, Opcode::ExtendU, v, word);
                if shift != 0 {
                    let amount = constant(f, u64::from(shift));
                    v = binary(f, Opcode::IShl, v, amount);
                }
                let mask = ((1u64 << (field.bytes() * 8)) - 1) << shift;
                let keep = constant(f, !mask);
                let old = load(f);
                let preserved = binary(f, Opcode::IAnd, old, keep);
                v = binary(f, Opcode::IOr, preserved, v);
            }
            if word != ty {
                v = unary(f, Opcode::Wrap, v, ty);
            }
            f.edit()
                .replace_inst(inst, |w| w.store(slot, v, offset, flags));
        }
        _ => unreachable!(),
    }
}
