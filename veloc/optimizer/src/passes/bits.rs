//! Backward demanded bits and forward known bits for scalar integer operations.
//! Unknown operations observe every input bit. Forward facts meet at block
//! parameters; module summaries can additionally describe direct call results.
use crate::analysis::value::ValueQuery;
use crate::analysis::value::bits::{KnownBits, constant, shift, width_mask};
use crate::{AnalysisManager, FunctionPass, OptConfig, PassOutcome, Profile};
use cranelift_entity::SecondaryMap;
use std::collections::VecDeque;
use veloc_mir::{FuncBody, Inst, InstView, Int, IntCC, Opcode, ScalarConst, Type, Value};
mod facts;
mod memory;
mod returns;
pub use returns::ReturnBitsPass;

pub struct BitsPass;

impl FunctionPass for BitsPass {
    fn name(&self) -> &'static str {
        "BitsPass"
    }

    fn run(
        &self,
        am: &mut AnalysisManager<'_>,
        config: &OptConfig,
        metrics: &Profile,
    ) -> PassOutcome {
        let decls = am.decls();
        let instructions = |f: &FuncBody| {
            f.layout()
                .block_order()
                .flat_map(|b| f.layout().block_insts(b))
                .collect::<Vec<_>>()
        };
        let mut insts = instructions(am.function());
        let mut changed = 0;
        if config.data_layout.little_endian
            && insts
                .iter()
                .any(|&i| am.function().dfg().opcode(i) == Opcode::Store)
        {
            let stores = memory::narrow_stores(am.values(), decls, &insts);
            if !stores.is_empty() {
                changed += stores.len();
                let f = am.function_mut();
                for store in stores {
                    store.apply(f);
                }
                insts = instructions(f);
            }
        }
        let edits = demanded_edits(am.function(), &insts, config.data_layout.little_endian);
        changed += apply(am, edits);
        // Changes to load widths and unobserved bits invalidate forward facts.
        let edits = known_edits(am.values());
        changed += apply(am, edits);
        metrics.count("bits.simplified", changed as u64);
        PassOutcome::from(changed != 0)
    }
}

enum Edit {
    Extend(Opcode, Value),
    NarrowLoad(Type),
    Mask(u32, ScalarConst),
    Forward(Value),
    Compare(IntCC, usize, Value, Int),
}

fn apply(am: &mut AnalysisManager<'_>, edits: Vec<(Inst, Edit)>) -> usize {
    let count = edits.len();
    if count != 0 {
        let f = am.function_mut();
        for (inst, edit) in edits {
            edit.apply(f, inst);
        }
    }
    count
}

impl Edit {
    fn apply(self, f: &mut FuncBody, inst: Inst) {
        match self {
            Self::Extend(op, arg) => f.edit().replace_inst(inst, |w| w.unary(op, arg)),
            Self::NarrowLoad(ty) => {
                let InstView::Load { ptr, offset, flags } = f.dfg().inst(inst) else {
                    unreachable!()
                };
                let load = f
                    .edit()
                    .insert_before(inst, |w| w.load(ptr, offset, flags), &[ty]);
                let value = f.dfg().first_result(load).unwrap();
                f.edit()
                    .replace_inst(inst, |w| w.unary(Opcode::ExtendU, value));
            }
            Self::Mask(index, literal) => {
                let replacement = f.edit().constant(literal.into());
                f.edit().set_operand(inst, index, replacement);
            }
            Self::Forward(value) => f.edit().replace_results(inst, &[value]),
            Self::Compare(kind, index, original, literal) => {
                let other = f.edit().constant(literal.into());
                let mut args = [other; 2];
                args[index] = original;
                f.edit().replace_inst(inst, |w| w.int_compare(kind, args));
            }
        }
    }
}

fn demanded_edits(f: &FuncBody, insts: &[Inst], little_endian: bool) -> Vec<(Inst, Edit)> {
    let mut edits = Vec::new();
    let demanded = demands(f, insts);
    for &inst in insts {
        let Some(result) = f.dfg().first_result(inst) else {
            continue;
        };
        let used = demanded[result];
        match f.dfg().inst(inst) {
            // Zero extension allows unsigned loads when no sign copies are observed.
            InstView::Unary {
                opcode: Opcode::ExtendS,
                arg,
                ..
            } if matches!(f.dfg().value_type(arg), Type::I8 | Type::I16)
                && used & !width_mask(f, arg) == 0 =>
            {
                edits.push((inst, Edit::Extend(Opcode::ExtendU, arg)));
            }
            // Only on little-endian targets do low bits occupy the first bytes.
            InstView::Load { flags, .. } if little_endian && !flags.is_volatile() && used != 0 => {
                let width = width_mask(f, result);
                let ty = if used <= 0xff && width > 0xff {
                    Type::I8
                } else if used <= 0xffff && width > 0xffff {
                    Type::I16
                } else if used <= 0xffff_ffff && width > 0xffff_ffff {
                    Type::I32
                } else {
                    continue;
                };
                edits.push((inst, Edit::NarrowLoad(ty)));
            }
            InstView::Binary {
                opcode: Opcode::IAnd | Opcode::IOr | Opcode::IXor,
                args,
                ..
            } if used != 0 && width_mask(f, result) != 0 => {
                for (index, &value) in args.iter().enumerate() {
                    if let Some(bits) = constant(f, value)
                        && bits & used != bits
                    {
                        let ty = f.dfg().value_type(value);
                        let literal = ScalarConst::from_bits(ty, bits & used).unwrap();
                        edits.push((inst, Edit::Mask(index as u32, literal)));
                    }
                }
            }
            _ => {}
        }
    }
    edits
}

fn known_edits(mut query: ValueQuery<'_>) -> Vec<(Inst, Edit)> {
    let f = query.function();
    let mut edits = Vec::new();
    // A definition dominates its uses even when MIR layout is not topological.
    // Rewrite consumers before erasing any producer referenced by a saved edit.
    for block in f.cfg().compute_post_order(f.entry_block()) {
        if !query.is_executable(block) {
            continue;
        }
        for inst in f.layout().block_insts(block).rev() {
            if let Some(edit) = conversion(f, inst, |v| query.known_bits_at(v, inst)) {
                edits.push((inst, edit));
                continue;
            }
            let opcode = f.dfg().opcode(inst);
            if !matches!(opcode, Opcode::IAnd | Opcode::IOr | Opcode::IXor) {
                continue;
            }
            let result = f.dfg().first_result(inst).unwrap();
            // Facts describe complete values. Preserve every bit here: removing
            // a mask only in demanded bits could invalidate a downstream fact
            // that depended on its otherwise unobserved zero bits.
            let demand = width_mask(f, result);
            if demand == 0 {
                continue;
            }
            let [lhs, rhs] = *f.dfg().operands(inst) else {
                unreachable!()
            };
            let a = query.known_bits_at(lhs, inst);
            let b = query.known_bits_at(rhs, inst);
            for (value, a, b) in [(lhs, a, b), (rhs, b, a)] {
                let unchanged = match opcode {
                    Opcode::IAnd => (a.zero | b.one) & demand == demand,
                    Opcode::IOr => (a.one | b.zero) & demand == demand,
                    Opcode::IXor => b.zero & demand == demand,
                    _ => unreachable!(),
                };
                if unchanged {
                    edits.push((inst, Edit::Forward(value)));
                    break;
                }
            }
        }
    }
    edits
}

fn conversion(f: &FuncBody, inst: Inst, mut known: impl FnMut(Value) -> KnownBits) -> Option<Edit> {
    match f.dfg().inst(inst) {
        InstView::Unary {
            opcode: op @ (Opcode::ExtendS | Opcode::ExtendU),
            arg,
            ..
        } => {
            let def = f.dfg().value_inst(arg)?;
            if let InstView::Unary {
                opcode: inner @ (Opcode::ExtendS | Opcode::ExtendU),
                arg: original,
                ..
            } = f.dfg().inst(def)
                && (inner == op || inner == Opcode::ExtendU)
            {
                return Some(Edit::Extend(inner, original));
            }
            let InstView::Unary {
                opcode: Opcode::Wrap,
                arg: original,
                ..
            } = f.dfg().inst(def)
            else {
                return None;
            };
            let result = f.dfg().first_result(inst).unwrap();
            let from = f.dfg().value_type(original);
            let to = f.dfg().value_type(result);
            if to.element_bits() < from.element_bits() {
                return None;
            }
            let narrow = width_mask(f, arg);
            let high = width_mask(f, original) & !narrow;
            let known = known(original);
            let sign = (narrow >> 1) + 1;
            let unchanged = if op == Opcode::ExtendU {
                known.zero & high == high
            } else {
                let required = high | sign;
                known.zero & required == required || known.one & required == required
            };
            if !unchanged {
                return None;
            }
            if from == to {
                Some(Edit::Forward(original))
            } else {
                Some(Edit::Extend(op, original))
            }
        }
        InstView::IntCompare { kind, args } => {
            let (kind, args) = (kind, *args);
            for index in 0..2 {
                let Some(def) = f.dfg().value_inst(args[index]) else {
                    continue;
                };
                let InstView::Unary {
                    opcode: Opcode::Wrap,
                    arg: original,
                    ..
                } = f.dfg().inst(def)
                else {
                    continue;
                };
                let Some(literal) = f.dfg().as_scalar_const(args[1 - index]) else {
                    continue;
                };
                // A nonnegative value fitting the signed narrow domain has the
                // same order after either signed or unsigned promotion.
                let required = width_mask(f, original) & !(width_mask(f, args[index]) >> 1);
                if known(original).zero & required != required {
                    continue;
                }
                let signed = matches!(kind, IntCC::LtS | IntCC::LeS | IntCC::GtS | IntCC::GeS);
                let literal = Int::from_bits(literal.ty(), literal.to_bits()).unwrap();
                let bits = if signed {
                    literal.signed() as u64
                } else {
                    literal.to_bits()
                };
                let literal = Int::from_bits(f.dfg().value_type(original), bits).unwrap();
                return Some(Edit::Compare(kind, index, original, literal));
            }
            None
        }
        _ => None,
    }
}

fn demands(f: &FuncBody, insts: &[Inst]) -> SecondaryMap<Value, u64> {
    let mut demanded = SecondaryMap::<Value, u64>::new();
    let mut pending: VecDeque<_> = insts.iter().rev().copied().collect();
    let mut queued = SecondaryMap::<Inst, bool>::new();
    for &inst in insts {
        queued[inst] = true;
    }
    while let Some(inst) = pending.pop_front() {
        queued[inst] = false;
        let args = f.dfg().operands(inst);
        let result = f.dfg().first_result(inst);
        let mask = result.map_or(0, |v| width_mask(f, v));
        let out = result.map_or(0, |v| demanded[v]);
        let opcode = f.dfg().opcode(inst);
        for (index, &value) in args.iter().enumerate() {
            let input = width_mask(f, value);
            if input == 0 {
                continue;
            }
            let bits = if mask == 0 {
                input
            } else {
                match opcode {
                    Opcode::IAnd => out & constant(f, args[1 - index]).unwrap_or(input),
                    Opcode::IOr => out & !constant(f, args[1 - index]).unwrap_or(0),
                    Opcode::IXor => out,
                    Opcode::Select if index != 0 => out,
                    Opcode::IAdd | Opcode::ISub | Opcode::IMul => {
                        if out == 0 {
                            0
                        } else {
                            u64::MAX >> out.leading_zeros()
                        }
                    }
                    Opcode::IShl | Opcode::IShrU | Opcode::IShrS if index == 0 => {
                        if let Some(amount) = shift(f, args, mask) {
                            match opcode {
                                Opcode::IShl => out >> amount,
                                Opcode::IShrU => out << amount,
                                Opcode::IShrS => {
                                    (out << amount)
                                        | if out & !(mask >> amount) != 0 {
                                            (mask >> 1) + 1
                                        } else {
                                            0
                                        }
                                }
                                _ => unreachable!(),
                            }
                        } else {
                            input
                        }
                    }
                    Opcode::Wrap | Opcode::ExtendU => out,
                    Opcode::ExtendS => {
                        out | if out & !input != 0 {
                            (input >> 1) + 1
                        } else {
                            0
                        }
                    }
                    _ => input,
                }
            } & input;
            if demanded[value] | bits == demanded[value] {
                continue;
            }
            demanded[value] |= bits;
            if let Some(def) = f.dfg().value_inst(value) {
                if !queued[def] {
                    queued[def] = true;
                    pending.push_back(def);
                }
            }
        }
    }
    demanded
}
