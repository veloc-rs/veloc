//! Integer transfer rules shared by sparse propagation and demanded-bit simplification.
use veloc_mir::{FuncBody, Inst, Opcode, Value};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownBits {
    pub zero: u64,
    pub one: u64,
}

impl KnownBits {
    pub fn evaluate(
        f: &FuncBody,
        inst: Inst,
        result: Value,
        mut bits: impl FnMut(Value) -> Self,
    ) -> Option<Self> {
        let mask = width_mask(f, result);
        if mask == 0 {
            return None;
        }
        let args = f.dfg().operands(inst);
        let mut get = |index| bits(args[index]);
        let opcode = f.dfg().opcode(inst);
        let mut known = match opcode {
            Opcode::IAnd => {
                let (a, b) = (get(0), get(1));
                Self {
                    zero: a.zero | b.zero,
                    one: a.one & b.one,
                }
            }
            Opcode::IOr => {
                let (a, b) = (get(0), get(1));
                Self {
                    zero: a.zero & b.zero,
                    one: a.one | b.one,
                }
            }
            Opcode::IXor => {
                let (a, b) = (get(0), get(1));
                Self {
                    zero: (a.zero & b.zero) | (a.one & b.one),
                    one: (a.zero & b.one) | (a.one & b.zero),
                }
            }
            Opcode::Select => {
                let (yes, no) = (get(1), get(2));
                Self {
                    zero: yes.zero & no.zero,
                    one: yes.one & no.one,
                }
            }
            Opcode::Wrap => get(0),
            Opcode::ExtendU => {
                let source = get(0);
                Self {
                    zero: source.zero | !width_mask(f, args[0]),
                    one: source.one,
                }
            }
            Opcode::ExtendS => {
                let source = get(0);
                let input = width_mask(f, args[0]);
                let sign = (input >> 1) + 1;
                Self {
                    zero: source.zero | if source.zero & sign != 0 { !input } else { 0 },
                    one: source.one | if source.one & sign != 0 { !input } else { 0 },
                }
            }
            Opcode::IShl | Opcode::IShrU | Opcode::IShrS => {
                // MIR reduces the shift count modulo the power-of-two width.
                // Only the low bits of the count need to be known.
                let count = get(1);
                let low = u64::from(mask.count_ones() - 1);
                if (count.zero | count.one) & low != low {
                    return None;
                }
                let amount = (count.one & low) as u32;
                let source = get(0);
                if opcode == Opcode::IShl {
                    KnownBits {
                        zero: (source.zero << amount) | ((1u64 << amount) - 1),
                        one: source.one << amount,
                    }
                } else {
                    let high = mask & !(mask >> amount);
                    let sign = (mask >> 1) + 1;
                    KnownBits {
                        zero: (source.zero >> amount)
                            | if opcode == Opcode::IShrU || source.zero & sign != 0 {
                                high
                            } else {
                                0
                            },
                        one: (source.one >> amount)
                            | if opcode == Opcode::IShrS && source.one & sign != 0 {
                                high
                            } else {
                                0
                            },
                    }
                }
            }
            _ => return None,
        };
        known.zero &= mask;
        known.one &= mask;
        Some(known)
    }

    pub(super) fn allows(self, value: u64) -> bool {
        value & self.zero == 0 && value & self.one == self.one
    }
}

pub fn width_mask(f: &FuncBody, value: Value) -> u64 {
    super::integer_mask(f.dfg().value_type(value)).unwrap_or(0)
}

pub fn constant(f: &FuncBody, value: Value) -> Option<u64> {
    (width_mask(f, value) != 0)
        .then(|| f.dfg().as_scalar_const(value).map(|c| c.to_bits()))
        .flatten()
}

pub fn shift(f: &FuncBody, args: &[Value], mask: u64) -> Option<u32> {
    let width = 64 - mask.leading_zeros();
    Some((constant(f, *args.get(1)?)? % u64::from(width)) as u32)
}
