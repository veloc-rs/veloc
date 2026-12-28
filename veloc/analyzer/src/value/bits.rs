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
        bits: impl Fn(Value) -> Self,
    ) -> Option<Self> {
        let mask = width_mask(f, result);
        if mask == 0 {
            return None;
        }
        let args = f.dfg().operands(inst);
        let get = |index| bits(args[index]);
        let opcode = f.dfg().opcode(inst);
        let mut known = match opcode {
            Opcode::IAnd => KnownBits {
                zero: get(0).zero | get(1).zero,
                one: get(0).one & get(1).one,
            },
            Opcode::IOr => KnownBits {
                zero: get(0).zero & get(1).zero,
                one: get(0).one | get(1).one,
            },
            Opcode::IXor => KnownBits {
                zero: (get(0).zero & get(1).zero) | (get(0).one & get(1).one),
                one: (get(0).zero & get(1).one) | (get(0).one & get(1).zero),
            },
            Opcode::Select => KnownBits {
                zero: get(1).zero & get(2).zero,
                one: get(1).one & get(2).one,
            },
            Opcode::Wrap => get(0),
            Opcode::ExtendU => KnownBits {
                zero: get(0).zero | !width_mask(f, args[0]),
                one: get(0).one,
            },
            Opcode::ExtendS => {
                let input = width_mask(f, args[0]);
                let sign = (input >> 1) + 1;
                KnownBits {
                    zero: get(0).zero | if get(0).zero & sign != 0 { !input } else { 0 },
                    one: get(0).one | if get(0).one & sign != 0 { !input } else { 0 },
                }
            }
            Opcode::IShl | Opcode::IShrU | Opcode::IShrS => {
                let amount = shift(f, args, mask)?;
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
    let ty = f.dfg().value_type(value);
    if ty.as_scalar().is_none() || !(ty.is_integer() || ty == veloc_mir::Type::BOOL) {
        return 0;
    }
    match ty.element_bits() {
        Some(bits @ 1..=64) => u64::MAX >> (64 - bits),
        _ => 0,
    }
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
