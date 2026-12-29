//! Integer transfer rules shared by sparse propagation and demanded-bit simplification.
use super::integer_mask;
use veloc_mir::{FuncBody, Opcode, Type, Value};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownBits {
    pub zero: u64,
    pub one: u64,
}

impl KnownBits {
    /// Keep bits common to both alternatives.
    pub(crate) fn join(self, rhs: Self) -> Self {
        Self {
            zero: self.zero & rhs.zero,
            one: self.one & rhs.one,
        }
    }

    pub(crate) fn unary(self, opcode: Opcode, from: Type, to: Type) -> Option<Self> {
        let mask = integer_mask(to)?;
        let input = integer_mask(from)?;
        let high = mask & !input;
        Some(match opcode {
            Opcode::Wrap => Self {
                zero: self.zero & mask,
                one: self.one & mask,
            },
            Opcode::ExtendU => Self {
                zero: self.zero | high,
                one: self.one,
            },
            Opcode::ExtendS => {
                let sign = (input >> 1) + 1;
                Self {
                    zero: self.zero | if self.zero & sign != 0 { high } else { 0 },
                    one: self.one | if self.one & sign != 0 { high } else { 0 },
                }
            }
            _ => return None,
        })
    }

    pub(crate) fn binary(self, opcode: Opcode, rhs: Self, ty: Type) -> Option<Self> {
        let mask = integer_mask(ty)?;
        Some(match opcode {
            Opcode::IAnd => Self {
                zero: self.zero | rhs.zero,
                one: self.one & rhs.one,
            },
            Opcode::IOr => Self {
                zero: self.zero & rhs.zero,
                one: self.one | rhs.one,
            },
            Opcode::IXor => Self {
                zero: (self.zero & rhs.zero) | (self.one & rhs.one),
                one: (self.zero & rhs.one) | (self.one & rhs.zero),
            },
            Opcode::IShl | Opcode::IShrU | Opcode::IShrS => {
                // MIR reduces the shift count modulo the power-of-two width.
                let low = u64::from(mask.count_ones() - 1);
                if (rhs.zero | rhs.one) & low != low {
                    return None;
                }
                let amount = (rhs.one & low) as u32;
                if opcode == Opcode::IShl {
                    Self {
                        zero: ((self.zero << amount) & mask) | ((1u64 << amount) - 1),
                        one: (self.one << amount) & mask,
                    }
                } else {
                    let high = mask & !(mask >> amount);
                    let sign = (mask >> 1) + 1;
                    Self {
                        zero: (self.zero >> amount)
                            | if opcode == Opcode::IShrU || self.zero & sign != 0 {
                                high
                            } else {
                                0
                            },
                        one: (self.one >> amount)
                            | if opcode == Opcode::IShrS && self.one & sign != 0 {
                                high
                            } else {
                                0
                            },
                    }
                }
            }
            _ => return None,
        })
    }

    pub(super) fn allows(self, value: u64) -> bool {
        value & self.zero == 0 && value & self.one == self.one
    }
}

pub fn width_mask(f: &FuncBody, value: Value) -> u64 {
    integer_mask(f.dfg().value_type(value)).unwrap_or(0)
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
