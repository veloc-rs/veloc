use super::{Fact, KnownBits, integer_mask, range::IntRange};
use veloc_mir::{FuncBody, ScalarConst, Type, Value};

/// A typed snapshot of one value at a particular query point. Predicates
/// return true only for properties proved by the available integer facts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ValueInfo {
    ty: Type,
    fact: Fact,
}

impl ValueInfo {
    pub(super) fn new(f: &FuncBody, value: Value, fact: Fact) -> Self {
        Self {
            ty: f.dfg().value_type(value),
            fact,
        }
    }

    pub fn ty(self) -> Type {
        self.ty
    }

    /// The underlying lattice value for transfer functions and joins.
    pub fn fact(self) -> Fact {
        self.fact
    }

    pub fn constant(self) -> Option<ScalarConst> {
        self.fact.constant()
    }

    pub fn range(self) -> Option<IntRange> {
        self.fact.range(self.ty)
    }

    pub fn known_bits(self) -> KnownBits {
        self.fact.bits()
    }

    pub fn is_non_negative(self) -> bool {
        integer_mask(self.ty).is_some_and(|mask| self.known_bits().zero & ((mask >> 1) + 1) != 0)
    }

    pub fn is_non_zero(self) -> bool {
        self.range()
            .is_some_and(|r| !r.contains(0) || self.known_bits().one != 0)
    }

    /// A power of two in the unsigned representation of the value.
    pub fn is_power_of_two(self) -> bool {
        integer_mask(self.ty).is_some_and(|mask| {
            (mask & !self.known_bits().zero).is_power_of_two() && self.is_non_zero()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_predicates_respect_type_and_sign_bit() {
        let constant = |ty, bits| ValueInfo {
            ty,
            fact: Fact::Constant(ScalarConst::from_bits(ty, bits).unwrap()),
        };
        let high = constant(Type::I64, 1 << 63);
        assert!(high.is_power_of_two());
        assert!(high.is_non_zero());
        assert!(!high.is_non_negative());

        let float = constant(Type::F32, 1 << 30);
        assert_eq!(float.known_bits().one, 1 << 30);
        assert!(float.range().is_none());
        assert!(!float.is_power_of_two());
        assert!(!float.is_non_zero());
        assert!(!float.is_non_negative());
    }

    #[test]
    fn a_single_possible_bit_can_still_be_zero() {
        let info = ValueInfo {
            ty: Type::I8,
            fact: Fact::integer(
                IntRange::full(Type::I8).unwrap(),
                KnownBits { zero: 0xf7, one: 0 },
            ),
        };
        assert!(!info.is_non_zero());
        assert!(!info.is_power_of_two());
    }
}
