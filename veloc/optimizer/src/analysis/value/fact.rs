use super::KnownBits;
use super::range::IntRange;
use veloc_mir::{IntCC, ScalarConst, Type};

/// Value-propagation lattice. Unknown means no information has arrived yet,
/// not an IR undef value. Facts never serve as operand identities.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Fact {
    #[default]
    Unknown,
    Constant(ScalarConst),
    Integer {
        range: IntRange,
        bits: KnownBits,
    },
    Varying,
}

impl Fact {
    /// Return the new lattice value only when its users need another visit.
    pub(super) fn join_changed(self, input: Self) -> Option<Self> {
        if self == Self::Varying || input == Self::Unknown {
            return None;
        }
        let next = self.join(input);
        (next != self).then_some(next)
    }

    /// Merge facts for the same MIR type, as guaranteed by SSA and Select.
    pub fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, x) | (x, Self::Unknown) => x,
            (a, b) if a == b => a,
            (a, b) => match (a.known_range(), b.known_range()) {
                (Some(a), Some(b)) => {
                    debug_assert_eq!(a.ty, b.ty);
                    let left = self.bits();
                    let right = other.bits();
                    let range = a.union(&b);
                    let bits = KnownBits {
                        zero: left.zero & right.zero,
                        one: left.one & right.one,
                    };
                    // A repeated input can already be covered by the current
                    // fact. Avoid normalizing the same interval and bits again.
                    if range == a && bits == left {
                        return self;
                    }
                    Self::integer(range, bits)
                }
                _ => Self::Varying,
            },
        }
    }

    /// Narrow an integer fact without losing known bits. None denotes a
    /// contradiction. Pending or unsupported values keep their original fact.
    pub fn refine(self, allowed: IntRange) -> Option<Self> {
        let Some(current) = self.range(allowed.ty) else {
            return Some(self);
        };
        debug_assert_eq!(current.ty, allowed.ty);
        let range = current.intersect(&allowed);
        if range == current {
            return Some(self);
        }
        Self::try_integer(range, self.bits())
    }

    /// Intersect the interval with the bounds implied by the bits. Conversely,
    /// the common high bits of both unsigned bounds hold throughout the range.
    pub(super) fn integer(range: IntRange, bits: KnownBits) -> Self {
        // A contradictory speculative edge must not produce an SSA constant.
        Self::try_integer(range, bits).unwrap_or(Self::Varying)
    }

    fn try_integer(mut range: IntRange, mut bits: KnownBits) -> Option<Self> {
        let mask = range.mask();
        bits.zero &= mask;
        bits.one &= mask;
        if bits != KnownBits::default() {
            let bounds = IntRange::inclusive(range.ty, bits.one, mask & !bits.zero);
            range = range.intersect(&bounds);
        }
        if range.is_empty() {
            return None;
        }
        if let Some(c) = range.singleton() {
            return bits.allows(c.to_bits()).then_some(Self::Constant(c));
        }
        if range.is_full() && bits == KnownBits::default() {
            return Some(Self::Varying);
        }
        let (lo, hi) = (range.unsigned_min(), range.unsigned_max());
        let differing = u64::MAX.checked_shr((lo ^ hi).leading_zeros()).unwrap_or(0);
        let common = mask & !differing;
        bits.zero |= !lo & common;
        bits.one |= lo & common;
        (bits.zero & bits.one == 0).then_some(Self::Integer { range, bits })
    }

    pub fn bits(self) -> KnownBits {
        match self {
            Self::Integer { bits, .. } => bits,
            Self::Constant(c) => {
                let one = c.to_bits();
                // Floating-point constants also expose their exact bit pattern.
                let zero = ScalarConst::from_bits_truncate(c.ty(), !one)
                    .unwrap()
                    .to_bits();
                KnownBits { zero, one }
            }
            _ => KnownBits::default(),
        }
    }

    pub fn constant(self) -> Option<ScalarConst> {
        match self {
            Self::Constant(c) => Some(c),
            _ => None,
        }
    }

    fn known_range(self) -> Option<IntRange> {
        match self {
            Self::Constant(c) => IntRange::constant(c),
            Self::Integer { range, .. } => Some(range),
            _ => None,
        }
    }

    pub fn range(self, ty: Type) -> Option<IntRange> {
        match self {
            Self::Varying => IntRange::full(ty),
            _ => self.known_range(),
        }
    }

    pub(super) fn compare(self, kind: IntCC, rhs: Self, ty: Type) -> Option<bool> {
        if matches!(kind, IntCC::Eq | IntCC::Ne) {
            let (a, b) = (self.bits(), rhs.bits());
            if a.one & b.zero != 0 || b.one & a.zero != 0 {
                return Some(kind == IntCC::Ne);
            }
        }
        self.range(ty)?.compare(kind, &rhs.range(ty)?)
    }

    /// Select between facts after established operand/constant folds have run.
    /// A varying condition joins both arms; Unknown contributes no information
    /// yet, so a resulting constant remains provisional until the fixed point.
    pub fn select(self, yes: Self, no: Self) -> Self {
        match self {
            Self::Constant(c) => {
                if c.to_bits() != 0 {
                    yes
                } else {
                    no
                }
            }
            Self::Unknown => Self::Unknown,
            Self::Varying | Self::Integer { .. } => yes.join(no),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{integer_mask, integer_width};
    use super::*;

    #[test]
    fn integer_domains_exclude_vectors_pointers_and_floats() {
        for (ty, width) in [
            (Type::BOOL, 1),
            (Type::I8, 8),
            (Type::I16, 16),
            (Type::I32, 32),
            (Type::I64, 64),
        ] {
            assert_eq!(integer_width(ty), Some(width));
            assert_eq!(integer_mask(ty), Some(((1u128 << width) - 1) as u64));
        }
        for ty in [Type::I32X4, Type::PTR, Type::F32] {
            assert_eq!(integer_width(ty), None);
            assert_eq!(integer_mask(ty), None);
        }
    }

    #[test]
    fn narrowing_distinguishes_unknown_from_contradiction() {
        let range = |lo, hi| IntRange::inclusive(Type::I8, lo, hi);
        let even = Fact::integer(range(0, 14), KnownBits { zero: 1, one: 0 });
        assert!(Fact::Unknown.refine(range(0, 3)) == Some(Fact::Unknown));
        let small = even.refine(range(0, 7)).unwrap();
        assert_eq!(small.bits().zero, 0xf9);
        assert!(small.refine(range(8, 9)).is_none());
        assert!(small.refine(range(3, 3)).is_none());
        assert_eq!(
            small
                .refine(range(4, 4))
                .unwrap()
                .constant()
                .unwrap()
                .to_bits(),
            4
        );
    }
}
