use super::KnownBits;
use super::range::IntRange;
use veloc_mir::{ScalarConst, Type};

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

    /// Intersect the interval with the bounds implied by the bits. Conversely,
    /// the common high bits of both unsigned bounds hold throughout the range.
    pub(super) fn integer(mut range: IntRange, mut bits: KnownBits) -> Self {
        let mask = range.mask();
        bits.zero &= mask;
        bits.one &= mask;
        if bits != KnownBits::default() {
            let bounds = IntRange::inclusive(range.ty, bits.one, mask & !bits.zero);
            range = range.intersect(&bounds);
        }
        // A speculative edge may carry incompatible facts. Never turn an
        // empty intersection into an SSA constant or a pending definition.
        if range.is_empty() {
            return Self::Varying;
        }
        if let Some(c) = range.singleton() {
            return Self::Constant(c);
        }
        if range.is_full() && bits == KnownBits::default() {
            return Self::Varying;
        }
        let (lo, hi) = (range.unsigned_min(), range.unsigned_max());
        let differing = u64::MAX.checked_shr((lo ^ hi).leading_zeros()).unwrap_or(0);
        let common = mask & !differing;
        bits.zero |= !lo & common;
        bits.one |= lo & common;
        if bits.zero & bits.one != 0 {
            return Self::Varying;
        }
        Self::Integer { range, bits }
    }

    pub fn bits(self) -> KnownBits {
        match self {
            Self::Integer { bits, .. } => bits,
            Self::Constant(c) => {
                let one = c.to_bits();
                let mask = u64::MAX >> (64 - c.ty().element_bits().unwrap());
                KnownBits {
                    zero: !one & mask,
                    one,
                }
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
