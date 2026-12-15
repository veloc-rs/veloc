import "../../defs/type_sets.spec";
import "../../mir/defs/formats.spec";

rule PtrOffset {
    case (ptr, 0) => ptr;
}

// A displacement folds only if its modular sum has an unsigned MIR encoding.
fn displacement(inner: u64, outer: u32) -> optional(u32) {
    value = checked_cast(wrapping_cast(i128(inner) + i128(outer), u64), u32);
}

rule Load {
    case (PtrOffset(ptr, inner), outer, flags)
        => Load(ptr, displacement(constant_bits(inner), outer)?, flags);
}

rule Store {
    case (PtrOffset(ptr, inner), value, outer, flags)
        => Store(ptr, value, displacement(constant_bits(inner), outer)?, flags);
}
