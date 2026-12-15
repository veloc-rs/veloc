import "../legalize64.spec";

type Instruction = rust("crate::target::x86_64::inst::TargetInst") {
    trait = rust("host::Instruction");
    const POPCNT32: sequence(u64);
    const POPCNT64: sequence(u64);
}
type Target = rust("crate::target::x86_64::inst::FeatureSet") {
    trait = rust("host::Target");
    fn words(&self) -> sequence(u64);
    fn supports(&self, features: sequence(u64)) -> bool = vm("features");
}

select<T: Narrow | Word>(inst: lir::Ieqz<T>) {
    legal(inst);
}

// Use hardware popcount when the CPU supports it.
select(inst: lir::Ctpop<Type::I32>, target: &Target) {
    choose {
        case {
            require(target.supports(Instruction::POPCNT32));
            legal(inst);
        }
        case { popcount32(inst); }
    }
}
select(inst: lir::Ctpop<Type::I64>, target: &Target) {
    choose {
        case {
            require(target.supports(Instruction::POPCNT64));
            legal(inst);
        }
        case { popcount64(inst); }
    }
}
