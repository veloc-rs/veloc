import "../legalize64.spec";

select(inst: lir::SymbolAddr) { legal(inst); }

select<T: Word>(inst: lir::Ieqz<T>) {
    legal(inst);
}

select<T: Narrow>(inst: lir::Ieqz<T>) {
    replace(inst, build(inst { src: lir::Zext<Type::I32>(inst.src) }));
}

select<T: Narrow, U: Narrow>(inst: lir::Trunc<T, U>) { legal(inst); }
select<T: Narrow, U: Narrow>(inst: lir::Zext<T, U> | lir::Sext<T, U>) { legal(inst); }
select<T: Narrow>(inst: lir::Zext<T, Type::BOOL>) { legal(inst); }

// RV64GC does not require Zbb.
select(inst: lir::Ctpop<Type::I32>) { popcount32(inst); }
select(inst: lir::Ctpop<Type::I64>) { popcount64(inst); }
