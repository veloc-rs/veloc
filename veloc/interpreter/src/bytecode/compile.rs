use super::stack::{StackLayout, stack_layout};
use crate::bytecode::inst::{CodeWord, Reg, TypePair, emit, emit_auto};
use cranelift_entity::SecondaryMap;
use smallvec::SmallVec;
use veloc_analyzer::{LiveInterval, analyze_liveness};
use veloc_mir::{
    Block, FuncBody, FuncId, Inst, InstView, Intrinsic, ModuleId, Opcode as IrOpcode, Successor,
    Type, Value,
};

macro_rules! unary_dispatch_op {
    ($arg_reg:expr, $dst:expr, $ty:expr, $code:expr, $f32_op:ident, $f64_op:ident) => {
        match $ty {
            Type::F32 => emit::$f32_op($code, $dst, $arg_reg),
            Type::F64 => emit::$f64_op($code, $dst, $arg_reg),
            _ => return None,
        }
    };
    ($arg_reg:expr, $dst:expr, $ty:expr, $code:expr, $i32_op:ident, $i64_op:ident, int) => {
        match $ty {
            Type::I32 => emit::$i32_op($code, $dst, $arg_reg),
            Type::I64 => emit::$i64_op($code, $dst, $arg_reg),
            _ => return None,
        }
    };
}

macro_rules! convert_op {
    ($arg:expr, $dst:expr, $code:expr, $from_ty:expr, $to_ty:expr,
     $f32_i32:ident, $f64_i32:ident, $f32_i64:ident, $f64_i64:ident) => {
        match ($from_ty, $to_ty) {
            (Type::F32, Type::I32) => emit::$f32_i32($code, $dst, $arg),
            (Type::F64, Type::I32) => emit::$f64_i32($code, $dst, $arg),
            (Type::F32, Type::I64) => emit::$f32_i64($code, $dst, $arg),
            (Type::F64, Type::I64) => emit::$f64_i64($code, $dst, $arg),
            _ => return None,
        }
    };
}

macro_rules! convert_int_to_float_op {
    ($arg:expr, $dst:expr, $code:expr, $from_ty:expr, $to_ty:expr,
     $i32_f32:ident, $i64_f32:ident, $i32_f64:ident, $i64_f64:ident) => {
        match ($from_ty, $to_ty) {
            (Type::I32, Type::F32) => emit::$i32_f32($code, $dst, $arg),
            (Type::I64, Type::F32) => emit::$i64_f32($code, $dst, $arg),
            (Type::I32, Type::F64) => emit::$i32_f64($code, $dst, $arg),
            (Type::I64, Type::F64) => emit::$i64_f64($code, $dst, $arg),
            _ => return None,
        }
    };
}

/// A control-flow target relative to its source instruction.
#[derive(Debug, Clone, Default)]
#[repr(C)]
pub struct JumpTarget {
    /// Signed byte offset from the source instruction.
    pub offset: i32,
    /// Number of register moves
    pub num_moves: u16,
    /// Offset into regs where moves are stored (as pairs of dst, src)
    pub moves_offset: u32,
}

const _: () = assert!(core::mem::size_of::<JumpTarget>() == 12);

fn relative_byte_offset(source_pc: usize, target_pc: u32) -> i64 {
    let source_pc = i64::try_from(source_pc).expect("bytecode source PC overflow");
    let instruction_offset = i64::from(target_pc) - source_pc;
    instruction_offset
        .checked_mul(core::mem::size_of::<CodeWord>() as i64)
        .expect("bytecode jump offset overflow")
}

/// Data section stored as u16 words for efficient register access
/// For Jump targets, they are stored in a separate Vec<JumpTarget>
#[derive(Debug, Clone, Default)]
pub struct DataSection {
    pub controls: Vec<ControlSite>,
    /// Register lists stored as Reg (counts are encoded in instructions)
    pub regs: Vec<Reg>,
    /// Jump targets with relative offsets and register moves
    pub jump_targets: Vec<JumpTarget>,
}

impl DataSection {
    pub fn new() -> Self {
        Self {
            controls: Vec::new(),
            regs: Vec::new(),
            jump_targets: Vec::new(),
        }
    }

    /// Add return registers for Return instruction
    /// Returns the offset (in u16 words) where data starts
    /// Note: count is encoded in instruction, regs only stores registers
    pub fn add_return_regs(&mut self, regs: &[Reg]) -> u32 {
        let offset = self.regs.len();
        self.regs.extend_from_slice(regs);
        offset as u32
    }

    /// Add call data (ret_regs + arg_regs) for Call/CallIndirect/CallIntrinsic
    /// Returns the offset (in u16 words) where data starts
    /// Note: counts are encoded in instruction, regs only stores registers
    pub fn add_call_data(&mut self, ret_regs: &[Reg], arg_regs: &[Reg]) -> u32 {
        let offset = self.regs.len();
        self.regs.extend_from_slice(ret_regs);
        self.regs.extend_from_slice(arg_regs);
        offset as u32
    }

    /// Add Jump targets with their register moves
    /// Returns (offset in jump_targets, num_targets)
    pub fn add_jump_target(&mut self, target: JumpTarget) -> u32 {
        let offset = self.jump_targets.len();
        self.jump_targets.push(target);
        offset as u32
    }

    #[inline(always)]
    /// Get return register (count is encoded in instruction)
    pub fn return_reg(&self, offset: usize, index: usize) -> Reg {
        self.regs[offset + index]
    }

    #[inline(always)]
    /// Get return register for call data (counts are encoded in instruction)
    pub fn call_ret_reg(&self, offset: usize, index: usize) -> Reg {
        self.regs[offset + index]
    }

    #[inline(always)]
    /// Get argument register for call data (counts are encoded in instruction)
    pub fn call_arg_reg(&self, offset: usize, ret_count: usize, index: usize) -> Reg {
        self.regs[offset + ret_count + index]
    }

    #[inline(always)]
    pub fn jump_move_pair(&self, target: &JumpTarget, index: usize) -> (Reg, Reg) {
        let base = target.moves_offset as usize + index * 2;
        (self.regs[base], self.regs[base + 1])
    }
}

#[derive(Debug, Clone)]
pub(crate) enum ControlSite {
    Create {
        dst: Reg,
        function: FuncId,
        cleanup: Option<FuncId>,
        ty: Type,
        captures: Vec<Reg>,
        /// Shared by all environments created at this site; only these slots
        /// contain callable handles and need tracing.
        references: alloc::sync::Arc<[usize]>,
    },
    TailCall {
        function: FuncId,
        args: Vec<Reg>,
    },
    TailCallValue {
        callee: Reg,
        ty: Type,
        args: Vec<Reg>,
    },
    Call {
        callee: Reg,
        ty: Type,
        args: Vec<Reg>,
        results: Vec<Reg>,
    },
    Drop {
        callee: Reg,
    },
}

pub struct CompiledFunction {
    pub(crate) module_id: ModuleId,
    pub(crate) func_id: FuncId,
    pub(crate) code: Vec<CodeWord>,
    /// Data section: regs for register lists, jump_targets for jump targets
    pub(crate) data_section: DataSection,
    pub(crate) stack_size: usize,
    pub(crate) stack_align: usize,
    pub(crate) param_indices: Vec<Reg>,
    pub(crate) register_count: usize,
    pub(crate) roots: alloc::collections::BTreeMap<usize, Vec<Reg>>,
}

struct ValueMapper {
    map: SecondaryMap<Value, Reg>,
    next_register: u16,
    move_temp: Option<Reg>,
}

impl ValueMapper {
    fn new(func: &FuncBody, intervals: &SecondaryMap<Value, LiveInterval>) -> Self {
        let mut values: Vec<Value> = func
            .dfg()
            .values()
            .keys()
            .filter(|value| !intervals[*value].ranges.is_empty())
            .collect();
        values.sort_by_key(|value| intervals[*value].start());

        // Allocate every value before emission so block parameters keep one
        // stable destination register on all incoming edges. Treat interval
        // holes as live: this is slightly conservative, but keeps the linear
        // scan simple and guarantees that reused registers never interfere.
        let mut map = SecondaryMap::new();
        let mut active = Vec::<(u32, Reg)>::new();
        let mut free_registers = Vec::new();
        let mut next_register = 1u16;

        for value in values {
            let start = intervals[value].start();
            let mut i = 0;
            while i < active.len() {
                if active[i].0 <= start {
                    let (_, reg) = active.swap_remove(i);
                    free_registers.push(reg);
                } else {
                    i += 1;
                }
            }

            let reg = free_registers.pop().unwrap_or_else(|| {
                let reg = Reg(next_register);
                next_register = next_register
                    .checked_add(1)
                    .expect("interpreter register space exhausted");
                reg
            });
            map[value] = reg;
            active.push((intervals[value].end(), reg));
        }

        Self {
            map,
            next_register,
            move_temp: None,
        }
    }

    fn reg(&self, val: Value) -> Reg {
        let reg = self.map[val];
        if reg != Reg::NULL {
            return reg;
        }

        panic!("Value {:?} has no register mapping", val);
    }

    fn move_temp(&mut self) -> Reg {
        if let Some(reg) = self.move_temp {
            return reg;
        }
        let reg = Reg(self.next_register);
        self.next_register = self
            .next_register
            .checked_add(1)
            .expect("interpreter register space exhausted");
        self.move_temp = Some(reg);
        reg
    }
}

/// Try to emit inline bytecode for intrinsics that map directly to opcodes.
/// Returns true if the intrinsic was successfully inlined.
fn try_emit_inline_intrinsic(
    _code: &mut Vec<CodeWord>,
    _dst: u16,
    _intrinsic: Intrinsic,
    _args: &[Reg],
) -> bool {
    // Currently no intrinsics are inlineable as bytecode.
    // Math intrinsics (sin, cos, pow, etc.) need runtime libm calls.
    // Memory intrinsics need runtime support.
    false
}

/// Check if a value is a constant that can be fused into a given user instruction.
fn can_fuse_operand(func: &FuncBody, user_inst: Inst, val: Value) -> bool {
    use IrOpcode::*;
    let idata = &func.dfg().inst(user_inst);
    let constant = func.dfg().as_scalar_const(val);

    match idata {
        InstView::PtrOffset { offset, .. } => val == *offset && constant.is_some(),
        InstView::Binary { opcode, args, .. } => {
            if args[0] == args[1] {
                return false;
            }
            let res = func.dfg().first_result(user_inst).unwrap();
            let ty = func.dfg().value_type(res);
            // Only I32 and I64 binary operations currently support immediate operands in bytecode
            if ty != Type::I32 && ty != Type::I64 {
                return false;
            }

            // Binary instructions in our bytecode only support integer immediates.
            if constant
                .and_then(|c| c.as_int().map(|v| v.signed()))
                .is_none()
            {
                return false;
            }

            match opcode {
                IAdd | IAnd | IOr | IXor => {
                    debug_assert!(args[0] == val || args[1] == val);
                    true
                }
                ISub | IShl | IShrS | IShrU => args[1] == val,
                _ => false,
            }
        }
        InstView::Unary { opcode, .. } => {
            // Unary instructions can fuse integer, boolean, or float constants.
            if constant.is_none() {
                return false;
            }
            matches!(
                opcode,
                ExtendS | ExtendU | Wrap | FloatDemote | FloatPromote
            )
        }
        _ => false,
    }
}

struct Compiler<'a> {
    callable_values: Vec<Value>,
    liveness: &'a veloc_analyzer::Liveness,
    roots: alloc::collections::BTreeMap<usize, Vec<Reg>>,
    func: &'a FuncBody,
    mapper: ValueMapper,
    fused: Option<Value>,
    literal_regs: Vec<Reg>,
    code: Vec<CodeWord>,
    data_section: DataSection,
    stack: StackLayout,
    block_to_pc: SecondaryMap<Block, u32>,
    jump_fixups: Vec<(usize, Block)>,
    br_fixups: Vec<(usize, Block, Block)>,
    data_fixups: Vec<(usize, Block, usize)>,
    param_indices: Vec<Reg>,
}

impl<'a> Compiler<'a> {
    fn new(
        func: &'a FuncBody,
        mapper: ValueMapper,
        liveness: &'a veloc_analyzer::Liveness,
        stack: StackLayout,
    ) -> Self {
        Self {
            callable_values: func
                .dfg()
                .values()
                .iter()
                .filter(|(_, data)| data.ty.is_callable())
                .map(|(value, _)| value)
                .collect(),
            liveness,
            roots: alloc::collections::BTreeMap::new(),
            func,
            mapper,
            fused: None,
            literal_regs: Vec::new(),
            code: Vec::new(),
            data_section: DataSection::new(),
            stack,
            block_to_pc: SecondaryMap::new(),
            jump_fixups: Vec::new(),
            br_fixups: Vec::new(),
            data_fixups: Vec::new(),
            param_indices: Vec::new(),
        }
    }

    fn push_target(
        &mut self,
        target_block: Block,
        moves: Vec<(Reg, Reg)>,
        source_pc: usize,
    ) -> u32 {
        let num_moves = moves.len() as u16;
        let moves_offset = if num_moves == 0 {
            0
        } else {
            let offset = self.data_section.regs.len() as u32;
            for (dst, src) in &moves {
                self.data_section.regs.push(*dst);
                self.data_section.regs.push(*src);
            }
            offset
        };

        let br_offset = self.data_section.add_jump_target(JumpTarget {
            offset: 0,
            num_moves,
            moves_offset,
        });

        self.data_fixups
            .push((br_offset as usize, target_block, source_pc));
        br_offset
    }

    fn emit_binary(&mut self, inst: Inst, opcode: IrOpcode, args: &[Value; 2]) -> Option<()> {
        let res = self.func.dfg().first_result(inst).unwrap();
        let ty = self.func.dfg().value_type(res);
        let mut bin = |imm_f: &dyn Fn(&mut Vec<CodeWord>, Reg, Reg, i64),
                       reg_f: &dyn Fn(&mut Vec<CodeWord>, Reg, Reg, Reg),
                       commutative: bool| {
            let lhs_fused = self.fused == Some(args[0]);
            let rhs_fused = self.fused == Some(args[1]);

            if rhs_fused {
                let imm = self
                    .func
                    .dfg()
                    .as_scalar_const(args[1])
                    .unwrap()
                    .as_int()
                    .map(|v| v.signed())
                    .unwrap();
                let lhs = self.mapper.reg(args[0]);
                let dst = self.mapper.reg(res);
                imm_f(&mut self.code, dst, lhs, imm);
            } else if commutative && lhs_fused {
                let imm = self
                    .func
                    .dfg()
                    .as_scalar_const(args[0])
                    .unwrap()
                    .as_int()
                    .map(|v| v.signed())
                    .unwrap();
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                imm_f(&mut self.code, dst, rhs, imm);
            } else {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                reg_f(&mut self.code, dst, lhs, rhs);
            }
        };

        match (ty, opcode) {
            // Bool type uses I32 instructions for bitwise operations
            (Type::BOOL, IrOpcode::IAnd) => bin(
                &|c, d, l, i| emit::I32AndImm(c, d, l, i as u32),
                &emit::I32And,
                true,
            ),
            (Type::BOOL, IrOpcode::IOr) => bin(
                &|c, d, l, i| emit::I32OrImm(c, d, l, i as u32),
                &emit::I32Or,
                true,
            ),
            (Type::BOOL, IrOpcode::IXor) => bin(
                &|c, d, l, i| emit::I32XorImm(c, d, l, i as u32),
                &emit::I32Xor,
                true,
            ),
            (Type::I32, IrOpcode::IAdd) => bin(
                &|c, d, l, i| emit_auto::I32AddImm(c, d, l, i as u32),
                &emit::I32Add,
                true,
            ),
            (Type::I32, IrOpcode::ISub) => bin(
                &|c, d, l, i| emit::I32SubImm(c, d, l, i as u32),
                &emit::I32Sub,
                false,
            ),
            (Type::I32, IrOpcode::IMul) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I32Mul(&mut self.code, dst, lhs, rhs);
            }
            (Type::I32, IrOpcode::IAnd) => bin(
                &|c, d, l, i| emit::I32AndImm(c, d, l, i as u32),
                &emit::I32And,
                true,
            ),
            (Type::I32, IrOpcode::IOr) => bin(
                &|c, d, l, i| emit::I32OrImm(c, d, l, i as u32),
                &emit::I32Or,
                true,
            ),
            (Type::I32, IrOpcode::IXor) => bin(
                &|c, d, l, i| emit::I32XorImm(c, d, l, i as u32),
                &emit::I32Xor,
                true,
            ),
            (Type::I32, IrOpcode::IShl) => bin(
                &|c, d, l, i| emit::I32ShlImm(c, d, l, i as u32),
                &emit::I32Shl,
                false,
            ),
            (Type::I32, IrOpcode::IShrS) => bin(
                &|c, d, l, i| emit::I32ShrSImm(c, d, l, i as u32),
                &emit::I32ShrS,
                false,
            ),
            (Type::I32, IrOpcode::IShrU) => bin(
                &|c, d, l, i| emit::I32ShrUImm(c, d, l, i as u32),
                &emit::I32ShrU,
                false,
            ),
            (Type::I32, IrOpcode::IDivS) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I32DivS(&mut self.code, dst, lhs, rhs);
            }
            (Type::I32, IrOpcode::IDivU) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I32DivU(&mut self.code, dst, lhs, rhs);
            }
            (Type::I32, IrOpcode::IRemS) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I32RemS(&mut self.code, dst, lhs, rhs);
            }
            (Type::I32, IrOpcode::IRemU) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I32RemU(&mut self.code, dst, lhs, rhs);
            }
            (Type::I32, IrOpcode::IRotl) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I32RotL(&mut self.code, dst, lhs, rhs);
            }
            (Type::I32, IrOpcode::IRotr) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I32RotR(&mut self.code, dst, lhs, rhs);
            }
            (Type::I64, IrOpcode::IAdd) => bin(
                &|c, d, l, i| emit_auto::I64AddImm(c, d, l, i as u64),
                &emit::I64Add,
                true,
            ),
            (Type::I64, IrOpcode::ISub) => bin(
                &|c, d, l, i| emit::I64SubImm(c, d, l, i as u64),
                &emit::I64Sub,
                false,
            ),
            (Type::I64, IrOpcode::IMul) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I64Mul(&mut self.code, dst, lhs, rhs);
            }
            (Type::I64, IrOpcode::IAnd) => bin(
                &|c, d, l, i| emit::I64AndImm(c, d, l, i as u64),
                &emit::I64And,
                true,
            ),
            (Type::I64, IrOpcode::IOr) => bin(
                &|c, d, l, i| emit::I64OrImm(c, d, l, i as u64),
                &emit::I64Or,
                true,
            ),
            (Type::I64, IrOpcode::IXor) => bin(
                &|c, d, l, i| emit::I64XorImm(c, d, l, i as u64),
                &emit::I64Xor,
                true,
            ),
            (Type::I64, IrOpcode::IShl) => bin(
                &|c, d, l, i| emit::I64ShlImm(c, d, l, i as u64),
                &emit::I64Shl,
                false,
            ),
            (Type::I64, IrOpcode::IShrS) => bin(
                &|c, d, l, i| emit::I64ShrSImm(c, d, l, i as u64),
                &emit::I64ShrS,
                false,
            ),
            (Type::I64, IrOpcode::IShrU) => bin(
                &|c, d, l, i| emit::I64ShrUImm(c, d, l, i as u64),
                &emit::I64ShrU,
                false,
            ),
            (Type::I64, IrOpcode::IDivS) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I64DivS(&mut self.code, dst, lhs, rhs);
            }
            (Type::I64, IrOpcode::IDivU) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I64DivU(&mut self.code, dst, lhs, rhs);
            }
            (Type::I64, IrOpcode::IRemS) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I64RemS(&mut self.code, dst, lhs, rhs);
            }
            (Type::I64, IrOpcode::IRemU) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I64RemU(&mut self.code, dst, lhs, rhs);
            }
            (Type::I64, IrOpcode::IRotl) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I64RotL(&mut self.code, dst, lhs, rhs);
            }
            (Type::I64, IrOpcode::IRotr) => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                emit::I64RotR(&mut self.code, dst, lhs, rhs);
            }
            (ty, opcode) if ty.is_float() => {
                let lhs = self.mapper.reg(args[0]);
                let rhs = self.mapper.reg(args[1]);
                let dst = self.mapper.reg(res);
                let is_f32 = ty == Type::F32;
                match (opcode, is_f32) {
                    (IrOpcode::FAdd, true) => emit::F32Add(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FAdd, false) => emit::F64Add(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FSub, true) => emit::F32Sub(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FSub, false) => emit::F64Sub(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FMul, true) => emit::F32Mul(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FMul, false) => emit::F64Mul(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FDiv, true) => emit::F32Div(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FDiv, false) => emit::F64Div(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FMin, true) => emit::F32Min(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FMin, false) => emit::F64Min(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FMax, true) => emit::F32Max(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FMax, false) => emit::F64Max(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FCopysign, true) => emit::F32CopySign(&mut self.code, dst, lhs, rhs),
                    (IrOpcode::FCopysign, false) => {
                        emit::F64CopySign(&mut self.code, dst, lhs, rhs)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn emit_icmp(&mut self, inst: Inst, kind: veloc_mir::IntCC, args: &[Value; 2]) -> Option<()> {
        let lhs = self.mapper.reg(args[0]);
        let rhs = self.mapper.reg(args[1]);
        let dst = self.mapper.reg(self.func.dfg().first_result(inst).unwrap());
        let ty = self.func.dfg().value_type(args[0]);

        use veloc_mir::IntCC::*;
        match (ty, kind) {
            (Type::I32, Eq) => emit::I32Eq(&mut self.code, dst, lhs, rhs),
            (Type::I32, Ne) => emit::I32Ne(&mut self.code, dst, lhs, rhs),
            (Type::I32, LtS) => emit::I32LtS(&mut self.code, dst, lhs, rhs),
            (Type::I32, LtU) => emit::I32LtU(&mut self.code, dst, lhs, rhs),
            (Type::I32, LeS) => emit::I32LeS(&mut self.code, dst, lhs, rhs),
            (Type::I32, LeU) => emit::I32LeU(&mut self.code, dst, lhs, rhs),
            (Type::I32, GtS) => emit::I32GtS(&mut self.code, dst, lhs, rhs),
            (Type::I32, GtU) => emit::I32GtU(&mut self.code, dst, lhs, rhs),
            (Type::I32, GeS) => emit::I32GeS(&mut self.code, dst, lhs, rhs),
            (Type::I32, GeU) => emit::I32GeU(&mut self.code, dst, lhs, rhs),
            (Type::I64, Eq) => emit::I64Eq(&mut self.code, dst, lhs, rhs),
            (Type::I64, Ne) => emit::I64Ne(&mut self.code, dst, lhs, rhs),
            (Type::I64, LtS) => emit::I64LtS(&mut self.code, dst, lhs, rhs),
            (Type::I64, LtU) => emit::I64LtU(&mut self.code, dst, lhs, rhs),
            (Type::I64, LeS) => emit::I64LeS(&mut self.code, dst, lhs, rhs),
            (Type::I64, LeU) => emit::I64LeU(&mut self.code, dst, lhs, rhs),
            (Type::I64, GtS) => emit::I64GtS(&mut self.code, dst, lhs, rhs),
            (Type::I64, GtU) => emit::I64GtU(&mut self.code, dst, lhs, rhs),
            (Type::I64, GeS) => emit::I64GeS(&mut self.code, dst, lhs, rhs),
            (Type::I64, GeU) => emit::I64GeU(&mut self.code, dst, lhs, rhs),
            (Type::BOOL, Eq) => emit::I32Eq(&mut self.code, dst, lhs, rhs),
            (Type::BOOL, Ne) => emit::I32Ne(&mut self.code, dst, lhs, rhs),
            (Type::PTR, Eq) => emit::I64Eq(&mut self.code, dst, lhs, rhs),
            (Type::PTR, Ne) => emit::I64Ne(&mut self.code, dst, lhs, rhs),
            (Type::PTR, LtU) => emit::I64LtU(&mut self.code, dst, lhs, rhs),
            (Type::PTR, LeU) => emit::I64LeU(&mut self.code, dst, lhs, rhs),
            (Type::PTR, GtU) => emit::I64GtU(&mut self.code, dst, lhs, rhs),
            (Type::PTR, GeU) => emit::I64GeU(&mut self.code, dst, lhs, rhs),
            _ => return None,
        }
        Some(())
    }

    fn emit_fcmp(&mut self, inst: Inst, kind: veloc_mir::FloatCC, args: &[Value; 2]) -> Option<()> {
        let lhs = self.mapper.reg(args[0]);
        let rhs = self.mapper.reg(args[1]);
        let dst = self.mapper.reg(self.func.dfg().first_result(inst).unwrap());
        let ty = self.func.dfg().value_type(args[0]);

        use veloc_mir::FloatCC::*;
        match (ty, kind) {
            (Type::F32, Eq) => emit::F32Eq(&mut self.code, dst, lhs, rhs),
            (Type::F32, Ne) => emit::F32Ne(&mut self.code, dst, lhs, rhs),
            (Type::F32, Lt) => emit::F32Lt(&mut self.code, dst, lhs, rhs),
            (Type::F32, Le) => emit::F32Le(&mut self.code, dst, lhs, rhs),
            (Type::F32, Gt) => emit::F32Gt(&mut self.code, dst, lhs, rhs),
            (Type::F32, Ge) => emit::F32Ge(&mut self.code, dst, lhs, rhs),
            (Type::F64, Eq) => emit::F64Eq(&mut self.code, dst, lhs, rhs),
            (Type::F64, Ne) => emit::F64Ne(&mut self.code, dst, lhs, rhs),
            (Type::F64, Lt) => emit::F64Lt(&mut self.code, dst, lhs, rhs),
            (Type::F64, Le) => emit::F64Le(&mut self.code, dst, lhs, rhs),
            (Type::F64, Gt) => emit::F64Gt(&mut self.code, dst, lhs, rhs),
            (Type::F64, Ge) => emit::F64Ge(&mut self.code, dst, lhs, rhs),
            _ => return None,
        }
        Some(())
    }

    fn emit_load(&mut self, inst: Inst, ptr: Value, offset: u32) -> Option<()> {
        let ptr_reg = self.mapper.reg(ptr);
        let res = self.func.dfg().first_result(inst).unwrap();
        let dst = self.mapper.reg(res);
        let ty = self.val_ty(res);

        match ty {
            Type::I32 => emit::I32Load(&mut self.code, dst, ptr_reg, offset),
            Type::I64 | Type::PTR => emit::I64Load(&mut self.code, dst, ptr_reg, offset),
            Type::F32 => emit::F32Load(&mut self.code, dst, ptr_reg, offset),
            Type::F64 => emit::F64Load(&mut self.code, dst, ptr_reg, offset),
            Type::I8 => emit::I8Load(&mut self.code, dst, ptr_reg, offset),
            Type::I16 => emit::I16Load(&mut self.code, dst, ptr_reg, offset),
            _ => return None,
        }
        Some(())
    }

    fn emit_jump(&mut self, dest: Successor<'_>) {
        let target_block = dest.block;
        let moves = calculate_moves(self.func, dest, &mut self.mapper);

        if moves.is_empty() {
            let inst_idx = self.code.len();
            emit::Jump(&mut self.code, 0);
            self.jump_fixups.push((inst_idx, target_block));
        } else {
            let id = self.push_target(target_block, moves, self.code.len());
            emit::JumpWithMoves(&mut self.code, id);
        }
    }

    fn emit_br(&mut self, condition: Value, then_dest: Successor<'_>, else_dest: Successor<'_>) {
        let then_block = then_dest.block;
        let then_moves = calculate_moves(self.func, then_dest, &mut self.mapper);
        let else_block = else_dest.block;
        let else_moves = calculate_moves(self.func, else_dest, &mut self.mapper);
        let source_pc = self.code.len();
        let cond_reg = self.mapper.reg(condition);

        if then_moves.is_empty() && else_moves.is_empty() {
            emit::Br(&mut self.code, cond_reg, 0, 0);
            self.br_fixups.push((source_pc, then_block, else_block));
        } else {
            let then_idx = self.push_target(then_block, then_moves, source_pc);
            let else_idx = self.push_target(else_block, else_moves, source_pc);
            emit::BrWithMoves(&mut self.code, cond_reg, then_idx, else_idx);
        }
    }

    fn emit_br_table(&mut self, index: Value, table: veloc_mir::Successors<'_>) {
        let table_data = table;
        let num_targets = table_data.len() as u32;
        let source_pc = self.code.len();

        let mut br_offset = 0;
        for (i, target_call) in table_data.iter().enumerate() {
            let target_block = target_call.block;
            let moves = calculate_moves(self.func, target_call, &mut self.mapper);
            let id = self.push_target(target_block, moves, source_pc);
            if i == 0 {
                br_offset = id;
            }
        }
        // Consume index after building all targets to avoid premature free.
        let index_reg = self.mapper.reg(index);
        emit::BrTable(&mut self.code, index_reg, br_offset, num_targets);
    }

    fn emit_return(&mut self, values: &[Value]) {
        let ret_vals = values;
        let ret_regs: SmallVec<[Reg; 2]> = ret_vals.iter().map(|&v| self.mapper.reg(v)).collect();
        let num_vals = ret_regs.len() as u32;
        let data_offset = self.data_section.add_return_regs(&ret_regs);
        emit::Return(&mut self.code, data_offset, num_vals);
    }

    fn emit_call(&mut self, inst: Inst, func_id: FuncId, args: &[Value]) {
        let args_regs: SmallVec<[Reg; 4]> = args.iter().map(|&v| self.mapper.reg(v)).collect();

        let res_vals = self.func.dfg().inst_results(inst);
        let mut ret_regs: SmallVec<[Reg; 2]> = SmallVec::with_capacity(res_vals.len());
        for &v in res_vals {
            ret_regs.push(self.mapper.reg(v));
        }

        let data_offset = self.data_section.add_call_data(&ret_regs, &args_regs);
        emit::Call(
            &mut self.code,
            ret_regs.len() as u16,
            args_regs.len() as u16,
            func_id.as_u32(),
            data_offset,
        );
    }

    fn emit_call_indirect(
        &mut self,
        inst: Inst,
        ptr: Value,
        args: &[Value],
        sig_id: veloc_mir::SigId,
    ) {
        let ptr_reg = self.mapper.reg(ptr);
        let args_regs: SmallVec<[Reg; 4]> = args.iter().map(|&v| self.mapper.reg(v)).collect();

        let res_vals = self.func.dfg().inst_results(inst);
        let mut ret_regs: SmallVec<[Reg; 2]> = SmallVec::with_capacity(res_vals.len());
        for &v in res_vals {
            ret_regs.push(self.mapper.reg(v));
        }
        let data_offset = self.data_section.add_call_data(&ret_regs, &args_regs);
        emit::CallIndirect(
            &mut self.code,
            ptr_reg,
            ret_regs.len() as u16,
            args_regs.len() as u16,
            data_offset,
            sig_id.0,
        );
    }

    fn emit_call_intrinsic(&mut self, inst: Inst, intrinsic: Intrinsic, args: &[Value]) {
        let args_regs: SmallVec<[Reg; 4]> = args.iter().map(|&v| self.mapper.reg(v)).collect();
        let res_vals = self.func.dfg().inst_results(inst);
        let mut ret_regs: SmallVec<[Reg; 2]> = SmallVec::with_capacity(res_vals.len());
        for &v in res_vals {
            ret_regs.push(self.mapper.reg(v));
        }

        if ret_regs.len() == 1
            && try_emit_inline_intrinsic(&mut self.code, ret_regs[0].0, intrinsic, &args_regs)
        {
            // Inlined
        } else {
            let data_offset = self.data_section.add_call_data(&ret_regs, &args_regs);
            emit::CallIntrinsic(
                &mut self.code,
                intrinsic.as_u16(),
                ret_regs.len() as u16,
                args_regs.len() as u16,
                data_offset,
            );
        }
    }

    fn emit_unary(&mut self, inst: Inst, opcode: IrOpcode, arg: Value) -> Option<()> {
        let from_ty = self.val_ty(arg);
        let res = self.func.dfg().first_result(inst).unwrap();
        let to_ty = self.val_ty(res);

        // Try to handle constant operands first (fusion)
        if let Some(c) = self.func.dfg().as_scalar_const(arg) {
            if let Some(val) = c
                .as_int()
                .map(|v| v.signed())
                .or_else(|| c.as_bool().map(|b| b as i64))
            {
                match opcode {
                    IrOpcode::ExtendS => {
                        let res_val = match from_ty {
                            Type::I8 => val as i8 as i64,
                            Type::I16 => val as i16 as i64,
                            Type::I32 => val as i32 as i64,
                            _ => return None,
                        };
                        let dst = self.mapper.reg(res);
                        emit_auto::Iconst(&mut self.code, dst, res_val as u64);
                        return Some(());
                    }
                    IrOpcode::ExtendU => {
                        let res_val = match from_ty {
                            Type::I8 => (val as u8) as u64 as i64,
                            Type::I16 => (val as u16) as u64 as i64,
                            Type::I32 => (val as u32) as u64 as i64,
                            _ => return None,
                        };
                        let dst = self.mapper.reg(res);
                        emit_auto::Iconst(&mut self.code, dst, res_val as u64);
                        return Some(());
                    }
                    IrOpcode::Wrap => {
                        let dst = self.mapper.reg(res);
                        emit_auto::Iconst(&mut self.code, dst, (val as u32) as u64);
                        return Some(());
                    }
                    _ => {}
                }
            } else {
                match opcode {
                    IrOpcode::FloatDemote => {
                        if let Some(f64_val) = c.as_float().and_then(|v| v.as_f64()) {
                            let f = f64_val as f32;
                            let dst = self.mapper.reg(res);
                            emit_auto::Fconst(&mut self.code, dst, f.to_bits() as u64);
                            return Some(());
                        }
                    }
                    IrOpcode::FloatPromote => {
                        if let Some(f32_val) = c.as_float().and_then(|v| v.as_f32()) {
                            let f = f32_val as f64;
                            let dst = self.mapper.reg(res);
                            emit_auto::Fconst(&mut self.code, dst, f.to_bits());
                            return Some(());
                        }
                    }
                    _ => {}
                }
            }
        }

        let arg_reg = self.mapper.reg(arg);
        let dst = self.mapper.reg(res);

        match opcode {
            IrOpcode::ExtendS => {
                emit::ExtendS(
                    &mut self.code,
                    dst,
                    arg_reg,
                    TypePair {
                        from: from_ty,
                        to: to_ty,
                    },
                );
            }
            IrOpcode::ExtendU => {
                emit::ExtendU(
                    &mut self.code,
                    dst,
                    arg_reg,
                    TypePair {
                        from: from_ty,
                        to: to_ty,
                    },
                );
            }
            IrOpcode::Wrap => {
                emit::Wrap(
                    &mut self.code,
                    dst,
                    arg_reg,
                    TypePair {
                        from: from_ty,
                        to: to_ty,
                    },
                );
            }
            IrOpcode::FloatToIntS => convert_op!(
                arg_reg,
                dst,
                &mut self.code,
                from_ty,
                to_ty,
                I32TruncF32S,
                I32TruncF64S,
                I64TruncF32S,
                I64TruncF64S
            ),
            IrOpcode::FloatToIntU => convert_op!(
                arg_reg,
                dst,
                &mut self.code,
                from_ty,
                to_ty,
                I32TruncF32U,
                I32TruncF64U,
                I64TruncF32U,
                I64TruncF64U
            ),
            IrOpcode::FloatToIntSatS => convert_op!(
                arg_reg,
                dst,
                &mut self.code,
                from_ty,
                to_ty,
                I32TruncSatF32S,
                I32TruncSatF64S,
                I64TruncSatF32S,
                I64TruncSatF64S
            ),
            IrOpcode::FloatToIntSatU => convert_op!(
                arg_reg,
                dst,
                &mut self.code,
                from_ty,
                to_ty,
                I32TruncSatF32U,
                I32TruncSatF64U,
                I64TruncSatF32U,
                I64TruncSatF64U
            ),
            IrOpcode::IntToFloatS => convert_int_to_float_op!(
                arg_reg,
                dst,
                &mut self.code,
                from_ty,
                to_ty,
                F32ConvertI32S,
                F32ConvertI64S,
                F64ConvertI32S,
                F64ConvertI64S
            ),
            IrOpcode::IntToFloatU => convert_int_to_float_op!(
                arg_reg,
                dst,
                &mut self.code,
                from_ty,
                to_ty,
                F32ConvertI32U,
                F32ConvertI64U,
                F64ConvertI32U,
                F64ConvertI64U
            ),
            IrOpcode::FloatDemote => emit::F32DemoteF64(&mut self.code, dst, arg_reg),
            IrOpcode::FloatPromote => emit::F64PromoteF32(&mut self.code, dst, arg_reg),
            IrOpcode::Reinterpret => {
                emit::RegMove(&mut self.code, dst, arg_reg);
            }
            IrOpcode::FAbs => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, F32Abs, F64Abs)
            }
            IrOpcode::FNeg => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, F32Neg, F64Neg)
            }
            IrOpcode::FSqrt => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, F32Sqrt, F64Sqrt)
            }
            IrOpcode::FCeil => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, F32Ceil, F64Ceil)
            }
            IrOpcode::FFloor => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, F32Floor, F64Floor)
            }
            IrOpcode::FTrunc => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, F32Trunc, F64Trunc)
            }
            IrOpcode::FNearest => {
                unary_dispatch_op!(
                    arg_reg,
                    dst,
                    from_ty,
                    &mut self.code,
                    F32Nearest,
                    F64Nearest
                )
            }
            IrOpcode::IClz => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, I32Clz, I64Clz, int)
            }
            IrOpcode::ICtz => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, I32Ctz, I64Ctz, int)
            }
            IrOpcode::IPopcnt => {
                unary_dispatch_op!(
                    arg_reg,
                    dst,
                    from_ty,
                    &mut self.code,
                    I32Popcnt,
                    I64Popcnt,
                    int
                )
            }
            IrOpcode::IEqz => {
                unary_dispatch_op!(arg_reg, dst, from_ty, &mut self.code, I32Eqz, I64Eqz, int)
            }
            _ => return None,
        }
        Some(())
    }

    fn val_ty(&self, v: Value) -> Type {
        self.func.dfg().value_type(v)
    }

    fn emit_store(&mut self, ptr: Value, value: Value, offset: u32) -> Option<()> {
        let ptr_reg = self.mapper.reg(ptr);
        let val_reg = self.mapper.reg(value);
        let ty = self.val_ty(value);

        match ty {
            Type::I8 => emit::I8Store(&mut self.code, val_reg, ptr_reg, offset),
            Type::I16 => emit::I16Store(&mut self.code, val_reg, ptr_reg, offset),
            Type::I32 => emit::I32Store(&mut self.code, val_reg, ptr_reg, offset),
            Type::I64 | Type::PTR => emit::I64Store(&mut self.code, val_reg, ptr_reg, offset),
            Type::F32 => emit::F32Store(&mut self.code, val_reg, ptr_reg, offset),
            Type::F64 => emit::F64Store(&mut self.code, val_reg, ptr_reg, offset),
            _ => return None,
        }
        Some(())
    }

    fn finish(mut self, module_id: ModuleId, func_id: FuncId) -> CompiledFunction {
        // Patch jump targets
        for (inst_idx, target_block) in self.jump_fixups {
            let target_pc = self.block_to_pc[target_block];
            let byte_offset = relative_byte_offset(inst_idx, target_pc);
            self.code[inst_idx + 1] = CodeWord::from_payload(byte_offset as u64);
        }

        // Patch direct conditional branch targets.
        for (inst_idx, then_block, else_block) in self.br_fixups {
            let then_offset: i32 = relative_byte_offset(inst_idx, self.block_to_pc[then_block])
                .try_into()
                .expect("conditional branch offset exceeds i32");
            let else_offset: i32 = relative_byte_offset(inst_idx, self.block_to_pc[else_block])
                .try_into()
                .expect("conditional branch offset exceeds i32");
            self.code[inst_idx + 1] = CodeWord::from_payload(
                u64::from(then_offset as u32) | (u64::from(else_offset as u32) << 32),
            );
        }

        // Patch data section targets
        for (data_idx, target_block, source_pc) in self.data_fixups {
            let target_pc = self.block_to_pc[target_block];
            self.data_section.jump_targets[data_idx].offset =
                relative_byte_offset(source_pc, target_pc)
                    .try_into()
                    .expect("data-section jump offset exceeds i32");
        }

        CompiledFunction {
            roots: self.roots,
            module_id,
            func_id,
            code: self.code,
            data_section: self.data_section,
            stack_size: self.stack.size,
            stack_align: self.stack.align,
            param_indices: self.param_indices,
            register_count: self.mapper.next_register as usize,
        }
    }
}

pub(crate) fn compile_function(
    module_id: ModuleId,
    func_id: FuncId,
    func: &FuncBody,
) -> crate::error::Result<CompiledFunction> {
    let stack = stack_layout(func).map_err(crate::Error::Message)?;
    // The register representation and opcode handlers currently support scalar
    // values only. Check before fusion/emission, including block parameters and
    // values moved or returned without going through a typed opcode dispatch.
    for value in func.dfg().values().keys() {
        let ty = func.dfg().value_type(value);
        // Explicit SSA numbers in text can leave unused slots in the value arena.
        if ty == Type::INVALID && func.dfg().use_empty(value) {
            continue;
        }
        if !ty.is_scalar() && !ty.is_callable() {
            return Err(crate::Error::UnsupportedValueType {
                module: module_id,
                func: func_id,
                value,
                ty,
            });
        }
    }
    let entry = func.entry_block();
    let rpo = func.cfg().compute_rpo(entry);

    let liveness = analyze_liveness(func);

    let mapper = ValueMapper::new(func, &liveness.intervals);
    let mut compiler = Compiler::new(func, mapper, &liveness, stack);

    compiler
        .apply_rpo(&rpo)
        .map_err(|inst| crate::Error::UnsupportedInstruction {
            module: module_id,
            func: func_id,
            inst,
            opcode: func.dfg().opcode(inst),
            types: func
                .dfg()
                .operands(inst)
                .iter()
                .chain(func.dfg().inst_results(inst))
                .map(|&v| func.dfg().value_type(v))
                .collect(),
        })?;
    Ok(compiler.finish(module_id, func_id))
}

impl<'a> Compiler<'a> {
    fn apply_rpo(&mut self, rpo: &[Block]) -> Result<(), Inst> {
        for &param in self.func.params() {
            self.param_indices.push(self.mapper.reg(param));
        }

        for (value, _, _) in self.func.used_stack_slots() {
            emit::StackAddr(
                &mut self.code,
                self.mapper.reg(value),
                self.stack.offsets[value],
            );
        }
        for &block in rpo {
            self.block_to_pc[block] = self.code.len() as u32;
            for inst in self.func.layout().block_insts(block) {
                self.compile_inst(inst).ok_or(inst)?;
            }
        }
        Ok(())
    }

    fn closure_site(
        &self,
        inst: Inst,
        function: FuncId,
        captures: &[Value],
        cleanup: Option<FuncId>,
    ) -> ControlSite {
        let value = self.func.dfg().first_result(inst).unwrap();
        ControlSite::Create {
            dst: self.mapper.reg(value),
            function,
            cleanup,
            ty: self.func.dfg().value_type(value),
            captures: captures.iter().map(|v| self.mapper.reg(*v)).collect(),
            references: captures
                .iter()
                .enumerate()
                .filter_map(|(i, v)| self.func.dfg().value_type(*v).is_callable().then_some(i))
                .collect(),
        }
    }

    fn lower_callable(&self, inst: Inst, idata: &InstView<'_>) -> Option<ControlSite> {
        let regs = |values: &[Value]| {
            values
                .iter()
                .map(|v| self.mapper.reg(*v))
                .collect::<Vec<_>>()
        };
        Some(match idata {
            InstView::ClosureNew {
                func_id,
                captures,
                cleanup,
                ..
            } => self.closure_site(inst, *func_id, captures, Some(*cleanup)),
            InstView::Closure {
                opcode: IrOpcode::ClosureLocal | IrOpcode::ClosureShared,
                func_id,
                captures,
                ..
            } => self.closure_site(inst, *func_id, captures, None),
            InstView::TailCall { func_id, args, .. } => ControlSite::TailCall {
                function: *func_id,
                args: regs(args),
            },
            InstView::CallValue {
                opcode: IrOpcode::TailCallValue,
                callee,
                args,
                ..
            } => ControlSite::TailCallValue {
                callee: self.mapper.reg(*callee),
                ty: self.func.dfg().value_type(*callee),
                args: regs(args),
            },
            InstView::CallValue {
                opcode: IrOpcode::CallValue,
                callee,
                args,
                ..
            } => ControlSite::Call {
                callee: self.mapper.reg(*callee),
                ty: self.func.dfg().value_type(*callee),
                args: regs(args),
                results: regs(self.func.dfg().inst_results(inst)),
            },
            InstView::Unary {
                opcode: IrOpcode::ClosureDrop,
                arg,
                ..
            } => ControlSite::Drop {
                callee: self.mapper.reg(*arg),
            },
            _ => return None,
        })
    }

    /// Direct stack bytecode bypasses the generic memory handler.
    fn stack_offset(&self, inst: Inst) -> Option<u32> {
        let access = self.func.access(inst)?;
        if access.flags.is_volatile() {
            return None;
        }
        let range = access.range(&crate::DATA_LAYOUT)?;
        let (size, _) = self.func.dfg().stack_slot_layout(range.base)?;
        let offset = u32::try_from(range.offset).ok()?;
        if offset.checked_add(range.bytes)? > size {
            return None;
        }
        // The entire frame fits in u32 and the access fits in its slot.
        Some(self.stack.offsets[range.base] + offset)
    }

    fn compile_inst(&mut self, inst: Inst) -> Option<()> {
        let dfg = self.func.dfg();
        // Fuse per use, not per literal: a constant used by a call may still
        // be an immediate in arithmetic. Scratch slots live for this op only.
        self.fused = dfg
            .operands(inst)
            .iter()
            .rev()
            .copied()
            .find(|&v| can_fuse_operand(self.func, inst, v));
        let mut loaded = SmallVec::<[Value; 4]>::new();
        for &value in dfg.operands(inst) {
            if self.fused == Some(value) || loaded.contains(&value) {
                continue;
            }
            let Some(c) = dfg.as_scalar_const(value) else {
                continue;
            };
            let index = loaded.len();
            if index == self.literal_regs.len() {
                let reg = Reg(self.mapper.next_register);
                self.mapper.next_register = self
                    .mapper
                    .next_register
                    .checked_add(1)
                    .expect("interpreter register space exhausted");
                self.literal_regs.push(reg);
            }
            let reg = self.literal_regs[index];
            self.mapper.map[value] = reg;
            if let Some(value) = c.as_bool() {
                emit::Bconst(&mut self.code, reg, value);
            } else if c.as_float().is_some() {
                emit_auto::Fconst(&mut self.code, reg, c.to_bits());
            } else {
                emit_auto::Iconst(&mut self.code, reg, c.to_bits());
            }
            loaded.push(value);
        }
        let idata = &self.func.dfg().inst(inst);
        let site = self.lower_callable(inst, idata);

        // Callable runtime operations and ordinary calls keep the same live roots.
        if !self.callable_values.is_empty() && (site.is_some() || idata.opcode().has_signature()) {
            let pc = self.liveness.inst_pcs[inst];
            let roots = self
                .callable_values
                .iter()
                .filter(|v| {
                    self.liveness.intervals[**v]
                        .ranges
                        .iter()
                        .any(|r| r.start <= pc && pc < r.end)
                })
                .map(|v| self.mapper.reg(*v))
                .collect();
            self.roots.insert(self.code.len(), roots);
        }
        if let Some(site) = site {
            let site_id = self.data_section.controls.len() as u32;
            self.data_section.controls.push(site);
            emit::Control(&mut self.code, site_id);
            return Some(());
        }

        match idata {
            InstView::Binary { opcode, args, .. } => self.emit_binary(inst, *opcode, args)?,
            InstView::IntCompare { kind, args, .. } => self.emit_icmp(inst, *kind, args)?,
            InstView::FloatCompare { kind, args, .. } => self.emit_fcmp(inst, *kind, args)?,
            InstView::Load { ptr, offset, .. } => {
                if let Some(frame_offset) = self.stack_offset(inst) {
                    let result = self.func.dfg().first_result(inst).unwrap();
                    let dst = self.mapper.reg(result);
                    emit::StackLoad(
                        &mut self.code,
                        dst,
                        self.func.dfg().value_type(result),
                        frame_offset,
                    );
                } else {
                    self.emit_load(inst, *ptr, *offset)?;
                }
            }
            InstView::Store {
                ptr, value, offset, ..
            } => {
                if let Some(frame_offset) = self.stack_offset(inst) {
                    let src = self.mapper.reg(*value);
                    emit::StackStore(
                        &mut self.code,
                        src,
                        self.func.dfg().value_type(*value),
                        frame_offset,
                    );
                } else {
                    self.emit_store(*ptr, *value, *offset)?;
                }
            }
            InstView::Jump { dest } => self.emit_jump(*dest),
            InstView::Br {
                condition,
                then_dest,
                else_dest,
            } => {
                self.emit_br(*condition, *then_dest, *else_dest);
            }
            InstView::BrTable { index, table } => self.emit_br_table(*index, *table),
            InstView::Return { values } => self.emit_return(*values),
            InstView::Unary { opcode, arg, .. } => self.emit_unary(inst, *opcode, *arg)?,
            InstView::IntToPtr { arg } | InstView::PtrToInt { arg, .. } => {
                let arg_reg = self.mapper.reg(*arg);
                let res = self.func.dfg().first_result(inst).unwrap();
                let dst = self.mapper.reg(res);
                emit::RegMove(&mut self.code, dst, arg_reg);
            }
            InstView::Call { func_id, args, .. } => self.emit_call(inst, *func_id, *args),
            InstView::CallIndirect {
                ptr, args, sig_id, ..
            } => self.emit_call_indirect(inst, *ptr, *args, *sig_id),
            InstView::CallIntrinsic {
                intrinsic, args, ..
            } => self.emit_call_intrinsic(inst, *intrinsic, *args),
            InstView::PtrIndex { ptr, index, imm_id } => {
                let ptr_reg = self.mapper.reg(*ptr);
                let index_reg = self.mapper.reg(*index);
                let res = self.func.dfg().first_result(inst).unwrap();
                let dst = self.mapper.reg(res);
                let imm = imm_id;
                emit::PtrIndex(
                    &mut self.code,
                    dst,
                    ptr_reg,
                    index_reg,
                    imm.scale as u32,
                    imm.offset as u32,
                );
            }
            InstView::PtrOffset { ptr, offset } => {
                let ptr_reg = self.mapper.reg(*ptr);
                let res = self.func.dfg().first_result(inst).unwrap();
                let dst = self.mapper.reg(res);
                if let Some(delta) = dfg.as_scalar_const(*offset) {
                    emit_auto::I64AddImm(&mut self.code, dst, ptr_reg, delta.to_bits());
                } else {
                    let mut delta = self.mapper.reg(*offset);
                    if dfg.value_type(*offset) == Type::I32 {
                        let wide = self.mapper.move_temp();
                        emit::ExtendU(
                            &mut self.code,
                            wide,
                            delta,
                            TypePair {
                                from: Type::I32,
                                to: Type::I64,
                            },
                        );
                        delta = wide;
                    }
                    emit::I64Add(&mut self.code, dst, ptr_reg, delta);
                }
            }
            InstView::Unreachable => {
                emit::Unreachable(&mut self.code);
            }
            InstView::Ternary { opcode, args, .. } if *opcode == IrOpcode::Select => {
                let cond_reg = self.mapper.reg(args[0]);
                let then_reg = self.mapper.reg(args[1]);
                let else_reg = self.mapper.reg(args[2]);
                let res = self.func.dfg().first_result(inst).unwrap();
                let dst = self.mapper.reg(res);
                emit::Select(&mut self.code, dst, cond_reg, then_reg, else_reg);
            }
            InstView::Nop | InstView::Lifetime { .. } => {}
            _ => return None,
        }
        Some(())
    }
}

/// Calculate register moves needed for block argument passing without emitting instructions.
/// Returns a vector of (dst_reg, src_reg) pairs representing the moves in order.
/// Note: This function uses a simple ordering strategy; the interpreter will execute
/// the moves in the order they are stored.
fn calculate_moves(
    func: &FuncBody,
    call: veloc_mir::Successor<'_>,
    mapper: &mut ValueMapper,
) -> Vec<(Reg, Reg)> {
    fn find_non_conflicting_move_index(pending: &[(Reg, Reg)]) -> Option<usize> {
        // Find a move whose destination is not used as a source by any other move.
        for (i, &(dst, _)) in pending.iter().enumerate() {
            let dst_used_as_source = pending
                .iter()
                .enumerate()
                .any(|(j, &(_, src))| i != j && dst == src);
            if !dst_used_as_source {
                return Some(i);
            }
        }
        None
    }

    let target_block = call.block;
    let args = call.args;
    let params = func.dfg().block_params(target_block);

    // 1. Collect all move requests with pre-allocated capacity
    let mut pending: Vec<(Reg, Reg)> = Vec::with_capacity(params.len());
    for (&p, &a) in params.iter().zip(args.iter()) {
        let src = mapper.reg(a);
        let dst = mapper.reg(p);
        if dst != src {
            pending.push((dst, src));
        }
    }

    // 2. Resolve parallel moves into an ordered sequence
    let mut result: Vec<(Reg, Reg)> = Vec::with_capacity(pending.len() + 1); // +1 for potential temp move

    while !pending.is_empty() {
        if let Some(i) = find_non_conflicting_move_index(&pending) {
            // Use swap_remove for O(1) removal instead of O(n)
            let (d, s) = pending.swap_remove(i);
            result.push((d, s));
            continue;
        }

        // 3. Cycle detected. We need to break it by using a temporary register.
        // Pick the first move (d, s) and save s to a temp register.
        let (d, s) = pending.swap_remove(0);

        // A dedicated register cannot overlap any value that is live on this edge.
        let temp = mapper.move_temp();

        result.push((temp, s));

        // Replace (d, s) with (d, temp). Since temp is fresh, (d, temp)
        // will eventually be considered safe to move into d.
        pending.push((d, temp));
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use veloc_mir::{CallConv, Linkage, ModuleBuilder};

    #[test]
    fn rejects_vector_parameters_even_when_only_returned() {
        let mut module = ModuleBuilder::new();
        let sig = module.make_signature(
            vec![veloc_mir::Type::I32X4],
            vec![veloc_mir::Type::I32X4],
            CallConv::Platform,
        );
        let func = module.declare_function(
            "vector_identity".into(),
            sig,
            Linkage::Local,
            Default::default(),
        );
        {
            let mut builder = module.define(func);
            let param = builder.func().params()[0];
            builder.ins().ret(&[param]);
        }
        module.validate().unwrap();
        let module = module.build();
        let result = compile_function(
            ModuleId::from_u32(0),
            func,
            module.function(func).body.unwrap(),
        );
        assert!(matches!(
            result,
            Err(crate::Error::UnsupportedValueType { .. })
        ));
    }

    #[test]
    fn block_parameters_reuse_registers() {
        const BLOCKS: usize = 64;

        let mut module = ModuleBuilder::new();
        let sig = module.make_signature(Vec::new(), vec![Type::I32], CallConv::Platform);
        let func = module.declare_function(
            "block_params".into(),
            sig,
            Linkage::Local,
            Default::default(),
        );

        {
            let mut builder = module.define(func);

            let blocks: Vec<_> = (0..BLOCKS)
                .map(|_| {
                    let block = builder.create_block();
                    builder.add_block_param(block, Type::I32);
                    block
                })
                .collect();

            let initial = builder.ins().i32const((0) as i32);
            builder.ins().jump(blocks[0], &[initial]);

            for (index, &block) in blocks.iter().enumerate() {
                builder.seal_block(block);
                builder.switch_to_block(block);
                let param = builder.func().dfg().block_params(block)[0];

                if let Some(&next_block) = blocks.get(index + 1) {
                    let one = builder.ins().i32const((1) as i32);
                    let next = builder.ins().iadd(param, one);
                    builder.ins().jump(next_block, &[next]);
                } else {
                    builder.ins().ret(&[param]);
                }
            }
        }

        module.validate().unwrap();
        let module = module.build();
        let compiled = compile_function(
            ModuleId::from_u32(0),
            func,
            module.function(func).body.unwrap(),
        )
        .unwrap();

        assert!(
            compiled.register_count <= 3,
            "linear block parameters used {} registers",
            compiled.register_count
        );
    }
}
