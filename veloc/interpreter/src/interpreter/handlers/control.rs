use super::super::*;
use super::intrinsic::execute_intrinsic;

define_control_handlers! {
    interpreter, program, frame, ip, next_ip, values_ptr;
    // === Control Flow ===
    Jump { offset } => {
        next_ip = ip.byte_offset(offset as isize);
    }
    JumpWithMoves { data_offset } => {
        let target = &frame.func.data_section.jump_targets[data_offset as usize];
        Interpreter::execute_moves(frame, values_ptr, target);
        next_ip = ip.byte_offset(target.offset as isize);
    }
    Br {
        cond,
        then_offset,
        else_offset,
    } => {
        let offset = if get!(cond).unwrap_bool() {
            then_offset
        } else {
            else_offset
        };
        next_ip = ip.byte_offset(offset as isize);
    }
    BrWithMoves {
        cond,
        then_idx,
        else_idx,
    } => {
        let c = get!(cond).unwrap_bool();
        let target_idx = if c { then_idx } else { else_idx };
        let target = &frame.func.data_section.jump_targets[target_idx as usize];
        Interpreter::execute_moves(frame, values_ptr, target);
        next_ip = ip.byte_offset(target.offset as isize);
    }
    BrTable {
        idx_reg,
        data_offset,
        num_targets,
    } => {
        let idx = get!(idx_reg).unwrap_i32();
        let num = num_targets as usize;
        let target_idx = if idx >= 0 && (idx as usize) < num {
            idx as usize
        } else {
            num - 1
        };
        let target =
            &frame.func.data_section.jump_targets[data_offset as usize + target_idx];
        Interpreter::execute_moves(frame, values_ptr, target);
        next_ip = ip.byte_offset(target.offset as isize);
    }
    Return {
        data_offset,
        num_vals,
    } => {
        interpreter.args_buffer.clear();
        for i in 0..num_vals as usize {
            interpreter.args_buffer.push(get!(frame.func.data_section.return_reg(data_offset as usize, i)));
        }
        match interpreter.return_frame(frame) {
            Some(pc) => {
                next_ip = frame.func.code.as_ptr().add(pc);
                values_ptr = interpreter.value_stack.as_mut_ptr().add(frame.base);
            }
            None => return DispatchExit::Returned,
        }
    }
    FuncAddr { dst, func_id } => {
        let func = veloc_mir::FuncId::from_u32(func_id);
        let Some(reference) = program.func_ref(frame.module, func) else {
            return DispatchExit::InvalidFunction(frame.module, func);
        };
        set!(dst, InterpreterValue(reference.address() as u64));
    }
    TailCall { num_args, func_id, data_offset } => {
        interpreter.args_buffer.clear();
        for i in 0..num_args as usize {
            let reg = frame.func.data_section.call_arg_reg(data_offset as usize, 0, i);
            interpreter.args_buffer.push(get!(reg));
        }
        let func = veloc_mir::FuncId::from_u32(func_id);
        match interpreter.tail_transfer(program, func, frame) {
            Ok(Some(pc)) => {
                next_ip = frame.func.code.as_ptr().add(pc);
                values_ptr = interpreter.value_stack.as_mut_ptr().add(frame.base);
            }
            Ok(None) => return DispatchExit::Returned,
            Err(exit) => return exit,
        }
    }
    Call {
        num_rets,
        num_args,
        func_id,
        data_offset,
    } => {
        let dst_start = interpreter.read_call_data(
            &frame.func.data_section,
            values_ptr,
            data_offset as usize,
            num_rets,
            num_args,
        );
        let func = veloc_mir::FuncId::from_u32(func_id);
        let return_pc = next_ip.offset_from(frame.func.code.as_ptr()) as usize;

        match program.call_target(frame.module, func) {
            CallTarget::Bytecode(target_module, target_func) => {
                if let Err(exit) = interpreter.do_call(
                    program,
                    target_module,
                    target_func,
                    dst_start,
                    num_rets as usize,
                    return_pc,
                    frame,
                ) {
                    return exit;
                }
                next_ip = frame.func.code.as_ptr();
                values_ptr = interpreter.value_stack.as_mut_ptr().add(frame.base);
            }
            CallTarget::Host(host) => {
                if program
                    .call_host(
                        host,
                        &mut interpreter.args_buffer,
                        num_args as usize,
                        num_rets as usize,
                    )
                    .is_err()
                {
                    return DispatchExit::InvalidHostCall;
                }
                values_ptr = interpreter.value_stack.as_mut_ptr().add(frame.base);
                for i in 0..num_rets as usize {
                    let dst = interpreter.dst_regs_buffer[dst_start + i];
                    if dst != Reg::NULL {
                        *reg!(dst) = interpreter.args_buffer[i];
                    }
                }
                interpreter.dst_regs_buffer.truncate(dst_start);
            }
        }
    }
    CallIndirect {
        ptr,
        num_rets,
        num_args,
        data_offset,
        sig_id,
    } => {
        let dst_start = interpreter.read_call_data(
            &frame.func.data_section,
            values_ptr,
            data_offset as usize,
            num_rets,
            num_args,
        );
        let address = get!(ptr).0 as usize;
        let return_pc = next_ip.offset_from(frame.func.code.as_ptr()) as usize;

        let target = program.resolve_ref(address);
        if target.is_some_and(|target| !program.matches_signature(frame.module,veloc_mir::SigId(sig_id),target)) {
            return DispatchExit::InvalidCallSignature;
        }
        match target {
            Some(CallTarget::Bytecode(target_module, target_func)) => {
                if let Err(exit) = interpreter.do_call(
                    program,
                    target_module,
                    target_func,
                    dst_start,
                    num_rets as usize,
                    return_pc,
                    frame,
                ) {
                    return exit;
                }
                next_ip = frame.func.code.as_ptr();
                values_ptr = interpreter.value_stack.as_mut_ptr().add(frame.base);
            }
            Some(CallTarget::Host(host)) => {
                if program
                    .call_host(
                        host,
                        &mut interpreter.args_buffer,
                        num_args as usize,
                        num_rets as usize,
                    )
                    .is_err()
                {
                    return DispatchExit::InvalidHostCall;
                }
                values_ptr = interpreter.value_stack.as_mut_ptr().add(frame.base);
                for i in 0..num_rets as usize {
                    let dst = interpreter.dst_regs_buffer[dst_start + i];
                    if dst != Reg::NULL {
                        *reg!(dst) = interpreter.args_buffer[i];
                    }
                }
                interpreter.dst_regs_buffer.truncate(dst_start);
            }
            None => {
                return DispatchExit::InvalidFunctionReference;
            }
        }
    }
    PtrIndex {
        dst,
        ptr,
        index,
        scale,
        offset,
    } => {
        let p = get!(ptr).unwrap_i64();
        let idx = get!(index).unwrap_i64();
        let s = scale as i64;
        let o = offset as i32 as i64;
        set!(
            dst,
            InterpreterValue::i64(p.wrapping_add(idx.wrapping_mul(s)).wrapping_add(o))
        );
    }
    Select {
        dst,
        cond,
        then_reg,
        else_reg,
    } => {
        set!(
            dst,
            if get!(cond).unwrap_bool() {
                get!(then_reg)
            } else {
                get!(else_reg)
            }
        );
    }
    RegMove { dst, src } => { set!(dst, get!(src)); }
    CallIntrinsic {
        intrinsic,
        num_rets,
        num_args,
        data_offset,
    } => {
        let dst_start = interpreter.read_call_data(
            &frame.func.data_section,
            values_ptr,
            data_offset as usize,
            num_rets,
            num_args,
        );
        let res = execute_intrinsic(intrinsic, &interpreter.args_buffer);
        values_ptr = interpreter.value_stack.as_mut_ptr().add(frame.base);
        if num_rets > 0 {
            let dst = interpreter.dst_regs_buffer[dst_start];
            if dst != Reg::NULL {
                *reg!(dst) = res;
            }
        }
        interpreter.dst_regs_buffer.truncate(dst_start);
    }
    Unreachable {} => {
        return DispatchExit::Unreachable;
    }
}
