//! MIR validation: module types, instruction contracts and SSA.
use crate::host::VerifyContext;
use crate::inst::Inst;
use crate::{Block, FunctionRef, InstView, Module, Opcode, Result, Successor, Type, Value};
use alloc::string::String;
use core::fmt;
use smallvec::SmallVec;

mod control;
mod types;

include!(concat!(env!("OUT_DIR"), "/validation.rs"));

#[derive(Debug, Clone)]
pub enum ValidationError {
    EmptyBlock(Block),
    NoTerminator(Block),
    Other(String),
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBlock(block) => write!(f, "Block {:?} is empty", block),
            Self::NoTerminator(block) => {
                write!(f, "Block {:?} does not end with a terminator", block)
            }
            Self::Other(message) => f.write_str(message),
        }
    }
}

impl Module {
    pub fn validate(&self) -> Result<()> {
        types::validate(self)?;
        for (_, function) in self.functions() {
            function.validate_body(self).map_err(|error| {
                crate::Error::Message(alloc::format!(
                    "In function {}: {}",
                    function.decl.name,
                    error
                ))
            })?;
        }
        Ok(())
    }
}

impl FunctionRef<'_> {
    pub fn validate(&self, module: &Module) -> Result<()> {
        types::validate(module)?;
        self.validate_body(module)
    }

    fn validate_body(&self, module: &Module) -> Result<()> {
        let Some(signature) = module.signatures().get(self.decl.signature) else {
            return fail("unknown function signature".into());
        };
        let Some(body) = self.body else {
            return Ok(());
        };
        let structure = control::Structure::check(body, signature.params())?;
        let context = VerifyContext::new(module, self);
        for block in body.layout().block_order() {
            for inst in body.layout().block_insts(block) {
                self.validate_inst(module, inst, &context)?;
            }
        }
        structure.check_ssa(body)
    }

    fn validate_inst(
        &self,
        module: &Module,
        inst: Inst,
        context: &VerifyContext<'_>,
    ) -> Result<()> {
        let body = self.body.expect("defined function");
        let data = &body.dfg().inst(inst);
        let opcode = data.opcode();

        if !data.matches_format(opcode.format()) {
            return fail(alloc::format!(
                "{} at {:?} is stored in an incompatible instruction format",
                opcode.mnemonic(),
                inst
            ));
        }

        let mut operands = SmallVec::<[Type; 4]>::new();
        data.visit_type_operands(|value| {
            operands.push(body.dfg().value_type(value));
        });
        let results = body
            .dfg()
            .inst_results(inst)
            .iter()
            .map(|&value| body.dfg().value_type(value))
            .collect::<SmallVec<[Type; 2]>>();
        opcode
            .validate_types(&operands, &results)
            .map_err(|error| {
                crate::Error::from(ValidationError::Other(alloc::format!(
                    "{} type scheme violation at {:?}: {:?}",
                    opcode.mnemonic(),
                    inst,
                    error
                )))
            })?;

        self.validate_constraints(
            &body.dfg(),
            module,
            inst,
            data,
            &operands,
            &results,
            context,
        )?;

        if let InstView::Lifetime { slot, .. } = data
            && body.dfg().stack_slot_layout(*slot).is_none()
        {
            return Err(self.constraint_error(inst, "lifetime marker requires a stack slot"));
        }

        data.successors()
            .try_for_each(|call| self.validate_successor(call, opcode.mnemonic()))
    }

    #[cold]
    fn constraint_error(&self, inst: Inst, message: &str) -> crate::Error {
        let body = self.body.expect("defined function");
        ValidationError::Other(alloc::format!(
            "{} constraint at {:?}: {}",
            body.dfg().opcode(inst).mnemonic(),
            inst,
            message
        ))
        .into()
    }

    fn validate_values(
        &self,
        name: &str,
        role: &str,
        values: &[Value],
        expected: impl ExactSizeIterator<Item = Type>,
        variadic: bool,
    ) -> Result<()> {
        let body = self.body.expect("defined function");
        if values.len() < expected.len() || (!variadic && values.len() != expected.len()) {
            return fail(alloc::format!(
                "{} {} count mismatch: expected {}, got {}",
                name,
                role,
                expected.len(),
                values.len()
            ));
        }
        for (index, (&value, expected)) in values.iter().zip(expected).enumerate() {
            let got = body.dfg().value_type(value);
            if got != expected {
                return fail(alloc::format!(
                    "{} {} {} type mismatch: expected {}, got {}",
                    name,
                    role,
                    index,
                    expected,
                    got
                ));
            }
        }
        Ok(())
    }

    fn validate_successor(&self, call: Successor<'_>, kind: &str) -> Result<()> {
        let body = self.body.expect("defined function");
        let params = &body.dfg().blocks[call.block].params;
        self.validate_values(
            kind,
            "value",
            call.args,
            params.iter().map(|&value| body.dfg().value_type(value)),
            false,
        )
    }
}

fn fail<T>(message: String) -> Result<T> {
    Err(ValidationError::Other(message).into())
}

#[cfg(test)]
mod tests {
    use crate::builder::ModuleBuilder;
    use crate::{CallConv, Linkage, Type};

    #[test]
    fn many_arguments_and_results_preserve_validation_and_diagnostics() {
        let types = [
            Type::I8,
            Type::I16,
            Type::I32,
            Type::I64,
            Type::F32,
            Type::F64,
            Type::BOOL,
        ];
        let mut module = ModuleBuilder::new();
        let sig = module.make_signature(types.to_vec(), types.to_vec(), CallConv::Platform);
        let callee = module.declare_function("callee".into(), sig, Linkage::Local, Default::default());
        {
            let mut builder = module.define(callee);
            let params = builder.func().params().to_vec();
            builder.ins().ret(&params);
        }
        let caller = module.declare_function("caller".into(), sig, Linkage::Local, Default::default());
        let (target, last_param) = {
            let mut builder = module.define(caller);
            let args = builder.func().params().to_vec();
            let call = builder.ins().call(callee, &args);
            let results = builder.func().dfg().inst_results(call).to_vec();
            let target = builder.create_block();
            let params = types
                .iter()
                .map(|&ty| builder.add_block_param(target, ty))
                .collect::<Vec<_>>();
            builder.ins().jump(target, &results);
            builder.switch_to_block(target);
            builder.seal_block(target);
            builder.ins().ret(&params);
            (target, *params.last().unwrap())
        };
        module.validate().unwrap();
        let mut module = module.build();

        // A mismatch beyond the inline capacity must not be skipped.
        module.bodies[caller]
            .as_deref_mut()
            .unwrap()
            .edit()
            .set_value_type(last_param, Type::I32);
        let error = module.validate().unwrap_err().to_string();
        assert!(error.contains("value 6 type mismatch"), "{error}");
        module.bodies[caller]
            .as_deref_mut()
            .unwrap()
            .edit()
            .set_value_type(last_param, Type::BOOL);
        module.validate().unwrap();

        let func = module.bodies[caller].as_deref_mut().unwrap();
        let entry = func.entry_block();
        let jump = func.layout().last_inst(entry).unwrap();
        let args = func.params()[..6].to_vec();
        let edge = crate::SuccessorData::new(target, &args);
        func.edit()
            .replace_inst(jump, |writer| writer.jump(edge.as_view()));
        let error = module.validate().unwrap_err().to_string();
        assert!(
            error.contains("value count mismatch: expected 7, got 6"),
            "{error}"
        );
    }

    #[test]
    fn branch_tables_require_a_default_destination() {
        let mut module = ModuleBuilder::new();
        let sig = module.make_signature(vec![], vec![], CallConv::Platform);
        let func = module.declare_function("empty-table".into(), sig, Linkage::Local, Default::default());
        {
            let mut builder = module.define(func);
            let exit = builder.create_block();
            let default = crate::SuccessorData::new(exit, &[]);
            let index = builder.ins().i32const(0);
            builder.ins().br_table(index, default, &[]);
            builder.switch_to_block(exit);
            builder.ins().ret(&[]);
        }
        module.validate().unwrap();
        let mut module = module.build();
        let func = module.bodies[func].as_deref_mut().unwrap();
        let inst = func.layout().last_inst(func.entry_block()).unwrap();
        let crate::InstView::BrTable { index, .. } = func.dfg().inst(inst) else {
            unreachable!()
        };
        func.edit()
            .replace_inst(inst, |writer: crate::InstWriter<'_>| {
                writer.br_table(index, [])
            });
        assert!(
            module
                .validate()
                .unwrap_err()
                .to_string()
                .contains("default destination")
        );
    }

    #[test]
    fn explicit_ssa_does_not_require_builder_sealing() {
        let mut module = ModuleBuilder::new();
        let signature = module.make_signature(vec![], vec![], CallConv::Platform);
        let function =
            module.declare_function("test".to_string(), signature, Linkage::Export, Default::default());
        let mut builder = module.define(function);

        builder.ins().ret(&[]);
        let block = builder.create_block();
        builder.switch_to_block(block);
        builder.ins().ret(&[]);

        drop(builder);
        module.validate().unwrap();
    }

    #[test]
    fn constant_validation_reports_invalid_size_without_panicking() {
        let mut module = ModuleBuilder::new();
        let sig = module.make_signature(vec![], vec![], CallConv::Platform);
        let id = module.declare_function("invalid-size".into(), sig, Linkage::Local, Default::default());
        {
            let mut builder = module.define(id);
            builder.ins().vconst(crate::VectorConst::dense(
                crate::Type::I32X4.as_vector().unwrap(),
                vec![0u8; 3],
            ));
            builder.ins().ret(&[]);
        }
        assert!(
            module
                .validate()
                .unwrap_err()
                .to_string()
                .contains("byte count")
        );
    }
}
