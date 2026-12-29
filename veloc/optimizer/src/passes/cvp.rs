//! Correlated value propagation. An operand can have a narrower domain at
//! its use than at its definition. Keep those proofs local to the use.
use crate::analysis::value::ValueQuery;
use crate::{AnalysisManager, FunctionPass, OptConfig, PassOutcome, Profile};
use veloc_mir::{FuncBody, Inst, InstView, Opcode, ScalarConst};

pub struct CvpPass;

impl FunctionPass for CvpPass {
    fn name(&self) -> &'static str {
        "CvpPass"
    }

    fn run(&self, am: &mut AnalysisManager<'_>, _: &OptConfig, metrics: &Profile) -> PassOutcome {
        let edits = collect(am.values());
        if edits.is_empty() {
            return PassOutcome::Unchanged;
        }
        metrics.count("cvp.rewrites", edits.len() as u64);
        let f = am.function_mut();
        for (inst, edit) in edits {
            edit.apply(f, inst);
        }
        PassOutcome::Changed
    }
}

enum Edit {
    ZeroExtend,
    Binary(Opcode, Option<u64>),
    NoOverflow(Opcode),
}

fn collect(mut query: ValueQuery<'_>) -> Vec<(Inst, Edit)> {
    let f = query.function();
    let mut edits = Vec::new();
    for block in f.layout().block_order() {
        if !query.is_executable(block) {
            continue;
        }
        for inst in f.layout().block_insts(block) {
            if let Some(edit) = simplify(&mut query, inst) {
                edits.push((inst, edit));
            }
        }
    }
    edits
}

fn simplify(query: &mut ValueQuery<'_>, inst: Inst) -> Option<Edit> {
    use Opcode::*;
    let dfg = query.function().dfg();
    let (opcode, [lhs, rhs]) = match dfg.inst(inst) {
        InstView::Unary {
            opcode: ExtendS,
            arg,
            ..
        } => {
            return query
                .at(arg, inst)
                .is_non_negative()
                .then_some(Edit::ZeroExtend);
        }
        InstView::Binary { opcode, args, .. } => (opcode, *args),
        _ => return None,
    };
    match opcode {
        IShrS if query.at(lhs, inst).is_non_negative() => Some(Edit::Binary(IShrU, None)),
        IDivS | IRemS if query.at(lhs, inst).is_non_negative() => {
            let divisor = query.at(rhs, inst);
            if !divisor.is_non_negative() || !divisor.is_non_zero() {
                return None;
            }
            let divide = opcode == IDivS;
            if let Some(d) = divisor.constant().map(|c| c.to_bits())
                && d.is_power_of_two()
            {
                return Some(if divide {
                    Edit::Binary(IShrU, Some(d.trailing_zeros().into()))
                } else {
                    Edit::Binary(IAnd, Some(d - 1))
                });
            }
            Some(Edit::Binary(if divide { IDivU } else { IRemU }, None))
        }
        IAddWithOverflow | ISubWithOverflow | IMulWithOverflow => {
            let a = query.at(lhs, inst).range()?;
            let b = query.at(rhs, inst).range()?;
            if a.signed_overflow(opcode, &b)? {
                return None;
            }
            let op = match opcode {
                IAddWithOverflow => IAdd,
                ISubWithOverflow => ISub,
                IMulWithOverflow => IMul,
                _ => unreachable!(),
            };
            Some(Edit::NoOverflow(op))
        }
        _ => None,
    }
}

impl Edit {
    fn apply(self, f: &mut FuncBody, inst: Inst) {
        // Fetch current arguments since a previous rewrite can replace either input.
        let args = f.dfg().operands(inst);
        let lhs = args[0];
        match self {
            Self::ZeroExtend => f
                .edit()
                .replace_inst(inst, |w| w.unary(Opcode::ExtendU, lhs)),
            Self::Binary(op, immediate) => {
                let rhs = match immediate {
                    Some(bits) => {
                        let ty = f.dfg().value_type(lhs);
                        f.edit()
                            .constant(ScalarConst::from_bits(ty, bits).unwrap().into())
                    }
                    None => args[1],
                };
                f.edit().replace_inst(inst, |w| w.binary(op, [lhs, rhs]));
            }
            Self::NoOverflow(op) => {
                let rhs = args[1];
                let ty = f.dfg().value_type(lhs);
                let plain = f
                    .edit()
                    .insert_before(inst, |w| w.binary(op, [lhs, rhs]), &[ty]);
                let result = f.dfg().first_result(plain).unwrap();
                let flag = f.edit().constant(ScalarConst::from(false).into());
                f.edit().replace_results(inst, &[result, flag]);
            }
        }
    }
}
