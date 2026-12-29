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
                .is_non_negative_at(arg, inst)
                .then_some(Edit::ZeroExtend);
        }
        InstView::Binary { opcode, args, .. } => (opcode, *args),
        _ => return None,
    };
    match opcode {
        IShrS if query.is_non_negative_at(lhs, inst) => Some(Edit::Binary(IShrU, None)),
        IDivS | IRemS
            if query.is_non_negative_at(lhs, inst)
                && query.is_non_negative_at(rhs, inst)
                && query.is_non_zero_at(rhs, inst) =>
        {
            let divide = opcode == IDivS;
            if let Some(c) = query.fact_at(rhs, inst).constant()
                && c.to_bits().is_power_of_two()
            {
                let d = c.to_bits();
                return Some(if divide {
                    Edit::Binary(IShrU, Some(d.trailing_zeros().into()))
                } else {
                    Edit::Binary(IAnd, Some(d - 1))
                });
            }
            Some(Edit::Binary(if divide { IDivU } else { IRemU }, None))
        }
        IAddWithOverflow | ISubWithOverflow | IMulWithOverflow => {
            // MIR overflow flags are signed. All products of two signed
            // 64-bit endpoints fit in i128, including MIN * MIN.
            let a = query.range_at(lhs, inst)?;
            let b = query.range_at(rhs, inst)?;
            let (al, ah) = a.signed_bounds();
            let (bl, bh) = b.signed_bounds();
            let max = (a.mask() >> 1) as i128;
            let fits = |v| (-max - 1..=max).contains(&v);
            let op = match opcode {
                IAddWithOverflow if fits(al + bl) && fits(ah + bh) => IAdd,
                ISubWithOverflow if fits(al - bh) && fits(ah - bl) => ISub,
                IMulWithOverflow if [al * bl, al * bh, ah * bl, ah * bh].into_iter().all(fits) => {
                    IMul
                }
                _ => return None,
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
