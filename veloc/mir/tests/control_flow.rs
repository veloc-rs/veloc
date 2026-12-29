//! Public editing and validation of the control-flow substrate. Text-only
//! structural and dominance diagnostics live in the file-test corpus.
use veloc_collections::graph::DominatorTree;
use veloc_mir::{Block, EdgeRef, ModuleParser, Value, ValueDef};

fn example() -> veloc_mir::Module {
    let module = ModuleParser::new()
        .parse(
            "local function choose(v0: bool, v1: i32, v2: i32) -> i32\n\
         block0():\n\
           br v0, block1(v1), block1(v2)\n\
         block1(v3: i32):\n\
           return v3\n\
         block2(v4: i32):\n\
           return v4\n",
        )
        .unwrap();
    module
}

#[test]
fn add_param_supplies_each_incoming_edge() {
    let mut module = example();
    let func = module.body_mut(veloc_mir::FuncId(0)).unwrap();
    let inst = func.layout().last_inst(Block(0)).unwrap();
    let block = Block(1);
    let param = func.edit().add_param(block, veloc_mir::Type::I32, |edge| {
        assert_eq!(edge.inst, inst);
        [Value(2), Value(1)][edge.index as usize]
    });
    assert_eq!(func.dfg().block_params(block), [Value(3), param]);
    assert!(
        func.incoming_edges(block)
            .map(|(_, edge)| edge.args)
            .eq([&[Value(1), Value(2)][..], &[Value(2), Value(1)][..]])
    );
    module.validate().unwrap();
}

#[test]
fn retaining_params_renumbers_definitions_and_parallel_edge_arguments() {
    let mut module = ModuleParser::new()
        .parse(
            "local function choose(v0: bool, v1: i32, v2: i32) -> i32\n\
             block0():\n\
               br v0, block1(v1, v1), block1(v2, v2)\n\
             block1(v3: i32, v4: i32):\n\
               return v3\n",
        )
        .unwrap();
    let func = module.body_mut(veloc_mir::FuncId(0)).unwrap();
    let block = Block(1);
    assert_eq!(func.cfg().succs(Block(0)), [block]);
    assert_eq!(func.successor_count(Block(0)), 2);
    assert_eq!(func.successor_count(block), 0);
    let last = func.edit().add_param(block, veloc_mir::Type::I32, |edge| {
        [Value(2), Value(1)][edge.index as usize]
    });
    let def = |index| ValueDef::BlockParam(block, index);
    assert_eq!(func.dfg().value_def(Value(4)), def(1));
    assert_eq!(func.dfg().value_def(last), def(2));

    func.edit().retain_block_params(block, &[true, false, true]);
    assert_eq!(func.dfg().block_params(block), [Value(3), last]);
    assert_eq!(func.dfg().value_def(Value(3)), def(0));
    assert_eq!(func.dfg().value_def(last), def(1));
    assert!(
        func.incoming_edges(block)
            .map(|(_, edge)| edge.args)
            .eq([&[Value(1), Value(2)][..], &[Value(2), Value(1)][..]])
    );
    module.validate().unwrap();
}

#[test]
fn editing_one_edge_preserves_other_occurrences_and_use_chains() {
    let mut module = example();
    module.validate().unwrap();
    let func = module.body_mut(veloc_mir::FuncId(0)).unwrap();
    let inst = func.layout().first_inst(Block(0)).unwrap();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            func.edit().redirect_edge(
                EdgeRef {
                    inst,
                    index: u32::MAX,
                },
                Block(2),
                &[],
            );
        }))
        .is_err()
    );
    func.edit()
        .redirect_edge(EdgeRef { inst, index: 1 }, Block(2), &[Value(1)]);
    let edges: Vec<_> = func
        .outgoing_edges(Block(0))
        .map(|(_, edge)| (edge.block, edge.args.to_vec()))
        .collect();
    assert_eq!(
        edges,
        [(Block(1), vec![Value(1)]), (Block(2), vec![Value(1)])]
    );
    assert_eq!(func.cfg().succs(Block(0)), [Block(1), Block(2)]);
    assert_eq!(func.cfg().preds(Block(1)), [Block(0)]);
    assert_eq!(func.cfg().preds(Block(2)), [Block(0)]);
    module.validate().unwrap();

    let func = module.body_mut(veloc_mir::FuncId(0)).unwrap();
    func.edit()
        .redirect_edge(EdgeRef { inst, index: 0 }, Block(2), &[Value(1)]);
    assert!(func.cfg().preds(Block(1)).is_empty());
    assert_eq!(func.cfg().preds(Block(2)), [Block(0)]);
    let dom = DominatorTree::compute(func.cfg(), Block(0));
    assert!(dom.dominates(Block(0), Block(2)));
    assert_eq!(dom.immediate_dominator(Block(2)), Some(Block(0)));
    assert!(!dom.is_reachable(Block(1)));
    module.validate().unwrap();
}

#[test]
fn validator_rejects_detached_targets_and_unknown_values_without_panicking() {
    let mut module = example();
    let func = module.body_mut(veloc_mir::FuncId(0)).unwrap();
    let inst = func.layout().first_inst(Block(1)).unwrap();
    func.edit().set_operand(inst, 0, Value(1000));
    assert!(
        module
            .validate()
            .unwrap_err()
            .to_string()
            .contains("no attached definition")
    );

    // A detached but allocated block is not a valid destination. Construction
    // accepts handles and leaves this structural contract to validation.
    let mut builder = veloc_mir::ModuleBuilder::new();
    let sig = builder.make_signature(vec![], vec![], veloc_mir::CallConv::Platform);
    let id = builder.declare_function(
        "bad".into(),
        sig,
        veloc_mir::Linkage::Local,
        Default::default(),
    );
    let mut f = builder.define(id);
    let detached = f.create_block();
    f.ins().jump(detached, &[]);
    drop(f);
    assert!(
        builder
            .validate()
            .unwrap_err()
            .to_string()
            .contains("not in function layout")
    );
}

#[test]
fn edge_argument_replacement_preserves_other_edges() {
    use veloc_mir::{FuncBody, Successor, SuccessorData};
    let mut func = FuncBody::default();
    let entry = func.entry_block();
    let block = func.edit().create_block();
    let inst = func.edit().append_inst(
        entry,
        |w| {
            w.br(
                Value(0),
                Successor {
                    block,
                    args: &[Value(1), Value(2)],
                },
                Successor {
                    block,
                    args: &[Value(3)],
                },
            )
        },
        &[],
    );
    let changed = func.edit().rewrite_edges(inst, |f, edge, old| {
        assert_eq!(
            f.dfg().operands(inst),
            [Value(0), Value(1), Value(2), Value(3)]
        );
        let args: &[Value] = if edge.index == 0 {
            &[]
        } else {
            &[Value(4), Value(5), Value(6)]
        };
        Some(SuccessorData::new(old.block, args))
    });
    assert_eq!(changed, 2);
    let dfg = func.dfg();
    let mut operands = Vec::new();
    dfg.inst(inst).visit_operands(|v| operands.push(v));
    assert_eq!(operands, [Value(0), Value(4), Value(5), Value(6)]);
    let lengths: Vec<_> = dfg.edges(inst).map(|(_, edge)| edge.args.len()).collect();
    assert_eq!(lengths, [0, 3]);
}

#[test]
fn fallible_visitors_preserve_order_and_stop_at_the_first_error() {
    use veloc_mir::Successor;
    // Parallel edges must remain separate, in both fixed and variadic storage.
    let edges = [
        Successor {
            block: Block(1),
            args: &[Value(1)],
        },
        Successor {
            block: Block(1),
            args: &[Value(2)],
        },
    ];
    let mut dfg = veloc_mir::dfg::DataFlowGraph::new();
    for inst in [
        dfg.writer().br(Value(0), edges[0], edges[1]),
        dfg.writer().br_table(Value(0), edges),
    ] {
        let view = dfg.inst(inst);
        let mut visited = Vec::new();
        let result = view.successors().try_for_each(|edge| {
            visited.push(edge.args[0]);
            Err("stop")
        });
        assert_eq!(result, Err("stop"));
        assert_eq!(visited, [Value(1)]);

        visited.clear();
        view.successors()
            .try_for_each(|edge| {
                visited.push(edge.args[0]);
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(visited, [Value(1), Value(2)]);

        visited.clear();
        let result = view.try_visit_operands(|value| {
            visited.push(value);
            if value == Value(1) {
                Err("stop")
            } else {
                Ok(())
            }
        });
        assert_eq!(result, Err("stop"));
        assert_eq!(visited, [Value(0), Value(1)]);
    }
}

#[test]
fn cloned_modules_keep_signature_ids_and_intern_independently() {
    use veloc_mir::{CallConv, Linkage, ModuleBuilder, Signature, Type};
    use veloc_types::Signatures;

    let mut left = ModuleBuilder::new();
    let signature = left.make_signature(vec![Type::I32], vec![Type::I32], CallConv::Platform);
    let id = left.declare_function(
        "identity".into(),
        signature,
        Linkage::Local,
        Default::default(),
    );
    {
        let mut f = left.define(id);
        let value = f.func().params()[0];
        f.ins().ret(&[value]);
    }
    let mut left = left.build();
    let right = left.clone();
    left.validate().unwrap();
    right.validate().unwrap();
    let added = left.intern_signature(Signature::new([Type::F64], [], CallConv::Platform));
    assert!(right.signatures().get(added).is_none());
    assert_eq!(left.signatures()[signature], right.signatures()[signature]);
    assert_eq!(left.signatures()[signature].params(), &[Type::I32]);

    let mut destination = Signatures::default();
    destination.intern(&[], &[], CallConv::Platform, false);
    let map = destination.import(left.signatures());
    let right_map = destination.import(right.signatures());
    assert_eq!(map[signature.0 as usize], right_map[signature.0 as usize]);
    assert_ne!(map[added.0 as usize], right_map[signature.0 as usize]);
}
