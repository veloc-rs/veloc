use veloc_mir::{Block, FuncId, Inst, ModuleParser, Value};
use veloc_optimizer::{
    AnalysisManager,
    analysis::value::{Fact, ValueQuery, unique_successor},
};

fn active_edges(query: &ValueQuery<'_>, term: Inst) -> Vec<u32> {
    query
        .function()
        .dfg()
        .edges(term)
        .filter(|(edge, _)| query.is_edge_executable(*edge))
        .map(|(edge, _)| edge.index)
        .collect()
}

#[test]
fn an_unreached_block_does_not_share_the_entry_edge_at_offset_zero() {
    let mut module = ModuleParser::new()
        .parse(
            "local function choose() -> i32
             block0():
               br bool(true), block2(), block1()
             block1():
               jump block2()
             block2():
               return i32(0)",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let query = am.values();
    let f = query.function();
    assert_eq!(active_edges(&query, f.terminator(Block(0))), [0]);
    assert!(!query.is_executable(Block(1)));
    assert!(active_edges(&query, f.terminator(Block(1))).is_empty());
    assert!(query.is_executable(Block(2)));
    assert_eq!(f.successor_count(Block(2)), 0);
}

#[test]
fn sparse_table_edges_across_words_and_cache_invalidation() {
    let table = vec!["block1()"; 130].join(", ");
    let mut module = ModuleParser::new()
        .parse(&format!(
            "local function dispatch(v0: i32) -> i32
             block0():
               v1: i32 = iand v0, i32(129)
               br-table v1, [{table}], block2()
             block1():
               return i32(1)
             block2():
               return i32(2)"
        ))
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let term = am.function().terminator(Block(0));
    {
        let query = am.values();
        assert_eq!(active_edges(&query, term), [0, 1, 128, 129]);
        assert!(!query.is_executable(Block(2)));
    }

    am.function_mut().edit().set_operand(term, 0, Value(0));
    let query = am.values();
    assert!(query.is_executable(Block(2)));
    assert!(
        query
            .function()
            .dfg()
            .edges(term)
            .all(|(edge, _)| query.is_edge_executable(edge))
    );
}

#[test]
fn edge_constraints_do_not_leak_between_siblings() {
    let mut module = ModuleParser::new()
        .parse(
            "local function guard(v0: i32) -> i32
             block0():
               v1: bool = icmp ltu v0, i32(100)
               br v1, block1(), block2()
             block1():
               return v0
             block2():
               return v0",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let mut query = am.values();
    let f = query.function();
    for (block, lo, hi) in [(1, 0, 99), (2, 100, u32::MAX as u64), (1, 0, 99)] {
        let fact = query.fact_at(Value(0), f.terminator(Block(block)));
        let range = fact.range(veloc_mir::Type::I32).unwrap();
        assert_eq!((range.unsigned_min(), range.unsigned_max()), (lo, hi));
    }
    assert!(
        query
            .fact(Value(0))
            .range(veloc_mir::Type::I32)
            .unwrap()
            .is_full()
    );
}

#[test]
fn narrowing_preserves_known_bits_on_block_arguments() {
    let mut module = ModuleParser::new()
        .parse(
            "local function guard(v0: i32) -> i32
             block0():
               v1: i32 = iand v0, i32(6)
               v2: bool = icmp ltu v1, i32(4)
               br v2, block1(v1), block2()
             block1(v3: i32):
               br-table v3, [block2(), block2(), block2(), block2()], block2()
             block2():
               return i32(0)",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let term = am.function().terminator(Block(1));
    let query = am.values();
    assert_eq!(active_edges(&query, term), [0, 2]);
    let view = query.function().dfg().inst(term);
    // Both live cases target block2, but they are distinct occurrences.
    assert_eq!(unique_successor(view, |v| query.fact(v)), None);
}

#[test]
fn unique_successor_matches_executable_table_positions() {
    let mut module = ModuleParser::new()
        .parse(
            "local function dispatch(v0: bool) -> i32
             block0():
               v1: i32 = select v0, i32(2), i32(7)
               br-table v1, [block1(), block1()], block2()
             block1():
               return i32(1)
             block2():
               return i32(2)",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let term = am.function().terminator(Block(0));
    let query = am.values();
    let view = query.function().dfg().inst(term);
    assert_eq!(active_edges(&query, term), [2]);
    assert_eq!(unique_successor(view, |v| query.fact(v)), Some(2));
    assert_eq!(unique_successor(view, |_| Fact::Unknown), None);
    assert_eq!(unique_successor(view, |_| Fact::Varying), None);
    assert_eq!(
        unique_successor(view, |_| Fact::Constant(1u32.into())),
        Some(1)
    );
}

#[test]
fn value_queries_share_one_solve_until_mutation() {
    use veloc_profile::{Config, Mode, Profile};

    let mut module = ModuleParser::new()
        .parse(
            "local function fold() -> i32
             block0():
               v0: i32 = iadd i32(2), i32(3)
               return v0",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let profile = Profile::new(Config {
        mode: Mode::Summary,
        ..Config::default()
    });
    let evaluations = || {
        profile
            .report()
            .summaries()
            .flat_map(|summary| summary.metrics)
            .find(|(metric, _)| metric.name == "analysis.values.evaluations")
            .unwrap()
            .1
    };
    let mut am = AnalysisManager::new(body, &decls).with_profile(profile.clone());
    let add = am.function().layout().first_inst(Block(0)).unwrap();
    let result = am.function().dfg().first_result(add).unwrap();
    let two = am.function().dfg().operands(add)[0];
    let value =
        |am: &mut AnalysisManager<'_>| am.values().fact(result).constant().unwrap().to_bits();

    assert_eq!(value(&mut am), 5);
    let first = evaluations();
    assert!(first > 0);
    assert_eq!(value(&mut am), 5);
    assert_eq!(evaluations(), first);
    am.function_mut().edit().set_operand(add, 1, two);
    assert_eq!(value(&mut am), 4);
    assert!(evaluations() > first);
}

#[test]
fn loop_revisits_both_results_without_waking_dead_users() {
    let mut module = ModuleParser::new()
        .parse(
            "local function feedback() -> i8
             block0():
               seed: i8 = iadd i8(126), i8(1)
               br bool(true), block1(seed), block3()
             block1(x: i8):
               (sum: i8, overflow: bool) = iadd-with-overflow x, i8(1)
               br overflow, block1(sum), block2(sum)
             block2(result: i8):
               return result
             block3():
               dead: i8 = ineg seed
               jump block2(dead)",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let query = am.values();
    let f = query.function();
    let add = f.layout().first_inst(Block(1)).unwrap();
    // The first iteration overflows. The backedge then changes both results.
    assert_eq!(active_edges(&query, f.terminator(Block(1))), [0, 1]);
    for &result in f.dfg().inst_results(add) {
        assert!(matches!(query.fact(result), Fact::Varying));
    }
    let dead = f.layout().first_inst(Block(3)).unwrap();
    assert!(!query.is_executable(Block(3)));
    assert!(matches!(
        query.fact(f.dfg().first_result(dead).unwrap()),
        Fact::Unknown
    ));
}

#[test]
fn self_loop_wakes_its_terminator_when_only_known_bits_change() {
    let mut module = ModuleParser::new()
        .parse(
            "local function dispatch() -> i32
             block0():
               jump block1(i32(0))
             block1(index: i32):
               br-table index, [block1(i32(2)), block2(), block1(i32(1))], block3()
             block2():
               return i32(1)
             block3():
               return i32(0)",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let term = am.function().terminator(Block(1));
    let query = am.values();
    // 0 and 2 establish the full interval but exclude odd values. Adding 1
    // must requeue the same terminator even though neither bound changes.
    assert_eq!(active_edges(&query, term), [0, 1, 2]);
    assert!(!query.is_executable(Block(3)));
}

#[test]
fn scalar_known_bits_do_not_eliminate_vector_truncation() {
    use veloc_optimizer::{OptConfig, PassManager, passes::bits::BitsPass};

    let mut module = ModuleParser::new()
        .parse(
            "local function truncate(x: i32<4>) -> i32<4>
block0():
  narrow: i16<4> = wrap x
  wide: i32<4> = extendu narrow
  return wide",
        )
        .unwrap();
    module.validate().unwrap();
    let mut pm = PassManager::new(OptConfig::new(veloc_interpreter::DATA_LAYOUT));
    pm.add_function_pass(BitsPass);
    assert!(!pm.run_on_module(&mut module), "{module}");
    module.validate().unwrap();
}

#[test]
fn checked_arithmetic_infers_wrapped_values_and_flags_independently() {
    let mut module = ModuleParser::new()
        .parse(
            "local function checked(x: i8) -> (i8, bool, i8, bool, i8, bool)
             block0():
               a: i8 = iand x, i8(7)
               (sum: i8, safe_flag: bool) = iadd-with-overflow a, i8(8)
               (diff: i8, overflow: bool) = isub-with-overflow a, i8(-128)
               (product: i8, maybe: bool) = imul-with-overflow a, i8(32)
               return sum, safe_flag, diff, overflow, product, maybe",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let query = am.values();
    let f = query.function();
    let args = f.dfg().operands(f.terminator(Block(0)));
    let bounds = |value| {
        let range = query.fact(value).range(veloc_mir::Type::I8).unwrap();
        (range.unsigned_min(), range.unsigned_max())
    };
    assert_eq!(bounds(args[0]), (8, 15));
    assert_eq!(query.fact(args[1]).constant(), Some(false.into()));
    assert_eq!(bounds(args[2]), (128, 135));
    assert_eq!(query.fact(args[3]).constant(), Some(true.into()));
    assert_eq!(bounds(args[4]), (0, 224));
    assert!(matches!(query.fact(args[5]), Fact::Varying));
}

#[test]
fn shifts_use_only_the_significant_bits_of_inferred_counts() {
    let mut module = ModuleParser::new()
        .parse(
            "local function shifts(x: i32, c: bool) -> (i32, i32, i32)
             block0():
               jump block1(i32(3))
             block1(n: i32):
               y: i32 = ishl x, n
               count: i32 = select c, i32(3), i32(35)
               z: i32 = ishr-u x, count
               uncertain: i32 = select c, i32(2), i32(3)
               w: i32 = ishl x, uncertain
               return y, z, w",
        )
        .unwrap();
    module.validate().unwrap();
    let body = module.body_mut(FuncId(0)).unwrap();
    let decls = Default::default();
    let mut am = AnalysisManager::new(body, &decls);
    let query = am.values();
    let f = query.function();
    let args = f.dfg().operands(f.terminator(Block(1)));
    assert_eq!(query.fact(args[0]).bits().zero, 7);
    assert_eq!(query.fact(args[1]).bits().zero, 0xe000_0000);
    assert!(matches!(query.fact(args[2]), Fact::Varying));
}
