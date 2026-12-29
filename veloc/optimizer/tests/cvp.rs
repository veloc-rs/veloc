use veloc_mir::ModuleParser;
use veloc_optimizer::{
    FunctionPass, OptConfig, PassManager, Profile,
    passes::{
        bits::BitsPass, cvp::CvpPass, predicates::PredicatePass, sccp::SccpPass,
        threading::ThreadingPass,
    },
};

fn optimize(pass: impl FunctionPass + 'static, source: &str) -> String {
    let mut module = ModuleParser::new().parse(source).unwrap();
    module.validate().unwrap();
    let mut pm = PassManager::new(OptConfig::new(veloc_interpreter::DATA_LAYOUT));
    pm.add_function_pass(pass);
    pm.run_on_module(&mut module);
    module.validate().unwrap();
    module.to_string()
}

#[test]
fn signed_division_and_remainder_require_a_local_sign_proof() {
    let text = optimize(
        CvpPass,
        "local function divide(x: i32) -> (i32, i32)
block0():
  small: bool = icmp ltu x, i32(128)
  br small, block1(), block2()
block1():
  a: i32 = idiv-s x, i32(8)
  b: i32 = irem-s x, i32(8)
  return a, b
block2():
  c: i32 = idiv-s x, i32(8)
  d: i32 = irem-s x, i32(8)
  return c, d",
    );
    assert!(text.contains("ishr-u") && text.contains("i32(3)"), "{text}");
    assert!(text.contains("iand") && text.contains("i32(7)"), "{text}");
    assert_eq!(text.matches("idiv-s").count(), 1);
    assert_eq!(text.matches("irem-s").count(), 1);
}

#[test]
fn signed_division_requires_a_positive_divisor() {
    let text = optimize(
        CvpPass,
        "local function dynamic(x: i32, y: i32) -> (i32, i32, i32)
block0():
  a: i32 = iand x, i32(255)
  b: i32 = iand y, i32(255)
  positive: i32 = ior b, i32(1)
  safe: i32 = idiv-s a, positive
  zero_possible: i32 = idiv-s a, b
  negative: i32 = idiv-s a, i32(-8)
  return safe, zero_possible, negative",
    );
    assert_eq!(text.matches("idiv-u").count(), 1, "{text}");
    assert_eq!(text.matches("idiv-s").count(), 2);
}

#[test]
fn signed_overflow_uses_the_original_width_and_preserves_chained_uses() {
    let text = optimize(
        CvpPass,
        "local function checked(x: i8) -> (i8, bool, bool, bool, bool)
block0():
  a: i8 = iand x, i8(7)
  (sum: i8, o1: bool) = iadd-with-overflow a, i8(8)
  (diff: i8, o2: bool) = isub-with-overflow a, i8(4)
  (product: i8, o3: bool) = imul-with-overflow a, i8(-8)
  (bad: i8, o4: bool) = iadd-with-overflow a, i8(127)
  combined: i8 = iadd sum, diff
  return combined, o1, o2, o3, o4",
    );
    assert_eq!(text.matches("iadd-with-overflow").count(), 1, "{text}");
    assert!(!text.contains("imul-with-overflow"));
    assert!(text.contains("bool(false)"));
    assert!(!text.contains("isub-with-overflow"));
    assert_eq!(text.matches("bool(false)").count(), 3);
}

#[test]
fn known_bits_simplify_only_the_guarded_mask() {
    let text = optimize(
        BitsPass,
        "local function mask(x: i32) -> i32
block0():
  small: bool = icmp ltu x, i32(256)
  br small, block1(), block2()
block1():
  a: i32 = iand x, i32(255)
  return a
block2():
  b: i32 = iand x, i32(255)
  return b",
    );
    assert_eq!(text.matches("iand").count(), 1, "{text}");
}

#[test]
fn predicate_reads_noncontiguous_known_bits() {
    let text = optimize(
        PredicatePass,
        "local function test(x: i32) -> bool
block0():
  even: i32 = iand x, i32(6)
  odd: bool = icmp eq even, i32(3)
  return odd",
    );
    assert!(text.contains("return bool(false)"), "{text}");
}

#[test]
fn threading_sees_global_range_before_entering_a_block() {
    let text = optimize(
        ThreadingPass,
        "local function dispatch(x: i32) -> i32
block0():
  masked: i32 = iand x, i32(7)
  jump block1(masked)
block1(index: i32):
  small: bool = icmp ltu index, i32(8)
  br small, block2(), block3()
block2():
  return i32(7)
block3():
  return i32(9)",
    );
    assert!(!text.contains("icmp") && !text.contains("i32(9)"), "{text}");
}

#[test]
fn unchanged_passes_share_the_same_value_analysis() {
    use veloc_profile::{Config, Mode};
    let mut module = ModuleParser::new()
        .parse(
            "local function keep(x: i32) -> i32
block0():
  a: i32 = iand x, i32(255)
  return a",
        )
        .unwrap();
    module.validate().unwrap();
    let profile = Profile::new(Config {
        mode: Mode::Summary,
        ..Config::default()
    });
    let mut pm = PassManager::new(OptConfig::new(veloc_interpreter::DATA_LAYOUT))
        .with_profile(profile.clone());
    pm.add_function_pass(CvpPass);
    pm.add_function_pass(BitsPass);
    pm.add_function_pass(PredicatePass);
    pm.add_function_pass(ThreadingPass);
    assert!(!pm.run_on_module(&mut module));
    let hits: u64 = profile
        .report()
        .summaries()
        .flat_map(|s| s.metrics)
        .filter(|(metric, _)| metric.name == "analysis.values.cache_hits")
        .map(|(_, count)| count)
        .sum();
    assert_eq!(hits, 3);
}

#[test]
fn signed_minimum_times_minus_one_must_keep_its_overflow_flag() {
    let text = optimize(
        CvpPass,
        "local function negate(x: i64) -> (i64, bool)
block0():
  ok: bool = icmp ne x, i64(-9223372036854775808)
  br ok, block1(), block2()
block1():
  (a: i64, b: bool) = imul-with-overflow x, i64(-1)
  return a, b
block2():
  (c: i64, d: bool) = imul-with-overflow x, i64(-1)
  return c, d",
    );
    assert_eq!(text.matches("imul-with-overflow").count(), 1, "{text}");
    assert!(text.contains("bool(false)"));
}

#[test]
fn sign_extension_and_arithmetic_shift_stay_signed_on_the_negative_arm() {
    let text = optimize(
        CvpPass,
        "local function convert(x: i16) -> (i32, i16)
block0():
  ok: bool = icmp ges x, i16(0)
  br ok, block1(), block2()
block1():
  a: i32 = extends x
  b: i16 = ishr-s x, i16(3)
  return a, b
block2():
  c: i32 = extends x
  d: i16 = ishr-s x, i16(3)
  return c, d",
    );
    for opcode in ["extends", "extendu", "ishr-s", "ishr-u"] {
        assert_eq!(text.matches(opcode).count(), 1, "{text}");
    }
}

#[test]
fn bits_recomputes_facts_after_cvp_replaces_a_checked_add() {
    let mut module = ModuleParser::new()
        .parse(
            "local function checked(x: i32) -> (i32, bool)
block0():
  a: i32 = iand x, i32(7)
  (sum: i32, flag: bool) = iadd-with-overflow a, i32(8)
  masked: i32 = iand sum, i32(15)
  return masked, flag",
        )
        .unwrap();
    module.validate().unwrap();
    let mut pm = PassManager::new(OptConfig::new(veloc_interpreter::DATA_LAYOUT));
    pm.add_function_pass(CvpPass);
    pm.add_function_pass(BitsPass);
    assert!(pm.run_on_module(&mut module));
    module.validate().unwrap();
    let text = module.to_string();
    assert!(text.contains("bool(false)"), "{text}");
    assert!(!text.contains("i32(15)"), "{text}");
}

#[test]
fn bits_forwards_chains_in_dependency_order_across_blocks() {
    let text = optimize(
        BitsPass,
        "local function chain(x: i32) -> i32
block0():
  a: i32 = iand x, i32(7)
  jump block2()
block1():
  c: i32 = iand b, i32(31)
  return c
block2():
  b: i32 = iand a, i32(15)
  jump block1()",
    );
    assert_eq!(text.matches("iand").count(), 1, "{text}");
    assert!(text.contains("return a"), "{text}");
}

#[test]
fn sccp_correlates_an_external_condition_with_parallel_edge_arguments() {
    let text = optimize(
        SccpPass,
        "local function choose(flag: bool) -> i32
block0():
  br flag, block1(i32(42)), block1(i32(0))
block1(x: i32):
  result: i32 = select flag, x, i32(42)
  return result",
    );
    assert!(text.contains("return i32(42)"), "{text}");
}

#[test]
fn sccp_does_not_reuse_a_local_condition_from_the_previous_iteration() {
    let text = optimize(
        SccpPass,
        "local function repeat() -> bool
block0():
  jump block1(i32(0), bool(true))
block1(i: i32, first: bool):
  again: bool = icmp eq i, i32(0)
  result: bool = select first, bool(true), again
  br again, block1(i32(1), bool(false)), block2(result)
block2(answer: bool):
  return answer",
    );
    // The backedge was taken with again=true, but the second iteration returns false.
    assert!(text.contains("select "), "{text}");
}

#[test]
fn sccp_checks_the_default_edge_after_a_wide_table() {
    let cases = vec!["block1(i32(1), i32(2))"; 64].join(", ");
    for last in [1, 2] {
        let text = optimize(
            SccpPass,
            &format!(
                "local function dispatch(x: i32) -> i32
block0():
  br-table x, [{cases}], block1(i32(2), i32({last}))
block1(a: i32, b: i32):
  sum: i32 = iadd a, b
  return sum"
            ),
        );
        if last == 1 {
            assert!(text.contains("return i32(3)"), "{text}");
        } else {
            assert!(text.contains("iadd"), "{text}");
        }
    }
}
