use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use veloc_interpreter::{HostFunction, Interpreter, InterpreterValue as V, Program, VirtualMemory};
use veloc_mir::{CallConv, FuncId, ModuleId, ModuleParser, Signature, Type};

struct Memory;
impl VirtualMemory for Memory {
    fn translate_addr(&self, address: usize, _: usize) -> Option<*mut u8> {
        Some(address as *mut u8)
    }
}

struct Fixture {
    program: Program,
    module: ModuleId,
    functions: Vec<(String, FuncId)>,
    calls: Arc<AtomicUsize>,
}
impl Fixture {
    fn new() -> Self {
        let module = ModuleParser::new()
            .parse(include_str!("calls.mir"))
            .unwrap();
        module.validate().unwrap();
        let functions = module
            .decls()
            .iter()
            .map(|(id, f)| (f.name.clone(), id))
            .collect();
        let record = module.find_function("record").unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let mut program = Program::new();
        let host = program.register_host(
            "record".into(),
            HostFunction::new(
                Signature::new(vec![Type::I32], vec![], CallConv::Platform),
                move |values| {
                    assert_eq!(values[0].unwrap_i32(), 40);
                    count.fetch_add(1, Ordering::Relaxed);
                },
            ),
        );
        let mut builder = program.builder(module).unwrap();
        builder.link_host(record, host).unwrap();
        let module = builder.finish().unwrap();
        Self {
            program,
            module,
            functions,
            calls,
        }
    }

    fn run(
        &self,
        vm: &mut Interpreter,
        name: &str,
        args: &[V],
    ) -> veloc_interpreter::Result<Vec<V>> {
        let id = self.functions.iter().find(|(n, _)| n == name).unwrap().1;
        vm.run_function(&self.program, &Memory, self.module, id, args)
            .map(|values| values.to_vec())
    }
}

#[test]
fn indirect_call_rejects_a_mismatched_signature() {
    let f = Fixture::new();
    let mut vm = Interpreter::new();
    let error = f
        .run(&mut vm, "raw_call", &[V::i64(40), V::i32(2)])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("indirect call signature mismatch")
    );
}

#[test]
fn tail_call_to_host_passes_arguments() {
    let f = Fixture::new();
    let mut vm = Interpreter::new();
    f.run(&mut vm, "tail_host", &[V::i32(40)]).unwrap();
    assert_eq!(f.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn tail_transfers_preserve_borrowed_stack_storage_and_do_not_grow_call_stack() {
    let f = Fixture::new();
    let mut vm = Interpreter::with_stack_limit(64);
    assert_eq!(
        f.run(&mut vm, "local_borrow", &[]).unwrap(),
        vec![V::i32(42)]
    );
    assert_eq!(
        f.run(&mut vm, "tail_loop", &[V::i32(100_000)]).unwrap(),
        vec![V::i32(0)]
    );
}
