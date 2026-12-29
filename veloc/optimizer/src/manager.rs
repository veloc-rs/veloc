use crate::passes::dce;
use crate::{AnalysisManager, FunctionPass, ModulePass, OptConfig, Profile};
use alloc::boxed::Box;
use alloc::vec::Vec;
use veloc_mir::Module;

enum Pass {
    Function(Box<dyn FunctionPass>),
    Module(Box<dyn ModulePass>),
}

/// 优化流程管理器。
pub struct PassManager {
    passes: Vec<Pass>,
    config: OptConfig,
    profile: Profile,
}

impl PassManager {
    pub fn new(config: OptConfig) -> Self {
        Self {
            passes: Vec::new(),
            config,
            profile: Profile::default(),
        }
    }

    pub fn new_o1(layout: veloc_types::DataLayout) -> Self {
        Self::o1(
            OptConfig::new(layout),
            crate::passes::expression::Budget::DEFAULT,
        )
    }

    /// Native object pipeline. Immutable synthesized data and direct calls bind
    /// within this module; runtimes without module data support use `o1`.
    pub fn native_o1(layout: veloc_types::DataLayout) -> Self {
        let config = OptConfig::new(layout);
        let mut pm = Self::new(config.clone());
        pm.add_module_pass(crate::passes::affine::AffinePass);
        pm.add_function_pass(crate::passes::params::SimplifyParamsPass);
        pm.add_function_pass(crate::SimplifyPass);
        pm.add_function_pass(crate::passes::simplify_cfg::SimplifyCfgPass);
        pm.add_function_pass(crate::SimplifyPass);
        pm.add_module_pass(crate::passes::inline::InlinePass);
        pm.add_function_pass(crate::passes::params::SimplifyParamsPass);
        pm.add_module_pass(crate::passes::inline::DevirtualizePass);
        pm.add_module_pass(crate::passes::inline::InlinePass);
        pm.add_module_pass(crate::passes::partial_inline::PartialInlinePass);
        pm.passes
            .append(&mut Self::o1(config, crate::passes::expression::Budget::DEFAULT).passes);
        pm.add_module_pass(crate::passes::bits::ReturnBitsPass);
        pm.add_function_pass(crate::SimplifyPass);
        pm.add_function_pass(dce::DcePass);
        pm
    }

    /// Prepare constants and local identities before memory forwarding, then
    /// spend the equality-search budget once on the resulting expressions.
    pub fn o1(config: OptConfig, budget: crate::passes::expression::Budget) -> Self {
        let mut pm = Self::new(config);
        pm.add_function_pass(crate::passes::sccp::SccpPass);
        pm.add_function_pass(crate::passes::params::SimplifyParamsPass);
        pm.add_function_pass(crate::SimplifyPass);
        pm.add_function_pass(crate::passes::simplify_cfg::SimplifyCfgPass);
        pm.add_function_pass(crate::passes::MemoryPass);
        pm.add_function_pass(crate::passes::sroa::SroaPass);
        pm.add_function_pass(crate::passes::mem2reg::Mem2RegPass);
        pm.add_function_pass(crate::passes::sccp::SccpPass);
        pm.add_function_pass(crate::passes::params::SimplifyParamsPass);
        // Expose boolean expressions before spending the equality-search budget.
        pm.add_function_pass(crate::passes::if_conversion::IfConversionPass);
        pm.add_function_pass(crate::ExpressionPass { budget });
        pm.add_function_pass(crate::passes::simplify_cfg::SimplifyCfgPass);
        pm.add_function_pass(crate::passes::licm::LicmPass);
        pm.add_function_pass(crate::passes::strength::StrengthPass);
        pm.add_function_pass(crate::SimplifyPass);
        pm.add_function_pass(crate::passes::cse::CsePass);
        pm.add_function_pass(crate::passes::loop_memory::LoopMemoryPass);
        pm.add_function_pass(crate::passes::load_cse::LoadCsePass);
        pm.add_function_pass(crate::passes::rotate::RotatePass);
        // Revisit memory accesses after address canonicalization and loop rewrites.
        pm.add_function_pass(crate::passes::MemoryPass);
        // Keep contextual rewrites adjacent so read-only passes share the solve.
        pm.add_function_pass(crate::passes::cvp::CvpPass);
        pm.add_function_pass(crate::passes::bits::BitsPass);
        pm.add_function_pass(crate::passes::predicates::PredicatePass);
        pm.add_function_pass(crate::passes::threading::ThreadingPass);
        pm.add_function_pass(crate::passes::params::SimplifyParamsPass);
        pm.add_function_pass(crate::SimplifyPass);
        pm.add_function_pass(dce::DcePass);
        pm.add_function_pass(crate::passes::simplify_cfg::SimplifyCfgPass);
        pm.add_function_pass(crate::SimplifyPass);
        pm.add_function_pass(dce::DcePass);
        pm
    }

    pub fn with_profile(mut self, profile: Profile) -> Self {
        self.profile = profile;
        self
    }

    pub fn with_policy(mut self, policy: Option<std::sync::Arc<veloc_policy::Policy>>) -> Self {
        self.config.policy = policy;
        self
    }

    pub fn config(&self) -> &OptConfig {
        &self.config
    }

    pub fn add_function_pass<P: FunctionPass + 'static>(&mut self, pass: P) {
        self.passes.push(Pass::Function(Box::new(pass)));
    }

    pub fn add_module_pass<P: ModulePass + 'static>(&mut self, pass: P) {
        self.passes.push(Pass::Module(Box::new(pass)));
    }

    /// Module transformations separate runs of function-local passes. A function
    /// retains its analysis session throughout each run; its editor owns cache
    /// invalidation. FunctionPass cannot access or mutate sibling functions.
    pub fn run_on_module(&mut self, module: &mut Module) -> bool {
        let scope = self.profile.scope("optimizer", 0);
        let mut changed = false;
        let mut position = 0;
        while position < self.passes.len() {
            if let Pass::Module(pass) = &self.passes[position] {
                let pass_scope = self.profile.scope(pass.name(), position as u32);
                changed |= pass.run(module, &self.config, &self.profile).changed();
                pass_scope.success();
                position += 1;
                continue;
            }
            let end = position
                + self.passes[position..]
                    .iter()
                    .take_while(|pass| matches!(pass, Pass::Function(_)))
                    .count();
            let (decls, bodies) = module.decls_and_bodies_mut();
            for (id, function) in bodies {
                let function_scope = self
                    .profile
                    .entity_scope("function", 0, || format!("{id:?}"));
                let mut analyses =
                    AnalysisManager::new(function, decls).with_profile(self.profile.clone());
                let mut unchanged = hashbrown::HashSet::new();
                for (offset, pass) in self.passes[position..end].iter().enumerate() {
                    let Pass::Function(pass) = pass else {
                        unreachable!()
                    };
                    let pass_scope = self.profile.scope(pass.name(), (position + offset) as u32);
                    let key = pass.reuse_key();
                    if key.is_some_and(|key| unchanged.contains(&key)) {
                        self.profile.count("passes.skipped_unchanged", 1);
                    } else if pass
                        .run(&mut analyses, &self.config, &self.profile)
                        .changed()
                    {
                        changed = true;
                        unchanged.clear();
                    } else if let Some(key) = key {
                        unchanged.insert(key);
                    }
                    pass_scope.success();
                }
                function_scope.success();
            }
            position = end;
        }
        scope.success();
        changed
    }
}
