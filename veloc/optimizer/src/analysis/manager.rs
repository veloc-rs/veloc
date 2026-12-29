use super::value::{ValueFacts, ValueQuery};
use crate::Profile;
use veloc_analyzer::{Dominators, Liveness, analyze_liveness};
use veloc_mir::{FuncBody, FuncDecls};

/// Analyses belong to one borrowed function. Exclusive mutation conservatively
/// invalidates caches, without revision counters or cross-function reuse.
pub struct AnalysisManager<'f> {
    func: &'f mut FuncBody,
    decls: &'f FuncDecls,
    profile: Profile,
    liveness: Option<Liveness>,
    dominators: Option<Dominators>,
    values: Option<ValueFacts>,
}

impl<'f> AnalysisManager<'f> {
    pub fn new(func: &'f mut FuncBody, decls: &'f FuncDecls) -> Self {
        Self {
            func,
            decls,
            profile: Profile::default(),
            liveness: None,
            dominators: None,
            values: None,
        }
    }

    pub fn with_profile(mut self, profile: Profile) -> Self {
        self.profile = profile;
        self
    }

    pub fn decls(&self) -> &'f FuncDecls {
        self.decls
    }

    pub fn function(&self) -> &FuncBody {
        self.func
    }

    pub fn function_mut(&mut self) -> &mut FuncBody {
        self.invalidate();
        self.func
    }

    pub fn liveness(&mut self) -> &Liveness {
        if self.liveness.is_some() {
            self.profile.count("analysis.liveness.cache_hits", 1);
        }
        self.liveness.get_or_insert_with(|| {
            let scope = self.profile.scope("analysis.liveness", 0);
            let result = analyze_liveness(self.func);
            scope.success();
            result
        })
    }

    pub fn dominators(&mut self) -> &Dominators {
        if self.dominators.is_some() {
            self.profile.count("analysis.dominators.cache_hits", 1);
        }
        self.dominators.get_or_insert_with(|| {
            let scope = self.profile.scope("analysis.dominators", 0);
            let result = Dominators::compute(self.func.cfg(), self.func.entry_block());
            scope.success();
            result
        })
    }

    /// Move the snapshot into a transforming pass without cloning its tables.
    /// The pass must not use it after changing CFG topology.
    pub fn take_dominators(&mut self) -> Dominators {
        self.dominators();
        self.dominators.take().unwrap()
    }

    /// The result and its source MIR share a borrow, released before edits.
    pub fn values(&mut self) -> ValueQuery<'_> {
        if self.values.is_some() {
            self.profile.count("analysis.values.cache_hits", 1);
        }
        let facts = self
            .values
            .get_or_insert_with(|| ValueFacts::compute(self.func, &self.profile));
        ValueQuery::new(self.func, facts)
    }

    pub fn invalidate(&mut self) {
        self.values = None;
        self.liveness = None;
        self.dominators = None;
    }
}
