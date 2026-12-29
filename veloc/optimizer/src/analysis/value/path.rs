//! Scoped path constraints. Empty intersections reject a path; they are never
//! published as SCCP's Unknown. Undo records keep sibling paths independent.
use super::{Fact, ValueQuery, range::IntRange};
use alloc::vec::Vec;
use hashbrown::HashMap;
use veloc_mir::{EdgeRef, InstView, IntCC, ScalarConst, Value};

enum Undo {
    Value(Value, Option<Value>),
    Fact(Value, Option<Fact>),
    Comparison,
}

pub struct PathFacts<'q, 'f> {
    base: &'q ValueQuery<'f>,
    values: HashMap<Value, Value>,
    facts: HashMap<Value, Fact>,
    comparisons: Vec<(IntCC, [Value; 2])>,
    undo: Vec<Undo>,
}

impl<'q, 'f> PathFacts<'q, 'f> {
    pub fn new(base: &'q ValueQuery<'f>) -> Self {
        Self {
            base,
            values: HashMap::new(),
            facts: HashMap::new(),
            comparisons: Vec::new(),
            undo: Vec::new(),
        }
    }

    pub fn checkpoint(&self) -> usize {
        self.undo.len()
    }

    pub fn resolve(&self, mut value: Value) -> Value {
        while let Some(&next) = self.values.get(&value) {
            value = next;
        }
        value
    }

    pub fn bind(&mut self, value: Value, replacement: Value) {
        let replacement = self.resolve(replacement);
        if value != replacement {
            let old = self.values.insert(value, replacement);
            self.undo.push(Undo::Value(value, old));
        }
    }

    /// Path refinements shadow the global fixed point until restore().
    pub fn fact(&self, value: Value) -> Fact {
        let value = self.resolve(value);
        self.facts
            .get(&value)
            .copied()
            .unwrap_or_else(|| self.base.fact(value))
    }

    fn record(&mut self, value: Value, fact: Fact) {
        if self.facts.get(&value) != Some(&fact) {
            let old = self.facts.insert(value, fact);
            self.undo.push(Undo::Fact(value, old));
        }
    }

    pub fn bind_constant(&mut self, value: Value, literal: ScalarConst) {
        self.record(self.resolve(value), Fact::Constant(literal));
    }

    pub fn refine(&mut self, value: Value, allowed: IntRange) -> bool {
        let value = self.resolve(value);
        let fact = self.fact(value);
        let Some(current) = fact.range(allowed.ty) else {
            return true;
        };
        let range = current.intersect(&allowed);
        if range.is_empty() {
            return false;
        }
        self.record(value, Fact::integer(range, fact.bits()));
        true
    }

    pub fn comparison(&self, kind: IntCC, args: [Value; 2]) -> Option<bool> {
        let args = args.map(|v| self.resolve(v));
        // Resolve saved operands at query time: later equalities may add aliases.
        for &(known, operands) in self.comparisons.iter().rev() {
            let operands = operands.map(|v| self.resolve(v));
            let query = if args == operands {
                kind
            } else if args == [operands[1], operands[0]] {
                kind.swap()
            } else {
                continue;
            };
            if let Some(answer) = known.implies(query) {
                return Some(answer);
            }
        }
        let dfg = self.base.function().dfg();
        let [a, b] = args.map(|v| self.fact(v).range(dfg.value_type(v)));
        a?.compare(kind, &b?)
    }

    /// Facts are scoped to an edge occurrence, including parallel table cases.
    pub fn assume_edge(&mut self, edge: EdgeRef) -> bool {
        let dfg = self.base.function().dfg();
        match dfg.inst(edge.inst) {
            InstView::Br { condition, .. } => self.assume(condition, edge.index == 0),
            InstView::BrTable { index, .. } => {
                let constraint = super::edges::constraint(dfg, edge, index).unwrap();
                self.refine(index, constraint)
            }
            _ => true,
        }
    }

    fn assume(&mut self, condition: Value, truth: bool) -> bool {
        if let Some(c) = self.fact(condition).constant()
            && (c.to_bits() != 0) != truth
        {
            return false;
        }
        self.bind_constant(condition, truth.into());

        let Some(InstView::IntCompare { kind, args }) =
            self.base.function().dfg().value_inst_view(condition)
        else {
            return true;
        };
        let kind = if truth { kind } else { kind.complement() };
        let args = args.map(|v| self.resolve(v));
        let [lhs, rhs] = args;
        if self.comparison(kind, args) == Some(false) {
            return false;
        }
        for (value, other, predicate) in [(lhs, rhs, kind), (rhs, lhs, kind.swap())] {
            if let Some(c) = self.fact(other).constant()
                && let Some(allowed) = IntRange::constraint(predicate, c)
                && !self.refine(value, allowed)
            {
                return false;
            }
        }
        if kind == IntCC::Eq && !self.bind_equal(lhs, rhs) {
            return false;
        }
        self.comparisons.push((kind, args));
        self.undo.push(Undo::Comparison);
        true
    }

    fn bind_equal(&mut self, lhs: Value, rhs: Value) -> bool {
        let dfg = self.base.function().dfg();
        let [a, b] = [lhs, rhs].map(|v| self.fact(v).range(dfg.value_type(v)));
        let common = a.zip(b).map(|(a, b)| a.intersect(&b));
        if common.as_ref().is_some_and(IntRange::is_empty) {
            return false;
        }

        // Prefer a constant as the representative, otherwise use the smaller value ID.
        let (value, representative) = if dfg.as_scalar_const(lhs).is_some() {
            (rhs, lhs)
        } else if dfg.as_scalar_const(rhs).is_some() || rhs < lhs {
            (lhs, rhs)
        } else {
            (rhs, lhs)
        };
        self.bind(value, representative);
        if let Some(common) = common {
            self.refine(representative, common);
        }
        true
    }

    pub fn restore(&mut self, checkpoint: usize) {
        while self.undo.len() > checkpoint {
            match self.undo.pop().unwrap() {
                Undo::Value(value, old) => restore_entry(&mut self.values, value, old),
                Undo::Fact(value, old) => restore_entry(&mut self.facts, value, old),
                Undo::Comparison => {
                    self.comparisons.pop();
                }
            }
        }
    }
}

fn restore_entry<T>(map: &mut HashMap<Value, T>, value: Value, old: Option<T>) {
    if let Some(old) = old {
        map.insert(value, old);
    } else {
        map.remove(&value);
    }
}
