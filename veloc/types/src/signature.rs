//! Context-local, immutable signatures. The index owns IDs, never signature copies.
use crate::Type;
use alloc::{boxed::Box, vec::Vec};
use core::{
    fmt,
    hash::{BuildHasher, Hash, Hasher},
    ops::Index,
};
use hashbrown::{HashTable, hash_map::DefaultHashBuilder};

/// Direct index into the owning signature store. IDs from different stores
/// must be remapped or structurally compared, not compared as raw integers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SigId(pub u32);

impl fmt::Display for SigId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sig{}", self.0)
    }
}
impl fmt::Debug for SigId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CallConv {
    /// The target's default native calling convention.
    Platform,
    SystemV,
    WindowsFastcall,
}
impl fmt::Display for CallConv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Platform => f.write_str("platform"),
            Self::SystemV => f.write_str("system_v"),
            Self::WindowsFastcall => f.write_str("windows_fastcall"),
        }
    }
}

/// Parameters followed by results in one allocation. The split is part of
/// signature identity; (A) -> B differs from (A, B) -> ().
#[derive(Clone, PartialEq, Eq)]
pub struct Signature {
    types: Box<[Type]>,
    params: u32,
    pub call_conv: CallConv,
    /// Parameters describe the fixed prefix; additional call arguments carry
    /// their own types in the IR.
    pub variadic: bool,
}
impl Signature {
    #[inline]
    pub fn params(&self) -> &[Type] {
        &self.types[..self.params as usize]
    }
    #[inline]
    pub fn returns(&self) -> &[Type] {
        &self.types[self.params as usize..]
    }

    pub fn new(
        params: impl AsRef<[Type]>,
        returns: impl AsRef<[Type]>,
        call_conv: CallConv,
    ) -> Self {
        let (params, returns) = (params.as_ref(), returns.as_ref());
        let split = u32::try_from(params.len()).expect("too many signature parameters");
        let types = params.iter().chain(returns).copied().collect();
        Self {
            types,
            params: split,
            call_conv,
            variadic: false,
        }
    }

    pub fn with_variadic(mut self, variadic: bool) -> Self {
        self.variadic = variadic;
        self
    }
}
impl Hash for Signature {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.params(), self.returns(), self.call_conv, self.variadic).hash(state);
    }
}
impl fmt::Debug for Signature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Signature")
            .field("params", &self.params())
            .field("returns", &self.returns())
            .field("call_conv", &self.call_conv)
            .field("variadic", &self.variadic)
            .finish()
    }
}

/// Append-only within a compilation context. Reading or comparing known IDs
/// performs no hashing, allocation, synchronization or structural traversal.
#[derive(Debug, Clone)]
pub struct Signatures {
    entries: Vec<Signature>,
    index: HashTable<SigId>,
    hasher: DefaultHashBuilder,
}
impl Default for Signatures {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            index: HashTable::new(),
            hasher: DefaultHashBuilder::default(),
        }
    }
}
impl Signatures {
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[inline]
    pub fn get(&self, id: SigId) -> Option<&Signature> {
        self.entries.get(id.0 as usize)
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (SigId, &Signature)> {
        self.entries
            .iter()
            .enumerate()
            .map(|(i, sig)| (SigId(i as u32), sig))
    }

    /// Map each source ID to the equivalent signature in this store.
    pub fn import(&mut self, source: &Self) -> Vec<SigId> {
        source
            .entries
            .iter()
            .map(|sig| self.intern(sig.params(), sig.returns(), sig.call_conv, sig.variadic))
            .collect()
    }

    fn find(
        &self,
        hash: u64,
        params: &[Type],
        returns: &[Type],
        call_conv: CallConv,
        variadic: bool,
    ) -> Option<SigId> {
        self.index
            .find(hash, |id| {
                let sig = &self[*id];
                sig.call_conv == call_conv
                    && sig.variadic == variadic
                    && sig.params() == params
                    && sig.returns() == returns
            })
            .copied()
    }
    fn append(&mut self, hash: u64, signature: Signature) -> SigId {
        let id = SigId(u32::try_from(self.entries.len()).expect("too many signatures"));
        self.entries.push(signature);
        self.index.insert_unique(hash, id, |id| {
            self.hasher.hash_one(&self.entries[id.0 as usize])
        });
        id
    }
    /// Transfer an already constructed signature without cloning its payload.
    pub fn insert(&mut self, signature: Signature) -> SigId {
        let hash = self.hasher.hash_one(&signature);
        self.find(
            hash,
            signature.params(),
            signature.returns(),
            signature.call_conv,
            signature.variadic,
        )
        .unwrap_or_else(|| self.append(hash, signature))
    }

    /// Probe borrowed slices first: a hit does not allocate a signature.
    pub fn intern(
        &mut self,
        params: &[Type],
        returns: &[Type],
        call_conv: CallConv,
        variadic: bool,
    ) -> SigId {
        let hash = self.hasher.hash_one((params, returns, call_conv, variadic));
        self.find(hash, params, returns, call_conv, variadic)
            .unwrap_or_else(|| {
                self.append(
                    hash,
                    Signature::new(params, returns, call_conv).with_variadic(variadic),
                )
            })
    }
}
impl Index<SigId> for Signatures {
    type Output = Signature;
    fn index(&self, id: SigId) -> &Self::Output {
        &self.entries[id.0 as usize]
    }
}
