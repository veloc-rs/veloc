//! Module type structure and restrictions on where types may be used.
use crate::{Module, Result, Type};
use alloc::format;

pub(super) fn validate(module: &Module) -> Result<()> {
    for (id, sig) in module.signatures().iter() {
        for (role, types) in [("parameter", sig.params()), ("return", sig.returns())] {
            for (index, &ty) in types.iter().enumerate() {
                check_type(ty).map_err(|error| {
                    crate::Error::Message(format!("signature {id}, {role} {index}: {error}"))
                })?;
            }
        }
    }
    for global in &module.globals {
        if let Some(data) = &global.data {
            if !data.align.is_power_of_two() {
                return Err(crate::Error::Message(format!(
                    "global {}: invalid data alignment",
                    global.name
                )));
            }
            // Global pointer relocations currently use the native 64-bit object model.
            if data.relocations.iter().any(|r| {
                r.offset
                    .checked_add(8)
                    .is_none_or(|end| end > data.bytes.len() as u64)
            }) {
                return Err(crate::Error::Message(format!(
                    "global {}: relocation outside data",
                    global.name
                )));
            }
        }
        check_type(global.ty)
            .map_err(|error| crate::Error::Message(format!("global {}: {error}", global.name)))?;
    }
    Ok(())
}

/// Validate the scalar or vector encoding.
pub(super) fn check_type(ty: Type) -> Result<()> {
    if !ty.is_valid() {
        return Err(crate::Error::Message("invalid value type".into()));
    }
    Ok(())
}
