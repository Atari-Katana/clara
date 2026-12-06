//! Pure-Rust Safetensors F32/F16/BF16 parser and writer with zero external dependencies.

mod codec;
mod dtype;
mod json;

pub use codec::{deserialize_safetensors, serialize_f32_safetensors, serialize_safetensors, TensorView};
pub use dtype::{
    bf16_to_f32, f16_to_f32, f32_slice_to_bf16_le_bytes, f32_slice_to_f16_le_bytes,
    f32_slice_to_le_bytes, f32_to_bf16, f32_to_f16, DType,
};
pub(crate) use json::{parse_json, JsonValue};

#[cfg(test)]
mod tests;
