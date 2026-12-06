//! Native CUDA + cuBLAS BF16 Transformer execution backend for Dreadnought.

mod forward;
mod kernels;
mod loader;

#[cfg(test)]
mod tests;

pub use forward::{CudaGenerationConfig, CudaGenerationOutput, CudaKvCache};
pub use loader::CudaTransformerModel;

use cudarc::driver::CudaContext;

/// Hardware summary for an initialized CUDA device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
}

/// Probes CUDA device `ordinal` and returns its name and compute capability.
pub fn cuda_device_info(ordinal: usize) -> Result<CudaDeviceInfo, String> {
    let ctx = CudaContext::new(ordinal)
        .map_err(|e| format!("CUDA init failed on device {ordinal}: {e}"))?;
    let name = ctx
        .name()
        .map_err(|e| format!("CUDA device name query failed: {e}"))?;
    let compute_capability = ctx
        .compute_capability()
        .map_err(|e| format!("CUDA compute capability query failed: {e}"))?;
    Ok(CudaDeviceInfo {
        ordinal,
        name,
        compute_capability,
    })
}
