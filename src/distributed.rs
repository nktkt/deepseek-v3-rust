//! Distributed communication abstraction matching Python's `torch.distributed`.
//!
//! Provides `DistributedContext` for multi-GPU inference. When `world_size == 1`,
//! all communication ops are no-ops. When `world_size > 1`, requires the `nccl`
//! feature (panics at construction time if not enabled).

use candle_core::{Result, Tensor};

/// Distributed communication context.
///
/// Reads WORLD_SIZE / RANK / LOCAL_RANK from environment variables
/// (matching Python `generate.py` lines 100-104).
pub struct DistributedContext {
    pub world_size: usize,
    pub rank: usize,
    pub local_rank: usize,
}

impl DistributedContext {
    /// Create from environment variables, defaulting to single-process.
    pub fn from_env() -> Self {
        let world_size: usize = std::env::var("WORLD_SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let rank: usize = std::env::var("RANK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let local_rank: usize = std::env::var("LOCAL_RANK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);

        if world_size > 1 && !cfg!(feature = "nccl") {
            panic!(
                "Distributed inference (world_size={world_size}) requires the `nccl` feature. \
                 Build with: cargo build --features nccl"
            );
        }

        Self {
            world_size,
            rank,
            local_rank,
        }
    }

    /// Single-process context (world_size=1, rank=0).
    pub fn single() -> Self {
        Self {
            world_size: 1,
            rank: 0,
            local_rank: 0,
        }
    }

    /// Whether this is a multi-process run.
    pub fn is_distributed(&self) -> bool {
        self.world_size > 1
    }

    /// All-reduce (sum) a tensor in-place across all ranks.
    /// No-op when world_size == 1.
    pub fn all_reduce(&self, _tensor: &mut Tensor) -> Result<()> {
        if self.world_size <= 1 {
            return Ok(());
        }
        // TODO: NCCL FFI all-reduce when `nccl` feature is enabled
        unimplemented!("NCCL all_reduce not yet implemented");
    }

    /// All-gather and concatenate along the last dimension.
    /// No-op (returns input unchanged) when world_size == 1.
    pub fn all_gather_cat_last(&self, tensor: &Tensor) -> Result<Tensor> {
        if self.world_size <= 1 {
            return Ok(tensor.clone());
        }
        // TODO: NCCL FFI all-gather when `nccl` feature is enabled
        unimplemented!("NCCL all_gather not yet implemented");
    }
}
