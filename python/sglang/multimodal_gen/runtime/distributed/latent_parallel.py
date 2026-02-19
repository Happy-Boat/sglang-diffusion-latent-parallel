"""
Latent Parallelism (LP) for Video Diffusion Models

This module implements the Latent Parallelism strategy as described in:
"Communication-Efficient Serving for Video Diffusion Models with Latent Parallelism"
reference: https://arxiv.org/abs/2512.07350 

LP decomposes the global denoising problem into parallelizable sub-problems by
dynamically rotating the partitioning dimensions (temporal, height, width) across
diffusion timesteps, substantially reducing communication overhead.

The two functions provided here are both for scheduler.
"""

import torch
import torch.distributed as dist
from typing import Tuple, Dict, Optional

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_lp_world_size,
)


def shard_latents_for_lp(
    latents: torch.Tensor,
    patch_size: Tuple[int, int, int],
    current_dit_step: int,
    overlap_ratio: float = 1.0
) -> Tuple[torch.Tensor, Dict]:
    """
    Dynamic rotation + block-aligned overlapping partitioning of latent tensors.
    
    Implements:
    1. Dynamic rotating partition (Eq. 3 in paper)
    2. Patch-aligned core region partition (Eq. 7)
    3. Overlapping region extension (Eq. 8)
    4. Mapping back to latent space (Eq. 9)
    
    Args:
        latents: [B, C, T, H, W] - Input latent tensor
        patch_size: (patch_T, patch_H, patch_W) - Patch sizes for each dimension
        current_dit_step: Current DiT forward propagation step (1-indexed as per paper)
        overlap_ratio: r ∈ [0, K-1], ratio of overlapping patches to core patches
        
    Returns:
        sharded_latents: Sharded latent for all LP workers, shape [K, B, C, T', H', W']
        partition_info: Dict containing partitioning details for reconstruction
    """
    lp_world_size = get_lp_world_size()
    if lp_world_size <= 1:
        return latents.unsqueeze(0), {"lp_enabled": False}
    
    # Latent Parallelism is disabled for image scenarios (non-5D tensors)
    if latents.dim() != 5:
        return latents.unsqueeze(0), {"lp_enabled": False}
    
    assert len(patch_size) == 3, "Latent parallelism only supports 3D patching for video latents (T, H, W)"
    
    B, C, T, H, W = latents.shape
    device = latents.device
    
    # Dynamic rotating partition (Eq. 3): di = M[(i - 1) mod 3 + 1]
    # Map: 1->T(dim=0), 2->H(dim=1), 3->W(dim=2)
    # For 0-indexed: partition_dim = (current_dit_step - 1) % 3
    partition_dim = (current_dit_step - 1) % 3  # 0: T, 1: H, 2: W
    
    latent_dim_size = latents.shape[partition_dim + 2]  # +2 because shape is [B, C, T, H, W]
    patch_dim_size = patch_size[partition_dim]
    
    # Total number of patches along partition dimension (N_di in paper)
    num_total_patches = latent_dim_size // patch_dim_size
    if num_total_patches == 0:
        raise ValueError(f"Patch size {patch_dim_size} cannot be larger than latent dimension size {latent_dim_size}.")
    
    # Core region partition: L = ceil(N_di / K) (Eq. 7)
    patch_num_core = (num_total_patches + lp_world_size - 1) // lp_world_size
    
    # Overlapping region: O = floor(L * r) (Eq. 8)
    patch_num_overlap = int(patch_num_core * overlap_ratio)
    
    # Create index tensor for each GPU
    idx_tensor = torch.arange(lp_world_size, dtype=torch.int64, device=device)
    
    # Core region boundaries in patch space (Eq. 7, 0-indexed)
    # αk = k * L, βk = αk + L (where k is 0-indexed)
    core_start = idx_tensor * patch_num_core  # [K]
    core_end = torch.min(core_start + patch_num_core, torch.tensor(num_total_patches, device=device))  # [K]
    
    # Extended boundaries with overlap (Eq. 8, 0-indexed)
    # α'k = max(0, αk - O), β'k = min(N_di, βk + O)
    overlap_start = torch.maximum(core_start - patch_num_overlap, torch.tensor(0, device=device))  # [K]
    overlap_end = torch.minimum(core_end + patch_num_overlap, torch.tensor(num_total_patches, device=device))  # [K]
    
    # Map to latent space (Eq. 9): sk = α'k * p_di, ek = β'k * p_di
    latent_start = overlap_start * patch_dim_size  # [K]
    latent_end = overlap_end * patch_dim_size  # [K]
    
    # Length of each partition in latent space
    partition_lengths = latent_end - latent_start  # [K]
    max_length = torch.max(partition_lengths).item()
    
    # Create gather indices for torch.take_along_dim
    # For each GPU k, create indices [sk, sk+1, ..., ek-1] padded to max_length
    base_indices = torch.arange(max_length, dtype=torch.int64, device=device).unsqueeze(0)  # [1, max_length]
    latent_start_expanded = latent_start.unsqueeze(1)  # [K, 1]
    
    # batch_indices[k, j] = latent_start[k] + j
    batch_indices = latent_start_expanded + base_indices  # [K, max_length]
    
    # Create validity mask (indices beyond actual length are invalid)
    lengths_expanded = partition_lengths.unsqueeze(1)  # [K, 1]
    valid_mask = base_indices < lengths_expanded  # [K, max_length]
    
    # Clamp indices to valid range (will be masked out anyway)
    batch_indices = torch.clamp(batch_indices, 0, latent_dim_size - 1)
    
    # Reshape indices and mask for take_along_dim
    # Target shape depends on partition dimension
    if partition_dim == 0:  # T dimension
        batch_indices = batch_indices.view(lp_world_size, 1, 1, max_length, 1, 1)
        valid_mask = valid_mask.view(lp_world_size, 1, 1, max_length, 1, 1)
        sharded_shape = (lp_world_size, B, C, max_length, H, W)
    elif partition_dim == 1:  # H dimension
        batch_indices = batch_indices.view(lp_world_size, 1, 1, 1, max_length, 1)
        valid_mask = valid_mask.view(lp_world_size, 1, 1, 1, max_length, 1)
        sharded_shape = (lp_world_size, B, C, T, max_length, W)
    else:  # W dimension (partition_dim == 2)
        batch_indices = batch_indices.view(lp_world_size, 1, 1, 1, 1, max_length)
        valid_mask = valid_mask.view(lp_world_size, 1, 1, 1, 1, max_length)
        sharded_shape = (lp_world_size, B, C, T, H, max_length)
    
    # Expand latents and gather
    latents_expanded = latents.unsqueeze(0)  # [1, B, C, T, H, W]
    sharded_latents = torch.take_along_dim(latents_expanded, batch_indices, dim=partition_dim + 3)
    
    # Zero out invalid positions (padding)
    sharded_latents = sharded_latents * valid_mask.to(latents.dtype)
    
    # Store partition info for reconstruction
    partition_info = {
        "lp_enabled": True,
        "partition_dim": partition_dim,
        "patch_size": patch_size,
        "lp_world_size": lp_world_size,
        "num_total_patches": num_total_patches,
        "patch_num_core": patch_num_core,
        "patch_num_overlap": patch_num_overlap,
        "core_start_patches": core_start,  # [K]
        "core_end_patches": core_end,  # [K]
        "overlap_start_patches": overlap_start,  # [K]
        "overlap_end_patches": overlap_end,  # [K]
        "latent_start": latent_start,  # [K]
        "latent_end": latent_end,  # [K]
        "partition_lengths": partition_lengths,  # [K]
        "max_length": max_length,
    }
    
    return sharded_latents, partition_info


def reconstruct_latents(
    gathered_latents: torch.Tensor,
    partition_info: Dict,
) -> torch.Tensor:
    """
    Reconstruct global latents from gathered LP worker outputs using position-aware weighted averaging.
    
    Implements Eq. 11-17 from the paper:
    - Δstart_k = αk * p_di - sk (front overlap length)
    - Δend_k = ek - βk * p_di (rear overlap length)
    - W(k)_j = j/Δstart_k           for 0 ≤ j < Δstart_k
             = 1                    for Δstart_k ≤ j < ℓk - Δend_k
             = (ℓk-j)/Δend_k        for ℓk - Δend_k ≤ j < ℓk
    - A_di(x) = Σ Ik(x) * W(k)_πk(x) * prediction_k_πk(x) (weighted accumulation)
    - Z_di(x) = Σ Ik(x) * W(k)_πk(x) (weight accumulation)
    - F(...) = A_di(x) / Z_di(x) (normalization)
    
    Args:
        gathered_latents: [K, B, C, T', H', W'] gathered from all GPUs (padded to same length)
        partition_info: Dict from shard_latents_for_lp
        
    Returns:
        reconstructed: [B, C, T, H, W] reconstructed global latent
    """
    if not partition_info.get("lp_enabled", False):
        return gathered_latents.squeeze(0)
    
    lp_world_size = partition_info["lp_world_size"]
    partition_dim = partition_info["partition_dim"]  # 0: T, 1: H, 2: W
    patch_size = partition_info["patch_size"]
    patch_dim_size = patch_size[partition_dim]
    
    core_start_patches = partition_info["core_start_patches"]  # [K]
    core_end_patches = partition_info["core_end_patches"]  # [K]
    latent_start = partition_info["latent_start"]  # [K]
    latent_end = partition_info["latent_end"]  # [K]
    partition_lengths = partition_info["partition_lengths"]  # [K]
    max_length = partition_info["max_length"]
    
    K, B, C = gathered_latents.shape[0], gathered_latents.shape[1], gathered_latents.shape[2]
    device = gathered_latents.device
    dtype = gathered_latents.dtype
    
    # Original full dimension size (actual range covered by partitions)
    orig_dim_size = torch.max(latent_end).item()
    
    # Determine output shape
    if partition_dim == 0:  # T dimension
        T, H, W = orig_dim_size, gathered_latents.shape[4], gathered_latents.shape[5]
        output_shape = (B, C, T, H, W)
    elif partition_dim == 1:  # H dimension
        T, H, W = gathered_latents.shape[3], orig_dim_size, gathered_latents.shape[5]
        output_shape = (B, C, T, H, W)
    else:  # W dimension
        T, H, W = gathered_latents.shape[3], gathered_latents.shape[4], orig_dim_size
        output_shape = (B, C, T, H, W)
    
    # Initialize accumulators (use float32 for numerical stability)
    weighted_sum = torch.zeros(output_shape, dtype=torch.float32, device=device)
    weight_sum = torch.zeros(output_shape, dtype=torch.float32, device=device)
    
    # Compute overlap lengths in latent space (Eq. 11)
    delta_start = core_start_patches * patch_dim_size - latent_start  # [K]
    delta_end = latent_end - core_end_patches * patch_dim_size  # [K]
    
    # Position indices for weight computation
    positions = torch.arange(max_length, device=device).float()  # [max_length]
    
    # Accumulate weighted predictions from each partition (Eq. 15-16)
    for k in range(lp_world_size):
        start_idx = latent_start[k].item()
        end_idx = latent_end[k].item()
        length = partition_lengths[k].item()
        ds = delta_start[k].item()
        de = delta_end[k].item()
        
        # Extract valid data for this partition (remove padding)
        if partition_dim == 0:
            pred_k = gathered_latents[k, :, :, :length, :, :]  # [B, C, length, H, W]
        elif partition_dim == 1:
            pred_k = gathered_latents[k, :, :, :, :length, :]  # [B, C, T, length, W]
        else:
            pred_k = gathered_latents[k, :, :, :, :, :length]  # [B, C, T, H, length]
        
        # Compute position-aware weights for this partition (Eq. 12)
        weights = torch.ones(length, dtype=torch.float32, device=device)
        
        if ds > 0:
            # Front overlap: W_j = j / Δstart_k for 0 ≤ j < Δstart_k
            front_len = min(int(ds), length)
            weights[:front_len] = positions[:front_len] / ds
        
        if de > 0:
            # Rear overlap: W_j = (ℓk - j) / Δend_k for ℓk - Δend_k ≤ j < ℓk
            rear_start = max(length - int(de), 0)
            rear_positions = positions[rear_start:length]
            weights[rear_start:length] = (length - rear_positions) / de
        
        # Expand weights for broadcasting
        if partition_dim == 0:
            weights_expanded = weights.view(1, 1, -1, 1, 1)  # [1, 1, length, 1, 1]
            weighted_sum[:, :, start_idx:end_idx, :, :] += (pred_k.float() * weights_expanded)
            weight_sum[:, :, start_idx:end_idx, :, :] += weights_expanded
        elif partition_dim == 1:
            weights_expanded = weights.view(1, 1, 1, -1, 1)  # [1, 1, 1, length, 1]
            weighted_sum[:, :, :, start_idx:end_idx, :] += (pred_k.float() * weights_expanded)
            weight_sum[:, :, :, start_idx:end_idx, :] += weights_expanded
        else:
            weights_expanded = weights.view(1, 1, 1, 1, -1)  # [1, 1, 1, 1, length]
            weighted_sum[:, :, :, :, start_idx:end_idx] += (pred_k.float() * weights_expanded)
            weight_sum[:, :, :, :, start_idx:end_idx] += weights_expanded
    
    # Normalize by weight sum (Eq. 17)
    weight_sum = torch.clamp(weight_sum, min=1e-6)
    reconstructed = weighted_sum / weight_sum
    
    return reconstructed.to(dtype)