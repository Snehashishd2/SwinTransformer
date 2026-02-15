# 🪟 Swin Transformer: Hierarchical Vision Transformer using Shifted Windows

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3.8+-3776ab?logo=python&logoColor=white" alt="Python">
</p>

A PyTorch implementation of the **Swin Transformer** architecture from the paper ["Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"](https://arxiv.org/abs/2103.14030) by Ze Liu et al. (Microsoft Research Asia).

## 📋 Table of Contents

- [Introduction](#-introduction)
- [Key Innovations](#-key-innovations)
- [Architecture Deep Dive](#-architecture-deep-dive)
  - [Overall Architecture](#overall-architecture)
  - [Patch Partitioning & Linear Embedding](#1-patch-partitioning--linear-embedding)
  - [Swin Transformer Block](#2-swin-transformer-block)
  - [Window-Based Self-Attention](#3-window-based-self-attention-w-msa)
  - [Shifted Window Self-Attention](#4-shifted-window-self-attention-sw-msa)
  - [Patch Merging](#5-patch-merging)
  - [Relative Position Bias](#6-relative-position-bias)
- [Computational Complexity Analysis](#-computational-complexity-analysis)
- [Implementation Details](#-implementation-details)
- [Model Variants](#-model-variants)
- [Usage](#-usage)
- [Results](#-results)
- [References](#-references)

---

## 🎯 Introduction

The **Swin Transformer** (Shifted Window Transformer) is a breakthrough architecture that serves as a **general-purpose backbone** for computer vision tasks. It addresses the key limitations of the original Vision Transformer (ViT):

| Challenge | ViT | Swin Transformer |
|-----------|-----|------------------|
| **Computational Complexity** | O((HW)²) - Quadratic | O(HW) - Linear |
| **Multi-scale Features** | Single-scale tokens | Hierarchical feature maps |
| **High Resolution** | Prohibitively expensive | Efficient at any resolution |
| **Dense Prediction Tasks** | Requires modifications | Native support |

### Why Swin Transformer?

```
Traditional ViT:     [Image] → [Flat Patches] → [Global Attention] → [Classification]
                                    ↓
                              O(N²) complexity
                              No hierarchical features
                              
Swin Transformer:    [Image] → [Hierarchical Stages] → [Local + Shifted Windows] → [Any Task]
                                    ↓
                              O(N) complexity
                              Multi-scale features
                              Works for detection, segmentation, etc.
```

---

## 🔑 Key Innovations

### 1. **Window-Based Self-Attention**
Instead of computing global self-attention across all patches (O(N²)), Swin computes attention **within local windows** of fixed size M×M (typically 7×7), reducing complexity to **O(N)**.

### 2. **Shifted Window Mechanism**
To enable **cross-window connections** without losing efficiency, consecutive transformer blocks alternate between:
- **Regular windows**: Standard non-overlapping partition
- **Shifted windows**: Windows shifted by (M/2, M/2) pixels

### 3. **Hierarchical Feature Maps**
Like CNNs, Swin builds a **feature pyramid** through progressive downsampling:
- Stage 1: H/4 × W/4 resolution
- Stage 2: H/8 × W/8 resolution  
- Stage 3: H/16 × W/16 resolution
- Stage 4: H/32 × W/32 resolution

### 4. **Relative Position Bias**
Instead of absolute position embeddings, Swin uses **learnable relative position bias** added to attention logits, enabling better generalization across different image sizes.

---

## 🏗 Architecture Deep Dive

### Overall Architecture

```
Input Image (H × W × 3)
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│  STAGE 1                                                                       │
│  ┌─────────────────────┐    ┌─────────────────────────────────────────────┐  │
│  │   Patch Partition   │───▶│        Swin Transformer Blocks × 2         │  │
│  │   4×4 patches       │    │   (W-MSA → SW-MSA)                          │  │
│  │   + Linear Embed    │    │   Output: H/4 × W/4 × C                     │  │
│  └─────────────────────┘    └─────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│  STAGE 2                                                                       │
│  ┌─────────────────────┐    ┌─────────────────────────────────────────────┐  │
│  │   Patch Merging     │───▶│        Swin Transformer Blocks × 2         │  │
│  │   2×2 → concat      │    │   (W-MSA → SW-MSA)                          │  │
│  │   4C → 2C project   │    │   Output: H/8 × W/8 × 2C                    │  │
│  └─────────────────────┘    └─────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│  STAGE 3                                                                       │
│  ┌─────────────────────┐    ┌─────────────────────────────────────────────┐  │
│  │   Patch Merging     │───▶│        Swin Transformer Blocks × 6         │  │
│  │   2×2 → concat      │    │   (W-MSA → SW-MSA) × 3                      │  │
│  │   8C → 4C project   │    │   Output: H/16 × W/16 × 4C                  │  │
│  └─────────────────────┘    └─────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│  STAGE 4                                                                       │
│  ┌─────────────────────┐    ┌─────────────────────────────────────────────┐  │
│  │   Patch Merging     │───▶│        Swin Transformer Blocks × 2         │  │
│  │   2×2 → concat      │    │   (W-MSA → SW-MSA)                          │  │
│  │   16C → 8C project  │    │   Output: H/32 × W/32 × 8C                  │  │
│  └─────────────────────┘    └─────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
   [Global Avg Pool] → [Classification Head] → Output
```

---

### 1. Patch Partitioning & Linear Embedding

The first step converts the input image into a sequence of patch tokens:

```python
class PatchEmbed(nn.Module):
    """
    Splits image into non-overlapping patches and projects to embedding dimension.
    
    For a 224×224 RGB image with patch_size=4:
    - Input:  (B, 3, 224, 224)
    - Output: (B, 56*56, 96) = (B, 3136, 96)
    
    Each 4×4×3 = 48 dimensional patch is projected to C=96 dimensions.
    """
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # Conv2d with kernel_size=stride=patch_size acts as patch embedding
        self.proj = nn.Conv2d(
            in_chans, embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        x = self.norm(x)
        return x
```

**Mathematical Formulation:**

```
Input:           I ∈ ℝ^(H × W × 3)
Patch Size:      P = 4
Number of Patches: N = (H/P) × (W/P) = H/4 × W/4

Step 1 - Partition:
    Each patch p_i ∈ ℝ^(P × P × 3) = ℝ^48

Step 2 - Flatten & Project:
    Flatten:     p_i → v_i ∈ ℝ^48
    Project:     z_i = W_embed · v_i + b_embed,  where W_embed ∈ ℝ^(C × 48)
    
Output:          Z ∈ ℝ^(N × C)
```

---

### 2. Swin Transformer Block

Each Swin block consists of two sequential sub-blocks with residual connections:

```python
class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer Block with Window/Shifted-Window attention.
    
    Architecture:
        x ──┬──▶ LN ──▶ W-MSA/SW-MSA ──┬──▶ + ──┬──▶ LN ──▶ MLP ──┬──▶ + ──▶ output
            │                          │       │                  │
            └──────────────────────────┘       └──────────────────┘
                    (residual)                      (residual)
    """
    def __init__(self, dim, num_heads, window_size=7, shift_size=0, 
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        # Layer Norm before attention
        self.norm1 = nn.LayerNorm(dim)
        
        # Window-based Multi-head Self Attention
        self.attn = WindowAttention(
            dim, window_size=(window_size, window_size), 
            num_heads=num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop
        )
        
        # Layer Norm before MLP
        self.norm2 = nn.LayerNorm(dim)
        
        # MLP with GELU activation
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)
        
        # Attention mask for shifted windows (computed once)
        if self.shift_size > 0:
            self.register_buffer("attn_mask", self._compute_attn_mask())
        else:
            self.attn_mask = None
    
    def forward(self, x, H, W):
        B, L, C = x.shape
        shortcut = x
        
        # Reshape to 2D feature map for window operations
        x = x.view(B, H, W, C)
        
        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
        
        # Partition into windows
        x_windows = window_partition(shifted_x, self.window_size)  # (num_windows*B, M, M, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        
        # Window attention (W-MSA or SW-MSA)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)
        
        # Merge windows back
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        
        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        
        x = x.view(B, H * W, C)
        
        # First residual connection
        x = shortcut + x
        
        # MLP block with second residual
        x = x + self.mlp(self.norm2(x))
        
        return x
```

**Mathematical Formulation:**

```
Input: z^(l-1) ∈ ℝ^(N × C)

Sub-block 1 (Window Attention):
    ẑ^l = W-MSA(LN(z^(l-1))) + z^(l-1)
    
Sub-block 2 (MLP):
    z^l = MLP(LN(ẑ^l)) + ẑ^l

Where:
    - LN = Layer Normalization
    - W-MSA = Window Multi-head Self-Attention  
    - MLP = 2-layer FFN with GELU: Linear(C → 4C) → GELU → Linear(4C → C)
```

---

### 3. Window-Based Self-Attention (W-MSA)

The core attention mechanism operates **within local windows**:

```python
def window_partition(x, window_size):
    """
    Partition feature map into non-overlapping windows.
    
    Args:
        x: (B, H, W, C) - Input feature map
        window_size: M - Size of each window
        
    Returns:
        windows: (num_windows*B, M, M, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Reverse window partition - merge windows back to feature map.
    
    Args:
        windows: (num_windows*B, M, M, C)
        window_size: M
        H, W: Original feature map dimensions
        
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """
    Window-based Multi-head Self Attention with relative position bias.
    
    For a 7×7 window:
        - M² = 49 tokens per window
        - Attention matrix: 49 × 49 per head
        - Relative position table: (2M-1)² = 13² = 169 entries
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (M, M)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        # Relative position bias table: B̂ ∈ ℝ^((2M-1)² × num_heads)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        
        # Precompute relative position index for each token pair
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # (2, M, M)
        coords_flatten = torch.flatten(coords, 1)  # (2, M²)
        
        # Relative coordinates: coords_i - coords_j
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, M², M²)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (M², M², 2)
        
        # Shift to start from 0
        relative_coords[:, :, 0] += self.window_size[0] - 1  # Δh ∈ [0, 2M-2]
        relative_coords[:, :, 1] += self.window_size[1] - 1  # Δw ∈ [0, 2M-2]
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        
        # Flatten to 1D index
        relative_position_index = relative_coords.sum(-1)  # (M², M²)
        self.register_buffer("relative_position_index", relative_position_index)
        
        # Linear projections for Q, K, V
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        # Initialize bias table with truncated normal
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        
    def forward(self, x, mask=None):
        """
        Args:
            x: (num_windows*B, M², C) - Flattened windows
            mask: (num_windows, M², M²) or None - Attention mask for SW-MSA
        """
        B_, N, C = x.shape  # N = M² tokens per window
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B_, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))  # (B_, num_heads, N, N)
        
        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1
        )  # (M², M², num_heads)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        
        # Apply attention mask (for shifted windows)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)  # Broadcast mask
            attn = attn.view(-1, self.num_heads, N, N)
        
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x
```

**Attention Computation:**

```
For each window with M² tokens:

Query/Key/Value projection:
    Q = X · W_Q,  K = X · W_K,  V = X · W_V
    where X ∈ ℝ^(M² × C), W_Q, W_K, W_V ∈ ℝ^(C × C)

Attention with relative position bias:
    Attention(Q, K, V) = Softmax(QK^T / √d + B) · V
    
    where:
    - QK^T ∈ ℝ^(M² × M²) is the attention score matrix
    - B ∈ ℝ^(M² × M²) is the relative position bias
    - B[i,j] = B̂[Δh, Δw] where (Δh, Δw) is relative position of token j to token i
```

---

### 4. Shifted Window Self-Attention (SW-MSA)

To enable **cross-window connections**, consecutive layers alternate window partitions:

```python
def _compute_attn_mask(self, H, W):
    """
    Compute attention mask for shifted window self-attention.
    
    After cyclic shift, some windows contain patches from different 
    original windows. The mask ensures patches only attend within
    their original window region.
    
    Example for 8×8 feature map with M=4, shift=2:
    
    Before shift (regular windows):     After shift (mixed regions):
    ┌───┬───┐                           ┌───┬───┬───┐
    │ 0 │ 1 │                           │ 3 │ 3 │ 2 │  ← Region IDs
    ├───┼───┤                           ├───┼───┼───┤
    │ 2 │ 3 │                           │ 1 │ 1 │ 0 │
    └───┴───┘                           ├───┼───┼───┤
                                        │ 1 │ 1 │ 0 │
                                        └───┴───┴───┘
    
    Mask: -inf for cross-region attention, 0 for same-region
    """
    img_mask = torch.zeros((1, H, W, 1))
    
    # Define regions for masking
    h_slices = (
        slice(0, -self.window_size),
        slice(-self.window_size, -self.shift_size),
        slice(-self.shift_size, None)
    )
    w_slices = (
        slice(0, -self.window_size),
        slice(-self.window_size, -self.shift_size),
        slice(-self.shift_size, None)
    )
    
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    
    # Partition mask into windows
    mask_windows = window_partition(img_mask, self.window_size)
    mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
    
    # Create attention mask
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
    attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))
    
    return attn_mask
```

**Shifted Window Mechanism:**

```
Layer l (Regular W-MSA):
┌─────┬─────┬─────┬─────┐
│  W₁ │  W₂ │  W₃ │  W₄ │    Attention computed
├─────┼─────┼─────┼─────┤    within each window
│  W₅ │  W₆ │  W₇ │  W₈ │    
├─────┼─────┼─────┼─────┤    No cross-window
│  W₉ │ W₁₀ │ W₁₁ │ W₁₂ │    connections
├─────┼─────┼─────┼─────┤
│ W₁₃ │ W₁₄ │ W₁₅ │ W₁₆ │
└─────┴─────┴─────┴─────┘

        ↓ Shift by (M/2, M/2)

Layer l+1 (Shifted SW-MSA):
    ┌─────┬─────┬─────┬─────┐
    │     │     │     │     │    Windows now span
    │  ┌──┼──┬──┼──┬──┼──┐  │    previous boundaries!
    │  │  │  │  │  │  │  │  │    
    ├──┼──┼──┼──┼──┼──┼──┼──┤    Cross-window info
    │  │  │  │  │  │  │  │  │    flows through shifted
    │  └──┼──┴──┼──┴──┼──┘  │    window attention
    │     │     │     │     │
    └─────┴─────┴─────┴─────┘

Result: After 2 consecutive blocks, information propagates
        across all neighboring windows!
```

---

### 5. Patch Merging

Patch merging reduces spatial resolution while increasing channel dimension:

```python
class PatchMerging(nn.Module):
    """
    Patch Merging Layer - Analogous to strided convolution or pooling.
    
    Takes 2×2 neighboring patches and merges them:
    1. Concatenate 4 patches along channel dimension: C → 4C
    2. Linear projection to reduce: 4C → 2C
    
    Effect:
    - Spatial: H×W → H/2 × W/2
    - Channels: C → 2C
    """
    def __init__(self, input_resolution, dim):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        
        # Linear projection: 4C → 2C
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, H*W, C)
        Returns:
            x: (B, H/2*W/2, 2C)
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "Input size mismatch"
        assert H % 2 == 0 and W % 2 == 0, "H and W must be even"
        
        x = x.view(B, H, W, C)
        
        # Sample every other patch in checkerboard pattern
        x0 = x[:, 0::2, 0::2, :]  # Top-left
        x1 = x[:, 1::2, 0::2, :]  # Bottom-left  
        x2 = x[:, 0::2, 1::2, :]  # Top-right
        x3 = x[:, 1::2, 1::2, :]  # Bottom-right
        
        # Concatenate along channel dimension
        x = torch.cat([x0, x1, x2, x3], dim=-1)  # (B, H/2, W/2, 4C)
        x = x.view(B, -1, 4 * C)  # (B, H/2*W/2, 4C)
        
        # Normalize and project
        x = self.norm(x)
        x = self.reduction(x)  # (B, H/2*W/2, 2C)
        
        return x
```

**Visualization:**

```
Before Merging (H/4 × W/4 × C):
┌─────┬─────┬─────┬─────┐
│ P₁  │ P₂  │ P₃  │ P₄  │
│ (C) │ (C) │ (C) │ (C) │
├─────┼─────┼─────┼─────┤
│ P₅  │ P₆  │ P₇  │ P₈  │
│ (C) │ (C) │ (C) │ (C) │
├─────┼─────┼─────┼─────┤
│ P₉  │ P₁₀ │ P₁₁ │ P₁₂ │
│ (C) │ (C) │ (C) │ (C) │
├─────┼─────┼─────┼─────┤
│ P₁₃ │ P₁₄ │ P₁₅ │ P₁₆ │
│ (C) │ (C) │ (C) │ (C) │
└─────┴─────┴─────┴─────┘

Step 1 - Group 2×2:
┌───────────┬───────────┐
│ P₁,P₂     │ P₃,P₄     │
│ P₅,P₆     │ P₇,P₈     │
├───────────┼───────────┤
│ P₉,P₁₀    │ P₁₁,P₁₂   │
│ P₁₃,P₁₄   │ P₁₅,P₁₆   │
└───────────┴───────────┘

Step 2 - Concat (4C) & Project (2C):

After Merging (H/8 × W/8 × 2C):
┌───────────┬───────────┐
│    M₁     │    M₂     │
│   (2C)    │   (2C)    │
├───────────┼───────────┤
│    M₃     │    M₄     │
│   (2C)    │   (2C)    │
└───────────┴───────────┘
```

---

### 6. Relative Position Bias

Instead of absolute position embeddings, Swin uses learnable relative position bias:

```python
# Relative position bias parameterization
class RelativePositionBias:
    """
    For window size M×M:
    - Relative positions: Δh, Δw ∈ {-(M-1), ..., 0, ..., (M-1)}
    - Total unique positions: (2M-1)² 
    - For M=7: 13² = 169 entries in bias table
    
    The bias B̂ ∈ ℝ^((2M-1)² × num_heads) is shared across all windows.
    
    Key benefits over absolute position:
    1. Translation equivariance - same relative position → same bias
    2. Parameter efficient - (2M-1)² << M⁴ (full pairwise)
    3. Resolution flexibility - can interpolate for different sizes
    """
```

**Mathematical Details:**

```
Relative Position Bias Matrix B:

For tokens at positions (h_i, w_i) and (h_j, w_j):
    Δh = h_j - h_i  ∈ {-(M-1), ..., (M-1)}
    Δw = w_j - w_i  ∈ {-(M-1), ..., (M-1)}

Bias lookup:
    B[i,j] = B̂[Δh + (M-1), Δw + (M-1)]
    
    where B̂ ∈ ℝ^((2M-1) × (2M-1) × num_heads) is the learnable table.

Example for 3×3 window (M=3):
    Relative position indices (from center):
    
    ┌──────────┬──────────┬──────────┐
    │ (-1,-1)  │ (-1, 0)  │ (-1,+1)  │
    │   ↖      │   ↑      │   ↗      │
    ├──────────┼──────────┼──────────┤
    │ ( 0,-1)  │ ( 0, 0)  │ ( 0,+1)  │
    │   ←      │ center   │   →      │
    ├──────────┼──────────┼──────────┤
    │ (+1,-1)  │ (+1, 0)  │ (+1,+1)  │
    │   ↙      │   ↓      │   ↘      │
    └──────────┴──────────┴──────────┘
    
    Bias table size: (2×3-1)² = 5² = 25 per head
```

---

## 📊 Computational Complexity Analysis

The key innovation of Swin is reducing attention complexity from **quadratic to linear**:

### Global Self-Attention (ViT)

```
Number of patches: N = (H/P) × (W/P)

Attention computation:
    Q, K ∈ ℝ^(N × d)
    Attention matrix = Q · K^T ∈ ℝ^(N × N)
    
Complexity: O(N²) = O((HW/P²)²) = O((HW)²/P⁴)

For 224×224 image with P=16:
    N = 14 × 14 = 196 patches
    Attention matrix: 196 × 196 = 38,416 elements per head
    
For 1024×1024 image:
    N = 64 × 64 = 4,096 patches  
    Attention matrix: 4,096 × 4,096 = 16,777,216 elements! 💥
```

### Window Self-Attention (Swin)

```
Window size: M × M patches
Number of windows: (H/P/M) × (W/P/M)

Per-window attention:
    M² tokens → Attention matrix: M² × M² = M⁴
    
Total complexity:
    O(M⁴) × (HW/P²/M²) = O(M² × HW/P²) = O(HW)  ✨

For 224×224 image with P=4, M=7:
    Patches: 56 × 56 = 3,136
    Windows: 8 × 8 = 64
    Per-window attention: 49 × 49 = 2,401 elements
    Total attention: 64 × 2,401 = 153,664 elements
    
For 1024×1024 image:
    Patches: 256 × 256 = 65,536
    Windows: 37 × 37 ≈ 1,369
    Per-window attention: 49 × 49 = 2,401 elements
    Total attention: 1,369 × 2,401 ≈ 3,286,769 elements
    
    Scaling: 1024²/224² ≈ 21× image size → 21× attention (linear!) ✨
```

### Complexity Comparison Table

| Resolution | ViT (O(N²)) | Swin (O(N)) | Speedup |
|------------|-------------|-------------|---------|
| 224×224 | 38.4K | 153.6K | - |
| 384×384 | 284K | 452K | - |
| 512×512 | 1.0M | 804K | 1.3× |
| 1024×1024 | 16.8M | 3.3M | 5.1× |
| 2048×2048 | 268M | 13.1M | 20.5× |

---

## 🔧 Implementation Details

### Complete Swin Transformer

```python
class SwinTransformer(nn.Module):
    """
    Swin Transformer - A PyTorch Implementation
    
    Args:
        img_size: Input image size (default: 224)
        patch_size: Patch size (default: 4)
        in_chans: Number of input channels (default: 3)
        num_classes: Number of classes for classification (default: 1000)
        embed_dim: Base embedding dimension C (default: 96)
        depths: Number of blocks in each stage (default: [2, 2, 6, 2])
        num_heads: Number of attention heads in each stage (default: [3, 6, 12, 24])
        window_size: Window size M (default: 7)
        mlp_ratio: MLP hidden dim ratio (default: 4)
        qkv_bias: Add bias to QKV projection (default: True)
        drop_rate: Dropout rate (default: 0)
        attn_drop_rate: Attention dropout rate (default: 0)
        drop_path_rate: Stochastic depth rate (default: 0.1)
    """
    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        num_classes=1000,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4.,
        qkv_bias=True,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.1,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        
        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size,
            in_chans=in_chans, embed_dim=embed_dim
        )
        patches_resolution = [img_size // patch_size, img_size // patch_size]
        
        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        # Build stages
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                input_resolution=(
                    patches_resolution[0] // (2 ** i_layer),
                    patches_resolution[1] // (2 ** i_layer)
                ),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
            )
            self.layers.append(layer)
        
        # Classification head
        self.norm = nn.LayerNorm(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward_features(self, x):
        x = self.patch_embed(x)
        
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x)
        x = self.avgpool(x.transpose(1, 2))
        x = torch.flatten(x, 1)
        
        return x
    
    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x
```

## 🚀 Usage

### Installation

```bash
git clone https://github.com/your-username/swin-transformer.git
cd swin-transformer
pip install -r requirements.txt
```

### Training

```python
import torch
from swin_transformer import SwinTransformer

# Create model
model = SwinTransformer(
    img_size=224,
    patch_size=4,
    num_classes=1000,
    embed_dim=96,
    depths=[2, 2, 6, 2],
    num_heads=[3, 6, 12, 24],
    window_size=7,
)

# Forward pass
x = torch.randn(1, 3, 224, 224)
output = model(x)  # (1, 1000)
print(f"Output shape: {output.shape}")
```

### Inference

```python
from PIL import Image
from torchvision import transforms

# Load and preprocess image
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225]),
])

image = Image.open("image.jpg")
x = transform(image).unsqueeze(0)

# Inference
model.eval()
with torch.no_grad():
    logits = model(x)
    pred = logits.argmax(dim=1)
```


---

## 📚 References

```bibtex
@inproceedings{liu2021swin,
  title={Swin Transformer: Hierarchical Vision Transformer using Shifted Windows},
  author={Liu, Ze and Lin, Yutong and Cao, Yue and Hu, Han and Wei, Yixuan and Zhang, Zheng and Lin, Stephen and Guo, Baining},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={10012--10022},
  year={2021}
}
```
---
### Additional Resources

- [Original Paper](https://arxiv.org/abs/2103.14030)
- [Official Microsoft Implementation](https://github.com/microsoft/Swin-Transformer)
---

<p align="center">
  Made with ❤️ for the Computer Vision community
</p>
