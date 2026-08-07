# Code from: https://github.com/JinyangMarkLiu/JPDVT

import math
import torch
import torch.nn as nn
import numpy as np

from timm.layers.mlp import Mlp
from timm.layers.attention import Attention
from timm.layers.patch_embed import PatchEmbed



def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


# Sine/Cosine Positional Embedding Functions
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool=False, extra_tokens: int=0) -> np.ndarray:
    """
    Args:
        ebbed_dim (int): Size of the embedding dimension
        grid_size (int): Size of the grid height and width
    
    return:
        pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid: np.ndarray)-> np.ndarray:
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    """
    Args:
        embed_dim (int): output dimension for each position
        pos (np.ndarray): a 1D array of positions to be encoded: size (M,)
    out: 
        emb (np.ndarray) as (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#  Embedding Layer for Timesteps
class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    
    def __init__(self, hidden_size: int, frequency_embedding_size: int=256) -> None:
        super().__init__()
        
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        
    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int=10_000) -> torch.Tensor:
        """
        Create sinusoidal timestep embeddings.
        
        Args:
            t (torch.Tensor): a 1-D Tensor of N indices, one per batch element These may be fractional.                          
            dim (int): the dimension of the output.
            max_period (int): controls the minimum frequency of the embeddings.
        Returns: 
            embedding (torch.Tensor): A (N, D) Tensor of positional embeddings.
        """
        
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
    

#  Core DiT Model  
class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    
    def __init__(self, hidden_size: int, num_heads: int , mlp_ratio: float=4.0, **block_kwargs):
        super().__init__()

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.attention = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0) # type: ignore
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attention(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size: int=255,
        patch_size: int=2,
        in_channels: int=3,
        hidden_size: int=1152,
        depth: int=28,
        num_heads: int=16,
        mlp_ratio: float=4.0,
        learn_sigma: bool=False,
    ) -> None:
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.learn_sigma = learn_sigma

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        
        # Will use fixed sin-cos embedding:
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        out_dim = patch_size ** 2 * self.out_channels
        self.time_emb_in = nn.Linear(8, 768)
        self.time_emb_out1 = nn.Linear(out_dim, 64)
        self.time_emb_out_silu = nn.SiLU()
        self.time_emb_out2 = nn.Linear(64, 8)

        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0) # type: ignore

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02) # type: ignore
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02) # type: ignore
        nn.init.normal_(self.time_emb_in.weight, std=0.02)
        nn.init.normal_(self.time_emb_out1.weight, std=0.02)
        nn.init.normal_(self.time_emb_out2.weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0) # type: ignore
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)   # type: ignore

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)  # type: ignore
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)    # type: ignore
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))      # type: ignore
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p)) # type: ignore
        return imgs

    def forward(self, x: torch.Tensor, t: torch.Tensor, time_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of DiT.
            x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
            t: (N,) tensor of diffusion timesteps
            y: (N,) tensor of class labels
        """
        
        # 1.Embedding
        time_emb = self.time_emb_in(time_emb)
        x = self.x_embedder(x) + time_emb + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(t)                              # (N, D)
        c = t                                               # (N, D)
        
        # 2. Transformer
        for block in self.blocks:
            x = block(x, c)                                 # (N, T, D)
        x = self.final_layer(x, c)                          # (N, T, patch_size ** 2 * out_channels)
        
        # 3. Time Emb
        time_emb = self.time_emb_out1(x)
        time_emb = self.time_emb_out_silu(time_emb)
        time_emb = self.time_emb_out2(time_emb)
        
        # 4. Unpatchify
        x = self.unpatchify(x)                              # (N, out_channels, H, W)

        return x, time_emb




class Diffusion():
    def __init__(self, num_timesteps: int, device: torch.device) -> None:
        self.num_timesteps = num_timesteps
        
        scale = 1000.0 / num_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device, dtype=torch.float32)
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        
    def extract(self, arr: torch.Tensor, timesteps: torch.Tensor, broadcast_shape) -> torch.Tensor:
        result = arr.gather(0, timesteps)
        while len(result.shape) < len(broadcast_shape):
            result = result.unsqueeze(-1)
        return result.expand(broadcast_shape)
    
    def diffuse(self, x: torch.Tensor, t: torch.Tensor)-> torch.Tensor:
        x_noise = torch.randn_like(x)
        sqrt_alphas_cumprod = self.extract(self.sqrt_alphas_cumprod, t, x.shape)
        sqrt_one_minus_alphas_cumprod = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)

        x_diffused = sqrt_alphas_cumprod * x + sqrt_one_minus_alphas_cumprod * x_noise
        return x_diffused.to(torch.float32)


#  DiT Configs  
def build_PuzzleSolver(name: str, **kwargs) -> nn.Module:
    if name == "DiT-XL/2":
        return DiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)
    if name == "DiT-XL/4":
        return DiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)
    if name == "DiT-XL/8":
        return DiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

    if name == "DiT-L/2":
        return DiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)
    if name == "DiT-L/4":
        return DiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)
    if name == "DiT-L/8":
         return DiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

    if name == "DiT-B/2":
        return DiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)
    if name == "DiT-B/4":
        return DiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)
    if name == "DiT-B/8":
        return DiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

    if name == "DiT-S/2":
        return DiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)
    if name == "DiT-S/4":
        return DiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)
    if name == "DiT-S/8":
        return DiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)

    if name == "JPDVT":
        return DiT(depth=12, hidden_size=768, patch_size=16, num_heads=12, **kwargs)
    if name == "JPDVT-S":
        return DiT(depth=12, hidden_size=768, patch_size=32, num_heads=12, **kwargs)
    if name == "JPDVT-T":
        return DiT(depth=12, hidden_size=768, patch_size=64, num_heads=12, **kwargs)

    raise ValueError(f"Model of type {name} not Supported!")