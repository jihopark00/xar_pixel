"""
XARPixel: xAR model adapted for pixel-space training with PatchifyVAE.

This module provides xAR variants that work directly in pixel space,
using PatchifyVAE for image tokenization instead of a pretrained VAE.
"""

from functools import partial

import numpy as np
import scipy.stats as stats
import math
import torch
import torch.nn as nn
from timm.layers import SwiGLU
from timm.models.vision_transformer import DropPath
from typing import Optional
import torch.nn.functional as F
from .rope import VisionRotaryEmbeddingFast
from .flow import SILoss
import models.sampler as sampler
from scipy.stats import norm


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """Create sinusoidal timestep embeddings."""
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps: float = 1e-6, weight=False):
        super().__init__()
        self.eps = eps
        if weight:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.weight = None

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        if self.weight is None:
            return output
        else:
            return output * self.weight


class Attention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
            seq_len: int = 256,
            clusters: int = 4,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim, weight=True) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, weight=True) if qk_norm else nn.Identity()
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        half_head_dim = dim // num_heads // 2
        hw_seq_len = int(math.sqrt(seq_len))
        self.rope = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            clusters=clusters,
        )
        self.k = None
        self.v = None

    def forward(self, x: torch.Tensor, mask, update_cache=True, scale_index=None) -> torch.Tensor:
        B, N, C = x.shape
        if self.training:
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q = self.q_norm(q)
            k = self.k_norm(k)
            q = self.rope(q)
            k = self.rope(k)
            x = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.attn_drop if self.training else 0.,
            )
            x = x.transpose(1, 2).reshape(B, N, C)
        else:
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q = self.q_norm(q)
            k = self.k_norm(k)
            q = self.rope(q, scale_index)
            k = self.rope(k, scale_index)
            if self.k is not None:
                k, v = torch.cat([self.k[:k.shape[0]], k], dim=2), torch.cat([self.v[:k.shape[0]], v], dim=2)
            if update_cache:
                self.k, self.v = k[:, :, :-self.tokens_per_cluster], v[:, :, :-self.tokens_per_cluster]
            if update_cache:
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).permute(0, 2, 1, 3).reshape(B, N, C)
            else:
                x = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            init_values: Optional[float] = None,
            drop_path: float = 0.,
            act_layer: nn.Module = nn.GELU,
            norm_layer: nn.Module = nn.LayerNorm,
            mlp_layer: nn.Module = SwiGLU,
            seq_len: int = 256,
            tokens_per_cluster: int = 64,
            clusters: int = 4,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim, weight=True)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            seq_len=seq_len,
            clusters=clusters,
        )
        self.attn.tokens_per_cluster = tokens_per_cluster
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = RMSNorm(dim, weight=True)
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio * 2 / 3.),
            act_layer=act_layer,
            drop=proj_drop
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.ada_lin = nn.Sequential(nn.SiLU(inplace=False), nn.Linear(dim, 6 * dim))
        self.dim = dim
        self.tokens_per_cluster = tokens_per_cluster

    def forward(self, x: torch.Tensor, condition, mask, update_cache=True, scale_index=None) -> torch.Tensor:
        num_scales = condition.shape[0] // x.shape[0]
        condition = self.ada_lin(condition).view(-1, 1, 6, self.dim).chunk(num_scales, dim=0)
        condition = torch.cat([condition[i].repeat(1, self.tokens_per_cluster, 1, 1) for i in range(num_scales)], dim=1)
        gamma1, gamma2, scale1, scale2, shift1, shift2 = condition.unbind(2)
        x = x + self.drop_path1(
            self.attn(self.norm1(x).mul(scale1.add(1)).add_(shift1), mask, update_cache=update_cache,
                      scale_index=scale_index).mul_(gamma1))
        x = x + self.drop_path2(self.mlp(self.norm2(x).mul(scale2.add(1)).add_(shift2)).mul_(gamma2))
        return x


class XARPixel(nn.Module):
    """
    xAR model for pixel-space autoregressive image generation.

    This model works with PatchifyVAE which converts images to patch tokens.
    For a 256x256 image with patch_size=16, the input becomes (B, 768, 16, 16).
    """

    def __init__(
            self,
            img_size=256,
            patch_size=16,
            vae_stride=16,
            encoder_embed_dim=768,
            encoder_depth=8,
            encoder_num_heads=12,
            decoder_embed_dim=768,
            decoder_depth=8,
            decoder_num_heads=12,
            mlp_ratio=4.,
            norm_layer=nn.LayerNorm,
            vae_embed_dim=768,
            label_drop_prob=0.1,
            class_num=1000,
            attn_dropout=0.,
            proj_dropout=0.,
            clusters=4,
            x_pred=False,
            t_eps=0.05,
            qk_norm=False,
            P_mean=0.0,
            P_std=1.0,
            bottleneck_dim=128,
            **kwargs
    ):
        super().__init__()

        self.x_pred = x_pred
        self.t_eps = t_eps
        self.qk_norm = qk_norm
        self.P_mean = P_mean
        self.P_std = P_std
        self.bottleneck_dim = bottleneck_dim

        # --------------------------------------------------------------------------
        # VAE and patchify specifics
        self.vae_embed_dim = vae_embed_dim  # 768 for pixel (3*16*16)
        self.img_size = img_size
        self.vae_stride = vae_stride
        self.patch_size = patch_size

        # Sequence dimensions: for 256x256 with patch_size=16, we get 16x16=256 tokens
        self.seq_h = self.seq_w = img_size // vae_stride
        self.seq_len = self.seq_h * self.seq_w

        # Validate clusters is a perfect square
        sqrt_clusters = int(np.sqrt(clusters))
        if sqrt_clusters * sqrt_clusters != clusters:
            raise ValueError(f"clusters must be a perfect square (1, 4, 9, 16, ...), got {clusters}")

        # Validate seq_len is divisible by clusters
        if self.seq_len % clusters != 0:
            raise ValueError(f"seq_len ({self.seq_len}) must be divisible by clusters ({clusters})")

        self.cluster_h, self.cluster_w = sqrt_clusters, sqrt_clusters
        self.clusters = clusters
        self.tokens_per_cluster = self.seq_len // clusters

        # --------------------------------------------------------------------------
        # Class Embedding
        self.num_classes = class_num
        self.class_emb = nn.Embedding(class_num + 1, encoder_embed_dim)  # +1 for unconditional
        self.label_drop_prob = label_drop_prob
        self.time_embed = TimestepEmbedder(encoder_embed_dim)

        # --------------------------------------------------------------------------
        # Encoder specifics (Bottleneck embedding like JiT)
        self.z_proj = nn.Sequential(
            nn.Linear(self.vae_embed_dim, bottleneck_dim, bias=False),  # compress
            nn.Linear(bottleneck_dim, encoder_embed_dim, bias=True),    # expand
        )
        self.z_proj_ln = RMSNorm(encoder_embed_dim, weight=True)
        self.mask_ratio_generator = stats.truncnorm((0.7 - 1.0) / 0.25, 0, loc=1.0, scale=0.25)
        self.encoder_pos_embed_learned = nn.Parameter(torch.zeros(1, self.seq_len, encoder_embed_dim))

        self.encoder_blocks = nn.ModuleList([
            Block(encoder_embed_dim, encoder_num_heads, mlp_ratio, qkv_bias=True, qk_norm=qk_norm,
                  norm_layer=norm_layer, proj_drop=proj_dropout, attn_drop=attn_dropout,
                  seq_len=self.seq_len, tokens_per_cluster=self.tokens_per_cluster,
                  clusters=self.clusters)
            for _ in range(encoder_depth)])
        self.encoder_norm = RMSNorm(encoder_embed_dim, weight=True)

        # --------------------------------------------------------------------------
        # Decoder specifics
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)
        self.decoder_pos_embed_learned = nn.Parameter(torch.zeros(1, self.seq_len, decoder_embed_dim))

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_norm=qk_norm,
                  norm_layer=norm_layer, proj_drop=proj_dropout, attn_drop=attn_dropout,
                  seq_len=self.seq_len, tokens_per_cluster=self.tokens_per_cluster,
                  clusters=self.clusters)
            for _ in range(decoder_depth)])

        self.decoder_norm = RMSNorm(decoder_embed_dim, weight=True)
        self.pred = nn.Linear(decoder_embed_dim, self.vae_embed_dim)
        self.initialize_weights()

        # --------------------------------------------------------------------------
        # Flow Loss
        self.flow_loss_fn = SILoss()

        # Build causal attention mask for AR generation
        attention_mask = []
        start = 0
        total_length = self.seq_len
        for pz in range(clusters):
            start += self.seq_len // clusters
            attention_mask.append(torch.cat([
                torch.ones((self.seq_len // clusters, start)),
                torch.zeros((self.seq_len // clusters, total_length - start))
            ], dim=-1))
        attention_mask = torch.cat(attention_mask, dim=0)
        attention_mask = torch.where(attention_mask == 0, -torch.inf, attention_mask)
        attention_mask = torch.where(attention_mask == 1, 0, attention_mask)
        attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
        self.register_buffer('mask', attention_mask.contiguous())

    def initialize_weights(self):
        torch.nn.init.normal_(self.class_emb.weight, std=.02)
        torch.nn.init.normal_(self.encoder_pos_embed_learned, std=.02)
        torch.nn.init.normal_(self.decoder_pos_embed_learned, std=.02)
        self.apply(self._init_weights)

        # Zero-out adaLN modulation layers (like JiT)
        for block in self.encoder_blocks:
            nn.init.constant_(block.ada_lin[-1].weight, 0)
            nn.init.constant_(block.ada_lin[-1].bias, 0)
        for block in self.decoder_blocks:
            nn.init.constant_(block.ada_lin[-1].weight, 0)
            nn.init.constant_(block.ada_lin[-1].bias, 0)

        # Zero-out output layer (like JiT)
        nn.init.constant_(self.pred.weight, 0)
        nn.init.constant_(self.pred.bias, 0)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    def clusterify(self, x):
        """Convert spatial feature map to cluster-organized tokens.

        Args:
            x: (B, C, H, W) feature map from PatchifyVAE

        Returns:
            List of cluster tensors, each (B, tokens_per_cluster, C)
        """
        bsz, c, h, w = x.shape
        p = h // self.cluster_h  # patches per cluster side
        h_, w_ = h // p, w // p  # number of clusters per side

        x = x.reshape(bsz, c, h_, p, w_, p)
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(bsz, h_ * w_, p ** 2, c)
        return [i.squeeze(1) for i in x.chunk(self.clusters, dim=1)]

    def unclusterify(self, x):
        """Convert cluster-organized tokens back to spatial feature map.

        Args:
            x: (B, seq_len, C) token sequence

        Returns:
            (B, C, H, W) feature map
        """
        b, n, c = x.shape
        cluster_side = int(np.sqrt(self.clusters))
        patches_per_cluster = int(np.sqrt(n // self.clusters))

        x = x.reshape(b, cluster_side, cluster_side, patches_per_cluster, patches_per_cluster, c)
        x = torch.einsum('nhwpqc->nchpwq', x)
        x = x.reshape(b, c, self.seq_h, self.seq_w)
        return x

    def forward_mae_encoder(self, x, condition, mask, update_cache=True, scale_index=0):
        if self.training:
            encoder_pos_embed_learned = self.encoder_pos_embed_learned
        else:
            encoder_pos_embed_learned = self.encoder_pos_embed_learned[
                :,
                (scale_index + 1) * self.seq_len // self.clusters - x.shape[1]:
                (scale_index + 1) * self.seq_len // self.clusters
            ]
        if (not self.training) and (mask is not None):
            mask = mask[
                :, :,
                (scale_index + 1) * self.seq_len // self.clusters - x.shape[1]:
                (scale_index + 1) * self.seq_len // self.clusters,
                :
            ]
        x = x + encoder_pos_embed_learned
        x = self.z_proj_ln(x)
        for blk in self.encoder_blocks:
            x = blk(x, condition, mask, update_cache=update_cache, scale_index=scale_index)
        x = self.encoder_norm(x)
        return x

    def forward_mae_decoder(self, x, condition, mask, update_cache=True, scale_index=0):
        x = self.decoder_embed(x)
        if self.training:
            decoder_pos_embed_learned = self.decoder_pos_embed_learned
        else:
            decoder_pos_embed_learned = self.decoder_pos_embed_learned[
                :,
                (scale_index + 1) * self.seq_len // self.clusters - x.shape[1]:
                (scale_index + 1) * self.seq_len // self.clusters
            ]
        if (not self.training) and (mask is not None):
            mask = mask[
                :, :,
                (scale_index + 1) * self.seq_len // self.clusters - x.shape[1]:
                (scale_index + 1) * self.seq_len // self.clusters,
                :(scale_index + 1) * self.seq_len // self.clusters
            ]
        x = x + decoder_pos_embed_learned

        for blk in self.decoder_blocks:
            x = blk(x, condition, mask, update_cache=update_cache, scale_index=scale_index)
        x = self.decoder_norm(x)
        x = self.pred(x)
        return x

    def mean_flat(self, x):
        """Take the mean over all non-batch dimensions."""
        return torch.mean(x, dim=list(range(1, len(x.size()))))

    def sample_logit_normal(self, size=1):
        """Sample from logit-normal distribution using P_mean and P_std."""
        samples = norm.rvs(loc=self.P_mean, scale=self.P_std, size=size)
        samples = 1 / (1 + np.exp(-samples))
        samples = torch.tensor(samples, dtype=torch.float32)
        return samples

    def forward(self, imgs, labels):
        """
        Forward pass for training.

        Args:
            imgs: (B, C, H, W) feature map from PatchifyVAE
            labels: (B,) class labels

        Returns:
            loss: scalar denoising loss
        """
        B, C, _, _ = imgs.shape

        # Classifier-free guidance dropout
        label_drop = torch.rand(B).to(imgs.device) < self.label_drop_prob
        fake_label = torch.ones(B).to(imgs.device) * self.num_classes
        labels = torch.where(label_drop, fake_label, labels.float()).long()

        patches = self.clusterify(imgs)  # List of (B, tokens_per_cluster, C)

        # Sample timesteps from logit-normal
        time_input = self.sample_logit_normal(size=B * self.clusters)
        time_input = time_input.unsqueeze(-1).unsqueeze(-1)
        time_input = time_input.to(device=patches[0].device, dtype=patches[0].dtype)

        noises = [torch.randn_like(patches[0]) for _ in range(self.clusters)]

        # Flow matching coefficients (linear path)
        alpha_t = 1 - time_input
        sigma_t = time_input
        d_alpha_t = -1
        d_sigma_t = 1

        alpha_t = alpha_t.chunk(self.clusters, dim=0)
        sigma_t = sigma_t.chunk(self.clusters, dim=0)

        # Construct noisy input and velocity target
        model_input = [alpha_t[i] * patches[i] + sigma_t[i] * noises[i] for i in range(len(patches))]
        model_target = [d_alpha_t * patches[i] + d_sigma_t * noises[i] for i in range(len(patches))]

        # Timestep and class embeddings
        time_input_scaled = (time_input * 1000).long()
        time_embed = self.time_embed(time_input_scaled).squeeze()
        class_embedding = self.class_emb(labels).squeeze()

        # Stack inputs and run through transformer
        x = torch.stack(model_input, dim=1).reshape(B, -1, C)
        x = self.z_proj(x)  # Bottleneck embedding
        x = self.forward_mae_encoder(x, class_embedding.repeat(self.clusters, 1) + time_embed, self.mask)
        model_output = self.forward_mae_decoder(x, class_embedding.repeat(self.clusters, 1) + time_embed, self.mask)

        if not self.x_pred:  # v-pred
            model_pred = model_output
            model_target = torch.stack(model_target, dim=1).reshape(B, -1, C)
        else:  # x-pred: v = (xt - x0) / t
            xt = torch.stack(model_input, dim=1).detach()
            _t = torch.stack(sigma_t, dim=1)

            x0_pred = model_output.reshape(B, self.clusters, -1, C)
            v_pred = (xt - x0_pred) / _t.clamp(min=self.t_eps)
            model_pred = v_pred.reshape(B, -1, C)

            x0 = torch.stack(patches, dim=1)
            v_gt = (xt - x0) / _t.clamp(min=self.t_eps)
            model_target = v_gt.reshape(B, -1, C)

        denoising_loss = self.mean_flat((model_pred - model_target) ** 2).mean()
        return denoising_loss

    def sample_inference(self, x, label, time_input, update_cache, scale_index, mask=None):
        """Single inference step for sampling."""
        class_embedding = self.class_emb(label.long()).squeeze()
        t = (time_input * 1000).long()
        t = self.time_embed(t).squeeze()
        step = t.shape[0] // x.shape[0]
        condition = class_embedding.repeat(step, 1) + t
        xt = x.clone().detach()
        model_input = self.z_proj(x)
        x = self.forward_mae_encoder(model_input, condition, mask, update_cache=update_cache, scale_index=scale_index)
        model_output = self.forward_mae_decoder(x, condition, mask, update_cache=update_cache, scale_index=scale_index)

        if self.x_pred:
            _time_input = time_input[-xt.shape[0]:].view(-1, 1, 1)
            model_output = (xt - model_output) / _time_input.clamp(min=self.t_eps)

        if update_cache:
            model_output = model_output[:, -self.tokens_per_cluster:]
        return model_output

    def sample_tokens(self, num_steps, cfg=1.0, labels=None, bsz=None, **kwargs):
        """
        Generate tokens autoregressively.

        Args:
            num_steps: Number of diffusion steps per cluster
            cfg: Classifier-free guidance scale
            labels: (B,) class labels, or None for unconditional
            bsz: Batch size (used if labels is None)

        Returns:
            (B, C, H, W) generated feature map
        """
        if labels is None:
            labels = torch.ones(bsz).cuda() * self.num_classes

        indices = list(range(self.clusters))
        sequence = [self.tokens_per_cluster for _ in range(self.clusters)]
        sequence = torch.cumsum(torch.tensor(sequence), dim=0)
        prev_cond = None
        generated = None

        # Clear KV cache
        for blk in self.encoder_blocks:
            blk.attn.k = None
            blk.attn.v = None
        for blk in self.decoder_blocks:
            blk.attn.k = None
            blk.attn.v = None

        for step in indices:
            # Linear CFG schedule
            scaled_cfg = (cfg - 1) * step / (self.clusters - 1.) + 1 if self.clusters > 1 else cfg

            latents = torch.randn([labels.shape[0], self.tokens_per_cluster, self.vae_embed_dim]).cuda()
            z_sample = sampler.euler_maruyama_sampler(
                self.sample_inference, latents, labels, step,
                num_steps=num_steps, condition=prev_cond, cfg_scale=scaled_cfg,
                mask=self.mask[:, :, :sequence[step], :sequence[step]],
                num_classes=self.num_classes,
                tokens_per_cluster=self.tokens_per_cluster,
            ).float()

            prev_cond = z_sample
            if generated is None:
                generated = z_sample
            else:
                generated = torch.cat([generated, z_sample], dim=1)

        # Convert back to spatial format
        tokens = self.unclusterify(generated)
        return tokens


def xar_pixel_base(**kwargs):
    """XARPixel Base model: ~172M parameters."""
    model = XARPixel(
        encoder_embed_dim=768, encoder_depth=8, encoder_num_heads=12,
        decoder_embed_dim=768, decoder_depth=8, decoder_num_heads=12,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def xar_pixel_large(**kwargs):
    """XARPixel Large model."""
    model = XARPixel(
        encoder_embed_dim=1024, encoder_depth=16, encoder_num_heads=16,
        decoder_embed_dim=1024, decoder_depth=16, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def xar_pixel_huge(**kwargs):
    """XARPixel Huge model."""
    model = XARPixel(
        encoder_embed_dim=1280, encoder_depth=20, encoder_num_heads=16,
        decoder_embed_dim=1280, decoder_depth=20, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model
