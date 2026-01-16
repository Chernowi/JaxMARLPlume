from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _require_torch():
    try:
        import torch
    except Exception as e:  # pragma: no cover
        raise ModuleNotFoundError(
            "PyTorch is required for --inference-mode torch. "
            "Install it in your environment (e.g., `pip install torch`)."
        ) from e
    return torch


def _load_safetensors_numpy(path: os.PathLike | str) -> Dict[str, np.ndarray]:
    try:
        from safetensors.numpy import load_file
    except Exception as e:  # pragma: no cover
        raise ModuleNotFoundError(
            "safetensors is required to load .safetensors checkpoints. "
            "Install it in your environment (e.g., `pip install safetensors`)."
        ) from e
    return load_file(str(path))


@dataclass(frozen=True)
class BatchNormAffine:
    mean: Any
    var: Any
    scale: Any
    bias: Any
    eps: float = 1e-5

    def __call__(self, x):
        torch = _require_torch()
        mean = self.mean.to(dtype=x.dtype, device=x.device)
        var = self.var.to(dtype=x.dtype, device=x.device)
        scale = self.scale.to(dtype=x.dtype, device=x.device)
        bias = self.bias.to(dtype=x.dtype, device=x.device)
        return (x - mean) * torch.rsqrt(var + self.eps) * scale + bias


def _to_torch(arr: np.ndarray, *, device: str):
    torch = _require_torch()
    return torch.from_numpy(np.asarray(arr)).to(device=device)


class TorchSelfAttention:
    def __init__(
        self,
        *,
        w_q,
        w_k,
        w_v,
        w_o,
        num_heads: int,
        use_fast_attention: bool,
        kernel_epsilon: float = 1e-3,
    ):
        self.w_q = w_q
        self.w_k = w_k
        self.w_v = w_v
        self.w_o = w_o
        self.num_heads = int(num_heads)
        self.use_fast_attention = bool(use_fast_attention)
        self.kernel_epsilon = float(kernel_epsilon)

    def __call__(self, x):
        torch = _require_torch()
        b, s, h = x.shape
        if h % self.num_heads != 0:
            raise ValueError(f"hidden_dim={h} must be divisible by num_heads={self.num_heads}")
        head_dim = h // self.num_heads

        q = torch.matmul(x, self.w_q).view(b, s, self.num_heads, head_dim).transpose(1, 2)  # (B, H, L, D)
        k = torch.matmul(x, self.w_k).view(b, s, self.num_heads, head_dim).transpose(1, 2)  # (B, H, L, D)
        v = torch.matmul(x, self.w_v).view(b, s, self.num_heads, head_dim).transpose(1, 2)  # (B, H, L, D)

        if not self.use_fast_attention:
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * (head_dim**-0.5)
            attn_probs = torch.softmax(attn_scores, dim=-1)
            ctx = torch.matmul(attn_probs, v)
        else:
            # Matches `make_fast_generalized_attention(..., features_type="deterministic",
            # kernel_fn=relu, kernel_epsilon=0.001, renormalize_attention=True)`.
            q_prime = torch.relu(q) + self.kernel_epsilon
            k_prime = torch.relu(k) + self.kernel_epsilon

            # Z = (K')^T V  => (B, H, D, D)
            z = torch.einsum("bhld,bhlm->bhdm", k_prime, v)
            # W = Q' Z      => (B, H, L, D)
            w = torch.einsum("bhld,bhdm->bhlm", q_prime, z)

            # R = Q' (K')^T 1_L  => (B, H, L)
            t = k_prime.sum(dim=2)  # (B, H, D)
            r = torch.einsum("bhld,bhd->bhl", q_prime, t)  # (B, H, L)
            ctx = w / r.unsqueeze(-1)

        ctx = ctx.transpose(1, 2).contiguous().view(b, s, h)
        return torch.matmul(ctx, self.w_o)


class TorchEncoderBlock:
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout_prob: float,
        w_q,
        w_k,
        w_v,
        w_o,
        ln1_scale,
        ln1_bias,
        ln2_scale,
        ln2_bias,
        fc1_weight,
        fc1_bias,
        fc2_weight,
        fc2_bias,
        use_fast_attention: bool,
    ):
        torch = _require_torch()
        self.hidden_dim = int(hidden_dim)
        self.attn = TorchSelfAttention(
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            w_o=w_o,
            num_heads=int(num_heads),
            use_fast_attention=use_fast_attention,
            kernel_epsilon=1e-3,
        )
        # Flax `nn.LayerNorm()` defaults to `epsilon=1e-6`.
        self.norm1 = torch.nn.LayerNorm(self.hidden_dim, elementwise_affine=True, eps=1e-6)
        self.norm2 = torch.nn.LayerNorm(self.hidden_dim, elementwise_affine=True, eps=1e-6)
        self.dropout = torch.nn.Dropout(float(dropout_prob))
        self.fc1 = torch.nn.Linear(self.hidden_dim, int(dim_feedforward), bias=True)
        self.fc2 = torch.nn.Linear(int(dim_feedforward), self.hidden_dim, bias=True)

        with torch.no_grad():
            self.norm1.weight.copy_(ln1_scale)
            self.norm1.bias.copy_(ln1_bias)
            self.norm2.weight.copy_(ln2_scale)
            self.norm2.bias.copy_(ln2_bias)
            self.fc1.weight.copy_(fc1_weight)
            self.fc1.bias.copy_(fc1_bias)
            self.fc2.weight.copy_(fc2_weight)
            self.fc2.bias.copy_(fc2_bias)

    def __call__(self, x):
        torch = _require_torch()
        attended = self.attn(x)
        x = self.norm1(attended + x)
        x = x + self.dropout(x)  # matches Flax code (doubles in eval mode)

        ff = self.fc2(torch.relu(self.fc1(x)))
        x = self.norm2(ff + x)
        x = x + self.dropout(x)  # matches Flax code (doubles in eval mode)
        return x


class TorchTransformerAgent:
    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int,
        transf_num_layers: int,
        transf_num_heads: int,
        transf_dim_feedforward: int,
        transf_dropout_prob: float,
        relu_emb: bool,
        bn_pre: Optional[BatchNormAffine],
        bn_post: Optional[BatchNormAffine],
        embed_weight,
        embed_bias,
        q_weight,
        q_bias,
        encoder_blocks: Tuple[TorchEncoderBlock, ...],
        device: str,
    ):
        torch = _require_torch()
        self.device = device
        self.hidden_dim = int(hidden_dim)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.transf_num_layers = int(transf_num_layers)
        self.transf_num_heads = int(transf_num_heads)
        self.transf_dim_feedforward = int(transf_dim_feedforward)
        self.transf_dropout_prob = float(transf_dropout_prob)
        self.relu_emb = bool(relu_emb)

        self.bn_pre = bn_pre
        self.bn_post = bn_post

        self.embed = torch.nn.Linear(self.obs_dim, self.hidden_dim, bias=True).to(device=device)
        self.q_head = torch.nn.Linear(self.hidden_dim, self.action_dim, bias=True).to(device=device)
        with torch.no_grad():
            self.embed.weight.copy_(embed_weight)
            self.embed.bias.copy_(embed_bias)
            self.q_head.weight.copy_(q_weight)
            self.q_head.bias.copy_(q_bias)

        self.blocks = encoder_blocks
        for b in self.blocks:
            b.norm1.to(device=device)
            b.norm2.to(device=device)
            b.fc1.to(device=device)
            b.fc2.to(device=device)
            b.dropout.to(device=device)
            b.norm1.eval()
            b.norm2.eval()
            b.fc1.eval()
            b.fc2.eval()
            b.dropout.eval()

        self.embed.eval()
        self.q_head.eval()

    def init_hidden(self, num_agents: int):
        torch = _require_torch()
        return torch.zeros((int(num_agents), 1, self.hidden_dim), dtype=torch.float32, device=self.device)

    def __call__(self, *, hs, obs, resets):
        torch = _require_torch()
        if resets is None:
            resets = torch.zeros((obs.shape[0],), dtype=torch.bool, device=obs.device)
        hs = torch.where(resets[:, None, None], torch.zeros_like(hs), hs)

        x = obs
        if self.bn_pre is not None:
            x = self.bn_pre(x)
        x = self.embed(x)
        if self.relu_emb:
            x = torch.relu(x)
        if self.bn_post is not None:
            x = self.bn_post(x)

        tokens = torch.cat([hs, x], dim=1)  # (A, 1 + N, H)
        for block in self.blocks:
            tokens = block(tokens)
        new_hs = tokens[:, 0:1, :]
        q = self.q_head(new_hs)  # (A, 1, action_dim)
        return new_hs, q


def load_torch_agent(
    *,
    model_path: os.PathLike | str,
    config: Dict[str, Any],
    device: str = "cpu",
) -> TorchTransformerAgent:
    torch = _require_torch()
    arrs = _load_safetensors_numpy(model_path)

    batch_stats_path = str(model_path).replace(".safetensors", "_batch_stats.safetensors")
    batch_stats = _load_safetensors_numpy(batch_stats_path) if Path(batch_stats_path).exists() else {}

    def get(name: str) -> np.ndarray:
        key = f"agent,{name}"
        if key not in arrs:
            raise KeyError(f"Missing key in checkpoint: {key}")
        return arrs[key]

    def get_opt(prefix: str, suffix: str) -> Optional[np.ndarray]:
        key = f"agent,{prefix},{suffix}"
        return arrs.get(key)

    hidden_dim = int(config["AGENT_HIDDEN_DIM"])
    action_dim = int(get("Dense_0,bias").shape[0])
    obs_dim = int(get("Embedder_0,Dense_0,kernel").shape[0])

    relu_emb = bool(config.get("EMBEDDER_USE_RELU", True))
    scale_inputs = bool(config.get("SCALE_INPUTS", True))

    bn_indices = []
    for k in arrs.keys():
        if not k.startswith("agent,Embedder_0,BatchNorm_") or not k.endswith(",scale"):
            continue
        try:
            bn_indices.append(int(k.split("BatchNorm_")[1].split(",")[0]))
        except Exception:
            continue
    bn_indices = sorted(set(bn_indices))

    def load_bn(idx: int) -> BatchNormAffine:
        scale = _to_torch(arrs[f"agent,Embedder_0,BatchNorm_{idx},scale"], device=device)
        bias = _to_torch(arrs[f"agent,Embedder_0,BatchNorm_{idx},bias"], device=device)
        mean = _to_torch(batch_stats.get(f"agent,Embedder_0,BatchNorm_{idx},mean", np.zeros_like(scale.cpu().numpy())), device=device)
        var = _to_torch(batch_stats.get(f"agent,Embedder_0,BatchNorm_{idx},var", np.ones_like(scale.cpu().numpy())), device=device)
        return BatchNormAffine(mean=mean, var=var, scale=scale, bias=bias)

    bn_pre: Optional[BatchNormAffine] = None
    bn_post: Optional[BatchNormAffine] = None
    if scale_inputs and 0 in bn_indices and 1 in bn_indices:
        bn_pre = load_bn(0)
        bn_post = load_bn(1)
    elif 0 in bn_indices:
        bn_post = load_bn(0)
    elif 1 in bn_indices:
        bn_post = load_bn(1)

    embed_w = _to_torch(get("Embedder_0,Dense_0,kernel").T, device=device)
    embed_b = _to_torch(get("Embedder_0,Dense_0,bias"), device=device)
    q_w = _to_torch(get("Dense_0,kernel").T, device=device)
    q_b = _to_torch(get("Dense_0,bias"), device=device)

    num_layers = int(config["AGENT_TRANSF_NUM_LAYERS"])
    num_heads = int(config["AGENT_TRANSF_NUM_HEADS"])
    dim_ff = int(config["AGENT_TRANSF_DIM_FF"])
    dropout_prob = float(config.get("AGENT_TRANSF_DROPOUT", 0.0) or 0.0)
    use_fast_attention = bool(config.get("USE_FAST_ATTENTION", True))

    blocks = []
    for i in range(num_layers):
        p = f"ScannedTransformer_0,encoders_{i}"
        w_q = _to_torch(get(f"{p},self_attn,query,kernel").reshape(hidden_dim, hidden_dim), device=device)
        w_k = _to_torch(get(f"{p},self_attn,key,kernel").reshape(hidden_dim, hidden_dim), device=device)
        w_v = _to_torch(get(f"{p},self_attn,value,kernel").reshape(hidden_dim, hidden_dim), device=device)
        w_o = _to_torch(get(f"{p},self_attn,out,kernel").reshape(hidden_dim, hidden_dim), device=device)

        ln1_scale = _to_torch(get(f"{p},norm1,scale"), device=device)
        ln1_bias = _to_torch(get(f"{p},norm1,bias"), device=device)
        ln2_scale = _to_torch(get(f"{p},norm2,scale"), device=device)
        ln2_bias = _to_torch(get(f"{p},norm2,bias"), device=device)

        fc1_w = _to_torch(get(f"{p},linear_0,kernel").T, device=device)
        fc1_b = _to_torch(get(f"{p},linear_0,bias"), device=device)
        fc2_w = _to_torch(get(f"{p},linear_1,kernel").T, device=device)
        fc2_b = _to_torch(get(f"{p},linear_1,bias"), device=device)

        blocks.append(
            TorchEncoderBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dim_feedforward=dim_ff,
                dropout_prob=dropout_prob,
                w_q=w_q,
                w_k=w_k,
                w_v=w_v,
                w_o=w_o,
                ln1_scale=ln1_scale,
                ln1_bias=ln1_bias,
                ln2_scale=ln2_scale,
                ln2_bias=ln2_bias,
                fc1_weight=fc1_w,
                fc1_bias=fc1_b,
                fc2_weight=fc2_w,
                fc2_bias=fc2_b,
                use_fast_attention=use_fast_attention,
            )
        )

    agent = TorchTransformerAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        transf_num_layers=num_layers,
        transf_num_heads=num_heads,
        transf_dim_feedforward=dim_ff,
        transf_dropout_prob=dropout_prob,
        relu_emb=relu_emb,
        bn_pre=bn_pre,
        bn_post=bn_post,
        embed_weight=embed_w,
        embed_bias=embed_b,
        q_weight=q_w,
        q_bias=q_b,
        encoder_blocks=tuple(blocks),
        device=device,
    )

    # Ensure everything is in eval mode (dropout semantics still match Flax).
    for b in agent.blocks:
        b.dropout.eval()
    agent.embed.eval()
    agent.q_head.eval()
    return agent
