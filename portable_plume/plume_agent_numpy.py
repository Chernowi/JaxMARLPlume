from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


def _layer_norm(x: np.ndarray, *, scale: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * scale + bias


@dataclass(frozen=True)
class BatchNormAffine:
    mean: np.ndarray
    var: np.ndarray
    scale: np.ndarray
    bias: np.ndarray
    eps: float = 1e-5

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) * (1.0 / np.sqrt(self.var + self.eps)) * self.scale + self.bias


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


class TransformerEncoderBlockNumpy:
    def __init__(
        self,
        *,
        w_q: np.ndarray,  # (H, heads, head_dim)
        w_k: np.ndarray,  # (H, heads, head_dim)
        w_v: np.ndarray,  # (H, heads, head_dim)
        w_o: np.ndarray,  # (heads, head_dim, H)
        ln1_scale: np.ndarray,
        ln1_bias: np.ndarray,
        ln2_scale: np.ndarray,
        ln2_bias: np.ndarray,
        fc1_kernel: np.ndarray,  # (H, FF)
        fc1_bias: np.ndarray,  # (FF,)
        fc2_kernel: np.ndarray,  # (FF, H)
        fc2_bias: np.ndarray,  # (H,)
        use_fast_attention: bool,
        kernel_epsilon: float,
        layernorm_epsilon: float,
        dropout_prob: float,
    ):
        self.w_q = w_q
        self.w_k = w_k
        self.w_v = w_v
        self.w_o = w_o
        self.ln1_scale = ln1_scale
        self.ln1_bias = ln1_bias
        self.ln2_scale = ln2_scale
        self.ln2_bias = ln2_bias
        self.fc1_kernel = fc1_kernel
        self.fc1_bias = fc1_bias
        self.fc2_kernel = fc2_kernel
        self.fc2_bias = fc2_bias
        self.use_fast_attention = bool(use_fast_attention)
        self.kernel_epsilon = float(kernel_epsilon)
        self.layernorm_epsilon = float(layernorm_epsilon)
        self.dropout_prob = float(dropout_prob)

        hidden_dim = int(ln1_scale.shape[0])
        if w_q.shape[0] != hidden_dim or w_o.shape[-1] != hidden_dim:
            raise ValueError("Attention weight shapes do not match hidden_dim")

    def _self_attention(self, x: np.ndarray) -> np.ndarray:
        # x: (B, L, H)
        # q,k,v: (B, heads, L, head_dim)
        q = np.einsum("blh,hnd->bnld", x, self.w_q)
        k = np.einsum("blh,hnd->bnld", x, self.w_k)
        v = np.einsum("blh,hnd->bnld", x, self.w_v)

        if not self.use_fast_attention:
            head_dim = q.shape[-1]
            attn_scores = np.einsum("bnld,bnmd->bnlm", q, k) * (head_dim**-0.5)
            attn_probs = _softmax(attn_scores, axis=-1)
            ctx = np.einsum("bnlm,bnmd->bnld", attn_probs, v)
        else:
            q_prime = _relu(q) + self.kernel_epsilon
            k_prime = _relu(k) + self.kernel_epsilon

            z = np.einsum("bnld,bnlm->bndm", k_prime, v)
            w = np.einsum("bnld,bndm->bnlm", q_prime, z)
            t = k_prime.sum(axis=2)  # (B, heads, head_dim)
            r = np.einsum("bnld,bnd->bnl", q_prime, t)  # (B, heads, L)
            ctx = w / np.maximum(r[..., None], 1e-12)

        # ctx: (B, heads, L, head_dim) -> (B, L, H)
        out = np.einsum("bnld,ndh->blh", ctx, self.w_o)
        return out

    def __call__(self, x: np.ndarray) -> np.ndarray:
        attended = self._self_attention(x)
        x = _layer_norm(
            attended + x,
            scale=self.ln1_scale,
            bias=self.ln1_bias,
            eps=self.layernorm_epsilon,
        )
        # Match the project’s Flax semantics used in reference Torch implementation:
        # in eval/deterministic mode, dropout(x) == x, so `x + dropout(x)` doubles `x`.
        x = x + x

        ff = np.matmul(_relu(np.matmul(x, self.fc1_kernel) + self.fc1_bias), self.fc2_kernel) + self.fc2_bias
        x = _layer_norm(
            ff + x,
            scale=self.ln2_scale,
            bias=self.ln2_bias,
            eps=self.layernorm_epsilon,
        )
        x = x + x
        return x


class PortablePlumeAgent:
    """
    Standalone Transformer agent inference (NumPy only).

    Inputs:
      - obs: (A, E, D)
      - hs:  (A, 1, H)
      - resets: (A,) bool; if True, zeroes hs before the step
    Outputs:
      - new_hs: (A, 1, H)
      - q: (A, action_dim)
    """

    def __init__(
        self,
        *,
        embed_kernel: np.ndarray,  # (D, H)
        embed_bias: np.ndarray,  # (H,)
        q_kernel: np.ndarray,  # (H, action_dim)
        q_bias: np.ndarray,  # (action_dim,)
        blocks: Tuple[TransformerEncoderBlockNumpy, ...],
        bn_pre: Optional[BatchNormAffine],
        bn_post: Optional[BatchNormAffine],
        relu_embedder: bool,
    ):
        self.embed_kernel = embed_kernel
        self.embed_bias = embed_bias
        self.q_kernel = q_kernel
        self.q_bias = q_bias
        self.blocks = blocks
        self.bn_pre = bn_pre
        self.bn_post = bn_post
        self.relu_embedder = bool(relu_embedder)

        self.obs_dim = int(embed_kernel.shape[0])
        self.hidden_dim = int(embed_kernel.shape[1])
        self.action_dim = int(q_bias.shape[0])

    @classmethod
    def from_safetensors(
        cls,
        *,
        weights: Dict[str, np.ndarray],
        batch_stats: Optional[Dict[str, np.ndarray]],
        meta: Dict[str, object],
    ) -> "PortablePlumeAgent":
        def get(name: str) -> np.ndarray:
            key = f"agent,{name}"
            if key not in weights:
                raise KeyError(f"Missing weight: {key}")
            return weights[key]

        def get_bs(name: str, *, fallback: np.ndarray) -> np.ndarray:
            if not batch_stats:
                return fallback
            key = f"agent,{name}"
            return batch_stats.get(key, fallback)

        relu_embedder = bool(meta.get("relu_embedder", False))
        scale_inputs = bool(meta.get("scale_inputs", False))
        use_fast_attention = bool(meta.get("use_fast_attention", True))
        kernel_epsilon = float(meta.get("kernel_epsilon", 1e-3))
        layernorm_epsilon = float(meta.get("layernorm_epsilon", 1e-6))
        batchnorm_epsilon = float(meta.get("batchnorm_epsilon", 1e-5))
        dropout_prob = float(meta.get("dropout_prob", 0.0) or 0.0)

        embed_kernel = get("Embedder_0,Dense_0,kernel").astype(np.float32)
        embed_bias = get("Embedder_0,Dense_0,bias").astype(np.float32)
        q_kernel = get("Dense_0,kernel").astype(np.float32)
        q_bias = get("Dense_0,bias").astype(np.float32)

        # BatchNorm detection mirrors the Torch reference loader.
        bn_indices = []
        for k in weights.keys():
            if not k.startswith("agent,Embedder_0,BatchNorm_") or not k.endswith(",scale"):
                continue
            try:
                bn_indices.append(int(k.split("BatchNorm_")[1].split(",")[0]))
            except Exception:
                continue
        bn_indices = sorted(set(bn_indices))

        def load_bn(idx: int) -> BatchNormAffine:
            scale = weights[f"agent,Embedder_0,BatchNorm_{idx},scale"].astype(np.float32)
            bias = weights[f"agent,Embedder_0,BatchNorm_{idx},bias"].astype(np.float32)
            mean = get_bs(
                f"Embedder_0,BatchNorm_{idx},mean",
                fallback=np.zeros_like(scale, dtype=np.float32),
            ).astype(np.float32)
            var = get_bs(
                f"Embedder_0,BatchNorm_{idx},var",
                fallback=np.ones_like(scale, dtype=np.float32),
            ).astype(np.float32)
            return BatchNormAffine(mean=mean, var=var, scale=scale, bias=bias, eps=batchnorm_epsilon)

        bn_pre: Optional[BatchNormAffine] = None
        bn_post: Optional[BatchNormAffine] = None
        if scale_inputs and 0 in bn_indices and 1 in bn_indices:
            bn_pre = load_bn(0)
            bn_post = load_bn(1)
        elif 0 in bn_indices:
            bn_post = load_bn(0)
        elif 1 in bn_indices:
            bn_post = load_bn(1)

        # Infer number of encoder layers from weight keys.
        layer_ids = set()
        for k in weights.keys():
            if not k.startswith("agent,ScannedTransformer_0,encoders_"):
                continue
            try:
                layer_ids.add(int(k.split("encoders_")[1].split(",")[0]))
            except Exception:
                continue
        num_layers = max(layer_ids) + 1 if layer_ids else 0
        if num_layers <= 0:
            raise ValueError("No transformer encoder layers found in weights")

        blocks = []
        for i in range(num_layers):
            p = f"ScannedTransformer_0,encoders_{i}"
            blocks.append(
                TransformerEncoderBlockNumpy(
                    w_q=get(f"{p},self_attn,query,kernel").astype(np.float32),
                    w_k=get(f"{p},self_attn,key,kernel").astype(np.float32),
                    w_v=get(f"{p},self_attn,value,kernel").astype(np.float32),
                    w_o=get(f"{p},self_attn,out,kernel").astype(np.float32),
                    ln1_scale=get(f"{p},norm1,scale").astype(np.float32),
                    ln1_bias=get(f"{p},norm1,bias").astype(np.float32),
                    ln2_scale=get(f"{p},norm2,scale").astype(np.float32),
                    ln2_bias=get(f"{p},norm2,bias").astype(np.float32),
                    fc1_kernel=get(f"{p},linear_0,kernel").astype(np.float32),
                    fc1_bias=get(f"{p},linear_0,bias").astype(np.float32),
                    fc2_kernel=get(f"{p},linear_1,kernel").astype(np.float32),
                    fc2_bias=get(f"{p},linear_1,bias").astype(np.float32),
                    use_fast_attention=use_fast_attention,
                    kernel_epsilon=kernel_epsilon,
                    layernorm_epsilon=layernorm_epsilon,
                    dropout_prob=dropout_prob,
                )
            )

        return cls(
            embed_kernel=embed_kernel,
            embed_bias=embed_bias,
            q_kernel=q_kernel,
            q_bias=q_bias,
            blocks=tuple(blocks),
            bn_pre=bn_pre,
            bn_post=bn_post,
            relu_embedder=relu_embedder,
        )

    def init_hidden(self, num_agents: int) -> np.ndarray:
        return np.zeros((int(num_agents), 1, self.hidden_dim), dtype=np.float32)

    def __call__(
        self,
        *,
        hs: np.ndarray,
        obs: np.ndarray,
        resets: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        obs = np.asarray(obs, dtype=np.float32)
        hs = np.asarray(hs, dtype=np.float32)
        if obs.ndim != 3:
            raise ValueError(f"obs must have shape (A, E, D), got {obs.shape}")
        a, _e, d = obs.shape
        if d != self.obs_dim:
            raise ValueError(f"obs last-dim D={d} does not match checkpoint obs_dim={self.obs_dim}")
        if hs.shape != (a, 1, self.hidden_dim):
            raise ValueError(f"hs must have shape {(a, 1, self.hidden_dim)}, got {hs.shape}")

        if resets is None:
            resets = np.zeros((a,), dtype=bool)
        resets = np.asarray(resets, dtype=bool).reshape((a,))
        hs = np.where(resets[:, None, None], np.zeros_like(hs), hs)

        x = obs
        if self.bn_pre is not None:
            x = self.bn_pre(x)
        x = np.matmul(x, self.embed_kernel) + self.embed_bias
        if self.relu_embedder:
            x = _relu(x)
        if self.bn_post is not None:
            x = self.bn_post(x)

        tokens = np.concatenate([hs, x], axis=1)  # (A, 1+E, H)
        for block in self.blocks:
            tokens = block(tokens)

        new_hs = tokens[:, 0:1, :]
        q = (np.matmul(new_hs[:, 0, :], self.q_kernel) + self.q_bias).astype(np.float32)  # (A, action_dim)
        return new_hs.astype(np.float32), q

