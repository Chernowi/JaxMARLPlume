from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from plume_agent_numpy import PortablePlumeAgent
from safetensors_pure import load_file as load_safetensors


def _load_meta(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _human_int(n: float) -> str:
    n = float(n)
    for unit in ["", "K", "M", "B", "T"]:
        if abs(n) < 1000.0:
            if unit == "":
                return f"{int(round(n))}"
            return f"{n:.3g}{unit}"
        n /= 1000.0
    return f"{n:.3g}P"


def _human_bytes(n: float) -> str:
    n = float(n)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if abs(n) < 1024.0:
            if unit == "B":
                return f"{int(round(n))} {unit}"
            return f"{n:.3g} {unit}"
        n /= 1024.0
    return f"{n:.3g} PiB"


def _agent_weight_tensors(agent: PortablePlumeAgent) -> Dict[str, np.ndarray]:
    tensors: Dict[str, np.ndarray] = {
        "embed_kernel": agent.embed_kernel,
        "embed_bias": agent.embed_bias,
        "q_kernel": agent.q_kernel,
        "q_bias": agent.q_bias,
    }
    if agent.bn_pre is not None:
        tensors.update(
            {
                "bn_pre_mean": agent.bn_pre.mean,
                "bn_pre_var": agent.bn_pre.var,
                "bn_pre_scale": agent.bn_pre.scale,
                "bn_pre_bias": agent.bn_pre.bias,
            }
        )
    if agent.bn_post is not None:
        tensors.update(
            {
                "bn_post_mean": agent.bn_post.mean,
                "bn_post_var": agent.bn_post.var,
                "bn_post_scale": agent.bn_post.scale,
                "bn_post_bias": agent.bn_post.bias,
            }
        )
    for i, block in enumerate(agent.blocks):
        prefix = f"block_{i}"
        tensors.update(
            {
                f"{prefix}_w_q": block.w_q,
                f"{prefix}_w_k": block.w_k,
                f"{prefix}_w_v": block.w_v,
                f"{prefix}_w_o": block.w_o,
                f"{prefix}_ln1_scale": block.ln1_scale,
                f"{prefix}_ln1_bias": block.ln1_bias,
                f"{prefix}_ln2_scale": block.ln2_scale,
                f"{prefix}_ln2_bias": block.ln2_bias,
                f"{prefix}_fc1_kernel": block.fc1_kernel,
                f"{prefix}_fc1_bias": block.fc1_bias,
                f"{prefix}_fc2_kernel": block.fc2_kernel,
                f"{prefix}_fc2_bias": block.fc2_bias,
            }
        )
    return tensors


def _sum_params_and_bytes(tensors: Dict[str, np.ndarray]) -> tuple[int, int]:
    params = int(sum(int(t.size) for t in tensors.values()))
    nbytes = int(sum(int(t.nbytes) for t in tensors.values()))
    return params, nbytes


def _estimate_macs(
    *,
    agent: PortablePlumeAgent,
    num_agents: int,
    num_entities: int,
    use_fast_attention: bool,
) -> Dict[str, int]:
    a = int(num_agents)
    e = int(num_entities)
    d = int(agent.obs_dim)
    h = int(agent.hidden_dim)
    l = 1 + e  # hidden-state token + entity tokens

    embed = a * e * d * h
    q_head = a * h * int(agent.action_dim)

    qkv_total = 0
    attn_total = 0
    ff_total = 0
    for block in agent.blocks:
        heads = int(block.w_q.shape[1])
        head_dim = int(block.w_q.shape[2])
        proj_dim = heads * head_dim
        ff_dim = int(block.fc1_kernel.shape[1])

        qkv = 3 * a * l * h * proj_dim
        out_proj = a * l * proj_dim * h

        if use_fast_attention:
            # k_prime/v: (A, heads, L, head_dim)
            # z = einsum("bnld,bnlm->bndm"): (A, heads, head_dim, head_dim) sums over L
            z = a * heads * head_dim * head_dim * l
            # w = einsum("bnld,bndm->bnlm"): (A, heads, L, head_dim)
            w = a * heads * l * head_dim * head_dim
            # r = einsum("bnld,bnd->bnl"): (A, heads, L)
            r = a * heads * l * head_dim
            attn = z + w + r + out_proj
        else:
            # attn_scores = einsum("bnld,bnmd->bnlm"): (A, heads, L, L)
            scores = a * heads * l * l * head_dim
            # ctx = einsum("bnlm,bnmd->bnld"): (A, heads, L, head_dim)
            ctx = a * heads * l * l * head_dim
            attn = scores + ctx + out_proj

        ff = a * l * h * ff_dim + a * l * ff_dim * h

        qkv_total += qkv
        attn_total += attn
        ff_total += ff

    total = embed + qkv_total + attn_total + ff_total + q_head
    return {
        "embed_macs": int(embed),
        "qkv_macs": int(qkv_total),
        "attn_macs": int(attn_total),
        "ff_macs": int(ff_total),
        "q_head_macs": int(q_head),
        "total_macs": int(total),
    }


def _estimate_activation_bytes_fp32(
    *,
    agent: PortablePlumeAgent,
    num_agents: int,
    num_entities: int,
    use_fast_attention: bool,
) -> int:
    a = int(num_agents)
    e = int(num_entities)
    d = int(agent.obs_dim)
    h = int(agent.hidden_dim)
    l = 1 + e
    b = 4  # float32 bytes

    def nbytes(*shape: int) -> int:
        n = 1
        for s in shape:
            n *= int(s)
        return n * b

    base = nbytes(a, e, d) + nbytes(a, 1, h) + nbytes(a, e, h) + nbytes(a, l, h)
    peak = base

    for block in agent.blocks:
        heads = int(block.w_q.shape[1])
        head_dim = int(block.w_q.shape[2])
        proj_dim = heads * head_dim
        ff_dim = int(block.fc1_kernel.shape[1])

        tokens = nbytes(a, l, h)
        qkv = 3 * nbytes(a, heads, l, head_dim)
        attended = nbytes(a, l, h)
        ff1 = nbytes(a, l, ff_dim)

        if use_fast_attention:
            z = nbytes(a, heads, head_dim, head_dim)
            w = nbytes(a, heads, l, head_dim)
            r = nbytes(a, heads, l)
            ctx = nbytes(a, heads, l, head_dim)
            extras = z + w + r + ctx
        else:
            scores = nbytes(a, heads, l, l)
            probs = nbytes(a, heads, l, l)
            ctx = nbytes(a, heads, l, head_dim)
            extras = scores + probs + ctx

        # Upper bound for this implementation's allocation pressure.
        # (In a lower-level implementation you can stream/reuse buffers to cut this down.)
        peak = max(peak, tokens + qkv + extras + attended + ff1 + attended)

        # Keep it at least as large as the persistent tokens buffer.
        peak = max(peak, tokens)

    return int(peak)


def _benchmark_forward(
    *,
    agent: PortablePlumeAgent,
    num_agents: int,
    num_entities: int,
    warmup: int,
    iters: int,
) -> Dict[str, float]:
    obs = np.zeros((int(num_agents), int(num_entities), int(agent.obs_dim)), dtype=np.float32)
    hs = agent.init_hidden(int(num_agents))
    resets = np.zeros((int(num_agents),), dtype=bool)

    for _ in range(int(warmup)):
        hs, _q = agent(hs=hs, obs=obs, resets=resets)

    t0 = time.perf_counter_ns()
    for _ in range(int(iters)):
        hs, _q = agent(hs=hs, obs=obs, resets=resets)
    t1 = time.perf_counter_ns()

    total_s = (t1 - t0) * 1e-9
    per_step_s = total_s / max(int(iters), 1)
    return {"total_s": total_s, "per_step_ms": per_step_s * 1e3}


def main() -> None:
    ap = argparse.ArgumentParser(description="Estimate compute + memory for PortablePlumeAgent inference.")
    ap.add_argument("--weights", type=str, required=True, help="Path to model .safetensors (agent + mixer ok).")
    ap.add_argument("--batch-stats", type=str, default=None, help="Optional _batch_stats.safetensors.")
    ap.add_argument("--meta", type=str, required=True, help="Path to agent_meta.json.")
    ap.add_argument("--num-agents", type=int, default=4, help="A: number of agents (batch dimension).")
    ap.add_argument("--num-entities", type=int, default=4, help="E: number of entity tokens per agent obs.")
    ap.add_argument("--control-hz", type=float, default=10.0, help="Target control frequency (Hz) for MFLOPs/s.")
    ap.add_argument("--bench-iters", type=int, default=0, help="If >0, run a NumPy timing benchmark.")
    ap.add_argument("--bench-warmup", type=int, default=50, help="Warmup iterations for benchmark.")
    args = ap.parse_args()

    meta = _load_meta(args.meta)
    weights = load_safetensors(args.weights)
    batch_stats = load_safetensors(args.batch_stats) if args.batch_stats else None
    agent = PortablePlumeAgent.from_safetensors(weights=weights, batch_stats=batch_stats, meta=meta)

    use_fast_attention = bool(meta.get("use_fast_attention", True))
    tensors = _agent_weight_tensors(agent)
    param_count, weight_bytes = _sum_params_and_bytes(tensors)
    macs = _estimate_macs(
        agent=agent,
        num_agents=args.num_agents,
        num_entities=args.num_entities,
        use_fast_attention=use_fast_attention,
    )
    act_bytes = _estimate_activation_bytes_fp32(
        agent=agent,
        num_agents=args.num_agents,
        num_entities=args.num_entities,
        use_fast_attention=use_fast_attention,
    )

    flops = 2.0 * float(macs["total_macs"])
    flops_s = flops * float(args.control_hz)

    print("== PortablePlumeAgent inference profile ==")
    print(f"dtype: float32 (portable_plume NumPy implementation)")
    print(f"dims: D={agent.obs_dim}, H={agent.hidden_dim}, action_dim={agent.action_dim}")
    block0 = agent.blocks[0]
    print(
        "transformer: "
        f"layers={len(agent.blocks)}, heads={int(block0.w_q.shape[1])}, head_dim={int(block0.w_q.shape[2])}, "
        f"ff_dim={int(block0.fc1_kernel.shape[1])}, fast_attention={use_fast_attention}"
    )
    print(f"obs shape: (A,E,D)=({args.num_agents},{args.num_entities},{agent.obs_dim}) -> tokens L={1+args.num_entities}")
    print("")
    print(f"params: {_human_int(param_count)} ({param_count} scalars)")
    print(f"weights: {_human_bytes(weight_bytes)} (fp32) | {_human_bytes(weight_bytes/2)} (fp16) | {_human_bytes(weight_bytes/4)} (int8)")
    print(f"activations (rough peak): {_human_bytes(act_bytes)} (fp32 upper bound for this NumPy impl)")
    print("")
    print(f"compute: {_human_int(macs['total_macs'])} MACs/step ~= {_human_int(flops)} FLOPs/step")
    print(f"compute @ {args.control_hz:g} Hz: {_human_int(flops_s)} FLOPs/s ~= {flops_s/1e6:.3g} MFLOPs/s")
    print("")
    print(
        "MAC breakdown: "
        f"embed={_human_int(macs['embed_macs'])}, "
        f"qkv={_human_int(macs['qkv_macs'])}, "
        f"attn={_human_int(macs['attn_macs'])}, "
        f"ff={_human_int(macs['ff_macs'])}, "
        f"q_head={_human_int(macs['q_head_macs'])}"
    )

    if int(args.bench_iters) > 0:
        bench = _benchmark_forward(
            agent=agent,
            num_agents=args.num_agents,
            num_entities=args.num_entities,
            warmup=args.bench_warmup,
            iters=args.bench_iters,
        )
        print("")
        print(f"benchmark (NumPy on this machine): {bench['per_step_ms']:.3f} ms/step (avg over {args.bench_iters})")


if __name__ == "__main__":
    main()

