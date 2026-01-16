from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from plume_agent_numpy import PortablePlumeAgent
from safetensors_pure import load_file as load_safetensors


def _load_meta(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_array(path: str | Path) -> np.ndarray:
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path, allow_pickle=False)
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        if "obs" in z:
            return z["obs"]
        raise KeyError(f"{path} is .npz but missing key 'obs'")
    raise ValueError("Unsupported input format (use .npy or .npz with key 'obs')")


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Plume agent network inference (NumPy only).")
    ap.add_argument("--weights", type=str, required=True, help="Path to model .safetensors (agent + mixer ok).")
    ap.add_argument("--batch-stats", type=str, default=None, help="Optional _batch_stats.safetensors.")
    ap.add_argument("--meta", type=str, required=True, help="Path to agent_meta.json.")
    ap.add_argument("--obs", type=str, required=True, help="Input observation tensor (.npy or .npz with key 'obs').")
    ap.add_argument("--hs", type=str, default=None, help="Optional hidden state (.npy), shape (A,1,H).")
    ap.add_argument("--resets", type=str, default=None, help="Optional resets (.npy), shape (A,), bool/int.")
    ap.add_argument("--out", type=str, required=True, help="Output .npz path.")
    args = ap.parse_args()

    meta = _load_meta(args.meta)
    weights = load_safetensors(args.weights)
    batch_stats = load_safetensors(args.batch_stats) if args.batch_stats else None

    agent = PortablePlumeAgent.from_safetensors(weights=weights, batch_stats=batch_stats, meta=meta)

    obs = _load_array(args.obs).astype(np.float32)
    if args.hs:
        hs = np.load(args.hs, allow_pickle=False).astype(np.float32)
    else:
        hs = agent.init_hidden(obs.shape[0])

    resets: Optional[np.ndarray] = None
    if args.resets:
        resets = np.load(args.resets, allow_pickle=False).astype(bool)

    new_hs, q = agent(hs=hs, obs=obs, resets=resets)
    actions = np.argmax(q, axis=-1).astype(np.int32)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, new_hs=new_hs, q=q, actions=actions)


if __name__ == "__main__":
    main()
