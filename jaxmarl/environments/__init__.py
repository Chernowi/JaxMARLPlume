"""
Environments package.

Keep imports lightweight: importing `jaxmarl.environments` should not eagerly
import JAX or every environment module. Individual env classes are imported
on-demand via `__getattr__`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    # Base types
    "MultiAgentEnv",
    "State",
    # MPE
    "SimpleMPE",
    "SimpleTagMPE",
    "SimpleWorldCommMPE",
    "SimpleSpreadMPE",
    "SimpleCryptoMPE",
    "SimpleSpeakerListenerMPE",
    "SimplePushMPE",
    "SimpleAdversaryMPE",
    "SimpleReferenceMPE",
    "SimpleFacmacMPE",
    "SimpleFacmacMPE3a",
    "SimpleFacmacMPE6a",
    "SimpleFacmacMPE9a",
    # SMAX
    "SMAX",
    "HeuristicEnemySMAX",
    "LearnedPolicyEnemySMAX",
    # Other envs
    "SwitchRiddle",
    "Overcooked",
    "overcooked_layouts",
    "OvercookedV2",
    "overcooked_v2_layouts",
    "Ant",
    "Humanoid",
    "Hopper",
    "Walker2d",
    "HalfCheetah",
    "Hanabi",
    "InTheGrid",
    "InTheGrid_2p",
    "InTheMatrix",
    "CoinGame",
    "JaxNav",
    "Plume",
    "PlumeGymEnv",
]


if TYPE_CHECKING:  # pragma: no cover
    from .multi_agent_env import MultiAgentEnv, State
    from .mpe import (
        SimpleAdversaryMPE,
        SimpleCryptoMPE,
        SimpleFacmacMPE,
        SimpleFacmacMPE3a,
        SimpleFacmacMPE6a,
        SimpleFacmacMPE9a,
        SimpleMPE,
        SimplePushMPE,
        SimpleReferenceMPE,
        SimpleSpeakerListenerMPE,
        SimpleSpreadMPE,
        SimpleTagMPE,
        SimpleWorldCommMPE,
    )
    from .smax import HeuristicEnemySMAX, LearnedPolicyEnemySMAX, SMAX
    from .switch_riddle import SwitchRiddle
    from .overcooked import Overcooked, overcooked_layouts
    from .overcooked_v2 import OvercookedV2, overcooked_v2_layouts
    from .mabrax import Ant, HalfCheetah, Hopper, Humanoid, Walker2d
    from .hanabi import Hanabi
    from .storm import InTheGrid, InTheGrid_2p, InTheMatrix
    from .coin_game import CoinGame
    from .jaxnav import JaxNav
    from .plume import Plume, PlumeGymEnv


def __getattr__(name: str):
    if name in {"MultiAgentEnv", "State"}:
        from .multi_agent_env import MultiAgentEnv, State

        return {"MultiAgentEnv": MultiAgentEnv, "State": State}[name]

    if name in {
        "SimpleMPE",
        "SimpleTagMPE",
        "SimpleWorldCommMPE",
        "SimpleSpreadMPE",
        "SimpleCryptoMPE",
        "SimpleSpeakerListenerMPE",
        "SimplePushMPE",
        "SimpleAdversaryMPE",
        "SimpleReferenceMPE",
        "SimpleFacmacMPE",
        "SimpleFacmacMPE3a",
        "SimpleFacmacMPE6a",
        "SimpleFacmacMPE9a",
    }:
        from . import mpe as _mpe

        return getattr(_mpe, name)

    if name in {"SMAX", "HeuristicEnemySMAX", "LearnedPolicyEnemySMAX"}:
        from . import smax as _smax

        return getattr(_smax, name)

    if name == "SwitchRiddle":
        from .switch_riddle import SwitchRiddle

        return SwitchRiddle

    if name in {"Overcooked", "overcooked_layouts"}:
        from .overcooked import Overcooked, overcooked_layouts

        return {"Overcooked": Overcooked, "overcooked_layouts": overcooked_layouts}[name]

    if name in {"OvercookedV2", "overcooked_v2_layouts"}:
        from .overcooked_v2 import OvercookedV2, overcooked_v2_layouts

        return {"OvercookedV2": OvercookedV2, "overcooked_v2_layouts": overcooked_v2_layouts}[name]

    if name in {"Ant", "Humanoid", "Hopper", "Walker2d", "HalfCheetah"}:
        from . import mabrax as _mabrax

        return getattr(_mabrax, name)

    if name == "Hanabi":
        from .hanabi import Hanabi

        return Hanabi

    if name in {"InTheGrid", "InTheGrid_2p", "InTheMatrix"}:
        from . import storm as _storm

        return getattr(_storm, name)

    if name == "CoinGame":
        from .coin_game import CoinGame

        return CoinGame

    if name == "JaxNav":
        from .jaxnav import JaxNav

        return JaxNav

    if name in {"Plume", "PlumeGymEnv"}:
        from .plume import Plume, PlumeGymEnv

        return {"Plume": Plume, "PlumeGymEnv": PlumeGymEnv}[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

