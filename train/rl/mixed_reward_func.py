"""Mixed render-free reward: per-prompt routing to multiple Code RMs.

Routing follows the dataset ``task`` field (one Code RM per task). Because
routing is per-prompt, every GRPO group is scored by exactly one RM, so the
trainer's group-relative advantage normalization automatically equalizes
reward scales across RMs.

Route config comes from ``MIXED_REWARD_ROUTES_JSON`` (env or kwarg), e.g.::

    {
      "default": {"model_path": "/path/to/hps_code_rm"},
      "routes": {
        "ocr":     {"model_path": "/path/to/ocr_code_rm"},
        "geneval": {"model_path": "/path/to/geneval_code_rm"}
      }
    }

Each route accepts ``tokenizer_path`` (the UniAR checkpoint the Code RM was
trained with; falls back to ``TOKEN_REWARD_TOKENIZER_PATH``) and optionally
``batch_size``.
"""

import json
import os
from collections import defaultdict

import torch

_SCORERS = {}


def _build_scorer(route):
    from token_reward.scorer import TokenRewardScorer

    model_path = route["model_path"]
    if model_path in _SCORERS:
        return _SCORERS[model_path]

    scorer = TokenRewardScorer(
        model_path=model_path,
        tokenizer_path=route.get("tokenizer_path"),
        device=route.get("device"),
        batch_size=int(route.get("batch_size", 16)),
    )
    _SCORERS[model_path] = scorer
    return scorer


def _load_routes(kwargs):
    raw = (
        kwargs.get("mixed_reward_routes_json")
        or os.environ.get("MIXED_REWARD_ROUTES_JSON")
    )
    if not raw:
        raise ValueError(
            "mixed_token_reward requires MIXED_REWARD_ROUTES_JSON "
            "(env or kwarg) with 'default' and 'routes'"
        )
    if isinstance(raw, str):
        routes = json.loads(raw)
    else:
        routes = raw
    if "default" not in routes:
        raise ValueError("MIXED_REWARD_ROUTES_JSON must define a 'default' route")
    return routes


def mixed_token_reward(images=None, **kwargs):
    del images
    visual_codes = kwargs.get("visual_codes")
    if visual_codes is None:
        raise ValueError("mixed_token_reward requires visual_codes")

    prompts = kwargs.get("raw_prompt") or kwargs.get("prompts") or kwargs.get("prompt")
    if prompts is None:
        raise ValueError("mixed_token_reward requires raw_prompt/prompts")

    tasks = kwargs.get("task")
    n = len(prompts)
    if tasks is None:
        tasks = [None] * n
    if len(tasks) != n:
        raise ValueError(f"task/prompts length mismatch: {len(tasks)} vs {n}")

    routes = _load_routes(kwargs)
    route_table = routes.get("routes", {})
    default_route = routes["default"]

    # Resolve per-sample route keys
    keys = []
    for t in tasks:
        keys.append(t if t in route_table else "__default__")

    # Batch samples by route for efficient scorer forward passes
    visual_codes = visual_codes.cpu() if isinstance(visual_codes, torch.Tensor) else torch.tensor(visual_codes)
    visual_mask = kwargs.get("visual_mask")
    if visual_mask is not None and not isinstance(visual_mask, torch.Tensor):
        visual_mask = torch.tensor(visual_mask)
    if visual_mask is not None:
        visual_mask = visual_mask.cpu()

    rewards = [None] * n
    components = defaultdict(list)
    for key in set(keys):
        idx = [i for i, k in enumerate(keys) if k == key]
        route = default_route if key == "__default__" else route_table[key]
        scorer = _build_scorer(route)
        sub_prompts = [prompts[i] for i in idx]
        sub_codes = visual_codes[idx]
        sub_mask = visual_mask[idx] if visual_mask is not None else None
        result = scorer.score(sub_prompts, sub_codes, visual_mask=sub_mask)
        sub_rewards = result["reward"]
        sub_rewards = sub_rewards.tolist() if hasattr(sub_rewards, "tolist") else list(sub_rewards)
        for pos, i in enumerate(idx):
            rewards[i] = float(sub_rewards[pos])
        # Component tracking per route key (for logging)
        for comp_name, comp_vals in result.items():
            if comp_name == "reward":
                continue
            comp_vals = comp_vals.tolist() if hasattr(comp_vals, "tolist") else list(comp_vals)
            for pos, i in enumerate(idx):
                components[f"{key}/{comp_name}"].append(float(comp_vals[pos]))

    if any(r is None for r in rewards):
        raise RuntimeError("mixed_token_reward left some rewards unset")

    return {
        "rewards": rewards,
        "components": {},
    }


mixed_token_reward.requires_visual_codes = True
