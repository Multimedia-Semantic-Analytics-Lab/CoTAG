"""Code-Space MOPD reward: teacher log-probability of the student's code rollouts.

Instead of decoding rollouts to pixels, the frozen teacher (a UniAR
specialist obtained with Code-Space GRPO) scores the rollout codes directly
through the same ``is_vistok_pred`` forward the trainer uses. Each sample is
scored by the teacher routed from its prompt ``task``. The reward function
returns the teacher's per-token log-probs; the trainer turns them into the
clipped per-token advantage and the dense MOPD loss.

Teacher config comes from ``OPD_TEACHERS_JSON`` (env or kwarg)::

    {
      "base": "/path/to/UniAR-SFT",   # tokenizer / processor only
      "default": {"full_checkpoint": "/path/to/hps_specialist"},
      "routes": {
        "ocr":     {"full_checkpoint": "/path/to/ocr_specialist"},
        "geneval": {"full_checkpoint": "/path/to/geneval_specialist"}
      }
    }

Each teacher is its own frozen model: one GPU-resident, the rest on CPU,
swapped in when their route is scored.
"""

import json
import os
from pathlib import Path
from typing import Optional

import torch

_TEACHER = None


def _add_sys_paths():
    _script_dir = Path(__file__).resolve().parent
    _rl_root = _script_dir                      # train/rl (contains dataset.py)
    _trl_root = _script_dir / "trl"             # vendored trl (contains trl/ package)
    _root = _script_dir.parents[1]              # repo root (contains uniar/)
    for _p in [_root, _trl_root, _rl_root]:
        if str(_p) not in os.sys.path and _p.exists():
            os.sys.path.insert(0, str(_p))


class _OpdTeacher:
    def __init__(self, base_path: str, routes: dict, device: Optional[str] = None,
                 batch_size: int = 4, image_height: int = 512, image_width: int = 512):
        from transformers import AutoProcessor

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.image_height = image_height
        self.image_width = image_width

        full_teachers = {}
        if routes.get("default", {}).get("full_checkpoint"):
            full_teachers["__default__"] = routes["default"]["full_checkpoint"]
        for task, route in routes.get("routes", {}).items():
            if route.get("full_checkpoint"):
                full_teachers[task] = route["full_checkpoint"]
        if not full_teachers:
            raise ValueError("OPD_TEACHERS_JSON must define at least one 'full_checkpoint'")

        if len(full_teachers) == 1:
            key, path = next(iter(full_teachers.items()))
            self.models = {key: self._load_full_teacher(path, self.device)}
            self._active_key = key
        else:
            active = "__default__" if "__default__" in full_teachers else next(iter(full_teachers))
            self.models = {
                key: self._load_full_teacher(path, self.device if key == active else "cpu")
                for key, path in full_teachers.items()
            }
            self._active_key = active
        self.model = self.models[self._active_key]
        self.route_keys = set(self.models)

        self.processor = AutoProcessor.from_pretrained(base_path, padding_side="left")
        from uniar import CHAT_TEMPLATE
        self.processor.chat_template = CHAT_TEMPLATE

    def _load_full_teacher(self, path: str, device):
        from uniar import UniARForConditionalGeneration
        model = UniARForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, ignore_mismatched_sizes=True,
            _attn_implementation="eager",
        )
        model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def _activate_full(self, key: str):
        """Swap the GPU-resident teacher for `key`'s route.

        Demote the active teacher to CPU first (freeing its GPU memory)
        before promoting the target, so peak GPU usage stays at one teacher.
        """
        key = key if key in self.models else "__default__"
        if key == self._active_key:
            return
        self.models[self._active_key].to("cpu")
        torch.cuda.empty_cache()
        self.models[key].to(self.device)
        self._active_key = key
        self.model = self.models[key]

    @torch.no_grad()
    def score(self, prompts, visual_codes, tasks=None):
        """Per-token teacher logp [n, T'] for each (prompt, codes) pair.

        Every sample is scored by the teacher routed from its task field
        (one-hot routing). Samples whose task has no route fall back to the
        default teacher.
        """
        _add_sys_paths()
        from dataset import RLDataset

        # Reuse the dataset's exact prompt construction (chat template +
        # <image_gen> marker + <|vision_start|>).
        ds = RLDataset.__new__(RLDataset)
        ds.processor = self.processor
        ds.prompt_key = "instruction"
        ds.ar_height = self.image_height
        ds.ar_width = self.image_width
        patch = self.model.config.vision_config.patch_size
        merge = self.model.config.vision_config.spatial_merge_size
        ds.downsample_factor = patch * merge

        n = len(prompts)
        if tasks is None:
            tasks = [None] * n
        # Group sample indices by teacher route
        route_keys = [t if t in self.route_keys else "__default__" for t in tasks]

        per_token = torch.full((n, self._flat_T(visual_codes)), float("nan"))
        for key in set(route_keys):
            idx = [i for i, k in enumerate(route_keys) if k == key]
            for start in range(0, len(idx), self.batch_size):
                chunk = idx[start:start + self.batch_size]
                logps = self._forward_logps(ds, prompts, visual_codes, chunk, key)
                for pos, i in enumerate(chunk):
                    per_token[i] = logps[pos].cpu()

        if torch.isnan(per_token).any():
            raise RuntimeError("opd per-token scoring left rows unset")
        return per_token

    def _flat_T(self, visual_codes):
        # codes [n, T, levels, merge, dim] flatten to T*levels*merge*dim
        t = visual_codes.shape[1]
        for s in visual_codes.shape[2:]:
            t *= s
        return t

    @torch.no_grad()
    def _forward_logps(self, ds, prompts, visual_codes, chunk, key):
        """Per-token teacher logp [len(chunk), T'] for the given route key."""
        from trl.trainer.utils import selective_log_softmax  # noqa: vendored trl
        from dataset import RLDataset

        batch_prompts = [prompts[i] for i in chunk]
        batch_codes = visual_codes[chunk].to(self.device)
        b = len(batch_prompts)

        texts = [RLDataset._build_prompt(ds, str(p)) for p in batch_prompts]
        placeholder = torch.full(
            (b, batch_codes.shape[1]),
            self.model.config.image_token_id,
            dtype=torch.long, device=self.device,
        )
        encoded = self.processor.tokenizer(
            texts, padding=True, truncation=True, max_length=512,
            return_tensors="pt", add_special_tokens=False,
        )
        input_ids = torch.cat([encoded["input_ids"].to(self.device), placeholder], dim=1)
        attention_mask = torch.cat([
            encoded["attention_mask"].to(self.device),
            torch.ones_like(placeholder),
        ], dim=1)

        patch = self.model.config.vision_config.patch_size
        grid = torch.tensor(
            [1, self.image_height // patch, self.image_width // patch],
            device=self.device, dtype=torch.long,
        ).unsqueeze(0).expand(b, -1)

        self._activate_full(key)
        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=grid,
            online_rollout_codes=batch_codes,
            is_vistok_pred=True,
            use_cache=False,
        ).logits

        logits = logits.float()
        logits_to_keep = batch_codes.size(1)
        logits = logits[:, -logits_to_keep:, :]
        flat_logits = logits.flatten(1, 4)
        flat_codes = batch_codes.flatten(1, 4).long()
        return selective_log_softmax(flat_logits, flat_codes)  # (B, T')


def _get_teacher(kwargs):
    global _TEACHER
    config_raw = (
        kwargs.get("opd_teachers_json")
        or os.environ.get("OPD_TEACHERS_JSON")
    )
    if not config_raw:
        raise ValueError("opd_token_reward requires OPD_TEACHERS_JSON (env or kwarg)")
    routes = json.loads(config_raw) if isinstance(config_raw, str) else config_raw
    base = routes.get("base")
    if not base:
        raise ValueError("OPD_TEACHERS_JSON must define 'base'")

    device = kwargs.get("opd_teacher_device") or os.environ.get("OPD_TEACHER_DEVICE")
    batch_size = int(kwargs.get("opd_teacher_batch_size")
                     or os.environ.get("OPD_TEACHER_BATCH_SIZE", "4"))
    image_height = int(kwargs.get("opd_teacher_image_height")
                       or os.environ.get("OPD_TEACHER_IMAGE_HEIGHT", "512"))
    image_width = int(kwargs.get("opd_teacher_image_width")
                      or os.environ.get("OPD_TEACHER_IMAGE_WIDTH", "512"))

    cache_key = json.dumps([base, routes, device, batch_size], sort_keys=True)
    if _TEACHER is None or getattr(_TEACHER, "_cache_key", None) != cache_key:
        _TEACHER = _OpdTeacher(base, routes, device=device, batch_size=batch_size,
                               image_height=image_height, image_width=image_width)
        _TEACHER._cache_key = cache_key
    return _TEACHER


def opd_token_reward(images=None, **kwargs):
    del images
    visual_codes = kwargs.get("visual_codes")
    if visual_codes is None:
        raise ValueError("opd_token_reward requires visual_codes")
    prompts = kwargs.get("raw_prompt") or kwargs.get("prompts") or kwargs.get("prompt")
    if prompts is None:
        raise ValueError("opd_token_reward requires raw_prompt/prompts")
    tasks = kwargs.get("task")

    if not isinstance(visual_codes, torch.Tensor):
        visual_codes = torch.tensor(visual_codes)
    visual_codes = visual_codes.cpu()

    teacher = _get_teacher(kwargs)
    per_token = teacher.score(
        list(prompts), visual_codes,
        tasks=list(tasks) if tasks else None,
    )
    return {
        "rewards": per_token.mean(dim=1).tolist(),  # logged metric only
        "components": {},
        "per_token_logps": per_token,              # [n, T'] tensor
    }


opd_token_reward.requires_visual_codes = True
