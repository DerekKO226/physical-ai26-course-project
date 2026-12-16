"""Make LeRobot 0.4.4's GR00T N1.5 policy train and run on pre-Ampere GPUs (Tesla T4, sm_75).

Activated by `sitecustomize.py` in this folder when `GROOT_T4_PATCH=1` and the folder is on
PYTHONPATH. Nothing in LeRobot or the repository is edited; the patches are applied when the
patched modules are first imported, so the same command lines (`lerobot-train`,
`scripts/rollout.py --policy_type=lerobot-groot`) work unchanged.

What stock GR00T needs that a T4 lacks, and what the patch does instead:

1. FlashAttention 2 (sm_80+). The Eagle 2.5 backbone forces `flash_attention_2` on its SigLIP vision
   tower and its config defaults the Qwen3 LLM to it. Every transformers model whose config asks for
   `flash_attention_2` is switched to PyTorch SDPA (or eager when the class has no SDPA support).
2. bf16 tensor cores (sm_80+). GR00T autocasts to bf16. With `--policy.use_bf16=false`, the model
   (`GR00TN15.forward` / `get_action`) runs under fp16 autocast instead (`GROOT_T4_DTYPE`, default
   float16); training additionally relies on Accelerate's fp16 GradScaler
   (`ACCELERATE_MIXED_PRECISION=fp16`), which needs the trainable parameters in fp32.
3. Memory (15 GB VRAM, 12 GB host RAM). The 3B base model is loaded directly in half precision, so
   it never exists in fp32 in host RAM; then only the trainable parameters are upcast to fp32, which
   the optimizer and GradScaler need. Frozen weights stay in half precision on the GPU.
4. Checkpoints (12 GB host RAM). safetensors serializes a state dict in memory, so the full 6 GB policy
   plus 4 GB of AdamW state cannot be saved beside the training process. Checkpoints store only the
   trainable parameters (the frozen ones equal the base model and are rebuilt from it at load), and the
   optimizer state is skipped unless GROOT_T4_SAVE_OPTIMIZER=1.

Environment variables:
    GROOT_T4_PATCH=1            enable (read by sitecustomize.py)
    GROOT_T4_DTYPE=float16      dtype of frozen weights and autocast (float16 | bfloat16)
    GROOT_T4_VERBOSE=1          print what was patched
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.util
import os
import sys

_VERBOSE = os.environ.get("GROOT_T4_VERBOSE", "1") == "1"


def _log(msg: str) -> None:
    if _VERBOSE:
        print(f"[groot-t4] {msg}", flush=True)


def _dtype():
    import torch

    name = os.environ.get("GROOT_T4_DTYPE", "float16")
    return {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[name]


# ---------------------------------------------------------------------------
# 1. attention: flash_attention_2 -> sdpa
# ---------------------------------------------------------------------------
def _patch_transformers_modeling_utils(mod) -> None:
    PreTrainedModel = mod.PreTrainedModel
    if getattr(PreTrainedModel, "_groot_t4_patched", False):
        return
    original_init = PreTrainedModel.__init__

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        impl = getattr(config, "_attn_implementation", None)
        if impl == "flash_attention_2":
            new = "sdpa" if getattr(type(self), "_supports_sdpa", False) else "eager"
            config._attn_implementation = new
            _log(f"{type(self).__name__}: attention flash_attention_2 -> {new}")
        return original_init(self, config, *args, **kwargs)

    PreTrainedModel.__init__ = __init__
    PreTrainedModel._groot_t4_patched = True
    _log("transformers.PreTrainedModel: flash_attention_2 requests are redirected")


# ---------------------------------------------------------------------------
# 2./3. GR00T model loading in half precision, fp32 trainable params
# ---------------------------------------------------------------------------
def _patch_groot_n1(mod) -> None:
    import torch

    GR00TN15 = mod.GR00TN15
    original = GR00TN15.from_pretrained.__func__

    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        dtype = _dtype()
        kwargs.setdefault("dtype", dtype)
        # GROOT_T4_LOAD_DEVICE=cuda builds the model on the GPU (device_map): the default builds it in host
        # RAM first, ~6 GB that does not fit next to Isaac Sim in a 12 GB Colab VM (rollout OOM).
        load_device = os.environ.get("GROOT_T4_LOAD_DEVICE")
        if load_device:
            kwargs.setdefault("device_map", load_device)
        model = original(cls, pretrained_model_name_or_path, **kwargs)
        # `dtype` does not reach every submodule: the Eagle backbone is built with AutoModel.from_config
        # inside GR00TN15.__init__ and keeps the dtype of its own config (bf16). Cast explicitly: trainable
        # parameters to fp32 (optimizer state, GradScaler), frozen floating-point parameters to `dtype`.
        trainable = frozen = 0
        dtypes: dict[str, int] = {}
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
                trainable += p.numel()
            else:
                if p.is_floating_point() and p.dtype != dtype:
                    p.data = p.data.to(dtype)
                frozen += p.numel()
            dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
        # transformers builds the model with `dtype` as the default dtype, so plain tensors created in
        # __init__ are half precision too: the flow-matching timestep Beta distribution would sample in
        # fp16, which torch does not implement ("dirichlet" not implemented for 'Half').
        head = model.action_head
        if hasattr(head, "beta_dist"):
            from torch.distributions import Beta

            head.beta_dist = Beta(
                head.beta_dist.concentration1.float().cpu(), head.beta_dist.concentration0.float().cpu()
            )
        model.compute_dtype = "bfloat16" if dtype is torch.bfloat16 else "float16"
        model.config.compute_dtype = model.compute_dtype
        _log(
            f"GR00TN15 loaded: frozen {frozen / 1e6:.0f}M params, trainable {trainable / 1e6:.0f}M params; "
            f"actual dtypes {', '.join(f'{k} {v / 1e6:.0f}M' for k, v in sorted(dtypes.items()))}; "
            f"compute {model.compute_dtype}"
        )
        return model

    GR00TN15.from_pretrained = classmethod(from_pretrained)

    # GrootPolicy.forward / predict_action_chunk call the model inside
    # `torch.autocast(dtype=torch.bfloat16, enabled=config.use_bf16)`. With use_bf16=false that block
    # *disables* autocast, overriding any outer fp16 autocast (Accelerate's), so the fp16 frozen weights
    # would meet fp32 trainable weights unconverted. Re-enable autocast one level deeper, around the model.
    def _autocast(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if getattr(self, "compute_dtype", None) != "float16":  # not loaded by this patch / bf16 mode
                return fn(self, *args, **kwargs)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                return fn(self, *args, **kwargs)

        return wrapper

    GR00TN15.forward = _autocast(GR00TN15.forward)
    GR00TN15.get_action = _autocast(GR00TN15.get_action)
    _log("GR00TN15.forward/get_action run under float16 autocast when loaded in float16")


# ---------------------------------------------------------------------------
# 4. checkpoints that fit in 12 GB of host RAM
# ---------------------------------------------------------------------------
_TRAINABLE_ONLY = "groot_t4_trainable_only"


def _patch_modeling_groot(mod) -> None:
    """Save only the trainable parameters (and buffers) of a GrootPolicy; load them over the base model.

    safetensors serializes a whole state dict into one in-memory buffer, so saving the full 2.4B-param
    policy (6 GB) next to the running training process exceeds a 12 GB VM. The frozen parameters are
    byte-identical to the base model (`config.base_model_path`), which GrootPolicy(config) loads anyway, so
    they need not be stored: the checkpoint shrinks to the 518M trainable parameters (2 GB in fp32).
    Loading such a checkpoint (marked in the safetensors metadata) builds the policy from the base model and
    then loads the stored tensors with strict=False, checking that only frozen parameters were missing.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    GrootPolicy = mod.GrootPolicy
    original_load = GrootPolicy._load_as_safetensor.__func__

    def _save_pretrained(self, save_directory):
        self.config._save_pretrained(save_directory)
        model = self.module if hasattr(self, "module") else self
        params = dict(model.named_parameters())
        state = {
            k: v.detach().contiguous()
            for k, v in model.state_dict().items()
            if k not in params or params[k].requires_grad  # buffers + trainable parameters
        }
        save_file(state, str(save_directory / "model.safetensors"), metadata={_TRAINABLE_ONLY: "1"})
        _log(f"saved {len(state)} trainable tensors ({sum(v.numel() for v in state.values()) / 1e6:.0f}M values) "
             f"to {save_directory}; frozen weights come from {self.config.base_model_path}")

    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        with safe_open(model_file, framework="pt") as f:
            partial = (f.metadata() or {}).get(_TRAINABLE_ONLY) == "1"
        if not partial:
            return original_load(cls, model, model_file, map_location, strict)
        # with GROOT_T4_LOAD_DEVICE the trained tensors go straight to that device, not through host RAM
        device = os.environ.get("GROOT_T4_LOAD_DEVICE") or str(map_location)
        state = load_file(model_file, device=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in {model_file}: {unexpected[:5]}")
        params = dict(model.named_parameters())
        not_frozen = [k for k in missing if k in params and params[k].requires_grad]
        if not_frozen:
            raise RuntimeError(f"trainable parameters missing from {model_file}: {not_frozen[:5]}")
        _log(f"loaded {len(state)} trained tensors from {model_file}; {len(missing)} frozen tensors from the base model")
        return model.to(device)

    GrootPolicy._save_pretrained = _save_pretrained
    GrootPolicy._load_as_safetensor = classmethod(_load_as_safetensor)
    _log("GrootPolicy checkpoints store trainable parameters only")


def _patch_train_utils(mod) -> None:
    """Skip the optimizer state in checkpoints (AdamW moments of 518M params = 4 GB, serialized in RAM)."""
    if os.environ.get("GROOT_T4_SAVE_OPTIMIZER") == "1":
        return
    mod.save_optimizer_state = lambda optimizer, save_dir: _log(
        "optimizer state not saved (GROOT_T4_SAVE_OPTIMIZER=1 to save it); --resume restarts AdamW moments"
    )


# ---------------------------------------------------------------------------
# post-import hook
# ---------------------------------------------------------------------------
_PATCHES = {
    "transformers.modeling_utils": _patch_transformers_modeling_utils,
    "lerobot.policies.groot.groot_n1": _patch_groot_n1,
    "lerobot.policies.groot.modeling_groot": _patch_modeling_groot,
    "lerobot.utils.train_utils": _patch_train_utils,
}


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader, patch):
        self._loader = loader
        self._patch = patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._patch(module)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        patch = _PATCHES.get(fullname)
        if patch is None:
            return None
        # Find the real spec with the remaining finders, then wrap its loader.
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader, patch)
                return spec
        return None


def install() -> None:
    if any(isinstance(f, _PostImportFinder) for f in sys.meta_path):
        return
    for name, patch in _PATCHES.items():  # already imported (unlikely from sitecustomize)
        if name in sys.modules:
            patch(sys.modules[name])
    sys.meta_path.insert(0, _PostImportFinder())
