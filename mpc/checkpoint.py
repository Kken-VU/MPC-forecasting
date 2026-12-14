from __future__ import annotations
import torch
import types
from pathlib import Path
from functools import partial
from .model import MyriadStepByStep, RFHeadDistribution, FusedTransformerLayer, MyriadStepByStep_Large, MyriadStepByStep_Large_Billiard
from .checkpoint_config import load_config, validate_model_config, validate_weight_config

def _compile_cudagraph_wrap(fn, mode: str="default"):
    compiled_fn = torch.compile(fn, dynamic=False, fullgraph=True, mode=mode)

    def wrapped_fn(*args, **kwargs):
        res = compiled_fn(*args, **kwargs)
        if isinstance(res, torch.Tensor):
            return res.clone()
        elif isinstance(res, tuple):
            return tuple(r.clone() if isinstance(r, torch.Tensor) else r for r in res)
        else:
            raise NotImplementedError(f"Unsupported return type: {type(res)}")

    return wrapped_fn


def get_model(model_id: str, checkpoint_path: str, compile_mode: str | None = "default", compile_full_head_sampling_loop: bool = False) -> MyriadStepByStep:
    checkpoint_path = Path(checkpoint_path)
    assert checkpoint_path.is_file(), f"Checkpoint path {checkpoint_path} does not exist or is not a file."

    config = load_config(checkpoint_path.parent.parent / "config.json")
    validate_model_config(config)
    state_dict = torch.load(checkpoint_path, weights_only=False, map_location="cpu")["model"]
    use_learned_taylor_confidence = any(k.startswith("taylor_conf_head.") for k in state_dict)
    use_dense_taylor_confidence = any(k.startswith("taylor_conf_head.cond_proj.") for k in state_dict)

    inferred_taylor_injection_location = "pre_query"
    taylor_integration_mode = config.get("taylor_integration_mode")
    if taylor_integration_mode is None:
        vector_film_out = state_dict.get(
            "transformer.embedder.taylor_vector_film.2.weight",
            state_dict.get("transformer.embedder.taylor_image_vector_film.2.weight"),
        )
        concat_out = state_dict.get(
            "transformer.embedder.taylor_concat_proj.2.weight",
            state_dict.get("transformer.embedder.taylor_image_concat_proj.2.weight"),
        )
        if vector_film_out is not None:
            taylor_integration_mode = "vector_film"
            if vector_film_out.shape[0] == 2048:
                inferred_taylor_injection_location = "post_embedder"
        elif concat_out is not None:
            taylor_integration_mode = "concat"
            if concat_out.shape[0] == 1024:
                inferred_taylor_injection_location = "post_embedder"
        elif use_learned_taylor_confidence:
            taylor_integration_mode = "scalar_gate"
        else:
            taylor_integration_mode = "none"
    taylor_injection_location = config.get("taylor_injection_location", inferred_taylor_injection_location)
    has_motion_taylor_modules = any(
        k.startswith("transformer.embedder.taylor_vector_film.")
        or k.startswith("transformer.embedder.taylor_concat_proj.")
        for k in state_dict
    )
    has_image_taylor_modules = any(
        k.startswith("transformer.embedder.taylor_image_vector_film.")
        or k.startswith("transformer.embedder.taylor_image_concat_proj.")
        for k in state_dict
    )
    if has_motion_taylor_modules and has_image_taylor_modules:
        inferred_taylor_fusion_stream = "both"
    elif has_image_taylor_modules:
        inferred_taylor_fusion_stream = "image"
    else:
        inferred_taylor_fusion_stream = "motion"
    taylor_fusion_stream = config.get("taylor_fusion_stream", inferred_taylor_fusion_stream)
    taylor_prior_query_strategy = config.get("taylor_prior_query_strategy", "constant")
    taylor_prior_control = config.get("taylor_prior_control", "spatial")
    taylor_estimator_input = config.get("taylor_estimator_input", "visual_sparse_motion")
    taylor_prior_source = config.get("taylor_prior_source", "learned")

    model = None
    if model_id == "openset":
        model = MyriadStepByStep_Large(
            learned_taylor_confidence=use_learned_taylor_confidence,
            dense_taylor_confidence=use_dense_taylor_confidence,
            taylor_integration_mode=taylor_integration_mode,
            taylor_injection_location=taylor_injection_location,
            taylor_fusion_stream=taylor_fusion_stream,
            taylor_prior_query_strategy=taylor_prior_query_strategy,
            taylor_prior_control=taylor_prior_control,
            taylor_estimator_input=taylor_estimator_input,
            taylor_prior_source=taylor_prior_source,
        )
    elif model_id == "billiard":
        model = MyriadStepByStep_Large_Billiard(
            learned_taylor_confidence=use_learned_taylor_confidence,
            dense_taylor_confidence=use_dense_taylor_confidence,
            taylor_integration_mode=taylor_integration_mode,
            taylor_injection_location=taylor_injection_location,
            taylor_fusion_stream=taylor_fusion_stream,
            taylor_prior_query_strategy=taylor_prior_query_strategy,
            taylor_prior_control=taylor_prior_control,
            taylor_estimator_input=taylor_estimator_input,
            taylor_prior_source=taylor_prior_source,
        )
    else:
        raise ValueError(f"Unknown model_id {model_id}")

    model_keys = set(model.state_dict().keys())
    old_dinov3_prefix = "image_embedder.model.model.layer."
    new_dinov3_prefix = "image_embedder.model.model.model.layer."
    if (
        any(k.startswith(old_dinov3_prefix) for k in state_dict)
        and any(k.startswith(new_dinov3_prefix) for k in model_keys)
    ):
        state_dict = {
            (new_dinov3_prefix + k[len(old_dinov3_prefix):] if k.startswith(old_dinov3_prefix) else k): v
            for k, v in state_dict.items()
        }

    validate_weight_config(config, use_learned_taylor_confidence, use_dense_taylor_confidence, inferred_taylor_fusion_stream)
    model.load_state_dict(state_dict, strict=True)

    model.eval()


    model.to(device="cuda:0", dtype=torch.float32)
    model.requires_grad_(False)

    if compile_mode is None or compile_mode.lower() in {"none", "off", "disable", "disabled", "false"}:
        return model

    if isinstance(model.distribution_head, RFHeadDistribution):
        model.distribution_head: RFHeadDistribution
        fwd = model.distribution_head.forward
        if hasattr(fwd, "_torchdynamo_orig_callable"):
            model.distribution_head.forward = partial(
                fwd._torchdynamo_orig_callable,
                self=model.distribution_head,
            )
        elif isinstance(fwd, types.MethodType):

            model.distribution_head.forward = fwd
        else:

            model.distribution_head.forward = partial(fwd, self=model.distribution_head)

        if not compile_full_head_sampling_loop:
            model.distribution_head.head.forward_cached = torch.compile(
                model.distribution_head.head.forward_cached, dynamic=False, fullgraph=True, mode=compile_mode
            )
        else:
            model.distribution_head.head.sample_inner = torch.compile(
                model.distribution_head.head.sample_inner, dynamic=False, fullgraph=True, mode=compile_mode
            )

    for layer in model.transformer.mid_level:
        layer: FusedTransformerLayer
        layer._fwd_1 = torch.compile(layer._fwd_1, dynamic=False, fullgraph=True, mode=compile_mode)




    model.transformer._fwd_1 = _compile_cudagraph_wrap(model.transformer._fwd_1)
    model.transformer.out_proj.forward = _compile_cudagraph_wrap(model.transformer.out_proj.forward)

    return model
