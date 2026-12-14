import json
from pathlib import Path


def load_config(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing configuration: {path}. Keep run/config.json alongside "
            "run/checkpoints/checkpoint_*.pt; do not infer MPC settings from weights."
        )
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")
    return config


def validate_model_config(config):
    for key in ("use_learned_taylor_confidence", "use_dense_taylor_confidence"):
        if type(config.get(key)) is not bool:
            raise ValueError(f"Configuration must explicitly specify boolean {key}.")
    if config["use_learned_taylor_confidence"]:
        if not config["use_dense_taylor_confidence"]:
            raise ValueError("This release requires dense motion-prior conditioning.")
        choices = {
            "taylor_integration_mode": {"none", "scalar_gate", "vector_film", "concat"},
            "taylor_injection_location": {"pre_query", "post_query", "post_embedder"},
            "taylor_fusion_stream": {"image", "motion", "both"},
            "taylor_prior_query_strategy": {"constant", "static", "dynamic"},
        }
        for key, values in choices.items():
            if config.get(key) not in values:
                raise ValueError(f"Explicit {key} required; expected one of {sorted(values)}.")


def validate_weight_config(config, learned, dense, stream):
    if config["use_learned_taylor_confidence"] != learned:
        raise ValueError("Configuration and weights disagree on learned motion prior.")
    if config["use_dense_taylor_confidence"] != dense:
        raise ValueError("Configuration and weights disagree on dense motion prior.")
    if learned and config["taylor_integration_mode"] in {"vector_film", "concat"}:
        if config["taylor_fusion_stream"] != stream:
            raise ValueError("Configuration and weights disagree on conditioning streams.")
