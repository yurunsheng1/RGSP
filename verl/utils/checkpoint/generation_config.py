from transformers import GenerationConfig, PreTrainedModel


def save_generation_config_for_model(model: PreTrainedModel, hf_path: str, rank: int) -> None:
    generation_config = getattr(model, "generation_config", None)
    derived_from_model_config = False

    if generation_config is None:
        derived_from_model_config = True
        try:
            generation_config = GenerationConfig.from_model_config(model.config)
        except Exception as exc:
            print(
                f"[rank-{rank}]: Skipping generation_config save because the model has no "
                f"generation_config and deriving it from model config failed: {exc!r}."
            )
            return

        print(f"[rank-{rank}]: Model has no generation_config; saving one derived from model config.")

    try:
        generation_config.save_pretrained(hf_path)
    except Exception as exc:
        if not derived_from_model_config:
            raise

        print(
            f"[rank-{rank}]: Skipping derived generation_config save because validation or "
            f"serialization failed: {exc!r}."
        )
