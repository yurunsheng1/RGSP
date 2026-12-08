MULTIMODAL_COMPONENT_PATHS = (
    "visual",
    "vision_tower",
    "vision_model",
    "audio_tower",
    "embed_audio",
    "embed_vision",
    "multi_modal_projector",
    "multimodal_projector",
    "model.visual",
    "model.vision_tower",
    "model.vision_model",
    "model.audio_tower",
    "model.embed_audio",
    "model.embed_vision",
    "model.multi_modal_projector",
    "model.multimodal_projector",
)


def resolve_module_path(root, path: str):
    current = root
    for attr in path.split("."):
        current = getattr(current, attr, None)
        if current is None:
            return None
    return current


def freeze_multimodal_components(model, paths: tuple[str, ...] = MULTIMODAL_COMPONENT_PATHS) -> list[str]:
    frozen_paths = []
    frozen_module_ids = set()

    for path in paths:
        module = resolve_module_path(model, path)
        if module is None or id(module) in frozen_module_ids:
            continue
        if not hasattr(module, "requires_grad_"):
            continue

        module.requires_grad_(False)
        frozen_paths.append(path)
        frozen_module_ids.add(id(module))

    return frozen_paths
