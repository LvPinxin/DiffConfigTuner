from __future__ import annotations


def apply_scheduler(pipe, scheduler_name: str, base_config=None) -> None:
    scheduler_name = scheduler_name.lower()
    config = base_config if base_config is not None else pipe.scheduler.config
    if scheduler_name == "ddim":
        from diffusers import DDIMScheduler

        pipe.scheduler = DDIMScheduler.from_config(config)
    elif scheduler_name == "dpmpp_2m":
        from diffusers import DPMSolverMultistepScheduler

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(config)
    elif scheduler_name == "euler":
        from diffusers import EulerDiscreteScheduler

        pipe.scheduler = EulerDiscreteScheduler.from_config(config)
    elif scheduler_name == "lcm":
        from diffusers import LCMScheduler

        pipe.scheduler = LCMScheduler.from_config(config)
    else:
        raise ValueError(f"unsupported scheduler: {scheduler_name}")


def apply_attention(pipe, attn_impl: str) -> None:
    attn_impl = attn_impl.lower()
    if attn_impl == "xformers":
        if not hasattr(pipe, "enable_xformers_memory_efficient_attention"):
            raise RuntimeError("xformers attention is not supported by this pipeline")
        pipe.enable_xformers_memory_efficient_attention()
        return

    if attn_impl in {"sdpa", "vanilla", "flash_attn"}:
        _apply_attention_processors(pipe, attn_impl)
        return

    raise ValueError(f"unsupported attention implementation: {attn_impl}")


def _apply_attention_processors(pipe, attn_impl: str) -> None:
    # Diffusers has changed attention APIs across versions. Prefer the newer
    # component-level dispatcher when present, otherwise use stable processors
    # for SD UNet-style pipelines.
    runtime_name = {
        "sdpa": "native",
        "vanilla": "_native_math",
        "flash_attn": "flash",
    }[attn_impl]

    applied = False
    for component_name in ("unet", "transformer"):
        component = getattr(pipe, component_name, None)
        if component is not None and hasattr(component, "set_attention_backend"):
            component.set_attention_backend(runtime_name)
            applied = True

    if applied:
        return

    if attn_impl == "sdpa":
        for component_name in ("unet",):
            component = getattr(pipe, component_name, None)
            if component is not None and hasattr(component, "set_attn_processor"):
                from diffusers.models.attention_processor import AttnProcessor2_0

                component.set_attn_processor(AttnProcessor2_0())
                applied = True
    elif attn_impl == "vanilla":
        component = getattr(pipe, "unet", None)
        if component is not None and hasattr(component, "set_attn_processor"):
            from diffusers.models.attention_processor import AttnProcessor

            component.set_attn_processor(AttnProcessor())
            applied = True
        elif any(getattr(pipe, name, None) is not None for name in ("unet", "transformer")):
            # Some transformer-native Diffusers pipelines, such as PixArtAlpha
            # in diffusers 0.26, expose no attention processor setter. Their
            # default attention path is the vanilla fallback for our search
            # space, while optimized backends still remain unsupported above.
            applied = True

    if not applied:
        raise RuntimeError(f"{attn_impl} attention is not supported by this pipeline")
