"""vLLM plugin (entry point `vllm.general_plugins`): registers the config,
marks the model type as MLA, and registers the model class. vLLM calls
`register()` in every process it starts."""
from .config import MODEL_TYPE, ModernMLAConfig

ARCH = "ModernForCausalLM"


def register() -> None:
    from transformers import AutoConfig
    from vllm import ModelRegistry
    from vllm.transformers_utils import config as vllm_config_utils
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS,
        ModelArchConfigConvertorBase,
    )

    try:
        AutoConfig.register(MODEL_TYPE, ModernMLAConfig)
    except ValueError:  # already registered in this process
        pass
    vllm_config_utils._CONFIG_REGISTRY[MODEL_TYPE] = ModernMLAConfig

    class ModernArchConfigConvertor(ModelArchConfigConvertorBase):
        # vLLM decides "MLA" from a fixed list of DeepSeek-like model types
        def is_deepseek_mla(self) -> bool:
            return True

    MODEL_ARCH_CONFIG_CONVERTORS[MODEL_TYPE] = ModernArchConfigConvertor

    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, "modern_vllm.model:ModernForCausalLM")
