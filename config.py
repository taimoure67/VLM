from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


Backend = Literal["qwen2vl", "internvl2"]


@dataclass
class ModelConfig:
    backend: Backend = "qwen2vl"

    # Qwen2-VL: "Qwen/Qwen2-VL-7B-Instruct", "Qwen/Qwen2-VL-2B-Instruct"
    # InternVL2: "OpenGVLab/InternVL2-8B", "OpenGVLab/InternVL2-2B"
    model_id: str = "Qwen/Qwen2-VL-7B-Instruct"

    # None | "4bit" | "8bit" — requires bitsandbytes
    quantization: Optional[Literal["4bit", "8bit"]] = None

    max_new_tokens: int = 1024
    do_sample: bool = False

    # Qwen2-VL visual token budget (passed to AutoProcessor)
    min_pixels: int = 256 * 28 * 28    # ~200k pixels
    max_pixels: int = 1280 * 28 * 28   # ~1M pixels

    # InternVL2 dynamic tiling limit per image
    internvl_max_num_tiles: int = 12
