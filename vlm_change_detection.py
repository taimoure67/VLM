from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

import torch
from PIL import Image

if TYPE_CHECKING:
    from config import ModelConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

CHANGE_DETECTION_PROMPT = """\
You are an expert geospatial intelligence analyst. Your mission is to perform \
a change detection analysis on the two satellite images provided, Image A and Image B.

Your Task:
1. Analyze and Compare: Carefully examine both images to identify significant, \
man-made changes to the scene.
2. Ignore Superficial Variations: You MUST disregard differences that are not \
related to actual changes on the ground. These include:
   * Changes in sun angle and shadow direction.
   * Minor shifts in the camera or satellite viewing angle.
   * Differences in time of day or atmospheric conditions (e.g., lighting, haze).
   * Seasonal vegetation changes (unless related to construction or new activity).
3. Focus on Significant Changes: Your analysis must focus exclusively on \
substantive alterations. Look for:
   * New Structures: Any new buildings, foundations, or construction that \
appears in Image B but not in Image A.
   * Altered Structures: Modifications, extensions, or damage to existing buildings.
   * New Objects: The appearance of new vehicles, aircraft, shipping containers, \
or other large, man-made objects.
   * Removed Objects: The disappearance of objects that were present in Image A.
   * Ground Disturbance: New roads, land clearing, excavation, or significant \
changes in terrain.

Required Output:
Provide your analysis in two parts:
* Conclusion: Start with a one-sentence summary stating whether significant \
changes were detected.
* Detailed Findings: Follow with a bulleted list detailing each specific change \
you identified. If no changes were found, simply state \
"No significant changes detected.\""""

# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class ChangeDetectionResult:
    conclusion: str
    findings: List[str]
    raw_response: str
    image_a_path: str
    image_b_path: str
    model_id: str


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class ChangeDetector:
    """VLM-based satellite image change detector.

    Supports Qwen2-VL (primary) and InternVL2 (alternative) backends.
    """

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        from config import ModelConfig

        self.config = config or ModelConfig()
        self.model = None
        self.processor = None   # Qwen2-VL
        self.tokenizer = None   # InternVL2

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Load model and processor/tokenizer into GPU memory."""
        if self.config.backend == "qwen2vl":
            self._load_qwen2vl()
        elif self.config.backend == "internvl2":
            self._load_internvl2()
        else:
            raise ValueError(f"Unknown backend: {self.config.backend!r}")

    def detect_changes(
        self,
        image_a_path: str | Path,
        image_b_path: str | Path,
    ) -> ChangeDetectionResult:
        """Run change detection on two satellite images."""
        if self.model is None:
            raise RuntimeError("Call load_model() before detect_changes().")

        image_a_path = Path(image_a_path)
        image_b_path = Path(image_b_path)

        for p in (image_a_path, image_b_path):
            if not p.exists():
                raise FileNotFoundError(f"Image not found: {p}")

        if self.config.backend == "qwen2vl":
            raw = self._infer_qwen2vl(image_a_path, image_b_path)
        else:
            raw = self._infer_internvl2(image_a_path, image_b_path)

        return self._parse_response(
            raw_response=raw,
            image_a_path=str(image_a_path),
            image_b_path=str(image_b_path),
        )

    # ------------------------------------------------------------------
    # Qwen2-VL backend
    # ------------------------------------------------------------------

    def _load_qwen2vl(self) -> None:
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

        quantization_config = self._build_bnb_config()

        logger.info("Loading Qwen2-VL model: %s", self.config.model_id)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.config.model_id,
            torch_dtype=torch.bfloat16 if quantization_config is None else None,
            quantization_config=quantization_config,
            device_map="auto",
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_id,
            min_pixels=self.config.min_pixels,
            max_pixels=self.config.max_pixels,
        )

    def _infer_qwen2vl(self, image_a_path: Path, image_b_path: Path) -> str:
        from qwen_vl_utils import process_vision_info

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image A (before):"},
                    {
                        "type": "image",
                        "image": f"file://{image_a_path.resolve()}",
                    },
                    {"type": "text", "text": "Image B (after):"},
                    {
                        "type": "image",
                        "image": f"file://{image_b_path.resolve()}",
                    },
                    {"type": "text", "text": CHANGE_DETECTION_PROMPT},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.do_sample,
            )

        prompt_length = inputs["input_ids"].shape[1]
        generated_ids_trimmed = generated_ids[:, prompt_length:]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0]

    # ------------------------------------------------------------------
    # InternVL2 backend
    # ------------------------------------------------------------------

    def _load_internvl2(self) -> None:
        from transformers import AutoTokenizer, AutoModel

        quantization_config = self._build_bnb_config()

        logger.info("Loading InternVL2 model: %s", self.config.model_id)

        load_kwargs: dict = dict(
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
        else:
            load_kwargs["use_flash_attn"] = True

        self.model = AutoModel.from_pretrained(
            self.config.model_id, **load_kwargs
        ).eval()

        if quantization_config is None:
            self.model = self.model.cuda()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            trust_remote_code=True,
        )

    def _infer_internvl2(self, image_a_path: Path, image_b_path: Path) -> str:
        pixel_values_a = self._internvl_load_image(
            image_a_path, max_num=self.config.internvl_max_num_tiles
        )
        pixel_values_b = self._internvl_load_image(
            image_b_path, max_num=self.config.internvl_max_num_tiles
        )

        pixel_values = torch.cat([pixel_values_a, pixel_values_b], dim=0)

        question = (
            "Image A (before):\n<image>\n"
            "Image B (after):\n<image>\n\n"
            + CHANGE_DETECTION_PROMPT
        )

        generation_config = dict(
            max_new_tokens=self.config.max_new_tokens,
            do_sample=self.config.do_sample,
        )

        response = self.model.chat(
            tokenizer=self.tokenizer,
            pixel_values=pixel_values,
            question=question,
            generation_config=generation_config,
        )
        return response

    @staticmethod
    def _internvl_load_image(
        image_path: Path, max_num: int = 12
    ) -> torch.Tensor:
        """Load and tile an image for InternVL2 (448x448 tiles + thumbnail)."""
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)
        TILE_SIZE = 448

        transform = T.Compose([
            T.Lambda(lambda img: img.convert("RGB")),
            T.Resize(
                (TILE_SIZE, TILE_SIZE),
                interpolation=InterpolationMode.BICUBIC,
            ),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        img = Image.open(image_path).convert("RGB")
        tiles = ChangeDetector._split_into_tiles(img, max_num=max_num)
        pixel_values = torch.stack([transform(t) for t in tiles])
        return pixel_values.to(torch.bfloat16).cuda()

    @staticmethod
    def _split_into_tiles(
        img: Image.Image, max_num: int = 12, tile_size: int = 448
    ) -> List[Image.Image]:
        """Split image into a thumbnail + grid of tiles for InternVL2."""
        w, h = img.size
        aspect = w / h

        best_rows, best_cols = 1, 1
        for rows in range(1, max_num + 1):
            for cols in range(1, max_num + 1):
                if rows * cols > max_num:
                    continue
                if abs((cols / rows) - aspect) < abs(
                    (best_cols / best_rows) - aspect
                ):
                    best_rows, best_cols = rows, cols

        tile_w = w // best_cols
        tile_h = h // best_rows

        tiles: List[Image.Image] = []
        # Thumbnail first
        tiles.append(img.resize((tile_size, tile_size), Image.BICUBIC))
        for r in range(best_rows):
            for c in range(best_cols):
                box = (
                    c * tile_w,
                    r * tile_h,
                    (c + 1) * tile_w,
                    (r + 1) * tile_h,
                )
                tile = img.crop(box).resize(
                    (tile_size, tile_size), Image.BICUBIC
                )
                tiles.append(tile)
        return tiles

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _build_bnb_config(self):
        """Return a BitsAndBytesConfig or None."""
        if self.config.quantization is None:
            return None
        from transformers import BitsAndBytesConfig

        if self.config.quantization == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        if self.config.quantization == "8bit":
            return BitsAndBytesConfig(load_in_8bit=True)
        raise ValueError(f"Unknown quantization: {self.config.quantization!r}")

    def _parse_response(
        self,
        raw_response: str,
        image_a_path: str,
        image_b_path: str,
    ) -> ChangeDetectionResult:
        """Extract conclusion and findings from model output."""
        conclusion = ""
        findings: List[str] = []
        text = raw_response.strip()

        # --- Conclusion ---
        conclusion_match = re.search(
            r"(?:\*{0,2}Conclusion\*{0,2}\s*[:\-]?\s*)(.+?)(?=\n|Detailed Findings|$)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if conclusion_match:
            conclusion = conclusion_match.group(1).strip()
        else:
            for line in text.splitlines():
                line = line.strip()
                if line and not line.lower().startswith("detailed"):
                    conclusion = line
                    break

        # --- Detailed Findings ---
        findings_match = re.search(
            r"\*{0,2}Detailed Findings\*{0,2}\s*[:\-]?\s*\n(.*)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if findings_match:
            block = findings_match.group(1)
        else:
            parts = re.split(r"\n\s*\n", text, maxsplit=1)
            block = parts[1] if len(parts) > 1 else ""

        bullet_pattern = re.compile(
            r"^\s*(?:[*\-•]|\d+[.):])\s+(.+)", re.MULTILINE
        )
        findings = bullet_pattern.findall(block)

        if not findings and block.strip():
            findings = [
                line.strip()
                for line in block.splitlines()
                if line.strip()
            ]

        return ChangeDetectionResult(
            conclusion=conclusion,
            findings=findings,
            raw_response=raw_response,
            image_a_path=image_a_path,
            image_b_path=image_b_path,
            model_id=self.config.model_id,
        )
