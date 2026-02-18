# User Guide

This guide covers installation, configuration, CLI usage, Python API usage, and troubleshooting for the VLM Change Detection tool.

## Table of Contents

- [Installation](#installation)
- [Hardware Requirements](#hardware-requirements)
- [CLI Reference](#cli-reference)
- [Python API Reference](#python-api-reference)
- [Configuration Reference](#configuration-reference)
- [Backends](#backends)
- [Quantization](#quantization)
- [Output Formats](#output-formats)
- [Programmatic Integration](#programmatic-integration)
- [Troubleshooting](#troubleshooting)

---

## Installation

### Prerequisites

- Python 3.8 or later
- An NVIDIA GPU with CUDA support (strongly recommended)

### Step 1: Install PyTorch with CUDA

Install the CUDA-enabled PyTorch wheel matching your CUDA version. For CUDA 12.1:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For other CUDA versions, see the [PyTorch install matrix](https://pytorch.org/get-started/locally/).

### Step 2: Install remaining dependencies

```bash
pip install -r requirements.txt
```

### Step 3 (Optional): Install Flash Attention 2

Flash Attention 2 accelerates inference for the InternVL2 backend. It must be installed from source:

```bash
pip install flash-attn --no-build-isolation
```

This requires a compatible CUDA toolkit and C++ compiler. If the build fails, the InternVL2 backend will still work without it (Flash Attention is automatically skipped when quantization is enabled).

---

## Hardware Requirements

| Configuration                        | Approximate VRAM |
|--------------------------------------|-----------------|
| Qwen2-VL-7B / InternVL2-8B, bfloat16 | ~16 GB          |
| Qwen2-VL-7B / InternVL2-8B, 8-bit   | ~10 GB          |
| Qwen2-VL-7B / InternVL2-8B, 4-bit   | ~6 GB           |
| Qwen2-VL-2B / InternVL2-2B, bfloat16 | ~6 GB           |
| Qwen2-VL-2B / InternVL2-2B, 4-bit   | ~3 GB           |

The system uses `device_map="auto"` so models can be sharded across multiple GPUs if available. CPU-only execution works but is very slow.

---

## CLI Reference

```
python run_detection.py <image_a> <image_b> [options]
```

### Positional Arguments

| Argument   | Description                          |
|------------|--------------------------------------|
| `image_a`  | Path to the **before** image         |
| `image_b`  | Path to the **after** image          |

### Optional Arguments

| Flag                  | Values                | Default                          | Description                                      |
|-----------------------|-----------------------|----------------------------------|--------------------------------------------------|
| `--backend`           | `qwen2vl`, `internvl2` | `qwen2vl`                       | VLM backend to use                               |
| `--model`             | Any HuggingFace model ID | Backend-specific default       | Override the default model                       |
| `--quantization`      | `4bit`, `8bit`        | None (bfloat16)                  | Weight quantization (requires bitsandbytes + CUDA) |
| `--max-new-tokens`    | Integer               | `1024`                           | Maximum number of tokens to generate             |
| `--output-format`     | `json`, `text`        | `text`                           | Output format                                    |
| `--verbose`           | Flag                  | Off                              | Enable DEBUG-level logging                       |

### Examples

Basic usage with default settings (Qwen2-VL-7B, bfloat16):

```bash
python run_detection.py site_2023.tif site_2024.tif
```

Reduce memory footprint with 4-bit quantization:

```bash
python run_detection.py site_2023.tif site_2024.tif --quantization 4bit
```

Use the smaller 2B model for faster inference:

```bash
python run_detection.py site_2023.tif site_2024.tif --model Qwen/Qwen2-VL-2B-Instruct
```

Switch to InternVL2 with JSON output:

```bash
python run_detection.py site_2023.tif site_2024.tif --backend internvl2 --output-format json
```

---

## Python API Reference

### `ModelConfig`

Defined in `config.py`. All fields have defaults and can be overridden at construction time.

```python
from config import ModelConfig

cfg = ModelConfig(
    backend="qwen2vl",                        # "qwen2vl" or "internvl2"
    model_id="Qwen/Qwen2-VL-7B-Instruct",    # HuggingFace model ID
    quantization=None,                         # None, "4bit", or "8bit"
    max_new_tokens=1024,                       # Max generation length
    do_sample=False,                           # Greedy decoding by default
    min_pixels=256 * 28 * 28,                  # Qwen2-VL min visual tokens (~200k px)
    max_pixels=1280 * 28 * 28,                 # Qwen2-VL max visual tokens (~1M px)
    internvl_max_num_tiles=12,                 # InternVL2 tiles per image
)
```

### `ChangeDetector`

Defined in `vlm_change_detection.py`. The main class for running change detection.

```python
from vlm_change_detection import ChangeDetector

detector = ChangeDetector(config=cfg)  # Pass a ModelConfig, or omit for defaults
detector.load_model()                  # Downloads and loads the model into GPU memory
result = detector.detect_changes("before.jpg", "after.jpg")
```

`load_model()` must be called before `detect_changes()`. Once loaded, you can call `detect_changes()` repeatedly on different image pairs without reloading.

### `ChangeDetectionResult`

Returned by `detect_changes()`. Fields:

| Field          | Type         | Description                                   |
|----------------|--------------|-----------------------------------------------|
| `conclusion`   | `str`        | One-sentence summary of detected changes      |
| `findings`     | `list[str]`  | Individual change descriptions                |
| `raw_response` | `str`        | Full model output before parsing              |
| `image_a_path` | `str`        | Path to the before image                      |
| `image_b_path` | `str`        | Path to the after image                       |
| `model_id`     | `str`        | HuggingFace model ID that produced the result |

---

## Configuration Reference

### `backend`

Controls which VLM architecture is used.

- **`qwen2vl`** (default) — Uses `Qwen2VLForConditionalGeneration` from HuggingFace Transformers with the `qwen-vl-utils` image processing library. Good general-purpose choice with strong multi-image reasoning.
- **`internvl2`** — Uses `AutoModel` with `trust_remote_code=True`. Employs a custom tiling strategy that splits images into a 448x448 thumbnail plus a grid of detail tiles. Supports Flash Attention 2 for faster inference.

### `model_id`

Any HuggingFace model ID compatible with the selected backend. Defaults:

| Backend    | Default Model                 |
|------------|-------------------------------|
| `qwen2vl`  | `Qwen/Qwen2-VL-7B-Instruct` |
| `internvl2` | `OpenGVLab/InternVL2-8B`    |

Smaller variants (`Qwen2-VL-2B-Instruct`, `InternVL2-2B`) trade accuracy for lower VRAM usage and faster inference.

### `min_pixels` / `max_pixels` (Qwen2-VL only)

Controls the visual token budget passed to the Qwen2-VL processor. Higher values preserve more image detail but consume more VRAM.

- Default `min_pixels`: `256 * 28 * 28` (~200,000 pixels)
- Default `max_pixels`: `1280 * 28 * 28` (~1,003,520 pixels)

### `internvl_max_num_tiles` (InternVL2 only)

Maximum number of 448x448 tiles per image. The tiling algorithm selects a grid layout that best matches the image's aspect ratio while staying within this limit. Default: `12`.

### `max_new_tokens`

Maximum number of tokens the model will generate. Default: `1024`. Increase if the model's output is being truncated.

### `do_sample`

Whether to use sampling during generation. Default: `False` (greedy decoding), which produces deterministic output. Set to `True` for varied responses.

---

## Backends

### Qwen2-VL

The default backend. Images are passed as `file://` URIs and processed by `qwen_vl_utils.process_vision_info`. The processor handles dynamic resolution scaling within the configured pixel budget.

**Strengths**: Native multi-image support, dynamic resolution, widely tested.

### InternVL2

An alternative backend that uses a custom tiling approach. Each image is split into:

1. A 448x448 thumbnail of the full image
2. A grid of 448x448 detail tiles chosen to match the image's aspect ratio

Tiles are normalized with ImageNet statistics and concatenated before being passed to the model. InternVL2 uses Flash Attention 2 by default when quantization is not enabled.

**Strengths**: Fine-grained spatial detail via tiling, Flash Attention 2 support.

---

## Quantization

Quantization reduces VRAM usage by storing model weights at lower precision. Both backends support 4-bit and 8-bit quantization via the `bitsandbytes` library.

### 4-bit (NF4)

```bash
python run_detection.py before.jpg after.jpg --quantization 4bit
```

Uses NormalFloat4 quantization with double quantization enabled. Reduces VRAM from ~16 GB to ~6 GB for 7B/8B models with a modest accuracy trade-off.

### 8-bit

```bash
python run_detection.py before.jpg after.jpg --quantization 8bit
```

Reduces VRAM to ~10 GB for 7B/8B models. Generally preserves accuracy better than 4-bit.

### Requirements

- NVIDIA GPU with CUDA
- `bitsandbytes>=0.43.0` (included in `requirements.txt`)

Quantization is not available for CPU-only execution.

---

## Output Formats

### Text (default)

Human-readable output with a conclusion and bulleted findings:

```
============================================================
CONCLUSION
============================================================
Two new structures and an access road have been constructed in the target area.

============================================================
DETAILED FINDINGS
============================================================
  * A large rectangular building appears in the northeast quadrant of Image B
  * A smaller ancillary structure is visible adjacent to the main building
  * A new unpaved road connects the site to the existing road network
```

### JSON

Machine-readable output containing all result fields:

```bash
python run_detection.py before.jpg after.jpg --output-format json
```

```json
{
  "conclusion": "Two new structures and an access road have been constructed.",
  "findings": [
    "A large rectangular building appears in the northeast quadrant",
    "A smaller ancillary structure is visible adjacent to the main building",
    "A new unpaved road connects the site to the existing road network"
  ],
  "raw_response": "...",
  "image_a_path": "before.jpg",
  "image_b_path": "after.jpg",
  "model_id": "Qwen/Qwen2-VL-7B-Instruct"
}
```

Use `json` output for downstream processing, database storage, or integration with other tools.

---

## Programmatic Integration

### Batch processing

```python
from pathlib import Path
from config import ModelConfig
from vlm_change_detection import ChangeDetector

detector = ChangeDetector(ModelConfig(quantization="4bit"))
detector.load_model()

pairs = [
    ("site_a_before.tif", "site_a_after.tif"),
    ("site_b_before.tif", "site_b_after.tif"),
    ("site_c_before.tif", "site_c_after.tif"),
]

for before, after in pairs:
    result = detector.detect_changes(before, after)
    print(f"{before} -> {after}: {result.conclusion}")
```

### Converting results to a dictionary

```python
from dataclasses import asdict
import json

result = detector.detect_changes("before.jpg", "after.jpg")
data = asdict(result)
json_string = json.dumps(data, indent=2)
```

---

## Troubleshooting

### `OutOfMemoryError` / CUDA out of memory

- Use `--quantization 4bit` to significantly reduce VRAM usage.
- Switch to a smaller model: `--model Qwen/Qwen2-VL-2B-Instruct`.
- Reduce the visual token budget for Qwen2-VL by lowering `max_pixels` in `ModelConfig`.
- Reduce `internvl_max_num_tiles` for InternVL2.

### Model download is slow or fails

Models are downloaded from HuggingFace Hub on first use. If you're behind a firewall or have limited bandwidth:

- Set `HF_HUB_CACHE` to a directory with sufficient disk space.
- Use `huggingface-cli download <model_id>` to download models ahead of time.
- Check that you can reach `huggingface.co` from your network.

### `ImportError: flash_attn`

Flash Attention 2 is optional. If you cannot install it, InternVL2 will fall back to standard attention when quantization is enabled. To avoid the import issue entirely, use the `qwen2vl` backend or enable quantization for InternVL2.

### Response parsing returns empty findings

If `result.findings` is empty but `result.raw_response` contains useful information, the model's output may not have followed the expected Conclusion / Detailed Findings format. Check `result.raw_response` and consider:

- Increasing `--max-new-tokens` if the output appears truncated.
- Trying a different model or backend.

### `bitsandbytes` errors

Quantization requires CUDA. If you see errors related to `bitsandbytes`:

- Verify that `nvidia-smi` reports a working GPU.
- Ensure your PyTorch installation includes CUDA support (`torch.cuda.is_available()` returns `True`).
- Reinstall bitsandbytes: `pip install --force-reinstall bitsandbytes>=0.43.0`.
