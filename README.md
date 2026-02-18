# VLM Change Detection

Automated satellite image change detection powered by open-source Vision Language Models (VLMs). Given a pair of before/after satellite images, the system identifies significant man-made changes while filtering out superficial variations like lighting, shadows, and seasonal differences.

## Features

- **Multi-backend support** — Qwen2-VL (default) and InternVL2
- **Structured output** — Returns a one-sentence conclusion plus itemized findings
- **Memory-efficient** — Optional 4-bit and 8-bit quantization via bitsandbytes
- **JSON and text output** — Machine-readable or human-readable formats
- **Intelligent filtering** — Prompt engineering guides the VLM to ignore atmospheric/viewing angle artifacts and focus on substantive changes (new structures, removed objects, ground disturbance, etc.)

## Supported Models

| Backend    | Default Model                    | Smaller Variant                  |
|------------|----------------------------------|----------------------------------|
| `qwen2vl`  | `Qwen/Qwen2-VL-7B-Instruct`    | `Qwen/Qwen2-VL-2B-Instruct`    |
| `internvl2` | `OpenGVLab/InternVL2-8B`       | `OpenGVLab/InternVL2-2B`        |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU inference, install the CUDA PyTorch wheel first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Run change detection

```bash
python run_detection.py before.jpg after.jpg
```

### 3. View results

Text output (default):

```
============================================================
CONCLUSION
============================================================
A new warehouse structure has been constructed in the northeast quadrant.

============================================================
DETAILED FINDINGS
============================================================
  * A large rectangular building (~50m x 30m) appears in Image B
  * Adjacent parking area with several vehicles is now visible
  * New access road connects the structure to the existing road network
```

JSON output:

```bash
python run_detection.py before.jpg after.jpg --output-format json
```

## Common Options

```bash
# Use 4-bit quantization to reduce VRAM usage
python run_detection.py before.jpg after.jpg --quantization 4bit

# Switch to InternVL2 backend
python run_detection.py before.jpg after.jpg --backend internvl2

# Use a specific model
python run_detection.py before.jpg after.jpg --model Qwen/Qwen2-VL-2B-Instruct

# Enable verbose logging
python run_detection.py before.jpg after.jpg --verbose
```

## Project Structure

```
config.py                  — ModelConfig dataclass (backend, model ID, quantization, etc.)
vlm_change_detection.py    — ChangeDetector class and response parsing logic
run_detection.py           — CLI entry point and argument parsing
requirements.txt           — Python dependencies
```

## Python API

```python
from config import ModelConfig
from vlm_change_detection import ChangeDetector

cfg = ModelConfig(backend="qwen2vl", quantization="4bit")
detector = ChangeDetector(config=cfg)
detector.load_model()

result = detector.detect_changes("before.jpg", "after.jpg")
print(result.conclusion)
for finding in result.findings:
    print(f"  - {finding}")
```

## Hardware Requirements

- **GPU**: NVIDIA GPU with CUDA support recommended
- **VRAM**: ~16 GB for 7B/8B models at bfloat16, ~6 GB with 4-bit quantization
- **CPU-only**: Possible but significantly slower; not recommended for production use

For full configuration details, optimization guidance, and troubleshooting, see the [User Guide](USER_GUIDE.md).
