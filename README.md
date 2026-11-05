# LyriaAudioPipeline

> High-fidelity, chaos-calibrated audio generation pipeline built on Google DeepMind's `lyria-3-pro-preview` acoustic engine. Orchestrated under the SCHLOP! Studio v2.2 architectural standard.

---

## Overview

Most commercial audio generators prioritize algorithmic polish, aggressive dynamic compression, and heavy harmonic regularization. While this produces radio-safe mixes, it often strips away micro-textural details—leaving behind a flattened "digital sheen."

`LyriaAudioPipeline` is engineered to harness the unconstrained acoustic physics of Google DeepMind's `lyria-3-pro-preview` model. By treating non-harmonic distortion, mechanical instrument contact, and analog frequency contention as essential expressive elements—the sonic "weft"—this pipeline grants granular control over acoustic entropy and structural cohesion.

Built with Python and managed via `uv`, the pipeline delivers deterministic path isolation, resilient prompt discovery, and an offline synthetic audio stub engine for zero-cost integration testing.

---

## Key Features

- **Granular Chaos Sculpting:** Dynamic control over decoding sampling vectors ($\text{temperature}$, $\text{top\_p}$, and $\text{top\_k}$) to modulate between tightly structured arrangements and avant-garde acoustic noise.
- **Dual Sound Presets:**
  - `The Beautiful Monster`: High-temperature exploratory profile designed for maximal analog weight and unpredictable harmonic complexity.
  - `Controlled Grain`: Calibrated profile introducing textured acoustic saturation while maintaining structural and melodic focus.
- **Drop-and-Go Prompt Discovery:** Automated filesystem ingestion targeting `input/*.txt` with automatic fallback to high-context defaults.
- **Deterministic Offline Stub:** An integrated $48\text{ kHz}$, $16\text{-bit}$ mono PCM WAV synthesis engine enabling comprehensive pipeline execution and CI verification without consuming API quotas (`LYRIA_STUB_MODE=1`).
- **Engineered Path Isolation:** Strict adherence to PEP 8 path routing via `pathlib.Path`, preventing filesystem drift across execution environments.
- **Telemetry & Guardrails:** Formatted terminal diagnostics via `rich` coupled with fail-fast validation exits (`sys.exit(1)`).

---

## Acoustic Decoding Parameters

In acoustic autoregressive and diffusion frameworks, decoding parameters operate as statistical gates over subsequent waveform states:

| Parameter | Type | Default | Domain Impact |
| :--- | :--- | :--- | :--- |
| `temperature` | `float` | `0.7` | Broadens or sharpens frequency probability distributions. Higher values ($> 1.0$) introduce inharmonic artifacts and saturation; lower values ($< 0.5$) produce sterile, predictable waveforms. |
| `top_p` | `float` | `0.95` | Nucleus sampling threshold. Prunes the low-probability distribution tail, discarding digital white noise and extreme clipping while preserving acoustic color. |
| `top_k` | `int` | `None` | Restricts frequency candidates to the top $k$ choices. Low values ($20 - 40$) enforce rigid rhythm and tonal stability; high values ($> 80$) invite rapid micro-tonal variance. |
| `response_mime_type` | `str` | `audio/wav` | Target audio format container. Enforces uncompressed $48\text{ kHz}$ WAV output to prevent codec artifacts. |

---

## Directory Architecture

```text
LyriaAudioPipeline/
├── .env.example            # Environment secret templates
├── .gitattributes          # Linguist documentation overrides
├── .gitignore              # Privacy and asset isolation filters
├── pyproject.toml          # uv project metadata and dependencies
├── uv.lock                 # Deterministic dependency lockfile
├── main.py                 # Canonical CLI entry point
├── input/                  # Local ingestion drop zone (Drop-and-Go)
│   └── prompt.txt          # Optional custom prompt input
└── output/                 # Rendered high-fidelity WAV deliverables
    ├── experimental_chaos.wav
    └── controlled_texture.wav
```

> **Note:** The `input/` and `output/` directories, alongside virtual environment binaries and `.env` files, are strictly quarantined from version control.

---

## Installation & Setup

### Prerequisites

- Python 3.12+
- [`uv`](https://github.com/astral-sh/uv) (Extremely fast Python package installer and resolver)
- A Google Gemini / GenAI API Key

### 1. Clone & Initialise

Clone the repository and verify the environment:

```powershell
git clone https://github.com/[username]/LyriaAudioPipeline.git
cd LyriaAudioPipeline
```

Synchronise virtual environment dependencies using `uv`:

```powershell
uv sync
```

### 2. Configure Environment Secrets

Copy the baseline environment template and provide your API credentials:

```powershell
Copy-Item .env.example .env
```

Edit `.env` to include your API key:

```ini
GEMINI_API_KEY="AIzaSyYourGeneratedSecretKeyHere"
LYRIA_STUB_MODE=0
```

---

## Usage

### 1. Standard Production Run

Execute the pipeline via `uv run` to trigger both acoustic presets:

```powershell
uv run python main.py
```

### 2. Drop-and-Go Prompt Injection

To generate audio from custom prompts without modifying Python code, place a `.txt` file inside the `input/` directory:

```powershell
Set-Content -Path "input/mystic_pad.txt" -Value "Sub-bass pulse resonating at 40Hz with an overdriven tape flutter and distant bowed cello."
uv run python main.py
```

The pipeline automatically identifies the latest timestamped file in `input/` and processes it immediately.

### 3. Offline Verification (Deterministic Stub Mode)

To test the complete filesystem pipeline, logging, and export processes without network connectivity or API consumption:

Set `LYRIA_STUB_MODE=1` in `.env` or set it dynamically in PowerShell:

```powershell
$env:LYRIA_STUB_MODE="1"
uv run python main.py
$env:LYRIA_STUB_MODE="0"
```

The pipeline generates synthetic $48\text{ kHz}$ PCM audio containers instantly inside `output/`.

---

## Programmatic Architecture

The pipeline can be imported directly into broader compositional or batch workflows:

```python
from pathlib import Path
from main import LyriaAudioPipeline

pipeline = LyriaAudioPipeline()

custom_prompt = (
    "A fractured granary bell resonating in an empty silo. "
    "Slow mechanical friction, metallic decay, deep natural reverb."
)

pipeline.generate_track(
    prompt=custom_prompt,
    output_filename="fractured_bell.wav",
    advanced_params={
        "temperature": 1.05,
        "top_p": 0.90,
        "top_k": 50,
        "response_mime_type": "audio/wav",
    },
)
```

---

## Git Hygiene & Commit Protocol

This repository adheres to the **50/72 commit standard** enforced across all SCHLOP! Studio environments:

- **Subject Line:** Maximum 50 characters, imperative mood, lowercase prefix (`feat:`, `fix:`, `chore:`, `refactor:`).
- **Body:** Hard-wrapped at 72 characters, grouped by functional impact (*Architecture*, *Hygiene*, *Automation*).

---

## License

This project is distributed under the terms of the [MIT License](LICENSE).