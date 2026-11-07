# LyriaAudioPipeline

> Production-grade, chaos-calibrated audio generation and batch orchestration pipeline built on Google DeepMind's generative audio models (`lyria-3-pro-preview`, `lyria-3.5`, `lyria-3-clip`). Orchestrated under the SCHLOP! Studio v2.2 architectural standard.

---

## Overview

Most commercial audio generators prioritise algorithmic polish, dynamic compression, and heavy harmonic regularisation. While this produces radio-safe mixes, it often eliminates micro-textural details, leaving behind a sterile, flattened digital sheen.

`LyriaAudioPipeline` is engineered to harness the unconstrained acoustic physics of Google DeepMind's audio models. By treating non-harmonic distortion, mechanical instrument contact, and analog frequency contention as essential expressive elements—the sonic "weft"—this pipeline grants granular control over acoustic entropy, dynamic range, and structural cohesion.

Built in Python and managed via `uv`, the pipeline provides deterministic path isolation, multitrack sequential batch ingestion, a 3-tier parameter cascade, automated exponential backoff retries, and an offline synthetic audio stub engine for zero-cost integration testing.

---

## Key Features

- **3-Tier Hierarchical Parameter Cascade:** 
  - *Tier 1 (System Baseline):* Default decoding parameters configured via `.env`.
  - *Tier 2 (Statistical Sonic Presets):* Built-in sampling profiles (`controlled_grain`, `avant_chaos`, `pristine_minimal`) calibrating temperature, nucleus truncation, and candidate ceilings.
  - *Tier 3 (In-File Frontmatter Overrides):* Track-by-track YAML-style metadata embedded directly above prompt blocks for precise per-cue acoustic sculpting.
- **Sequential Drop-and-Go Batch Ingestion:** Automated ingestion of multitrack prompt catalogues from `input/*.txt` parsed across markdown horizontal rules (`---`), featuring automatic stem slugification that preserves decimal indexing (e.g. `1.03`).
- **Resilient Transport & Retry Engine:** Automated exponential backoff ($3$ attempts: $3.0\text{ s}$, $6.0\text{ s}$, $12.0\text{ s}$) defending against transient socket resets and empty latent streams, with strict safety-guard isolation (`SAFETY`, `BLOCKLIST`, `RECITATION`) preventing batch collapse.
- **Dynamic Codec & Modality Handling:** Native binary extraction via `response_modalities=["AUDIO"]`, dynamically identifying MIME payloads and routing output to high-bitrate MPEG Layer-3 (`audio/mpeg` at $192\text{ kbps}$) or uncompressed linear PCM without gateway schema rejections.
- **Calibrated Rate-Limiting:** Configurable inter-track cooldown ($1.0\text{ s}$ default via `LYRIA_COOLDOWN_SECONDS`) eliminating ephemeral socket exhaustion and pacing requests comfortably within API quota ceilings ($150\text{ RPM}$, $500\text{ RPD}$).
- **Deterministic Offline Stub:** An integrated $48\text{ kHz}$, $16\text{-bit}$ mono PCM WAV synthesis engine enabling comprehensive pipeline execution and CI verification without consuming API quotas (`LYRIA_STUB_MODE=1`).
- **Telemetry & Observability:** Formatted terminal diagnostics via `rich` coupled with fail-fast validation exits (`sys.exit(1)`), real-time synthesis status spinners, and post-batch execution summary tables.
- **Modular Meta-Prompt Framework:** Includes master meta-prompt templates (`prompts/music_scoring_meta_prompt_template.md`) and dedicated synthesis specifications (`prompts/d50_scoring_meta_prompt.md`) linking physical sound design and directorial instructions to sampling physics.

---

## Statistical Decoding Parameters

In acoustic autoregressive and diffusion models, decoding parameters operate as statistical gates over subsequent waveform states rather than traditional audio effects:

| Parameter | Type | Default | Domain Impact |
| :--- | :--- | :--- | :--- |
| `temperature` | `float` | `0.65` | Regulates probability distribution entropy across acoustic latents. Higher values ($> 1.0$) introduce inharmonic artifacts, microtonal drift, and saturation; lower values ($< 0.45$) enforce melodic and metric determinism. |
| `top_p` | `float` | `0.90` | Nucleus sampling threshold. Prunes the low-probability distribution tail, discarding extreme digital clipping and aberrant noise while preserving natural reverb decays. |
| `top_k` | `int` | `40` | Restricts frequency candidate selection to the top $k$ choices per wave slice. Low values ($15\text{--}30$) enforce rigid rhythmic and pitch stability; high values ($> 50$) invite rapid textural variance and rubato drift. |

### Built-in Sonic Presets

| Preset Identifier | $T$ | $\text{top\_p}$ | $\text{top\_k}$ | Acoustic Character |
| :--- | :---: | :---: | :---: | :--- |
| `pristine_minimal` | $0.35$ | $0.95$ | $20$ | High pitch-centre stability, deterministic harmonic convergence, minimal non-harmonic partials, continuous decay resolution. |
| `controlled_grain` | $0.65$ | $0.90$ | $40$ | Balanced spectral distribution, structured metric tracking with moderate overtone variation, stable transient definition. |
| `avant_chaos` | $1.20$ | $0.88$ | $80$ | High entropy, broad spectral dispersion, microtonal and inharmonic divergence, irregular transient density. |

---

## Directory Architecture

```text
LyriaAudioPipeline/
├── input/
│   ├── prompts.txt                          # Production batch prompt catalogue
│   └── prompts_template.txt                 # Standard Drop-and-Go batch template
├── output/                                  # Rendered audio deliverables (.mp3 / .wav)
├── prompts/
│   ├── d50_scoring_meta_prompt.md           # Roland D-50 incidental score generator
│   └── music_scoring_meta_prompt_template.md# Style-agnostic master meta-prompt template
├── tests/
│   └── test_preflight.py                    # Automated pre-flight verification test suite
├── .env                                     # Local environment secrets & parameters
├── .env.example                             # Sanitised configuration schema
├── .gitattributes                           # Linguist documentation overrides
├── .gitignore                               # Privacy and asset isolation filters
├── main.py                                  # Canonical CLI batch orchestration engine
├── pyproject.toml                           # uv project manifest and dependencies
├── README.md                                # Comprehensive architectural documentation
└── uv.lock                                  # Deterministic dependency lockfile
```
> **Security Note:** The `input/` and `output/` directories, alongside virtual environment binaries and `.env` files, are strictly quarantined from version control by the gatekeeper `.gitignore`.

---

## Installation & Setup

### Prerequisites

* Python 3.12+
* [`uv`](https://github.com/astral-sh/uv) (Fast Python package and environment manager)
* A Google Gemini / GenAI API Key

### 1. Clone & Initialise

Clone the repository and navigate into the root directory:

```powershell
git clone [https://github.com/](https://github.com/)[username]/LyriaAudioPipeline.git
cd LyriaAudioPipeline

```

Synchronise virtual environment dependencies using `uv`:

```powershell
uv sync

```

### 2. Configure Environment Secrets

Deploy the environment configuration from the template:

```powershell
Copy-Item .env.example .env

```

Edit `.env` to configure your API key, target model, and runtime cooldown:

```ini
GEMINI_API_KEY="AIzaSyYourGeneratedSecretKeyHere"
LYRIA_MODEL_NAME="lyria-3-pro-preview"
LYRIA_COOLDOWN_SECONDS=1.0
LYRIA_DEFAULT_PRESET="controlled_grain"
LYRIA_STUB_MODE=0

```

---

## Usage

### 1. Drop-and-Go Batch Synthesis

Place a multitrack prompt catalogue in `input/prompts.txt`. Define optional frontmatter overrides per block and separate distinct cues with `---`:

```text
Cue_Intro_Sequence
preset: controlled_grain
temperature: 0.70
top_p: 0.92

Hypnotic cinematic ambient, multitracked analog synthesis. Instrumental only, no vocals. 84 BPM, precise interlocking clockwork pulse. [Intro] Solo pluck with phase-inverted sustain; [Build] Low-register bass bed enters; [Main Theme] Evolving glassy pad swell; [Outro] Abrupt mute leaving reverb tail. Spacious mix leaving clear mid-range headroom for voiceover.

---

Cue_Neo_Noir_Tension
preset: avant_chaos
temperature: 0.95
top_p: 0.86
top_k: 65

Cerebral documentary underscore and neo-noir minimalism. Instrumental only, no vocals. 80 BPM, measured pulse with periodic fermatas. Resonant filter sweeps over a deep tritone synth bass. Spacious mix, high voiceover transparency.

```

Execute the batch production sequence:

```powershell
uv run python main.py

```

All rendered audio tracks are timestamped and deposited into `output/` (e.g. `output/Cue_Intro_Sequence_20261107_010500.mp3`).

### 2. Automated Pre-Flight Test Suite

Validate container compliance, degenerate input guards, and Drop-and-Go discovery offline:

```powershell
uv run python tests/test_preflight.py

```

### 3. Deterministic Offline Stub Mode

To verify the filesystem pipeline, logging, and export processes without consuming API quotas, set `LYRIA_STUB_MODE=1` in `.env` or set it dynamically in PowerShell:

```powershell
$env:LYRIA_STUB_MODE="1"
uv run python main.py
$env:LYRIA_STUB_MODE="0"

```

The pipeline synthesises canonical $48\text{ kHz}$, $16\text{-bit}$ mono PCM WAV containers instantly inside `output/`.

---

## Programmatic Architecture

The pipeline class can be integrated directly into broader compositional pipelines:

```python
from pathlib import Path
from main import LyriaAudioPipeline

pipeline = LyriaAudioPipeline()

prompt_text = (
    "An avant-garde industrial soundscape. Heavy distorted analog bassline "
    "evolving over a syncopated electronic pulse. Raw acoustic grain, "
    "48 kHz, deep atmospheric space."
)

output_path, attempts, reason = pipeline.generate_track_with_retry(
    prompt=prompt_text,
    output_stem="industrial_soundscape",
    advanced_params={
        "temperature": 0.85,
        "top_p": 0.90,
        "top_k": 55,
    },
    max_retries=3,
    initial_delay=3.0,
)

if output_path:
    print(f"Rendered: {output_path.name} after {attempts} attempt(s)")

```

---

## Git Hygiene & Release Workflow

This repository adheres to the **50/72 commit standard** enforced across all SCHLOP! Studio environments:

* **Subject Line:** Maximum 50 characters, imperative mood, lowercase prefix (`feat:`, `fix:`, `docs:`, `perf:`).
* **Body:** Hard-wrapped at 72 characters, grouped by functional impact (*Architecture*, *Acoustics*, *Hygiene*).

---

## License

This project is distributed under the terms of the [MIT License](https://www.google.com/search?q=LICENSE).
"@ | Out-File -FilePath README.md -Encoding utf8
