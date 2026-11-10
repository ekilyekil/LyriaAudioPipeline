import base64
import datetime
import glob
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

# ==============================================================================
# Pathlib Boilerplate (SCHLOP! Standard §1.3 - Extended)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
PROMPTS_DIR = BASE_DIR / "prompts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_DIR.mkdir(parents=True, exist_ok=True)
PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

console = Console()
load_dotenv(BASE_DIR / ".env")

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

SONIC_PRESETS: Dict[str, Dict[str, Any]] = {
    "controlled_grain": {
        "temperature": 0.65,
        "top_p": 0.90,
        "top_k": 40,
        "candidate_count": 1,
    },
    "avant_chaos": {
        "temperature": 1.20,
        "top_p": 0.88,
        "top_k": 80,
        "candidate_count": 1,
    },
    "pristine_minimal": {
        "temperature": 0.35,
        "top_p": 0.95,
        "top_k": 20,
        "candidate_count": 1,
    },
}


def sanitize_stem(raw_stem: str) -> str:
    """Sanitise prompt stem into a safe filename while preserving decimal indices."""
    stem = raw_stem.strip()
    stem = re.sub(r'[\\/*?:"<>|]', "_", stem)
    stem = re.sub(r"\s+", "_", stem)
    stem = stem.rstrip(". ")
    return stem or "unnamed_track"


def validate_parameters(params: Dict[str, Any], track_id: str) -> None:
    """Validate decoding boundaries before API dispatch."""
    t = params.get("temperature")
    if t is not None and not (0.0 <= float(t) <= 2.0):
        console.print(f"[bold red][Validation Error][/bold red] '{track_id}': temperature {t} out of bounds [0.0, 2.0].")
        sys.exit(1)

    p = params.get("top_p")
    if p is not None and not (0.0 < float(p) <= 1.0):
        console.print(f"[bold red][Validation Error][/bold red] '{track_id}': top_p {p} out of bounds (0.0, 1.0].")
        sys.exit(1)

    k = params.get("top_k")
    if k is not None and int(k) < 1:
        console.print(f"[bold red][Validation Error][/bold red] '{track_id}': top_k {k} must be >= 1.")
        sys.exit(1)


def build_safety_settings(threshold_name: str = "BLOCK_NONE") -> List[Any]:
    """Construct permissive safety settings across all harm categories."""
    if types is None:
        return []

    threshold_map = {
        "BLOCK_NONE": types.HarmBlockThreshold.BLOCK_NONE,
        "BLOCK_ONLY_HIGH": types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        "BLOCK_MEDIUM_AND_ABOVE": types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    }
    selected_threshold = threshold_map.get(
        threshold_name.upper(), types.HarmBlockThreshold.BLOCK_NONE
    )

    categories = [
        types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
    ]

    return [
        types.SafetySetting(category=cat, threshold=selected_threshold)
        for cat in categories
    ]


def parse_prompt_block(block: str, idx: int) -> Optional[Tuple[str, str, Dict[str, Any]]]:
    lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
    if not lines:
        return None

    raw_stem = lines[0]
    stem = sanitize_stem(raw_stem)

    default_preset_name = os.getenv("LYRIA_DEFAULT_PRESET", "controlled_grain")
    resolved_params = dict(SONIC_PRESETS.get(default_preset_name, SONIC_PRESETS["controlled_grain"]))

    body_lines: List[str] = []
    in_header = True

    for line in lines[1:]:
        if in_header and ":" in line and not line.startswith("["):
            key, val = [part.strip() for part in line.split(":", 1)]
            key_lower = key.lower()

            if key_lower == "preset":
                if val in SONIC_PRESETS:
                    resolved_params.update(SONIC_PRESETS[val])
                else:
                    console.print(f"[bold yellow][Warning][/bold yellow] Unknown preset '{val}' on '{stem}'. Using default.")
            elif key_lower in ("temperature", "top_p"):
                try:
                    resolved_params[key_lower] = float(val)
                except ValueError:
                    console.print(f"[bold red][Error][/bold red] Non-numeric '{key}' on '{stem}'.")
                    sys.exit(1)
            elif key_lower in ("top_k", "candidate_count"):
                try:
                    resolved_params[key_lower] = int(val)
                except ValueError:
                    console.print(f"[bold red][Error][/bold red] Non-integer '{key}' on '{stem}'.")
                    sys.exit(1)
            else:
                in_header = False
                body_lines.append(line)
        else:
            in_header = False
            body_lines.append(line)

    prompt_body = " ".join(body_lines).strip()
    if not prompt_body:
        console.print(f"[bold red][Error][/bold red] Block {idx} ('{stem}') has no prompt body.")
        sys.exit(1)

    validate_parameters(resolved_params, stem)
    return stem, prompt_body, resolved_params


class LyriaAudioPipeline:
    def __init__(self, stub_mode: bool = False) -> None:
        self.stub_mode = stub_mode or (os.getenv("LYRIA_STUB_MODE", "0") == "1")
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model_name = os.getenv("LYRIA_MODEL_NAME", "lyria-3-pro-preview")
        self.cooldown_seconds = float(os.getenv("LYRIA_COOLDOWN_SECONDS", "1.0"))
        self.safety_threshold = os.getenv("LYRIA_SAFETY_THRESHOLD", "BLOCK_NONE")

        if self.stub_mode:
            console.print("[yellow][STUB][/yellow] Pipeline running in deterministic offline mode.")
            self.client = None
            return

        if not self.api_key:
            console.print(
                "[bold red][Error][/bold red] GEMINI_API_KEY environment variable is missing.\n"
                "Populate .env with your credentials or set LYRIA_STUB_MODE=1."
            )
            sys.exit(1)

        if genai is None:
            console.print("[bold red][Error][/bold red] google-genai package is not installed.")
            sys.exit(1)

        self.client = genai.Client(api_key=self.api_key)

    def _generate_synthetic_wav(self, duration_seconds: float = 1.0, sample_rate: int = 48000) -> bytes:
        num_samples = int(duration_seconds * sample_rate)
        byte_rate = sample_rate * 2
        block_align = 2
        data_size = num_samples * 2
        chunk_size = 36 + data_size

        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            chunk_size,
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            sample_rate,
            byte_rate,
            block_align,
            16,
            b"data",
            data_size,
        )
        return header + (b"\x00" * data_size)

    def _dispatch_single_attempt(
        self,
        prompt: str,
        clean_stem: str,
        advanced_params: Dict[str, Any],
    ) -> Tuple[Optional[Path], bool, str]:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        config_args: Dict[str, Any] = {
            "response_modalities": ["AUDIO"],
            "safety_settings": build_safety_settings(self.safety_threshold),
        }
        config_args.update(advanced_params)
        config_args.pop("response_mime_type", None)

        if self.stub_mode:
            stub_path = OUTPUT_DIR / f"{clean_stem}_{timestamp}.wav"
            console.print(f"[yellow][STUB][/yellow] Writing 48 kHz synthetic PCM payload to '{stub_path.name}'...")
            raw_data = self._generate_synthetic_wav()
            stub_path.write_bytes(raw_data)
            return stub_path, False, "STUB_SUCCESS"

        try:
            config = types.GenerateContentConfig(**config_args)
            with console.status(f"[bold cyan]Synthesising '{clean_stem}' via {self.model_name}...[/bold cyan]", spinner="dots"):
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )

            if not response.candidates or len(response.candidates) == 0:
                return None, True, "NO_CANDIDATES"

            candidate = response.candidates[0]
            audio_bytes: Optional[bytes] = None
            detected_mime: str = "audio/mpeg"
            text_feedback: List[str] = []

            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "mime_type", "").startswith("audio/"):
                        detected_mime = inline.mime_type
                        raw_payload = inline.data
                        if isinstance(raw_payload, str):
                            audio_bytes = base64.b64decode(raw_payload)
                        else:
                            audio_bytes = raw_payload
                        break
                    elif getattr(part, "text", None):
                        text_feedback.append(part.text)

            finish_reason = getattr(candidate, "finish_reason", None)
            if finish_reason:
                raw_reason = getattr(finish_reason, "name", str(finish_reason)).upper()
                norm_reason = raw_reason.split(".")[-1]

                # 1. Unretryable Permanent Content Violations
                fatal_blocks = ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII")
                if norm_reason in fatal_blocks and not audio_bytes:
                    reason_msg = f"SAFETY_BLOCK ({finish_reason})"
                    if text_feedback:
                        reason_msg += f": {' '.join(text_feedback)}"
                    return None, False, reason_msg

                # 2. Stochastic Recitation Filter (Retryable with Entropy Jitter)
                if norm_reason == "RECITATION" and not audio_bytes:
                    reason_msg = f"RECITATION_FILTER ({finish_reason})"
                    if text_feedback:
                        reason_msg += f": {' '.join(text_feedback)}"
                    return None, True, reason_msg

            if not audio_bytes:
                err_summary = "EMPTY_AUDIO_STREAM"
                if text_feedback:
                    err_summary += f" [Model: {' '.join(text_feedback)}]"
                return None, True, err_summary

            ext = ".mp3" if "mpeg" in detected_mime or "mp3" in detected_mime else ".wav"
            output_filename = f"{clean_stem}_{timestamp}{ext}"
            output_path = OUTPUT_DIR / output_filename
            output_path.write_bytes(audio_bytes)
            return output_path, False, f"SUCCESS ({detected_mime})"

        except Exception as exc:
            exc_str = str(exc)
            if "400" in exc_str or "INVALID_ARGUMENT" in exc_str:
                return None, False, f"INVALID_ARGUMENT: {exc_str}"
            if "401" in exc_str or "403" in exc_str:
                return None, False, f"AUTH_ERROR: {exc_str}"
            if "404" in exc_str or "NOT_FOUND" in exc_str:
                return None, False, f"MODEL_NOT_FOUND: {self.model_name}"
            return None, True, f"NETWORK_EXCEPTION: {exc_str}"

    def generate_track_with_retry(
        self,
        prompt: str,
        output_stem: str,
        advanced_params: Dict[str, Any],
        max_retries: int = 3,
        initial_delay: float = 3.0,
    ) -> Tuple[Optional[Path], int, str]:
        if not prompt or not prompt.strip():
            console.print("[bold red][Error][/bold red] Cannot generate track from an empty prompt payload.")
            return None, 0, "EMPTY_PROMPT"

        clean_stem = sanitize_stem(output_stem)
        delay = initial_delay
        last_reason = "UNKNOWN"
        active_params = dict(advanced_params)

        for attempt in range(1, max_retries + 1):
            if attempt > 1:
                # Apply acoustic de-correlation jitter if previous attempt was tripped by RECITATION
                if "RECITATION" in last_reason:
                    orig_t = float(active_params.get("temperature", 0.65))
                    orig_k = int(active_params.get("top_k", 40))
                    active_params["temperature"] = round(min(2.0, orig_t + 0.08), 2)
                    active_params["top_k"] = orig_k + 15
                    console.print(
                        f"[yellow][De-Correlation Jitter][/yellow] Recitation caught on attempt {attempt - 1}. "
                        f"Perturbing latent physics: T={active_params['temperature']}, K={active_params['top_k']}"
                    )

                console.print(
                    f"[yellow][Retry][/yellow] Retry attempt {attempt}/{max_retries} for "
                    f"'{clean_stem}' after {delay:.1f} s backoff..."
                )
                time.sleep(delay)
                delay *= 2.0

            output_path, should_retry, reason = self._dispatch_single_attempt(
                prompt=prompt,
                clean_stem=clean_stem,
                advanced_params=active_params,
            )
            last_reason = reason

            if output_path is not None:
                console.print(f"[bold green]✓ Synthesised successfully on attempt {attempt}:[/bold green] '{output_path.name}'")
                return output_path, attempt, reason

            console.print(f"[bold red][Attempt {attempt} Failed][/bold red] Reason: {reason}")
            if not should_retry:
                console.print(f"[bold red][Non-Retryable][/bold red] Halting retries for '{clean_stem}'.")
                return None, attempt, reason

        return None, max_retries, f"EXHAUSTED_RETRIES ({last_reason})"


def load_batch_prompts() -> List[Tuple[str, str, Dict[str, Any]]]:
    prompt_files = glob.glob(str(INPUT_DIR / "*.txt"))
    if not prompt_files:
        console.print("[bold red][Error][/bold red] No prompt files found in input/ directory.")
        sys.exit(1)

    latest_file = Path(max(prompt_files, key=os.path.getmtime))
    console.print(f"[cyan][Drop-and-Go][/cyan] Ingesting prompt catalogue: '{latest_file.name}'")
    raw_content = latest_file.read_text(encoding="utf-8")

    raw_blocks = raw_content.split("---")
    parsed_tasks: List[Tuple[str, str, Dict[str, Any]]] = []

    for idx, block in enumerate(raw_blocks, start=1):
        parsed = parse_prompt_block(block, idx)
        if parsed:
            parsed_tasks.append(parsed)

    if not parsed_tasks:
        console.print("[bold red][Error][/bold red] Ingested file contains no valid prompt blocks.")
        sys.exit(1)

    return parsed_tasks


if __name__ == "__main__":
    console.print("[bold cyan]SCHLOP! Studio Lyria Batch Production Engine (v1.2.0)[/bold cyan]")
    batch = load_batch_prompts()

    table = Table(title="Queued Audio Synthesis Tasks")
    table.add_column("Index", justify="right", style="cyan")
    table.add_column("Stem ID", style="magenta")
    table.add_column("Sampling Parameters", style="yellow")
    table.add_column("Prompt Excerpt", style="green")

    for i, (stem, prompt, params) in enumerate(batch, start=1):
        param_summary = f"T={params.get('temperature')} | P={params.get('top_p')} | K={params.get('top_k')}"
        table.add_row(str(i), stem, param_summary, prompt[:65] + "...")
    console.print(table)

    pipeline = LyriaAudioPipeline()
    results: List[Tuple[str, int, str, str]] = []
    total_tasks = len(batch)

    for index, (stem, prompt_text, track_params) in enumerate(batch, start=1):
        console.print(f"\n[bold yellow]Processing [{index}/{total_tasks}]:[/bold yellow] [bold white]{stem}[/bold white]")
        console.print(f"[dim]Acoustic Parameters: {track_params}[/dim]")
        start_time = time.time()

        rendered_file, attempts, reason = pipeline.generate_track_with_retry(
            prompt=prompt_text,
            output_stem=stem,
            advanced_params=track_params,
            max_retries=3,
            initial_delay=3.0,
        )
        elapsed = time.time() - start_time

        if rendered_file:
            results.append((stem, attempts, f"{elapsed:.1f} s", f"[green]{rendered_file.name}[/green]"))
        else:
            results.append((stem, attempts, f"{elapsed:.1f} s", f"[red]FAILED ({reason})[/red]"))

        if index < total_tasks and not pipeline.stub_mode:
            console.print(f"[dim]Enforcing {pipeline.cooldown_seconds:.1f} s inter-track cooldown...[/dim]")
            time.sleep(pipeline.cooldown_seconds)

    summary_table = Table(title="Batch Production Run Summary")
    summary_table.add_column("Stem ID", style="magenta")
    summary_table.add_column("Attempts", justify="center", style="cyan")
    summary_table.add_column("Duration", justify="right", style="yellow")
    summary_table.add_column("Result / Output Filename", justify="left")

    for stem, att, dur, res in results:
        summary_table.add_row(stem, str(att), dur, res)
    console.print("\n")
    console.print(summary_table)

    successful_count = sum(1 for _, _, _, r in results if "FAILED" not in r)
    if successful_count == 0 and not pipeline.stub_mode:
        console.print("\n[bold red][Fatal][/bold red] All audio synthesis tasks failed.")
        sys.exit(1)

    console.print(f"\n[bold green]✓ Batch sequence complete. {successful_count}/{total_tasks} tracks rendered to output/.[/bold green]")