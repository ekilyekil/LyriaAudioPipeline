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
# Pathlib Boilerplate (SCHLOP! Standard §1.3)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_DIR.mkdir(parents=True, exist_ok=True)

console = Console()
load_dotenv(BASE_DIR / ".env")

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


def sanitize_stem(raw_stem: str) -> str:
    """Sanitise prompt stem into a safe filename while preserving decimal indices."""
    stem = raw_stem.strip()
    # Replace illegal filesystem characters: \ / : * ? " < > |
    stem = re.sub(r'[\\/*?:"<>|]', "_", stem)
    # Normalise whitespace sequences to underscores
    stem = re.sub(r"\s+", "_", stem)
    # Strip trailing dots or spaces disallowed by Windows filesystem
    stem = stem.rstrip(". ")
    return stem or "unnamed_track"


class LyriaAudioPipeline:
    """Production audio orchestration pipeline for Google GenAI audio architectures."""

    def __init__(self, stub_mode: bool = False) -> None:
        self.stub_mode = stub_mode or (os.getenv("LYRIA_STUB_MODE", "0") == "1")
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model_name = os.getenv("LYRIA_MODEL_NAME", "lyria-3-pro-preview")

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
        """Synthesise a deterministic, silent 48 kHz 16-bit PCM WAV container for offline validation."""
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
        advanced_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Path], bool, str]:
        """Dispatch a single generation attempt. Returns (Path, should_retry, reason)."""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        config_args: Dict[str, Any] = {
            "response_modalities": ["AUDIO"],
            "temperature": 0.65,
            "top_p": 0.90,
            "top_k": 40,
        }
        if advanced_params:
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
                blocked_reasons = ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII")
                if norm_reason in blocked_reasons and not audio_bytes:
                    reason_msg = f"SAFETY_BLOCK ({finish_reason})"
                    if text_feedback:
                        reason_msg += f": {' '.join(text_feedback)}"
                    return None, False, reason_msg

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
            # Permanent configuration errors should not be retried
            if "400" in exc_str or "INVALID_ARGUMENT" in exc_str:
                return None, False, f"INVALID_ARGUMENT: {exc_str}"
            if "401" in exc_str or "403" in exc_str:
                return None, False, f"AUTH_ERROR: {exc_str}"
            return None, True, f"NETWORK_EXCEPTION: {exc_str}"

    def generate_track_with_retry(
        self,
        prompt: str,
        output_stem: str,
        advanced_params: Optional[Dict[str, Any]] = None,
        max_retries: int = 3,
        initial_delay: float = 5.0,
    ) -> Tuple[Optional[Path], int, str]:
        """Execute track generation with exponential backoff on transient errors."""
        if not prompt or not prompt.strip():
            console.print("[bold red][Error][/bold red] Cannot generate track from an empty prompt payload.")
            return None, 0, "EMPTY_PROMPT"

        clean_stem = sanitize_stem(output_stem)
        delay = initial_delay
        last_reason = "UNKNOWN"

        for attempt in range(1, max_retries + 1):
            if attempt > 1:
                console.print(
                    f"[yellow][Retry][/yellow] Retry attempt {attempt}/{max_retries} for "
                    f"'{clean_stem}' after {delay:.1f} s backoff..."
                )
                time.sleep(delay)
                delay *= 2.0

            output_path, should_retry, reason = self._dispatch_single_attempt(
                prompt=prompt,
                clean_stem=clean_stem,
                advanced_params=advanced_params,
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


def load_batch_prompts() -> List[Tuple[str, str]]:
    """Implement Drop-and-Go discovery and parse multitrack delimiter syntax."""
    prompt_files = glob.glob(str(INPUT_DIR / "*.txt"))
    if not prompt_files:
        console.print("[bold red][Error][/bold red] No prompt files found in input/ directory.")
        sys.exit(1)

    latest_file = Path(max(prompt_files, key=os.path.getmtime))
    console.print(f"[cyan][Drop-and-Go][/cyan] Ingesting prompt catalogue: '{latest_file.name}'")
    raw_content = latest_file.read_text(encoding="utf-8")

    raw_blocks = raw_content.split("---")
    parsed_prompts: List[Tuple[str, str]] = []

    for idx, block in enumerate(raw_blocks, start=1):
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        if not lines:
            continue

        stem = lines[0]
        prompt_text = " ".join(lines[1:])

        if not prompt_text:
            console.print(f"[bold red][Error][/bold red] Block {idx} ('{stem}') has no prompt body.")
            sys.exit(1)

        parsed_prompts.append((stem, prompt_text))

    if not parsed_prompts:
        console.print("[bold red][Error][/bold red] Ingested file contains no valid prompt blocks.")
        sys.exit(1)

    return parsed_prompts


if __name__ == "__main__":
    console.print("[bold cyan]SCHLOP! Studio Lyria Batch Production Engine (v1.1 Resilient)[/bold cyan]")
    batch = load_batch_prompts()

    table = Table(title="Queued Audio Synthesis Tasks")
    table.add_column("Index", justify="right", style="cyan")
    table.add_column("Stem ID", style="magenta")
    table.add_column("Prompt Excerpt", style="green")

    for i, (stem, prompt) in enumerate(batch, start=1):
        clean = sanitize_stem(stem)
        table.add_row(str(i), clean, prompt[:75] + "...")
    console.print(table)

    pipeline = LyriaAudioPipeline()

    d50_production_settings = {
        "temperature": 0.65,
        "top_p": 0.90,
        "top_k": 40,
    }

    results: List[Tuple[str, int, str, str]] = []
    total_tasks = len(batch)

    for index, (raw_stem, prompt_text) in enumerate(batch, start=1):
        stem = sanitize_stem(raw_stem)
        console.print(f"\n[bold yellow]Processing [{index}/{total_tasks}]:[/bold yellow] [bold white]{stem}[/bold white]")
        start_time = time.time()
        
        rendered_file, attempts, reason = pipeline.generate_track_with_retry(
            prompt=prompt_text,
            output_stem=stem,
            advanced_params=d50_production_settings,
            max_retries=3,
            initial_delay=5.0,
        )
        elapsed = time.time() - start_time

        if rendered_file:
            results.append((stem, attempts, f"{elapsed:.1f} s", f"[green]{rendered_file.name}[/green]"))
        else:
            results.append((stem, attempts, f"{elapsed:.1f} s", f"[red]FAILED ({reason})[/red]"))

        if index < total_tasks and not pipeline.stub_mode:
            console.print("[dim]Enforcing 5.0 s inter-track API cooldown...[/dim]")
            time.sleep(5.0)

    # Detailed Production Run Summary Table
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