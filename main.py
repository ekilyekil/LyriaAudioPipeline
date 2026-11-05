import base64
import datetime
import glob
import os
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

    def generate_track(
        self,
        prompt: str,
        output_stem: str,
        advanced_params: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Execute audio generation and output safely to the anchored OUTPUT_DIR."""
        if not prompt or not prompt.strip():
            console.print("[bold red][Error][/bold red] Cannot generate track from an empty prompt payload.")
            sys.exit(1)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_stem = Path(output_stem).stem.strip()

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
            console.print(f"[green]✓ Successfully rendered (STUB):[/green] {stub_path.name}")
            return stub_path

        try:
            config = types.GenerateContentConfig(**config_args)
            with console.status(f"[bold cyan]Synthesising '{clean_stem}' via {self.model_name}...[/bold cyan]", spinner="dots"):
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )

            if not response.candidates or len(response.candidates) == 0:
                console.print(f"[bold red][Error][/bold red] No candidates returned for '{clean_stem}'.")
                sys.exit(1)

            candidate = response.candidates[0]

            # Normalised enum evaluation to prevent false-positive safety halts
            finish_reason = getattr(candidate, "finish_reason", None)
            if finish_reason:
                raw_reason = getattr(finish_reason, "name", str(finish_reason)).upper()
                norm_reason = raw_reason.split(".")[-1]
                allowed_reasons = ("STOP", "NONE", "FINISH_REASON_UNSPECIFIED")
                if norm_reason not in allowed_reasons:
                    console.print(f"[bold red][Safety Guard][/bold red] Generation halted with finish_reason: {finish_reason}")
                    sys.exit(1)

            audio_bytes: Optional[bytes] = None
            detected_mime: str = "audio/wav"
            text_feedback: List[str] = []

            # Inspect parts for audio byte stream and diagnostic text feedback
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

            if not audio_bytes:
                console.print(f"[bold red][Pipeline Error][/bold red] No audio byte stream returned for '{clean_stem}'.")
                if text_feedback:
                    console.print(f"[yellow][Model Response Text][/yellow] {' '.join(text_feedback)}")
                sys.exit(1)

            # Map file extension dynamically based on actual returned MIME type
            ext = ".wav"
            if "mp3" in detected_mime or "mpeg" in detected_mime:
                ext = ".mp3"
            elif "flac" in detected_mime:
                ext = ".flac"
            elif "ogg" in detected_mime:
                ext = ".ogg"

            output_filename = f"{clean_stem}_{timestamp}{ext}"
            output_path = OUTPUT_DIR / output_filename
            output_path.write_bytes(audio_bytes)
            console.print(f"[bold green]✓ Successfully synthesised ({detected_mime}):[/bold green] '{output_path.name}'")
            return output_path

        except Exception as exc:
            console.print(f"[bold red][Pipeline Execution Failed][/bold red] {exc}")
            sys.exit(1)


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
    console.print("[bold cyan]SCHLOP! Studio Lyria Batch Production Engine[/bold cyan]")
    batch = load_batch_prompts()

    table = Table(title="Queued Audio Synthesis Tasks")
    table.add_column("Index", justify="right", style="cyan")
    table.add_column("Stem ID", style="magenta")
    table.add_column("Prompt Excerpt", style="green")

    for i, (stem, prompt) in enumerate(batch, start=1):
        table.add_row(str(i), stem, prompt[:75] + "...")
    console.print(table)

    pipeline = LyriaAudioPipeline()

    d50_production_settings = {
        "temperature": 0.65,
        "top_p": 0.90,
        "top_k": 40,
    }

    total_tasks = len(batch)
    for index, (stem, prompt_text) in enumerate(batch, start=1):
        console.print(f"\n[bold yellow]Processing [{index}/{total_tasks}]:[/bold yellow] [bold white]{stem}[/bold white]")
        pipeline.generate_track(
            prompt=prompt_text,
            output_stem=stem,
            advanced_params=d50_production_settings,
        )

        # Enforce rate-limit cooldown between cloud dispatches
        if index < total_tasks and not pipeline.stub_mode:
            console.print("[dim]Enforcing 5.0 s API cooldown...[/dim]")
            time.sleep(5.0)

    console.print("\n[bold green]✓ Batch production sequence complete. All tracks rendered to output/.[/bold green]")