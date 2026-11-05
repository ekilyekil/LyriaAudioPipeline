import datetime
import glob
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from rich.console import Console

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
    """Production audio orchestration pipeline for the Google Lyria architecture."""

    def __init__(self, stub_mode: bool = False) -> None:
        self.stub_mode = stub_mode or (os.getenv("LYRIA_STUB_MODE", "0") == "1")
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model_name = "lyria-3-pro-preview"

        if self.stub_mode:
            console.print("[yellow][STUB][/yellow] Initialised in deterministic stub mode.")
            self.client = None
            return

        if not self.api_key:
            console.print(
                "[bold red][Error][/bold red] GEMINI_API_KEY environment variable is missing.\n"
                "Provide an API key in .env or set LYRIA_STUB_MODE=1 to run offline."
            )
            sys.exit(1)

        if genai is None:
            console.print("[bold red][Error][/bold red] google-genai package is not installed.")
            sys.exit(1)

        self.client = genai.Client(api_key=self.api_key)

    def _generate_synthetic_wav(self, duration_seconds: float = 1.0, sample_rate: int = 48000) -> bytes:
        """Synthesise a deterministic, silent 48 kHz 16-bit PCM WAV container for offline testing."""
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
        """Generate high-fidelity audio with real-time telemetry and defensive parsing."""
        if not prompt or not prompt.strip():
            console.print("[bold red][Error][/bold red] Cannot generate track from an empty prompt.")
            sys.exit(1)

        # Create timestamped filename to prevent destructive overwriting
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_stem = Path(output_stem).stem
        output_filename = f"{clean_stem}_{timestamp}.wav"
        output_path = OUTPUT_DIR / output_filename

        config_args: Dict[str, Any] = {
            "response_mime_type": "audio/wav",
            "temperature": 0.7,
            "top_p": 0.95,
        }
        if advanced_params:
            config_args.update(advanced_params)

        console.print(f"[cyan][Pipeline][/cyan] Targeting output: '{output_filename}'")
        console.print(f"[cyan][Parameters][/cyan] {config_args}")

        if self.stub_mode:
            console.print(f"[yellow][STUB][/yellow] Synthesising 48 kHz offline PCM payload...")
            raw_data = self._generate_synthetic_wav()
            output_path.write_bytes(raw_data)
            console.print(f"[green]✓ Successfully rendered (STUB):[/green] {output_path}")
            return output_path

        try:
            config = types.GenerateContentConfig(**config_args)
            
            with console.status("[bold cyan]Dispatching synthesis request to Lyria 3 Pro...[/bold cyan]", spinner="dots"):
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )

            # Defensive Candidate & Safety Inspection (§3.2)
            if not response.candidates or len(response.candidates) == 0:
                console.print("[bold red][Pipeline Error][/bold red] No candidates returned by remote model.")
                sys.exit(1)

            candidate = response.candidates[0]
            finish_reason = getattr(candidate, "finish_reason", None)
            if finish_reason and str(finish_reason).upper() not in ("STOP", "NONE", "FINISH_REASON_UNSPECIFIED"):
                console.print(f"[bold red][Safety Guard][/bold red] Generation halted with finish_reason: {finish_reason}")
                sys.exit(1)

            audio_bytes = None
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if part.inline_data and part.inline_data.mime_type.startswith("audio/"):
                        audio_bytes = part.inline_data.data
                        break

            if not audio_bytes:
                console.print("[bold red][Pipeline Error][/bold red] Model response contained no audio payload.")
                sys.exit(1)

            output_path.write_bytes(audio_bytes)
            console.print(f"[bold green]✓ Successfully synthesised and saved:[/bold green] '{output_path}'")
            return output_path

        except Exception as exc:
            console.print(f"[bold red][Pipeline Execution Failed][/bold red] {exc}")
            sys.exit(1)


def resolve_input_prompt() -> str:
    """Implement Drop-and-Go input discovery (§3.1) with default fallback."""
    text_files = glob.glob(str(INPUT_DIR / "*.txt"))
    if text_files:
        latest_file = Path(max(text_files, key=os.path.getmtime))
        console.print(f"[cyan][Drop-and-Go][/cyan] Discovered prompt source: '{latest_file.name}'")
        content = latest_file.read_text(encoding="utf-8").strip()
        if content:
            return content

    return (
        "An avant-garde industrial soundscape. A heavy, distorted analog synth bassline "
        "evolving over a geometric, syncopated electronic pulse. Raw acoustic grain, "
        "48 kHz, deep atmospheric space."
    )


if __name__ == "__main__":
    console.print("[bold cyan]SCHLOP! Studio Lyria Live Orchestration Engine[/bold cyan]")
    pipeline = LyriaAudioPipeline()

    prompt_payload = resolve_input_prompt()

    # Preset 1: The "Beautiful Monster"
    chaos_settings = {
        "temperature": 1.2,
        "top_p": 0.88,
        "top_k": 80,
        "response_mime_type": "audio/wav",
    }
    pipeline.generate_track(
        prompt=prompt_payload,
        output_stem="experimental_chaos",
        advanced_params=chaos_settings,
    )