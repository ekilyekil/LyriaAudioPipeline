import os
import struct
import sys
import unittest
import wave
from pathlib import Path

# ==============================================================================
# Pathlib Boilerplate & Test Harness Scope (§1.3, §1.6)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

# Ensure the root project directory is importable
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from main import LyriaAudioPipeline, resolve_input_prompt
from rich.console import Console

console = Console()


class TestLyriaAudioPipeline(unittest.TestCase):
    """Rigorous pre-flight test suite establishing operational readiness."""

    def setUp(self) -> None:
        """Provision deterministic state before each test case."""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.test_output = OUTPUT_DIR / "test_verification.wav"
        if self.test_output.exists():
            self.test_output.unlink()

    def tearDown(self) -> None:
        """Clean up temporary test artifacts to maintain hygiene."""
        if self.test_output.exists():
            self.test_output.unlink()

    def test_01_offline_stub_execution_and_container_integrity(self) -> None:
        """Verify deterministic stub mode synthesises a compliant 48 kHz WAV file."""
        console.print("[cyan][Test 01][/cyan] Validating offline synthetic WAV generation...")
        pipeline = LyriaAudioPipeline(stub_mode=True)
        
        output_path = pipeline.generate_track(
            prompt="Verification harmonic sequence.",
            output_filename="test_verification.wav",
        )
        
        self.assertTrue(output_path.exists(), "Output file was not created by the stub pipeline.")
        self.assertGreater(output_path.stat().st_size, 44, "File size must exceed canonical 44-byte WAV header.")

        # Inspect canonical RIFF/WAVE header fields
        with wave.open(str(output_path), "rb") as wav_file:
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            framerate = wav_file.getframerate()
            n_frames = wav_file.getnframes()

            self.assertEqual(n_channels, 1, "Stub audio must be mono ($1$ channel).")
            self.assertEqual(sample_width, 2, "Stub audio must be $16\\text{-bit}$ PCM ($2$ bytes per sample).")
            self.assertEqual(framerate, 48000, "Stub audio sample rate must be exactly $48000\\text{ Hz}$.")
            self.assertEqual(n_frames, 48000, "1.0-second stub must contain exactly $48000$ frames.")

        console.print("[green]✓ Test 01 Passed: Container adheres to 48 kHz 16-bit PCM specification.[/green]")

    def test_02_degenerate_input_rejection(self) -> None:
        """Verify empty or whitespace prompts trigger immediate early exits."""
        console.print("[cyan][Test 02][/cyan] Validating degenerate input defensive exit...")
        pipeline = LyriaAudioPipeline(stub_mode=True)

        with self.assertRaises(SystemExit) as exit_context:
            pipeline.generate_track(prompt="   ", output_filename="invalid.wav")

        self.assertEqual(exit_context.exception.code, 1, "Degenerate prompt must exit with status code 1.")
        console.print("[green]✓ Test 02 Passed: Empty prompts trigger defensive sys.exit(1).[/green]")

    def test_03_drop_and_go_ingestion(self) -> None:
        """Verify Drop-and-Go automatically detects and reads prompt files from INPUT_DIR."""
        console.print("[cyan][Test 03][/cyan] Validating Drop-and-Go prompt discovery...")
        test_prompt_file = INPUT_DIR / "sample_prompt.txt"
        sentinel_text = "Test prompt payload for Lyria pipeline acoustic verification."
        test_prompt_file.write_text(sentinel_text, encoding="utf-8")

        try:
            detected_prompt = resolve_input_prompt()
            self.assertEqual(detected_prompt, sentinel_text, "Drop-and-Go failed to read the active prompt file.")
            console.print("[green]✓ Test 03 Passed: Drop-and-Go correctly ingests active text files.[/green]")
        finally:
            if test_prompt_file.exists():
                test_prompt_file.unlink()

    def test_04_security_missing_api_key_guard(self) -> None:
        """Verify unauthenticated live initialisation terminates before network dispatch."""
        console.print("[cyan][Test 04][/cyan] Validating API key security enforcement...")
        original_key = os.environ.get("GEMINI_API_KEY")
        original_stub = os.environ.get("LYRIA_STUB_MODE")

        try:
            if "GEMINI_API_KEY" in os.environ:
                del os.environ["GEMINI_API_KEY"]
            os.environ["LYRIA_STUB_MODE"] = "0"

            with self.assertRaises(SystemExit) as exit_context:
                LyriaAudioPipeline(stub_mode=False)

            self.assertEqual(exit_context.exception.code, 1, "Missing API key must exit with code 1.")
            console.print("[green]✓ Test 04 Passed: Unauthenticated sessions are defensively blocked.[/green]")
        finally:
            if original_key is not None:
                os.environ["GEMINI_API_KEY"] = original_key
            if original_stub is not None:
                os.environ["LYRIA_STUB_MODE"] = original_stub


if __name__ == "__main__":
    console.print("[bold cyan]SCHLOP! Studio Pre-Production Verification Suite[/bold cyan]")
    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestLyriaAudioPipeline)
    result = runner.run(suite)
    
    if not result.wasSuccessful():
        sys.exit(1)