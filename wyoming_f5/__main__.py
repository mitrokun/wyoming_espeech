import argparse
import asyncio
import logging
import os
from functools import partial

from wyoming.info import Attribution, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncServer

from . import __version__
from .f5_engine import F5_Engine
from .handler import F5EventHandler

_LOGGER = logging.getLogger(__name__)

class F5ColorFormatter(logging.Formatter):
    """Custom formatter to add colors to specific log messages."""
    GREEN = "\033[38;2;38;162;105m"
    ORANGE = "\033[38;2;180;120;50m"
    DIM = "\033[2m"
    RESET = "\033[0m"

    def format(self, record):
        log_message = super().format(record)
        msg = record.getMessage()
        
        if "Synth:" in msg:
            return f"{self.GREEN}{log_message}{self.RESET}"
        
        if "Done: RTFX:" in msg:
            return f"{self.ORANGE}{log_message}{self.RESET}"
        
        return f"{self.DIM}{log_message}{self.RESET}"

async def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--voice",
        required=True,
        nargs=2,
        action="append",
        metavar=("WAV_PATH", "TEXT"),
        help="Set a voice. Path to WAV file and its corresponding text.",
    )

    parser.add_argument("--uri", default="tcp://0.0.0.0:10206", help="URI of the server")
    parser.add_argument("--streaming", action="store_true", help="Enable streaming")
    parser.add_argument("--nfe-step", type=int, default=16, help="Number of NFE steps")
    parser.add_argument("--speed", type=float, default=1.0, help="Synthesis speed")
    
    # --- SMART BUFFERING PARAMETERS ---
    parser.add_argument(
        "--min-characters", 
        type=int, 
        default=30, 
        help="Min characters to buffer for the first fast synthesis batch (default: 30)"
    )
    parser.add_argument(
        "--max-characters", 
        type=int, 
        default=260, 
        help="Max character limit for accumulating subsequent chunks (default: 300)"
    )
    
    parser.add_argument("--auto-punctuation", default=".?!", help="Auto-punctuation characters")
    parser.add_argument("--samples-per-chunk", type=int, default=1024, help="Samples per audio chunk")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    parser.add_argument("--log-format", default=logging.BASIC_FORMAT, help="Log format")
    parser.add_argument("--version", action="version", version=__version__, help="Show version")
    args = parser.parse_args()

    # Apply color formatter
    handler = logging.StreamHandler()
    handler.setFormatter(F5ColorFormatter(args.log_format))
    
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG if args.debug else logging.INFO)
    root_logger.addHandler(handler)

    # Suppress verbose third-party loggers
    logging.getLogger("wyoming").setLevel(logging.INFO)

    _LOGGER.debug(args)

    wyoming_voices = []
    engine_voice_configs = {}
    
    for i, voice_data in enumerate(args.voice):
        audio_path, text = voice_data
        stable_name = f"espeech-voice-{i+1:02d}"
        description = os.path.splitext(os.path.basename(audio_path))[0]
        
        wyoming_voices.append(
            TtsVoice(
                name=stable_name,
                description=description,
                attribution=Attribution(name="", url=""),
                installed=True,
                version=__version__,
                languages=["ru-Ru"],
            )
        )
        
        engine_voice_configs[stable_name] = {
            "ref_audio": audio_path,
            "ref_text": text,
        }

    wyoming_info = Info(
        tts=[
            TtsProgram(
                name="ESpeech",
                description="Wyoming server for F5-TTS",
                attribution=Attribution(name="ESpeech", url="https://huggingface.co/ESpeech"),
                installed=True,
                version=__version__,
                supports_synthesize_streaming=args.streaming,
                voices=wyoming_voices,
            )
        ],
    )
    
    _LOGGER.info(f"Voices configured: {len(wyoming_voices)}. Streaming: {'ON' if args.streaming else 'OFF'}.")
    _LOGGER.info("Initializing F5-TTS engine...")
    try:
        f5_engine = F5_Engine(
            voice_configs=engine_voice_configs,
            nfe_steps=args.nfe_step,
            speed=args.speed,
            debug=False
        )
    except RuntimeError as e:
        _LOGGER.fatal(e)
        return

    _LOGGER.info("Engine is ready.")

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Server is ready and listening on URI: %s", args.uri)
    
    await server.run(
        partial(
            F5EventHandler,
            wyoming_info,
            args,
            f5_engine,
        )
    )

def run():
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    run()