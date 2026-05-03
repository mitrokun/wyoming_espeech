import argparse
import asyncio
import io
import logging
import time
import wave
import soundfile as sf

from sentence_stream import SentenceBoundaryDetector
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from .f5_engine import F5_Engine
from .text_normalizer import TextNormalizer

_LOGGER = logging.getLogger(__name__)

# Global lock to prevent multiple concurrent GPU inferences (Avoids CUDA OOM)
_INFERENCE_LOCK = asyncio.Lock()

class F5EventHandler(AsyncEventHandler):
    def __init__(
        self,
        wyoming_info: Info,
        cli_args: argparse.Namespace,
        f5_engine: F5_Engine,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.cli_args = cli_args
        self.wyoming_info_event = wyoming_info.event()
        self.f5_engine = f5_engine
        self.normalizer = TextNormalizer()
        
        # Buffering limits
        self.min_chars = getattr(cli_args, "min_characters", 30)
        self.max_chars = getattr(cli_args, "max_characters", 300)

        self.sbd: SentenceBoundaryDetector | None = None
        self._synthesize: Synthesize | None = None
        self._is_streaming = False
        self._audio_started = False
        self._is_first_batch = True
        
        self._sentence_buffer: str = ""
        _LOGGER.debug(f"Handler initialized. Min chars: {self.min_chars}, Max chars: {self.max_chars}")

    async def handle_event(self, event: Event) -> bool:
        """Processes incoming Wyoming events."""
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            _LOGGER.debug("Sent info")
            return True

        try:
            if self._is_streaming:
                if SynthesizeChunk.is_type(event.type):
                    await self._handle_stream_chunk(SynthesizeChunk.from_event(event))
                elif SynthesizeStop.is_type(event.type):
                    await self._handle_stream_stop()
                return True

            if SynthesizeStart.is_type(event.type) and self.cli_args.streaming:
                await self._handle_stream_start(SynthesizeStart.from_event(event))
            elif Synthesize.is_type(event.type):
                await self._handle_single_synthesize(Synthesize.from_event(event))
            
            return True

        except Exception as err:
            _LOGGER.exception("Error processing event")
            await self.write_event(Error(text=str(err), code=err.__class__.__name__).event())
            self._is_streaming = False
        
        return True

    async def _handle_stream_start(self, stream_start: SynthesizeStart):
        _LOGGER.debug("Text stream started")
        self.sbd = SentenceBoundaryDetector()
        self._synthesize = Synthesize(text="", voice=stream_start.voice)
        self._is_streaming = True
        self._audio_started = False
        self._is_first_batch = True
        self._sentence_buffer = ""

    async def _process_sentence(self, sentence: str):
        """Accumulates sentences into a buffer based on min/max character limits."""
        sentence = sentence.strip()
        if not sentence:
            return

        # 1. FIRST BATCH LOGIC (Fast Start / TTFA Optimization)
        if self._is_first_batch:
            if self._sentence_buffer:
                self._sentence_buffer += " " + sentence
            else:
                self._sentence_buffer = sentence
            
            if len(self._sentence_buffer) >= self.min_chars:
                _LOGGER.debug(f"First batch ready ({len(self._sentence_buffer)} chars). Flushing buffer.")
                await self._flush_buffer()
                self._is_first_batch = False
            return

        # 2. SUBSEQUENT BATCHES LOGIC (Throughput Maximization)
        current_buffer_len = len(self._sentence_buffer)
        new_sentence_len = len(sentence)

        # If the incoming sentence alone is larger than the max capacity
        if new_sentence_len >= self.max_chars:
            if self._sentence_buffer:
                await self._flush_buffer() 
            _LOGGER.debug(f"Large sentence detected ({new_sentence_len} chars). Synthesizing immediately.")
            await self._synthesize_and_stream_audio(sentence)
            return

        # If adding the new sentence exceeds the maximum buffer limit
        if current_buffer_len > 0 and (current_buffer_len + new_sentence_len + 1) > self.max_chars:
            _LOGGER.debug(f"Buffer is full ({current_buffer_len} chars). Flushing before adding new sentence.")
            await self._flush_buffer()

        if self._sentence_buffer:
            self._sentence_buffer += " " + sentence
        else:
            self._sentence_buffer = sentence

    async def _flush_buffer(self):
        """Forces synthesis of the accumulated text and clears the buffer."""
        text_to_synthesize = self._sentence_buffer.strip()
        self._sentence_buffer = "" 

        if text_to_synthesize:
            await self._synthesize_and_stream_audio(text_to_synthesize)

    async def _handle_stream_chunk(self, stream_chunk: SynthesizeChunk):
        assert self.sbd is not None
        for sentence in self.sbd.add_chunk(stream_chunk.text):
            await self._process_sentence(sentence)

    async def _handle_stream_stop(self):
        assert self.sbd is not None
        remaining_text = self.sbd.finish()
        if remaining_text:
            await self._process_sentence(remaining_text)

        await self._flush_buffer()

        if self._audio_started:
            await self.write_event(AudioStop().event())
        
        await self.write_event(SynthesizeStopped().event())
        _LOGGER.debug("Text stream stopped")
        self._is_streaming = False

    async def _handle_single_synthesize(self, synthesize: Synthesize):
        """Handles non-streaming requests by splitting them and streaming back the audio chunks."""
        self._audio_started = False
        self._is_first_batch = True
        self._sentence_buffer = ""
        self._synthesize = synthesize
        
        sbd = SentenceBoundaryDetector()
        sentences = list(sbd.add_chunk(synthesize.text))
        final_text = sbd.finish()
        if final_text:
            sentences.append(final_text)

        if not sentences:
            if not self._audio_started:
                 await self.write_event(SynthesizeStopped().event())
            else:
                 await self.write_event(AudioStop().event())
            return
            
        for sentence in sentences:
            await self._process_sentence(sentence)

        await self._flush_buffer()

        if self._audio_started:
            await self.write_event(AudioStop().event())
        
        await self.write_event(SynthesizeStopped().event())

    async def _synthesize_and_stream_audio(self, text: str):
        """Executes inference sequentially and immediately streams PCM bytes to the client."""
        if self._synthesize and self._synthesize.voice:
             voice_name = self._synthesize.voice.name
        else:
             _LOGGER.warning("No voice selected for synthesis. Using default.")
             voice_name = "default"
        
        normalized_text = self.normalizer.normalize(text)
        if not normalized_text:
            return

        # Auto-punctuation prevents the model from swallowing the final syllable
        if self.cli_args.auto_punctuation and normalized_text[-1] not in self.cli_args.auto_punctuation:
            normalized_text += self.cli_args.auto_punctuation[0]

        _LOGGER.debug(f"Synth: '{normalized_text}'")
        start_time = time.monotonic()
        loop = asyncio.get_running_loop()

        # Enforce sequential GPU processing to prevent memory collision
        async with _INFERENCE_LOCK:
            final_wave, sample_rate = await loop.run_in_executor(
                None, self.f5_engine.synthesize, normalized_text, voice_name
            )

        elapsed_time = time.monotonic() - start_time
        audio_duration = len(final_wave) / sample_rate
        
        # Calculate Real-Time Factor (RTFX)
        rtfx = audio_duration / max(elapsed_time, 1e-6)
        _LOGGER.debug(f"Done: RTFX: {rtfx:.2f}x[{audio_duration:.2f}s / {elapsed_time:.2f}s]")
        
        # Prepare and stream audio to the Wyoming client
        wav_buffer = io.BytesIO()
        sf.write(wav_buffer, final_wave, sample_rate, format='WAV', subtype='PCM_16')
        wav_buffer.seek(0)
        
        with wave.open(wav_buffer, "rb") as wav_file:
            rate, width, channels = wav_file.getframerate(), wav_file.getsampwidth(), wav_file.getnchannels()
            
            # Dispatch AudioStart event only on the very first chunk
            if not self._audio_started:
                await self.write_event(AudioStart(rate=rate, width=width, channels=channels).event())
                self._audio_started = True
            
            audio_bytes = wav_file.readframes(wav_file.getnframes())
            bytes_per_chunk = width * channels * self.cli_args.samples_per_chunk
            
            # Send binary data incrementally
            for i in range(0, len(audio_bytes), bytes_per_chunk):
                chunk = audio_bytes[i : i + bytes_per_chunk]
                await self.write_event(AudioChunk(audio=chunk, rate=rate, width=width, channels=channels).event())