import os
import contextlib
import re
import torch
import numpy as np
from huggingface_hub import hf_hub_download
from silero_stress import load_accentor

from f5_tts.infer.utils_infer import (
    infer_process,
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
)
from f5_tts.model import DiT

MODEL_CFG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
MODEL_REPO = "ESpeech/ESpeech-TTS-1_RL-V2"
MODEL_FILE = "espeech_tts_rlv2.pt"
VOCAB_FILE = "vocab.txt"

class F5_Engine:
    def __init__(self, voice_configs: dict, nfe_steps: int, speed: float, debug: bool = False):
        self.debug = debug
        self.speed = speed
        self.nfe_steps = nfe_steps

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. GPU is required for F5-TTS.")
        self.device = torch.device("cuda")
        
        # Load core models
        self.model = self._load_tts_model().to(self.device)
        self.vocoder = load_vocoder().to(self.device)
        self.accentizer = self._load_accentizer()

        # Preprocess voice references (audio and text)
        self.voice_references = {}
        for name, config in voice_configs.items():
            ref_audio_path = config["ref_audio"]
            ref_text = config["ref_text"]
            
            processed_ref_text = self._apply_hybrid_accentuation(ref_text)
            ref_audio_proc, processed_ref_text_final = preprocess_ref_audio_text(
                ref_audio_path,
                processed_ref_text
            )
            self.voice_references[name] = (ref_audio_proc, processed_ref_text_final)
            
    def _load_tts_model(self) -> DiT:
        """Downloads and loads the DiT model from HuggingFace."""
        model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
        vocab_path = hf_hub_download(repo_id=MODEL_REPO, filename=VOCAB_FILE)
        return load_model(DiT, MODEL_CFG, model_path, vocab_file=vocab_path)

    def _load_accentizer(self):
        """Loads silero-stress for automatic Russian accentuation."""
        try:
            accentizer = load_accentor()
            accentizer.to('cpu')
            return accentizer
        except Exception:
            return None

    def _apply_hybrid_accentuation(self, text: str) -> str:
        """
        Applies automatic stress marks only to words without manual '+' markers.
        Preserves manual user corrections and punctuation.
        """
        if not self.accentizer or '+' not in text:
            return self.accentizer(text) if self.accentizer else text
            
        tokens = re.findall(r'([а-яА-ЯёЁ+]+|[^а-яА-ЯёЁ+]+)', text)
        words_to_accent =[t for t in tokens if '+' not in t and re.search(r'[а-яА-ЯёЁ]', t)]
        
        if not words_to_accent:
            return text
            
        text_to_accent = ' '.join(words_to_accent)
        accented_text = self.accentizer(text_to_accent)
        accented_words = iter(accented_text.split())
        
        result_tokens =[]
        for token in tokens:
            if '+' not in token and re.search(r'[а-яА-ЯёЁ]', token):
                try:
                    result_tokens.append(next(accented_words))
                except StopIteration:
                    result_tokens.append(token)
            else:
                result_tokens.append(token)
                
        return "".join(result_tokens)

    def synthesize(self, text: str, voice_name: str) -> tuple[np.ndarray, int]:
        """
        Synthesizes the given text using the specified voice.
        Returns the generated PCM wave array and sample rate.
        """
        if voice_name not in self.voice_references:
            voice_name = next(iter(self.voice_references))
            
        ref_audio_proc, processed_ref_text_final = self.voice_references[voice_name]
        accented_text = self._apply_hybrid_accentuation(text)
        
        infer_kwargs = dict(
            ref_audio=ref_audio_proc,
            ref_text=processed_ref_text_final,
            gen_text=accented_text,
            model_obj=self.model,
            vocoder=self.vocoder,
            nfe_step=self.nfe_steps,
            speed=self.speed
        )

        try:
            if self.debug:
                wave, sr, _ = infer_process(**infer_kwargs)
            else:
                # Suppress verbose outputs from the upstream library during inference
                with open(os.devnull, 'w') as f, \
                     contextlib.redirect_stdout(f), \
                     contextlib.redirect_stderr(f):
                    wave, sr, _ = infer_process(**infer_kwargs)
            
            if wave is None:
                raise ValueError("Inference returned None.")
                
            return wave, sr
            
        except Exception as e:
            raise RuntimeError(f"F5-TTS inference failed: {e}")