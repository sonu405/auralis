import torch, torchaudio
import torchaudio.transforms as T
from pathlib import Path

CATEGORIES = ["speech", "music", "noise", "silence"]
SAMPLE_RATE = 16000 


def main() -> None:
    print("Hello from auralis!")

    audio_path = Path("data") / "noise" / "free-sound" / "noise-free-sound-0147.wav"

    wav, sr = torchaudio.load(audio_path)
    wav = wav.mean(dim=0, keepdim=True)  # Convert to mono
    if (sr != 16000):
        wav = T.Resample(orig_freq=sr, new_freq=16000)(wav)
        sr = 16000

    spec = T.Spectrogram(n_fft=512, hop_length=160)(wav)
    mel = T.MelSpectrogram(sample_rate=sr, n_fft=512, hop_length=160, n_mels=64)(wav)
    logmel = T.AmplitudeToDB(stype="power", top_db=80)(mel)

    print(f"Waveform shape: {wav.shape}, Sample rate: {sr}")
    print(f"Spectrogram shape: {spec.shape}")
    print(f"Mel Spectrogram shape: {mel.shape}")
    print(f"Log Mel Spectrogram shape: {logmel.shape}")
    print(f"Spectrogram min: {spec.min().item()}, max: {spec.max().item()}")
    print(f"Mel Spectrogram min: {mel.min().item()}, max: {mel.max().item()}")