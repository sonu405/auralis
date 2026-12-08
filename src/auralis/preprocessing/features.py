import torch
import torchaudio

SR = 16000
N_SAMPLES = 8000
N_FFT, HOP, N_MELS = 512, 256, 24
F_MIN, F_MAX = 0.0, 8000.0
EPS = 1e-10
N_FRAMES = 1 + N_SAMPLES // HOP  # 32

_mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR,
    n_fft=N_FFT,
    win_length=N_FFT,
    hop_length=HOP,
    f_min=F_MIN,
    f_max=F_MAX,
    n_mels=N_MELS,
    window_fn=torch.hann_window,
    power=2.0,
    center=True,
    pad_mode="reflect",
    norm=None,
    mel_scale="htk",
)

_resamplers: dict[int, torchaudio.transforms.Resample] = {}


def sample_to_16k(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    if sample_rate == SR:
        return waveform
    if sample_rate not in _resamplers:
        _resamplers[sample_rate] = torchaudio.transforms.Resample(sample_rate, SR)
    return _resamplers[sample_rate](waveform)


def convertToLogMel(waveform: torch.Tensor) -> torch.Tensor:
    assert waveform.shape[-1] == N_SAMPLES
    return torch.log(_mel(waveform) + EPS)
