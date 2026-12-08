from pathlib import Path

import pandas as pd
import torch
import torchaudio
import matplotlib.pyplot as plt
import numpy as np

SR = 16000
N_SAMPLES = 8000  # 0.5 s
N_FFT = 512
HOP = 256
N_MELS = 24
F_MIN, F_MAX = 0.0, 8000.0
EPS = 1e-10  # fixed for the whole project
N_FRAMES = 1 + N_SAMPLES // HOP  # = 32

T_DIG, T_SIL, T_GUARD = -90.0, -60.0, -46.0

_mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR,
    n_fft=N_FFT,
    win_length=N_FFT,
    hop_length=HOP,
    f_min=F_MIN,
    f_max=F_MAX,
    n_mels=N_MELS,
    window_fn=torch.hann_window,
    power=2.0,  # power spectrum |X|^2
    center=True,
    pad_mode="reflect",
    norm=None,  # no filter normalisation
    mel_scale="htk",
)


_resamplers: dict[int, torchaudio.transforms.Resample] = {}


def sample_to_16k(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    if sample_rate == SR:
        return waveform
    if sample_rate not in _resamplers:
        _resamplers[sample_rate] = torchaudio.transforms.Resample(
            orig_freq=sample_rate, new_freq=SR
        )
    return _resamplers[sample_rate](waveform)


def convertToLogMel(waveform: torch.Tensor) -> torch.Tensor:
    assert waveform.shape[-1] == N_SAMPLES, (
        f"need {N_SAMPLES} samples, got {waveform.shape[-1]}"
    )

    mel = _mel(waveform)
    out = torch.log(mel + EPS)  # natural log, no per-clip normalisation
    return out


def plot_waveforms(rows, waveforms: list[torch.Tensor]) -> None:
    time_s = np.arange(N_SAMPLES) / SR

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharey=True)
    fig.suptitle("0.5s Audio Waveforms (16 kHz)")

    for row, wav, ax in zip(rows, waveforms, axes.flat):
        mono = wav[0].numpy()  # first channel, shape: (N_SAMPLES,)
        ax.plot(time_s, mono, linewidth=0.8)
        ax.set_title(str(row.category))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(alpha=0.25)

    plt.show()


def plot_log_mels(rows, log_mels: list[torch.Tensor]) -> None:
    duration_s = N_SAMPLES / SR
    rows_list = list(rows)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle("0.5s Log-Mel Spectrograms (16 kHz)")

    last_img = None
    for row, mel, ax in zip(rows_list, log_mels, axes.flat):
        spec = mel[0].detach().cpu().numpy()  # shape: (N_MELS, N_FRAMES)
        last_img = ax.imshow(
            spec,
            origin="lower",
            aspect="auto",
            extent=[0.0, duration_s, 0, spec.shape[0]],
            cmap="magma",
        )
        ax.set_title(str(row.category))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Mel Bin")

    if last_img is not None:
        fig.colorbar(last_img, ax=axes, label="Log Power")

    plt.show()


def get_label(category: str, db: float, zero_frac: float) -> str:
    if category == "silence":  # your own room-tone recordings
        return "silence"
    if db < T_DIG or zero_frac > 0.5:  # digital silence / zero padding
        return "drop"
    if db < T_SIL:
        return "silence"  # quiet window from any source
    if db < T_GUARD:
        return "drop"  # guard band
    return category


def main():
    manifest = pd.read_csv("manifest.csv")
    out = []

    for r in manifest.itertuples():
        try:
            waveform, sample_rate = torchaudio.load(r.path)
            waveform = waveform.mean(dim=0)  # convert to mono
            waveform = sample_to_16k(waveform, sample_rate)
        except Exception as e:
            print(f"skip {r.path}: {e}")
            continue

        # split to 0.5s
        no_windows = waveform.shape[-1] // N_SAMPLES
        if no_windows == 0:
            continue

        # window i covers [i * N_SAMPLES, (i + 1) * N_SAMPLES)] e.g [i*8000 + (i+1)*8000]
        w = waveform[: no_windows * N_SAMPLES].reshape(
            no_windows, N_SAMPLES
        )  # shape: (no_windows, N_SAMPLES)

        rms_db = (20 * torch.log10(w.pow(2).mean(dim=1).sqrt() + EPS)).numpy()
        zero_frac = (w == 0).float().mean(dim=1).numpy()

        for i in range(no_windows):
            db = float(rms_db[i])
            zf = float(zero_frac[i])
            out.append(
                (
                    r.path,
                    i * N_SAMPLES,
                    r.category,
                    r.split,
                    r.group_id,
                    r.dataset,
                    r.original_label,
                    get_label(r.category, db, zf),  # category, not original_label
                    db,
                    zf,
                )
            )

    cols = [
        "path",
        "start_sample",
        "category",
        "split",
        "group_id",
        "dataset",
        "original_label",
        "label",
        "rms_dbfs",
        "zero_frac",
    ]
    pd.DataFrame(out, columns=cols).to_csv("data/windows.csv", index=False)

    # plot histogram of rms_dbfs per class and print 5th, 50th and 95th percentiles
    w = pd.read_csv("data/windows.csv")
    print(len(w), w.groupby(["category", "split"]).size().unstack())
    print((len(w) * 0.5 / 3600), "hours")  # should be a bit under your ~126 h total
    print(w.groupby(["split", "label"]).size().unstack())


if __name__ == "__main__":
    main()
