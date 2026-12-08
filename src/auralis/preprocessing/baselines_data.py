"""
This is step 4 of the project where we define the baelines.
It answers two questions
1. What is the base score aiming for?
If a logistic regression on three numbers (RMS, ZCR, centroid) already gets
85%, the CNN has to beat 85%, and "the CNN gets 90%" means much less than it
sounds. These baselines are the numbers model is judged against.

2. Does dataset contain shortcuts?
A model can score well by learning something that isn't "what the sound is": the
loudness of a dataset, the sample rate of a source, the dataset's recording
style. If level alone separates speech, music and noise, a CNN will happily use
it and fail on your own recordings. Part 4 finds that out cheaply, with models
that take seconds to train.


We build 4 baselines, A-D.
RMS Threshold ---> A ---> Silence is separable by level.
RMS, ZCR, centroid ----> B -----> how far three hand-made features get.
24 band means (time-averaged log-mel) ----> C -----> How much spectral shape alone gives, with no temporal information.
Flattened 24×32 MLP ----> D ----> Adds time structure, with no convolution. Closest to the CNN, so the CNN must beat this one in particular.
"""

import pandas as pd
import torch
import torchaudio
import matplotlib.pyplot as plt
import numpy as np
from auralis.preprocessing.features import SR, N_SAMPLES, sample_to_16k, convertToLogMel


def compute_zcr(x: torch.Tensor) -> float:
    return ((x[1:] * x[:-1]) < 0).float().mean().item()


def compute_centroid(x: torch.Tensor) -> float:
    # whole 0.5 s window, rectangular window, power spectrum (decision: write this in your notes)
    P = torch.fft.rfft(x).abs() ** 2
    f = torch.fft.rfftfreq(len(x), d=1 / SR)
    total = P.sum()
    return ((f * P).sum() / total).item() if total > 0 else 0.0


def compute24x32LogMel(w, n_frames=32, n_mels=24, eps=1e-10):
    hop = len(w) // n_frames  # chosen so the window yields ~32 frames
    n_fft = 512 if SR <= 16000 else 1024  # frame length ~32 ms at 16 kHz

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR,
        n_fft=n_fft,
        hop_length=hop,
        n_mels=n_mels,
        power=2.0,  # power spectrogram
        center=True,
    )

    S = mel(w)  # (24, 33)
    return torch.log(S + eps)[:, :n_frames]  # (24, 32)


def main():
    w = pd.read_csv("data/windows.csv")

    # Filter w so that it contanis only train and val and upto 5000 from train and 2000 from val.
    m = (w["label"] != "drop") & w.split.isin(["train", "val"])
    w = w[m]

    CAPS = {"train": 5000, "val": 2000}
    parts = [
        g.sample(min(len(g), CAPS[s]), random_state=0)
        for (s, _), g in w.groupby(["split", "label"])
    ]

    # this now contains CAP amount entries for train_speech, train_silence...
    # val_silence, val_speech etc.
    w = pd.concat(parts)

    kept, zcr, sc, logmel, rms_check = [], [], [], [], []
    for path, g in w.groupby("path", sort=False):  # load each file once
        try:
            x, sr = torchaudio.load(path)
            x = sample_to_16k(x.mean(dim=0), sr)
        except Exception as e:
            print(f"skip {path}: {e}")
            continue
        for r in g.itertuples():
            seg = x[r.start_sample : r.start_sample + N_SAMPLES]
            if len(seg) != N_SAMPLES:
                continue
            kept.append(r.Index)
            zcr.append(compute_zcr(seg))
            sc.append(compute_centroid(seg))
            logmel.append(convertToLogMel(seg).numpy())
            rms_check.append(20 * np.log10(seg.pow(2).mean().sqrt().item() + 1e-10))
    w = w.loc[kept].reset_index(drop=True)  # same order as the arrays
    w["zcr"], w["centroid"] = zcr, sc

    # spot check: loader agrees with windows.csv
    diff = np.abs(np.array(rms_check) - w.rms_dbfs.values)
    print("max RMS mismatch (dB):", diff.max())

    np.savez("data/features.npz", logmel=np.stack(logmel))
    w.to_csv(
        "data/features_index.csv", index=False
    )  # label, split, dataset, rms_dbfs, zcr, centroid...
    print(w.groupby(["split", "label"]).size().unstack())


if __name__ == "__main__":
    main()
