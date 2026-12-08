import numpy as np
import pandas as pd
import torch
import torchaudio

from auralis.preprocessing.features import N_SAMPLES, sample_to_16k, convertToLogMel

CHUNK = 2048  # windows per mel call, to bound memory on very long files


def main():
    w = pd.read_csv("data/windows.csv")
    w = (
        w[w.label != "drop"]
        .sort_values(["path", "start_sample"])
        .reset_index(drop=True)
    )

    X = np.lib.format.open_memmap(
        "data/logmel_all.npy", mode="w+", dtype=np.float32, shape=(len(w), 24, 32)
    )
    ok = np.zeros(len(w), dtype=bool)
    worst = 0.0

    for path, g in w.groupby("path", sort=False):
        try:
            x, sr = torchaudio.load(path)
            x = sample_to_16k(x.mean(dim=0), sr)
        except Exception as e:
            print(f"skip {path}: {e}")
            continue

        rows = g.index.values
        starts = g.start_sample.values
        if starts.max() + N_SAMPLES > len(x):
            print(f"short file {path}")
            continue
        segs = torch.stack([x[s : s + N_SAMPLES] for s in starts])  # (n, 8000)

        for i in range(0, len(rows), CHUNK):
            sl = slice(i, i + CHUNK)
            X[rows[sl]] = convertToLogMel(segs[sl]).numpy()

        rms = 20 * torch.log10(segs.pow(2).mean(1).sqrt() + 1e-10).numpy()
        worst = max(worst, np.abs(rms - g.rms_dbfs.values).max())
        ok[rows] = True

    X.flush()
    print("max RMS mismatch (dB):", worst, "| windows missing:", (~ok).sum())
    w[ok].to_csv("data/windows_index_all.csv", index=False)  # see the warning below
    print(w.groupby(["split", "label"]).size().unstack())


if __name__ == "__main__":
    main()
