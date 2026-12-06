import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torchaudio.functional as AF
from pathlib import Path
import soundfile as sf
import torch


T = -60  # Threshold for RMS in dBFS to consider a window as "silent"
SR, N = 16000, 8000


def main():
    w = pd.read_csv("windows.csv")

    w["rms_dbfs"] = w.rms_dbfs.clip(lower=-100)
    tr = w[w.split == "train"]

    cand = w[
        (w.category.isin(["speech", "music", "noise"]))
        & (w.rms_dbfs < T)
        & (w.rms_dbfs > -90)
    ]

    summary = cand.groupby("split").agg(
        windows=("path", "size"),
        files=("path", "nunique"),
        groups=("group_id", "nunique"),
    )
    summary["windows_per_file"] = (summary.windows / summary.files).round(1)
    summary["top1_share"] = (
        cand.groupby("split")
        .apply(lambda g: g.path.value_counts().head(1).sum() / len(g))
        .round(3)
    )
    summary["top5_share"] = (
        cand.groupby("split")
        .apply(lambda g: g.path.value_counts().head(5).sum() / len(g))
        .round(3)
    )
    print(summary)

    # where the pauses come from
    print(
        cand.groupby(["split", "category"]).agg(
            windows=("path", "size"),
            files=("path", "nunique"),
            groups=("group_id", "nunique"),
        )
    )

    # percentiles
    print(
        tr.groupby("category").rms_dbfs.quantile([0.05, 0.5, 0.95]).unstack().round(1)
    )
    print(
        tr.groupby(["dataset", "category"])
        .rms_dbfs.quantile([0.05, 0.5, 0.95])
        .unstack()
        .round(1)
    )
    print(
        (tr.rms_dbfs <= -100).groupby(tr.category).mean().round(3)
    )  # share of digital silence

    # plot histogram of rms_dbfs per class
    # cats = ["speech", "music", "noise", "silence"]
    # bins = np.arange(-100, 1, 2)

    # fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
    # for ax, c in zip(axs.flat, cats):
    #     x = tr[tr.category == c].rms_dbfs
    #     if len(x):
    #         ax.hist(x, bins=bins)
    #     ax.set_yscale("log")  # the quiet tail is small, so log makes it visible
    #     ax.set_title(f"{c} (n={len(x)})")
    #     ax.set_xlabel("RMS (dBFS)")
    # plt.show()

    # save those audios with dbfs < T and save to "listen" folder
    # near_T = tr[
    #     ((tr.rms_dbfs - T).abs() <= 1) & (tr.category.isin(["speech", "music"]))
    # ]  # within ±1 dB of T, speech and music only
    near_T = tr[(tr.rms_dbfs >= -90) & (tr.rms_dbfs <= T)]
    print(near_T.groupby(["category", "dataset"]).size())

    out = Path("listen")
    out.mkdir(exist_ok=True)

    def load_window(path, start):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = torch.from_numpy(x.mean(axis=1))  # mono, same as windows.csv
        if sr != SR:
            x = AF.resample(x, sr, SR)
        return x[start : start + N]

    rng = np.random.default_rng(0)
    for (cat, ds), g in near_T.groupby(["category", "dataset"]):
        for k, r in enumerate(g.sample(min(5, len(g)), random_state=0).itertuples()):
            x = load_window(r.path, r.start_sample)
            rms = x.pow(2).mean().sqrt().item()
            # original level, and a +30 dB boosted copy so you can actually hear the content
            sf.write(out / f"{cat}_{ds}_{k}_orig.wav", x.numpy(), SR)
            boost = min(10 ** (30 / 20), 0.5 / (x.abs().max().item() + 1e-9))
            sf.write(out / f"{cat}_{ds}_{k}_boost.wav", (x * boost).numpy(), SR)
            print(
                f"{cat:7s} {ds:13s} {k} {r.rms_dbfs:6.1f} dBFS  {Path(r.path).name} @ {r.start_sample}"
            )


if __name__ == "__main__":
    main()
