from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

# We have categories speech, music, noise, silence

MUSAN = Path("data/musan")
US8K = Path("data/urbansound")
SILENCE = Path("data/silence")
SEED = 0
DROP_US8K = {"children_playing", "street_music"}  # contain speech/music
TARGETS = {"train": 0.8, "val": 0.1, "test": 0.1}


def audio_info(p):
    i = sf.info(str(p))  # header only, no decoding
    return {
        "duration": i.duration,
        "original_sr": i.samplerate,
        "channel_count": i.channels,
        "num_samples": i.frames,
    }


def load_musan_music_annotations(music_dir: Path) -> dict:
    """stem -> dict(artist, genre, vocals), from every ANNOTATIONS file under music/."""
    frames = [
        pd.read_csv(
            f,
            sep=r"\s+",
            header=None,
            names=["stem", "genre", "cat", "recorder", "artist"],
            on_bad_lines="warn",  # report irregular lines instead of crashing
        )
        for f in sorted(music_dir.rglob("ANNOTATIONS*"))
    ]
    ann = pd.concat(frames, ignore_index=True)

    ann["artist"] = ann["artist"].astype(str).str.strip().str.lower()
    ann = ann[~ann["artist"].isin({"", "unknown", "various", "n/a", "nan"})]

    dups = ann[ann["stem"].duplicated(keep=False)].sort_values("stem")
    if not dups.empty:
        print(f"{music_dir}")
        print(f"{dups['stem'].nunique()} duplicated stems, {len(dups)} rows:")
        print(dups.to_string())

    assert ann["stem"].is_unique, "duplicate stems across ANNOTATIONS files"
    print(f"annotations parsed: {len(ann)}")

    return ann.set_index("stem")[["artist", "genre", "cat"]].to_dict("index")


def assign_by_duration(sub: pd.DataFrame, seed: int) -> dict:
    g = sub.groupby("group_id").duration.sum()
    g = g.sample(frac=1, random_state=seed)  # shuffle ties
    g = g.sort_values(ascending=False, kind="stable")  # big groups first
    total, filled, assign = g.sum(), dict.fromkeys(TARGETS, 0.0), {}
    for gid, d in g.items():
        s = max(TARGETS, key=lambda k: TARGETS[k] * total - filled[k])
        assign[gid] = s
        filled[s] += d
    return assign


def main():
    rows = []

    # ---------- MUSAN: category = top-level folder ----------
    for cat in ["speech", "music", "noise"]:
        ann = load_musan_music_annotations(MUSAN / cat) if cat == "music" else {}
        for p in sorted((MUSAN / cat).rglob("*.wav")):
            a = ann.get(p.stem)
            rows.append(
                {
                    "path": str(p),
                    "category": cat,
                    "dataset": "musan",
                    "subsource": p.parent.name,
                    "original_label": cat,
                    "group_id": f"musan_artist_{a['artist']}"
                    if a
                    else f"musan_{p.stem}",
                    "fold": None,
                    "salience": None,
                    **audio_info(p),
                }
            )

    music = [r for r in rows if r["category"] == "music"]
    n_art = sum(r["group_id"].startswith("musan_artist_") for r in music)
    print(f"music files with artist group: {n_art}/{len(music)}")

    # ---------- UrbanSound8K: everything left is "noise" ----------
    meta = pd.read_csv(US8K / "UrbanSound8K.csv")
    meta = meta[~meta["class"].isin(DROP_US8K)]
    meta = meta.rename(columns={"class": "original_label"})

    for r in meta.itertuples():
        p = US8K / f"fold{r.fold}" / r.slice_file_name
        assert p.exists(), f"missing {p}"
        rows.append(
            {
                "path": str(p),
                "category": "noise",
                "dataset": "urbansound8k",
                "subsource": f"fold{r.fold}",
                "original_label": r.original_label,
                "group_id": f"us8k_{r.fsID}",  # source recording, NOT the clip
                "fold": r.fold,
                "salience": r.salience,  # 1 = foreground, 2 = background
                **audio_info(p),
            }
        )

    # ------ Silence ------------
    for p in sorted(SILENCE.rglob("*.wav")):
        rows.append(
            {
                "path": str(p),
                "category": "silence",
                "dataset": "custom",
                "subsource": "custom",
                "original_label": "silence",
                "group_id": f"custom_{p.stem}",  # one file = one group (for now)
                "fold": None,
                "salience": None,
                **audio_info(p),
            }
        )

    df = pd.DataFrame(rows)

    # ---------- assign split ONCE, by group ----------
    rng = np.random.default_rng(SEED)
    df["split"] = None

    # MUSAN: random 80/10/10 over groups, separately per category
    for cat in ["speech", "music", "noise"]:
        m = (df.dataset == "musan") & (df.category == cat)
        assign = assign_by_duration(df[m], SEED)
        df.loc[m, "split"] = df.loc[m, "group_id"].map(assign)

    # urbansound8k: use its own folds
    us = df.dataset == "urbansound8k"
    df.loc[us, "split"] = df.loc[us, "fold"].map(
        lambda f: "test" if f == 10 else "val" if f == 9 else "train"
    )

    # Silence
    silence = df.dataset == "custom"
    df.loc[silence, "split"] = "train"  # or whatever split you want for silence

    us_split_count = df[us].groupby("group_id").split.nunique()
    leaky = us_split_count[us_split_count > 1].index
    print(f"Dropping {len(leaky)} UrbanSound8K recordings that span splits:")
    print(df[df.group_id.isin(leaky)][["group_id", "original_label", "fold", "split"]])
    df = df[~df.group_id.isin(leaky)].reset_index(drop=True)

    # ---------- checks ----------
    assert df.split.notna().all()
    assert df.path.is_unique
    assert df.groupby("group_id").split.nunique().max() == 1, "group in 2 splits!"

    df.to_csv("manifest.csv", index=False)

    print(df.groupby(["category", "split"]).size().unstack())
    print((df.groupby("category").duration.sum() / 3600).round(2), "hours")
    print(df.original_sr.value_counts())
    print(df.channel_count.value_counts())

    print(
        df.pivot_table(
            index="category", columns="split", values="duration", aggfunc="sum"
        )
        .div(3600)
        .round(2)
    )
    print(df.groupby("category").group_id.nunique())  # number of groups per class


if __name__ == "__main__":
    main()
