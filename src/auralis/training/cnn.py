from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, Subset, TensorDataset, WeightedRandomSampler
from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassRecall

CLASSES = ["speech", "music", "noise", "silence"]
EPOCHS, SEEDS, DRAWS = 30, 3, 20000
SMOKE = False  # True: 1 seed, 3 epochs, to check memory and the pipeline first
if SMOKE:
    EPOCHS, SEEDS = 3, 1

F32 = Path("data/logmel_all.npy")
F16 = Path("data/logmel_all_f16.npy")


def ensure_f16():
    """One-time, chunked float32 -> float16 conversion (never holds the full array)."""
    if F16.exists():
        return
    src = np.load(F32, mmap_mode="r")
    dst = np.lib.format.open_memmap(F16, mode="w+", dtype=np.float16, shape=src.shape)
    for i in range(0, len(src), 50000):
        dst[i : i + 50000] = src[i : i + 50000].astype(np.float16)
    dst.flush()
    del dst
    print("wrote", F16, flush=True)


def ds_block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),  # depthwise
        nn.BatchNorm2d(cin),
        nn.ReLU(),
        nn.Conv2d(cin, cout, 1, bias=False),  # pointwise
        nn.BatchNorm2d(cout),
        nn.ReLU(),
    )


def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, 1, 1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        ds_block(16, 32, 2),
        ds_block(32, 64, 2),
        ds_block(64, 96, 2),
        ds_block(96, 128, 1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 4),
    )


def make_mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(768, 64), nn.ReLU(), nn.Linear(64, 4))


class Clf(L.LightningModule):
    def __init__(self, body, mu, sd, epochs=EPOCHS, lr=2e-3):
        super().__init__()
        self.body, self.epochs, self.lr = body, epochs, lr
        self.register_buffer(
            "mu", torch.tensor(float(mu))
        )  # normalisation lives in the model
        self.register_buffer("sd", torch.tensor(float(sd)))
        self.loss_fn = nn.CrossEntropyLoss()
        self.rec = MulticlassRecall(4, average=None)
        self.cm = MulticlassConfusionMatrix(4)

    def forward(self, x):  # x: raw log-mel (B, 24, 32), float16 or float32
        x = x.float()
        return self.body(((x - self.mu) / self.sd).unsqueeze(1))

    def training_step(self, b, _):
        x, y = b
        out = self(x)
        loss = self.loss_fn(out, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        self.log(
            "train_acc",
            (out.argmax(1) == y).float().mean(),
            on_step=False,
            on_epoch=True,
        )
        return loss

    def validation_step(self, b, _):
        x, y = b
        out = self(x)
        self.log("val_loss", self.loss_fn(out, y), on_epoch=True)
        self.rec.update(out, y)
        self.cm.update(out, y)

    def on_validation_epoch_end(self):
        r = self.rec.compute()
        self.log("bal4", r.mean())
        self.log("rec_sp_mu_no", r[:3].mean())  # mean of speech/music/noise recall
        self.log_dict({f"recall_{c}": r[i] for i, c in enumerate(CLASSES)})
        self.last_cm = self.cm.compute()
        self.rec.reset()
        self.cm.reset()

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        return {
            "optimizer": opt,
            "lr_scheduler": torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, self.epochs
            ),
        }


def main():
    ensure_f16()
    idx = pd.read_csv("data/windows_index_all.csv")
    X = torch.from_numpy(np.load(F16))  # (N, 24, 32) float16, ~1.2 GB
    y = torch.from_numpy(
        idx.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy().astype("int64")
    )
    tr_idx = np.flatnonzero((idx.split == "train").to_numpy())
    va_idx = np.flatnonzero((idx.split == "val").to_numpy())  # test is never touched
    print("loaded", tuple(X.shape), flush=True)

    # mean/std over the train split, in chunks (no float64 copy of the whole split)
    s = s2 = 0.0
    n = 0
    for i in range(0, len(tr_idx), 50000):
        c = X[torch.from_numpy(tr_idx[i : i + 50000])].double()
        s += c.sum().item()
        s2 += (c * c).sum().item()
        n += c.numel()
    mu = s / n
    sd = (s2 / n - mu**2) ** 0.5
    print(f"mu={mu:.4f} sd={sd:.4f}  (write these in the notes)", flush=True)

    full = TensorDataset(X, y)
    train_ds = Subset(full, tr_idx)  # a view, no copy
    val_dl = DataLoader(
        TensorDataset(
            X[torch.from_numpy(va_idx)], y[torch.from_numpy(va_idx)]
        ),  # ~120 MB
        batch_size=4096,
    )
    y_tr = y[torch.from_numpy(tr_idx)].numpy()
    counts = np.bincount(y_tr)
    w = torch.from_numpy(1.0 / counts[y_tr])  # per-sample weight, class-balanced
    print(
        "train counts:",
        counts,
        "| val counts:",
        np.bincount(y[torch.from_numpy(va_idx)].numpy()),
        flush=True,
    )

    # for name, make in [("mlp", make_mlp), ("cnn", make_cnn)]:
    for name, make in [("cnn", make_cnn)]:
        rows, cms = [], []
        for seed in range(SEEDS):
            L.seed_everything(seed, workers=True)
            sampler = WeightedRandomSampler(
                w,
                DRAWS,
                replacement=True,
                generator=torch.Generator().manual_seed(seed),
            )
            logger = CSVLogger("logs", name=name, version=f"seed{seed}")
            trainer = L.Trainer(
                max_epochs=EPOCHS,
                logger=logger,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
            )
            m = Clf(make(), mu, sd)
            if seed == 0:
                print(
                    name,
                    "params:",
                    sum(p.numel() for p in m.body.parameters()),
                    flush=True,
                )
            trainer.fit(
                m,
                DataLoader(train_ds, batch_size=128, sampler=sampler, num_workers=0),
                val_dl,
            )

            Path("checkpoints").mkdir(exist_ok=True)
            torch.save(m.state_dict(), f"checkpoints/{name}_seed{seed}.pt")

            h = (
                pd.read_csv(f"{logger.log_dir}/metrics.csv")
                .groupby("epoch")
                .first()
                .drop(columns="step")
            )
            rows.append(h.tail(5).mean())
            cms.append(m.last_cm.numpy())

        res = pd.DataFrame(rows)
        print(f"\n=== {name}: last-5-epoch mean per seed ===\n", res.round(3))
        print("mean:\n", res.mean().round(3), "\nstd:\n", res.std().round(3))
        print(pd.DataFrame(sum(cms), index=CLASSES, columns=CLASSES), flush=True)


if __name__ == "__main__":
    main()
