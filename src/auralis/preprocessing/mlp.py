import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightning as L
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import TensorDataset, DataLoader
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassRecall,
    MulticlassConfusionMatrix,
)

CLASSES = ["speech", "music", "noise", "silence"]
EPOCHS, SEEDS = 20, 5


class MLP(L.LightningModule):
    def __init__(self, epochs=EPOCHS, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.Linear(768, 64), nn.ReLU(), nn.Linear(64, 4))
        self.loss_fn = nn.CrossEntropyLoss()
        self.train_acc = MulticlassAccuracy(4, average="micro")
        self.val_bal = MulticlassAccuracy(4, average="macro")  # balanced accuracy
        self.val_nosil = MulticlassAccuracy(
            4, average="micro", ignore_index=3
        )  # speech/music/noise only
        self.val_recall = MulticlassRecall(4, average=None)
        self.val_cm = MulticlassConfusionMatrix(4)

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, _):
        x, y = batch
        out = self(x)
        loss = self.loss_fn(out, y)
        self.train_acc.update(out, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        self.log("train_acc", self.train_acc, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        out = self(x)
        self.log("val_loss", self.loss_fn(out, y), on_step=False, on_epoch=True)
        self.val_bal.update(out, y)
        self.val_nosil.update(out, y)
        self.val_recall.update(out, y)
        self.val_cm.update(out, y)

    def on_validation_epoch_end(self):
        self.log("bal4", self.val_bal.compute())
        self.log("acc3_nosil", self.val_nosil.compute())
        rec = self.val_recall.compute()
        self.log_dict({f"recall_{c}": rec[i] for i, c in enumerate(CLASSES)})
        self.last_cm = self.val_cm.compute()
        for m in (self.val_bal, self.val_nosil, self.val_recall, self.val_cm):
            m.reset()

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.hparams.epochs
        )
        return {
            "optimizer": opt,
            "lr_scheduler": sched,
        }  # Lightning steps it once per epoch


def main():
    idx = pd.read_csv("data/features_index.csv")
    X_mel = np.load("data/features.npz")["logmel"]
    y = idx.label.map({c: i for i, c in enumerate(CLASSES)}).values
    tr, va = (idx.split == "train").values, (idx.split == "val").values
    print("train class counts:", np.bincount(y[tr]), " val:", np.bincount(y[va]))

    mu, sd = X_mel[tr].mean(), X_mel[tr].std()  # one global mean/std, train only
    print(f"mu={mu:.4f} sd={sd:.4f}")
    Xn = torch.from_numpy(((X_mel - mu) / sd).reshape(len(X_mel), -1).astype("float32"))
    yt = torch.from_numpy(y).long()

    train_ds = TensorDataset(Xn[tr], yt[tr])
    val_dl = DataLoader(TensorDataset(Xn[va], yt[va]), batch_size=2000)

    summaries, cms = [], []
    for seed in range(SEEDS):
        L.seed_everything(seed, workers=True)
        logger = CSVLogger("logs", name="mlp", version=f"seed{seed}")
        trainer = L.Trainer(
            max_epochs=EPOCHS,
            logger=logger,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            deterministic=True,
        )
        model = MLP()
        trainer.fit(model, DataLoader(train_ds, batch_size=128, shuffle=True), val_dl)

        hist = pd.read_csv(f"{logger.log_dir}/metrics.csv").groupby("epoch").first()
        if seed == 0:
            print(hist.drop(columns="step").round(3).to_string())  # per-epoch curves
        summaries.append(
            hist.drop(columns="step").tail(5).mean()
        )  # mean of last 5 epochs
        cms.append(model.last_cm.numpy())

    res = pd.DataFrame(summaries)
    print("\nlast-5-epoch mean, per seed:\n", res.round(3))
    print("\nmean over seeds:\n", res.mean().round(3))
    print("\nstd over seeds:\n", res.std().round(3))
    print("\nconfusion matrix (rows=true, cols=pred, summed over seeds):")
    print(pd.DataFrame(sum(cms), index=CLASSES, columns=CLASSES))


if __name__ == "__main__":
    main()
