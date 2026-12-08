import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, balanced_accuracy_score


def main():
    CLASSES = ["speech", "music", "noise", "silence"]
    idx = pd.read_csv("data/features_index.csv")
    X_mel = np.load("data/features.npz")["logmel"]  # (N, 24, 32)
    y = idx.label.map({c: i for i, c in enumerate(CLASSES)}).values
    tr, va = (idx.split == "train").values, (idx.split == "val").values

    def report(name, y_true, y_pred, show_cm=False):
        cm = confusion_matrix(y_true, y_pred, labels=range(4))
        recall = cm.diagonal() / cm.sum(1)
        # 3-class: silence merged into noise
        m3 = lambda a: np.where(a == 3, 2, a)
        acc3 = (m3(y_true) == m3(y_pred)).mean()
        print(
            f"{name:12s} bal4={balanced_accuracy_score(y_true, y_pred):.3f} "
            f"acc3={acc3:.3f} recall={dict(zip(CLASSES, recall.round(3)))}"
        )
        if show_cm:
            print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))

    # --- A: level only (silence vs rest). Midpoint of the guard band is -53 dBFS
    pred_sil = idx.rms_dbfs.values[va] < -53
    true_sil = y[va] == 3
    print(
        "A silence recall:",
        pred_sil[true_sil].mean(),
        " precision:",
        true_sil[pred_sil].mean(),
    )

    # --- B: RMS, ZCR, centroid
    Xb = idx[["rms_dbfs", "zcr", "centroid"]].values
    sb = StandardScaler().fit(Xb[tr])  # train statistics only
    Xb = sb.transform(Xb)
    clf_b = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        Xb[tr], y[tr]
    )
    report("B logreg", y[va], clf_b.predict(Xb[va]))
    tree = DecisionTreeClassifier(
        max_depth=6, class_weight="balanced", random_state=0
    ).fit(Xb[tr], y[tr])
    report("B tree", y[va], tree.predict(Xb[va]))

    # --- C: mean over time of each log-mel band (24 features)
    Xc = X_mel.mean(axis=2)
    sc = StandardScaler().fit(Xc[tr])
    Xc = sc.transform(Xc)
    clf_c = LogisticRegression(max_iter=3000, class_weight="balanced").fit(
        Xc[tr], y[tr]
    )
    report("C logreg", y[va], clf_c.predict(Xc[va]))

    # --- shortcut checks
    rms = idx[["rms_dbfs"]].values
    t_rms = DecisionTreeClassifier(
        max_depth=4, class_weight="balanced", random_state=0
    ).fit(rms[tr], y[tr])
    report("RMS only", y[va], t_rms.predict(rms[va]))

    rng = np.random.default_rng(0)
    shuf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        Xb[tr], rng.permutation(y[tr])
    )
    report("B shuffled", y[va], shuf.predict(Xb[va]))


if __name__ == "__main__":
    main()
