import pandas as pd


def main():
    df = pd.read_csv("data/urbansound/UrbanSound8K.csv")

    collisions = df.groupby("fsID").agg(
        classes=("class", "nunique"),
        class_names=("class", lambda x: sorted(x.unique())),
        folds=("fold", lambda x: sorted(x.unique())),
    )

    collisions = collisions[collisions.classes > 1]

    print(f"IDs appearing in multiple classes: {len(collisions)}")
    print(collisions.to_string())


if __name__ == "__main__":
    main()
