"""
Analyse exploratoire des données (Partie 1).
Charge le dataset brut, vérifie les valeurs manquantes, étudie la distribution
des classes et produit des visualisations.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

RAW_PATH = "data/raw/tweets_suspect.csv"
FIG_DIR = "reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)

def main():
    df = pd.read_csv(RAW_PATH)

    summary = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicated_rows": int(df.duplicated().sum()),
        "class_distribution": df["label"].value_counts().to_dict(),
        "class_distribution_pct": (df["label"].value_counts(normalize=True) * 100).round(2).to_dict(),
        "message_length_stats": df["message"].str.len().describe().round(2).to_dict(),
    }

    with open("reports/eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 1. Distribution des classes
    plt.figure(figsize=(5, 4))
    sns.countplot(x="label", hue="label", data=df, palette="Set2", legend=False)
    plt.title("Distribution des classes (0 = suspect, 1 = non suspect)")
    plt.xlabel("Label")
    plt.ylabel("Nombre de tweets")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/class_distribution.png", dpi=120)
    plt.close()

    # 2. Distribution de la longueur des messages
    plt.figure(figsize=(6, 4))
    df["msg_len"] = df["message"].str.len()
    sns.histplot(data=df, x="msg_len", hue="label", bins=40, kde=True, palette="Set2")
    plt.title("Distribution de la longueur des tweets par classe")
    plt.xlabel("Longueur du message (caractères)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/message_length_distribution.png", dpi=120)
    plt.close()

    # 3. Nombre de mots par tweet
    plt.figure(figsize=(6, 4))
    df["n_words"] = df["message"].str.split().apply(len)
    sns.boxplot(x="label", y="n_words", hue="label", data=df, palette="Set2", legend=False)
    plt.title("Nombre de mots par tweet selon la classe")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/word_count_boxplot.png", dpi=120)
    plt.close()

    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
