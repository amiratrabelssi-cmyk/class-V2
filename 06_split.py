"""
=============================================================================
SCRIPT 06 - SPLIT TRAIN / VAL / TEST
=============================================================================
INPUT  : tickets_labeled.parquet
OUTPUT : 3 fichiers train/val/test.parquet

STRATEGIE : Stratification DOUBLE (classe x confiance)
  - Chaque classe doit avoir la meme proportion dans les 3 ensembles
  - Chaque niveau de confiance aussi (sinon train = HIGH, test = LOW)

PROPORTIONS : 70% / 15% / 15%
  - Train : apprentissage du modele
  - Val   : optimisation hyperparametres
  - Test  : evaluation FINALE (ne jamais toucher pendant entrainement)

FILTRAGE QUALITE :
  Option pour entrainer SEULEMENT sur tickets HIGH confidence
  (plus propre mais moins de donnees).
=============================================================================
"""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def split_data(input_path, output_dir, confiance_min="LOW", seed=42):
    """
    Split stratifie 70/15/15.

    Args:
        confiance_min : "HIGH" (plus strict), "MEDIUM" ou "LOW" (tout garder)
    """
    print("=" * 70)
    print("SPLIT TRAIN / VAL / TEST")
    print("=" * 70)

    print(f"[1/3] Chargement {input_path}")
    df = pd.read_parquet(input_path)
    print(f"      {len(df):,} tickets")

    # Filtrage par confiance
    if confiance_min == "HIGH":
        df = df[df["confiance"] == "HIGH"].reset_index(drop=True)
    elif confiance_min == "MEDIUM":
        df = df[df["confiance"].isin(["HIGH", "MEDIUM"])].reset_index(drop=True)

    print(f"      Apres filtrage confiance>={confiance_min} : {len(df):,} tickets")

    # Creer clef de stratification = classe x confiance
    df["_strat"] = df["label_classe"].astype(str) + "_" + df["confiance"].astype(str)

    # Verifier qu'il y a assez d'exemples par strate
    strat_counts = df["_strat"].value_counts()
    rare_strates = strat_counts[strat_counts < 3].index.tolist()
    if rare_strates:
        print(f"      ATTENTION : strates rares regroupees : {rare_strates}")
        # Si tres peu d'exemples, basculer sur label_classe uniquement
        df.loc[df["_strat"].isin(rare_strates), "_strat"] = df.loc[
            df["_strat"].isin(rare_strates), "label_classe"
        ]

    # Verifier encore (apres regroupement)
    strat_counts = df["_strat"].value_counts()
    if strat_counts.min() < 3:
        print(f"      Stratification par classe uniquement (trop peu d'exemples)")
        df["_strat"] = df["label_classe"]

    # Derniere verification : si une classe a < 2 exemples, la dupliquer
    class_counts = df["_strat"].value_counts()
    if class_counts.min() < 2:
        print(f"      Classes rares : duplication pour permettre stratification")
        df_rares = df[df["_strat"].isin(class_counts[class_counts < 2].index)]
        df = pd.concat([df, df_rares], ignore_index=True)

    print("[2/3] Split stratifie 70/15/15...")

    # Fonction robuste qui essaie stratify puis fallback
    def safe_split(data, test_size, stratify_col, seed):
        try:
            return train_test_split(data, test_size=test_size,
                                     stratify=data[stratify_col], random_state=seed)
        except ValueError:
            # Trop peu d'exemples par classe -> split aleatoire
            return train_test_split(data, test_size=test_size, random_state=seed)

    # Premier split : train vs (val+test)
    df_train, df_temp = safe_split(df, 0.30, "_strat", seed)

    # Second split : val vs test
    df_val, df_test = safe_split(df_temp, 0.50, "_strat", seed)

    # Verifier les proportions
    print(f"\n      Train: {len(df_train):>6,} ({len(df_train)/len(df)*100:.1f}%)")
    print(f"      Val  : {len(df_val):>6,} ({len(df_val)/len(df)*100:.1f}%)")
    print(f"      Test : {len(df_test):>6,} ({len(df_test)/len(df)*100:.1f}%)")

    # Verifier la repartition des classes dans chaque split
    print(f"\n      Repartition des classes :")
    all_classes = sorted(df["label_classe"].unique())
    header = f"{'Classe':15s} {'Train':>10s} {'Val':>10s} {'Test':>10s}"
    print(f"        {header}")
    for cls in all_classes:
        t = (df_train["label_classe"] == cls).sum()
        v = (df_val["label_classe"] == cls).sum()
        te = (df_test["label_classe"] == cls).sum()
        print(f"        {cls:15s} {t:>10,} {v:>10,} {te:>10,}")

    # Nettoyer
    for d in [df_train, df_val, df_test]:
        d.drop(columns=["_strat"], inplace=True, errors="ignore")

    print(f"\n[3/3] Sauvegarde dans {output_dir}/...")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_train.reset_index(drop=True).to_parquet(output_dir / "train.parquet", compression="snappy")
    df_val.reset_index(drop=True).to_parquet(output_dir / "val.parquet", compression="snappy")
    df_test.reset_index(drop=True).to_parquet(output_dir / "test.parquet", compression="snappy")

    print(f"      train.parquet, val.parquet, test.parquet")

    print("=" * 70)
    return df_train, df_val, df_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="data/04_tickets_labeled.parquet")
    parser.add_argument("--output", "-o", default="data/splits")
    parser.add_argument("--confiance-min", default="LOW",
                        choices=["HIGH", "MEDIUM", "LOW"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_data(args.input, args.output, args.confiance_min, args.seed)
