"""
=============================================================================
SCRIPT DE VERIFICATION MANUELLE
=============================================================================
Ce script aide a verifier les predictions du modele.

Il :
  1. Charge le modele entraine
  2. Applique les predictions sur le test set
  3. Exporte un Excel avec les erreurs pour analyse humaine
  4. Exporte aussi les tickets LOW confidence

USAGE :
  python verifier_erreurs.py
=============================================================================
"""

import pickle
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix


# Chemins (adaptez si besoin)
DATA_DIR = Path("data")
MODEL_PATH = Path("models/xgb/model_xgb.pkl")
OUTPUT_DIR = Path("verification")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    print("=" * 70)
    print("VERIFICATION DES PREDICTIONS DU MODELE")
    print("=" * 70)

    # Charger le modele
    print(f"\n[1/4] Chargement du modele : {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    tfidf = bundle["tfidf"]
    scaler = bundle["scaler"]
    le = bundle["label_encoder"]
    num_cols = bundle["num_cols"]

    # Charger les donnees labellisees completes
    print(f"[2/4] Chargement des donnees...")
    df = pd.read_parquet(DATA_DIR / "04_labeled.parquet")
    print(f"      {len(df):,} tickets charges")

    # Preparer les features
    df["texte_complet"] = df["texte_complet"].fillna("").astype(str)
    for c in num_cols:
        if c not in df.columns:
            df[c] = 0
        df[c] = df[c].fillna(0).astype(float)

    X_text = tfidf.transform(df["texte_complet"])
    X_num = scaler.transform(df[num_cols].values)
    X = hstack([X_text, csr_matrix(X_num)]).tocsr()

    # Predictions
    print(f"[3/4] Predictions...")
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    classes_predites = le.inverse_transform(y_pred)
    confiances_ml = y_proba.max(axis=1)

    # Ajouter au dataframe
    df["classe_predite_ml"] = classes_predites
    df["confiance_ml"] = confiances_ml
    df["accord_label_vs_ml"] = (df["label_classe"] == df["classe_predite_ml"])

    for i, cls in enumerate(le.classes_):
        df[f"proba_{cls}"] = y_proba[:, i]

    # Export 1 : TOUS les tickets avec predictions
    print(f"[4/4] Exports...")
    cols_export = [
        "ticket_id",
        "label_classe",         # Label weak supervision
        "label_classe_detail",
        "classe_predite_ml",    # Prediction XGBoost
        "confiance",            # Confiance weak supervision
        "confiance_ml",         # Confiance XGBoost (proba max)
        "accord_label_vs_ml",
        "raison",
        "proba_CONSULTANT", "proba_M_SURVEY", "proba_RF", "proba_SVT",
        "nb_commentaires",
        "age_ticket_jours",
        "nb_sorties_oi",
        "nb_reponses_oi",
        "jours_ouvres_depuis_derniere_sortie_oi",
        "flag_msurvey_oi_declenchable",
        "flag_svt_instance_longue",
        "flag_svt_multi_reiterant",
        "flag_fournisseur",
        "has_derco",
        "texte_debut",
        "texte_fin",
    ]
    cols_present = [c for c in cols_export if c in df.columns]

    # Export complet
    path_all = OUTPUT_DIR / "01_toutes_predictions.xlsx"
    df[cols_present].to_excel(path_all, index=False, sheet_name="Predictions")
    print(f"      {path_all}")

    # Export 2 : DESACCORDS (erreurs ou incoherences)
    desaccords = df[~df["accord_label_vs_ml"]].copy()
    path_erreurs = OUTPUT_DIR / "02_desaccords_regles_vs_ml.xlsx"
    if len(desaccords) > 0:
        desaccords[cols_present].to_excel(path_erreurs, index=False)
        print(f"      {path_erreurs} ({len(desaccords)} desaccords)")
    else:
        print(f"      Aucun desaccord !")

    # Export 3 : Tickets LOW confidence (a valider en priorite)
    low_conf = df[df["confiance"] == "LOW"].copy()
    path_low = OUTPUT_DIR / "03_tickets_low_confidence.xlsx"
    low_conf[cols_present].to_excel(path_low, index=False)
    print(f"      {path_low} ({len(low_conf)} tickets)")

    # Export 4 : Tickets HIGH confidence
    high_conf = df[df["confiance"] == "HIGH"].copy()
    path_high = OUTPUT_DIR / "04_tickets_high_confidence.xlsx"
    high_conf[cols_present].to_excel(path_high, index=False)
    print(f"      {path_high} ({len(high_conf)} tickets)")

    # Export 5 : Echantillon stratifie pour validation humaine
    sample_dfs = []
    for cls in df["label_classe"].unique():
        subset = df[df["label_classe"] == cls]
        n_sample = min(15, len(subset))  # max 15 par classe
        sample_dfs.append(subset.sample(n_sample, random_state=42))

    sample_df = pd.concat(sample_dfs, ignore_index=True)
    sample_df["mon_avis"] = ""  # colonnes vides a remplir
    sample_df["commentaire_validation"] = ""
    path_sample = OUTPUT_DIR / "05_echantillon_validation.xlsx"
    sample_df[cols_present + ["mon_avis", "commentaire_validation"]].to_excel(
        path_sample, index=False
    )
    print(f"      {path_sample} ({len(sample_df)} tickets stratifies)")

    # Stats
    print("\n" + "=" * 70)
    print("STATISTIQUES")
    print("=" * 70)
    print(f"  Accord label vs ML : {df['accord_label_vs_ml'].sum()} / {len(df)} "
          f"({df['accord_label_vs_ml'].mean()*100:.1f}%)")
    print(f"  Confiance moyenne  : {df['confiance_ml'].mean():.3f}")

    print(f"\n  Repartition par classe :")
    for cls in df["label_classe"].unique():
        subset = df[df["label_classe"] == cls]
        accord = subset["accord_label_vs_ml"].mean() * 100
        print(f"    {cls:15s} : {len(subset):>4} tickets, accord={accord:>5.1f}%")

    print("\n" + "=" * 70)
    print("PROCHAINES ETAPES")
    print("=" * 70)
    print(f"  1. Ouvrez : {path_sample}")
    print(f"     Lisez chaque ligne et remplissez la colonne 'mon_avis'")
    print(f"     (M_SURVEY / SVT / RF / CONSULTANT / AUTRE)")
    print(f"")
    print(f"  2. Ouvrez : {path_erreurs}")
    print(f"     Ce fichier montre ou le modele ML n'est pas d'accord")
    print(f"     avec les regles metier. Analyser ces cas est critique.")
    print(f"")
    print(f"  3. Ouvrez : {path_low}")
    print(f"     Ces tickets ont une confiance faible.")
    print(f"     Ils sont a valider en priorite avec votre tuteur TSO.")


if __name__ == "__main__":
    main()
