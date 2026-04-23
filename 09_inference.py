"""
=============================================================================
SCRIPT 09 - INFERENCE EN PRODUCTION
=============================================================================
Script pour classifier de nouveaux tickets (stock quotidien).

USAGE :
  python 09_inference.py --input nouveaux_tickets.xlsx \
                          --model models/xgb/model_xgb.pkl \
                          --output predictions.xlsx

INPUT  : fichier commentaires.xlsx (scraping du matin)
OUTPUT : fichier Excel avec 1 ligne par ticket + classe predite

FONCTIONNE EN 2 ETAPES :
  1. Meme preprocessing que l'entrainement (02 -> 04)
  2. Appel du modele pour predire la classe
=============================================================================
"""

import argparse
import pickle
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import sys

# Import des modules du pipeline
sys.path.insert(0, str(Path(__file__).parent))

import importlib.util


def import_module(filepath, module_name):
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def classifier_tickets(input_excel, model_path, output_path, modele_type="xgb"):
    """
    Pipeline complet d'inference :
      1. Preprocessing
      2. Extraction evenements
      3. Feature engineering
      4. Prediction
    """
    print("=" * 70)
    print("INFERENCE EN PRODUCTION")
    print("=" * 70)

    # Charger le modele
    print(f"[1/5] Chargement modele : {model_path}")
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    tfidf = bundle["tfidf"]
    scaler = bundle["scaler"]
    le = bundle["label_encoder"]
    num_cols = bundle["num_cols"]

    # Importer les modules du pipeline
    base = Path(__file__).parent
    mod_prep = import_module(base / "02_preprocessing.py", "preprocessing")
    mod_evt = import_module(base / "03_extraction_evenements.py", "events")
    mod_agg = import_module(base / "04_aggregation.py", "agg")

    # Preprocessing
    print("[2/5] Preprocessing...")
    temp_dir = Path("temp_inference")
    temp_dir.mkdir(exist_ok=True)

    comm_parquet = temp_dir / "comm.parquet"
    events_parquet = temp_dir / "events.parquet"
    features_parquet = temp_dir / "features.parquet"

    mod_prep.preprocesser(input_excel, comm_parquet)

    # Extraction evenements
    print("[3/5] Extraction evenements...")
    mod_evt.extraire_tous_evenements(comm_parquet, events_parquet)

    # Features
    print("[4/5] Calcul features...")
    df_features = mod_agg.aggreger(
        comm_parquet, events_parquet,
        features_parquet, mode="final_state"
    )

    # Prediction
    print("[5/5] Prediction...")

    # Preparer X
    from scipy.sparse import hstack, csr_matrix
    df_features["texte_complet"] = df_features["texte_complet"].fillna("").astype(str)
    for c in num_cols:
        if c not in df_features.columns:
            df_features[c] = 0
        df_features[c] = df_features[c].fillna(0).astype(float)

    X_text = tfidf.transform(df_features["texte_complet"])
    X_num = scaler.transform(df_features[num_cols].values)
    X = hstack([X_text, csr_matrix(X_num)]).tocsr()

    # Predictions
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    classes_predites = le.inverse_transform(y_pred)

    # Confiance = max probability
    confiances_ml = y_proba.max(axis=1)

    # Assembler le resultat
    df_result = pd.DataFrame({
        "ticket_id": df_features["ticket_id"],
        "classe_predite": classes_predites,
        "confiance_ml": confiances_ml,
        "nb_commentaires": df_features["nb_commentaires"],
        "duree_jours": df_features["duree_jours"],
        "age_ticket_jours": df_features["age_ticket_jours"],
        "date_prediction": datetime.now().isoformat(),
    })

    # Ajouter toutes les probabilites par classe
    for i, cls in enumerate(le.classes_):
        df_result[f"proba_{cls}"] = y_proba[:, i]

    # Trier par classe pour faciliter lecture
    df_result = df_result.sort_values(["classe_predite", "confiance_ml"],
                                      ascending=[True, False])

    # Sauvegarde
    output_path = Path(output_path)
    if output_path.suffix == ".xlsx":
        with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
            df_result.to_excel(writer, index=False, sheet_name="Predictions")

            # Stats par classe
            stats = df_result["classe_predite"].value_counts().reset_index()
            stats.columns = ["Classe", "Nombre"]
            stats.to_excel(writer, index=False, sheet_name="Resume")
    else:
        df_result.to_parquet(output_path, compression="snappy")

    print("\n" + "=" * 70)
    print("RESULTATS")
    print("=" * 70)
    print(f"\nTickets classifies : {len(df_result):,}")
    print(f"\nRepartition :")
    for cls, count in df_result["classe_predite"].value_counts().items():
        pct = count / len(df_result) * 100
        print(f"  {cls:15s} : {count:>6,} ({pct:>5.1f}%)")

    print(f"\nConfiance moyenne : {confiances_ml.mean():.3f}")
    print(f"Tickets LOW conf  : {(confiances_ml < 0.6).sum()} (a valider humainement)")

    print(f"\nSauvegarde : {output_path}")
    print("=" * 70)

    return df_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True,
                        help="Fichier Excel commentaires (scraping du jour)")
    parser.add_argument("--model", "-m", default="models/xgb/model_xgb.pkl")
    parser.add_argument("--output", "-o", default="predictions.xlsx")
    args = parser.parse_args()

    classifier_tickets(args.input, args.model, args.output)
