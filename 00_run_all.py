"""
=============================================================================
SCRIPT 00 - PIPELINE MASTER (RUN ALL)
=============================================================================
Lance l'integralite du pipeline d'entrainement :
  02 -> 03 -> 04 -> 05 -> 06 -> 07 (XGBoost)
  et optionnellement 08 (CamemBERT)

USAGE :
  python 00_run_all.py --input commentaires.xlsx --train-all
  python 00_run_all.py --input commentaires.xlsx --xgb-only
=============================================================================
"""

import argparse
import time
from pathlib import Path
import subprocess
import sys


def lancer_script(script, args_list, description):
    """Lance un script et affiche le resultat."""
    print("\n" + "#" * 70)
    print(f"# {description}")
    print(f"# Script: {script}")
    print("#" * 70)

    t0 = time.time()
    cmd = [sys.executable, script] + args_list
    result = subprocess.run(cmd, cwd=Path(__file__).parent)

    duree = time.time() - t0
    print(f"\n==> Duree : {duree/60:.1f} min")

    if result.returncode != 0:
        print(f"ERREUR : le script a echoue (code {result.returncode})")
        sys.exit(result.returncode)

    return duree


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True,
                        help="Fichier Excel commentaires brut")
    parser.add_argument("--xgb-only", action="store_true",
                        help="Entrainer XGBoost uniquement (pas CamemBERT)")
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip training, just data prep")
    args = parser.parse_args()

    print("=" * 70)
    print("PIPELINE COMPLET D'ENTRAINEMENT DU CLASSIFICATEUR")
    print("=" * 70)
    print(f"Input : {args.input}")

    durees = {}

    # Etape 02 : Preprocessing
    durees["02_preprocessing"] = lancer_script(
        "02_preprocessing.py",
        ["--input", args.input, "--output", "data/01_commentaires_clean.parquet"],
        "ETAPE 02 : Preprocessing RGPD + Normalisation"
    )

    # Etape 03 : Extraction evenements
    durees["03_events"] = lancer_script(
        "03_extraction_evenements.py",
        ["--input", "data/01_commentaires_clean.parquet",
         "--output", "data/02_events.parquet"],
        "ETAPE 03 : Extraction evenements metier"
    )

    # Etape 04 : Feature engineering
    durees["04_features"] = lancer_script(
        "04_aggregation.py",
        ["--comm", "data/01_commentaires_clean.parquet",
         "--events", "data/02_events.parquet",
         "--output", "data/03_tickets_features.parquet",
         "--mode", "final_state"],
        "ETAPE 04 : Feature engineering"
    )

    # Etape 05 : Labellisation
    durees["05_labellisation"] = lancer_script(
        "05_labellisation.py",
        ["--input", "data/03_tickets_features.parquet",
         "--output", "data/04_tickets_labeled.parquet"],
        "ETAPE 05 : Labellisation weak supervision"
    )

    # Etape 06 : Split
    durees["06_split"] = lancer_script(
        "06_split.py",
        ["--input", "data/04_tickets_labeled.parquet",
         "--output", "data/splits",
         "--confiance-min", "LOW"],
        "ETAPE 06 : Split train/val/test"
    )

    if args.skip_training:
        print("\n--skip-training : arret avant training")
        return

    # Etape 07 : XGBoost
    durees["07_xgboost"] = lancer_script(
        "07_train_xgboost.py",
        ["--splits", "data/splits", "--output", "models/xgb"],
        "ETAPE 07 : Entrainement XGBoost"
    )

    # Etape 08 : CamemBERT (optionnel)
    if not args.xgb_only:
        durees["08_camembert"] = lancer_script(
            "08_train_camembert.py",
            ["--splits", "data/splits", "--output", "models/camembert"],
            "ETAPE 08 : Fine-tuning CamemBERT"
        )

    # Resume final
    print("\n" + "=" * 70)
    print("PIPELINE TERMINE")
    print("=" * 70)
    total = sum(durees.values())
    print(f"Duree totale : {total/60:.1f} min\n")
    for etape, duree in durees.items():
        pct = duree / total * 100
        print(f"  {etape:20s} : {duree/60:>6.1f} min ({pct:>5.1f}%)")


if __name__ == "__main__":
    main()
