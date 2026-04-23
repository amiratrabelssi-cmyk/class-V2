"""
=============================================================================
SCRIPT DE VERIFICATION MANUELLE APPROFONDIE
=============================================================================
Exporte plusieurs fichiers Excel pour valider manuellement le modele.

Strategie de verification :
  1. Echantillon stratifie equilibre (20 tickets par classe)
  2. Focus sur les cas LOW confidence (les plus susceptibles d'erreur)
  3. Desaccords entre regles et ML (cas critiques)
  4. Tickets frontieres (proba ~50% entre 2 classes)

Utilisation :
  python verification_manuelle.py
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
    print("VERIFICATION MANUELLE APPROFONDIE DU MODELE")
    print("=" * 70)

    # ========================================
    # 1. Charger tout
    # ========================================
    print(f"\n[1/6] Chargement du modele : {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    tfidf = bundle["tfidf"]
    scaler = bundle["scaler"]
    le = bundle["label_encoder"]
    num_cols = bundle["num_cols"]

    print(f"[2/6] Chargement des donnees...")
    df = pd.read_parquet(DATA_DIR / "04_tickets_labeled.parquet")
    print(f"      {len(df):,} tickets charges")

    # ========================================
    # 2. Appliquer le modele pour avoir toutes les infos
    # ========================================
    print(f"[3/6] Predictions du modele...")
    df["texte_complet"] = df["texte_complet"].fillna("").astype(str)
    for c in num_cols:
        if c not in df.columns:
            df[c] = 0
        df[c] = df[c].fillna(0).astype(float)

    X_text = tfidf.transform(df["texte_complet"])
    X_num = scaler.transform(df[num_cols].values)
    X = hstack([X_text, csr_matrix(X_num)]).tocsr()

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    df["classe_predite_ml"] = le.inverse_transform(y_pred)
    df["confiance_ml"] = y_proba.max(axis=1)
    df["accord_regles_vs_ml"] = (df["label_classe"] == df["classe_predite_ml"])

    for i, cls in enumerate(le.classes_):
        df[f"proba_{cls}"] = y_proba[:, i]

    # Calculer la "marge" (ecart entre top 1 et top 2)
    sorted_probas = np.sort(y_proba, axis=1)
    df["marge"] = sorted_probas[:, -1] - sorted_probas[:, -2]

    # ========================================
    # 3. Selectionner les colonnes a exporter
    # ========================================
    cols = [
        # Identifiant
        "ticket_id",
        # Labels et predictions
        "label_classe",
        "label_classe_detail",
        "classe_predite_ml",
        "confiance",
        "confiance_ml",
        "marge",
        "accord_regles_vs_ml",
        # Raison label
        "raison",
        # Probabilites
        "proba_CONSULTANT",
        "proba_M_SURVEY",
        "proba_RF",
        "proba_SVT",
        # Features metier les plus importantes (pour diagnostiquer)
        "age_ticket_jours",
        "nb_commentaires",
        "nb_sorties_oi",
        "nb_reponses_oi",
        "jours_ouvres_depuis_derniere_sortie_oi",
        "nb_pms",
        "nb_roi",
        "nb_reiterations",
        "nb_changements_entite",
        "flag_msurvey_oi_declenchable",
        "flag_msurvey_agir_declenchable",
        "flag_svt_instance_longue",
        "flag_svt_multi_reiterant",
        "flag_fournisseur",
        "has_derco",
        "flag_route_sfr",
        "flag_snosu8_actif",
        # Texte pour valider
        "texte_debut",
        "texte_fin",
    ]
    cols_present = [c for c in cols if c in df.columns]

    # ========================================
    # 4. EXPORT 1 : Echantillon stratifie equilibre
    # ========================================
    print(f"\n[4/6] Creation des echantillons de validation...")

    print(f"\n  >> Export 1 : Echantillon stratifie equilibre (20 par classe)")
    samples = []
    for classe in df["label_classe"].unique():
        subset = df[df["label_classe"] == classe]
        n = min(20, len(subset))
        samples.append(subset.sample(n=n, random_state=42))
    sample_stratifie = pd.concat(samples, ignore_index=True)
    sample_stratifie["mon_avis"] = ""
    sample_stratifie["mon_commentaire"] = ""

    path_1 = OUTPUT_DIR / "01_echantillon_stratifie.xlsx"
    export_cols = cols_present + ["mon_avis", "mon_commentaire"]
    sample_stratifie[export_cols].to_excel(path_1, index=False)
    print(f"     {path_1} ({len(sample_stratifie)} tickets)")

    # ========================================
    # 5. EXPORT 2 : Tickets LOW confidence (les plus suspects)
    # ========================================
    print(f"\n  >> Export 2 : Tickets LOW confidence (priorite de validation)")
    low_conf = df[df["confiance"] == "LOW"].copy()
    # Prendre les 100 plus incertains
    low_conf = low_conf.nsmallest(100, "confiance_ml")
    low_conf["mon_avis"] = ""
    low_conf["mon_commentaire"] = ""

    path_2 = OUTPUT_DIR / "02_tickets_low_confidence.xlsx"
    low_conf[export_cols].to_excel(path_2, index=False)
    print(f"     {path_2} ({len(low_conf)} tickets)")

    # ========================================
    # 6. EXPORT 3 : Desaccords entre regles et ML
    # ========================================
    print(f"\n  >> Export 3 : Desaccords regles vs ML (cas critiques)")
    desaccords = df[~df["accord_regles_vs_ml"]].copy()
    desaccords["mon_avis"] = ""
    desaccords["mon_commentaire_qui_a_raison"] = ""

    path_3 = OUTPUT_DIR / "03_desaccords_regles_vs_ml.xlsx"
    if len(desaccords) > 0:
        export_cols_3 = cols_present + ["mon_avis", "mon_commentaire_qui_a_raison"]
        desaccords[export_cols_3].to_excel(path_3, index=False)
        print(f"     {path_3} ({len(desaccords)} tickets)")
    else:
        print(f"     Aucun desaccord : regles et ML sont toujours alignes")

    # ========================================
    # 7. EXPORT 4 : Tickets frontieres (marge < 0.20)
    # ========================================
    print(f"\n  >> Export 4 : Tickets frontieres (marge < 0.20)")
    frontiers = df[df["marge"] < 0.20].copy()
    # Prendre jusqu'a 50 tickets
    frontiers = frontiers.sample(n=min(50, len(frontiers)), random_state=42)
    frontiers["mon_avis"] = ""
    frontiers["mon_commentaire"] = ""

    path_4 = OUTPUT_DIR / "04_tickets_frontieres.xlsx"
    frontiers[export_cols].to_excel(path_4, index=False)
    print(f"     {path_4} ({len(frontiers)} tickets)")

    # ========================================
    # 8. EXPORT 5 : HIGH confidence - echantillon de controle
    # ========================================
    print(f"\n  >> Export 5 : HIGH confidence (controle qualite)")
    high_conf = df[df["confiance"] == "HIGH"].copy()
    # 5 par classe
    high_samples = []
    for classe in df["label_classe"].unique():
        subset = high_conf[high_conf["label_classe"] == classe]
        n = min(5, len(subset))
        if n > 0:
            high_samples.append(subset.sample(n=n, random_state=42))
    high_sample = pd.concat(high_samples, ignore_index=True)
    high_sample["mon_avis"] = ""
    high_sample["mon_commentaire"] = ""

    path_5 = OUTPUT_DIR / "05_high_confidence_controle.xlsx"
    high_sample[export_cols].to_excel(path_5, index=False)
    print(f"     {path_5} ({len(high_sample)} tickets)")

    # ========================================
    # STATISTIQUES GLOBALES
    # ========================================
    print("\n" + "=" * 70)
    print("[5/6] STATISTIQUES GLOBALES")
    print("=" * 70)
    print(f"  Total tickets       : {len(df):,}")
    print(f"  Accord regles vs ML : {df['accord_regles_vs_ml'].sum():,} / {len(df):,} "
          f"({df['accord_regles_vs_ml'].mean()*100:.1f}%)")
    print(f"  Desaccords          : {(~df['accord_regles_vs_ml']).sum():,}")
    print(f"  Confiance ML moyenne: {df['confiance_ml'].mean():.3f}")
    print(f"  Marge moyenne       : {df['marge'].mean():.3f}")

    print(f"\n  Par classe :")
    for cls in sorted(df["label_classe"].unique()):
        subset = df[df["label_classe"] == cls]
        accord = subset["accord_regles_vs_ml"].mean() * 100
        conf = subset["confiance_ml"].mean()
        print(f"    {cls:15s} : {len(subset):>5,} tickets | accord={accord:>5.1f}% | conf_ml={conf:.3f}")

    # ========================================
    # GUIDE D'UTILISATION
    # ========================================
    print("\n" + "=" * 70)
    print("[6/6] COMMENT VALIDER LES RESULTATS")
    print("=" * 70)
    print(f"""
  Votre dossier 'verification/' contient 5 fichiers Excel :

  ORDRE DE PRIORITE pour la validation :

  1er : 02_tickets_low_confidence.xlsx (PRIORITAIRE)
     >> Les 100 tickets ou le modele doute le plus
     >> Objectif : voir si les predictions sont correctes malgre le doute
     >> Temps : 1-2h

  2eme : 03_desaccords_regles_vs_ml.xlsx
     >> Cas ou regles et ML ne sont pas d'accord
     >> Objectif : identifier qui a raison (modele ou regle)
     >> Temps : 30 min-1h

  3eme : 01_echantillon_stratifie.xlsx
     >> 80 tickets equilibres (20 par classe)
     >> Objectif : valider la qualite globale
     >> Temps : 1-2h

  4eme : 05_high_confidence_controle.xlsx
     >> Echantillon de controle (cas faciles)
     >> Objectif : verifier que les cas 'evidents' sont bien classifies
     >> Temps : 30 min

  5eme : 04_tickets_frontieres.xlsx
     >> Tickets entre 2 classes (50/50)
     >> Objectif : voir les cas limites
     >> Temps : optionnel

  POUR CHAQUE TICKET, remplissez :
    - mon_avis : M_SURVEY / SVT / RF / CONSULTANT
    - mon_commentaire : pourquoi

  A LA FIN, calculez votre taux d'accord :
    - Nb tickets ou mon_avis == classe_predite_ml / Total valides
""")


if __name__ == "__main__":
    main()
