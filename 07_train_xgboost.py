"""
=============================================================================
SCRIPT 07 - MODELE XGBOOST (BASELINE)
=============================================================================
INPUT  : train.parquet / val.parquet / test.parquet
OUTPUT : model.pkl + metrics.json + figures

POURQUOI XGBOOST EN BASELINE ?
  - Rapide a entrainer (CPU, 10-30 min pour 60k tickets)
  - Excellent sur features tabulaires
  - Interpretable (SHAP, feature importance)
  - Permet de valider la QUALITE des features avant de passer a BERT

FEATURE FUSION :
  - TF-IDF sur texte_complet (10 000 features)  -> signaux textuels
  - Features numeriques (~70)                    -> signaux metier
  - Concatenation sparse pour economie memoire

METRIQUES CIBLES :
  - F1-weighted >= 0.85
  - F1-macro    >= 0.75
  - Recall SVT  >= 0.90 (critique : ne pas manquer les SVT)
  - Cohen Kappa >= 0.70
=============================================================================
"""

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, cohen_kappa_score,
    f1_score, precision_score, recall_score, accuracy_score
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost non installe. Installez avec : pip install xgboost")

import matplotlib.pyplot as plt


# =============================================================================
# COLONNES DE FEATURES NUMERIQUES
# =============================================================================

NUMERIC_FEATURES = [
    # Temporelles
    "duree_jours", "duree_jours_ouvres", "age_ticket_jours",
    "duree_moy_entre_com_h", "duree_max_silence_h", "duree_med_entre_com_h",
    "heure_premiere_action", "jour_semaine_creation", "has_activity_weekend",

    # Structurelles
    "nb_commentaires", "nb_com_interne", "nb_com_client", "nb_com_systeme",
    "nb_com_gpc", "nb_com_contact_sortant", "nb_com_bot", "nb_com_human",
    "ratio_bot_human",

    # Acteurs
    "nb_actions_agir", "nb_actions_goeland", "nb_actions_catop",
    "nb_actions_pritp1", "nb_actions_humain_oc", "nb_actions_client",
    "nb_auteurs_uniques", "nb_entites_uniques", "nb_changements_entite",

    # Evenements
    "nb_pms", "nb_roi", "nb_ros", "nb_exf", "nb_def", "nb_tso", "nb_jso",
    "nb_reiterations", "nb_clotures", "nb_reopen",
    "nb_sorties_oi", "nb_reponses_oi", "nb_sorties_tp", "nb_reponses_tp",
    "has_exf", "has_cloture", "has_reopen", "has_derco",

    # Delais OI
    "nb_sorties_oi_avec_relais_agir", "nb_sorties_oi_sans_reponse",
    "max_delai_oi_jo", "moy_delai_oi_jo",
    "jours_ouvres_depuis_derniere_sortie_oi",
    "flag_msurvey_oi_declenchable", "flag_msurvey_oi_7j", "flag_msurvey_oi_10j",

    # Delais TP
    "nb_sorties_tp_sans_reponse", "jours_depuis_derniere_sortie_tp",
    "nb_commentaires_pritp1", "jours_depuis_derniere_pritp1",
    "flag_msurvey_tp_declenchable",

    # Motifs KO (9 flags + 9 compteurs)
    "flag_ko_oi", "flag_ko_tp", "flag_ko_ipsite", "flag_ko_rdv_client",
    "flag_ko_pm_pbo", "flag_ko_fibre", "flag_ko_activation",
    "flag_ko_signal", "flag_ko_autre",
    "nb_mention_ko_oi", "nb_mention_ko_tp", "nb_mention_ko_ipsite",

    # Fournisseurs
    "nb_mention_fournisseur", "flag_fournisseur",

    # Etats
    "has_ticket_supporte", "has_ref_tiers", "flag_snosu8_actif",
    "flag_pritp1_actif", "flag_dpr_mentionnee",

    # Flags SVT
    "flag_svt_instance_longue", "flag_svt_multi_reiterant",
    "flag_svt_silence_prolonge", "flag_svt_beaucoup_handoffs",
    "flag_svt_escalade_sans_visibilite",
]


# =============================================================================
# PREPARATION DES FEATURES
# =============================================================================

def preparer_features(df_train, df_val, df_test, max_tfidf=10000):
    """
    Prepare X (features) et y (labels) pour les 3 splits.

    Retourne aussi le vectorizer TF-IDF et le scaler pour appliquer en prod.
    """
    print("\n[Preparation des features]")

    # Filtrer les features numeriques presentes
    num_cols = [c for c in NUMERIC_FEATURES if c in df_train.columns]
    print(f"  {len(num_cols)} features numeriques utilisees")

    # Remplir NaN par 0
    for df in [df_train, df_val, df_test]:
        for col in num_cols:
            df[col] = df[col].fillna(0).astype(float)
        df["texte_complet"] = df["texte_complet"].fillna("").astype(str)

    # --- TF-IDF sur texte ---
    print(f"  TF-IDF : max_features={max_tfidf}, ngram (1,2)")
    tfidf = TfidfVectorizer(
        max_features=max_tfidf,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train_text = tfidf.fit_transform(df_train["texte_complet"])
    X_val_text = tfidf.transform(df_val["texte_complet"])
    X_test_text = tfidf.transform(df_test["texte_complet"])
    print(f"    Dim TF-IDF : {X_train_text.shape[1]}")

    # --- Scaler pour features numeriques ---
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(df_train[num_cols].values)
    X_val_num = scaler.transform(df_val[num_cols].values)
    X_test_num = scaler.transform(df_test[num_cols].values)

    # --- Fusion sparse ---
    X_train = hstack([X_train_text, csr_matrix(X_train_num)]).tocsr()
    X_val = hstack([X_val_text, csr_matrix(X_val_num)]).tocsr()
    X_test = hstack([X_test_text, csr_matrix(X_test_num)]).tocsr()

    print(f"    Dim finale : {X_train.shape[1]}")

    # --- Labels ---
    le = LabelEncoder()
    y_train = le.fit_transform(df_train["label_classe"])
    y_val = le.transform(df_val["label_classe"])
    y_test = le.transform(df_test["label_classe"])

    print(f"  Classes : {list(le.classes_)}")

    return X_train, X_val, X_test, y_train, y_val, y_test, tfidf, scaler, le, num_cols


# =============================================================================
# ENTRAINEMENT DU MODELE
# =============================================================================

def entrainer_xgboost(X_train, y_train, X_val, y_val, n_classes):
    """
    Entraine un XGBoost avec early stopping sur validation.
    """
    print("\n[Entrainement XGBoost]")

    # Calcul des poids de classes (pour donnees desequilibrees)
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(n_classes),
        y=y_train
    )
    weights_train = np.array([class_weights[y] for y in y_train])

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=500,
        max_depth=7,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.7,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="mlogloss",
        early_stopping_rounds=30,
        tree_method="hist",
        n_jobs=-1,
    )

    model.fit(
        X_train, y_train,
        sample_weight=weights_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    return model


# =============================================================================
# EVALUATION
# =============================================================================

def evaluer(model, X_test, y_test, le, output_dir):
    """Evaluation complete sur le test set."""
    print("\n[Evaluation sur TEST]")

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # Classification report
    report_str = classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0)
    print(report_str)

    # Metriques cibles
    acc = accuracy_score(y_test, y_pred)
    f1_w = f1_score(y_test, y_pred, average="weighted")
    f1_m = f1_score(y_test, y_pred, average="macro")
    kappa = cohen_kappa_score(y_test, y_pred)

    # Recall specifique par classe
    recall_per_class = recall_score(y_test, y_pred, average=None, zero_division=0)
    precision_per_class = precision_score(y_test, y_pred, average=None, zero_division=0)

    print(f"\nACCURACY        : {acc:.4f}")
    print(f"F1 WEIGHTED     : {f1_w:.4f} (cible >= 0.85)")
    print(f"F1 MACRO        : {f1_m:.4f} (cible >= 0.75)")
    print(f"COHEN KAPPA     : {kappa:.4f} (cible >= 0.70)")

    for i, cls in enumerate(le.classes_):
        mark = " <-- SVT critique" if cls == "SVT" else ""
        print(f"  {cls:15s} Recall={recall_per_class[i]:.3f} Precision={precision_per_class[i]:.3f}{mark}")

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=45, ha="right")
    ax.set_yticklabels(le.classes_)
    ax.set_xlabel("Predit")
    ax.set_ylabel("Vrai")
    ax.set_title("Matrice de confusion - XGBoost")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close()

    metrics = {
        "accuracy": float(acc),
        "f1_weighted": float(f1_w),
        "f1_macro": float(f1_m),
        "cohen_kappa": float(kappa),
        "classes": list(le.classes_),
        "recall_per_class": recall_per_class.tolist(),
        "precision_per_class": precision_per_class.tolist(),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_str,
        "cibles": {
            "f1_weighted": ">= 0.85",
            "f1_macro": ">= 0.75",
            "recall_svt": ">= 0.90",
            "cohen_kappa": ">= 0.70",
        },
        "resultats_vs_cibles": {
            "f1_weighted_ok": f1_w >= 0.85,
            "f1_macro_ok": f1_m >= 0.75,
            "cohen_kappa_ok": kappa >= 0.70,
        }
    }

    return metrics


# =============================================================================
# FEATURE IMPORTANCE
# =============================================================================

def plot_feature_importance(model, tfidf, num_cols, output_dir, top_n=30):
    """Affiche les features les plus importantes."""
    all_features = list(tfidf.get_feature_names_out()) + num_cols
    importances = model.feature_importances_

    top_idx = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(range(len(top_idx)), importances[top_idx], color="steelblue")
    ax.set_yticks(range(len(top_idx)))
    ax.set_yticklabels([all_features[i][:50] for i in top_idx])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} features XGBoost")
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close()


# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================

def main(splits_dir, output_dir):
    if not XGBOOST_AVAILABLE:
        print("ERREUR : XGBoost non disponible")
        return

    print("=" * 70)
    print("ENTRAINEMENT XGBOOST")
    print("=" * 70)

    splits_dir = Path(splits_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Chargement
    df_train = pd.read_parquet(splits_dir / "train.parquet")
    df_val = pd.read_parquet(splits_dir / "val.parquet")
    df_test = pd.read_parquet(splits_dir / "test.parquet")

    print(f"\nTrain : {len(df_train):,} | Val : {len(df_val):,} | Test : {len(df_test):,}")

    # Preparer features
    (X_train, X_val, X_test, y_train, y_val, y_test,
     tfidf, scaler, le, num_cols) = preparer_features(df_train, df_val, df_test)

    # Entrainer
    model = entrainer_xgboost(X_train, y_train, X_val, y_val, len(le.classes_))

    # Evaluer
    metrics = evaluer(model, X_test, y_test, le, output_dir)

    # Feature importance
    print("\n[Feature importance]")
    plot_feature_importance(model, tfidf, num_cols, output_dir)

    # Sauvegarder
    print("\n[Sauvegarde]")
    with open(output_dir / "model_xgb.pkl", "wb") as f:
        pickle.dump({
            "model": model,
            "tfidf": tfidf,
            "scaler": scaler,
            "label_encoder": le,
            "num_cols": num_cols,
        }, f)

    with open(output_dir / "metrics_xgb.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"  Modele    : {output_dir / 'model_xgb.pkl'}")
    print(f"  Metriques : {output_dir / 'metrics_xgb.json'}")

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--output", default="models/xgb")
    args = parser.parse_args()

    main(args.splits, args.output)
