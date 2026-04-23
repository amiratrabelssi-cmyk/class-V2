"""
=============================================================================
SCRIPT 05 - LABELLISATION PAR WEAK SUPERVISION (VERSION CORRIGEE)
=============================================================================
CORRECTION PRINCIPALE : score_msurvey_oi

ANCIENNE LOGIQUE (incorrecte) :
  - Regardait juste si nb_sorties_oi_sans_reponse > 0 et delai >= 5j
  - Declenchait MSV si DPR presente, meme si elle n'est pas depassee
  - Ne respectait pas la regle "1 seul MSV par ticket"

NOUVELLE LOGIQUE (corrigee) :
  - Utilise flag_msurvey_oi_declenchable calcule dans 04_aggregation.py
    qui encode la regle complete :
      1. Derniere SORTIE_OI identifiee
      2. Recherche de commentaire significatif dans les 7j suivants
      3. DPR non depassee => BLOQUE le MSV
      4. DPR depassee     => ne bloque PAS le MSV
      5. MSV deja lance   => BLOQUE (1 seul MSV par ticket)

  Le score_msurvey_oi n'a plus qu'a lire ce flag + ajouter des bonus
  pour les cas les plus clairs.
=============================================================================
"""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np

import importlib.util
spec = importlib.util.spec_from_file_location(
    "tso_constants",
    Path(__file__).parent / "01_tso_constants.py"
)
tso = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tso)


# =============================================================================
# FONCTIONS DE SCORING PAR CLASSE
# =============================================================================

def score_exclusion(row):
    """
    Retourne (bool exclu, raison) si ticket doit aller a CONSULTANT.
    Exclusions : Route occupee SFR/XP, OWF CEGP, DERCO, EXF en cours.
    """
    raisons = []
    if row.get("flag_excl_route_occupee_sfr_xp", 0):
        raisons.append("ROUTE_SFR_XP")
    if row.get("flag_excl_owf_cegp", 0):
        raisons.append("OWF_CEGP")
    if row.get("flag_excl_derco_actif", 0) or row.get("has_derco", 0):
        raisons.append("DERCO")
    if row.get("flag_excl_exf_en_cours", 0):
        raisons.append("EXF_EN_COURS")
    return (len(raisons) > 0, "|".join(raisons))


def score_svt(row):
    """
    Score SVT selon criteres officiels TSO-CEC.

    CORRECTION : suppression du double-compte age > 90j.
    Le bonus final ne s'applique que si AUCUN flag principal n'est leve.
    """
    score = 0.0

    if row.get("flag_svt_instance_longue", 0):
        score += 3.0
    if row.get("flag_svt_multi_reiterant", 0):
        score += 3.0
    if row.get("flag_svt_silence_prolonge", 0):
        score += 2.0
    if row.get("flag_svt_beaucoup_handoffs", 0):
        score += 2.0
    if row.get("flag_svt_escalade_sans_visibilite", 0):
        score += 2.0

    # Bonus uniquement si AUCUN critere principal n'est atteint
    # (cas limite : ticket long mais pas encore flagge)
    if score == 0:
        age = row.get("age_ticket_jours", 0)
        nb_com = row.get("nb_commentaires", 0)
        if age > 90 and nb_com > 50:
            score += 1.5
        elif age > 60 and nb_com > 30:
            score += 0.5

    return score


def score_msurvey_oi(row):
    """
    Score M_SURVEY_OI — VERSION CORRIGEE.

    La logique de declenchement est maintenant dans 04_aggregation.py
    (fonction calculer_flag_msv_oi). Ce scoring ne fait que lire
    le flag et ajouter des bonus de confiance.

    REGLE :
      flag_msurvey_oi_declenchable == 1
        => 7 jours passes depuis derniere SORTIE_OI
        => aucun commentaire significatif dans ces 7j
        => pas de DPR valide (non depassee) dans ces 7j
        => pas de MSV deja lance sur ce ticket

    SCORE :
      flag = 1                            => score de base 3.0
      + bonus selon duree de stagnation  => jusqu'a +2.0
      + bonus KO_OI explicite            => +1.0
      + bonus ref tiers presente         => +0.5
    """
    # Si le flag calculatoire dit NON => score = 0
    # (inclut les cas DPR non depassee, MSV deja lance, etc.)
    if not row.get("flag_msurvey_oi_declenchable", 0):
        return 0.0

    score = 3.0  # flag confirme = base forte

    # Bonus selon le nombre de jours de stagnation depuis la sortie OI
    jours_stagnation = row.get("msv_oi_jours_depuis_sortie", 0)
    if jours_stagnation >= 14:
        score += 2.0
    elif jours_stagnation >= 10:
        score += 1.5
    elif jours_stagnation >= 7:
        score += 1.0

    # Bonus si plusieurs sorties OI sans reponse (stagnation persistante)
    if row.get("nb_sorties_oi_sans_reponse", 0) >= 2:
        score += 0.5
    if row.get("nb_sorties_oi_sans_reponse", 0) >= 3:
        score += 0.5

    # Bonus motif KO_OI explicite dans les commentaires
    if row.get("flag_ko_oi", 0):
        score += 1.0

    # Bonus ref tiers presente (OI officiellement activee)
    if row.get("has_ref_tiers", 0):
        score += 0.5

    return score


def score_msurvey_agir(row):
    """
    Score M_SURVEY_AGIR (echec bot AGIR).
    SNOSU8 actif mais pas d'action recente.
    """
    score = 0.0

    if row.get("flag_snosu8_actif", 0) and not row.get("has_ref_tiers", 0):
        if row.get("duree_max_silence_h", 0) > 72:
            score += 3.0

    if row.get("nb_tso", 0) > 0 and row.get("nb_sorties_oi", 0) == 0:
        if row.get("age_ticket_jours", 0) > 2:
            score += 2.0

    if row.get("nb_reponses_oi", 0) > row.get("nb_roi", 0):
        score += 1.5

    return score


def score_msurvey_tp(row):
    """
    Score M_SURVEY_TP (Teleperformance).
    PRITP1 actif > 3j ET aucune action > 3j.
    """
    score = 0.0

    if row.get("flag_msurvey_tp_declenchable", 0):
        score += 3.0
    if row.get("flag_pritp1_actif", 0):
        if row.get("jours_depuis_derniere_pritp1", 0) >= 3:
            score += 2.0
    if row.get("flag_ko_tp", 0):
        score += 1.5
    if row.get("flag_ko_ipsite", 0):
        score += 2.0

    return score


def score_msurvey_cabl(row):
    """
    Score M_SURVEY_CABL (CA activee depuis > 7j).
    """
    score = 0.0
    texte = str(row.get("texte_complet", "")).lower()
    if ("ca activee" in texte or "ca bl" in texte):
        if row.get("age_ticket_jours", 0) > 7:
            score += 2.5
    return score


def score_rf(row):
    """
    Score Relance Fournisseur.
    Mention fournisseur + delai depasse.
    """
    if row.get("flag_excl_route_occupee_sfr_xp", 0):
        return 0.0

    score = 0.0
    if row.get("flag_fournisseur", 0):
        score += 2.0
    if row.get("nb_mention_fournisseur", 0) >= 2:
        score += 1.0
    if row.get("nb_com_gpc", 0) >= 3 and row.get("age_ticket_jours", 0) > 5:
        score += 1.5

    return score


def score_consultant(row):
    """Score baseline CONSULTANT (fallback)."""
    return 1.0


# =============================================================================
# LABELLISATION PRINCIPALE
# =============================================================================

def labelliser_ticket(row):
    """
    Retourne un dict avec : label_classe, scores, confiance.

    Priorite : EXCLUSIONS > SVT > M_SURVEY > RF > CONSULTANT
    """
    # ETAPE 1 : Exclusions (priorite absolue)
    est_exclu, raison_excl = score_exclusion(row)
    if est_exclu:
        return {
            "label_classe":        "CONSULTANT",
            "label_classe_detail": f"EXCLUSION_{raison_excl}",
            "score_top1":          5.0,
            "score_top2":          0.0,
            "confiance":           "HIGH",
            "raison":              f"Exclusion automatique : {raison_excl}",
            "score_m_survey_oi":   0.0,
            "score_m_survey_agir": 0.0,
            "score_m_survey_tp":   0.0,
            "score_m_survey_cabl": 0.0,
            "score_svt":           0.0,
            "score_rf":            0.0,
            "score_consultant":    5.0,
        }

    # ETAPE 2 : Scoring toutes classes
    scores = {
        "M_SURVEY_OI":   score_msurvey_oi(row),
        "M_SURVEY_AGIR": score_msurvey_agir(row),
        "M_SURVEY_TP":   score_msurvey_tp(row),
        "M_SURVEY_CABL": score_msurvey_cabl(row),
        "SVT":           score_svt(row),
        "RF":            score_rf(row),
        "CONSULTANT":    score_consultant(row),
    }

    # ETAPE 3 : Top 1 et Top 2
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top1_class, top1_score = sorted_scores[0]
    top2_class, top2_score = sorted_scores[1]
    gap = top1_score - top2_score

    # ETAPE 4 : Confiance
    s = tso.SEUILS_CONFIANCE
    if top1_score >= s["HIGH"]["score_min"] and gap >= s["HIGH"]["gap_min"]:
        confiance = "HIGH"
    elif top1_score >= s["MEDIUM"]["score_min"] and gap >= s["MEDIUM"]["gap_min"]:
        confiance = "MEDIUM"
    elif top1_score >= s["LOW"]["score_min"]:
        confiance = "LOW"
    else:
        # Score insuffisant pour toutes les classes => CONSULTANT LOW
        # (ne pas forcer CONSULTANT si une autre classe a un vrai signal)
        if top1_score >= 0.5:
            confiance = "LOW"
            # Garder la classe top1 telle quelle
        else:
            top1_class = "CONSULTANT"
            confiance  = "LOW"

    # ETAPE 5 : Classe principale
    label_principal = tso.CLASSES_MERGED.get(top1_class, top1_class)

    # Construction de la raison detaillee
    bloque_par = row.get("msv_oi_bloque_par", "")
    dpr_text   = row.get("msv_oi_derniere_dpr_text", "")
    raison_detail = f"Top1={top1_class} ({top1_score:.1f}) vs Top2={top2_class} ({top2_score:.1f})"
    if bloque_par and top1_class != "M_SURVEY_OI":
        raison_detail += f" | MSV_OI_bloque={bloque_par}"
    if dpr_text:
        raison_detail += f" | DPR=[{dpr_text[:60]}]"

    return {
        "label_classe":        label_principal,
        "label_classe_detail": top1_class,
        "score_top1":          top1_score,
        "score_top2":          top2_score,
        "confiance":           confiance,
        "raison":              raison_detail,
        "score_m_survey_oi":   scores["M_SURVEY_OI"],
        "score_m_survey_agir": scores["M_SURVEY_AGIR"],
        "score_m_survey_tp":   scores["M_SURVEY_TP"],
        "score_m_survey_cabl": scores["M_SURVEY_CABL"],
        "score_svt":           scores["SVT"],
        "score_rf":            scores["RF"],
        "score_consultant":    scores["CONSULTANT"],
    }


# =============================================================================
# PIPELINE
# =============================================================================

def labelliser(input_path, output_path):
    print("=" * 70)
    print("LABELLISATION WEAK SUPERVISION (VERSION CORRIGEE)")
    print("=" * 70)

    print(f"[1/3] Chargement {input_path}")
    df = pd.read_parquet(input_path)
    print(f"      {len(df):,} tickets")

    # Verifier que les nouvelles colonnes sont presentes
    colonnes_msv = [
        "flag_msurvey_oi_declenchable",
        "msv_oi_jours_depuis_sortie",
        "msv_oi_bloque_par",
        "msv_deja_lance",
        "msv_oi_dpr_non_depassee",
    ]
    manquantes = [c for c in colonnes_msv if c not in df.columns]
    if manquantes:
        print(f"\n      ATTENTION : colonnes manquantes (relancer 04_aggregation.py)")
        print(f"      Manquantes : {manquantes}")
        print(f"      Remplissage par 0 pour continuer...")
        for c in manquantes:
            df[c] = 0

    print("[2/3] Scoring de chaque ticket...")
    labels = df.apply(labelliser_ticket, axis=1, result_type="expand")
    df_labeled = pd.concat([df, labels], axis=1)

    # Stats globales
    print(f"\n      Repartition des classes :")
    for cls, count in df_labeled["label_classe"].value_counts().items():
        pct = count / len(df_labeled) * 100
        print(f"        {cls:15s} : {count:>6,} ({pct:>5.1f}%)")

    print(f"\n      Repartition detail M_SURVEY :")
    detail = df_labeled[df_labeled["label_classe"] == "M_SURVEY"]["label_classe_detail"].value_counts()
    for sub, count in detail.items():
        print(f"        {sub:20s} : {count:>6,}")

    print(f"\n      Repartition des confiances :")
    for conf, count in df_labeled["confiance"].value_counts().items():
        pct = count / len(df_labeled) * 100
        print(f"        {conf:10s} : {count:>6,} ({pct:>5.1f}%)")

    # Stats MSV OI specifiques
    if "msv_oi_bloque_par" in df_labeled.columns:
        print(f"\n      Raisons blocage MSV OI (tickets non-MSV) :")
        non_msv_oi = df_labeled[df_labeled["label_classe_detail"] != "M_SURVEY_OI"]
        for raison, cnt in non_msv_oi["msv_oi_bloque_par"].value_counts().head(10).items():
            print(f"        {raison:40s} : {cnt:>6,}")

    print(f"\n[3/3] Sauvegarde {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_labeled.to_parquet(output_path, compression="snappy", index=False)

    # Export CSV echantillon a valider
    csv_path = str(output_path).replace(".parquet", "_a_valider.csv")
    low_medium = df_labeled[df_labeled["confiance"].isin(["LOW", "MEDIUM"])]
    if len(low_medium) > 0:
        sample = low_medium.sample(min(500, len(low_medium)), random_state=42)
        cols_export = [
            "ticket_id", "label_classe", "label_classe_detail",
            "confiance", "raison",
            "msv_oi_bloque_par", "msv_oi_derniere_dpr_text",
            "msv_oi_jours_depuis_sortie", "msv_deja_lance",
            "texte_debut", "texte_fin",
        ]
        cols_present = [c for c in cols_export if c in sample.columns]
        sample[cols_present].to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")
        print(f"      Echantillon a valider : {csv_path}")

    print("=" * 70)
    return df_labeled


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  "-i", default="data/03_tickets_features.parquet")
    parser.add_argument("--output", "-o", default="data/04_tickets_labeled.parquet")
    args = parser.parse_args()
    labelliser(args.input, args.output)