"""
=============================================================================
SCRIPT 04 - FEATURE ENGINEERING (VERSION CORRIGEE)
=============================================================================
CORRECTION PRINCIPALE : flag_msv_oi_declenchable

REGLE MSV OI CORRECTE (encodee dans calculer_flag_msv_oi) :
  ---------------------------------------------------------------
  1. On identifie le DERNIER commentaire "sortant OI" (SORTIE_OI)
     => c'est le commentaire de reference.

  2. Depuis ce commentaire, on cherche dans les 7 jours SUIVANTS
     si il existe AU MOINS UN commentaire SIGNIFICATIF :
       - DPR communiquee (peu importe si elle est depassee ou non)
       - Retour reel de GOELAND avec information concrete
       - Compte rendu d'intervention (ROI, ROS, EXF effectue)
       - Etat de commande concret

  3. Si on trouve un commentaire significatif dans les 7j => PAS de MSV
     (le process avance, on attend)

  4. Si on ne trouve RIEN de significatif pendant 7 jours calendaires
     => MSV DECLENCHABLE

  IMPORTANT - CAS DPR :
    Une DPR NON DEPASSEE = information concrete => bloque le MSV
    Une DPR DEPASSEE     = date ecoulee sans resolution => ne bloque PAS le MSV
    Pas de DPR du tout   = compte comme absence d'information

  IMPORTANT - 1 SEUL MSV PAR TICKET :
    Si un MSV a deja ete lance (detecte dans les evenements), on ne
    relance pas. Le flag msv_deja_lance est calcule ici.
=============================================================================
"""

import argparse
from pathlib import Path
from datetime import datetime, timedelta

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
# HELPERS
# =============================================================================

def jours_ouvres(date_debut, date_fin):
    if pd.isna(date_debut) or pd.isna(date_fin):
        return 0
    if date_fin < date_debut:
        return 0
    return int(np.busday_count(
        date_debut.date() if hasattr(date_debut, "date") else date_debut,
        date_fin.date() if hasattr(date_fin, "date") else date_fin,
    ))


def compter_keywords(texte, keywords):
    if not isinstance(texte, str) or not texte:
        return 0
    texte_lower = texte.lower()
    return sum(texte_lower.count(kw.lower()) for kw in keywords)


def has_keyword(texte, keywords):
    if not isinstance(texte, str) or not texte:
        return 0
    texte_lower = texte.lower()
    return int(any(kw.lower() in texte_lower for kw in keywords))


# =============================================================================
# REGLE MSV OI — CALCUL PRINCIPAL
# =============================================================================

DELAI_MSV_JOURS = 7  # Jours calendaires sans info significative => MSV declenchable


def calculer_flag_msv_oi(df_events_ticket, date_ref):
    """
    Calcule le flag MSV OI selon la regle metier exacte.

    ==========================================================
    REGLE METIER (source : equipe TSO, guide PILTSO V4)
    ==========================================================

    ETAPE 1 — Trouver le dernier commentaire SORTANT vers l'OI
      On cherche la derniere SORTIE_OI dans l'historique du ticket.
      C'est ce commentaire qui demarre le compteur des 7 jours.
      => Si aucune SORTIE_OI n'existe : pas de MSV possible.

    ETAPE 2 — Parcourir TOUS les commentaires apres cette sortie
      On analyse chaque commentaire qui arrive apres la derniere SORTIE_OI.
      On cherche si au moins un commentaire est SIGNIFICATIF, c'est-a-dire
      s'il contient une vraie information qui fait avancer le process OI :

        a) Une DPR (date previsionnelle de retablissement) NON DEPASSEE
           => L'OI s'est engage sur une date future = on attend cette date.
           => MSV BLOQUE tant que la DPR n'est pas depassee.

        b) Un retour concret de GOELAND (BOT_OI) avec information reelle
           (pas un simple accuse de reception).

        c) Un compte-rendu d'intervention (ROI, ROS, EXF effectue)
           avec description de ce qui a ete fait.

        d) Un etat de commande concret (technicien sur place, fibre reparee,
           signal OK, nouveau RDV planifie...).

    ETAPE 3 — Decision apres 7 jours calendaires
      Si on n'a trouve AUCUN commentaire significatif parmi tous les
      commentaires apres la derniere SORTIE_OI, ET que 7 jours calendaires
      se sont ecoules depuis cette sortie => MSV DECLENCHABLE.

      Si on a trouve un commentaire significatif => PAS de MSV.
      Le compteur REPART A ZERO depuis ce commentaire significatif.
      (En pratique : il faudrait une nouvelle SORTIE_OI pour relancer
       le process. Ce cas est gere en prenant la DERNIERE SORTIE_OI.)

    ETAPE 4 — 1 seul MSV par ticket
      Si un MSV a deja ete lance sur ce ticket (detecte dans les textes),
      on ne relance pas. flag = 0 et bloque_par = MSV_DEJA_LANCE.

    ==========================================================
    IMPORTANT — CAS DPR :
      DPR NON DEPASSEE : l'OI a donne une date future => BLOQUE le MSV.
                         On attend que la DPR passe avant de pouvoir
                         declencher un MSV.
      DPR DEPASSEE     : la date est passee sans resolution => la DPR
                         n'est PLUS une information utile => ne bloque
                         PAS le MSV. Le ticket est en souffrance.
      DPR sans date    : DPR mentionnee mais sans date parseable =>
                         traite comme NON DEPASSEE par prudence
                         (benefice du doute a l'OI, sauf si le ticket
                          est tres vieux : age > 15j apres la mention).
    ==========================================================

    Args:
        df_events_ticket : DataFrame des evenements d'UN ticket, trie par date,
                           avec colonnes : type_evenement, date, significatif_oi,
                           non_sig_oi, has_dpr, dpr_depassee, dpr_text, texte_source
        date_ref         : datetime, date de reference pour le calcul
                           (= date du dernier commentaire en training,
                            = datetime.now() en inference)

    Returns:
        dict avec les cles suivantes :
          flag_msv_oi_declenchable  (int 0/1) : 1 = MSV doit etre lance
          msv_oi_jours_depuis_sortie (int)     : nb jours depuis derniere SORTIE_OI
          msv_oi_date_sortie_ref    (datetime) : date de la derniere SORTIE_OI
          msv_oi_bloque_par         (str)      : raison du non-declenchement
          msv_deja_lance            (int 0/1)  : 1 = MSV deja effectue sur ce ticket
          msv_oi_derniere_dpr_text  (str)      : extrait DPR si presente et bloquante
          msv_oi_dpr_non_depassee   (int 0/1)  : 1 = DPR presente et pas encore depassee
    """
    import re as _re

    result = {
        "flag_msv_oi_declenchable":   0,
        "msv_oi_jours_depuis_sortie": 0,
        "msv_oi_date_sortie_ref":     None,
        "msv_oi_bloque_par":          "PAS_DE_SORTIE_OI",
        "msv_deja_lance":             0,
        "msv_oi_derniere_dpr_text":   "",
        "msv_oi_dpr_non_depassee":    0,
    }

    if df_events_ticket is None or len(df_events_ticket) == 0:
        return result

    df_events_ticket = df_events_ticket.sort_values("date").reset_index(drop=True)

    # ==========================================================
    # ETAPE 1 : Verifier si un MSV a deja ete lance sur ce ticket
    # ==========================================================
    # On concatène tous les textes pour chercher des marqueurs MSV
    textes_all = " ".join(
        df_events_ticket["texte_source"].fillna("").astype(str)
    ).lower()

    # Patterns exhaustifs — les agents ecrivent de differentes facons
    msv_patterns = [
        r"m[_\-\s]?survey",
        r"formulaire\s+(?:d[' ])?escalade",
        r"choix\s+(?:n[°o]?\s*)?[6789](?:\s+du\s+(?:formulaire|form))?",
        r"escalade\s+piltso",
        r"piltso\s+(?:lanc[eé]|activ[eé]|ouvert|effectu[eé])",
        r"\bmsv\b",
        r"msv[\s_\-]?(?:oi|agir|tp|cabl)",
        r"escalade\s+(?:oi|vers\s+oi)\s+(?:lanc[eé]e?|effectu[eé]e?|faite?)",
        r"ticket\s+(?:d[' ])?escalade\s+(?:cr[eé][eé]|ouvert|lanc[eé])",
    ]
    msv_deja = int(any(_re.search(p, textes_all) for p in msv_patterns))
    result["msv_deja_lance"] = msv_deja

    if msv_deja:
        result["msv_oi_bloque_par"] = "MSV_DEJA_LANCE"
        return result

    # ==========================================================
    # ETAPE 2 : Trouver la DERNIERE SORTIE_OI
    # ==========================================================
    sorties_oi = df_events_ticket[
        df_events_ticket["type_evenement"] == "SORTIE_OI"
    ].sort_values("date")

    if len(sorties_oi) == 0:
        result["msv_oi_bloque_par"] = "PAS_DE_SORTIE_OI"
        return result

    # La derniere SORTIE_OI est le point de depart du compteur 7j
    derniere_sortie = sorties_oi.iloc[-1]
    date_sortie = derniere_sortie["date"]
    result["msv_oi_date_sortie_ref"] = date_sortie

    # Nombre de jours calendaires ecoules depuis cette sortie
    jours_depuis = (date_ref - date_sortie).days
    result["msv_oi_jours_depuis_sortie"] = max(0, jours_depuis)

    # ==========================================================
    # ETAPE 3 : Analyser TOUS les commentaires apres la derniere SORTIE_OI
    # (pas de limite de fenetre : on regarde tout ce qui suit)
    # ==========================================================
    evts_apres_sortie = df_events_ticket[
        df_events_ticket["date"] > date_sortie
    ].sort_values("date")

    # --- Cas simple : aucun commentaire apres la sortie ---
    if len(evts_apres_sortie) == 0:
        if jours_depuis >= DELAI_MSV_JOURS:
            result["flag_msv_oi_declenchable"] = 1
            result["msv_oi_bloque_par"] = "AUCUN"
        else:
            result["msv_oi_bloque_par"] = (
                f"ATTENTE_{jours_depuis}J_SUR_{DELAI_MSV_JOURS}J_SANS_COMM"
            )
        return result

    # ==========================================================
    # ETAPE 4 : Chercher une DPR NON DEPASSEE dans tous les commentaires
    #           apres la sortie OI.
    #
    # Une DPR non depassee = l'OI a donne un engagement date => on attend.
    # => MSV BLOQUE.
    #
    # Une DPR depassee = la date est passee, le probleme persiste.
    # => La DPR ne bloque plus le MSV.
    #
    # Une DPR sans date parseable => benefice du doute :
    #   - Si le ticket a moins de 15 jours depuis la mention => BLOQUE
    #   - Si plus de 15 jours => on considere que la DPR est depassee
    # ==========================================================
    dpr_bloquante_trouvee = False
    dpr_text_bloquante = ""

    for _, evt in evts_apres_sortie.iterrows():
        if not evt.get("has_dpr", False):
            continue  # pas de DPR dans ce commentaire, on passe

        dpr_depassee = evt.get("dpr_depassee", None)
        dpr_text = str(evt.get("dpr_text", ""))
        date_evt = evt["date"]
        jours_depuis_mention = (date_ref - date_evt).days

        if dpr_depassee is False:
            # DPR presente avec date future => bloque le MSV
            dpr_bloquante_trouvee = True
            dpr_text_bloquante = dpr_text
            break

        elif dpr_depassee is None:
            # DPR mentionnee sans date parseable
            # Benefice du doute si mention recente (<= 15j)
            if jours_depuis_mention <= 15:
                dpr_bloquante_trouvee = True
                dpr_text_bloquante = dpr_text + " [date non parseable]"
                break
            # Sinon : on considere la DPR comme depassee (stagnation)
            # => ne bloque pas le MSV, on continue la recherche

        # Si dpr_depassee is True : DPR depassee => ne bloque pas, on continue

    result["msv_oi_derniere_dpr_text"] = dpr_text_bloquante
    result["msv_oi_dpr_non_depassee"] = int(dpr_bloquante_trouvee)

    if dpr_bloquante_trouvee:
        result["msv_oi_bloque_par"] = "DPR_NON_DEPASSEE"
        return result

    # ==========================================================
    # ETAPE 5 : Chercher un commentaire SIGNIFICATIF (hors DPR)
    #           dans tous les commentaires apres la sortie OI.
    #
    # SIGNIFICATIF = retour Goeland concret, CR intervention,
    #               etat commande, nouveau RDV planifie...
    #
    # ATTENTION : une DPR DEPASSEE n'est plus significative
    # (la date est passee sans resolution => le process est bloque).
    # ==========================================================
    sig_trouvee = False
    raison_sig = ""

    for _, evt in evts_apres_sortie.iterrows():
        est_sig = evt.get("significatif_oi", False)
        # Compatibilite : si la colonne est un bool ou une string
        if isinstance(est_sig, str):
            est_sig = (est_sig == "SIGNIFICATIF")

        if not est_sig:
            continue

        # Exclure les commentaires dont la seule "information" est une DPR depassee
        # (une DPR depassee n'avance pas le process)
        if evt.get("has_dpr", False) and evt.get("dpr_depassee", None) is True:
            continue

        # Commentaire significatif trouve => pas de MSV
        sig_trouvee = True
        raison_sig = str(evt.get("type_evenement", "COMM_SIG"))
        break

    if sig_trouvee:
        result["msv_oi_bloque_par"] = f"INFO_SIGNIFICATIVE_{raison_sig}"
        return result

    # ==========================================================
    # ETAPE 6 : Aucune information significative trouvee.
    # Verifier si les 7 jours calendaires sont ecoules.
    # ==========================================================
    if jours_depuis >= DELAI_MSV_JOURS:
        # 7 jours passes + aucune info significative => MSV declenchable
        result["flag_msv_oi_declenchable"] = 1
        result["msv_oi_bloque_par"] = "AUCUN"
    else:
        # Moins de 7 jours : on attend encore
        result["msv_oi_bloque_par"] = (
            f"ATTENTE_{jours_depuis}J_SUR_{DELAI_MSV_JOURS}J"
        )

    return result


# =============================================================================
# CALCUL DES FEATURES D'UN TICKET
# =============================================================================

def calculer_features_ticket(df_comm, df_events, date_reference=None):
    """
    Calcule les ~80 features pour UN ticket.
    """
    if len(df_comm) == 0:
        return None

    ticket_id = df_comm["ticket_id"].iloc[0]
    df_comm = df_comm.sort_values("date").reset_index(drop=True)

    if date_reference is not None:
        df_comm   = df_comm[df_comm["date"] <= date_reference]
        df_events = df_events[df_events["date"] <= date_reference]

    if len(df_comm) == 0:
        return None

    date_debut = df_comm["date"].min()
    date_fin   = df_comm["date"].max()
    date_ref   = date_reference if date_reference else date_fin

    f = {"ticket_id": ticket_id, "snapshot_date": date_ref}

    # -------------------------------------------------------------------------
    # A. FEATURES TEXTE
    # -------------------------------------------------------------------------
    textes = df_comm["texte_clean"].fillna("").astype(str).tolist()
    f["texte_complet"]  = " ||| ".join(textes)
    f["texte_debut"]    = " ||| ".join(textes[:10])
    f["texte_fin"]      = " ||| ".join(textes[-10:])
    f["texte_bots"]     = " ||| ".join(
        df_comm[df_comm["is_bot"]]["texte_clean"].fillna("").astype(str).tolist()
    )
    f["texte_humains"]  = " ||| ".join(
        df_comm[~df_comm["is_bot"]]["texte_clean"].fillna("").astype(str).tolist()
    )
    f["texte_longueur"] = sum(len(t) for t in textes)
    f["nb_mots_total"]  = sum(len(t.split()) for t in textes)

    # -------------------------------------------------------------------------
    # B. FEATURES TEMPORELLES
    # -------------------------------------------------------------------------
    f["duree_jours"]        = (date_ref - date_debut).days
    f["duree_jours_ouvres"] = jours_ouvres(date_debut, date_ref)
    f["age_ticket_jours"]   = f["duree_jours"]

    if len(df_comm) > 1:
        deltas_h = df_comm["date"].diff().dt.total_seconds().dropna() / 3600
        f["duree_moy_entre_com_h"] = float(deltas_h.mean())
        f["duree_max_silence_h"]   = float(deltas_h.max())
        f["duree_med_entre_com_h"] = float(deltas_h.median())
    else:
        f["duree_moy_entre_com_h"] = 0.0
        f["duree_max_silence_h"]   = 0.0
        f["duree_med_entre_com_h"] = 0.0

    f["heure_premiere_action"]  = int(date_debut.hour)
    f["jour_semaine_creation"]  = int(date_debut.dayofweek)
    f["has_activity_weekend"]   = int(df_comm["date"].dt.dayofweek.isin([5, 6]).any())

    # -------------------------------------------------------------------------
    # C. FEATURES STRUCTURELLES
    # -------------------------------------------------------------------------
    f["nb_commentaires"]        = len(df_comm)
    f["nb_com_interne"]         = int((df_comm["type_comm"] == "Interne").sum())
    f["nb_com_client"]          = int((df_comm["type_comm"] == "Client").sum())
    f["nb_com_systeme"]         = int((df_comm["type_comm"] == "Système").sum())
    f["nb_com_gpc"]             = int(df_comm["operation"].astype(str).str.contains("GPC", na=False).sum())
    f["nb_com_contact_sortant"] = int(
        df_comm["operation"].astype(str).str.contains("sortant", case=False, na=False).sum()
    )
    f["nb_com_bot"]             = int(df_comm["is_bot"].sum())
    f["nb_com_human"]           = len(df_comm) - f["nb_com_bot"]
    f["ratio_bot_human"]        = (f["nb_com_bot"] / len(df_comm)) if len(df_comm) > 0 else 0.0

    # -------------------------------------------------------------------------
    # D. FEATURES ACTEURS
    # -------------------------------------------------------------------------
    acteurs = df_comm["acteur_type"].value_counts().to_dict()
    f["nb_actions_agir"]      = acteurs.get("BOT_OC", 0)
    f["nb_actions_goeland"]   = acteurs.get("BOT_OI", 0)
    f["nb_actions_catop"]     = acteurs.get("BOT_CATOP", 0)
    f["nb_actions_pritp1"]    = acteurs.get("BOT_TP", 0)
    f["nb_actions_humain_oc"] = acteurs.get("HUMAIN_OC", 0)
    f["nb_actions_client"]    = acteurs.get("CLIENT", 0) + f["nb_com_client"]
    f["nb_auteurs_uniques"]   = df_comm["auteur"].nunique()
    f["nb_entites_uniques"]   = df_comm["entite"].nunique() if "entite" in df_comm.columns else 0

    if "entite" in df_comm.columns and len(df_comm) > 1:
        entites = df_comm["entite"].fillna("").astype(str).values
        f["nb_changements_entite"] = int(sum(
            1 for i in range(1, len(entites)) if entites[i] != entites[i - 1]
        ))
    else:
        f["nb_changements_entite"] = 0

    # -------------------------------------------------------------------------
    # E. FEATURES EVENEMENTS
    # -------------------------------------------------------------------------
    if len(df_events) > 0:
        evt_counts = df_events["type_evenement"].value_counts().to_dict()
    else:
        evt_counts = {}

    f["nb_pms"]         = evt_counts.get("PMS", 0)
    f["nb_roi"]         = evt_counts.get("ROI", 0) + evt_counts.get("ROI_AUTO_CATOP", 0)
    f["nb_ros"]         = evt_counts.get("ROS", 0)
    f["nb_exf"]         = evt_counts.get("EXF", 0)
    f["nb_def"]         = evt_counts.get("DEF", 0)
    f["nb_tso"]         = evt_counts.get("TSO", 0)
    f["nb_jso"]         = evt_counts.get("JSO", 0)
    f["nb_reiterations"]= evt_counts.get("REITERATION", 0)
    f["nb_clotures"]    = evt_counts.get("CLOTURE", 0)
    f["nb_reopen"]      = evt_counts.get("REOPEN", 0)
    f["nb_sorties_oi"]  = evt_counts.get("SORTIE_OI", 0)
    f["nb_reponses_oi"] = evt_counts.get("REPONSE_OI", 0)
    f["nb_sorties_tp"]  = evt_counts.get("SORTIE_TP", 0)
    f["nb_reponses_tp"] = evt_counts.get("REPONSE_TP", 0)
    f["has_exf"]        = int(f["nb_exf"] > 0)
    f["has_cloture"]    = int(f["nb_clotures"] > 0)
    f["has_reopen"]     = int(f["nb_reopen"] > 0)
    f["has_derco"]      = int(evt_counts.get("DERCO_DETECTE", 0) > 0)

    # Compteurs significativite OI (depuis 03_extraction_evenements)
    if len(df_events) > 0 and "significatif_oi" in df_events.columns:
        f["nb_comm_significatif_oi"] = int(df_events["significatif_oi"].sum())
        f["nb_comm_non_sig_oi"]      = int(df_events["non_sig_oi"].sum())
        f["nb_dpr_mentionnees"]      = int(df_events["has_dpr"].sum())
        f["nb_dpr_non_depassees"]    = int(
            df_events[df_events["dpr_depassee"] == False].shape[0]
        )
        f["nb_dpr_depassees"]        = int(
            df_events[df_events["dpr_depassee"] == True].shape[0]
        )
    else:
        f["nb_comm_significatif_oi"] = 0
        f["nb_comm_non_sig_oi"]      = 0
        f["nb_dpr_mentionnees"]      = 0
        f["nb_dpr_non_depassees"]    = 0
        f["nb_dpr_depassees"]        = 0

    # -------------------------------------------------------------------------
    # F. FEATURES DELAIS OI — REGLE MSV OI CORRIGEE
    # -------------------------------------------------------------------------
    sorties_oi  = df_events[df_events["type_evenement"] == "SORTIE_OI"].sort_values("date") \
                  if len(df_events) > 0 else pd.DataFrame()
    reponses_oi = df_events[df_events["type_evenement"] == "REPONSE_OI"].sort_values("date") \
                  if len(df_events) > 0 else pd.DataFrame()

    f["nb_sorties_oi_avec_relais_agir"] = int(sorties_oi["relais_agir"].sum()) \
                                          if len(sorties_oi) > 0 else 0

    # Delais entre sorties et reponses (pour stats)
    delais_reponse_oi = []
    nb_sans_reponse   = 0
    for _, sortie in sorties_oi.iterrows():
        rep_apres = reponses_oi[reponses_oi["date"] > sortie["date"]] if len(reponses_oi) > 0 else pd.DataFrame()
        if len(rep_apres) > 0:
            delais_reponse_oi.append(jours_ouvres(sortie["date"], rep_apres["date"].iloc[0]))
        else:
            nb_sans_reponse += 1
            delais_reponse_oi.append(jours_ouvres(sortie["date"], date_ref))

    f["nb_sorties_oi_sans_reponse"] = nb_sans_reponse
    f["max_delai_oi_jo"]            = max(delais_reponse_oi) if delais_reponse_oi else 0
    f["moy_delai_oi_jo"]            = float(np.mean(delais_reponse_oi)) if delais_reponse_oi else 0.0

    if len(sorties_oi) > 0:
        derniere_sortie = sorties_oi.iloc[-1]
        rep_apres = reponses_oi[reponses_oi["date"] > derniere_sortie["date"]] if len(reponses_oi) > 0 else pd.DataFrame()
        f["jours_ouvres_depuis_derniere_sortie_oi"] = jours_ouvres(derniere_sortie["date"], date_ref) \
                                                      if len(rep_apres) == 0 else 0
    else:
        f["jours_ouvres_depuis_derniere_sortie_oi"] = 0

    # ---- FLAG MSV OI CORRIGE ----
    msv_oi = calculer_flag_msv_oi(df_events, date_ref)
    f["flag_msurvey_oi_declenchable"]   = msv_oi["flag_msv_oi_declenchable"]
    f["msv_oi_jours_depuis_sortie"]     = msv_oi["msv_oi_jours_depuis_sortie"]
    f["msv_oi_bloque_par"]              = msv_oi["msv_oi_bloque_par"]
    f["msv_deja_lance"]                 = msv_oi["msv_deja_lance"]
    f["msv_oi_dpr_non_depassee"]        = msv_oi["msv_oi_dpr_non_depassee"]
    f["msv_oi_derniere_dpr_text"]       = msv_oi["msv_oi_derniere_dpr_text"]
    # Compatibilite avec l'ancienne nomenclature
    f["flag_msurvey_oi_7j"]             = int(msv_oi["msv_oi_jours_depuis_sortie"] >= 7)
    f["flag_msurvey_oi_10j"]            = int(msv_oi["msv_oi_jours_depuis_sortie"] >= 10)

    # -------------------------------------------------------------------------
    # G. FEATURES DELAIS TP
    # -------------------------------------------------------------------------
    sorties_tp  = df_events[df_events["type_evenement"] == "SORTIE_TP"].sort_values("date") \
                  if len(df_events) > 0 else pd.DataFrame()
    reponses_tp = df_events[df_events["type_evenement"] == "REPONSE_TP"].sort_values("date") \
                  if len(df_events) > 0 else pd.DataFrame()

    f["nb_sorties_tp_sans_reponse"]    = 0
    f["jours_depuis_derniere_sortie_tp"] = 0

    if len(sorties_tp) > 0:
        for _, sortie in sorties_tp.iterrows():
            rep_apres = reponses_tp[reponses_tp["date"] > sortie["date"]] if len(reponses_tp) > 0 else pd.DataFrame()
            if len(rep_apres) == 0:
                f["nb_sorties_tp_sans_reponse"] += 1
        derniere = sorties_tp.iloc[-1]
        rep_apres = reponses_tp[reponses_tp["date"] > derniere["date"]] if len(reponses_tp) > 0 else pd.DataFrame()
        if len(rep_apres) == 0:
            f["jours_depuis_derniere_sortie_tp"] = jours_ouvres(derniere["date"], date_ref)

    pritp1_com = df_comm[df_comm["acteur_type"] == "BOT_TP"]
    f["nb_commentaires_pritp1"] = len(pritp1_com)
    if len(pritp1_com) > 0:
        f["jours_depuis_derniere_pritp1"] = jours_ouvres(pritp1_com["date"].max(), date_ref)
    else:
        f["jours_depuis_derniere_pritp1"] = 0

    f["flag_msurvey_tp_declenchable"] = int(
        f["nb_commentaires_pritp1"] > 0 and f["jours_depuis_derniere_pritp1"] >= 3
    )

    # -------------------------------------------------------------------------
    # H. FEATURES METIER
    # -------------------------------------------------------------------------
    texte_complet = f["texte_complet"]

    for motif, config in tso.MOTIFS_KO.items():
        f[f"nb_mention_{motif.lower()}"] = compter_keywords(texte_complet, config["keywords"])
        f[f"flag_{motif.lower()}"]        = int(f[f"nb_mention_{motif.lower()}"] > 0)

    f["nb_mention_fournisseur"] = compter_keywords(texte_complet, tso.FOURNISSEURS)
    f["flag_fournisseur"]        = int(f["nb_mention_fournisseur"] > 0)

    for excl in tso.EXCLUSIONS_GLOBALES:
        nom = excl["nom"].lower()
        f[f"flag_excl_{nom}"] = has_keyword(texte_complet, excl["keywords"])

    # -------------------------------------------------------------------------
    # I. FEATURES ETATS
    # -------------------------------------------------------------------------
    f["has_ticket_supporte"] = int(df_comm["ref_ticket_supporte"].notna().any())
    f["has_ref_tiers"]       = int(df_comm["ref_tiers"].notna().any())
    snosu8_count             = texte_complet.lower().count("snosu8")
    f["nb_mention_snosu8"]   = snosu8_count
    f["flag_snosu8_actif"]   = int(snosu8_count > 0)
    pritp1_mentions          = texte_complet.lower().count("pritp1")
    f["flag_pritp1_actif"]   = int(pritp1_mentions > 0 or f["nb_commentaires_pritp1"] > 0)
    dpr_mentions             = sum(1 for kw in ["dpr", "date previsionnelle", "date de retablissement"]
                                   if kw in texte_complet.lower())
    f["flag_dpr_mentionnee"] = int(dpr_mentions > 0)

    # -------------------------------------------------------------------------
    # FLAGS SVT
    # -------------------------------------------------------------------------
    f["flag_svt_instance_longue"]         = int(f["age_ticket_jours"] > 90)
    f["flag_svt_multi_reiterant"]          = int(f["nb_roi"] >= 3 and f["nb_reiterations"] >= 2)
    f["flag_svt_silence_prolonge"]         = int(f["duree_max_silence_h"] > 336)  # > 14 jours
    f["flag_svt_beaucoup_handoffs"]        = int(f["nb_changements_entite"] >= 5)
    f["flag_svt_escalade_sans_visibilite"] = int(
        f["nb_sorties_oi_sans_reponse"] >= 2 and f["jours_ouvres_depuis_derniere_sortie_oi"] > 10
    )

    return f


# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================

def aggreger(input_comm, input_events, output_path, mode="final_state"):
    print("=" * 70)
    print(f"FEATURE ENGINEERING CORRIGE (mode={mode})")
    print("=" * 70)

    print(f"[1/3] Chargement donnees...")
    df_comm   = pd.read_parquet(input_comm)
    df_events = pd.read_parquet(input_events) if Path(input_events).exists() else pd.DataFrame()
    print(f"      {len(df_comm):,} commentaires, {len(df_events):,} evenements")

    print(f"[2/3] Calcul des features par ticket...")
    rows    = []
    tickets = df_comm["ticket_id"].unique()

    for i, tid in enumerate(tickets, 1):
        if i % 500 == 0:
            print(f"      {i}/{len(tickets)} tickets traites")

        comm_t   = df_comm[df_comm["ticket_id"] == tid]
        events_t = df_events[df_events["ticket_id"] == tid] if len(df_events) else pd.DataFrame()

        if mode == "final_state":
            row = calculer_features_ticket(comm_t, events_t)
            if row is not None:
                rows.append(row)
        elif mode == "snapshots":
            dates_decision = comm_t["date"].tolist()
            for d in dates_decision[1:]:
                row = calculer_features_ticket(comm_t, events_t, date_reference=d)
                if row is not None:
                    rows.append(row)

    df_features = pd.DataFrame(rows)

    # Stats MSV OI
    if "flag_msurvey_oi_declenchable" in df_features.columns:
        n_msv   = df_features["flag_msurvey_oi_declenchable"].sum()
        n_total = len(df_features)
        print(f"\n      MSV OI declenchable : {n_msv} tickets ({n_msv/n_total*100:.1f}%)")
        if "msv_oi_bloque_par" in df_features.columns:
            print(f"      Raisons de blocage MSV :")
            for raison, cnt in df_features["msv_oi_bloque_par"].value_counts().head(10).items():
                print(f"        {raison:40s} : {cnt:>6,}")

    print(f"\n[3/3] Sauvegarde {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_features.to_parquet(output_path, compression="snappy", index=False)

    print("=" * 70)
    print(f"TERMINE : {len(df_features):,} lignes, {len(df_features.columns)} features")
    print(f"  Tickets uniques : {df_features['ticket_id'].nunique()}")
    print("=" * 70)
    return df_features


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comm",   "-c", default="data/01_commentaires_clean.parquet")
    parser.add_argument("--events", "-e", default="data/02_events.parquet")
    parser.add_argument("--output", "-o", default="data/03_tickets_features.parquet")
    parser.add_argument("--mode",   "-m", default="final_state",
                        choices=["final_state", "snapshots"])
    args = parser.parse_args()
    aggreger(args.comm, args.events, args.output, args.mode)