"""
=============================================================================
SCRIPT 03 - EXTRACTION D'EVENEMENTS METIER (VERSION CORRIGEE)
=============================================================================
CORRECTION PRINCIPALE :
  Ajout de la detection de "commentaires significatifs OI" pour la regle MSV.

  Un commentaire est SIGNIFICATIF (= avance le process OI) si il contient :
    - Une DPR (date previsionnelle de retablissement)
    - Un retour reel de GOELAND / BOT_OI
    - Un compte rendu d'intervention (ROI, ROS, EXF)
    - Un etat de commande concret
    - Une information sur l'avancement reel du dossier

  Un commentaire est NON-SIGNIFICATIF (= ne fait pas avancer) si il contient :
    - Juste une relance sans reponse
    - Un accuse de reception generique
    - Du silence (aucun commentaire)
    - Un commentaire bot sans information metier concrete

REGLE MSV OI (encodee ici via les flags significatif/non-significatif) :
  => Voir 04_aggregation.py pour le calcul du flag_msv_oi_declenchable
=============================================================================
"""

import re
import argparse
from pathlib import Path
from datetime import datetime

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
# PATTERNS D'EVENEMENTS (VERSION ENRICHIE)
# =============================================================================

PATTERNS_EVENEMENTS = {
    "SORTIE_OI": [
        r"#commentaire[- ]?sortant[- ]?oi#",
        r"demande\s+(?:de\s+)?dpr",
        r"vers\s+l[' ]?oi",
        r"sollicitation\s+(?:de\s+l[' ])?oi",
        r"relance\s+(?:de\s+l[' ])?oi",
        r"action\s+vers\s+l[' ]?oi",
        r"transfert\s+(?:vers\s+)?(?:l[' ])?oi",
        r"envoi\s+(?:vers\s+)?oi",
        r"#cs[- ]?oi",
        r"commentaire\s+sortant\s+oi",
    ],
    "REPONSE_OI": [
        r"retour\s+(?:de\s+)?(?:l[' ])?oi\s*:",
        r"r[eé]ponse\s+(?:de\s+)?(?:l[' ])?oi",
    ],
    "SORTIE_TP": [
        r"teleperformance",
        r"\bpritp1\b",
        r"vers\s+tp",
        r"transfert\s+tp",
    ],
    "PMS": [
        r"\bpms\b",
        r"p\.m\.s",
        r"premier\s+(?:rdv|rendez[- ]vous)",
        r"prise\s+(?:de\s+)?rdv\s+pms",
        r"1(?:er|[eè]re?)?\s+rendez[- ]vous",
        r"1er\s+rdv",
    ],
    "ROI": [
        r"\broi\b",
        r"r\.o\.i",
        r"retour\s+(?:de\s+l[' ])?oi",
        r"rdv\s+(?:avec\s+)?(?:l[' ])?oi",
        r"rendez[- ]vous\s+oi",
        r"intervention\s+oi",
    ],
    "ROS": [
        r"\bros\b",
        r"sans\s+(?:pr[eé]sence\s+)?client",
        r"roi\s+sans\s+client",
    ],
    "EXF": [
        r"\bexf\b",
        r"expertise\s+contradictoire",
        r"contradiction\s+tech",
    ],
    "DEF": [
        r"\bdef\b",
        r"defaut\s+repar[eé]",
        r"clotur[eé].*def",
        r"r[eé]tabli(?:ssement)?",
    ],
    "TSO": [
        r"\btso\b",
        r"transfert\s+service\s+optique",
        r"clotur[eé]\s+(?:en\s+)?tso",
        r"responsabilit[eé]\s+(?:de\s+l[' ])?oi",
        r"tso\s+(?:confirm[eé]|valid[eé])",
    ],
    "JSO": [
        r"\bjso\b",
        r"echec\s+oc",
    ],
    "DERCO_DETECTE": [
        r"\bderco\b",
        r"\bderpo\b",
        r"derangement\s+collectif",
        r"adelia",
    ],
    "REITERATION": [
        r"reiter",
        r"ticket\s+rouvert",
        r"r[eé]ouverture",
        r"nouvelle\s+panne",
        r"probl[eè]me\s+persiste",
    ],
    "COMM_CHARTE_OI": [
        r"#commentaire[- ]?charte",
        r"comm[- ]?charte",
        r"commentaire\s+sortant\s+oi",
        r"#cs[- ]?oi",
    ],
    "SNOSU8_ACTIF": [
        r"\bsnosu8\b",
        r"eds\s+snosu8",
        r"sno[-\s]?su[-\s]?8",
    ],
    "CLOTURE": [
        r"ticket\s+clos",
        r"ticket\s+closed",
        r"cl[oô]ture\s+du\s+ticket",
    ],
    "REOPEN": [
        r"ticket\s+rouvert",
        r"r[eé]ouverture",
        r"reopen",
    ],
    "ROUTE_OCCUPEE_SFR": [
        r"route\s+occup[eé]e\s+sfr",
        r"xp\s+fibre",
    ],
}


# =============================================================================
# EVALUATION DE LA SIGNIFICATIVITE D'UN COMMENTAIRE POUR LA REGLE MSV OI
# =============================================================================

# Ces patterns indiquent qu'une information CONCRETE a ete fournie
# sur l'avancement cote OI => le compteur 7 jours REPART A ZERO
PATTERNS_SIGNIFICATIF_OI = [
    # DPR communiquee avec une date
    r"dpr\s*(?:du|au|:|\s+\d{1,2}[/\-\.])",
    r"date\s+pr[eé]visionnelle\s+(?:de\s+)?(?:r[eé]tablissement|retour)",
    r"d[eé]lai\s+pr[eé]visionnel",
    r"pr[eé]vu\s+(?:le|pour|au)\s+\d{1,2}[/\-\.]",
    r"intervention\s+pr[eé]vue\s+(?:le|au|pour)\s+\d",
    r"\brdv\s+(?:fix[eé]|confirm[eé]|programm[eé])\b",
    # Compte rendu d'intervention concret
    r"compte[- ]?rendu",
    r"\bcr\s+(?:roi|pms|ros|exf)\b",
    r"(?:roi|pms|ros|exf)\s+(?:effectu[eé]|r[eé]alis[eé]|termin[eé]|ok)",
    r"intervention\s+(?:effectu[eé]e?|r[eé]alis[eé]e?|termin[eé]e?)",
    # Etat de commande / avancement reel
    r"commande\s+(?:en\s+cours|activ[eé]e?|valid[eé]e?|accept[eé]e?)",
    r"technicien\s+(?:d[eé]plac[eé]|sur\s+place|pr[eé]sent)",
    r"(?:fibre|c[aâ]ble|ligne)\s+(?:r[eé]par[eé]e?|remplac[eé]e?|test[eé]e?)",
    r"signal\s+(?:r[eé]tabli|ok|conforme)",
    # Retour OI concret avec information
    r"r[eé]ponse\s+(?:de\s+l[' ]?)?oi\s*:",
    r"(?:goeland|oi)\s+(?:indique|confirme|pr[eé]cise|informe)",
    r"(?:selon|d[' ]apr[eè]s)\s+(?:l[' ]?oi|goeland)",
    # Nouveau RDV/ROI planifie
    r"nouveau\s+(?:rdv|roi|ros)",
    r"(?:rdv|roi)\s+(?:fix[eé]|planifi[eé]|programm[eé])\s+(?:le|au|pour)",
    # EXF proposee ou en cours
    r"expertise\s+(?:propos[eé]e?|demand[eé]e?|en\s+cours)",
]

# Ces patterns indiquent qu'ON N'A PAS d'information utile
# => le ticket "stagne" et le compteur 7 jours CONTINUE
PATTERNS_NON_SIGNIFICATIF_OI = [
    r"en\s+attente\s+(?:de\s+)?(?:retour\s+)?(?:oi|goeland|fournisseur)",
    r"(?:1[eè]re?|2[eè]me?|3[eè]me?)\s+relance",
    r"relance\s+(?:effectu[eé]e?|envoy[eé]e?|faite?|transmise?)",
    r"toujours\s+(?:en\s+)?attente",
    r"sans\s+(?:nouvelle|retour|r[eé]ponse)",
    r"pas\s+(?:de\s+)?(?:retour|r[eé]ponse|nouvelle)",
    r"aucune?\s+(?:information|info|r[eé]ponse|retour|nouvelle)",
    r"ko\s+(?:oi|fournisseur)",
    r"transmis\s+[àa]\s+(?:l[' ])?oi\s*$",  # "transmis a l'OI" seul = pas d'info retour
    r"pris\s+en\s+charge\s+(?:par\s+)?(?:l[' ])?oi",  # accuse reception sans detail
    r"bien\s+(?:re[cç]u|pris\s+en\s+compte)",
    r"accus[eé]\s+de\s+r[eé]ception",
]


def evaluer_significativite_oi(texte, acteur_type):
    """
    Determine si un commentaire contient une information qui fait VRAIMENT
    avancer le dossier cote OI.

    REGLE METIER (source : equipe TSO) :
    =========================================================
    Un commentaire est SIGNIFICATIF si et seulement si il contient
    AU MOINS UNE des informations suivantes :
      1. Une DPR (date previsionnelle de retablissement) communiquee,
         qu'elle soit depassee ou non — l'analyse de la DPR est faite
         separement dans detecter_dpr() et dans calculer_flag_msv_oi().
         Ici on se contente de detecter SA PRESENCE.
      2. Un retour GOELAND (BOT_OI) avec information concrete
         (pas un simple accuse de reception).
      3. Un compte-rendu d'intervention (ROI, ROS, EXF effectue).
      4. Un etat de commande concret (technicien sur place, fibre reparee,
         signal retabli, nouvelle date planifiee...).
      5. Une information qui identifie clairement la prochaine etape.

    Un commentaire est NON_SIGNIFICATIF si il ne contient QUE :
      - Une relance sans reponse
      - Un accuse de reception generique
      - "En attente de retour OI / fournisseur"
      - "Toujours sans nouvelles"
      - Aucun element faisant avancer le process

    ATTENTION : cette fonction ne decide PAS si le MSV se declenche.
    Elle note chaque commentaire. C'est calculer_flag_msv_oi() dans
    04_aggregation.py qui prend la decision finale en appliquant la regle
    des 7 jours calendaires.

    Returns : "SIGNIFICATIF" | "NON_SIGNIFICATIF" | "NEUTRE"
      - SIGNIFICATIF     : repousse le compteur 7j (info reelle)
      - NON_SIGNIFICATIF : ne repousse pas le compteur (silence / relance)
      - NEUTRE           : commentaire interne OC sans lien avec process OI
    """
    if not isinstance(texte, str) or not texte:
        return "NEUTRE"

    texte_lower = texte.lower()

    # ------------------------------------------------------------------
    # CAS 1 : GOELAND (BOT_OI) — retour direct de l'Operateur Infrastructure
    # ------------------------------------------------------------------
    # Tout retour GOELAND est significatif SAUF les accuses de reception vides
    # qui ne donnent aucune information sur l'avancement reel.
    if acteur_type == "BOT_OI":
        patterns_accuse_vide = [
            r"bien\s+(?:re[cç]u|pris\s+en\s+compte)",
            r"accus[eé]\s+de\s+r[eé]ception",
            r"transmis\s+[àa]\s+(?:nos\s+)?[eé]quipes",
            r"votre\s+demande\s+a\s+[eé]t[eé]\s+(?:prise?|transmise?)",
            r"pris\s+en\s+charge\s+(?:par\s+nos\s+[eé]quipes)?$",
            r"nous\s+avons\s+bien\s+(?:re[cç]u|enregistr[eé])",
        ]
        est_accuse_vide = any(re.search(p, texte_lower) for p in patterns_accuse_vide)
        # GOELAND avec info concrete => SIGNIFICATIF
        # GOELAND avec juste accuse reception => NON_SIGNIFICATIF
        return "NON_SIGNIFICATIF" if est_accuse_vide else "SIGNIFICATIF"

    # ------------------------------------------------------------------
    # CAS 2 : BOT CATOP — retour automatique post-ROI
    # CATOP recupere les comptes-rendus ROI => toujours significatif
    # ------------------------------------------------------------------
    if acteur_type == "BOT_CATOP":
        return "SIGNIFICATIF"

    # ------------------------------------------------------------------
    # CAS 3 : Bots OC internes (AGIR, etc.) — jamais significatif OI
    # Ces bots traitent le process OC, pas OI
    # ------------------------------------------------------------------
    if acteur_type in ("BOT_OC", "BOT_TP", "BOT_FOURNISSEUR", "BOT_AUTRE"):
        return "NEUTRE"

    # ------------------------------------------------------------------
    # CAS 4 : Humain OI ou Humain OC — analyser le contenu du texte
    # ------------------------------------------------------------------

    # --- PATTERNS SIGNIFICATIFS (info concrete qui fait avancer) ---
    # Regroupe par type d'information pour faciliter la maintenance
    for pattern in PATTERNS_SIGNIFICATIF_OI:
        if re.search(pattern, texte_lower):
            return "SIGNIFICATIF"

    # --- PATTERNS NON-SIGNIFICATIFS (stagnation / relance sans retour) ---
    for pattern in PATTERNS_NON_SIGNIFICATIF_OI:
        if re.search(pattern, texte_lower):
            return "NON_SIGNIFICATIF"

    # ------------------------------------------------------------------
    # CAS 5 : Ni l'un ni l'autre => NEUTRE
    # (commentaire interne OC sans lien explicite avec process OI)
    # ------------------------------------------------------------------
    return "NEUTRE"


def detecter_dpr(texte):
    """
    Detecte si un commentaire mentionne une DPR et si elle est depassee.

    Returns:
        dict {
          has_dpr       : bool,
          dpr_depassee  : bool ou None (None = date non parseable),
          dpr_text      : str extrait brut
        }
    """
    if not isinstance(texte, str) or not texte:
        return {"has_dpr": False, "dpr_depassee": None, "dpr_text": ""}

    texte_lower = texte.lower()

    patterns_dpr = [
        r"dpr\s*(?:du|au|:|\s*=\s*|\s+)(\d{1,2}[/\-\.]\d{1,2}(?:[/\-\.]\d{2,4})?)",
        r"date\s+pr[eé]visionnelle[^:]*:\s*(\d{1,2}[/\-\.]\d{1,2}(?:[/\-\.]\d{2,4})?)",
        r"pr[eé]vu\s+(?:le|au|pour)\s+(?:le\s+)?(\d{1,2}[/\-\.]\d{1,2}(?:[/\-\.]\d{2,4})?)",
        r"avant\s+le\s+(\d{1,2}[/\-\.]\d{1,2}(?:[/\-\.]\d{2,4})?)",
        r"intervention\s+pr[eé]vue\s+(?:le\s+)?(\d{1,2}[/\-\.]\d{1,2}(?:[/\-\.]\d{2,4})?)",
    ]

    # Essayer de trouver DPR avec date
    for pat in patterns_dpr:
        m = re.search(pat, texte_lower)
        if m:
            dpr_text = texte[max(0, m.start()-5):min(len(texte), m.end()+10)].strip()
            date_str = m.group(1)
            try:
                parts = re.split(r"[/\-\.]", date_str)
                jour, mois = int(parts[0]), int(parts[1])
                annee = int(parts[2]) if len(parts) > 2 else datetime.now().year
                if annee < 100:
                    annee += 2000
                dpr_date = datetime(annee, mois, jour)
                dpr_depassee = dpr_date.date() < datetime.now().date()
                return {"has_dpr": True, "dpr_depassee": dpr_depassee, "dpr_text": dpr_text}
            except (ValueError, TypeError, IndexError):
                return {"has_dpr": True, "dpr_depassee": None, "dpr_text": dpr_text}

    # DPR mentionnee sans date parseable
    mention_dpr = any(kw in texte_lower for kw in [
        "dpr", "date previsionnelle", "date de retablissement",
        "date provisoire", "delai previsionnel"
    ])
    if mention_dpr:
        idx = texte_lower.find("dpr")
        dpr_text = texte[max(0, idx-5):min(len(texte), idx+50)].strip()
        return {"has_dpr": True, "dpr_depassee": None, "dpr_text": dpr_text}

    return {"has_dpr": False, "dpr_depassee": None, "dpr_text": ""}


# =============================================================================
# DETECTION EVENEMENTS STANDARD
# =============================================================================

def detecter_evenements_texte(texte):
    if not isinstance(texte, str) or not texte:
        return []
    texte_lower = texte.lower()
    evenements = []
    for event_type, patterns in PATTERNS_EVENEMENTS.items():
        for pattern in patterns:
            if re.search(pattern, texte_lower):
                evenements.append(event_type)
                break
    return evenements


def detecter_evenement_acteur(acteur_type, entite):
    evenements = []
    if acteur_type == "BOT_OI":
        evenements.append("REPONSE_OI")
    elif acteur_type == "BOT_TP":
        evenements.append("REPONSE_TP")
    elif acteur_type == "BOT_CATOP":
        evenements.append("ROI_AUTO_CATOP")
    elif acteur_type == "BOT_FOURNISSEUR":
        evenements.append("REPONSE_FOURNISSEUR")
    return evenements


def detecter_relais_agir(df_ticket):
    indices_relais = []
    for i in range(len(df_ticket) - 1):
        row = df_ticket.iloc[i]
        next_row = df_ticket.iloc[i + 1]
        if row["acteur_type"] == "HUMAIN_OC" and not row["is_bot"]:
            if next_row["acteur_type"] == "BOT_OC":
                delta = (next_row["date"] - row["date"]).total_seconds()
                if 0 <= delta < 300:
                    indices_relais.append(i)
    return indices_relais


# =============================================================================
# EXTRACTION COMPLETE POUR UN TICKET
# =============================================================================

def extraire_evenements_ticket(df_ticket):
    """
    Transforme les commentaires d'un ticket en evenements structures.

    NOUVEAU par rapport a l'ancienne version :
      - Chaque ligne porte maintenant les flags :
          significatif_oi  : bool - ce commentaire avance-t-il le dossier OI ?
          non_sig_oi       : bool - c'est une relance/attente sans information
          has_dpr          : bool - une DPR est mentionnee
          dpr_depassee     : bool|None - la DPR est-elle depassee ?
          dpr_text         : str  - extrait brut de la DPR
      - Tous les commentaires sont enregistres (meme sans evenement)
        via le type "COMMENTAIRE_SIMPLE" pour permettre le calcul des
        silences significatifs dans 04_aggregation.py
    """
    df_ticket = df_ticket.sort_values("date").reset_index(drop=True)
    evenements = []
    indices_relais = detecter_relais_agir(df_ticket)

    for i, row in df_ticket.iterrows():
        evts_texte = detecter_evenements_texte(row["texte_clean"])
        evts_acteur = detecter_evenement_acteur(
            row["acteur_type"], row.get("entite", "")
        )
        types_evt = set(evts_texte + evts_acteur)

        # Calcul de la significativite OI
        sig = evaluer_significativite_oi(row["texte_clean"], row["acteur_type"])
        dpr_info = detecter_dpr(row["texte_clean"])

        # Si aucun evenement metier specifique, enregistrer comme COMMENTAIRE_SIMPLE
        # => necessaire pour calculer les silences dans 04_aggregation.py
        if not types_evt:
            types_evt = {"COMMENTAIRE_SIMPLE"}

        for evt_type in types_evt:
            is_relay = (evt_type == "SORTIE_OI" and i in indices_relais)
            evenements.append({
                "ticket_id":        row["ticket_id"],
                "idx_commentaire":  i,
                "date":             row["date"],
                "type_evenement":   evt_type,
                "auteur":           row["auteur"],
                "acteur_type":      row["acteur_type"],
                "entite":           row.get("entite", ""),
                "relais_agir":      is_relay,
                "texte_source":     str(row["texte_clean"])[:200],
                # Nouveaux flags pour la regle MSV OI
                "significatif_oi":  sig == "SIGNIFICATIF",
                "non_sig_oi":       sig == "NON_SIGNIFICATIF",
                "has_dpr":          dpr_info["has_dpr"],
                "dpr_depassee":     dpr_info["dpr_depassee"],
                "dpr_text":         dpr_info["dpr_text"],
            })

    return evenements


# =============================================================================
# PIPELINE
# =============================================================================

def extraire_tous_evenements(input_path, output_path):
    print("=" * 70)
    print("EXTRACTION D'EVENEMENTS METIER (VERSION CORRIGEE)")
    print("=" * 70)

    print(f"[1/3] Chargement {input_path}")
    df = pd.read_parquet(input_path)
    print(f"      {len(df):,} commentaires, {df['ticket_id'].nunique():,} tickets")

    print("[2/3] Extraction par ticket...")
    all_events = []
    for ticket_id, group in df.groupby("ticket_id"):
        events = extraire_evenements_ticket(group)
        all_events.extend(events)

    df_events = pd.DataFrame(all_events)

    if len(df_events) == 0:
        print("      Aucun evenement detecte !")
        return df_events

    print(f"\n      Repartition des evenements :")
    stats = df_events["type_evenement"].value_counts()
    for evt_type, count in stats.head(20).items():
        print(f"        {evt_type:30s} : {count:>8,}")

    nb_sig = df_events["significatif_oi"].sum()
    nb_non_sig = df_events["non_sig_oi"].sum()
    nb_dpr = df_events["has_dpr"].sum()
    nb_dpr_ok    = df_events[df_events["dpr_depassee"] == False].shape[0]
    nb_dpr_depas = df_events[df_events["dpr_depassee"] == True].shape[0]
    print(f"\n      Commentaires SIGNIFICATIFS OI      : {nb_sig:,}")
    print(f"      Commentaires NON-SIGNIFICATIFS OI  : {nb_non_sig:,}")
    print(f"      Commentaires avec DPR              : {nb_dpr:,}")
    print(f"        dont DPR non depassee            : {nb_dpr_ok:,}")
    print(f"        dont DPR depassee                : {nb_dpr_depas:,}")
    print(f"      Relais AGIR detectes               : {df_events['relais_agir'].sum():,}")

    print(f"\n[3/3] Sauvegarde {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_events.to_parquet(output_path, compression="snappy", index=False)

    print("=" * 70)
    print(f"TERMINE : {len(df_events):,} evenements extraits")
    print(f"  Moyenne : {len(df_events)/df['ticket_id'].nunique():.1f} evt/ticket")
    print("=" * 70)
    return df_events


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="data/01_commentaires_clean.parquet")
    parser.add_argument("--output", "-o", default="data/02_events.parquet")
    args = parser.parse_args()
    extraire_tous_evenements(args.input, args.output)