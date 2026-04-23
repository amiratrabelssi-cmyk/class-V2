"""
=============================================================================
SCRIPT 01 - CONSTANTES METIER TSO
=============================================================================
Centralise TOUTES les regles metier extraites des documents officiels :
  - Guide d'escalade PILTSO V4 (10/04/2026)
  - Criteres SVT FTTH (equipe TSO-CEC et CA GP)
  - Vos explications metier

POURQUOI UN MODULE SEPARE ?
  - Source unique de verite pour les regles
  - Modification facile sans toucher au pipeline
  - Documentation vivante du metier
=============================================================================
"""

# =============================================================================
# ACTEURS ET BOTS (identifies lors de nos echanges)
# =============================================================================

BOTS = {
    "AGIR": "Bot OC (notre cote) - automatise le traitement TSO",
    "GOELAND": "Bot OI - repond au nom de l'Operateur Infrastructure",
    "CATOP": "Bot qui recupere automatiquement les ROI apres intervention OI",
    "Bat-Bf": "Bot de cloture automatique",
    "Oceane-Bf": "Bot Oceane",
    "PRITP1": "Teleperformance",
    "SCOT": "Bot fournisseur",
}

# Patterns a reconnaitre dans la colonne "Auteur" pour classifier bot/humain
BOT_PATTERNS = [
    "AGIR", "GOELAND", "CATOP", "Bat-", "Oceane-",
    "Robot", "PRITP1", "SCOT", "PEYTP", "API by", "SELSAV", "SELFCARE",
]

# Entites importantes dans la colonne "Entite"
ENTITES_CLES = {
    "SNOSU8": "EDS permettant AGIR (cote OC)",
    "PRITP1": "Teleperformance (bot)",
    "PEYTP3": "Teleperformance (EDS)",
    "V360": "Vue 360 Supervision",
    "AT HOME": "AT Home Selfcare",
    "ACCUEIL SAV": "Service Client",
    "UCI": "Pilotes d'Operation",
    "USC": "Service Client Unique",
    "EIC": "Equipe Intervention Clients",
    "PERF": "Superviseur Reseau",
}


# =============================================================================
# CODES D'INTERVENTION (vos notes de formation)
# =============================================================================

CODES_INTERVENTION = {
    "PMS": "Premier Rendez-vous (1re intervention technique)",
    "ROI": "Rendez-vous Operateur Infrastructure (apres PMS)",
    "ROS": "ROI Sans presence du client",
    "EXF": "Expertise contradictoire (OC dit KO, OI dit OK)",
    "RMS": "RDV avec code de dechage PM/PB",
}

CODES_CLOTURE = {
    "DEF": "Defaut repare (intervention OK)",
    "JSO": "Echec cote OC",
    "TSO": "Transfert Service Optique (responsabilite OI)",
    "KOIPSITE": "Echec IPSITE",
}


# =============================================================================
# 9 MOTIFS KO POUR M_SURVEY
# =============================================================================

MOTIFS_KO = {
    "KO_OI": {
        "description": "Bloque cote Operateur Infrastructure",
        "keywords": ["oi ko", "oi non resolu", "echec oi",
                     "operateur infrastructure ko", "pas de retour oi"],
    },
    "KO_TP": {
        "description": "Bloque cote Teleperformance",
        "keywords": ["tp ko", "teleperformance ko", "pritp1 ko", "peytp ko"],
    },
    "KO_IPSITE": {
        "description": "Erreur IPSITE",
        "keywords": ["ipsite", "erreur ipsite", "koipsite"],
    },
    "KO_RDV_CLIENT": {
        "description": "Client non joignable / RDV manque",
        "keywords": ["rdv client manque", "client non joignable",
                     "client absent", "pas de reponse client"],
    },
    "KO_PM_PBO": {
        "description": "Probleme PM / PBO",
        "keywords": ["pm ko", "pbo ko", "point de mutualisation"],
    },
    "KO_FIBRE": {
        "description": "Fibre coupee / dommage reseau",
        "keywords": ["fibre coupee", "fibre sectionnee", "dommage reseau",
                     "cable coupe"],
    },
    "KO_ACTIVATION": {
        "description": "Activation echouee",
        "keywords": ["activation ko", "tso activation", "echec activation"],
    },
    "KO_SIGNAL": {
        "description": "Pas de signal / affaiblissement",
        "keywords": ["signal ko", "pas de signal", "affaiblissement"],
    },
    "KO_AUTRE": {
        "description": "Autres motifs",
        "keywords": ["motif inconnu", "autre escalade"],
    },
}


# =============================================================================
# REGLES M_SURVEY (Guide PILTSO V4 officiel)
# =============================================================================

REGLE_MSURVEY_OI = {
    "description": "Escalade vers l'OI (choix 9 du formulaire M_Survey)",
    "prerequis_tous_vrais": {
        "eds_snosu8_actif": True,
        "ticket_supporte_actif": True,
        "ref_tiers_presente": True,
    },
    "declencheurs_OU": [
        {"nom": "DPR_DEPASSEE",
         "condition": "dpr_depassement_jours > 3"},
        {"nom": "OI_ACTIF_SANS_DPR",
         "condition": "jours_depuis_activation_oi > 15 ET dpr_communiquee == False"},
        {"nom": "EXPERTISE_SANS_REPONSE",
         "condition": "heures_depuis_proposition_expertise > 48"},
        {"nom": "COMM_SORTANT_EN_ATTENTE",
         "condition": "jours_depuis_comm_sortant_oi > 5 ET age_ticket_jours > 15"},
    ],
}

REGLE_MSURVEY_AGIR = {
    "description": "Escalade suite echec AGIR (choix 8 du formulaire M_Survey)",
    "prerequis": {"eds_snosu8_actif": True},
    "declencheurs_OU": [
        {"nom": "SNOSU8_SANS_REF_NI_COMM",
         "condition": "jours_snosu8_actif_sans_ref_ni_comm > 3"},
        {"nom": "COMM_CHARTE_NON_PRIS",
         "condition": "heures_depuis_comm_charte > 4 ET non_pris_en_compte"},
        {"nom": "SNOSU8_POST_ROI_INACTIF",
         "condition": "jours_snosu8_post_retour_oi > 2"},
        {"nom": "CLOTURE_TSO_SANS_REACTIVATION",
         "condition": "jours_depuis_cloture_tso_sans_activation_oi > 2"},
        {"nom": "RETOUR_OI_SANS_ROI",
         "condition": "heures_depuis_retour_oi > 48 ET pas_de_roi"},
    ],
}

REGLE_MSURVEY_TP = {
    "description": "Escalade Teleperformance (choix 6 - KOIPSITE ROI - PRITP1)",
    "prerequis_ET": [
        {"nom": "PRITP1_ACTIF_3J", "condition": "jours_pritp1_actif > 3"},
        {"nom": "AUCUNE_ACTION_3J", "condition": "jours_sans_action > 3"},
    ],
    "alternatives_KOIPSITE_OU": [
        "ticket_non_transfere_suite_roi",
        "roi_non_prise_sans_raison",
        "date_suivi_depassee_72h",
        "instance_longue_sans_comm_charte_type_alea",
    ],
    "note_importante": "KO IPSITE : OI activable seulement 72h apres cloture commande",
}

REGLE_MSURVEY_CABL = {
    "description": "Escalade vers CA BL (choix 10)",
    "declencheurs": [
        {"nom": "CA_ACTIVEE_LONGTEMPS",
         "condition": "jours_ca_activee > 7"},
    ],
}


# =============================================================================
# REGLES SVT FTTH (criteres officiels equipe TSO-CEC et CA GP)
# =============================================================================

REGLES_SVT = {
    "source": "Equipe TSO-CEC et CA GP",
    "description": "SVT FTTH - intervention specialisee",
    "criteres_OU": [
        {
            "nom": "INSTANCE_LONGUE_90J",
            "description": "Dossier en instance longue > 90 jours (quel que soit l'OI)",
            "condition": "age_ticket_jours > 90",
            "score": 3,
        },
        {
            "nom": "MULTI_REITERANT_MULTI_INTERV",
            "description": "Beaucoup d'interventions sans retablissement definitif, multi-reiterant",
            "condition": "nb_roi >= 3 ET nb_reiterations >= 2",
            "score": 3,
        },
        {
            "nom": "PAS_PROCHAINE_ACTION_VISIBLE",
            "description": "L'operationnel ne voit pas la prochaine action efficace",
            "indicateurs": [
                "silence_prolonge > 14j",
                "derniere_intervention = echec",
                "nb_changements_entite >= 5",
            ],
            "score": 2,
        },
        {
            "nom": "ESCALADE_SANS_VISIBILITE",
            "description": "Dossier en escalade avec peu de visibilite sur prochaine action",
            "indicateurs": [
                "nb_escalades_msurvey >= 2",
                "comm_sortant_sans_reponse > 10j",
            ],
            "score": 2,
        },
    ],
    "score_min_svt": 3,  # au moins 1 critere principal OU 2 indicateurs
}


# =============================================================================
# REGLES RF (Relance Fournisseur - Normandie Jalon 1)
# =============================================================================

FOURNISSEURS = [
    "Axione", "Altice", "Bouygues", "Covage",
    "Orange Concessions", "SFR FTTX", "Kosc",
    "Scot", "Goeland", "Vanes Agglo Numerique", "REVA",
    "Constructel",
]

REGLES_RF = {
    "scope": "Normandie (Jalon 1)",
    "description": "Relance fournisseur automatique",
    "criteres_ET": [
        {"nom": "FOURNISSEUR_PRESENT",
         "condition": "mention_fournisseur == True"},
        {"nom": "DELAI_DEPASSE",
         "condition": "jours_ouvres_depuis_transfert_frs > 5"},
    ],
    "exclusions": ["route_occupee_sfr_xp_fibre"],
}


# =============================================================================
# EXCLUSIONS GLOBALES -> CONSULTANT
# =============================================================================

EXCLUSIONS_GLOBALES = [
    {
        "nom": "ROUTE_OCCUPEE_SFR_XP",
        "keywords": ["route occupee sfr", "xp fibre", "route occupee xp"],
        "action": "CONSULTANT",
    },
    {
        "nom": "OWF_CEGP",
        "keywords": ["owf cegp", "cellule escalade owf", "achat cegp"],
        "action": "CONSULTANT",
    },
    {
        "nom": "DERCO_ACTIF",
        "keywords": ["derco", "derpo", "derangement collectif"],
        "action": "CONSULTANT",
    },
    {
        "nom": "EXF_EN_COURS",
        "keywords": ["expertise en cours", "exf en cours"],
        "action": "CONSULTANT",
    },
]


# =============================================================================
# VOCABULAIRE TSO (preservation lors du nettoyage)
# =============================================================================

VOCABULAIRE_TSO = {
    # Interventions
    "PMS": "Premier Rendez-vous",
    "ROI": "Rendez-vous Operateur Infrastructure",
    "ROS": "ROI Sans client",
    "EXF": "Expertise contradictoire",
    "RMS": "RDV avec code dechage",
    # Clotures
    "DEF": "Defaut repare",
    "JSO": "Echec OC",
    "TSO": "Transfert Service Optique",
    "KOIPSITE": "Echec IPSITE",
    # Dates/etats
    "DPR": "Date Previsionnelle Retablissement",
    "DERCO": "Derangement collectif",
    "DERPO": "Derangement collectif (alternatif)",
    # Infrastructure
    "FTTH": "Fiber To The Home",
    "PTO": "Prise Terminale Optique",
    "ONT": "Optical Network Terminal",
    "PM": "Point de Mutualisation",
    "PB": "Point de Branchement",
    "PBO": "Point de Branchement Optique",
    "NRO": "Noeud de Raccordement Optique",
    # Acteurs
    "OI": "Operateur d'Infrastructure",
    "OC": "Operateur Commercial",
    "AT": "Assistance Technique",
    "USC": "Service Client Unique",
    "UCI": "Pilotes Operation",
    "EIC": "Equipe Intervention Clients",
    "PERF": "Superviseur Reseau",
    "AGIR": "Bot OC",
    "GOELAND": "Bot OI",
    "CATOP": "Bot retour ROI",
    "PRITP1": "Teleperformance",
    "PEYTP3": "EDS TP",
    # Etats systeme
    "SNOSU8": "EDS permettant AGIR",
    "EDS": "Etat Du Systeme",
    # Outils
    "OCAPI": "Outil reservation TD/RDV",
    "CSRTOOLS": "Verification services",
    "IPON": "Outil immeuble",
    "CEGP": "Cellule Escalade Achat",
    "PILTSO": "Pilotage TSO",
}


# =============================================================================
# SEUILS DE CONFIANCE POUR CLASSIFICATION
# =============================================================================

SEUILS_CONFIANCE = {
    "HIGH": {"score_min": 4.0, "gap_min": 1.5},
    "MEDIUM": {"score_min": 2.5, "gap_min": 0.8},
    "LOW": {"score_min": 1.5, "gap_min": 0.3},
    "DEFAULT_CONSULTANT_IF_BELOW": 1.5,
}


# =============================================================================
# LABELS DE SORTIE DU CLASSIFICATEUR
# =============================================================================

CLASSES = {
    "M_SURVEY_OI": 0,
    "M_SURVEY_AGIR": 1,
    "M_SURVEY_TP": 2,
    "M_SURVEY_CABL": 3,
    "SVT": 4,
    "RF": 5,
    "CONSULTANT": 6,
}

CLASSES_INV = {v: k for k, v in CLASSES.items()}

# Mapping vers classes principales (4 classes pour rapport final)
CLASSES_MERGED = {
    "M_SURVEY_OI": "M_SURVEY",
    "M_SURVEY_AGIR": "M_SURVEY",
    "M_SURVEY_TP": "M_SURVEY",
    "M_SURVEY_CABL": "M_SURVEY",
    "SVT": "SVT",
    "RF": "RF",
    "CONSULTANT": "CONSULTANT",
}


if __name__ == "__main__":
    print("Module constantes TSO charge :")
    print(f"  - {len(BOTS)} bots")
    print(f"  - {len(CODES_INTERVENTION)} codes intervention")
    print(f"  - {len(CODES_CLOTURE)} codes cloture")
    print(f"  - {len(MOTIFS_KO)} motifs KO")
    print(f"  - {len(FOURNISSEURS)} fournisseurs")
    print(f"  - {len(VOCABULAIRE_TSO)} termes techniques")
    print(f"  - {len(EXCLUSIONS_GLOBALES)} exclusions globales")
    print(f"  - {len(CLASSES)} classes de sortie (dont 4 sous-types M_Survey)")
