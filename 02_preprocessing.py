"""
=============================================================================
SCRIPT 02 - PREPROCESSING OPTIMISE POUR GROS FICHIERS
=============================================================================
Version optimisee qui charge les Excel avec BEAUCOUP de feuilles tres vite.

Changements par rapport a l'ancienne version :
  - Utilise read_only=True dans openpyxl (5-10x plus rapide)
  - Chargement par batch avec barre de progression + ETA
  - Affichage temps par etape
=============================================================================
"""

import re
import unicodedata
import argparse
import time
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
# CHARGEMENT OPTIMISE
# =============================================================================

def charger_commentaires(filepath):
    """Charge les commentaires avec optimisation pour gros fichiers."""
    filepath = Path(filepath)
    print(f"[1/6] Chargement de {filepath.name}")

    if filepath.suffix == ".json":
        df = pd.read_json(filepath)
        df = df.explode("commentaires")
        comments_df = pd.json_normalize(df["commentaires"])
        df = pd.concat([df.drop(columns=["commentaires"]), comments_df], axis=1)

        return _normaliser_colonnes(df)

    if filepath.suffix == ".parquet":
        df = pd.read_parquet(filepath)
        return _normaliser_colonnes(df)

    # Pour Excel : utiliser openpyxl avec read_only pour acceleration
    from openpyxl import load_workbook
    
    print(f"      Ouverture du fichier (peut prendre 10-30s pour gros fichiers)...")
    t0 = time.time()
    wb = load_workbook(filepath, read_only=True, data_only=True)
    sheets = wb.sheetnames
    print(f"      {len(sheets)} feuille(s) detectees ({time.time()-t0:.1f}s)")

    # FORMAT NOUVEAU : feuille unique "Commentaires"
    if "Commentaires" in sheets and len(sheets) <= 3:
        print(f"      Format NOUVEAU detecte (1 feuille 'Commentaires')")
        wb.close()
        df = pd.read_excel(filepath, sheet_name="Commentaires")
        return _normaliser_colonnes(df)

    # FORMAT ANCIEN : 1 feuille par ticket - LECTURE OPTIMISEE
    print(f"      Format ANCIEN detecte : 1 feuille par ticket")
    print(f"      Lecture optimisee de {len(sheets)} feuilles en cours...")

    t0 = time.time()
    all_rows = []
    n_errors = 0
    n_empty = 0
    
    for i, sheet_name in enumerate(sheets, 1):
        # Progression toutes les 500 feuilles avec ETA
        if i % 500 == 0 or i == len(sheets):
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(sheets) - i) / rate if rate > 0 else 0
            print(f"        {i}/{len(sheets)} feuilles ({rate:.0f}/sec, ETA {eta:.0f}s = {eta/60:.1f}min)")
        
        try:
            ws = wb[sheet_name]
            rows_iter = ws.iter_rows(values_only=True)
            
            # Lire la premiere ligne comme headers
            try:
                headers = next(rows_iter)
            except StopIteration:
                n_empty += 1
                continue
            
            # Lire toutes les lignes de donnees
            data_rows = []
            for row in rows_iter:
                if row and any(cell is not None for cell in row):
                    data_rows.append(row)
            
            if not data_rows:
                n_empty += 1
                continue
            
            # Creer DataFrame
            df_sheet = pd.DataFrame(data_rows, columns=headers)
            df_sheet["numero_ticket"] = str(sheet_name).strip()
            all_rows.append(df_sheet)
            
        except Exception as e:
            n_errors += 1
            if n_errors <= 5:
                print(f"        ATTENTION : feuille '{sheet_name}' illisible ({e})")
    
    wb.close()
    
    if n_errors > 5:
        print(f"      ({n_errors} feuilles ignorees au total)")
    if n_empty > 0:
        print(f"      ({n_empty} feuilles vides ignorees)")

    if not all_rows:
        raise ValueError("Aucune feuille exploitable dans le fichier Excel")

    print(f"      Concatenation de {len(all_rows)} dataframes...")
    t_concat = time.time()
    df = pd.concat(all_rows, ignore_index=True)
    print(f"      Concatenation terminee ({time.time()-t_concat:.1f}s)")
    print(f"      Total : {len(df):,} lignes fusionnees depuis {len(all_rows)} tickets")
    print(f"      Duree totale chargement : {time.time()-t0:.1f}s ({(time.time()-t0)/60:.1f}min)")
    
    return _normaliser_colonnes(df)


def _normaliser_colonnes(df):
    """Uniformise les noms de colonnes entre ancien et nouveau format."""
    rename_map = {
        "numero_ticket": "ticket_id",
        "N\u00b0": "num_comm",
        "Numero": "num_comm",
        "N": "num_comm",
        "Date": "date_str",
        "date": "date_str",
        "Type": "type_comm",
        "type": "type_comm",
        "Op\u00e9ration": "operation",
        "Operation": "operation",
        "operation": "operation",
        "Auteur": "auteur",
        "auteur": "auteur",
        "Entit\u00e9": "entite",
        "Entite": "entite",
        "entite": "entite",
        "Texte du commentaire": "texte",
        "Texte": "texte",
        "texte": "texte",
        "Commentaire": "texte",
    }
    df = df.rename(columns=rename_map)

    required = {"ticket_id", "date_str", "auteur", "texte"}
    missing = required - set(df.columns)
    if missing:
        print(f"\n      ERREUR : colonnes manquantes {missing}")
        print(f"      Colonnes trouvees : {list(df.columns)}")
        raise ValueError(f"Colonnes manquantes : {missing}")

    for col in ["type_comm", "operation", "entite", "texte"]:
        if col in df.columns:
            df[col] = df[col].fillna("")
        else:
            df[col] = ""

    if "num_comm" not in df.columns:
        df["num_comm"] = range(len(df))

    df["ticket_id"] = df["ticket_id"].astype(str).str.strip()
    df = df[df["ticket_id"] != ""].reset_index(drop=True)
    df = df[df["ticket_id"] != "nan"].reset_index(drop=True)

    print(f"      {len(df):,} commentaires, {df['ticket_id'].nunique():,} tickets uniques")
    return df


# =============================================================================
# ANONYMISATION RGPD
# =============================================================================

PATTERNS_RGPD = [
    (r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "[EMAIL]"),
    (r"\b(?:0[1-9](?:[\s.-]?\d{2}){4}|\+33\s?[1-9](?:[\s.-]?\d{2}){4})\b", "[TEL]"),
    (r"\b\d{10,}\b", "[NUM]"),
    (r"https?://[^\s]+", "[URL]"),
    (r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[IP]"),
    (r"\b\d{5}\b", "[CP]"),
]


def anonymiser_texte(texte):
    if not isinstance(texte, str) or not texte:
        return ""
    for pattern, token in PATTERNS_RGPD:
        texte = re.sub(pattern, token, texte)
    return texte


def normaliser_texte(texte):
    if not isinstance(texte, str) or not texte:
        return ""
    texte = unicodedata.normalize("NFKC", texte)
    texte = re.sub(r"\s+", " ", texte).strip()
    return texte


def parser_date(date_val):
    if pd.isna(date_val):
        return pd.NaT
    if isinstance(date_val, pd.Timestamp):
        return date_val
    if isinstance(date_val, str):
        try:
            return pd.to_datetime(date_val, format="%d/%m/%Y %H:%M:%S", errors="coerce")
        except Exception:
            return pd.to_datetime(date_val, errors="coerce", dayfirst=True)
    try:
        return pd.to_datetime(date_val, errors="coerce")
    except Exception:
        return pd.NaT


def classifier_acteur(auteur, entite):
    if not isinstance(auteur, str):
        return "INCONNU"
    a = auteur.upper()
    if "GOELAND" in a:
        return "BOT_OI"
    if "PRITP1" in a or "PEYTP" in a:
        return "BOT_TP"
    if "AGIR" in a:
        return "BOT_OC"
    if "CATOP" in a or "AUTOMATE CATOP" in a:
        return "BOT_CATOP"
    if any(p in a for p in ["BAT-", "BAT-BB", "OCEANE-", "SELSAV", "SELFCARE", "API BY"]):
        return "BOT_AUTRE"
    if "SCOT" in a:
        return "BOT_FOURNISSEUR"
    if "SYSEXT" in a.upper() or "SYST" in a.upper():
        return "BOT_AUTRE"
    if isinstance(entite, str) and "OI" in entite.upper():
        return "HUMAIN_OI"
    return "HUMAIN_OC"


def extraire_ref_ticket_supporte(texte):
    if not isinstance(texte, str):
        return None
    match = re.search(r"\b\d{4}[A-Z]\d{5}\b", texte)
    return match.group(0) if match else None


def detecter_ref_tiers(texte):
    if not isinstance(texte, str):
        return None
    match = re.search(r"\b\d{8}[A-Z]\d{4}\b", texte)
    return match.group(0) if match else None


# =============================================================================
# PIPELINE COMPLET
# =============================================================================

def preprocesser(input_path, output_path):
    print("=" * 70)
    print("PREPROCESSING DES COMMENTAIRES OCEANE (VERSION OPTIMISEE)")
    print("=" * 70)

    df = charger_commentaires(input_path)

    print("[2/6] Anonymisation RGPD...")
    t0 = time.time()
    df["texte_anonyme"] = df["texte"].apply(anonymiser_texte)
    print(f"      Termine ({time.time()-t0:.1f}s)")

    print("[3/6] Normalisation Unicode...")
    t0 = time.time()
    df["texte_clean"] = df["texte_anonyme"].apply(normaliser_texte)
    print(f"      Termine ({time.time()-t0:.1f}s)")

    print("[4/6] Parsing des dates...")
    t0 = time.time()
    df["date"] = df["date_str"].apply(parser_date)
    n_nat = df["date"].isna().sum()
    if n_nat > 0:
        print(f"      Attention : {n_nat} dates non parseables")
    print(f"      Termine ({time.time()-t0:.1f}s)")

    print("[5/6] Classification auteurs (bot/humain/OC/OI/TP)...")
    t0 = time.time()
    df["acteur_type"] = df.apply(
        lambda r: classifier_acteur(r["auteur"], r.get("entite", "")), axis=1
    )
    df["is_bot"] = df["acteur_type"].str.startswith("BOT_")
    print(f"      Termine ({time.time()-t0:.1f}s)")

    print(f"      Repartition acteurs :")
    for acteur, count in df["acteur_type"].value_counts().items():
        print(f"        {acteur:20s} : {count:>8,}")

    print("[6/6] Extraction references (ticket supporte, ref tiers)...")
    t0 = time.time()
    df["ref_ticket_supporte"] = df["texte_clean"].apply(extraire_ref_ticket_supporte)
    df["ref_tiers"] = df["texte_clean"].apply(detecter_ref_tiers)
    print(f"      Termine ({time.time()-t0:.1f}s)")

    df = df.sort_values(["ticket_id", "date"]).reset_index(drop=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="snappy", index=False)

    print("=" * 70)
    print(f"SAUVEGARDE : {output_path}")
    print(f"  - {len(df):,} commentaires traites")
    print(f"  - {df['ticket_id'].nunique():,} tickets uniques")
    print(f"  - {df['is_bot'].sum():,} commentaires de bots ({df['is_bot'].mean()*100:.1f}%)")
    print("=" * 70)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True)
    parser.add_argument("--output", "-o", default="data/01_commentaires_clean.parquet")
    args = parser.parse_args()
    preprocesser(args.input, args.output)