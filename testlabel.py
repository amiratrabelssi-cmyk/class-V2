import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_parquet("data/04_tickets_labeled.parquet")

print("=== DISTRIBUTION DES LABELS ===")
for cls, count in df["label_classe"].value_counts().items():
    pct = count / len(df) * 100
    bar = "█" * int(pct / 2)
    print(f"  {cls:15s} : {count:>5} ({pct:>5.1f}%)  {bar}")

print("\n=== DISTRIBUTION DES CONFIANCES ===")
for conf, count in df["confiance"].value_counts().items():
    pct = count / len(df) * 100
    print(f"  {conf:10s} : {count:>5} ({pct:>5.1f}%)")

print("\n=== ALERTES ===")
# Alerte 1 : SVT trop rare
svt_count = (df["label_classe"] == "SVT").sum()
if svt_count < 50:
    print(f"  ⚠️  SVT très rare : {svt_count} tickets — modèle aura du mal")
else:
    print(f"  ✅ SVT OK : {svt_count} tickets")

# Alerte 2 : Trop de LOW confidence
low_pct = (df["confiance"] == "LOW").mean() * 100
if low_pct > 40:
    print(f"  ⚠️  Trop de LOW confidence : {low_pct:.1f}% — règles à recalibrer")
else:
    print(f"  ✅ Confiance OK : {low_pct:.1f}% LOW")

# Alerte 3 : CONSULTANT trop dominant
consultant_pct = (df["label_classe"] == "CONSULTANT").mean() * 100
if consultant_pct > 60:
    print(f"  ⚠️  CONSULTANT trop dominant : {consultant_pct:.1f}% — vérifier les règles")
else:
    print(f"  ✅ Distribution OK : {consultant_pct:.1f}% CONSULTANT")