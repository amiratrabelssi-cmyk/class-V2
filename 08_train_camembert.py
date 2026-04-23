"""
=============================================================================
SCRIPT 08 - FINE-TUNING CAMEMBERT (MODELE AVANCE, GPU)
=============================================================================
INPUT  : train.parquet / val.parquet / test.parquet
OUTPUT : modele fine-tune + metriques

POURQUOI CAMEMBERT ?
  - Modele BERT pre-entraine sur le francais
  - Capture le contexte semantique des commentaires
  - Superieur a TF-IDF pour le texte complexe
  - Fine-tuning rapide sur GPU (30-60 min sur V100/A100)

LIBRAIRIES :
  pip install transformers torch datasets accelerate

TECHNIQUES UTILISEES :
  - Focal Loss : attenue l'effet des classes desequilibrees
  - FP16 mixed precision : accelerer sur GPU modernes
  - Concatenation BERT embeddings + features numeriques (hybrid model)
  - Early stopping sur F1-macro validation

CIBLES :
  F1-weighted >= 0.90, F1-macro >= 0.82
=============================================================================
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        CamembertTokenizer, CamembertModel,
        get_linear_schedule_with_warmup
    )
    from torch.optim import AdamW
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch/transformers non installes.")
    print("Installer : pip install torch transformers datasets")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix,
    cohen_kappa_score, accuracy_score
)


# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    "model_name": "camembert-base",
    "max_length": 512,
    "batch_size": 16,
    "epochs": 4,
    "learning_rate": 2e-5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "dropout": 0.3,
    "use_focal_loss": True,
    "focal_gamma": 2.0,
    "fp16": True,
}


# =============================================================================
# FOCAL LOSS (pour classes desequilibrees)
# =============================================================================

class FocalLoss(nn.Module):
    """Focal Loss : donne plus de poids aux exemples mal classes."""

    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets,
                                               weight=self.alpha,
                                               reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# =============================================================================
# DATASET PYTORCH
# =============================================================================

class TicketDataset(Dataset):
    def __init__(self, textes, num_features, labels, tokenizer, max_length=512):
        self.textes = textes
        self.num_features = num_features
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.textes[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "num_features": torch.tensor(self.num_features[idx], dtype=torch.float32),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# =============================================================================
# MODELE HYBRIDE : CamemBERT + features numeriques
# =============================================================================

class CamembertHybrid(nn.Module):
    """
    Modele hybride :
      - CamemBERT encode le texte -> vecteur 768 dim
      - Concatenation avec les features numeriques (~70 dim)
      - MLP final pour la classification

    Avantage : combine la puissance semantique de BERT avec les regles metier.
    """

    def __init__(self, model_name, n_numeric, n_classes, dropout=0.3):
        super().__init__()
        self.bert = CamembertModel.from_pretrained(model_name)
        bert_dim = self.bert.config.hidden_size  # 768 pour camembert-base

        # Bloc features numeriques
        self.num_encoder = nn.Sequential(
            nn.Linear(n_numeric, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        # Classifier final
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(bert_dim + 64, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, input_ids, attention_mask, num_features):
        # BERT : [CLS] token representation
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = bert_out.last_hidden_state[:, 0, :]  # [CLS]

        # Features numeriques
        num_encoded = self.num_encoder(num_features)

        # Fusion
        combined = torch.cat([pooled, num_encoded], dim=1)
        logits = self.classifier(combined)
        return logits


# =============================================================================
# BOUCLE D'ENTRAINEMENT
# =============================================================================

def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device, scaler=None):
    model.train()
    total_loss = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        num_features = batch["num_features"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        # ❌ NO AMP ON CPU
        logits = model(input_ids, attention_mask, num_features)
        loss = loss_fn(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        num_features = batch["num_features"].to(device)

        logits = model(input_ids, attention_mask, num_features)
        preds = logits.argmax(dim=-1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(batch["labels"].numpy())

    return np.array(all_preds), np.array(all_labels)


# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================

NUMERIC_FEATURES = [
    "duree_jours", "duree_jours_ouvres", "age_ticket_jours",
    "duree_moy_entre_com_h", "duree_max_silence_h",
    "nb_commentaires", "nb_com_interne", "nb_com_client", "nb_com_systeme",
    "nb_com_gpc", "nb_com_bot", "nb_com_human", "ratio_bot_human",
    "nb_actions_agir", "nb_actions_goeland", "nb_actions_catop",
    "nb_actions_pritp1", "nb_auteurs_uniques", "nb_entites_uniques",
    "nb_changements_entite",
    "nb_pms", "nb_roi", "nb_ros", "nb_exf", "nb_def", "nb_tso", "nb_jso",
    "nb_reiterations", "nb_sorties_oi", "nb_reponses_oi",
    "nb_sorties_oi_sans_reponse", "max_delai_oi_jo",
    "jours_ouvres_depuis_derniere_sortie_oi",
    "flag_msurvey_oi_declenchable", "flag_msurvey_oi_7j",
    "flag_msurvey_tp_declenchable",
    "flag_ko_oi", "flag_ko_tp", "flag_ko_ipsite",
    "nb_mention_fournisseur", "flag_fournisseur",
    "has_ticket_supporte", "has_ref_tiers", "flag_snosu8_actif",
    "flag_svt_instance_longue", "flag_svt_multi_reiterant",
    "flag_svt_silence_prolonge", "flag_svt_beaucoup_handoffs",
]


def main(splits_dir, output_dir):
    if not TORCH_AVAILABLE:
        print("Pytorch non disponible.")
        return

    splits_dir = Path(splits_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"FINE-TUNING CAMEMBERT (device={torch.cuda.is_available() and 'GPU' or 'CPU'})")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Charger les donnees
    df_train = pd.read_parquet(splits_dir / "train.parquet")
    df_val = pd.read_parquet(splits_dir / "val.parquet")
    df_test = pd.read_parquet(splits_dir / "test.parquet")

    # Features numeriques existantes
    num_cols = [c for c in NUMERIC_FEATURES if c in df_train.columns]
    print(f"  {len(num_cols)} features numeriques")

    for df in [df_train, df_val, df_test]:
        df["texte_complet"] = df["texte_complet"].fillna("").astype(str)
        for c in num_cols:
            df[c] = df[c].fillna(0).astype(float)

    # Scaler
    scaler_num = StandardScaler()
    X_train_num = scaler_num.fit_transform(df_train[num_cols].values)
    X_val_num = scaler_num.transform(df_val[num_cols].values)
    X_test_num = scaler_num.transform(df_test[num_cols].values)

    # Labels
    le = LabelEncoder()
    y_train = le.fit_transform(df_train["label_classe"])
    y_val = le.transform(df_val["label_classe"])
    y_test = le.transform(df_test["label_classe"])
    n_classes = len(le.classes_)
    print(f"  Classes : {list(le.classes_)}")

    # Class weights (focal loss)
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.arange(n_classes), y=y_train)
    alpha = torch.tensor(cw, dtype=torch.float32).to(device)

    # Tokenizer
    print(f"\n  Chargement tokenizer {CONFIG['model_name']}...")
    tokenizer = CamembertTokenizer.from_pretrained(CONFIG["model_name"])

    # Datasets
    ds_train = TicketDataset(
        df_train["texte_complet"].tolist(), X_train_num, y_train,
        tokenizer, CONFIG["max_length"]
    )
    ds_val = TicketDataset(
        df_val["texte_complet"].tolist(), X_val_num, y_val,
        tokenizer, CONFIG["max_length"]
    )
    ds_test = TicketDataset(
        df_test["texte_complet"].tolist(), X_test_num, y_test,
        tokenizer, CONFIG["max_length"]
    )

    train_loader = DataLoader(ds_train, batch_size=CONFIG["batch_size"],
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(ds_val, batch_size=CONFIG["batch_size"],
                            shuffle=False, num_workers=2)
    test_loader = DataLoader(ds_test, batch_size=CONFIG["batch_size"],
                             shuffle=False, num_workers=2)

    # Modele
    print("  Creation modele hybride CamemBERT + numeriques...")
    model = CamembertHybrid(CONFIG["model_name"], len(num_cols),
                             n_classes, CONFIG["dropout"]).to(device)

    # Loss
    if CONFIG["use_focal_loss"]:
        loss_fn = FocalLoss(alpha=alpha, gamma=CONFIG["focal_gamma"])
    else:
        loss_fn = nn.CrossEntropyLoss(weight=alpha)

    # Optimizer
    optimizer = AdamW(model.parameters(),
                      lr=CONFIG["learning_rate"],
                      weight_decay=CONFIG["weight_decay"])

    # Scheduler
    total_steps = len(train_loader) * CONFIG["epochs"]
    warmup_steps = int(total_steps * CONFIG["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # FP16
    fp16_scaler = torch.cuda.amp.GradScaler() if (CONFIG["fp16"] and device.type == "cuda") else None

    # Entrainement
    best_f1 = 0
    for epoch in range(1, CONFIG["epochs"] + 1):
        print(f"\n--- Epoch {epoch}/{CONFIG['epochs']} ---")
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                      loss_fn, device, fp16_scaler)
        preds_val, labels_val = evaluate(model, val_loader, device)
        f1_macro_val = f1_score(labels_val, preds_val, average="macro")
        f1_weighted_val = f1_score(labels_val, preds_val, average="weighted")

        print(f"  Loss train    : {train_loss:.4f}")
        print(f"  F1 macro val  : {f1_macro_val:.4f}")
        print(f"  F1 weighted   : {f1_weighted_val:.4f}")

        if f1_macro_val > best_f1:
            best_f1 = f1_macro_val
            torch.save(model.state_dict(), output_dir / "model_camembert_best.pt")
            print(f"  [BEST] Modele sauvegarde")

    # Evaluation sur test
    print("\n[Evaluation sur TEST]")
    model.load_state_dict(torch.load(output_dir / "model_camembert_best.pt"))
    preds_test, labels_test = evaluate(model, test_loader, device)

    print(classification_report(labels_test, preds_test,
                                  target_names=le.classes_, zero_division=0))

    metrics = {
        "accuracy": float(accuracy_score(labels_test, preds_test)),
        "f1_weighted": float(f1_score(labels_test, preds_test, average="weighted")),
        "f1_macro": float(f1_score(labels_test, preds_test, average="macro")),
        "cohen_kappa": float(cohen_kappa_score(labels_test, preds_test)),
        "classes": list(le.classes_),
        "confusion_matrix": confusion_matrix(labels_test, preds_test).tolist(),
    }

    with open(output_dir / "metrics_camembert.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Sauvegarder le scaler et label encoder
    import pickle
    with open(output_dir / "preprocessors.pkl", "wb") as f:
        pickle.dump({
            "scaler": scaler_num,
            "label_encoder": le,
            "num_cols": num_cols,
            "tokenizer_name": CONFIG["model_name"],
        }, f)

    print(f"\n  Modele     : {output_dir / 'model_camembert_best.pt'}")
    print(f"  Metriques  : {output_dir / 'metrics_camembert.json'}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--output", default="models/camembert")
    args = parser.parse_args()

    main(args.splits, args.output)
