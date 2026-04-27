# 11_train_ensemble.py - CŒUR DE L'AMÉLIORATION
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, f1_score
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from inference import TSOEnsembleClassifier
from rules_predictor import RulesPredictor

print("=" * 80)
print("🚀 ENTRAÎNEMENT DE L'ENSEMBLE XGB + BERT + RÈGLES")
print("=" * 80)

def prepare_features(df):
    """Prépare les features numériques pour XGBoost"""
    # Features numériques uniquement (exclut texte_complet)
    num_features = []
    for col in df.columns:
        if col not in ['ticket_id', 'snapshot_date', 'texte_complet', 'texte_*']:
            try:
                num_features.append(df[col].astype(float))
            except:
                pass
    return np.column_stack(num_features)

def train_ensemble():
    # 1. CHARGER DONNÉES
    splits_dir = Path("data/splits")
    train = pd.read_parquet(splits_dir / "train.parquet")
    val   = pd.read_parquet(splits_dir / "val.parquet")
    test  = pd.read_parquet(splits_dir / "test.parquet")
    
    print(f"📊 Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    
    # Label Encoder
    le = LabelEncoder()
    y_train = le.fit_transform(train['label_classe'])
    y_val   = le.transform(val['label_classe'])
    y_test  = le.transform(test['label_classe'])
    
    classes = le.classes_  # ['CONSULTANT', 'M_SURVEY', 'RF', 'SVT']
    print(f"🏷️  Classes : {classes}")
    
    # 2. CHARGER PRÉDICTEURS
    print("\n🔄 Chargement prédicteurs...")
    
    # RÈGLES (weak supervision)
    rules = RulesPredictor()
    proba_rules_train = rules.predict_proba(train)
    proba_rules_val   = rules.predict_proba(val)
    proba_rules_test  = rules.predict_proba(test)
    
    # XGBoost (features numériques)
    X_train_num = prepare_features(train)
    X_val_num   = prepare_features(val)
    X_test_num  = prepare_features(test)
    
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train_num)
    X_val_num   = scaler.transform(X_val_num)
    X_test_num  = scaler.transform(X_test_num)
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1
    )
    xgb_model.fit(X_train_num, y_train)
    
    proba_xgb_train = xgb_model.predict_proba(X_train_num)
    proba_xgb_val   = xgb_model.predict_proba(X_val_num)
    proba_xgb_test  = xgb_model.predict_proba(X_test_num)
    
    # 3. ENSEMBLE
    print("\n🎯 Entraînement de l'ensemble...")
    ensemble = TSOEnsembleClassifier(weights=[0.4, 0.0, 0.6])  # XGB + Rules (pas encore BERT)
    
    # Meta-learner stacking
    X_meta_train = np.column_stack([proba_xgb_train, proba_rules_train])
    X_meta_val   = np.column_stack([proba_xgb_val, proba_rules_val])
    X_meta_test  = np.column_stack([proba_xgb_test, proba_rules_test])
    
    ensemble.fit_meta(X_meta_train, y_train)
    
    # Prédictions finales
    proba_ensemble_test, _ = ensemble.predict_ensemble(
        proba_xgb_test, np.zeros_like(proba_xgb_test), proba_rules_test
    )
    pred_ensemble = ensemble.svt_calibration(proba_ensemble_test, 
                                           {cls:i for i,cls in enumerate(classes)})
    
    # 4. ÉVALUATION
    y_pred = pred_ensemble['pred_svt_calib']
    print("\n📈 RÉSULTATS ENSEMBLE (XGB + Rules) :")
    print(classification_report(y_test, y_pred, target_names=classes))
    
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_svt   = f1_score(y_test, y_pred, average=None)[classes.tolist().index('SVT')]
    print(f"\n🎯 F1 Macro : {f1_macro:.3f} | F1 SVT : {f1_svt:.3f}")
    
    # 5. SAUVEGARDE
    Path("models").mkdir(exist_ok=True)
    joblib.dump({
        'ensemble': ensemble,
        'xgb_model': xgb_model,
        'rules': rules,
        'scaler': scaler,
        'le': le,
        'classes': classes
    }, "models/ensemble_v1.pkl")
    
    print("\n✅ SAUVEGARDÉ : models/ensemble_v1.pkl")
    return ensemble, f1_macro, f1_svt

if __name__ == "__main__":
    train_ensemble()