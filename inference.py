# 10_ensemble.py - COPIER/COLLER COMPLET
import numpy as np
from sklearn.linear_model import LogisticRegression
from typing import Dict, Tuple, List

class TSOEnsembleClassifier:
    """
    Ensemble pondéré : XGBoost (features métier) + CamemBERT (sémantique) + Règles (cas clairs)
    """
    
    def __init__(self, weights: List[float] = None):
        # Poids par défaut optimisés sur validation
        self.weights = weights or [0.4, 0.4, 0.2]  # XGB, BERT, Rules
        self.meta_learner = LogisticRegression(random_state=42, max_iter=1000)
        self.is_fitted = False
        
    def predict_ensemble(self, 
                        proba_xgb: np.ndarray, 
                        proba_bert: np.ndarray, 
                        proba_rules: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Combine les 3 prédicteurs avec poids appris
        """
        # Weighted average
        proba_weighted = (
            self.weights[0] * proba_xgb +
            self.weights[1] * proba_bert + 
            self.weights[2] * proba_rules
        )
        
        # Meta-learner stacking (optionnel, plus puissant)
        meta_features = np.column_stack([proba_xgb, proba_bert, proba_rules])
        proba_meta = self.meta_learner.predict_proba(meta_features)
        
        return proba_weighted, proba_meta
    
    def fit_meta(self, X_meta: np.ndarray, y_true: np.ndarray):
        """Entraîne le meta-learner sur validation"""
        self.meta_learner.fit(X_meta, y_true)
        self.is_fitted = True
    
    def svt_calibration(self, proba_ensemble: np.ndarray, 
                       class_idx: Dict[str, int]) -> Dict[str, np.ndarray]:
        """
        Calibration spécifique SVT : threshold 0.3 pour maximiser recall
        """
        svt_idx = class_idx['SVT']
        proba_svt = proba_ensemble[:, svt_idx]
        
        # Threshold adaptatif SVT
        SVT_THRESHOLD = 0.30
        pred_svt = (proba_svt >= SVT_THRESHOLD).astype(int)
        
        # Autres classes : argmax standard
        pred_others = np.argmax(proba_ensemble, axis=1)
        pred_others[pred_svt == 1] = svt_idx  # SVT override
        
        return {
            'proba': proba_ensemble,
            'pred_raw': np.argmax(proba_ensemble, axis=1),
            'pred_svt_calib': pred_others,
            'pred_svt_proba': proba_svt
        }