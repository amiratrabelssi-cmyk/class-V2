# 05b_rules_predictor.py - VERSION AUTO-CRÉATION DOSSIER
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from labellisation import labelliser_ticket

class RulesPredictor:
    """Expose les règles weak supervision comme prédicteur probabiliste"""
    
    def __init__(self):
        self.classes = ['M_SURVEY', 'SVT', 'RF', 'CONSULTANT']
        
    def predict_proba(self, df_features: pd.DataFrame) -> np.ndarray:
        """Retourne proba[4] pour chaque ticket"""
        probs = []
        for _, row in df_features.iterrows():
            labels = labelliser_ticket(row)
            scores = np.array([
                labels['score_m_survey_oi'] + labels['score_m_survey_agir'] + 
                labels['score_m_survey_tp'] + labels['score_m_survey_cabl'],
                labels['score_svt'],
                labels['score_rf'],
                labels['score_consultant']
            ])
            proba = scores / scores.sum()  # Normalisation softmax simple
            probs.append(proba)
        return np.array(probs)
    
    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)  # ← AUTO-CRÉATION
        joblib.dump(self, path)
        print(f"✅ RulesPredictor sauvé : {path}")

# SAUVEGARDER MAINTENANT
if __name__ == "__main__":
    predictor = RulesPredictor()
    predictor.save("models/rules_predictor.pkl")