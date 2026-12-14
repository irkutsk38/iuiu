import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score,
                             classification_report)
from typing import Tuple
import config

class PathogenicityClassifier:
    """Классификатор патогенности на базе Random Forest."""

    def __init__(self, cfg: config.MLConfig = config.config.ml):
        self.cfg = cfg
        self.model = RandomForestClassifier(
            n_estimators=cfg.N_ESTIMATORS,
            max_depth=cfg.MAX_DEPTH,                  # защита от переобучения
            min_samples_leaf=cfg.MIN_SAMPLES_LEAF,    # защита от переобучения
            min_samples_split=cfg.MIN_SAMPLES_SPLIT,  # защита от переобучения
            max_features=cfg.MAX_FEATURES,            # случайность признаков
            class_weight=cfg.CLASS_WEIGHT,            # балансировка классов
            random_state=cfg.RANDOM_STATE,
            n_jobs=-1
        )
        self.feature_names_ = None
        self.cv_scores_ = None
        self.metrics_ = None

    # ---------- Обучение и валидация ----------
    def train(self, X: pd.DataFrame, y: np.ndarray) -> dict:
        """
        Обучение модели с k-fold кросс-валидацией
        и расчётом метрик качества.
        """
        self.feature_names_ = list(X.columns)
        cv = StratifiedKFold(n_splits=self.cfg.CV_FOLDS,
                             shuffle=True,
                             random_state=self.cfg.RANDOM_STATE)

        # Кросс-валидация (защита от переобучения)
        self.cv_scores_ = cross_val_score(self.model, X, y,
                                          cv=cv, scoring="roc_auc")

        # Финальное обучение на всей выборке
        self.model.fit(X, y)
        y_pred = self.model.predict(X)

        # Метрики качества
        self.metrics_ = {
            "accuracy":  accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall":    recall_score(y, y_pred, zero_division=0),
            "f1":        f1_score(y, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
            "cv_auc_mean": float(self.cv_scores_.mean()),
            "cv_auc_std":  float(self.cv_scores_.std()),
            "report": classification_report(y, y_pred, output_dict=True)
        }
        return self.metrics_

    # ---------- Предсказание ----------
    def predict_probabilities(self, X: pd.DataFrame) -> np.ndarray:
        """Вероятность патогенности для каждого варианта."""
        return self.model.predict_proba(X)[:, 1]

    def filter_candidates(self, df: pd.DataFrame,
                          prob_col: str = "pathogenic_prob") -> pd.DataFrame:
        """Отсев доброкачественных вариантов по порогу."""
        thr = self.cfg.PATHOGENIC_PROB_THRESHOLD
        candidates = df[df[prob_col] >= thr].copy()
        candidates = candidates.sort_values(prob_col, ascending=False)
        return candidates

    # ---------- Интерпретируемость ----------
    def feature_importance(self) -> pd.DataFrame:
        """
        Важность признаков (feature importance).
        Позволяет врачу понять, какие факторы влияют на решение.
        """
        if self.feature_names_ is None:
            raise RuntimeError("Модель ещё не обучена.")
        imp = pd.DataFrame({
            "feature": self.feature_names_,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)
        return imp

    def get_metrics(self) -> dict:
        return self.metrics_ or {}