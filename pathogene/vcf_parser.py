import pandas as pd
import numpy as np
from typing import Optional
import config

class VCFProcessor:
    """Обработчик VCF-файлов с каскадной фильтрацией."""

    def __init__(self,
                 qual_threshold: int = config.config.filter.QUAL_THRESHOLD,
                 dp_threshold: int = config.config.filter.DP_THRESHOLD):
        self.qual_threshold = qual_threshold
        self.dp_threshold = dp_threshold

    def parse_and_filter(self, file_path: str) -> pd.DataFrame:
        """
        Каскад фильтрации:
          1. Чтение файла
          2. Отсев по QUAL < qual_threshold
          3. Отсев по DP < dp_threshold
          4. Валидация формата
        """
        # --- Шаг 1: чтение (имитация cyvcf2 потокового чтения) ---
        raw_df = self._load_vcf(file_path)
        total_before = len(raw_df)

        # --- Шаг 2: фильтр по качеству вызова (Phred) ---
        df = raw_df[raw_df["QUAL"] >= self.qual_threshold].copy()
        qual_filtered = total_before - len(df)

        # --- Шаг 3: фильтр по глубине покрытия ---
        df = df[df["DP"] >= self.dp_threshold].copy()
        dp_filtered = qual_filtered - (total_before - len(df) - qual_filtered)

        # --- Шаг 4: Feature Engineering для ML ---
        df = self._engineer_features(df)

        self._stats = {
            "total_raw": total_before,
            "qual_filtered": qual_filtered,
            "dp_filtered": total_before - len(df) - qual_filtered,
            "passed": len(df)
        }
        return df

    def _load_vcf(self, file_path: str) -> pd.DataFrame:
        """Загрузка VCF в DataFrame (демо-режим)."""
        # В production здесь cyvcf2.Reader(file_path)
        np.random.seed(config.config.ml.RANDOM_STATE)
        n = 1000
        df = pd.DataFrame({
            "CHROM": np.random.choice([f"chr{i}" for i in range(1, 23)] + ["chrX"], n),
            "POS": np.random.randint(1, 250_000_000, n),
            "ID": [f"rs{np.random.randint(1, 9999999)}" for _ in range(n)],
            "REF": np.random.choice(["A", "C", "G", "T"], n),
            "ALT": np.random.choice(["A", "C", "G", "T"], n),
            "QUAL": np.random.uniform(0, 100, n),
            "FILTER": np.random.choice(["PASS", "LowQual"], n, p=[0.85, 0.15]),
            "DP": np.random.randint(0, 150, n),
            "GENE": np.random.choice(["BRCA1", "TP53", "EGFR", "KRAS",
                                       "MLH1", "APC", "VHL", "CFTR"], n)
        })
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Извлечение признаков для ML-модели."""
        df["is_indel"] = (df["REF"].str.len() != df["ALT"].str.len()).astype(int)
        df["qual_log"] = np.log1p(df["QUAL"])
        df["dp_norm"] = df["DP"] / df["DP"].max()
        return df

    @property
    def stats(self) -> dict:
        return getattr(self, "_stats", {})
