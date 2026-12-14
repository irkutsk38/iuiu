from dataclasses import dataclass
from typing import List

@dataclass
class FilterThresholds:
    """Пороги первичной фильтрации технического шума."""
    QUAL_THRESHOLD: int = 30      # Минимальный Phred Quality Score
    DP_THRESHOLD: int = 10        # Минимальная глубина покрытия

@dataclass
class MLConfig:
    """Параметры модели машинного обучения."""
    MODEL_TYPE: str = "random_forest"   # random_forest | xgboost
    N_ESTIMATORS: int = 200             # Количество деревьев
    MAX_DEPTH: int = 8                  # Максимальная глубина (защита от переобучения)
    MIN_SAMPLES_LEAF: int = 5           # Мин. объектов в листе
    MIN_SAMPLES_SPLIT: int = 10         # Мин. объектов для разбиения
    MAX_FEATURES: str = "sqrt"          # Признаки на разбиение
    CLASS_WEIGHT: str = "balanced"      # Балансировка классов
    PATHOGENIC_PROB_THRESHOLD: float = 0.30  # Порог отсечения
    RANDOM_STATE: int = 42              # Фиксация seed для воспроизводимости
    CV_FOLDS: int = 5                   # Фолды кросс-валидации

@dataclass
class RAGConfig:
    """Параметры RAG-контура."""
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    VECTOR_DIM: int = 384
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 5
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"

@dataclass
class APIConfig:
    """Настройки внешних REST API."""
    CLINVAR_API_URL: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    ENSEMBL_VEP_URL: str = "https://rest.ensembl.org/vep/human/region"
    GNOMAD_API_URL: str = "https://gnomad-public-us-east-1.lifesciencies.org/api"
    TIMEOUT_SEC: int = 30
    MAX_RETRIES: int = 3
    BACKUP_API_URL: str = "https://rest.ensembl.org"  # резервное зеркало

@dataclass
class AppConfig:
    """Агрегатор всех конфигураций."""
    filter: FilterThresholds = FilterThresholds()
    ml: MLConfig = MLConfig()
    rag: RAGConfig = RAGConfig()
    api: APIConfig = APIConfig()
    ACMG_CRITERIA: List[str] = [
        "PVS1", "PS1", "PS2", "PS3", "PS4",
        "PM1", "PM2", "PM3", "PM4", "PM5", "PM6",
        "PP1", "PP2", "PP3", "PP4", "PP5",
        "BA1", "BS1", "BS2", "BS3", "BS4",
        "BP1", "BP2", "BP3", "BP4", "BP5", "BP6", "BP7"
    ]

config = AppConfig()
