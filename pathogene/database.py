from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import config as _config_module  # type: ignore
except Exception:
    _config_module = None


def _resolve_db_path() -> Path:
    if _config_module is not None:
        cfg = getattr(_config_module, "config", _config_module)
        app_cfg = getattr(cfg, "app", None)
        data_dir = getattr(app_cfg, "DATA_DIR", None)
        if data_dir:
            return Path(data_dir) / "pathogene_ai.db"
    return Path(__file__).resolve().parent / "data" / "pathogene_ai.db"


DB_PATH: Path = _resolve_db_path()


class DatabaseManager:
    """Заглушка менеджера реляционного хранилища PathoGene AI."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    @contextmanager
    def _get_connection(self):
        """Контекстный менеджер соединения с включённым WAL-режимом."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize_schema(self) -> None:
        """Создание таблиц при первом запуске."""
        schema_sql = """
        -- Таблица учетных записей
        CREATE TABLE IF NOT EXISTS УЧЕТНАЯ_ЗАПИСЬ (
            Номер_записи    INTEGER PRIMARY KEY AUTOINCREMENT,
            Телефон         TEXT,
            Состояние       TEXT    DEFAULT 'активна'
                            CHECK(Состояние IN ('активна', 'заблокирована', 'удалена')),
            Дата            TEXT    DEFAULT (datetime('now'))
        );

        -- Таблица ролей
        CREATE TABLE IF NOT EXISTS РОЛИ (
            Код_роли        INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_записи    INTEGER NOT NULL,
            Дата_назначения TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (Номер_записи) REFERENCES УЧЕТНАЯ_ЗАПИСЬ(Номер_записи)
        );

        -- Таблица врачей-генетиков
        CREATE TABLE IF NOT EXISTS ВРАЧИ_ГЕНЕТИКИ (
            Номер_врача     INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_записи    INTEGER NOT NULL UNIQUE,
            Email           TEXT    NOT NULL UNIQUE,
            Дата_рождения   TEXT,
            Квалификация    TEXT,
            Допуск          TEXT    DEFAULT 'полный',
            FOREIGN KEY (Номер_записи) REFERENCES УЧЕТНАЯ_ЗАПИСЬ(Номер_записи)
        );

        -- Таблица администраторов
        CREATE TABLE IF NOT EXISTS АДМИНИСТРАТОРЫ (
            Номер_администратора  INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_записи          INTEGER NOT NULL UNIQUE,
            Служебный_логин       TEXT    NOT NULL UNIQUE,
            FOREIGN KEY (Номер_записи) REFERENCES УЧЕТНАЯ_ЗАПИСЬ(Номер_записи)
        );

        -- Таблица VCF-файлов
        CREATE TABLE IF NOT EXISTS VCF_ФАЙЛ (
            Номер_VCF           INTEGER PRIMARY KEY AUTOINCREMENT,
            Имя_файла           TEXT    NOT NULL,
            Размер_МБ           REAL,
            Количество_вариантов INTEGER,
            Статус_валидации    TEXT    DEFAULT 'ожидает'
                                CHECK(Статус_валидации IN ('ожидает', 'валиден', 'ошибка'))
        );

        -- Таблица справочников
        CREATE TABLE IF NOT EXISTS СПРАВОЧНИКИ (
            Код               INTEGER PRIMARY KEY AUTOINCREMENT,
            Наименование      TEXT    NOT NULL,
            Активность        TEXT    DEFAULT 'активен'
                              CHECK(Активность IN ('активен', 'неактивен')),
            Дата_изменения    TEXT    DEFAULT (datetime('now'))
        );

        -- Таблица событий аудита
        CREATE TABLE IF NOT EXISTS СОБЫТИЯ_АУДИТА (
            Номер_события     INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_записи      INTEGER NOT NULL,
            Действие          TEXT    NOT NULL,
            Содержание        TEXT,
            Дата_и_время      TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (Номер_записи) REFERENCES УЧЕТНАЯ_ЗАПИСЬ(Номер_записи)
        );

        -- Таблица сессий анализа (ключевая сущность)
        CREATE TABLE IF NOT EXISTS СЕССИЯ_АНАЛИЗА (
            Номер_сессии          INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_VCF             INTEGER NOT NULL,
            Номер_врача           INTEGER NOT NULL,
            Patient_hash          TEXT    NOT NULL,
            Тип_секвенирования    TEXT    CHECK(Тип_секвенирования IN ('WES', 'WGS', 'Panel')),
            Статус                TEXT    DEFAULT 'в_процессе'
                                  CHECK(Статус IN ('в_процессе', 'завершена', 'ошибка')),
            Дата_анализа          TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (Номер_VCF) REFERENCES VCF_ФАЙЛ(Номер_VCF),
            FOREIGN KEY (Номер_врача) REFERENCES ВРАЧИ_ГЕНЕТИКИ(Номер_врача)
        );

        -- Таблица настроек порогов
        CREATE TABLE IF NOT EXISTS НАСТРОЙКИ_ПОРОГОВ (
            Номер_настройки       INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_администратора  INTEGER NOT NULL,
            Порог_QUAL            REAL    DEFAULT 30.0,
            Порог_DP              REAL    DEFAULT 10.0,
            Порог_pathogenic_prob REAL    DEFAULT 0.30,
            Дата_изменения        TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (Номер_администратора) REFERENCES АДМИНИСТРАТОРЫ(Номер_администратора)
        );

        -- Таблица вариантов-кандидатов
        CREATE TABLE IF NOT EXISTS ВАРИАНТ_КАНДИДАТ (
            Номер_варианта        INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_сессии          INTEGER NOT NULL,
            Ген                   TEXT,
            Позиция               TEXT,
            Нуклеотидная_замена   TEXT,
            Класс_ACMG            TEXT    CHECK(Класс_ACMG IN (
                                          'Pathogenic',
                                          'Likely Pathogenic',
                                          'VUS',
                                          'Likely Benign',
                                          'Benign')),
            Pathogenic_prob       REAL,
            Статус                TEXT    DEFAULT 'новый',
            FOREIGN KEY (Номер_сессии) REFERENCES СЕССИЯ_АНАЛИЗА(Номер_сессии)
                                      ON DELETE CASCADE
        );

        -- Таблица медицинских заключений
        CREATE TABLE IF NOT EXISTS МЕДИЦИНСКОЕ_ЗАКЛЮЧЕНИЕ (
            Номер_отчета          INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_сессии          INTEGER NOT NULL UNIQUE,
            Путь_PDF              TEXT,
            Путь_JSON             TEXT,
            Дата_утверждения      TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (Номер_сессии) REFERENCES СЕССИЯ_АНАЛИЗА(Номер_сессии)
        );

        -- Таблица логов агентов
        CREATE TABLE IF NOT EXISTS ЛОГ_АГЕНТОВ (
            Номер_лога            INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_сессии          INTEGER NOT NULL,
            Этап                  TEXT    NOT NULL,
            Результат             TEXT,
            Timestamp             TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (Номер_сессии) REFERENCES СЕССИЯ_АНАЛИЗА(Номер_сессии)
                                      ON DELETE CASCADE
        );

        -- Таблица обращений
        CREATE TABLE IF NOT EXISTS ОБРАЩЕНИЯ (
            Номер_обращения       INTEGER PRIMARY KEY AUTOINCREMENT,
            Номер_сессии          INTEGER NOT NULL,
            Номер_врача           INTEGER NOT NULL,
            Категория             TEXT,
            Содержание            TEXT,
            Состояние             TEXT    DEFAULT 'открыто'
                                  CHECK(Состояние IN ('открыто', 'в_работе', 'закрыто')),
            Дата                  TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (Номер_сессии) REFERENCES СЕССИЯ_АНАЛИЗА(Номер_сессии),
            FOREIGN KEY (Номер_врача) REFERENCES ВРАЧИ_ГЕНЕТИКИ(Номер_врача)
        );

        -- Индексы для ускорения типовых запросов
        CREATE INDEX IF NOT EXISTS idx_учетная_запись_состояние
            ON УЧЕТНАЯ_ЗАПИСЬ(Состояние);
        CREATE INDEX IF NOT EXISTS idx_роли_номер_записи
            ON РОЛИ(Номер_записи);
        CREATE INDEX IF NOT EXISTS idx_врачи_email
            ON ВРАЧИ_ГЕНЕТИКИ(Email);
        CREATE INDEX IF NOT EXISTS idx_сессии_врач
            ON СЕССИЯ_АНАЛИЗА(Номер_врача);
        CREATE INDEX IF NOT EXISTS idx_сессии_vcf
            ON СЕССИЯ_АНАЛИЗА(Номер_VCF);
        CREATE INDEX IF NOT EXISTS idx_сессии_статус
            ON СЕССИЯ_АНАЛИЗА(Статус);
        CREATE INDEX IF NOT EXISTS idx_варианты_сессия
            ON ВАРИАНТ_КАНДИДАТ(Номер_сессии);
        CREATE INDEX IF NOT EXISTS idx_варианты_ген
            ON ВАРИАНТ_КАНДИДАТ(Ген);
        CREATE INDEX IF NOT EXISTS idx_варианты_acmg
            ON ВАРИАНТ_КАНДИДАТ(Класс_ACMG);
        CREATE INDEX IF NOT EXISTS idx_заключения_сессия
            ON МЕДИЦИНСКОЕ_ЗАКЛЮЧЕНИЕ(Номер_сессии);
        CREATE INDEX IF NOT EXISTS idx_логи_сессия
            ON ЛОГ_АГЕНТОВ(Номер_сессии);
        CREATE INDEX IF NOT EXISTS idx_аудит_запись
            ON СОБЫТИЯ_АУДИТА(Номер_записи);
        """
        with self._get_connection() as conn:
            conn.executescript(schema_sql)

    def ping(self) -> bool:
        with self._get_connection() as conn:
            conn.execute("SELECT 1;")
        return True

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self._get_connection() as conn:
            cur = conn.execute(sql, params)
            return int(cur.lastrowid or 0)

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]