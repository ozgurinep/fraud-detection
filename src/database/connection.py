"""
connection.py — SQLAlchemy Veritabanı Bağlantı Yönetimi
=========================================================
PostgreSQL bağlantısını yönetir. Engine, session factory ve
bağlantı sağlık kontrolü sağlar.
"""

import os
import logging
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session, DeclarativeBase

load_dotenv()

logger = logging.getLogger(__name__)


# ============================================================
# Declarative Base
# ============================================================

class Base(DeclarativeBase):
    """SQLAlchemy ORM tüm modelleri için temel sınıf."""
    pass


# ============================================================
# Bağlantı URL oluşturma
# ============================================================

def get_database_url() -> str:
    """
    Ortam değişkenlerinden PostgreSQL bağlantı URL'i oluşturur.

    Returns:
        postgresql://user:password@host:port/db formatında URL
    """
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "fraud_detection")
    user = os.getenv("POSTGRES_USER", "fraud_user")
    password = os.getenv("POSTGRES_PASSWORD", "your_secure_password")

    url = f"postgresql://{user}:{password}@{host}:{port}/{db}"
    return url


# ============================================================
# Engine & Session Factory
# ============================================================

# Global engine ve session factory — lazy initialization
_engine = None
_SessionLocal = None


def get_engine(database_url: str = None):
    """
    SQLAlchemy engine'i döndürür (singleton pattern).

    Args:
        database_url: Özel bağlantı URL'i (None ise env'den okunur)

    Returns:
        SQLAlchemy Engine
    """
    global _engine

    if _engine is None:
        url = database_url or get_database_url()
        _engine = create_engine(
            url,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,      # Bağlantı kesilmişse otomatik yenile
            pool_recycle=3600,        # 1 saatte bağlantıları yenile
            echo=False,              # SQL loglamayı kapat (production)
        )
        logger.info(f"Database engine oluşturuldu: {url.split('@')[1]}")

    return _engine


def get_session_factory(engine=None):
    """
    SQLAlchemy session factory'yi döndürür (singleton pattern).

    Args:
        engine: Özel engine (None ise global engine kullanılır)

    Returns:
        sessionmaker instance
    """
    global _SessionLocal

    if _SessionLocal is None:
        eng = engine or get_engine()
        _SessionLocal = sessionmaker(
            bind=eng,
            autocommit=False,
            autoflush=False,
        )
        logger.info("Session factory oluşturuldu")

    return _SessionLocal


def get_db() -> Session:
    """
    FastAPI dependency injection için DB session generator.

    Yields:
        SQLAlchemy Session — işlem bitince otomatik kapatılır
    """
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ============================================================
# Utility fonksiyonlar
# ============================================================

def create_tables():
    """
    ORM modellerine göre tabloları oluşturur.
    (Varsa atlar — IF NOT EXISTS gibi davranır)
    """
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    logger.info("Veritabanı tabloları oluşturuldu / doğrulandı")


def check_connection() -> bool:
    """
    Veritabanı bağlantısını test eder.

    Returns:
        True: Bağlantı başarılı, False: Bağlantı başarısız
    """
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Veritabanı bağlantısı başarılı ✓")
        return True
    except Exception as e:
        logger.error(f"Veritabanı bağlantısı başarısız: {e}")
        return False


def reset_engine():
    """
    Global engine ve session factory'yi sıfırlar.
    Test ortamında veya yeniden bağlanma gerektiğinde kullanılır.
    """
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
    logger.info("Database engine sıfırlandı")
