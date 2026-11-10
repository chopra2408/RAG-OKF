import os
import sqlite3
from datetime import datetime, timezone
from contextlib import contextmanager

from sqlalchemy import create_engine, Column, String, Integer, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, scoped_session
from sqlalchemy.pool import StaticPool, NullPool

from app.core.config import settings

DATABASE_URL = settings.DATABASE_URL
DB_PATH = DATABASE_URL.replace("sqlite:///", "") if DATABASE_URL.startswith("sqlite:///") else "memory.db"

# ==========================================
# 1. CONNECTION POOL CONFIGURATION
# ==========================================
# For SQLite, NullPool avoids multi-connection file locks on memory.db.
# For in-memory SQLite (tests), StaticPool maintains a single shared in-memory DB.
is_sqlite = DATABASE_URL.startswith("sqlite")
is_memory = ":memory:" in DATABASE_URL

if is_sqlite and is_memory:
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
elif is_sqlite:
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=NullPool,
    )
else:
    engine = create_engine(
        DATABASE_URL,
        pool_size=10,
        max_overflow=20,
        pool_timeout=30,
        pool_recycle=1800,
    )

SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))
Base = declarative_base()

def utcnow():
    return datetime.now(timezone.utc)

# ==========================================
# 2. SQLALCHEMY ORM MODELS
# ==========================================
class UserModel(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, index=True)
    username = Column(String, unique=True, nullable=False, index=True)
    email = Column(String, unique=True, nullable=True, index=True)
    hashed_password = Column(String, nullable=True)
    role = Column(String, default="user")
    is_active = Column(Integer, default=1)
    created_at = Column(DateTime, default=utcnow)
    long_term_context = Column(Text, default="")

    threads = relationship("ThreadModel", back_populates="user", cascade="all, delete-orphan")
    memories = relationship("UserMemoryModel", back_populates="user", cascade="all, delete-orphan")
    documents = relationship("DocumentModel", back_populates="user", cascade="all, delete-orphan")
    api_keys = relationship("ApiKeyModel", back_populates="user", cascade="all, delete-orphan")

class ThreadModel(Base):
    __tablename__ = "threads"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    title = Column(String, default="New Chat")

    user = relationship("UserModel", back_populates="threads")

class UserMemoryModel(Base):
    __tablename__ = "user_memories"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    category = Column(String, default="profile")
    fact = Column(Text, nullable=False, unique=True)
    created_at = Column(DateTime, default=utcnow)

    user = relationship("UserModel", back_populates="memories")

class DocumentModel(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, index=True)
    filename = Column(String, nullable=False, index=True)
    storage_path = Column(String, nullable=True)
    file_type = Column(String, default="pdf")
    file_size = Column(Integer, default=0)
    status = Column(String, default="PENDING", index=True)  # PENDING, INDEXED, FAILED
    error_message = Column(Text, nullable=True)
    sql_table_name = Column(String, nullable=True)
    chunk_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=utcnow)
    user_id = Column(String, ForeignKey("users.id"), nullable=True, index=True)

    user = relationship("UserModel", back_populates="documents")

class ApiKeyModel(Base):
    __tablename__ = "api_keys"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    key_hash = Column(String, nullable=False, unique=True, index=True)
    name = Column(String, default="Default API Key")
    is_active = Column(Integer, default=1)  # 1 = Active, 0 = Revoked
    created_at = Column(DateTime, default=utcnow)
    last_used_at = Column(DateTime, nullable=True)

    user = relationship("UserModel", back_populates="api_keys")

# ==========================================
# 3. DATABASE INITIALIZATION & HELPERS
# ==========================================
def init_db():
    """Initializes tables using SQLAlchemy ORM metadata and performs non-destructive column migrations."""
    Base.metadata.create_all(bind=engine)

    if is_sqlite and not is_memory and os.path.exists(DB_PATH):
        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            
            # Users migrations
            cursor.execute("PRAGMA table_info(users)")
            existing_user_cols = {col[1] for col in cursor.fetchall()}
            user_migrations = [
                ("email", "ALTER TABLE users ADD COLUMN email TEXT"),
                ("hashed_password", "ALTER TABLE users ADD COLUMN hashed_password TEXT"),
                ("role", "ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'user'"),
                ("is_active", "ALTER TABLE users ADD COLUMN is_active INTEGER DEFAULT 1"),
                ("created_at", "ALTER TABLE users ADD COLUMN created_at DATETIME"),
            ]
            for col_name, alter_stmt in user_migrations:
                if col_name not in existing_user_cols:
                    cursor.execute(alter_stmt)
                    
            # Documents migrations
            cursor.execute("PRAGMA table_info(documents)")
            existing_doc_cols = {col[1] for col in cursor.fetchall()}
            if "storage_path" not in existing_doc_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN storage_path TEXT")
            
            conn.commit()
            conn.close()
        except Exception:
            pass

@contextmanager
def get_db_session():
    """
    Context manager for scoped SQLAlchemy sessions with transactional rollback.
    Always cleans up session and disposes scope on completion.
    """
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        SessionLocal.remove()

def get_db_connection():
    """Backward-compatible raw connection helper."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn
