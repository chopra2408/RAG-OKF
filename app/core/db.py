import os
import sqlite3
from datetime import datetime
from contextlib import contextmanager

from sqlalchemy import create_engine, Column, String, Integer, DateTime, ForeignKey, Text, event
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, scoped_session
from sqlalchemy.pool import QueuePool

DB_PATH = "memory.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

# ==========================================
# 1. CONNECTION POOL CONFIGURATION
# ==========================================
# QueuePool provides reusable connection management with strict capacity and overflow limits.
# check_same_thread=False allows FastAPI multi-threaded requests to safely share pooled connections.
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=QueuePool,
    pool_size=10,
    max_overflow=20,
    pool_timeout=30,
    pool_recycle=1800,
)

# Pool Event Listeners for clean observability
@event.listens_for(engine, "checkout")
def receive_checkout(dbapi_connection, connection_record, connection_proxy):
    print("[DB-POOL] [CHECKOUT] Connection checked out from pool.")

@event.listens_for(engine, "checkin")
def receive_checkin(dbapi_connection, connection_record):
    print("[DB-POOL] [CHECKIN] Connection returned to pool.")

SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))
Base = declarative_base()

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
    created_at = Column(DateTime, default=datetime.utcnow)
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
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("UserModel", back_populates="memories")

class DocumentModel(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, index=True)
    filename = Column(String, nullable=False, index=True)
    file_type = Column(String, default="pdf")
    file_size = Column(Integer, default=0)
    status = Column(String, default="PENDING", index=True)  # PENDING, INDEXED, FAILED
    error_message = Column(Text, nullable=True)
    sql_table_name = Column(String, nullable=True)
    chunk_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    user_id = Column(String, ForeignKey("users.id"), nullable=True, index=True)

    user = relationship("UserModel", back_populates="documents")

class ApiKeyModel(Base):
    __tablename__ = "api_keys"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    key_hash = Column(String, nullable=False, unique=True, index=True)
    name = Column(String, default="Default API Key")
    is_active = Column(Integer, default=1)  # 1 = Active, 0 = Revoked
    created_at = Column(DateTime, default=datetime.utcnow)
    last_used_at = Column(DateTime, nullable=True)

    user = relationship("UserModel", back_populates="api_keys")

# ==========================================
# 3. DATABASE INITIALIZATION & HELPERS
# ==========================================
def init_db():
    """Initializes tables using SQLAlchemy ORM metadata and performs non-destructive column migrations."""
    print("[ORM] [INIT] Initializing SQLite Database tables via SQLAlchemy ORM...")
    Base.metadata.create_all(bind=engine)

    # Automatic migration for SQLite users table columns
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(users)")
        existing_cols = {col[1] for col in cursor.fetchall()}
        
        migrations = [
            ("email", "ALTER TABLE users ADD COLUMN email TEXT"),
            ("hashed_password", "ALTER TABLE users ADD COLUMN hashed_password TEXT"),
            ("role", "ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'user'"),
            ("is_active", "ALTER TABLE users ADD COLUMN is_active INTEGER DEFAULT 1"),
            ("created_at", "ALTER TABLE users ADD COLUMN created_at DATETIME"),
        ]
        
        for col_name, alter_stmt in migrations:
            if col_name not in existing_cols:
                cursor.execute(alter_stmt)
                print(f"[ORM] [MIGRATE] Added missing column '{col_name}' to users table.")
        
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[ORM] [WARN] SQLite column migration note: {e}")

    print("[ORM] [READY] Database schema ready (Users, Threads, UserMemories, Documents, ApiKeys verified).")

@contextmanager
def get_db_session():
    """Context manager for scoped SQLAlchemy sessions with auto-closing."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()

def get_db_connection():
    """Backward-compatible raw connection helper."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn