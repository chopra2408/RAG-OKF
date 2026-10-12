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
    long_term_context = Column(Text, default="")

    threads = relationship("ThreadModel", back_populates="user", cascade="all, delete-orphan")
    memories = relationship("UserMemoryModel", back_populates="user", cascade="all, delete-orphan")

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

# ==========================================
# 3. DATABASE INITIALIZATION & HELPERS
# ==========================================
def init_db():
    """Initializes tables using SQLAlchemy ORM metadata."""
    print("[ORM] [INIT] Initializing SQLite Database tables via SQLAlchemy ORM...")
    Base.metadata.create_all(bind=engine)
    print("[ORM] [READY] Database schema ready (Users, Threads, UserMemories verified).")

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