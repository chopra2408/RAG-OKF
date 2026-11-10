import secrets
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from fastapi import Security, HTTPException, status, Depends
from fastapi.security import (
    APIKeyHeader,
    HTTPBearer,
    HTTPAuthorizationCredentials,
    OAuth2PasswordBearer,
)

from app.core.config import settings
from app.core.db import get_db_session, ApiKeyModel, UserModel

# Supported Authentication Schemes (Strictly Header-based; Query parameter auth deprecated for security)
api_key_header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_scheme = HTTPBearer(auto_error=False)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)

# ========================================================
# 1. PASSWORD HASHING (BCRYPT)
# ========================================================
def hash_password(password: str) -> str:
    """Hashes a raw password securely using bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plain password against its bcrypt hash."""
    if not plain_password or not hashed_password:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception:
        return False

# ========================================================
# 2. JWT TOKEN ENGINE
# ========================================================
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Creates a signed JSON Web Token (JWT) with expiration."""
    to_encode = data.copy()
    now_utc = datetime.now(timezone.utc)
    if expires_delta:
        expire = now_utc + expires_delta
    else:
        expire = now_utc + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire, "iat": now_utc})
    return jwt.encode(to_encode, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)

def decode_access_token(token: str) -> Optional[dict]:
    """Decodes and validates a JWT token signature and expiration."""
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        return payload
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
        return None

# ========================================================
# 3. API KEY UTILITIES
# ========================================================
def generate_api_key(prefix: str = "rag_live_") -> str:
    """Generates a cryptographically secure random API key with a standard prefix."""
    token = secrets.token_urlsafe(32)
    return f"{prefix}{token}"

def hash_api_key(key: str) -> str:
    """Generates a deterministic SHA-256 hash of the API key for secure storage."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()

def mask_api_key(key: str) -> str:
    """Masks an API key for safe display in UI/API responses."""
    if len(key) <= 12:
        return "rag_live_***"
    return f"{key[:12]}...{key[-4:]}"

# ========================================================
# 4. TOKEN EXTRACTION & VERIFICATION
# ========================================================
def extract_auth_token(
    header_key: Optional[str] = Security(api_key_header_scheme),
    bearer_token: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
    oauth_token: Optional[str] = Security(oauth2_scheme),
) -> Optional[str]:
    """Extracts credentials strictly from Authorization Bearer header, OAuth2, or X-API-Key header."""
    if oauth_token:
        return oauth_token.strip()
    if bearer_token and bearer_token.credentials:
        return bearer_token.credentials.strip()
    if header_key:
        return header_key.strip()
    return None

def verify_api_key(api_key: Optional[str]) -> Optional[dict]:
    """
    Validates the provided API key against DB hashes or master DEV_API_KEY.
    Returns user/key info dict if valid, or None if invalid.
    """
    if not api_key:
        return None

    # 1. Dev / Master Key Bypass (Disabled in production)
    if settings.ENVIRONMENT != "production" and settings.DEV_API_KEY and api_key == settings.DEV_API_KEY:
        return {
            "key_id": "master-dev-key",
            "user_id": "system_admin",
            "username": "system_admin",
            "role": "admin",
            "is_dev": True,
            "type": "api_key"
        }

    # 2. Database Hash Lookup
    key_hash = hash_api_key(api_key)
    with get_db_session() as session:
        api_record = (
            session.query(ApiKeyModel)
            .filter(ApiKeyModel.key_hash == key_hash, ApiKeyModel.is_active == 1)
            .first()
        )
        if api_record:
            api_record.last_used_at = datetime.now(timezone.utc)
            user = session.query(UserModel).filter(UserModel.id == api_record.user_id).first()
            session.commit()
            return {
                "key_id": api_record.id,
                "user_id": api_record.user_id,
                "username": user.username if user else "user",
                "role": user.role if user else "user",
                "name": api_record.name,
                "is_dev": False,
                "type": "api_key"
            }

    return None

def require_authenticated_user(
    token: Optional[str] = Depends(extract_auth_token),
) -> dict:
    """
    Strict JWT & API-Key Authentication dependency.
    Requires a valid signed JWT access token (Bearer) or valid active API key.
    Rejects missing or invalid tokens immediately with HTTP 401 Unauthorized.
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in and provide a valid Bearer JWT token or X-API-Key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 1. Try decoding as JWT access token
    payload = decode_access_token(token)
    if payload and "sub" in payload:
        user_id = payload["sub"]
        with get_db_session() as session:
            user = session.query(UserModel).filter(UserModel.id == user_id, UserModel.is_active == 1).first()
            if user:
                return {
                    "user_id": user.id,
                    "username": user.username,
                    "email": user.email,
                    "role": user.role or "user",
                    "type": "jwt",
                    "is_dev": False,
                }

    # 2. Try validating as API Key or Dev Master Key
    key_info = verify_api_key(token)
    if key_info:
        return key_info

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token. Please sign in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )

def require_admin_user(auth_user: dict = Depends(require_authenticated_user)) -> dict:
    """
    Strict Admin authorization dependency: requires authenticated user with role == 'admin'.
    Rejects non-admin users with HTTP 403 Forbidden.
    """
    if auth_user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrative privileges required to access this resource."
        )
    return auth_user

def get_current_user(token: Optional[str] = Depends(extract_auth_token)) -> dict:
    """Standard alias for requiring an authenticated user."""
    return require_authenticated_user(token)

def require_api_key(token: Optional[str] = Depends(extract_auth_token)) -> dict:
    """Backward-compatible alias for strict authentication."""
    return require_authenticated_user(token)

def optional_api_key(token: Optional[str] = Depends(extract_auth_token)) -> Optional[dict]:
    """Optional authentication: Returns authenticated user info if token provided, otherwise None."""
    if not token:
        return None
    return require_authenticated_user(token)
