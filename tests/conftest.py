import sys
import os
import uuid
import pytest
from fastapi.testclient import TestClient

# Ensure workspace root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import app
from app.core.db import init_db, get_db_session, UserModel
from app.core.auth import hash_password, create_access_token

@pytest.fixture(scope="session", autouse=True)
def setup_database():
    """Ensure database schema is initialized before running tests."""
    init_db()

@pytest.fixture(scope="session")
def client():
    """FastAPI TestClient fixture."""
    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture
def unique_credentials():
    """Generates unique user registration credentials."""
    uid = uuid.uuid4().hex[:8]
    return {
        "username": f"testuser_{uid}",
        "email": f"test_{uid}@example.com",
        "password": "SecurePassword123!"
    }

@pytest.fixture
def registered_user(client, unique_credentials):
    """Creates a newly registered user and returns credentials, user_id, and JWT token."""
    response = client.post("/api/v1/auth/signup", json=unique_credentials)
    assert response.status_code == 200, f"Registration failed: {response.text}"
    data = response.json()
    return {
        "user_id": data["user_id"],
        "username": data["username"],
        "email": data["email"],
        "password": unique_credentials["password"],
        "access_token": data["access_token"],
        "headers": {"Authorization": f"Bearer {data['access_token']}"}
    }

@pytest.fixture
def second_user(client):
    """Creates a distinct User B to test cross-tenant isolation and authorization barriers."""
    uid = uuid.uuid4().hex[:8]
    creds = {
        "username": f"user_b_{uid}",
        "email": f"user_b_{uid}@example.com",
        "password": "SecurePassword456!"
    }
    response = client.post("/api/v1/auth/signup", json=creds)
    assert response.status_code == 200
    data = response.json()
    return {
        "user_id": data["user_id"],
        "username": data["username"],
        "email": data["email"],
        "password": creds["password"],
        "access_token": data["access_token"],
        "headers": {"Authorization": f"Bearer {data['access_token']}"}
    }

@pytest.fixture
def admin_user(client):
    """Creates an administrative user with role='admin'."""
    uid = uuid.uuid4().hex[:8]
    admin_id = str(uuid.uuid4())
    username = f"admin_{uid}"
    hashed_pwd = hash_password("AdminSecurePassword123!")
    with get_db_session() as session:
        admin_record = UserModel(
            id=admin_id,
            username=username,
            email=f"{username}@example.com",
            hashed_password=hashed_pwd,
            role="admin",
            is_active=1
        )
        session.add(admin_record)
        session.commit()

    token = create_access_token({"sub": admin_id, "username": username, "role": "admin"})
    return {
        "user_id": admin_id,
        "username": username,
        "access_token": token,
        "headers": {"Authorization": f"Bearer {token}"}
    }
