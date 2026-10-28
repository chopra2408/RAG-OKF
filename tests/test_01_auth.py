import pytest
import uuid

def test_signup_success(client, unique_credentials):
    """Verify that a new user can register successfully and receive a valid JWT."""
    response = client.post("/api/v1/auth/signup", json=unique_credentials)
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["username"] == unique_credentials["username"]
    assert data["email"] == unique_credentials["email"]
    assert "user_id" in data

def test_signup_duplicate_username(client, registered_user):
    """Verify duplicate username registrations are rejected with HTTP 400."""
    duplicate_payload = {
        "username": registered_user["username"],
        "email": f"different_{uuid.uuid4().hex[:6]}@example.com",
        "password": "Password123!"
    }
    response = client.post("/api/v1/auth/signup", json=duplicate_payload)
    assert response.status_code == 400
    assert "already registered" in response.json()["detail"].lower()

def test_signup_duplicate_email(client, registered_user):
    """Verify duplicate email registrations are rejected with HTTP 400."""
    duplicate_payload = {
        "username": f"user_{uuid.uuid4().hex[:6]}",
        "email": registered_user["email"],
        "password": "Password123!"
    }
    response = client.post("/api/v1/auth/signup", json=duplicate_payload)
    assert response.status_code == 400
    assert "already registered" in response.json()["detail"].lower()

def test_signup_password_too_short(client):
    """Verify passwords shorter than 6 characters fail schema validation."""
    payload = {
        "username": f"user_{uuid.uuid4().hex[:6]}",
        "email": f"user_{uuid.uuid4().hex[:6]}@example.com",
        "password": "123"  # too short
    }
    response = client.post("/api/v1/auth/signup", json=payload)
    assert response.status_code == 422  # Pydantic validation error

def test_login_with_username_success(client, registered_user):
    """Verify user can authenticate using username and receive a JWT token."""
    response = client.post("/api/v1/auth/login", json={
        "username_or_email": registered_user["username"],
        "password": registered_user["password"]
    })
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["user_id"] == registered_user["user_id"]
    assert data["username"] == registered_user["username"]

def test_login_with_email_success(client, registered_user):
    """Verify user can authenticate using email address."""
    response = client.post("/api/v1/auth/login", json={
        "username_or_email": registered_user["email"],
        "password": registered_user["password"]
    })
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["user_id"] == registered_user["user_id"]

def test_login_invalid_password(client, registered_user):
    """Verify incorrect password returns HTTP 401 Unauthorized."""
    response = client.post("/api/v1/auth/login", json={
        "username_or_email": registered_user["username"],
        "password": "WrongPassword999!"
    })
    assert response.status_code == 401
    assert "invalid" in response.json()["detail"].lower()

def test_login_nonexistent_user(client):
    """Verify nonexistent user returns HTTP 401 Unauthorized."""
    response = client.post("/api/v1/auth/login", json={
        "username_or_email": "nonexistent_ghost_user_9999",
        "password": "SomePassword123!"
    })
    assert response.status_code == 401

def test_oauth2_token_endpoint(client, registered_user):
    """Verify OpenAPI standard form-data endpoint (/auth/token) succeeds."""
    response = client.post(
        "/api/v1/auth/token",
        data={
            "username": registered_user["username"],
            "password": registered_user["password"]
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"

def test_get_current_user_profile(client, registered_user):
    """Verify GET /auth/me returns the authenticated user profile using Bearer JWT."""
    response = client.get("/api/v1/auth/me", headers=registered_user["headers"])
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == registered_user["user_id"]
    assert data["username"] == registered_user["username"]
    assert data["email"] == registered_user["email"]
    assert data["is_active"] is True

def test_api_key_lifecycle(client, registered_user):
    """Verify generating, listing, and revoking API keys for a user."""
    # 1. Create API Key
    create_resp = client.post(
        "/api/v1/auth/keys",
        headers=registered_user["headers"],
        json={"user_id": registered_user["user_id"], "name": "Test CI Key"}
    )
    assert create_resp.status_code == 200
    key_data = create_resp.json()
    assert "api_key" in key_data
    assert key_data["api_key"].startswith("rag_live_")
    key_id = key_data["id"]

    # 2. List API Keys
    list_resp = client.get(
        f"/api/v1/auth/keys?user_id={registered_user['user_id']}",
        headers=registered_user["headers"]
    )
    assert list_resp.status_code == 200
    keys = list_resp.json()
    assert any(k["id"] == key_id for k in keys)

    # 3. Revoke API Key
    del_resp = client.delete(f"/api/v1/auth/keys/{key_id}", headers=registered_user["headers"])
    assert del_resp.status_code == 200
    assert "revoked" in del_resp.json()["message"].lower()
