import pytest
import jwt
from app.core.config import settings

PROTECTED_ENDPOINTS = [
    ("GET", "/api/v1/documents", None),
    ("POST", "/api/v1/chat", {"query": "test query", "thread_id": "t1", "user_id": "u1"}),
    ("POST", "/api/v1/threads", {"user_id": "u1", "title": "Test Thread"}),
    ("GET", "/api/v1/threads/mock-thread-id/history", None),
    ("POST", "/api/v1/query/enhance", {"query": "what is this?"}),
    ("POST", "/api/v1/eval", {"query": "q", "context": "c", "answer": "a"}),
    ("GET", "/api/v1/users", None),
    ("GET", "/api/v1/users/mock-user-id/threads", None),
    ("GET", "/api/v1/users/mock-user-id/memories", None),
    ("GET", "/api/v1/auth/keys", None),
    ("POST", "/api/v1/auth/keys", {"user_id": "u1", "name": "Key"}),
    ("DELETE", "/api/v1/auth/keys/mock-key-id", None),
]

@pytest.mark.parametrize("method,url,payload", PROTECTED_ENDPOINTS)
def test_endpoints_reject_unauthenticated_requests(client, method, url, payload):
    """Verify that requests missing authentication credentials receive HTTP 401 Unauthorized."""
    if method == "GET":
        response = client.get(url)
    elif method == "DELETE":
        response = client.delete(url)
    else:
        response = client.post(url, json=payload)

    assert response.status_code == 401, f"{method} {url} returned {response.status_code} instead of 401"
    assert "authentication required" in response.json()["detail"].lower()

def test_reject_invalid_jwt_signature(client):
    """Verify that a JWT forged with an invalid secret is rejected with HTTP 401."""
    fake_token = jwt.encode({"sub": "malicious_user", "role": "admin"}, "wrong_secret_key", algorithm="HS256")
    headers = {"Authorization": f"Bearer {fake_token}"}
    
    response = client.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 401
    assert "invalid or expired" in response.json()["detail"].lower()

def test_reject_garbage_token(client):
    """Verify that completely malformed bearer tokens return HTTP 401."""
    headers = {"Authorization": "Bearer this_is_not_even_a_jwt_token_12345"}
    response = client.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 401

def test_reject_invalid_api_key(client):
    """Verify that non-existent API keys return HTTP 401."""
    headers = {"X-API-Key": "rag_live_invalidkeythatneverexisted1234567890"}
    response = client.get("/api/v1/documents", headers=headers)
    assert response.status_code == 401

def test_allow_valid_dev_api_key(client):
    """Verify master DEV_API_KEY bypass works when supplied."""
    if settings.DEV_API_KEY:
        headers = {"X-API-Key": settings.DEV_API_KEY}
        response = client.get("/api/v1/documents", headers=headers)
        assert response.status_code == 200
