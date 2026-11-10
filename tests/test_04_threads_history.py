import pytest
import uuid

def test_create_thread_authorized(client, registered_user):
    """Verify an authenticated user can create a thread successfully."""
    response = client.post(
        "/api/v1/threads",
        headers=registered_user["headers"],
        json={"user_id": registered_user["user_id"], "title": "Unit Test Thread"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "thread_id" in data
    assert data["message"] == "Thread created"

def test_create_thread_nonexistent_user(client, registered_user):
    """Verify creating a thread for another/non-existent user ID is rejected (403 or 404)."""
    response = client.post(
        "/api/v1/threads",
        headers=registered_user["headers"],
        json={"user_id": f"nonexistent-user-{uuid.uuid4().hex[:6]}", "title": "Ghost"}
    )
    assert response.status_code in (403, 404)

def test_list_user_threads(client, registered_user):
    """Verify listing threads returns all threads created by the user."""
    # Create 2 threads
    t1 = client.post("/api/v1/threads", headers=registered_user["headers"], json={"user_id": registered_user["user_id"], "title": "Thread One"}).json()["thread_id"]
    t2 = client.post("/api/v1/threads", headers=registered_user["headers"], json={"user_id": registered_user["user_id"], "title": "Thread Two"}).json()["thread_id"]

    response = client.get(f"/api/v1/users/{registered_user['user_id']}/threads", headers=registered_user["headers"])
    assert response.status_code == 200
    threads = response.json()
    thread_ids = [t["id"] for t in threads]
    assert t1 in thread_ids
    assert t2 in thread_ids

def test_thread_history_empty_initial_state(client, registered_user):
    """Verify a newly created thread has 0 messages in checkpoint history."""
    t_id = client.post("/api/v1/threads", headers=registered_user["headers"], json={"user_id": registered_user["user_id"], "title": "Empty Thread"}).json()["thread_id"]
    response = client.get(f"/api/v1/threads/{t_id}/history", headers=registered_user["headers"])
    assert response.status_code == 200
    data = response.json()
    assert data["thread_id"] == t_id
    assert data["message_count"] == 0
    assert data["messages"] == []
