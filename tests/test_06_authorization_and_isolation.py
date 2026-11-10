import pytest
import uuid
from app.services.python_sandbox import validate_code_safety
from app.services.sql_tool import execute_sql_query

def test_user_b_cannot_access_user_a_thread_history(client, registered_user, second_user):
    """P0 Security Test: Verify User B cannot read User A's private thread conversation history."""
    # User A creates a thread
    t_resp = client.post(
        "/api/v1/threads",
        headers=registered_user["headers"],
        json={"title": "User A Private Thread"}
    )
    assert t_resp.status_code == 200
    thread_id = t_resp.json()["thread_id"]

    # User B tries to read User A's thread history
    history_resp = client.get(
        f"/api/v1/threads/{thread_id}/history",
        headers=second_user["headers"]
    )
    assert history_resp.status_code == 403
    assert "access denied" in history_resp.json()["detail"].lower()

def test_user_b_cannot_chat_in_user_a_thread(client, registered_user, second_user):
    """P0 Security Test: Verify User B cannot post chat messages into User A's thread."""
    t_resp = client.post(
        "/api/v1/threads",
        headers=registered_user["headers"],
        json={"title": "User A Chat Thread"}
    )
    assert t_resp.status_code == 200
    thread_id = t_resp.json()["thread_id"]

    # User B attempts to chat in User A's thread
    chat_resp = client.post(
        "/api/v1/chat",
        headers=second_user["headers"],
        json={
            "query": "Hello?",
            "thread_id": thread_id,
            "use_rag": False,
            "use_okf": False
        }
    )
    assert chat_resp.status_code == 403
    assert "access denied" in chat_resp.json()["detail"].lower()

def test_user_b_cannot_create_thread_for_user_a(client, registered_user, second_user):
    """P0 Security Test: Verify User B cannot create a thread assigned to User A's account."""
    resp = client.post(
        "/api/v1/threads",
        headers=second_user["headers"],
        json={"user_id": registered_user["user_id"], "title": "Spoofed Thread"}
    )
    assert resp.status_code == 403
    assert "cannot create chat thread for another user" in resp.json()["detail"].lower()

def test_user_b_cannot_list_or_revoke_user_a_api_keys(client, registered_user, second_user):
    """P0 Security Test: Verify User B cannot view or revoke User A's API keys (IDOR barrier)."""
    # User A creates an API key
    key_resp = client.post(
        "/api/v1/auth/keys",
        headers=registered_user["headers"],
        json={"name": "User A Sensitive Key"}
    )
    assert key_resp.status_code == 200
    key_id = key_resp.json()["id"]

    # User B attempts to list User A's keys via query param
    list_resp = client.get(
        f"/api/v1/auth/keys?user_id={registered_user['user_id']}",
        headers=second_user["headers"]
    )
    assert list_resp.status_code == 200
    # User B only receives their own keys (0 keys), never User A's keys
    assert not any(k["id"] == key_id for k in list_resp.json())

    # User B attempts to revoke User A's key
    del_resp = client.delete(
        f"/api/v1/auth/keys/{key_id}",
        headers=second_user["headers"]
    )
    assert del_resp.status_code == 403
    assert "access denied" in del_resp.json()["detail"].lower()

def test_non_admin_cannot_enumerate_users(client, registered_user, admin_user):
    """P0 Security Test: Non-admin users must receive HTTP 403 when trying to enumerate all registered users."""
    resp_user = client.get("/api/v1/users", headers=registered_user["headers"])
    assert resp_user.status_code == 403

    resp_admin = client.get("/api/v1/users", headers=admin_user["headers"])
    assert resp_admin.status_code == 200
    assert len(resp_admin.json()) > 0

def test_user_b_cannot_view_user_a_memories(client, registered_user, second_user):
    """P0 Security Test: Verify smart memories are strictly protected against cross-user inspection."""
    resp = client.get(
        f"/api/v1/users/{registered_user['user_id']}/memories",
        headers=second_user["headers"]
    )
    assert resp.status_code == 403
    assert "access denied" in resp.json()["detail"].lower()

def test_sandbox_blocks_sensitive_file_access():
    """P0 Sandbox Test: Code attempting to read .env or memory.db must be rejected by security validator."""
    malicious_env_code = """
import pandas as pd
df = pd.read_csv(".env")
print(df)
"""
    is_safe, err = validate_code_safety(malicious_env_code)
    assert not is_safe
    assert "sensitive file" in err.lower()

    malicious_db_code = """
import sqlite3
conn = sqlite3.connect("memory.db")
print(conn.execute("SELECT * FROM users").fetchall())
"""
    is_safe, err = validate_code_safety(malicious_db_code)
    assert not is_safe
    assert "sensitive file" in err.lower()

def test_sql_tool_blocks_sensitive_tables():
    """P1 SQL Test: SQL queries targeting sensitive tables must be completely blocked."""
    res_users = execute_sql_query("SELECT * FROM users")
    assert "prohibited" in res_users.lower() or "error" in res_users.lower()

    res_keys = execute_sql_query("SELECT * FROM api_keys")
    assert "prohibited" in res_keys.lower() or "error" in res_keys.lower()

    res_memories = execute_sql_query("SELECT * FROM user_memories")
    assert "prohibited" in res_memories.lower() or "error" in res_memories.lower()

