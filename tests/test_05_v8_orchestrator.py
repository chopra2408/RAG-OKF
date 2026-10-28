import pytest

def test_v8_orchestrator_turn_one(client, registered_user):
    """Verify first turn chat execution through V8 Orchestrator."""
    # 1. Create a thread
    t_resp = client.post(
        "/api/v1/threads",
        headers=registered_user["headers"],
        json={"user_id": registered_user["user_id"], "title": "V8 Orchestrator Thread"}
    )
    assert t_resp.status_code == 200
    thread_id = t_resp.json()["thread_id"]

    # 2. Invoke /chat on V8
    chat_resp = client.post(
        "/api/v1/chat",
        headers=registered_user["headers"],
        json={
            "query": "What is the speed of light in vacuum?",
            "thread_id": thread_id,
            "user_id": registered_user["user_id"],
            "rag_version": "v8",
            "decision_provider": "ollama",
            "enhancer_provider": "ollama",
            "use_rag": False,
            "use_okf": False
        }
    )
    assert chat_resp.status_code == 200
    data = chat_resp.json()
    assert "reply" in data
    assert len(data["reply"]) > 5
    assert "metrics" in data
    assert data["metrics"]["tokens"]["total_tokens"] > 0
    assert data["metrics"]["algorithmic_eval"] is not None

def test_v8_multi_turn_conversational_history(client, registered_user):
    """Verify multi-turn follow-up resolution and thread history growth."""
    # Create thread
    t_id = client.post(
        "/api/v1/threads",
        headers=registered_user["headers"],
        json={"user_id": registered_user["user_id"], "title": "Multi-turn History Thread"}
    ).json()["thread_id"]

    # Turn 1: Establish subject
    resp1 = client.post(
        "/api/v1/chat",
        headers=registered_user["headers"],
        json={
            "query": "Tell me about Albert Einstein.",
            "thread_id": t_id,
            "user_id": registered_user["user_id"],
            "rag_version": "v8",
            "use_rag": False,
            "use_okf": False
        }
    )
    assert resp1.status_code == 200

    # Turn 2: Ambiguous follow-up using pronoun "his"
    resp2 = client.post(
        "/api/v1/chat",
        headers=registered_user["headers"],
        json={
            "query": "What year was he awarded the Nobel Prize?",
            "thread_id": t_id,
            "user_id": registered_user["user_id"],
            "rag_version": "v8",
            "use_rag": False,
            "use_okf": False
        }
    )
    assert resp2.status_code == 200

    # Verify history has 4 messages in proper order: user, assistant, user, assistant
    hist_resp = client.get(f"/api/v1/threads/{t_id}/history", headers=registered_user["headers"])
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert hist["message_count"] == 4
    assert hist["messages"][0]["role"] == "user"
    assert hist["messages"][1]["role"] == "assistant"
    assert hist["messages"][2]["role"] == "user"
    assert hist["messages"][3]["role"] == "assistant"
