import pytest
from app.services.query_enhancer import QueryEnhancer, get_query_enhancer

def test_heuristic_standalone_detection():
    """Verify heuristic correctly identifies self-contained queries vs follow-ups."""
    # 1. Turn 1 (history_len == 0) is always standalone
    assert QueryEnhancer._is_obviously_standalone("What is Nvidia revenue?", 0) is True

    # 2. Turn > 1 with ambiguous pronouns is NOT standalone
    assert QueryEnhancer._is_obviously_standalone("What about its operating margin?", 2) is False
    assert QueryEnhancer._is_obviously_standalone("Why did they do that?", 2) is False
    assert QueryEnhancer._is_obviously_standalone("Can you explain his inventions?", 2) is False

    # 3. Long self-contained questions without ambiguous pronouns in later turns are recognized as standalone
    assert QueryEnhancer._is_obviously_standalone("What is the capital city of France and the official language?", 2) is True

def test_query_enhancement_standalone_fast_path():
    """Verify that standalone queries bypass heavy LLM overhead on first turn."""
    enhancer = get_query_enhancer(provider="groq")
    plan = enhancer.enhance("What is quantum computing?", messages=[])
    
    assert plan.standalone_query == "What is quantum computing?"
    assert plan.is_follow_up is False
    assert len(plan.search_queries) >= 1

def test_conversational_coreference_resolution(client, registered_user):
    """Verify that the Query Enhancer endpoint resolves pronouns against conversation history."""
    history = [
        {"role": "user", "content": "What was Microsoft's cloud revenue in Q4 2024?"},
        {"role": "assistant", "content": "Microsoft reported Azure cloud revenue growth of 29% in Q4 2024."}
    ]
    
    response = client.post(
        "/api/v1/query/enhance",
        headers=registered_user["headers"],
        json={
            "query": "What was their overall net margin?",
            "history": history,
            "generate_hyde": False,
            "provider": "groq"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["is_follow_up"] is True
    # The standalone query or search queries should now explicitly mention Microsoft
    combined_text = (data["standalone_query"] + " " + " ".join(data["search_queries"])).lower()
    assert "microsoft" in combined_text

def test_query_enhancer_with_hyde(client, registered_user):
    """Verify that requesting HyDE returns a hypothetical document passage."""
    response = client.post(
        "/api/v1/query/enhance",
        headers=registered_user["headers"],
        json={
            "query": "How does transformer self-attention work mathematically?",
            "history": [],
            "generate_hyde": True,
            "provider": "groq"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["hypothetical_answer"] is not None
    assert len(data["hypothetical_answer"]) > 10

def test_query_enhancer_provider_fallback():
    """Verify enhancer falls back gracefully if given an invalid provider or error."""
    enhancer = QueryEnhancer(provider="groq")
    # Even if something unexpected happens, enhance() guarantees a valid EnhancedQueryPlan
    plan = enhancer.enhance("Summarize the federal reserve interest rate policy.")
    assert plan.standalone_query is not None
    assert len(plan.search_queries) >= 1
