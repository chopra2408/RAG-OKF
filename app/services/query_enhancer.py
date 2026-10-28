import json
import re
from typing import List, Optional, Union, Dict, Any
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.output_parsers import JsonOutputParser
from app.services.llm_factory import get_llm

class EnhancedQueryPlan(BaseModel):
    standalone_query: str = Field(
        description="The standalone, de-contextualized version of the query with all conversational pronouns and coreferences resolved."
    )
    search_queries: List[str] = Field(
        default_factory=list,
        description="2 to 3 diversified search queries optimized for sparse (BM25) and dense (vector) retrieval."
    )
    entities: List[str] = Field(
        default_factory=list,
        description="Core named entities, subjects, tickers, or systems extracted from the question."
    )
    is_follow_up: bool = Field(
        default=False,
        description="True if the user question was a follow-up referencing prior conversation turns."
    )
    intent: str = Field(
        default="factual_qa",
        description="Intent type: 'factual_qa', 'comparison', 'data_lookup', 'conceptual', or 'conversational'."
    )
    hypothetical_answer: Optional[str] = Field(
        default=None,
        description="Optional 1-2 sentence hypothetical answer for HyDE dense embedding matching."
    )

class QueryEnhancer:
    """
    Production-grade Query Optimization & Enhancement Engine.
    Performs:
    1. Multi-turn Conversational Coreference Resolution (Pronoun & Ellipsis expansion)
    2. Atomic Query Decomposition & Lexical Search Expansion (BM25 + Dense)
    3. Optional HyDE (Hypothetical Document Embeddings)
    """

    def __init__(self, provider: str = "groq", model: Optional[str] = None):
        self.provider = provider
        self.model = model
        self.llm = get_llm(provider=self.provider, model=self.model, temperature=0.0, format="json")
        self.parser = JsonOutputParser(pydantic_object=EnhancedQueryPlan)

    @staticmethod
    def _is_obviously_standalone(query: str, history_len: int) -> bool:
        """Heuristic fast-path: Detects if a query is clearly standalone to save latency on obvious queries."""
        if history_len == 0:
            return True
        q_lower = query.strip().lower()
        # Words indicating ambiguity or follow-ups using whole word boundaries
        ambiguous_pattern = r'\b(it|its|they|their|them|that|this|those|these|he|she|him|her|also|same|earlier|previous|again|what about|how about|why did that|the former|the latter|more info)\b'
        if re.search(ambiguous_pattern, q_lower):
            return False
        # If long enough and doesn't begin with conversational connectors
        if len(query.split()) >= 6 and not q_lower.startswith(("and", "but", "so", "why", "what about", "how about")):
            return True
        return False

    def enhance(
        self,
        query: str,
        messages: Optional[List[Union[BaseMessage, Dict[str, str]]]] = None,
        generate_hyde: bool = False
    ) -> EnhancedQueryPlan:
        """
        Enhances and de-contextualizes the user query against the recent message history.
        """
        history_text = []
        if messages:
            # Look back up to the last 4 turns (8 messages) for conversational coreference
            recent = messages[-8:]
            for msg in recent:
                if isinstance(msg, dict):
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                elif isinstance(msg, BaseMessage):
                    role = "user" if msg.type in ("human", "user") else "assistant"
                    content = msg.content
                else:
                    continue
                # Truncate very long past responses in the prompt
                clean_content = content[:300] if len(content) > 300 else content
                history_text.append(f"{role.upper()}: {clean_content}")

        history_len = len(history_text)

        # ⚡ FAST-PATH OPTIMIZATION ⚡
        # If no history or query is clearly self-contained, avoid LLM latency overhead
        if self._is_obviously_standalone(query, history_len) and not generate_hyde:
            # Simple keyword extraction for search queries
            cleaned = re.sub(r'[^\w\s-]', '', query).strip()
            return EnhancedQueryPlan(
                standalone_query=query,
                search_queries=[query, cleaned] if cleaned and cleaned != query else [query],
                entities=[w for w in query.split() if w[0].isupper() and len(w) > 2][:3],
                is_follow_up=False,
                intent="factual_qa",
                hypothetical_answer=None
            )

        prompt_history = "\n".join(history_text) if history_text else "None (First turn)"
        hyde_instruction = (
            "Also generate a 1-2 sentence hypothetical answer ('hypothetical_answer') that a relevant document might contain."
            if generate_hyde else "Leave 'hypothetical_answer' as null."
        )

        prompt = f"""
You are the Query Optimization & De-Contextualization Engine for an Enterprise RAG System.
Analyze the CURRENT USER QUERY in the context of the recent CONVERSATION HISTORY.

CONVERSATION HISTORY:
{prompt_history}

CURRENT USER QUERY:
"{query}"

TASKS:
1. 'standalone_query': If the current query uses pronouns ('it', 'they', 'its') or asks follow-ups ('what about revenue?'), rewrite it into a 100% self-contained question with all subjects/entities explicitly specified. If already standalone, keep it as is.
2. 'search_queries': Generate 2-3 precise search variations (e.g., broad semantic search + keyword-heavy query for BM25).
3. 'entities': Extract the key subjects, companies, persons, or metrics.
4. 'is_follow_up': Set to true if the query referenced context from earlier conversation turns.
5. 'intent': One of ['factual_qa', 'comparison', 'data_lookup', 'conceptual', 'conversational'].
6. {hyde_instruction}

{self.parser.get_format_instructions()}
"""
        try:
            chain = self.llm | self.parser
            result = chain.invoke([HumanMessage(content=prompt)])
            
            # Unnest if wrapped in properties
            if isinstance(result, dict) and "properties" in result and isinstance(result["properties"], dict):
                result = result["properties"]
            
            plan = EnhancedQueryPlan(**result)
            # Ensure at least the standalone query is in search_queries
            if not plan.search_queries:
                plan.search_queries = [plan.standalone_query]
            return plan

        except Exception as e:
            print(f"[QUERY-ENHANCER] Primary provider '{self.provider}' failed: {e}")
            fallback_provider = "groq" if self.provider == "ollama" else "ollama"
            fallback_model = "openai/gpt-oss-20b" if fallback_provider == "groq" else "llama3.2:3b"
            print(f"[QUERY-ENHANCER] [FALLBACK] Dynamically switching to {fallback_provider.upper()} ({fallback_model})...")
            try:
                fallback_enhancer = QueryEnhancer(provider=fallback_provider, model=fallback_model)
                # Avoid re-recursing indefinitely if fallback also fails
                chain = fallback_enhancer.llm | fallback_enhancer.parser
                result = chain.invoke([HumanMessage(content=prompt)])
                if isinstance(result, dict) and "properties" in result and isinstance(result["properties"], dict):
                    result = result["properties"]
                plan = EnhancedQueryPlan(**result)
                if not plan.search_queries:
                    plan.search_queries = [plan.standalone_query]
                return plan
            except Exception as fe:
                print(f"[QUERY-ENHANCER] [FALLBACK-ERROR] Both providers failed: {fe}. Using heuristic fallback.")
                return EnhancedQueryPlan(
                    standalone_query=query,
                    search_queries=[query],
                    entities=[],
                    is_follow_up=False,
                    intent="factual_qa",
                    hypothetical_answer=None
                )

# Factory helper
def get_query_enhancer(provider: str = "ollama", model: Optional[str] = None) -> QueryEnhancer:
    return QueryEnhancer(provider=provider, model=model)
