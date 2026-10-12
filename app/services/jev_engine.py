import json
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from app.services.llm_factory import get_llm

class JevIntentPlan(BaseModel):
    needs_rag: bool = Field(description="True if query asks for document/textual information.")
    needs_okf: bool = Field(description="True if query asks for specific entities, facts, relationships.")
    needs_sql: bool = Field(description="True if query asks for math, counts, filters on tabular datasets.")
    search_queries: list[str] = Field(description="List of exact search queries for RAG if needed.")
    entities: list[str] = Field(description="List of core entities for OKF if needed.")
    sql_query: str = Field(description="Precise SQLite query for Data Analyst if needed.")

class JevEngine:
    def __init__(self, provider: str = "ollama", model: str = None):
        self.provider = provider
        # Defaults optimized for fast System 1 logic
        if not model:
            self.model = "llama3.2:3b" if provider == "ollama" else "openai/gpt-oss-20b"
        else:
            self.model = model
            
        print(f"[JEV-ENGINE] Initializing System-1 Router via {self.provider.upper()} ({self.model})")
        self.llm = get_llm(provider=self.provider, model=self.model, temperature=0.0, format="json")
        self.parser = JsonOutputParser(pydantic_object=JevIntentPlan)

    def classify_intent(self, query: str, schema_info: str) -> dict:
        """Runs a fast multi-label primitive evaluation on the query."""
        prompt = f"""
You are JEV, a fast System-1 routing engine. Evaluate the user query independently for each target.
You MUST output ONLY valid JSON matching the exact schema.

Query: "{query}"

DATABASE SCHEMA (For SQL):
{schema_info}

{self.parser.get_format_instructions()}
"""
        try:
            chain = self.llm | self.parser
            plan = chain.invoke([HumanMessage(content=prompt)])
            
            # Unnest if model wrapped fields in a schema "properties" object
            if isinstance(plan, dict) and "properties" in plan and isinstance(plan["properties"], dict):
                plan = plan["properties"]

            # Small models sometimes output valid JSON structure but miss keys (None)
            if plan.get("needs_rag") is None or plan.get("needs_sql") is None:
                raise ValueError("Model output missing critical boolean keys.")
                
            return plan
        except Exception as e:
            print(f"[JEV-ENGINE] Primary provider ({self.provider}) failed or returned invalid format: {e}")
            
            # Dynamic Fallback Logic to Cloud
            if self.provider != "groq":
                print(f"[JEV-ENGINE] Dynamically switching to Fallback Cloud Provider (GROQ / openai/gpt-oss-20b)...")
                fallback_engine = JevEngine(provider="groq", model="openai/gpt-oss-20b")
                return fallback_engine.classify_intent(query, schema_info)
                
            print(f"[JEV-ENGINE] Hard Fallback triggered: Using default safe plan.")
            return {
                "needs_rag": True,
                "needs_okf": True,
                "needs_sql": False,
                "search_queries": [query],
                "entities": [],
                "sql_query": ""
            }

def get_jev_engine(provider: str = "ollama", model: str = None) -> JevEngine:
    return JevEngine(provider=provider, model=model)
