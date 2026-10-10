import re
from app.services.llm_factory import get_llm
from langchain_core.messages import SystemMessage, HumanMessage
from app.services.sql_tool import get_database_schema
from app.services.python_sandbox import execute_python_code

class DataAnalystAgent:
    def __init__(self, provider: str = "groq", model: str = None):
        # We delegate the default model selection to llm_factory
        self.llm = get_llm(provider=provider, model=model)
        
    def analyze(self, user_query: str, max_retries: int = 3) -> str:
        schema = get_database_schema()
        
        system_prompt = f"""You are an elite Data Scientist and Python Developer.
Your goal is to answer the user's data analysis query by writing a Python script that analyzes the SQLite database.

Available Database Schema:
{schema}

Instructions:
1. Write Python code using pandas, sqlite3, or numpy to compute the exact answer to the user's query.
2. The database file is located at "memory.db".
3. Use print() to output the final results (e.g., trends, metrics, arrays, correlations). ONLY print the final useful information.
4. Output ONLY the raw Python code. Do not include markdown formatting like ```python, and do not provide any explanations. Just the code.
"""

        current_query = user_query
        error_context = ""
        
        for attempt in range(max_retries):
            if attempt > 0:
                print(f"[DATA-ANALYST] 🔄 Retrying Python generation (Attempt {attempt+1}/{max_retries})...")
                
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"User Query: {current_query}\n{error_context}")
            ]
            
            response = self.llm.invoke(messages).content
            
            # Clean up potential markdown formatting
            code = re.sub(r"```python|```", "", response).strip()
            
            result = execute_python_code(code)
            
            if result.startswith("EXECUTION ERROR:"):
                error_context = f"\nYour previous code failed with this error:\n{result}\nPlease fix the code and try again. Output ONLY the fixed Python code."
            else:
                return f"--- DATA ANALYSIS RESULTS (PYTHON SANDBOX) ---\nCode Executed:\n{code}\n\nOutput:\n{result}"
                
        return f"--- DATA ANALYSIS RESULTS ---\nFailed to generate a working analysis script after {max_retries} attempts.\nLast Error: {result}"
