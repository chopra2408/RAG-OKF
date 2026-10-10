import sqlite3
import re

DB_PATH = "memory.db"

def get_database_schema() -> str:
    """Returns a string describing all tables and columns in the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Get all tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    
    schema_text = "DATABASE SCHEMA:\n"
    for table in tables:
        table_name = table[0]
        # Skip LangGraph and User tables to keep context clean
        if table_name in ['users', 'threads', 'checkpoints', 'checkpoint_blobs', 'checkpoint_writes']:
            continue
            
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = [f"{col[1]} ({col[2]})" for col in cursor.fetchall()]
        schema_text += f"Table '{table_name}' | Columns: {', '.join(columns)}\n"
        
    conn.close()
    return schema_text

FORBIDDEN_TABLES = {"users", "threads", "checkpoints", "checkpoint_blobs", "checkpoint_writes"}
FORBIDDEN_KEYWORDS = {"drop", "delete", "insert", "update", "alter", "create", "truncate", "pragma", "attach", "detach"}

def execute_sql_query(query: str) -> str:
    """Executes a strictly READ-ONLY SQL query and returns the results with defensive protections."""
    # Safety Check: Clean markdown formatting
    clean_query = re.sub(r"```sql|```", "", query).strip()
    
    # Strip trailing semicolon
    if clean_query.endswith(";"):
        clean_query = clean_query[:-1].strip()
        
    # Block stacked queries (e.g., SELECT 1; DROP TABLE ...)
    if ";" in clean_query:
        print("[SQL-TOOL] ⚠️ Rejected query: Multiple statements detected (semicolon).")
        return "ERROR: Multiple SQL statements are not permitted."
        
    lower_query = clean_query.lower()
    
    # Must start with SELECT
    if not lower_query.startswith("select"):
        print(f"[SQL-TOOL] ⚠️ Rejected non-SELECT query: {clean_query}")
        return "ERROR: Only SELECT queries are allowed. Modifying the database is prohibited."
        
    # Check for destructive/mutation keywords
    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(r'\b' + re.escape(keyword) + r'\b', lower_query):
            print(f"[SQL-TOOL] ⚠️ Rejected query containing forbidden keyword '{keyword}'")
            return f"ERROR: Forbidden SQL keyword '{keyword}' detected."
            
    # Check for forbidden system tables
    for table in FORBIDDEN_TABLES:
        if re.search(r'\b' + re.escape(table) + r'\b', lower_query):
            print(f"[SQL-TOOL] 🛡️ Blocked attempt to access system table '{table}'")
            return f"ERROR: Access to system table '{table}' is strictly prohibited."
            
    try:
        print(f"[SQL-TOOL] 🚀 Executing SQL Query: {clean_query}")
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(clean_query)
        rows = cursor.fetchall()
        column_names = [desc[0] for desc in cursor.description] if cursor.description else []
        conn.close()
        
        if not rows:
            print("[SQL-TOOL] ℹ️ Query returned 0 results.")
            return "Query executed successfully, but returned 0 results."
            
        print(f"[SQL-TOOL] ✅ Query returned {len(rows)} row(s). Columns: {column_names}")
        
        # Format output cleanly with header
        header = " | ".join(column_names)
        formatted_rows = [" | ".join(str(cell) for cell in row) for row in rows[:50]]
        result_text = f"Headers: {header}\n" + "\n".join(formatted_rows)
        if len(rows) > 50:
            result_text += f"\n... [Showing 50 of {len(rows)} total rows]"
        return result_text
        
    except Exception as e:
        print(f"[SQL-TOOL] ❌ SQL Execution Failed: {e}")
        return f"SQL EXECUTION ERROR: {e}"