import subprocess
import tempfile
import os
import re

def execute_python_code(code: str, timeout_seconds: int = 10) -> str:
    """
    Executes Python code in a separate subprocess with a strict timeout.
    Returns the standard output or error message.
    """
    # Clean up markdown if the LLM wrapped it in ```python ... ```
    clean_code = re.sub(r"```python|```", "", code).strip()
    
    print("\n" + "="*50)
    print("[PYTHON-SANDBOX] 🐍 Executing Generated Code:")
    print("-" * 50)
    print(clean_code)
    print("=" * 50 + "\n")
    
    # We write the code to a temporary file to execute it
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as temp_file:
        # Add some default imports so the LLM doesn't always have to
        setup_code = """
import pandas as pd
import numpy as np
import sqlite3
import json

# Provide an easy connection to the memory.db if needed
db_path = "memory.db"
"""
        temp_file.write(setup_code + "\n" + clean_code)
        temp_path = temp_file.name

    try:
        # Run the code as a subprocess
        result = subprocess.run(
            ["python", temp_path],
            capture_output=True,
            text=True,
            timeout=timeout_seconds
        )
        
        output = result.stdout
        error = result.stderr
        
        if result.returncode != 0:
            print(f"[PYTHON-SANDBOX] ❌ Execution Failed (Return Code: {result.returncode})")
            if error:
                print(f"[PYTHON-SANDBOX] Error Output:\n{error.strip()}")
            return f"EXECUTION ERROR:\n{error.strip()}"
            
        print(f"[PYTHON-SANDBOX] ✅ Execution Successful. Output length: {len(output)} chars")
        if not output.strip():
            return "Execution successful, but no output was printed. Please ensure you use print() to output results."
            
        return output.strip()
        
    except subprocess.TimeoutExpired:
        print(f"[PYTHON-SANDBOX] ⚠️ Execution Timed Out after {timeout_seconds} seconds.")
        return f"EXECUTION ERROR: Script timed out after {timeout_seconds} seconds. Please optimize the code or avoid infinite loops."
    except Exception as e:
        print(f"[PYTHON-SANDBOX] ❌ Unexpected Error: {str(e)}")
        return f"EXECUTION ERROR: {str(e)}"
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)
