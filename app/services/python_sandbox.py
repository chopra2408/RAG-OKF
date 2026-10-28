import subprocess
import tempfile
import os
import re
import sys
import ast

# ========================================================
# SANDBOX DEFENSIVE SECURITY RULES
# ========================================================
FORBIDDEN_MODULES = {
    "os", "subprocess", "shutil", "sys", "socket", "urllib", "requests", "http",
    "ftplib", "telnetlib", "smtplib", "pty", "posix", "nt", "builtins",
    "ctypes", "multiprocessing", "threading", "signal", "importlib", "pickle", "webbrowser"
}

FORBIDDEN_BUILTINS = {
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "help", "quit", "exit"
}

FORBIDDEN_ATTRIBUTES = {
    "system", "popen", "spawn", "rmdir", "remove", "unlink", "rmtree",
    "kill", "terminate", "exit", "environ", "argv", "modules", "walk"
}

DESTRUCTIVE_SQL_PATTERNS = [
    r"\bdrop\s+table\b",
    r"\bdelete\s+from\b",
    r"\btruncate\s+table\b",
    r"\balter\s+table\b"
]

def validate_code_safety(code: str) -> tuple[bool, str]:
    """
    Parses code into an AST and ensures no forbidden modules, built-ins,
    or dangerous file-system / network functions are called.
    """
    # 1. Check for destructive SQL injections in string literals
    lower_code = code.lower()
    for pattern in DESTRUCTIVE_SQL_PATTERNS:
        if re.search(pattern, lower_code):
            return False, f"Security Violation: Destructive SQL command detected ('{pattern}')."

    # 2. Parse AST
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax Error in generated code: {e}"

    # 3. Traverse AST nodes
    for node in ast.walk(tree):
        # Check imports: import os, from subprocess import ...
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_module = alias.name.split(".")[0].lower()
                if root_module in FORBIDDEN_MODULES:
                    return False, f"Security Violation: Import of module '{root_module}' is strictly prohibited in sandbox."
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_module = node.module.split(".")[0].lower()
                if root_module in FORBIDDEN_MODULES:
                    return False, f"Security Violation: Import from module '{root_module}' is strictly prohibited in sandbox."

        # Check function calls: eval(), exec(), open()
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                func_name = node.func.id.lower()
                if func_name in FORBIDDEN_BUILTINS:
                    return False, f"Security Violation: Calling built-in '{func_name}()' is strictly prohibited."
            elif isinstance(node.func, ast.Attribute):
                attr_name = node.func.attr.lower()
                if attr_name in FORBIDDEN_ATTRIBUTES:
                    return False, f"Security Violation: Access to dangerous method '{attr_name}()' is prohibited."

        # Check direct attribute access: os.environ, sys.modules
        elif isinstance(node, ast.Attribute):
            attr_name = node.attr.lower()
            if attr_name in FORBIDDEN_ATTRIBUTES:
                return False, f"Security Violation: Access to attribute '{attr_name}' is prohibited."

    return True, ""

def execute_python_code(code: str, timeout_seconds: int = 10) -> str:
    """
    Executes Python code in a separate subprocess with strict AST validation and timeouts.
    Uses sys.executable to ensure execution happens in the active environment.
    Returns the standard output or error message.
    """
    # Clean up markdown if the LLM wrapped it in ```python ... ```
    clean_code = re.sub(r"```python|```", "", code).strip()
    
    # ⚡ DEFENSIVE AST SECURITY CHECK ⚡
    is_safe, security_error = validate_code_safety(clean_code)
    if not is_safe:
        print(f"[PYTHON-SANDBOX] [BLOCKED] {security_error}")
        return f"EXECUTION ERROR: {security_error}"
        
    print(f"[PYTHON-SANDBOX] [SECURE] AST code validation passed. Zero security violations detected.")
    
    print("\n" + "="*50)
    print(f"[PYTHON-SANDBOX] [EXEC] Executing Generated Code using: {sys.executable}")
    print("-" * 50)
    try:
        print(clean_code)
    except Exception:
        print(clean_code.encode("ascii", errors="replace").decode("ascii"))
    print("=" * 50 + "\n")
    
    # We write the code to a temporary file to execute it
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as temp_file:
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
        # Run the code as a subprocess in the active environment
        result = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds
        )
        
        output = result.stdout
        error = result.stderr
        
        if result.returncode != 0:
            print(f"[PYTHON-SANDBOX] [FAIL] Execution Failed (Return Code: {result.returncode})")
            if error:
                print(f"[PYTHON-SANDBOX] Error Output:\n{error.strip()}")
            return f"EXECUTION ERROR:\n{error.strip()}"
            
        print(f"[PYTHON-SANDBOX] [OK] Execution Successful. Output length: {len(output)} chars")
        if not output.strip():
            return "Execution successful, but no output was printed. Please ensure you use print() to output results."
            
        return output.strip()
        
    except subprocess.TimeoutExpired:
        print(f"[PYTHON-SANDBOX] [TIMEOUT] Execution Timed Out after {timeout_seconds} seconds.")
        return f"EXECUTION ERROR: Script timed out after {timeout_seconds} seconds. Please optimize the code or avoid infinite loops."
    except Exception as e:
        print(f"[PYTHON-SANDBOX] [ERROR] Unexpected Error: {str(e)}")
        return f"EXECUTION ERROR: {str(e)}"
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)
