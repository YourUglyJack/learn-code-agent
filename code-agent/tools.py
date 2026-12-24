import os
import subprocess

# 工具说明书
TOOLS = [
    {
        "name": "bash",
        "description": "Run a shell cmd in the current working directory",
        "input_schema": { # json schema
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "the shell command to execute.",
                }
            },
            "required": ["command"],
        },
    }
]

# cmd 黑名单
DANGEROUS_PATTERNS = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
MAX_OUTPUT_CHARS = 50000

def run_bash(command: str) -> str:
    if any(pattern in command for pattern in DANGEROUS_PATTERNS):
        return "Error: Dangerous cmd"
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
        
        output = (result.stdout + result.stderr).strip()
        
        if not output:
            return "(no output)"
        if len(output) > MAX_OUTPUT_CHARS:
            return output[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
        return output
    except subprocess.TimeoutExpired:
        return "Error: cmd timed out after 120s"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"