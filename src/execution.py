"""Command extraction, execution, and error/success tracing helpers."""

import os
import re
import subprocess
from typing import Optional

from config import BASE_DIR, COMMAND_TIMEOUT_SECONDS, TOOLS_DIR


def ensure_tools_dir() -> None:
    """Create the tools directory at startup."""
    os.makedirs(TOOLS_DIR, exist_ok=True)


def extract_bash_block(text: str) -> Optional[str]:
    """Return bash commands from the first markdown bash block, if present."""
    if not text:
        return None

    match = re.search(r"```bash\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if not match:
        return None

    commands = match.group(1).strip()
    return commands or None


def run_bash(commands: str) -> tuple[bool, str, str, int]:
    """Execute commands via /bin/bash and return status + outputs."""
    completed = subprocess.run(
        commands,
        shell=True,
        cwd=str(BASE_DIR),
        executable="/bin/bash",
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
    )

    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    return_code = completed.returncode

    # Treat zero exit code as success. Some tools (for example apt) print
    # warnings to stderr even when command execution is successful.
    success = return_code == 0
    return success, stdout, stderr, return_code


def format_error_trace(commands: str, stdout: str, stderr: str, return_code: int) -> str:
    """Create a detailed execution trace to feed back into the model."""
    return (
        "Command execution failed.\n"
        "--- COMMAND ---\n"
        f"{commands}\n"
        "--- RETURN CODE ---\n"
        f"{return_code}\n"
        "--- STDOUT ---\n"
        f"{stdout or '[empty]'}\n"
        "--- STDERR ---\n"
        f"{stderr or '[empty]'}"
    )


def format_success_trace(commands: str, stdout: str, stderr: str) -> str:
    """Create a success trace for model-side interpretation."""
    stderr_block = stderr if stderr.strip() else "[empty]"
    return (
        "Command execution succeeded.\n"
        "--- COMMAND ---\n"
        f"{commands}\n"
        "--- STDOUT ---\n"
        f"{stdout or '[empty]'}\n"
        "--- STDERR (warnings/info) ---\n"
        f"{stderr_block}"
    )


def build_curl_recovery_command(commands: str, return_code: int, stderr: str) -> Optional[str]:
    """Build a hardened fallback curl command for transient wttr.in failures."""
    if "curl" not in commands.lower() or "wttr.in" not in commands.lower():
        return None

    transient_codes = {6, 7, 28, 35, 52, 56}
    transient_signals = (
        "connection reset by peer",
        "recv failure",
        "timed out",
        "could not resolve host",
        "failed to connect",
        "empty reply from server",
    )
    stderr_lower = (stderr or "").lower()
    looks_transient = (return_code in transient_codes) or any(
        signal in stderr_lower for signal in transient_signals
    )
    if not looks_transient:
        return None

    # Extract path from wttr.in/<path> if present.
    match = re.search(r"(?:https?://)?wttr\.in/([^\s\"']+)", commands, re.IGNORECASE)
    city_path = match.group(1).lstrip("/") if match else ""

    url = f"https://wttr.in/{city_path}" if city_path else "https://wttr.in"
    if "?" not in url:
        url += "?format=3"

    return (
        "curl --fail --silent --show-error --http1.1 --ipv4 "
        "--retry 3 --retry-all-errors --retry-delay 2 --max-time 20 "
        f"-A 'Mozilla/5.0' '{url}'"
    )
