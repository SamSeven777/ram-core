"""The Sensory and Motor interface for R.A.M. (The Body)."""

import logging
import os
import subprocess
from typing import Optional, Tuple
from config import BASE_DIR, COMMAND_TIMEOUT_SECONDS

logger = logging.getLogger("ram_core.body")

class RAMBody:
    """Interface for physical host interactions."""

    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or str(BASE_DIR)
        self.timeout = COMMAND_TIMEOUT_SECONDS

    def execute_bash(self, commands: str) -> Tuple[bool, str, str, int]:
        """Motor function: Execute raw bash commands on the host."""
        logger.info("Executing bash commands...")
        try:
            completed = subprocess.run(
                commands,
                shell=True,
                cwd=self.base_dir,
                executable="/bin/bash",
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
            return completed.returncode == 0, stdout, stderr, completed.returncode
        except subprocess.TimeoutExpired as e:
            logger.error(f"Command timed out: {e}")
            return False, e.stdout.decode() if e.stdout else "", "Timeout Expired", 124
        except Exception as e:
            logger.error(f"Unexpected error in body execution: {e}")
            return False, "", str(e), 1

    def check_service(self, service_name: str) -> bool:
        """Sensory function: Check if a systemd service is active."""
        success, _, _, _ = self.execute_bash(f"systemctl is-active --quiet {service_name}")
        return success

    def restart_service(self, service_name: str) -> bool:
        """Motor function: Restart a systemd service."""
        success, _, _, _ = self.execute_bash(f"sudo systemctl restart {service_name}")
        return success

    def get_system_load(self) -> str:
        """Sensory function: Get current CPU load and memory usage."""
        _, stdout, _, _ = self.execute_bash("uptime && free -h")
        return stdout

