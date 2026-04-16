"""Telegram + Vertex AI self-evolving agent PoC.

This script:
- Accepts Telegram messages from exactly one authorized user.
- Sends user prompts into a persistent Vertex AI chat session.
- Executes commands returned in one markdown bash block.
- Uses a self-correction loop (up to 3 attempts) when command execution fails.
"""

import logging
import os
from pathlib import Path
import re
import subprocess
import traceback
from typing import Optional

import vertexai
from dotenv import load_dotenv
from google.api_core import exceptions as gax_exceptions
from telegram import Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from vertexai.generative_models import GenerativeModel


BASE_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = BASE_DIR / "tools"

# Load project-local environment variables from .env when present.
load_dotenv(BASE_DIR / ".env")


# -----------------------------
# Configuration
# -----------------------------
PROJECT_ID = os.getenv("VERTEX_PROJECT_ID", "YOUR_PROJECT_ID")
LOCATION = "us-central1"
MODEL_NAME = os.getenv("VERTEX_MODEL", "gemini-2.5-flash")
MODEL_FALLBACKS = os.getenv(
    "VERTEX_MODEL_FALLBACKS",
    "",
)

# Security gate: only this Telegram user id is allowed to interact.
DEFAULT_AUTHORIZED_USER_ID = 123456789
AUTHORIZED_USER_ID = int(os.getenv("AUTHORIZED_USER_ID", str(DEFAULT_AUTHORIZED_USER_ID)))

# Telegram bot token from BotFather.
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN")

# Command execution settings.
MAX_RETRY_TURNS = 3
COMMAND_TIMEOUT_SECONDS = 180


SYSTEM_PROMPT = """
You are an autonomous Ubuntu AI agent.

Rules you must follow:
1) When you want commands executed, return exactly one markdown bash block:
```bash
# commands here
```
Do not output multiple bash blocks.

2) For complex tasks or reusable capabilities, do not rely on one-liners.
Write a full Python or Bash script into ./tools/ using this pattern:
cat << 'EOF' > ./tools/filename
...script...
EOF
Then execute that file.

3) Think step-by-step internally, but keep your visible response concise.

4) If execution fails, you will receive the exact error trace.
You must fix your command/script and return a corrected single bash block.

5) Prefer safe, idempotent operations. Avoid destructive commands unless explicitly requested.
""".strip()


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("self_evolving_vertex_agent")

USAGE_TEXT = (
    "Bot is online.\n\n"
    "How to use:\n"
    "- Send any text prompt to run tasks.\n"
    "- If the AI returns one ```bash``` block, commands are executed locally.\n"
    "- Output is sent back to this chat.\n"
    "- Use /new to start a fresh AI session (clear chat memory).\n"
    "- Use /start to show this help again."
)


def build_model_candidates() -> list[str]:
    """Build a de-duplicated ordered model candidate list."""
    candidates: list[str] = [MODEL_NAME]
    candidates.extend([m.strip() for m in MODEL_FALLBACKS.split(",") if m.strip()])

    seen = set()
    ordered: list[str] = []
    for candidate in candidates:
        if candidate not in seen:
            ordered.append(candidate)
            seen.add(candidate)
    return ordered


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


async def send_long_message(update: Update, text: str) -> None:
    """Send Telegram-safe chunks (max ~4096 chars)."""
    if not update.message:
        return

    max_len = 3900
    if len(text) <= max_len:
        await update.message.reply_text(text)
        return

    for i in range(0, len(text), max_len):
        await update.message.reply_text(text[i : i + max_len])


async def send_interpreted_success(
    update: Update,
    commands: str,
    stdout: str,
    stderr: str,
) -> None:
    """Ask model to interpret successful command output and send to user."""
    output = stdout.strip() or "(Command succeeded with no stdout output.)"
    success_trace = format_success_trace(commands, output, stderr)

    interpretation_prompt = (
        "The command succeeded with this output:\n\n"
        f"{success_trace}\n\n"
        "Interpret this result for the user in plain language. "
        "Keep it concise and useful. "
        "Do NOT return any bash block."
    )

    interpreted_response = runtime.ask(interpretation_prompt)
    interpreted_commands = extract_bash_block(interpreted_response)

    # Guardrail: if model still returns a bash block, fall back to raw output.
    if interpreted_commands:
        await send_long_message(update, output)
    else:
        final_message = interpreted_response.strip() or output
        await send_long_message(update, final_message)


class AgentRuntime:
    """Holds Vertex model + persistent chat session memory."""

    def __init__(self) -> None:
        vertexai.init(project=PROJECT_ID, location=LOCATION)
        self.model_candidates = build_model_candidates()
        self.current_model_index = 0
        self.current_model_name: Optional[str] = None
        self.model: Optional[GenerativeModel] = None
        self.chat = None

    def _start_chat_for_current_model(self) -> None:
        self.current_model_name = self.model_candidates[self.current_model_index]
        self.model = GenerativeModel(
            self.current_model_name,
            system_instruction=[SYSTEM_PROMPT],
        )
        self.chat = self.model.start_chat()
        logger.info("Using Vertex model: %s", self.current_model_name)

    def ask(self, prompt: str) -> str:
        last_error: Optional[Exception] = None

        while self.current_model_index < len(self.model_candidates):
            if self.chat is None:
                self._start_chat_for_current_model()

            try:
                response = self.chat.send_message(prompt)
                text = getattr(response, "text", "") or ""
                return text.strip()
            except gax_exceptions.NotFound as exc:
                last_error = exc
                logger.warning(
                    "Model not found or inaccessible: %s",
                    self.current_model_name,
                )
                self.current_model_index += 1
                self.chat = None
                self.model = None
                self.current_model_name = None

        configured = ", ".join(self.model_candidates)
        raise RuntimeError(
            "No accessible Vertex model found. "
            f"Tried: {configured}. "
            "Set VERTEX_MODEL to a model your project can access, "
            "or set VERTEX_MODEL_FALLBACKS with valid alternatives."
        ) from last_error

    def reset_session(self) -> None:
        """Reset in-memory conversation while keeping model preferences."""
        if self.model is not None and self.current_model_name is not None:
            self.chat = self.model.start_chat()
            logger.info("Chat session reset on model: %s", self.current_model_name)
            return

        # If no model was initialized yet, reset selection state.
        self.current_model_index = 0
        self.current_model_name = None
        self.model = None
        self.chat = None
        logger.info("Chat session reset. Model will initialize on next message.")


runtime = AgentRuntime()


async def handle_new_session(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reset chat memory for the authorized user via /new."""
    del context

    if not update.message or not update.effective_user:
        return

    if update.effective_user.id != AUTHORIZED_USER_ID:
        logger.warning("Ignored unauthorized user id=%s", update.effective_user.id)
        return

    runtime.reset_session()
    await send_long_message(update, "Started a new session. Previous chat memory was cleared.")


async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show usage help to the authorized user via /start."""
    del context

    if not update.message or not update.effective_user:
        return

    if update.effective_user.id != AUTHORIZED_USER_ID:
        logger.warning("Ignored unauthorized user id=%s", update.effective_user.id)
        return

    await send_long_message(update, USAGE_TEXT)


async def post_startup_message(app: Application) -> None:
    """Best-effort startup help message to authorized user."""
    try:
        await app.bot.send_message(chat_id=AUTHORIZED_USER_ID, text=USAGE_TEXT)
    except Exception as exc:
        # This can fail if user never opened the bot chat. Keep startup non-fatal.
        logger.info("Startup usage message skipped: %s", exc)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Main bot loop: authorize user, ask model, execute, self-correct on errors."""
    del context

    if not update.message or not update.effective_user:
        return

    # Hard gate: ignore unauthorized users completely.
    if update.effective_user.id != AUTHORIZED_USER_ID:
        logger.warning("Ignored unauthorized user id=%s", update.effective_user.id)
        return

    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    try:
        ai_response = runtime.ask(user_text)
        bash_commands = extract_bash_block(ai_response)

        # If the model returns normal text, pass it through.
        if not bash_commands:
            await send_long_message(update, ai_response or "(AI returned no text.)")
            return

        # Execute + self-correction loop (max 3 turns).
        for attempt in range(1, MAX_RETRY_TURNS + 1):
            success, stdout, stderr, return_code = run_bash(bash_commands)

            if success:
                await send_interpreted_success(update, bash_commands, stdout, stderr)
                return

            error_trace = format_error_trace(bash_commands, stdout, stderr, return_code)

            # Fast local recovery for transient wttr.in curl failures.
            recovery_command = build_curl_recovery_command(bash_commands, return_code, stderr)
            if recovery_command:
                logger.info("Trying automatic curl recovery command for transient network failure.")
                rec_success, rec_stdout, rec_stderr, rec_return_code = run_bash(recovery_command)
                if rec_success:
                    await send_interpreted_success(update, recovery_command, rec_stdout, rec_stderr)
                    return

                recovery_error_trace = format_error_trace(
                    recovery_command,
                    rec_stdout,
                    rec_stderr,
                    rec_return_code,
                )
                error_trace += (
                    "\n\nAutomatic recovery attempt also failed:\n\n"
                    f"{recovery_error_trace}"
                )

            if attempt >= MAX_RETRY_TURNS:
                await send_long_message(
                    update,
                    "Execution failed after 3 attempts.\n\n" + error_trace,
                )
                return

            correction_prompt = (
                "The command failed with this error:\n\n"
                f"{error_trace}\n\n"
                "Fix your code and try again. "
                "Return exactly one corrected ```bash ... ``` block."
            )
            ai_response = runtime.ask(correction_prompt)
            bash_commands = extract_bash_block(ai_response)

            if not bash_commands:
                # One strict re-ask for a corrected bash block.
                strict_prompt = (
                    "You must return exactly one ```bash ... ``` block only. "
                    "No prose. Provide corrected commands now."
                )
                strict_response = runtime.ask(strict_prompt)
                strict_commands = extract_bash_block(strict_response)

                if strict_commands:
                    bash_commands = strict_commands
                    continue

                # If the model still provides useful prose, surface it instead
                # of reporting an internal formatting failure.
                fallback_text = (ai_response or strict_response or "").strip()
                if fallback_text:
                    await send_long_message(update, fallback_text)
                else:
                    await send_long_message(
                        update,
                        "Execution failed and no corrected bash block was returned.",
                    )
                return

    except subprocess.TimeoutExpired as exc:
        await send_long_message(
            update,
            f"Command timed out after {COMMAND_TIMEOUT_SECONDS}s.\n\n{str(exc)}",
        )
    except RuntimeError as exc:
        await send_long_message(update, f"Configuration/model error:\n\n{str(exc)}")
    except Exception:
        await send_long_message(update, "Internal error:\n\n" + traceback.format_exc())


def main() -> None:
    if PROJECT_ID == "YOUR_PROJECT_ID":
        raise RuntimeError("Set VERTEX_PROJECT_ID or update PROJECT_ID in the script.")
    if BOT_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN or update BOT_TOKEN in the script.")
    if AUTHORIZED_USER_ID == DEFAULT_AUTHORIZED_USER_ID:
        logger.warning(
            "Using default AUTHORIZED_USER_ID. Set AUTHORIZED_USER_ID env var or update the script."
        )

    ensure_tools_dir()

    app = ApplicationBuilder().token(BOT_TOKEN).post_init(post_startup_message).build()
    app.add_handler(CommandHandler("start", handle_start))
    app.add_handler(CommandHandler("new", handle_new_session))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info("Bot started. Waiting for messages...")
    app.run_polling(close_loop=False)


if __name__ == "__main__":
    main()
