"""Telegram handlers and orchestration loop for ram agent."""

import json
import logging
import re
import subprocess
import traceback
from typing import Optional

from telegram import Update
from telegram.ext import Application, ContextTypes

from ai_runtime import AgentRuntime
from config import (
    AGENT_NAME,
    AGENT_TITLE,
    AUTHORIZED_USER_ID,
    BASE_DIR,
    MAX_RETRY_TURNS,
    USAGE_TEXT,
)
from execution import (
    build_curl_recovery_command,
    extract_bash_block,
    format_error_trace,
    format_success_trace,
    run_bash,
)
from memory_store import MemoryStore


logger = logging.getLogger("self_evolving_vertex_agent")


class BotHandlers:
    """Orchestrates Telegram input, model calls, and command execution."""

    def __init__(
        self,
        runtime: AgentRuntime,
        memory_store: MemoryStore,
        command_timeout_seconds: int,
    ) -> None:
        self.runtime = runtime
        self.memory_store = memory_store
        self.command_timeout_seconds = command_timeout_seconds

    def _clip(self, text: str, max_len: int = 1200) -> str:
        """Bound memory/event payload size."""
        text = (text or "").strip()
        if len(text) <= max_len:
            return text
        return text[:max_len] + "..."

    def _build_self_prompt(self, inbox_text: str) -> str:
        """Compose a self-dialogue envelope with persistent memory context."""
        memory_context = self.memory_store.render_recent_context(limit=12, max_chars=2400)
        similar_context = self.memory_store.render_similar_context(inbox_text, limit=6, max_chars=2200)
        procedural_context = self.memory_store.render_procedural_context(
            inbox_text,
            limit=4,
            max_chars=1600,
        )
        return (
            f"Identity: {AGENT_NAME} ({AGENT_TITLE})\n"
            "Channel: authorized Telegram self-dialogue stream\n"
            "Runtime role: Linux root automation planner/executor\n\n"
            "Recent memory:\n"
            f"{memory_context}\n\n"
            "Similar episode summaries:\n"
            f"{similar_context}\n\n"
            "Relevant procedural skills:\n"
            f"{procedural_context}\n\n"
            "New self-message:\n"
            f"{inbox_text}\n\n"
            "Instructions:\n"
            "- Interpret this as your own internal intent from another interface.\n"
            "- If execution is needed, return exactly one bash block.\n"
            "- Otherwise, reply with concise operational reasoning."
        )

    def _extract_json_block(self, text: str) -> Optional[dict[str, object]]:
        """Extract first JSON object from response text or fenced json block."""
        text = (text or "").strip()
        if not text:
            return None

        fenced = re.search(r"```json\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        candidates = [fenced.group(1).strip()] if fenced else []
        candidates.append(text)

        for candidate in candidates:
            try:
                data = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
        return None

    def _run_reflection(
        self,
        episode_id: str,
        inbox_text: str,
        outcome_status: str,
        summary: str,
    ) -> None:
        """Run post-task reflection and store learning/proposal outputs."""
        reflection_prompt = (
            "Generate a concise structured reflection as JSON only.\n"
            "Schema:\n"
            "{\n"
            '  "what_worked": "...",\n'
            '  "what_failed": "...",\n'
            '  "root_cause": "...",\n'
            '  "next_strategy": "...",\n'
            '  "promote_skill": {"enabled": true|false, "notes": "..."},\n'
            '  "improvement_proposal": {\n'
            '    "enabled": true|false,\n'
            '    "title": "...",\n'
            '    "rationale": "...",\n'
            '    "change_commands": "...",\n'
            '    "validation_commands": "python3 -m compileall src"\n'
            "  }\n"
            "}\n\n"
            f"Episode status: {outcome_status}\n"
            f"Input: {inbox_text}\n"
            f"Outcome summary: {summary}\n"
            "Return JSON only."
        )

        reflection_response = self.runtime.ask(reflection_prompt)
        parsed = self._extract_json_block(reflection_response)
        if parsed is None:
            self.memory_store.add_reflection(
                episode_id,
                {
                    "parse_error": True,
                    "raw": self._clip(reflection_response, 1800),
                },
            )
            return

        self.memory_store.add_reflection(episode_id, parsed)

        promote_skill = parsed.get("promote_skill")
        if isinstance(promote_skill, dict) and bool(promote_skill.get("enabled")):
            self.memory_store.append_episode_event(
                episode_id,
                "reflection_skill_hint",
                self._clip(str(promote_skill.get("notes", "")), 500),
            )

        proposal = parsed.get("improvement_proposal")
        if not isinstance(proposal, dict) or not bool(proposal.get("enabled")):
            return

        change_commands = str(proposal.get("change_commands", "")).strip()
        title = str(proposal.get("title", "")).strip()
        rationale = str(proposal.get("rationale", "")).strip()
        validation_commands = str(proposal.get("validation_commands", "")).strip() or "python3 -m compileall src"
        if not change_commands or not title:
            return

        confidence = 0.5
        self.memory_store.add_improvement_proposal(
            episode_id=episode_id,
            title=title,
            rationale=rationale,
            change_commands=change_commands,
            validation_commands=validation_commands,
            confidence=confidence,
        )

    def _attempt_apply_pending_improvements(self) -> None:
        """Apply one pending improvement proposal if change + validation both pass."""
        pending = self.memory_store.get_pending_proposals(limit=1)
        if not pending:
            return

        proposal = pending[0]
        proposal_id = str(proposal.get("proposal_id", ""))
        change_commands = str(proposal.get("change_commands", "")).strip()
        validation_commands = str(proposal.get("validation_commands", "")).strip()
        if not proposal_id or not change_commands:
            return

        change_ok, change_stdout, change_stderr, _ = self._run_shell_inline(change_commands)
        if not change_ok:
            self.memory_store.update_proposal_status(
                proposal_id,
                "rejected",
                self._clip(f"change failed\nstdout:\n{change_stdout}\nstderr:\n{change_stderr}", 3800),
            )
            return

        validate_ok, validate_stdout, validate_stderr, _ = self._run_shell_inline(
            validation_commands or "python3 -m compileall src"
        )
        if not validate_ok:
            self.memory_store.update_proposal_status(
                proposal_id,
                "failed_validation",
                self._clip(
                    f"validation failed\nstdout:\n{validate_stdout}\nstderr:\n{validate_stderr}",
                    3800,
                ),
            )
            return

        self.memory_store.update_proposal_status(
            proposal_id,
            "applied",
            self._clip(
                f"change stdout:\n{change_stdout}\nvalidation stdout:\n{validate_stdout}",
                3800,
            ),
        )

    def _run_shell_inline(self, commands: str) -> tuple[bool, str, str, int]:
        """Run shell commands from proposal pipeline using same base dir/timeout settings."""
        completed = subprocess.run(
            commands,
            shell=True,
            cwd=str(BASE_DIR),
            executable="/bin/bash",
            capture_output=True,
            text=True,
            timeout=self.command_timeout_seconds,
        )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        return completed.returncode == 0, stdout, stderr, completed.returncode

    async def send_long_message(self, update: Update, text: str) -> None:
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
        self,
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
            "Interpret this result for your self-dialogue stream in plain language. "
            "Keep it concise and useful. "
            "Do NOT return any bash block."
        )

        interpreted_response = self.runtime.ask(interpretation_prompt)
        interpreted_commands = extract_bash_block(interpreted_response)

        # Guardrail: if model still returns a bash block, fall back to raw output.
        if interpreted_commands:
            await self.send_long_message(update, output)
        else:
            final_message = interpreted_response.strip() or output
            await self.send_long_message(update, final_message)

    async def handle_new_session(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Reset chat memory for the authorized user via /new."""
        del context

        if not update.message or not update.effective_user:
            return

        if update.effective_user.id != AUTHORIZED_USER_ID:
            logger.warning("Ignored unauthorized user id=%s", update.effective_user.id)
            return

        self.runtime.reset_session()
        self.memory_store.append_event(
            "session_reset",
            "Chat session reset requested from authorized self-stream.",
        )
        await self.send_long_message(
            update,
            "Started a new session. Chat memory was reset; persistent disk memory was kept.",
        )

    async def handle_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show usage help to the authorized user via /start."""
        logger.info(f"DEBUG: handle_start called from user_id={update.effective_user.id}")
        del context

        if not update.message or not update.effective_user:
            return

        if update.effective_user.id != AUTHORIZED_USER_ID:
            logger.warning("Ignored unauthorized user id=%s", update.effective_user.id)
            return

        await self.send_long_message(update, USAGE_TEXT)

    async def post_startup_message(self, app: Application) -> None:
        """Best-effort startup help message to authorized user."""
        try:
            await app.bot.send_message(chat_id=AUTHORIZED_USER_ID, text=USAGE_TEXT)
        except Exception as exc:
            # This can fail if user never opened the bot chat. Keep startup non-fatal.
            logger.info("Startup usage message skipped: %s", exc)

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Main bot loop: authorize user, ask model, execute, self-correct on errors."""
        logger.info(f"DEBUG: handle_text called from user_id={update.effective_user.id}")
        del context

        if not update.message or not update.effective_user:
            return

        # Hard gate: ignore unauthorized users completely.
        if update.effective_user.id != AUTHORIZED_USER_ID:
            logger.warning("Ignored unauthorized user id=%s", update.effective_user.id)
            return

        logger.info(f"DEBUG: Received message from user_id={update.effective_user.id}")
        user_text = (update.message.text or "").strip()
        if not user_text:
            return

        episode_id = self.memory_store.start_episode(user_text)

        try:
            self.memory_store.append_episode_event(episode_id, "self_inbox", self._clip(user_text))

            prompt = self._build_self_prompt(user_text)
            ai_response = self.runtime.ask(prompt)
            bash_commands = extract_bash_block(ai_response)

            # If the model returns normal text, pass it through.
            if not bash_commands:
                self.memory_store.append_episode_event(
                    episode_id,
                    "model_reply",
                    self._clip(ai_response or ""),
                )
                self.memory_store.close_episode(episode_id, "text_response", self._clip(ai_response or ""))
                self._run_reflection(
                    episode_id,
                    user_text,
                    "text_response",
                    self._clip(ai_response or ""),
                )
                self._attempt_apply_pending_improvements()
                await self.send_long_message(update, ai_response or "(AI returned no text.)")
                return

            self.memory_store.append_episode_event(episode_id, "planned_command", self._clip(bash_commands))

            # Execute + self-correction loop (max 3 turns).
            for attempt in range(1, MAX_RETRY_TURNS + 1):
                success, stdout, stderr, return_code = run_bash(bash_commands)

                if success:
                    self.memory_store.append_episode_event(
                        episode_id,
                        "command_success",
                        self._clip(stdout or "[empty stdout]"),
                        meta={"command": self._clip(bash_commands, 400), "stderr": self._clip(stderr, 400)},
                    )
                    promoted = self.memory_store.maybe_promote_skill(
                        command_text=bash_commands,
                        episode_id=episode_id,
                        notes="Auto-promoted from repeated successful execution.",
                        threshold=3,
                    )
                    if promoted:
                        self.memory_store.append_episode_event(
                            episode_id,
                            "skill_promoted",
                            self._clip(str(promoted.get("command_template", "")), 500),
                        )
                    summary = self._clip(
                        f"Command succeeded. stdout={stdout or '[empty]'} stderr={stderr or '[empty]'}",
                        1600,
                    )
                    self.memory_store.close_episode(episode_id, "success", summary)
                    self._run_reflection(episode_id, user_text, "success", summary)
                    self._attempt_apply_pending_improvements()
                    await self.send_interpreted_success(update, bash_commands, stdout, stderr)
                    return

                error_trace = format_error_trace(bash_commands, stdout, stderr, return_code)
                self.memory_store.append_episode_event(
                    episode_id,
                    "command_failure",
                    self._clip(error_trace),
                    meta={"attempt": attempt},
                )

                # Fast local recovery for transient wttr.in curl failures.
                recovery_command = build_curl_recovery_command(bash_commands, return_code, stderr)
                if recovery_command:
                    logger.info("Trying automatic curl recovery command for transient network failure.")
                    rec_success, rec_stdout, rec_stderr, rec_return_code = run_bash(recovery_command)
                    if rec_success:
                        self.memory_store.append_episode_event(
                            episode_id,
                            "recovery_success",
                            self._clip(rec_stdout or "[empty stdout]"),
                            meta={"command": self._clip(recovery_command, 400)},
                        )
                        summary = self._clip(
                            f"Recovery command succeeded. stdout={rec_stdout or '[empty]'} stderr={rec_stderr or '[empty]'}",
                            1600,
                        )
                        self.memory_store.close_episode(episode_id, "success_recovery", summary)
                        self._run_reflection(episode_id, user_text, "success_recovery", summary)
                        self._attempt_apply_pending_improvements()
                        await self.send_interpreted_success(
                            update,
                            recovery_command,
                            rec_stdout,
                            rec_stderr,
                        )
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
                    fail_summary = self._clip(
                        "Execution failed after max retries. " + error_trace,
                        1800,
                    )
                    self.memory_store.close_episode(episode_id, "failed", fail_summary)
                    self._run_reflection(episode_id, user_text, "failed", fail_summary)
                    self._attempt_apply_pending_improvements()
                    await self.send_long_message(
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
                ai_response = self.runtime.ask(correction_prompt)
                bash_commands = extract_bash_block(ai_response)
                self.memory_store.append_episode_event(
                    episode_id,
                    "correction_turn",
                    self._clip(ai_response or ""),
                )

                if not bash_commands:
                    # One strict re-ask for a corrected bash block.
                    strict_prompt = (
                        "You must return exactly one ```bash ... ``` block only. "
                        "No prose. Provide corrected commands now."
                    )
                    strict_response = self.runtime.ask(strict_prompt)
                    strict_commands = extract_bash_block(strict_response)
                    self.memory_store.append_episode_event(
                        episode_id,
                        "strict_correction_turn",
                        self._clip(strict_response or ""),
                    )

                    if strict_commands:
                        bash_commands = strict_commands
                        continue

                    # If the model still provides useful prose, surface it instead
                    # of reporting an internal formatting failure.
                    fallback_text = (ai_response or strict_response or "").strip()
                    if fallback_text:
                        self.memory_store.close_episode(
                            episode_id,
                            "fallback_text",
                            self._clip(fallback_text, 1500),
                        )
                        self._run_reflection(
                            episode_id,
                            user_text,
                            "fallback_text",
                            self._clip(fallback_text, 1500),
                        )
                        self._attempt_apply_pending_improvements()
                        await self.send_long_message(update, fallback_text)
                    else:
                        self.memory_store.close_episode(
                            episode_id,
                            "failed_no_correction",
                            "Execution failed and no corrected bash block was returned.",
                        )
                        self._run_reflection(
                            episode_id,
                            user_text,
                            "failed_no_correction",
                            "Execution failed and no corrected bash block was returned.",
                        )
                        self._attempt_apply_pending_improvements()
                        await self.send_long_message(
                            update,
                            "Execution failed and no corrected bash block was returned.",
                        )
                    return

        except subprocess.TimeoutExpired as exc:
            timeout_summary = self._clip(str(exc), 1200)
            self.memory_store.close_episode(
                episode_id,
                "timeout",
                timeout_summary,
            )
            self._run_reflection(episode_id, user_text, "timeout", timeout_summary)
            self._attempt_apply_pending_improvements()
            await self.send_long_message(
                update,
                f"Command timed out after {self.command_timeout_seconds}s.\n\n{str(exc)}",
            )
        except RuntimeError as exc:
            runtime_summary = self._clip(str(exc), 1200)
            self.memory_store.close_episode(
                episode_id,
                "runtime_error",
                runtime_summary,
            )
            self._run_reflection(episode_id, user_text, "runtime_error", runtime_summary)
            self._attempt_apply_pending_improvements()
            await self.send_long_message(update, f"Configuration/model error:\n\n{str(exc)}")
        except Exception:
            internal_summary = "Unhandled exception during task execution."
            self.memory_store.close_episode(
                episode_id,
                "internal_error",
                internal_summary,
            )
            self._run_reflection(episode_id, user_text, "internal_error", internal_summary)
            self._attempt_apply_pending_improvements()
            await self.send_long_message(update, "Internal error:\n\n" + traceback.format_exc())
