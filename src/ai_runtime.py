"""Vertex AI runtime with model fallback and session reset support."""

import logging
from typing import Optional

from google.api_core import exceptions as gax_exceptions

try:
    from google import genai
    from google.genai import types as genai_types

    HAS_GENAI = True
except ImportError:
    genai = None
    genai_types = None
    HAS_GENAI = False

from config import LOCATION, PROJECT_ID, SYSTEM_PROMPT, build_model_candidates


logger = logging.getLogger("self_evolving_vertex_agent")


class AgentRuntime:
    """Holds Vertex model + persistent chat session memory."""

    def __init__(self) -> None:
        self.model_candidates = build_model_candidates()
        self.current_model_index = 0
        self.current_model_name: Optional[str] = None

        # Use Google Gen AI SDK by default to avoid deprecated Vertex module APIs.
        self.backend = "google-genai" if HAS_GENAI else "vertexai-legacy"
        self.client = None
        self.model = None
        self.chat = None
        self._chat_uses_system_instruction = False

        if self.backend == "google-genai":
            self.client = genai.Client(
                vertexai=True,
                project=PROJECT_ID,
                location=LOCATION,
            )
            logger.info("Using AI backend: google-genai")
        else:
            # Legacy fallback kept for environments that have not installed google-genai yet.
            import vertexai
            from vertexai.generative_models import GenerativeModel

            vertexai.init(project=PROJECT_ID, location=LOCATION)
            self.model = None
            self._legacy_model_cls = GenerativeModel
            logger.warning(
                "Using legacy Vertex generative_models backend. "
                "Install google-genai to remove deprecation warnings and future breakage."
            )

    def _start_chat_for_current_model(self) -> None:
        self.current_model_name = self.model_candidates[self.current_model_index]
        self._chat_uses_system_instruction = False

        if self.backend == "google-genai":
            assert self.client is not None
            # Preferred path: configure system instruction at chat creation.
            try:
                config = genai_types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
                self.chat = self.client.chats.create(model=self.current_model_name, config=config)
                self._chat_uses_system_instruction = True
            except TypeError:
                # Backward-compatible fallback for earlier google-genai versions.
                self.chat = self.client.chats.create(model=self.current_model_name)
            except Exception:
                # If config shape drifts, keep service online by creating chat without config.
                self.chat = self.client.chats.create(model=self.current_model_name)
        else:
            self.model = self._legacy_model_cls(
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
                if self.backend == "google-genai" and not self._chat_uses_system_instruction:
                    # Fallback for older SDKs where chat config may not support system instruction.
                    payload = (
                        f"System instruction:\n{SYSTEM_PROMPT}\n\n"
                        f"Message:\n{prompt}"
                    )
                    response = self.chat.send_message(payload)
                else:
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
        if self.current_model_name is not None:
            if self.backend == "google-genai":
                self.chat = None
                self._start_chat_for_current_model()
            else:
                if self.model is not None:
                    self.chat = self.model.start_chat()
                else:
                    self.chat = None
            logger.info("Chat session reset on model: %s", self.current_model_name)
            return

        # If no model was initialized yet, reset selection state.
        self.current_model_index = 0
        self.current_model_name = None
        self.model = None
        self.chat = None
        self._chat_uses_system_instruction = False
        logger.info("Chat session reset. Model will initialize on next message.")
