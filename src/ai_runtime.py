"""Vertex AI runtime with model fallback and rate-limit retry support."""

import logging
import time
from typing import Optional

from google.api_core import exceptions as gax_exceptions

try:
    from google import genai
    from google.genai import types as genai_types
    from google.genai.errors import ClientError
    HAS_GENAI = True
except ImportError:
    genai = None
    genai_types = None
    ClientError = Exception
    HAS_GENAI = False

from config import LOCATION, PROJECT_ID, SYSTEM_PROMPT, build_model_candidates


logger = logging.getLogger("self_evolving_vertex_agent")


class AgentRuntime:
    """Holds Vertex model + persistent chat session memory."""

    def __init__(self) -> None:
        self.model_candidates = build_model_candidates()
        self.current_model_index = 0
        self.current_model_name: Optional[str] = None

        # Use Google Gen AI SDK by default.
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
            import vertexai
            from vertexai.generative_models import GenerativeModel
            vertexai.init(project=PROJECT_ID, location=LOCATION)
            self._legacy_model_cls = GenerativeModel
            logger.warning("Using legacy Vertex backend.")

    def _start_chat_for_current_model(self) -> None:
        self.current_model_name = self.model_candidates[self.current_model_index]
        self._chat_uses_system_instruction = False

        if self.backend == "google-genai":
            assert self.client is not None
            try:
                config = genai_types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
                self.chat = self.client.chats.create(model=self.current_model_name, config=config)
                self._chat_uses_system_instruction = True
            except Exception:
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

            # Retry loop for 429 RESOURCE_EXHAUSTED
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    if self.backend == "google-genai" and not self._chat_uses_system_instruction:
                        payload = f"System instruction:\n{SYSTEM_PROMPT}\n\nMessage:\n{prompt}"
                        response = self.chat.send_message(payload)
                    else:
                        response = self.chat.send_message(prompt)
                    
                    text = getattr(response, "text", "") or ""
                    return text.strip()

                except ClientError as exc:
                    # Check for 429 explicitly
                    if hasattr(exc, "status_code") and exc.status_code == 429:
                        wait_time = (attempt + 1) * 5
                        logger.warning("Rate limit (429) hit. Waiting %ss before retry...", wait_time)
                        time.sleep(wait_time)
                        continue
                    raise exc # Re-raise if not 429
                except gax_exceptions.ResourceExhausted as exc:
                    wait_time = (attempt + 1) * 5
                    logger.warning("ResourceExhausted (429) hit. Waiting %ss before retry...", wait_time)
                    time.sleep(wait_time)
                    continue
                except gax_exceptions.NotFound as exc:
                    last_error = exc
                    logger.warning("Model not found: %s", self.current_model_name)
                    self.current_model_index += 1
                    self.chat = None
                    self.model = None
                    self.current_model_name = None
                    break # Move to next model candidate
                except Exception as exc:
                    # Log other exceptions and fail this attempt
                    logger.error("API Error: %s", exc)
                    raise exc

            if self.current_model_name is None:
                continue # Moved to next model in NotFound block
            
            # If we exhausted retries for 429 on this model, try the next fallback model
            logger.error("Exhausted retries for model %s. Switching to fallback.", self.current_model_name)
            self.current_model_index += 1
            self.chat = None
            self.model = None
            self.current_model_name = None

        configured = ", ".join(self.model_candidates)
        raise RuntimeError(
            f"No accessible Vertex model found after retries. Tried: {configured}."
        ) from last_error

    def reset_session(self) -> None:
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

        self.current_model_index = 0
        self.current_model_name = None
        self.model = None
        self.chat = None
        self._chat_uses_system_instruction = False
