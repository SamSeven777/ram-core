"""Telegram + Vertex AI self-evolving agent bootstrap entrypoint."""

import logging

from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters

from ai_runtime import AgentRuntime
from config import (
    AUTHORIZED_USER_ID,
    BOT_TOKEN,
    COMMAND_TIMEOUT_SECONDS,
    DEFAULT_AUTHORIZED_USER_ID,
    PROJECT_ID,
)
from execution import ensure_tools_dir
from handlers import BotHandlers
from memory_store import MemoryStore


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("self_evolving_vertex_agent")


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

    runtime = AgentRuntime()
    memory_store = MemoryStore()
    bot_handlers = BotHandlers(
        runtime=runtime,
        memory_store=memory_store,
        command_timeout_seconds=COMMAND_TIMEOUT_SECONDS,
    )

    app = ApplicationBuilder().token(BOT_TOKEN).post_init(bot_handlers.post_startup_message).build()
    app.add_handler(CommandHandler("start", bot_handlers.handle_start))
    app.add_handler(CommandHandler("new", bot_handlers.handle_new_session))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, bot_handlers.handle_text))

    logger.info("Bot started. Waiting for messages...")
    app.run_polling(close_loop=False)


if __name__ == "__main__":
    main()
