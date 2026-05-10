"""Tests for logging config."""

import logging

from dsr.logging_config import configure_logging


def test_configure_logging_idempotent() -> None:
    logger = logging.getLogger("dsr")
    logger.handlers.clear()

    configure_logging(logging.DEBUG)
    first_count = len(logger.handlers)
    configure_logging(logging.INFO)
    second_count = len(logger.handlers)

    assert first_count == 1
    assert second_count == 1
    assert logger.level == logging.INFO
