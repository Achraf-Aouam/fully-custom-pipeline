"""
Logging Utilities

Provides consistent logging setup for the enhanced pipeline.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logger(
    name: str = "enhanced_pipeline",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    console_output: bool = True,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """
    Setup logger with consistent formatting.

    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file
        console_output: Whether to output to console
        format_string: Custom format string (optional)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Default format
    if format_string is None:
        format_string = "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s"

    formatter = logging.Formatter(format_string, datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if log_file:
        # Create directory if needed
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "enhanced_pipeline") -> logging.Logger:
    """
    Get existing logger or create default one.

    Args:
        name: Logger name

    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)

    # If logger has no handlers, set it up with defaults
    if not logger.handlers:
        setup_logger(name)

    return logger


class PipelineLogger:
    """
    Context manager for pipeline logging with timing.
    """

    def __init__(self, name: str, logger: Optional[logging.Logger] = None):
        """
        Initialize pipeline logger.

        Args:
            name: Step/operation name
            logger: Logger instance (uses default if None)
        """
        self.name = name
        self.logger = logger or get_logger()
        self.start_time = None

    def __enter__(self):
        """Start timing and log entry."""
        self.start_time = datetime.now()
        self.logger.info(f"Starting: {self.name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Log completion with timing."""
        elapsed = (datetime.now() - self.start_time).total_seconds()

        if exc_type is not None:
            self.logger.error(f"Failed: {self.name} ({elapsed:.2f}s) - {exc_val}")
            return False  # Re-raise exception
        else:
            self.logger.info(f"Completed: {self.name} ({elapsed:.2f}s)")
            return True


def log_step(step_name: str, logger: Optional[logging.Logger] = None):
    """
    Decorator for logging pipeline steps with timing.

    Args:
        step_name: Name of the step
        logger: Logger instance (optional)

    Example:
        @log_step("OCR Processing")
        def process_ocr(image):
            ...
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            log = logger or get_logger()
            start_time = datetime.now()
            log.info(f"Starting: {step_name}")

            try:
                result = func(*args, **kwargs)
                elapsed = (datetime.now() - start_time).total_seconds()
                log.info(f"Completed: {step_name} ({elapsed:.2f}s)")
                return result
            except Exception as e:
                elapsed = (datetime.now() - start_time).total_seconds()
                log.error(f"Failed: {step_name} ({elapsed:.2f}s) - {str(e)}")
                raise

        return wrapper

    return decorator


def create_session_logger(
    output_dir: str, session_id: Optional[str] = None, level: int = logging.INFO
) -> logging.Logger:
    """
    Create logger for a pipeline session with timestamped log file.

    Args:
        output_dir: Directory to save logs
        session_id: Optional session identifier
        level: Logging level

    Returns:
        Configured logger
    """
    if session_id is None:
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_file = Path(output_dir) / "logs" / f"pipeline_{session_id}.log"

    logger = setup_logger(
        name=f"pipeline_{session_id}",
        level=level,
        log_file=str(log_file),
        console_output=True,
    )

    logger.info(f"Pipeline session started: {session_id}")
    logger.info(f"Log file: {log_file}")

    # Configure root logger and common submodule loggers to use same handlers
    # This ensures logs from all submodules are captured in the session log
    _configure_submodule_loggers(logger, level)

    return logger


def _configure_submodule_loggers(session_logger: logging.Logger, level: int):
    """
    Configure submodule loggers to use the same handlers as the session logger.

    This ensures that logs from modules like TableRecognitionManager are captured
    in the session log file and console output.

    Args:
        session_logger: The main session logger with configured handlers
        level: Logging level to apply
    """
    # List of submodule logger names to configure
    submodule_names = [
        "new_pipeline.table_recognition_manager",
        "new_pipeline.modules.table_classifier",
        "new_pipeline.modules.wired_table_recognizer",
        "new_pipeline.modules.wireless_table_recognizer",
        "new_pipeline.modules.orientation_detector",
        "new_pipeline.modules.rapid_ocr",
        "new_pipeline.modules.table_orientation_detector",
    ]

    for submodule_name in submodule_names:
        submodule_logger = logging.getLogger(submodule_name)
        submodule_logger.setLevel(level)
        # Remove any existing handlers
        submodule_logger.handlers.clear()
        # Add the session logger's handlers
        for handler in session_logger.handlers:
            submodule_logger.addHandler(handler)
        # Prevent propagation to avoid duplicate logs
        submodule_logger.propagate = False
