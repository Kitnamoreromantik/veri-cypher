import json
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from langchain_core.messages import BaseMessage
from loguru import logger
from rich.console import Console


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams: s.write(data)
    def flush(self):
        for s in self.streams: s.flush()


def configure_printing_to_cli_and_file(log_dir: str = "logs") -> None:
    """
    Configures the CLI output use Rich for better formatting in the console.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    log_path = f"{log_dir}/run_{timestamp}.txt"

    txt_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, txt_file)
    console = Console()

    return console


# Logging Setup:
def configure_logger(log_dir: str = "logs") -> None:
    
    Path(log_dir).mkdir(exist_ok=True)
    logger.remove()  # Remove default stderr sink
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    log_path = f"{log_dir}/run_{timestamp}.log"

    # Console output
    logger.add(
        sys.stderr,
        level="ERROR",
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    # File output
    logger.add(
        log_path,
        format="{level} | {name}:{function}():{line} | {message}",
        level="INFO",
        encoding="utf-8",
        colorize=False,
        enqueue=True,
    )

    # Redirect unhandled exceptions to loguru
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.opt(exception=(exc_type, exc_value, exc_traceback)).critical("Unhandled exception")

    sys.excepthook = handle_exception

    # logger.add(
    #     sys.stderr, 
    #     backtrace=True,
    #     colorize=True,
    #     diagnose=True,
    #     )


def serialize_message(msg: BaseMessage) -> dict:
    """Format LangChain messages for better readability in logs."""
    return {
        "type": msg.type,
        "content": msg.content,
        "metadata": getattr(msg, "response_metadata", {}),
        "kwargs": getattr(msg, "additional_kwargs", {}),
    }


def recursive_serialize(obj):
    """Recursively serialize LangChain messages or state."""
    if isinstance(obj, BaseMessage):
        return serialize_message(obj)
    elif is_dataclass(obj):
        return {k: recursive_serialize(v) for k, v in asdict(obj).items()}
    elif isinstance(obj, dict):
        return {k: recursive_serialize(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [recursive_serialize(i) for i in obj]
    else:
        return obj


def dump_pretty_json(obj) -> str:
    """Convert object to readable JSON string."""
    return json.dumps(recursive_serialize(obj), indent=4, ensure_ascii=False)


def log_banner(text: str, width: int=50, fill: str="="):
    line = fill * width
    message_line = f"\n{text} ".center(width, ' ')
    banner = f"\n{line}{message_line}\n{line}"
    logger.info("{}", banner)
