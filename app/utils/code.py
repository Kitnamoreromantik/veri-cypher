import re
import asyncio
import json
import time

from langchain_core.messages import SystemMessage
from utils.logger import logger
from utils.llm_usage import (
    USAGE_SESSION_KEY,
    record_response_usage,
    unwrap_invocation_result,
)
from utils.session import get_session


class LLMInvocationError(RuntimeError):
    """Raised when an LLM node exhausts all configured API retry attempts."""

    def __init__(
        self,
        *,
        node_name: str,
        attempts: int,
        timeout_seconds: int,
        last_error: str | None = None,
        failure_kind: str = "llm_api_retry_exhausted",
    ) -> None:
        self.node_name = node_name
        self.attempts = attempts
        self.timeout_seconds = timeout_seconds
        self.last_error = last_error
        self.failure_kind = failure_kind

        details = (
            f"{node_name} LLM invocation failed after {attempts} attempt(s); "
            "aborting experiment shard to avoid recording unanswered questions."
        )
        if last_error:
            details = f"{details} Last failure: {last_error}"
        super().__init__(details)


COMPACT_STRUCTURED_OUTPUT_RETRY_INSTRUCTION = (
    "The previous LLM response exceeded the completion limit and could not be "
    "parsed. Retry the same task, but return only the requested structured "
    "output. Keep every free-text field under 350 characters. Do not include "
    "step-by-step reasoning, markdown, bullet lists, examples, or restated "
    "inputs."
)


def clean_llm_code(code: str) -> str:
    return (
        code.replace("\\n", " ")
        .replace("\n", " ")
        .replace("\\t", " ")
        .replace("\t", " ")
        .replace('\\"', '"')
        .replace("\\\\", "\\")
        .strip()
    )


def extract_code_and_explanation(text: str) -> tuple[str, str]:
    """Split LLM output into code and explanation using regex and heuristics."""

    # Heuristic 1: fenced code blocks
    match = re.search(r"```(?:\w+)?\s*(.*?)```", text, flags=re.DOTALL)
    if match:
        code = match.group(1).strip()
        full_block = match.group(0)  # includes backticks and language tag
        explanation = text.replace(full_block, "").strip()
        return code, explanation

    # # Heuristic 2: plausible Cypher-like lines
    # lines = text.strip().splitlines()
    # cypher_lines = [line for line in lines if line.strip().lower().startswith((
    #     "match", "create", "merge", "return", "with", "call"))]

    # if cypher_lines:
    #     start = lines.index(cypher_lines[0])
    #     code = "\n".join(lines[start:])
    #     explanation = "\n".join(lines[:start])
    #     return code.strip(), explanation.strip()

    # Fallback
    return text.strip(), ""


def _is_non_retryable_llm_error(error: Exception) -> bool:
    """Return True for deterministic request-shape errors retrying cannot fix."""
    error_text = f"{type(error).__name__}: {error}".lower()
    return any(
        pattern in error_text
        for pattern in (
            "maximum context length",
            "context length is",
            "context window",
            "please reduce the length",
            "reduce the length of either",
        )
    )


def _is_completion_length_llm_error(error: object) -> bool:
    """Return True when the response, not the prompt, hit an output limit."""
    error_text = f"{type(error).__name__}: {error}".lower()
    return any(
        pattern in error_text
        for pattern in (
            "lengthfinishreasonerror",
            "length limit was reached",
            "finish_reason='length'",
            'finish_reason": "length"',
            "finish reason was length",
            "output token limit",
            "max_tokens",
        )
    )


def _with_compact_structured_output_retry(payload):
    """Add a terse-output instruction for retries after completion truncation."""
    if not isinstance(payload, list):
        return payload
    if payload and isinstance(payload[0], SystemMessage):
        return [
            SystemMessage(
                content=(
                    f"{payload[0].content}\n\n"
                    f"{COMPACT_STRUCTURED_OUTPUT_RETRY_INSTRUCTION}"
                )
            ),
            *payload[1:],
        ]
    return [
        SystemMessage(content=COMPACT_STRUCTURED_OUTPUT_RETRY_INSTRUCTION),
        *payload,
    ]


def _failure_kind_for_last_error(last_error: str | None) -> str:
    if last_error and _is_completion_length_llm_error(last_error):
        return "llm_completion_length_exceeded"
    return "llm_api_retry_exhausted"


async def try_invoke_with_retries(
    model,
    payload,
    max_retries=3,
    delay=1.0,
    timeout_seconds=120,
    node_name="LLM",
    raise_on_failure=True,
):
    """
    Attempts to invoke an asynchronous LLM model multiple times, retrying on errors or None responses.

    Args:
        model: The model object with an asynchronous `ainvoke(payload)` method.
        payload: The input payload to send to the model.
        max_retries (int, optional): Maximum number of attempts before giving up. Default is 3.
        delay (float, optional): Delay in seconds between retries. Default is 1.0.
        timeout_seconds (int, optional): Maximum seconds to wait for one API call.
        node_name (str, optional): Human-readable node name used in logs.

    Returns:
        The result of `model.ainvoke(payload)` if successful, otherwise None after all retries fail.

    Behavior:
        - Retries when `model.ainvoke(payload)` times out, raises an exception,
          or returns None.
        - Waits `delay` seconds between retries.
        - Logs retry attempts and failures.
    """
    max_retries = 3 if max_retries is None else int(max_retries)
    timeout_seconds = 120 if timeout_seconds is None else int(timeout_seconds)

    last_error: str | None = None
    compact_retry_applied = False
    for attempt in range(max_retries):
        attempt_no = attempt + 1
        started_at = time.monotonic()
        try:
            logger.info(
                "{} LLM request attempt {}/{} started; timeout={}s; messages={}",
                node_name,
                attempt_no,
                max_retries,
                timeout_seconds,
                len(payload),
            )
            result = await asyncio.wait_for(
                model.ainvoke(payload),
                timeout=timeout_seconds,
            )
            elapsed = time.monotonic() - started_at
            result, usage_source, parsing_error = unwrap_invocation_result(result)
            session = get_session()
            tracker = session.get(USAGE_SESSION_KEY) if session is not None else None
            record_response_usage(
                tracker,
                usage_source,
                node_name=node_name,
                attempt=attempt_no,
            )
            if parsing_error is not None:
                last_error = f"{type(parsing_error).__name__}: {parsing_error}"
                logger.warning(
                    "{} LLM request attempt {}/{} returned a structured-output "
                    "parsing error after {:.1f}s: {}",
                    node_name,
                    attempt_no,
                    max_retries,
                    elapsed,
                    parsing_error,
                )
                if (
                    _is_completion_length_llm_error(parsing_error)
                    and not compact_retry_applied
                    and attempt < max_retries - 1
                ):
                    payload = _with_compact_structured_output_retry(payload)
                    compact_retry_applied = True
                    logger.warning(
                        "{} LLM retry payload was tightened after a completion "
                        "length failure.",
                        node_name,
                    )
            elif result is not None:
                logger.info(
                    "{} LLM request attempt {}/{} succeeded in {:.1f}s",
                    node_name,
                    attempt_no,
                    max_retries,
                    elapsed,
                )
                return result
            else:
                last_error = "model returned None"
                logger.warning(
                    "{} LLM request attempt {}/{} returned None after {:.1f}s",
                    node_name,
                    attempt_no,
                    max_retries,
                    elapsed,
                )
        except TimeoutError:
            elapsed = time.monotonic() - started_at
            last_error = f"timeout after {elapsed:.1f}s"
            logger.warning(
                "{} LLM request attempt {}/{} timed out after {:.1f}s",
                node_name,
                attempt_no,
                max_retries,
                elapsed,
            )
        except Exception as e:
            elapsed = time.monotonic() - started_at
            last_error = f"{type(e).__name__}: {e}"
            if _is_non_retryable_llm_error(e):
                logger.error(
                    "{} LLM request failed after {:.1f}s with non-retryable "
                    "request size error: {}: {}",
                    node_name,
                    elapsed,
                    type(e).__name__,
                    e,
                )
                if raise_on_failure:
                    raise LLMInvocationError(
                        node_name=node_name,
                        attempts=attempt_no,
                        timeout_seconds=timeout_seconds,
                        last_error=last_error,
                        failure_kind="llm_context_length_exceeded",
                    )
                return None
            logger.warning(
                "{} LLM request attempt {}/{} failed after {:.1f}s: {}: {}",
                node_name,
                attempt_no,
                max_retries,
                elapsed,
                type(e).__name__,
                e,
            )
            if (
                _is_completion_length_llm_error(e)
                and not compact_retry_applied
                and attempt < max_retries - 1
            ):
                payload = _with_compact_structured_output_retry(payload)
                compact_retry_applied = True
                logger.warning(
                    "{} LLM retry payload was tightened after a completion "
                    "length failure.",
                    node_name,
                )

        if attempt < max_retries - 1:
            await asyncio.sleep(delay)

    logger.error(
        "{} LLM invocation failed after {} attempts.",
        node_name,
        max_retries,
    )
    if raise_on_failure:
        raise LLMInvocationError(
            node_name=node_name,
            attempts=max_retries,
            timeout_seconds=timeout_seconds,
            last_error=last_error,
            failure_kind=_failure_kind_for_last_error(last_error),
        )
    return None


def parse_llm_structured_output(output: str) -> dict | None:
    """
    Clean and safely parse structured JSON output from an LLM.

    Args:
        output (str): Raw JSON-like string from LLM.

    Returns:
        dict | None: Parsed dictionary with keys `node_labels` and `node_property_values`,
                     or None if parsing/validation fails.
    """
    cleaned = (
        output.removeprefix("```json")
        .removesuffix("```")
        .replace("\n", "")
        .replace("\r", "")
        .replace("\\", "")
        .strip()
    )

    # cleaned_json = cleaned.replace("(", "[").replace(")", "]").replace("None", "null")
    cleaned_json = cleaned.replace("None", "null")

    try:
        parsed = json.loads(cleaned_json)
        # if not isinstance(parsed, dict):
        #     return None
        # if "node_labels" not in parsed and "node_property_values" not in parsed:
        #     return None
        return parsed
    except json.JSONDecodeError:
        return None
