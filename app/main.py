import asyncio
import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from experiment_config import (
    DEFAULT_CONFIG_PATH,
    ExperimentCase,
    GraphConfig,
    PromptPaths,
    RuntimeConfig,
    expand_experiment_cases,
    load_experiment_config,
)
from graph import get_graph_initializer
from graph.states.state import MyState
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich import print
from rich.panel import Panel
from tqdm import tqdm
from utils.code import LLMInvocationError
from utils.logger import (
    configure_logger,
    configure_printing_to_cli_and_file,
    dump_pretty_json,
    log_banner,
    logger,
    recursive_serialize,
)
from utils.llm_usage import USAGE_SESSION_KEY, usage_snapshot
from utils.progress import update_progress
from utils.resume import resolve_resume_state
from utils.session import initialize_session
from memgraph_lifecycle import ensure_memgraph_running, load_graph_data

console = Console()


@dataclass(frozen=True)
class QuestionRunResult:
    """Selected output for one benchmark question."""

    predicted_answer: Any | None
    predicted_code: str | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        """Keep backwards-compatible two-value unpacking."""
        yield self.predicted_answer
        yield self.predicted_code


def experiment_result_row_for_json(row: dict[str, Any]) -> dict[str, Any]:
    """Return a result row without verbose LLM usage details."""
    output_row = dict(row)
    llm_usage = output_row.get("llm_usage")
    if isinstance(llm_usage, dict):
        usage = dict(llm_usage)
        usage.pop("by_node", None)
        usage.pop("calls", None)
        output_row["llm_usage"] = usage
    return output_row


def configure_case_logging(
    case_log_dir: str | Path,
    *,
    log_stem: str = "case",
) -> None:
    """Route logger output and printed panels into one case log directory."""
    global console
    configure_logger(
        str(case_log_dir),
        filename=f"{log_stem}.log",
        use_env=False,
    )
    console = configure_printing_to_cli_and_file(
        str(case_log_dir),
        filename=f"{log_stem}.txt",
        use_env=False,
    )


async def run_single_question(
    graph: CompiledStateGraph,
    question: str,
    question_number: int,
    max_attempts: int,
) -> QuestionRunResult:
    """
    Runs a single QA example through the pipeline.

    Args:
        graph (CompiledStateGraph): Compiled LangGraph instance.
        question (str): User question.
        question_number (int): Index of the question for logging.
        max_attempts (int): Maximum allowed query generation attempts before stopping.

    Returns:
        QuestionRunResult: Selected answer, query, and selection metadata.
    """
    print("\n")
    log_banner(f"QUESTION {question_number}: {question}", 100, "-")
    console.rule(f"[bold red]QUESTION {question_number}: {question}")

    initial_state = MyState(user_messages=[HumanMessage(content=question)])
    logger.info(f"Initial LangGraph state:\n\t{initial_state.to_pretty_json()}")

    config = RunnableConfig(
        callbacks=[],
        configurable={"thread_id": f"thread_{hash(question)}"},
    )
    final_state = None
    attempts = 0
    max_attempts_reached = False
    state_counter = 1
    attempt_records: list[dict[str, Any]] = []

    async for state in graph.astream(initial_state, config=config):
        logger.info(f"Output state:\n\t{dump_pretty_json(recursive_serialize(state))}")
        state_memory = graph.get_state(config=config)
        logger.info(f"Memory state {state_counter}: {state_memory}")
        final_state = state
        state_counter += 1

        # Count each full query attempt (i.e., runner executed) to limit if no convergence:
        if "🔄 Executor" in state:
            attempts += 1
            executor_state = state.get("🔄 Executor", {})
            attempt_records.append(_attempt_record_from_executor(attempts, executor_state))
            print(f"Query execution attempts made: {attempts}\n")

            if attempts >= max_attempts:
                max_attempts_reached = True

        if "⚖️ Query evaluator" in state:
            evaluator_state = state.get("⚖️ Query evaluator", {})
            _merge_evaluator_state(attempt_records, evaluator_state)
            if not max_attempts_reached:
                continue
            if evaluator_state.get("query_routing_decision") != "Accept":
                logger.warning(
                    f"Max query attempts ({attempts}) reached without acceptance. Stopped."
                )
                print(
                    Panel(
                        f"Max query attempts ({attempts}) reached without acceptance. Stopped.",
                        title="WARNING",
                        title_align="center",
                        expand=False,
                    )
                )
                return _select_nonconverged_question_result(
                    attempt_records,
                    evaluator_state=evaluator_state,
                    max_attempts_reached=True,
                )

    if final_state is None:
        return QuestionRunResult(
            predicted_answer=None,
            predicted_code=None,
            metadata=_selection_metadata(
                attempt_records,
                selected_attempt=None,
                converged=False,
                max_attempts_reached=max_attempts_reached,
                selected_attempt_policy="no_final_state",
            ),
        )

    if "📝 Interpreter" in final_state:
        interpreter_state = final_state.get("📝 Interpreter", {})
        return QuestionRunResult(
            predicted_answer=interpreter_state.get("response_interpretation", None),
            predicted_code=interpreter_state.get("query", None),
            metadata=_selection_metadata(
                attempt_records,
                selected_attempt=_latest_matching_attempt(
                    attempt_records,
                    interpreter_state.get("query", None),
                ),
                converged=True,
                max_attempts_reached=max_attempts_reached,
                selected_attempt_policy="interpreter",
            ),
        )

    executor_state = final_state.get("🔄 Executor", {})
    if not executor_state:
        executor_state = final_state.get("⚖️ Query evaluator", {})
    selected_attempt = _latest_matching_attempt(
        attempt_records,
        executor_state.get("query", None),
    )
    selected_policy = (
        "accepted"
        if executor_state.get("query_routing_decision") == "Accept"
        else "final"
    )
    return QuestionRunResult(
        predicted_answer=executor_state.get("query_result", None),
        predicted_code=executor_state.get("query", None),
        metadata=_selection_metadata(
            attempt_records,
            selected_attempt=selected_attempt,
            converged=executor_state.get("query_routing_decision") == "Accept"
            or "⚖️ Query evaluator" not in final_state,
            max_attempts_reached=max_attempts_reached,
            selected_attempt_policy=selected_policy,
        ),
    )


def _attempt_record_from_executor(
    attempt_number: int,
    executor_state: dict[str, Any],
) -> dict[str, Any]:
    query_result = executor_state.get("query_result", None)
    return {
        "attempt": attempt_number,
        "query": executor_state.get("query", None),
        "query_result": query_result,
        "execution_error": _extract_execution_error(query_result),
        "query_evaluation": None,
        "query_routing_decision": None,
        "query_feedback": None,
    }


def _merge_evaluator_state(
    attempt_records: list[dict[str, Any]],
    evaluator_state: dict[str, Any],
) -> None:
    if not attempt_records:
        return
    query = evaluator_state.get("query", None)
    attempt = _latest_matching_attempt(attempt_records, query) or attempt_records[-1]
    attempt["query_result"] = evaluator_state.get(
        "query_result",
        attempt.get("query_result"),
    )
    attempt["execution_error"] = _extract_execution_error(attempt.get("query_result"))
    attempt["query_evaluation"] = evaluator_state.get("query_evaluation", None)
    attempt["query_routing_decision"] = evaluator_state.get(
        "query_routing_decision",
        None,
    )
    attempt["query_feedback"] = evaluator_state.get("query_feedback", None)


def _latest_matching_attempt(
    attempt_records: list[dict[str, Any]],
    query: str | None,
) -> dict[str, Any] | None:
    if query is None:
        return attempt_records[-1] if attempt_records else None
    for attempt in reversed(attempt_records):
        if attempt.get("query") == query:
            return attempt
    return None


def _select_nonconverged_question_result(
    attempt_records: list[dict[str, Any]],
    *,
    evaluator_state: dict[str, Any],
    max_attempts_reached: bool,
) -> QuestionRunResult:
    final_attempt = _latest_matching_attempt(
        attempt_records,
        evaluator_state.get("query", None),
    )
    if final_attempt is None and attempt_records:
        final_attempt = attempt_records[-1]

    selected_attempt = final_attempt
    selected_policy = "final_failed_nonconverged"
    if _is_executable_attempt(final_attempt):
        selected_policy = "final_executable_nonconverged"
    else:
        executable_attempt = _latest_executable_attempt(attempt_records)
        if executable_attempt is not None:
            selected_attempt = executable_attempt
            selected_policy = "best_executable_fallback"

    predicted_answer = None
    predicted_code = evaluator_state.get("query", None)
    if selected_attempt is not None:
        predicted_answer = selected_attempt.get("query_result", None)
        predicted_code = selected_attempt.get("query", None)

    return QuestionRunResult(
        predicted_answer=predicted_answer,
        predicted_code=predicted_code,
        metadata=_selection_metadata(
            attempt_records,
            selected_attempt=selected_attempt,
            converged=False,
            max_attempts_reached=max_attempts_reached,
            selected_attempt_policy=selected_policy,
        ),
    )


def _latest_executable_attempt(
    attempt_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    for attempt in reversed(attempt_records):
        if _is_executable_attempt(attempt):
            return attempt
    return None


def _is_executable_attempt(attempt: dict[str, Any] | None) -> bool:
    return bool(
        attempt
        and attempt.get("query")
        and attempt.get("query_result") is not None
        and attempt.get("execution_error") is None
    )


def _extract_execution_error(query_result: Any) -> str | None:
    if isinstance(query_result, list) and len(query_result) == 1:
        row = query_result[0]
        if isinstance(row, dict) and set(row) == {"error"}:
            return str(row["error"])
    return None


def _selection_metadata(
    attempt_records: list[dict[str, Any]],
    *,
    selected_attempt: dict[str, Any] | None,
    converged: bool,
    max_attempts_reached: bool,
    selected_attempt_policy: str,
) -> dict[str, Any]:
    return {
        "converged": converged,
        "max_attempts_reached": max_attempts_reached,
        "selected_attempt": selected_attempt.get("attempt")
        if selected_attempt is not None
        else None,
        "selected_attempt_policy": selected_attempt_policy,
        "query_execution_attempts": len(attempt_records),
        "query_attempts": [_attempt_trace(attempt) for attempt in attempt_records],
    }


def _attempt_trace(attempt: dict[str, Any]) -> dict[str, Any]:
    query_result = attempt.get("query_result")
    result_row_count = len(query_result) if isinstance(query_result, list) else None
    return {
        "attempt": attempt.get("attempt"),
        "query": attempt.get("query"),
        "db_executable": _is_executable_attempt(attempt),
        "execution_error": attempt.get("execution_error"),
        "result_row_count": result_row_count,
        "query_evaluation": attempt.get("query_evaluation"),
        "query_routing_decision": attempt.get("query_routing_decision"),
        "query_feedback": attempt.get("query_feedback"),
    }


def _coerce_question_run_result(output: Any) -> QuestionRunResult:
    if isinstance(output, QuestionRunResult):
        return output
    if isinstance(output, tuple):
        if len(output) == 2:
            return QuestionRunResult(output[0], output[1])
        if len(output) == 3 and isinstance(output[2], dict):
            return QuestionRunResult(output[0], output[1], output[2])
    raise TypeError(
        "run_single_question must return QuestionRunResult or a "
        "(predicted_answer, predicted_code) tuple."
    )


async def run_benchmark(
    input_path: str,
    output_path: str,
    llm_model: str,
    graph_workflow: str,
    *,
    graph: GraphConfig,
    runtime: RuntimeConfig,
    prompts: PromptPaths,
    resume: bool = False,
) -> None:
    """
    Runs the entire benchmark pipeline: loads questions, processes them through the graph, and saves results.

    Args:
        input_path (str): Path to the input JSON file containing questions and answers.
        output_path (str): Path to save the output results JSON file.
        llm_model (str): LLM identifier to use for every graph node.
        graph_workflow (str): Graph workflow to run.

    Returns:
        None. Saves results to the specified output file.
    """
    logger.info(f"Dataset: {input_path}")
    logger.info(f"Output to: {output_path}")
    logger.info(f"LLM model: {llm_model}")
    logger.info(f"Graph workflow: {graph_workflow}")
    logger.info(f"Graph: {graph.name}")
    print(f"LLM model: {llm_model}")
    print(f"Graph workflow: {graph_workflow}")
    print(f"Graph: {graph.name}")

    with open(input_path, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    update_progress(
        status="running",
        phase="benchmark loaded",
        total_questions=len(qa_data),
        question_index=0,
        completed_questions=0,
    )

    graph_initializer = get_graph_initializer(graph_workflow)
    resume_state = resolve_resume_state(output_path, qa_data, resume=resume)
    results = [experiment_result_row_for_json(row) for row in resume_state.rows]
    output_path_with_timestamp = str(resume_state.output_path)
    resume_state.output_path.parent.mkdir(parents=True, exist_ok=True)
    if resume_state.resumed_from is not None:
        print(
            f"Resuming from {resume_state.resumed_from}: "
            f"{len(results)}/{len(qa_data)} questions already completed."
        )
        update_progress(
            status="running",
            phase="resuming benchmark",
            total_questions=len(qa_data),
            question_index=len(results) + 1 if len(results) < len(qa_data) else None,
            completed_questions=len(results),
            output_path=output_path_with_timestamp,
            resumed_from=str(resume_state.resumed_from),
        )

    def aborted_questions_file_path() -> Path:
        output_path = Path(output_path_with_timestamp)
        return (
            output_path.parent
            / "_aborted_questions"
            / f"ABORTED_QUESTIONS_{output_path.stem}.json"
        )

    def load_aborted_questions() -> list[dict[str, Any]]:
        path = aborted_questions_file_path()
        if not path.is_file():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if isinstance(payload, dict):
            records = payload.get("aborted_questions", [])
        else:
            records = payload
        if not isinstance(records, list):
            return []
        return [record for record in records if isinstance(record, dict)]

    aborted_questions = load_aborted_questions()

    def write_aborted_questions(records: list[dict[str, Any]]) -> Path:
        path = aborted_questions_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(f"{path.suffix}.tmp")
        payload = {
            "status": "HAS_ABORTED_QUESTIONS",
            "failure_category": "infrastructure",
            "dataset_path": input_path,
            "graph": graph.name,
            "workflow": graph_workflow,
            "llm_model": llm_model,
            "partial_results_path": output_path_with_timestamp,
            "skipped_questions": len(records),
            "aborted_questions": records,
        }
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4, ensure_ascii=False)
        temp_path.replace(path)
        return path

    def skipped_question_record(
        *,
        error: LLMInvocationError,
        example_n: int,
        example: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "status": "QUESTION_SKIPPED",
            "reason": error.failure_kind.upper(),
            "failure_category": "infrastructure",
            "failure_kind": error.failure_kind,
            "is_model_answer_failure": False,
            "message": str(error),
            "failed_node": error.node_name,
            "llm_attempts": error.attempts,
            "llm_timeout_seconds": error.timeout_seconds,
            "last_error": error.last_error,
            "dataset_path": input_path,
            "graph": graph.name,
            "workflow": graph_workflow,
            "llm_model": llm_model,
            "question_index": example_n,
            "question": example.get("question"),
            "completed_questions_before_skip": len(results),
            "partial_results_path": output_path_with_timestamp,
        }

    def skipped_result_row(
        *,
        example: dict[str, Any],
        session,
        error: LLMInvocationError,
    ) -> dict[str, Any]:
        return {
            "question": example["question"],
            "expected_answer": example["answer"],
            "expected_code": example.get("code"),
            "from_template": example.get("from_template"),
            "predicted_answer": None,
            "predicted_code": None,
            "skipped": True,
            "skip_reason": error.failure_kind,
            "skip_error": str(error),
            "failed_node": error.node_name,
            "llm_usage": usage_snapshot(
                session.get(USAGE_SESSION_KEY),
                include_by_node=False,
                include_calls=False,
            ),
        }

    async def answer_example(
        example_n: int, example: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        session = initialize_session(
            llm_model,
            graph_workflow=graph_workflow,
            graph=graph,
            runtime=runtime,
            prompts=prompts,
        )
        compiled_graph = graph_initializer()
        max_retries = runtime.max_llm_api_error_retries
        result: Any | None = None
        query: str | None = None
        run_metadata: dict[str, Any] = {}

        for error_retry_attempts in range(1, max_retries + 1):
            try:
                # ------------------ RUN THE QUESTION THROUGH THE GRAPH ------------------
                question_run = _coerce_question_run_result(
                    await run_single_question(
                        compiled_graph,
                        example["question"],
                        example_n,
                        max_attempts=runtime.max_query_generation_attempts,
                    )
                )
                result = question_run.predicted_answer
                query = question_run.predicted_code
                run_metadata = question_run.metadata
                # -------------------------------------------------------------------------
                break  # success
            except LLMInvocationError as error:
                return skipped_result_row(
                    example=example,
                    session=session,
                    error=error,
                ), skipped_question_record(
                    error=error,
                    example_n=example_n,
                    example=example,
                )
            except Exception as err:
                error_message = (
                    f"Exception occurred while answering question {example_n}: "
                    f"{type(err).__name__}: {err}\n"
                    f"Will retry answering the question: attempt {error_retry_attempts} out of {max_retries}"
                )
                traceback_text = traceback.format_exc()
                print(
                    Panel(
                        f"{error_message}\n\nFull traceback:\n{traceback_text}",
                        title="WARNING",
                        title_align="center",
                        expand=False,
                    )
                )
                logger.exception(error_message)
                if error_retry_attempts == max_retries:
                    result, query = "Max re-run attempts achieved", None

        return {
            "question": example["question"],
            "expected_answer": example["answer"],
            "expected_code": example.get("code"),
            "from_template": example.get("from_template"),
            "predicted_answer": result,
            "predicted_code": query,
            **run_metadata,
            "llm_usage": usage_snapshot(
                session.get(USAGE_SESSION_KEY),
                include_by_node=False,
                include_calls=False,
            ),
        }, None

    def write_results(rows: list[dict[str, Any]]) -> None:
        output_path = Path(output_path_with_timestamp)
        temp_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(
                [experiment_result_row_for_json(row) for row in rows],
                f,
                indent=4,
                ensure_ascii=False,
            )
        temp_path.replace(output_path)

    start_index = len(results)
    question_progress = tqdm(
        enumerate(qa_data[start_index:], start=start_index + 1),
        total=len(qa_data) - start_index,
        desc="Questions",
        position=1,
        leave=False,
    )
    for example_n, example in question_progress:
        update_progress(
            status="running",
            phase="answering question",
            question_index=example_n,
            completed_questions=len(results),
            total_questions=len(qa_data),
            question=example.get("question"),
            output_path=output_path_with_timestamp,
        )
        row, skipped_record = await answer_example(example_n, example)
        results.append(row)
        write_results(results)

        if skipped_record is not None:
            aborted_questions.append(skipped_record)
            aborted_path = write_aborted_questions(aborted_questions)
            failure_reason = skipped_record["reason"]
            message = (
                f"QUESTION_SKIPPED: {failure_reason} (infrastructure failure)\n"
                f"Failed node: {skipped_record['failed_node']}\n"
                f"Question: {example_n}\n"
                f"Completed questions saved: {len(results)}\n"
                f"Partial results: {output_path_with_timestamp}\n"
                f"Aborted questions: {aborted_path}\n"
                f"{skipped_record['message']}"
            )
            logger.error(message)
            update_progress(
                status="running",
                phase="question skipped",
                question_index=example_n,
                completed_questions=len(results),
                total_questions=len(qa_data),
                output_path=output_path_with_timestamp,
                failure_category="infrastructure",
                failure_kind=skipped_record["failure_kind"],
                is_model_answer_failure=False,
                skipped_questions=len(aborted_questions),
                aborted_questions_path=str(aborted_path),
                error=skipped_record["message"],
            )
            print(
                Panel(
                    message,
                    title="QUESTION SKIPPED",
                    title_align="center",
                    expand=False,
                )
            )
            continue

        update_progress(
            status="running",
            phase="question complete",
            question_index=example_n,
            completed_questions=len(results),
            total_questions=len(qa_data),
            output_path=output_path_with_timestamp,
            skipped_questions=len(aborted_questions),
        )


async def run_benchmark_case(case: ExperimentCase, *, resume: bool = False) -> None:
    await run_benchmark(
        case.dataset.input_path,
        case.output_path,
        case.llm_model,
        case.workflow,
        graph=case.graph,
        runtime=case.runtime,
        prompts=case.prompts,
        resume=resume,
    )


if __name__ == "__main__":
    config = load_experiment_config(DEFAULT_CONFIG_PATH)
    cases = expand_experiment_cases(config, limit=1)
    if not cases:
        raise SystemExit("No experiment cases configured.")
    ensure_memgraph_running(config.runtime.memgraph)
    load_graph_data(config.runtime.memgraph, cases[0].graph)
    asyncio.run(run_benchmark_case(cases[0]))
