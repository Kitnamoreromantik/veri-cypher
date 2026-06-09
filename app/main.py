import asyncio
import json
import traceback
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
) -> tuple[Any | None, str | None]:
    """
    Runs a single QA example through the pipeline.

    Args:
        graph (CompiledStateGraph): Compiled LangGraph instance.
        question (str): User question.
        question_number (int): Index of the question for logging.
        max_attempts (int): Maximum allowed query generation attempts before stopping.

    Returns:
        tuple[Any | None, str | None]: Final answer result and generated query.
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

    async for state in graph.astream(initial_state, config=config):
        logger.info(f"Output state:\n\t{dump_pretty_json(recursive_serialize(state))}")
        state_memory = graph.get_state(config=config)
        logger.info(f"Memory state {state_counter}: {state_memory}")
        final_state = state
        state_counter += 1

        # Count each full query attempt (i.e., runner executed) to limit if no convergence:
        if "🔄 Executor" in state:
            attempts += 1
            print(f"Query execution attempts made: {attempts}\n")

            if attempts >= max_attempts:
                max_attempts_reached = True

        if "⚖️ Query evaluator" in state and max_attempts_reached:
            evaluator_state = state.get("⚖️ Query evaluator", {})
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
                return None, evaluator_state.get("query", None)

    if final_state is None:
        return None, None

    if "📝 Interpreter" in final_state:
        interpreter_state = final_state.get("📝 Interpreter", {})
        return (
            interpreter_state.get("response_interpretation", None),
            interpreter_state.get("query", None),
        )

    executor_state = final_state.get("🔄 Executor", {})
    if not executor_state:
        executor_state = final_state.get("⚖️ Query evaluator", {})
    return (
        executor_state.get("query_result", None),
        executor_state.get("query", None),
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

    async def answer_example(example_n: int, example: dict[str, Any]) -> dict[str, Any]:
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

        for error_retry_attempts in range(1, max_retries + 1):
            try:
                # ------------------ RUN THE QUESTION THROUGH THE GRAPH ------------------
                result, query = await run_single_question(
                    compiled_graph,
                    example["question"],
                    example_n,
                    max_attempts=runtime.max_query_generation_attempts,
                )
                # -------------------------------------------------------------------------
                break  # success
            except LLMInvocationError:
                raise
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
            "llm_usage": usage_snapshot(
                session.get(USAGE_SESSION_KEY),
                include_by_node=False,
                include_calls=False,
            ),
        }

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

    def write_abort_marker(
        *,
        error: LLMInvocationError,
        example_n: int,
        example: dict[str, Any],
    ) -> Path:
        abort_dir = Path(output_path_with_timestamp).parent / "_abort_markers"
        abort_dir.mkdir(parents=True, exist_ok=True)
        abort_path = abort_dir / f"ABORTED_{Path(output_path_with_timestamp).stem}.json"
        failure_kind = error.failure_kind
        payload = {
            "status": "EXPERIMENT_ABORTED",
            "reason": failure_kind.upper(),
            "failure_category": "infrastructure",
            "failure_kind": failure_kind,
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
            "completed_questions": len(results),
            "partial_results_path": output_path_with_timestamp,
        }
        with abort_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4, ensure_ascii=False)
        return abort_path

    def abort_experiment(
        *,
        error: LLMInvocationError,
        example_n: int,
        example: dict[str, Any],
    ) -> None:
        write_results(results)
        abort_path = write_abort_marker(
            error=error, example_n=example_n, example=example
        )
        failure_reason = error.failure_kind.upper()
        message = (
            f"EXPERIMENT_ABORTED: {failure_reason} (infrastructure failure)\n"
            f"Failed node: {error.node_name}\n"
            f"Question: {example_n}\n"
            f"Completed questions saved: {len(results)}\n"
            f"Partial results: {output_path_with_timestamp}\n"
            f"Abort marker: {abort_path}\n"
            f"{error}"
        )
        logger.error(message)
        update_progress(
            status="aborted",
            phase="LLM infrastructure failure",
            failure_category="infrastructure",
            failure_kind=error.failure_kind,
            is_model_answer_failure=False,
            question_index=example_n,
            completed_questions=len(results),
            error=str(error),
            abort_marker=str(abort_path),
            partial_results_path=output_path_with_timestamp,
        )
        print(
            Panel(
                message,
                title="EXPERIMENT ABORTED",
                title_align="center",
                expand=False,
            )
        )

    start_index = len(results)
    question_progress = tqdm(
        enumerate(qa_data[start_index:], start=start_index + 1),
        total=len(qa_data) - start_index,
        desc="Questions",
        position=1,
        leave=False,
    )
    for example_n, example in question_progress:
        try:
            update_progress(
                status="running",
                phase="answering question",
                question_index=example_n,
                completed_questions=len(results),
                total_questions=len(qa_data),
                question=example.get("question"),
                output_path=output_path_with_timestamp,
            )
            results.append(await answer_example(example_n, example))
            write_results(results)
            update_progress(
                status="running",
                phase="question complete",
                question_index=example_n,
                completed_questions=len(results),
                total_questions=len(qa_data),
                output_path=output_path_with_timestamp,
            )
        except LLMInvocationError as error:
            abort_experiment(error=error, example_n=example_n, example=example)
            raise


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
