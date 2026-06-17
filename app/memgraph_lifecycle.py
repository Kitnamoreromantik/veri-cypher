"""Start Memgraph and load per-experiment graph data via Docker."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from platform import system
from typing import Any, Iterator, Sequence

from experiment_config import GraphConfig, MemgraphConfig
import mgclient
from rich import print

MEMGRAPH_LAB_CONTAINER_NAME = "memgraph-lab"
MEMGRAPH_LAB_IMAGE = "memgraph/lab"
MEMGRAPH_LAB_PORT_MAPPING = "3000:3000"
MEMGRAPH_LAB_HOST = "host.docker.internal"
FLAT_JSON_IMPORT_BATCH_SIZE = 1_000
FLAT_JSON_IMPORT_CHUNK_SIZE = 1024 * 1024


def ensure_memgraph_running(config: MemgraphConfig) -> None:
    """Start or create Memgraph, optionally start its UI, then wait for readiness."""
    _ensure_docker_daemon(config)
    _ensure_image_available(config)

    state = _container_state(config.container_name)
    if state == "running":
        print(f"Memgraph container already running: {config.container_name}")
    elif state in {"created", "exited"}:
        print(f"Starting Memgraph container: {config.container_name}")
        _stop_conflicting_docker_containers(config)
        _ensure_host_ports_available(config)
        _run(["docker", "start", config.container_name])
    else:
        print(f"Creating Memgraph container: {config.container_name}")
        _stop_conflicting_docker_containers(config)
        _ensure_host_ports_available(config)
        command = ["docker", "run", "-d"]
        for port in config.docker_ports:
            command.extend(["-p", port])
        command.extend(["--name", config.container_name, config.image])
        result = _run(command)
        container_id = result.stdout.strip()
        if container_id:
            print(f"Created Memgraph container id: {container_id[:12]}")

    _wait_for_memgraph(config)
    if config.start_lab_ui:
        _ensure_memgraph_lab_running()
    else:
        print("Skipping Memgraph Lab UI startup for this config.")


def _ensure_docker_daemon(config: MemgraphConfig) -> None:
    """Wait until Docker is running, opening Docker Desktop on macOS if needed."""
    if _run(["docker", "info"], check=False).returncode == 0:
        return

    if system() == "Darwin":
        print("Docker daemon is not running. Opening Docker Desktop...")
        _run(["open", "-a", "Docker"], check=False)
    else:
        print("Docker daemon is not running. Waiting for it to become available...")

    deadline = time.monotonic() + config.docker_start_timeout_seconds
    started_at = time.monotonic()
    while time.monotonic() < deadline:
        if _run(["docker", "info"], check=False).returncode == 0:
            print("Docker daemon is ready.")
            return
        _print_waiting(
            "Waiting for Docker daemon",
            started_at,
            config.docker_start_timeout_seconds,
        )
        time.sleep(config.docker_start_poll_seconds)

    raise TimeoutError(
        f"Docker daemon did not become ready within "
        f"{config.docker_start_timeout_seconds}s."
    )


def load_graph_data(config: MemgraphConfig, graph: GraphConfig) -> None:
    """Clear Memgraph and import the selected graph JSON."""
    graph_path = Path(graph.graph_data_path)
    if not graph_path.is_file():
        raise FileNotFoundError(
            f"Graph import JSON not found for '{graph.name}': {graph_path}"
        )

    remote_path = f"{config.query_modules_dir.rstrip('/')}/{graph_path.name}"
    use_streaming_import = _is_flat_graph_json(graph_path)
    print(f"Loading graph into Memgraph: {graph.name}")
    print(f"  source: {graph_path}")
    if use_streaming_import:
        print("  target: Memgraph Bolt streaming import")
    else:
        print(f"  target: {config.container_name}:{remote_path}")

    print("Clearing existing graph data...")
    _run_mgconsole(config, "MATCH (n) DETACH DELETE n;")
    print("Freeing deleted graph memory...")
    _run_mgconsole(config, "FREE MEMORY;")

    if use_streaming_import:
        print("Importing flat graph JSON via streaming batches...")
        _import_flat_graph_json(config, graph_path)
    else:
        print("Copying graph JSON into the Memgraph container...")
        _copy_graph_json_to_container(config, graph_path, remote_path)
        print(f"Importing graph via {config.import_procedure}...")
        _run_mgconsole(config, f'CALL {config.import_procedure}("{remote_path}");')

    _print_graph_stats(config)


def _is_flat_graph_json(graph_path: Path) -> bool:
    """Return whether the file looks like export_util/import_util flat JSON."""
    try:
        first_object = next(_iter_json_array(graph_path))
    except StopIteration:
        return True
    except (OSError, ValueError, json.JSONDecodeError, TypeError):
        return False

    return (
        isinstance(first_object, dict)
        and first_object.get("type") in {"node", "relationship"}
        and "id" in first_object
        and "properties" in first_object
    )


def _import_flat_graph_json(config: MemgraphConfig, graph_path: Path) -> None:
    """Import flat node/relationship JSON without loading the whole file."""
    conn = mgclient.connect(host=config.host, port=config.port)
    conn.autocommit = True
    cursor = conn.cursor()

    node_batches: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    relationship_batches: dict[str, list[dict[str, Any]]] = {}
    vertex_ids: dict[Any, int] = {}
    node_count = 0
    relationship_count = 0
    relationships_started = False

    try:
        for graph_object in _iter_json_array(graph_path):
            object_type = _graph_object_type(graph_object)
            if object_type == "node":
                if relationships_started:
                    raise ValueError(
                        "Flat graph JSON must list all nodes before relationships."
                    )
                labels, row = _node_import_row(graph_object)
                node_batches.setdefault(labels, []).append(row)
                if len(node_batches[labels]) >= FLAT_JSON_IMPORT_BATCH_SIZE:
                    node_count += _flush_node_batch(
                        cursor,
                        labels,
                        node_batches,
                        vertex_ids,
                    )
            elif object_type == "relationship":
                if not relationships_started:
                    node_count += _flush_all_node_batches(
                        cursor,
                        node_batches,
                        vertex_ids,
                    )
                    relationships_started = True
                edge_type, row = _relationship_import_row(graph_object, vertex_ids)
                relationship_batches.setdefault(edge_type, []).append(row)
                if len(relationship_batches[edge_type]) >= FLAT_JSON_IMPORT_BATCH_SIZE:
                    relationship_count += _flush_relationship_batch(
                        cursor,
                        edge_type,
                        relationship_batches,
                    )
            else:
                raise ValueError(f"Unsupported graph object type: {object_type!r}")

        node_count += _flush_all_node_batches(cursor, node_batches, vertex_ids)
        relationship_count += _flush_all_relationship_batches(
            cursor,
            relationship_batches,
        )
        print(
            f"Streaming import created {node_count} nodes and "
            f"{relationship_count} relationships."
        )
    finally:
        conn.close()


def _iter_json_array(path: Path) -> Iterator[Any]:
    """Yield items from a top-level JSON array without materializing it."""
    with path.open("r", encoding="utf-8") as file:
        chars = _iter_file_chars(file)
        first_char = _next_non_whitespace(chars)
        if first_char is None:
            raise ValueError(f"JSON file is empty: {path}")
        if first_char != "[":
            raise ValueError(f"Expected top-level JSON array: {path}")

        while True:
            char = _next_non_whitespace(chars)
            if char is None:
                raise ValueError(f"Unterminated JSON array: {path}")
            if char == "]":
                return
            if char == ",":
                char = _next_non_whitespace(chars)
                if char is None:
                    raise ValueError(f"Unterminated JSON array: {path}")
                if char == "]":
                    raise ValueError(f"Trailing comma in JSON array: {path}")

            if char != "{":
                raise ValueError(f"Expected JSON object in top-level array: {path}")
            yield json.loads(_read_json_object(chars, char))


def _iter_file_chars(file: Any) -> Iterator[str]:
    while chunk := file.read(FLAT_JSON_IMPORT_CHUNK_SIZE):
        yield from chunk


def _next_non_whitespace(chars: Iterator[str]) -> str | None:
    for char in chars:
        if not char.isspace():
            return char
    return None


def _read_json_object(chars: Iterator[str], first_char: str) -> str:
    """Read one JSON object, preserving nested objects and quoted braces."""
    parts = [first_char]
    depth = 1
    in_string = False
    escaped = False

    for char in chars:
        parts.append(char)
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(parts)

    raise ValueError("Unterminated JSON object in top-level array.")


def _graph_object_type(graph_object: Any) -> str:
    if not isinstance(graph_object, dict):
        raise TypeError(f"Graph object must be a mapping, got {type(graph_object)}")
    object_type = graph_object.get("type")
    if not isinstance(object_type, str):
        raise TypeError("Graph object field 'type' must be a string.")
    return object_type


def _node_import_row(
    graph_object: dict[str, Any],
) -> tuple[tuple[str, ...], dict[str, Any]]:
    labels = graph_object.get("labels")
    if not isinstance(labels, list) or not all(
        isinstance(label, str) for label in labels
    ):
        raise TypeError("Node graph object field 'labels' must be a string list.")

    return tuple(labels), {
        "id": graph_object["id"],
        "properties": _graph_object_properties(graph_object),
    }


def _relationship_import_row(
    graph_object: dict[str, Any],
    vertex_ids: dict[Any, int],
) -> tuple[str, dict[str, Any]]:
    edge_type = graph_object.get("label")
    if not isinstance(edge_type, str):
        raise TypeError("Relationship graph object field 'label' must be a string.")

    for key in ("start", "end"):
        if key not in graph_object:
            raise KeyError(f"Relationship graph object is missing '{key}'.")

    start_external_id = graph_object["start"]
    end_external_id = graph_object["end"]
    try:
        start_id = vertex_ids[start_external_id]
        end_id = vertex_ids[end_external_id]
    except KeyError as exc:
        raise KeyError(
            f"Relationship endpoint was not imported as a node: {exc.args[0]!r}"
        ) from exc

    return edge_type, {
        "start_id": start_id,
        "end_id": end_id,
        "properties": _graph_object_properties(graph_object),
    }


def _graph_object_properties(graph_object: dict[str, Any]) -> dict[str, Any]:
    properties = graph_object.get("properties")
    if not isinstance(properties, dict):
        raise TypeError("Graph object field 'properties' must be a mapping.")
    return properties


def _flush_all_node_batches(
    cursor: mgclient.Cursor,
    batches: dict[tuple[str, ...], list[dict[str, Any]]],
    vertex_ids: dict[Any, int],
) -> int:
    imported = 0
    for labels in list(batches):
        imported += _flush_node_batch(cursor, labels, batches, vertex_ids)
    return imported


def _flush_node_batch(
    cursor: mgclient.Cursor,
    labels: tuple[str, ...],
    batches: dict[tuple[str, ...], list[dict[str, Any]]],
    vertex_ids: dict[Any, int],
) -> int:
    rows = batches.pop(labels, [])
    if not rows:
        return 0

    labels_text = ":".join(_cypher_identifier(label) for label in labels)
    node_pattern = f"node:{labels_text}" if labels_text else "node"
    query = (
        f"UNWIND $rows AS row "
        f"CREATE ({node_pattern}) "
        f"SET node = row.properties "
        f"RETURN row.id, id(node)"
    )
    _execute_mgclient(cursor, query, {"rows": rows})
    result = cursor.fetchall()
    if len(result) != len(rows):
        raise RuntimeError(
            f"Expected to create {len(rows)} nodes, created {len(result)}."
        )
    for external_id, internal_id in result:
        vertex_ids[external_id] = int(internal_id)
    return len(result)


def _flush_all_relationship_batches(
    cursor: mgclient.Cursor,
    batches: dict[str, list[dict[str, Any]]],
) -> int:
    imported = 0
    for edge_type in list(batches):
        imported += _flush_relationship_batch(cursor, edge_type, batches)
    return imported


def _flush_relationship_batch(
    cursor: mgclient.Cursor,
    edge_type: str,
    batches: dict[str, list[dict[str, Any]]],
) -> int:
    rows = batches.pop(edge_type, [])
    if not rows:
        return 0

    query = (
        f"UNWIND $rows AS row "
        f"MATCH (start) WHERE id(start) = row.start_id "
        f"MATCH (end) WHERE id(end) = row.end_id "
        f"CREATE (start)-[relationship:{_cypher_identifier(edge_type)}]->(end) "
        f"SET relationship = row.properties "
        f"RETURN count(relationship)"
    )
    created = _execute_count_query(cursor, query, {"rows": rows})
    if created != len(rows):
        raise RuntimeError(
            f"Expected to create {len(rows)} {edge_type} relationships, "
            f"created {created}. Some relationship endpoints were not found."
        )
    return created


def _execute_count_query(
    cursor: mgclient.Cursor,
    query: str,
    parameters: dict[str, Any],
) -> int:
    _execute_mgclient(cursor, query, parameters)
    result = cursor.fetchall()
    if not result:
        return 0
    return int(result[0][0])


def _execute_mgclient(
    cursor: mgclient.Cursor,
    query: str,
    parameters: dict[str, Any] | None = None,
) -> None:
    cursor.execute(query, parameters or {})


def _cypher_identifier(identifier: str) -> str:
    """Return a safely escaped Cypher identifier."""
    return f"`{identifier.replace('`', '``')}`"


def _copy_graph_json_to_container(
    config: MemgraphConfig,
    graph_path: Path,
    remote_path: str,
) -> None:
    """Copy graph JSON into Memgraph, escaping UTF-8 for its import module."""
    if _is_ascii_file(graph_path):
        _run(
            ["docker", "cp", str(graph_path), f"{config.container_name}:{remote_path}"]
        )
        return

    print("Graph JSON contains UTF-8 text; streaming ASCII-escaped import copy...")
    _stream_ascii_json_to_container(config, graph_path, remote_path)


def _is_ascii_file(path: Path) -> bool:
    """Return whether a file can be read by ASCII-default import_util.py."""
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            if not chunk.isascii():
                return False
    return True


def _stream_ascii_json_to_container(
    config: MemgraphConfig,
    graph_path: Path,
    remote_path: str,
) -> None:
    """Stream a UTF-8 JSON file to the container with non-ASCII JSON escapes."""
    process = subprocess.Popen(
        [
            "docker",
            "exec",
            "-i",
            "-u",
            "0",
            config.container_name,
            "python3",
            "-c",
            (
                "import shutil, sys\n"
                "with open(sys.argv[1], 'wb') as file:\n"
                "    shutil.copyfileobj(sys.stdin.buffer, file)\n"
            ),
            remote_path,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None

    try:
        with graph_path.open("r", encoding="utf-8") as file:
            while chunk := file.read(1024 * 1024):
                process.stdin.write(_ascii_json_chunk(chunk))
    except BrokenPipeError:
        pass
    finally:
        process.stdin.close()

    stdout = process.stdout.read().decode(errors="replace")
    stderr = process.stderr.read().decode(errors="replace")
    returncode = process.wait()
    if returncode != 0:
        command_text = f"docker exec -i {config.container_name} python3 -c ..."
        raise RuntimeError(
            f"Command failed ({returncode}): {command_text}\n"
            f"stdout:\n{stdout}\n"
            f"stderr:\n{stderr}"
        )


def _ascii_json_chunk(text: str) -> bytes:
    """Encode JSON text as ASCII, preserving non-ASCII characters as JSON escapes."""
    try:
        return text.encode("ascii")
    except UnicodeEncodeError:
        return "".join(
            char if ord(char) < 128 else json.dumps(char, ensure_ascii=True)[1:-1]
            for char in text
        ).encode("ascii")


def _ensure_image_available(config: MemgraphConfig) -> None:
    """Pull the configured image if Docker cannot find it locally."""
    if _run(["docker", "image", "inspect", config.image], check=False).returncode == 0:
        print(f"Memgraph image already available: {config.image}")
        return

    print(f"Pulling Memgraph image: {config.image}")
    print("Docker pull progress will be shown below.")
    _run_live(["docker", "pull", config.image])


def _ensure_memgraph_lab_running() -> None:
    """Start Memgraph Lab UI with Quick Connect pointed at local Memgraph."""
    _ensure_docker_image_available(MEMGRAPH_LAB_IMAGE, "Memgraph Lab")

    state = _container_state(MEMGRAPH_LAB_CONTAINER_NAME)
    if state == "running" and _memgraph_lab_quick_connect_host_is_current():
        print(
            f"Memgraph Lab already running: http://localhost:"
            f"{_host_port_from_mapping(MEMGRAPH_LAB_PORT_MAPPING)}"
        )
        return

    if state != "not_found":
        print("Recreating Memgraph Lab container with current connection settings...")
        if state == "running":
            _run(["docker", "stop", MEMGRAPH_LAB_CONTAINER_NAME])
        _run(["docker", "rm", MEMGRAPH_LAB_CONTAINER_NAME])

    lab_host_port = _host_port_from_mapping(MEMGRAPH_LAB_PORT_MAPPING)
    if lab_host_port is not None:
        _ensure_lab_host_port_available(lab_host_port)

    print("Creating Memgraph Lab container...")
    result = _run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            MEMGRAPH_LAB_CONTAINER_NAME,
            "-p",
            MEMGRAPH_LAB_PORT_MAPPING,
            "-e",
            f"QUICK_CONNECT_MG_HOST={MEMGRAPH_LAB_HOST}",
            MEMGRAPH_LAB_IMAGE,
        ]
    )
    container_id = result.stdout.strip()
    if container_id:
        print(f"Created Memgraph Lab container id: {container_id[:12]}")
    print(f"Memgraph Lab UI: http://localhost:{lab_host_port}")


def _ensure_docker_image_available(image: str, label: str) -> None:
    """Pull a Docker image if Docker cannot find it locally."""
    if _run(["docker", "image", "inspect", image], check=False).returncode == 0:
        print(f"{label} image already available: {image}")
        return

    print(f"Pulling {label} image: {image}")
    print("Docker pull progress will be shown below.")
    _run_live(["docker", "pull", image])


def _memgraph_lab_quick_connect_host_is_current() -> bool:
    """Return whether the existing Lab container points at host Docker Memgraph."""
    result = _run(
        [
            "docker",
            "inspect",
            "-f",
            "{{range .Config.Env}}{{println .}}{{end}}",
            MEMGRAPH_LAB_CONTAINER_NAME,
        ],
        check=False,
    )
    if result.returncode != 0:
        return False

    expected = f"QUICK_CONNECT_MG_HOST={MEMGRAPH_LAB_HOST}"
    return expected in result.stdout.splitlines()


def _ensure_lab_host_port_available(host_port: str) -> None:
    """Fail if the Memgraph Lab host port is occupied by another service."""
    docker_owner = _docker_container_using_port(host_port)
    if docker_owner is not None and docker_owner != MEMGRAPH_LAB_CONTAINER_NAME:
        raise RuntimeError(
            f"Cannot start Memgraph Lab because host port {host_port} is already "
            f"used by Docker container '{docker_owner}'."
        )

    process_owner = _process_using_port(host_port)
    if process_owner is not None:
        raise RuntimeError(
            f"Cannot start Memgraph Lab because host port {host_port} is already "
            f"used by process: {process_owner}"
        )


def _stop_conflicting_docker_containers(config: MemgraphConfig) -> None:
    """Stop running Docker containers that publish configured Memgraph host ports."""
    container_names: set[str] = set()
    for mapping in config.docker_ports:
        host_port = _host_port_from_mapping(mapping)
        if host_port is None:
            continue

        docker_owner = _docker_container_using_port(host_port)
        if docker_owner is not None and docker_owner != config.container_name:
            container_names.add(docker_owner)

    for container_name in sorted(container_names):
        print(
            f"Stopping Docker container '{container_name}' because it uses a "
            "configured Memgraph port..."
        )
        _run(["docker", "stop", container_name])


def _ensure_host_ports_available(config: MemgraphConfig) -> None:
    """Fail early with a readable message if configured host ports are occupied."""
    conflicts: list[str] = []
    for mapping in config.docker_ports:
        host_port = _host_port_from_mapping(mapping)
        if host_port is None:
            continue

        docker_owner = _docker_container_using_port(host_port)
        if docker_owner is not None:
            conflicts.append(
                f"host port {host_port} from mapping '{mapping}' is already used "
                f"by Docker container '{docker_owner}'"
            )
            continue

        process_owner = _process_using_port(host_port)
        if process_owner is not None:
            conflicts.append(
                f"host port {host_port} from mapping '{mapping}' is already used "
                f"by process: {process_owner}"
            )

    if conflicts:
        details = "\n".join(f"- {conflict}" for conflict in conflicts)
        raise RuntimeError(
            "Cannot start Memgraph because configured host ports are unavailable.\n"
            f"{details}\n"
            "Stop the conflicting service, or change memgraph.docker_ports and "
            "memgraph.port in the experiment config."
        )


def _host_port_from_mapping(mapping: str) -> str | None:
    """Extract host port from a Docker -p mapping such as 7687:7687."""
    parts = mapping.rsplit(":", maxsplit=2)
    if len(parts) < 2:
        return None
    return parts[-2]


def _docker_container_using_port(host_port: str) -> str | None:
    """Return the first running Docker container publishing the host port."""
    result = _run(
        ["docker", "ps", "--format", "{{.Names}}\t{{.Ports}}"],
        check=False,
    )
    if result.returncode != 0:
        return None

    port_marker = f":{host_port}->"
    for line in result.stdout.splitlines():
        name, _, ports = line.partition("\t")
        if port_marker in ports:
            return name
    return None


def _process_using_port(host_port: str) -> str | None:
    """Return a compact lsof owner line for a listening host port, if available."""
    result = _run(
        ["lsof", "-nP", f"-iTCP:{host_port}", "-sTCP:LISTEN"],
        check=False,
    )
    if result.returncode != 0:
        return None

    lines = result.stdout.splitlines()
    if len(lines) < 2:
        return None
    return " ".join(lines[1].split())


def _container_state(container_name: str) -> str:
    """Return Docker state for a container, or not_found."""
    result = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Status}}", container_name],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return "not_found"
    return result.stdout.strip()


def _wait_for_memgraph(config: MemgraphConfig) -> None:
    """Poll mgconsole until the Memgraph container accepts queries."""
    deadline = time.monotonic() + config.startup_timeout_seconds
    started_at = time.monotonic()
    while time.monotonic() < deadline:
        result = _run_mgconsole(config, "RETURN 1;", check=False)
        if result.returncode == 0:
            print("Memgraph is ready.")
            return
        _print_waiting(
            "Waiting for Memgraph readiness", started_at, config.startup_timeout_seconds
        )
        time.sleep(config.startup_poll_seconds)
    raise TimeoutError(
        f"Memgraph did not become ready within {config.startup_timeout_seconds}s."
    )


def _print_graph_stats(config: MemgraphConfig) -> None:
    """Print basic node and relationship counts after import."""
    stats_query = "\n".join(
        [
            "MATCH (n) RETURN count(n) AS nodes;",
            "MATCH ()-[r]->() RETURN count(r) AS relationships;",
        ]
    )
    result = _run_mgconsole(config, stats_query)
    print("Imported graph stats:")
    print(result.stdout.strip())


def _run_mgconsole(
    config: MemgraphConfig,
    query: str,
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a Cypher query through mgconsole inside the container."""
    return _run(
        ["docker", "exec", "-i", config.container_name, "mgconsole"],
        input_text=query + "\n",
        check=check,
    )


def _run(
    command: list[str],
    *,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command with captured text output."""
    result = subprocess.run(
        command,
        input=input_text,
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        command_text = " ".join(command)
        raise RuntimeError(
            f"Command failed ({result.returncode}): {command_text}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


def _run_live(command: Sequence[str]) -> None:
    """Run a subprocess with stdout/stderr attached to the current terminal."""
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        command_text = " ".join(command)
        raise RuntimeError(f"Command failed ({result.returncode}): {command_text}")


def _print_waiting(label: str, started_at: float, timeout_seconds: int) -> None:
    """Print a compact elapsed-time progress line for polling loops."""
    elapsed = int(time.monotonic() - started_at)
    print(f"{label}... {elapsed}s/{timeout_seconds}s elapsed")
