"""Start Memgraph and load per-experiment graph data via Docker."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from platform import system
from typing import Sequence

from experiment_config import GraphConfig, MemgraphConfig
from rich import print

MEMGRAPH_LAB_CONTAINER_NAME = "memgraph-lab"
MEMGRAPH_LAB_IMAGE = "memgraph/lab"
MEMGRAPH_LAB_PORT_MAPPING = "3000:3000"
MEMGRAPH_LAB_HOST = "host.docker.internal"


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
    print(f"Loading graph into Memgraph: {graph.name}")
    print(f"  source: {graph_path}")
    print(f"  target: {config.container_name}:{remote_path}")

    print("Copying graph JSON into the Memgraph container...")
    _copy_graph_json_to_container(config, graph_path, remote_path)
    print("Clearing existing graph data...")
    _run_mgconsole(config, "MATCH (n) DETACH DELETE n;")
    print(f"Importing graph via {config.import_procedure}...")
    _run_mgconsole(config, f'CALL {config.import_procedure}("{remote_path}");')
    _print_graph_stats(config)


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
