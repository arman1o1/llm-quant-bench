"""Programmatic vLLM server lifecycle manager and health checker."""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from io import TextIOWrapper
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)


def _health_host(bind_host: str) -> str:
    """Translate wildcard bind addresses to loopback and bracket IPv6 literals."""
    if bind_host in {"0.0.0.0", "::"}:
        return "127.0.0.1"
    if ":" in bind_host and not bind_host.startswith("["):
        return f"[{bind_host}]"
    return bind_host


def wait_for_health(
    base_url: str,
    *,
    timeout: float = 300.0,
    model_name: str | None = None,
    initial_wait: float = 2.0,
    max_wait: float = 30.0,
    process: subprocess.Popen[bytes] | None = None,
) -> None:
    """Poll ``/v1/models`` with exponential backoff until healthy or timeout expires."""
    deadline = time.monotonic() + timeout
    wait = initial_wait
    url = f"{base_url.rstrip('/')}/v1/models"

    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"vLLM server exited prematurely with code {process.returncode}")

        try:
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                models = resp.json().get("data", [])
                served_ids = [str(m.get("id", "")) for m in models if isinstance(m, dict)]
                if served_ids and (model_name is None or model_name in served_ids):
                    logger.info("Server healthy; serving: %s", served_ids)
                    return
        except (requests.RequestException, ValueError, OSError):
            pass

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(wait, remaining))
        wait = min(wait * 1.5, max_wait)

    raise TimeoutError(f"vLLM server at {base_url} did not become healthy within {timeout}s")


def start_server(
    model_path: str,
    config: dict[str, Any],
    scheme_name: str = "model",
) -> tuple[subprocess.Popen[bytes], TextIOWrapper]:
    """Launch ``vllm`` OpenAI API server and wait until healthy."""
    srv = config["serving"]
    benchmarks_dir = Path(config["benchmarks_dir"])
    benchmarks_dir.mkdir(parents=True, exist_ok=True)
    served_model_name = str(config["benchmark"].get("served_model_name", "benchmark-model"))

    log_path = benchmarks_dir / f"{scheme_name}_server.log"
    log_file = log_path.open("w", encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--dtype",
        str(srv["dtype"]),
        "--device",
        str(srv["device"]),
        "--max-model-len",
        str(srv["max_model_len"]),
        "--host",
        str(srv["host"]),
        "--port",
        str(srv["port"]),
        "--served-model-name",
        served_model_name,
    ]
    for arg in srv.get("extra_args", []):
        cmd.append(str(arg))

    logger.info("Starting vLLM: %s", " ".join(cmd))
    logger.info("Server log: %s", log_path)

    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        health_url = f"http://{_health_host(str(srv['host']))}:{srv['port']}"
        timeout = float(srv.get("startup_timeout", 300))
        wait_for_health(health_url, timeout=timeout, model_name=served_model_name, process=proc)
    except Exception:
        logger.error("Server failed to start; killing process")
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if not log_file.closed:
            log_file.close()
        raise

    return proc, log_file


def stop_server(
    proc: subprocess.Popen[bytes],
    log_file: TextIOWrapper | None = None,
) -> None:
    """Terminate the vLLM server process and always close its log handle."""
    try:
        if proc.poll() is not None:
            logger.info("Server already exited (code=%s)", proc.returncode)
            return

        logger.info("Terminating server (pid=%s)", proc.pid)
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            logger.warning("Server did not exit after terminate; killing")
            proc.kill()
            proc.wait()
        logger.info("Server stopped (code=%s)", proc.returncode)
    finally:
        if log_file is not None and not log_file.closed:
            log_file.close()


@contextmanager
def serve_model(
    model_path: str,
    config: dict[str, Any],
    scheme_name: str = "model",
) -> Iterator[subprocess.Popen[bytes]]:
    """Context manager: start vLLM server, yield process handle, then stop cleanly."""
    proc, log_file = start_server(model_path, config, scheme_name)
    try:
        yield proc
    finally:
        stop_server(proc, log_file)
