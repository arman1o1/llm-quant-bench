"""
Server manager for the Comparative Quantization Benchmark Suite.

Provides start_server / stop_server helpers and a serve_model context manager
to boot vLLM, wait for health, and tear down cleanly.
"""

import logging
import os
import subprocess
import sys
from contextlib import contextmanager

from utils import load_config, wait_for_health

logger = logging.getLogger(__name__)


def start_server(model_path: str, config: dict, scheme_name: str = "model") -> subprocess.Popen:
    """
    Launch ``vllm serve`` as a subprocess.

    Returns the Popen handle. stdout/stderr are redirected to a log file at
    results/benchmarks/{scheme_name}_server.log.
    """
    srv = config["serving"]
    benchmarks_dir = config["benchmarks_dir"]
    os.makedirs(benchmarks_dir, exist_ok=True)

    log_path = os.path.join(benchmarks_dir, f"{scheme_name}_server.log")
    log_file = open(log_path, "w")

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--dtype", str(srv["dtype"]),
        "--device", str(srv["device"]),
        "--max-model-len", str(srv["max_model_len"]),
        "--host", str(srv["host"]),
        "--port", str(srv["port"]),
        "--served-model-name", "benchmark-model",
    ]
    for arg in srv.get("extra_args", []):
        cmd.append(str(arg))

    logger.info("Starting vLLM: %s", " ".join(cmd))
    logger.info("Server log: %s", log_path)

    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    proc._log_file = log_file  # stash for cleanup in stop_server

    base_url = f"http://{srv['host']}:{srv['port']}"
    timeout = srv.get("startup_timeout", 300)

    try:
        wait_for_health(base_url, timeout=timeout)
    except TimeoutError:
        logger.error("Server failed to start — killing process")
        proc.kill()
        proc.wait()
        log_file.close()
        raise

    return proc


def stop_server(proc: subprocess.Popen) -> None:
    """Terminate the vLLM server process, waiting up to 15s before killing."""
    if proc.poll() is not None:
        logger.info("Server already exited (code=%s)", proc.returncode)
        return

    logger.info("Terminating server (pid=%s)", proc.pid)
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        logger.warning("Server did not exit after terminate — killing")
        proc.kill()
        proc.wait()
    logger.info("Server stopped (code=%s)", proc.returncode)
    log_file = getattr(proc, "_log_file", None)
    if log_file:
        log_file.close()


@contextmanager
def serve_model(model_path: str, config: dict, scheme_name: str = "model"):
    """Context manager: start server, yield, then stop."""
    proc = start_server(model_path, config, scheme_name)
    try:
        yield proc
    finally:
        stop_server(proc)


if __name__ == "__main__":
    import argparse
    import time

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Standalone vLLM server test")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", required=True, help="Model path to serve")
    parser.add_argument("--scheme", default="test", help="Scheme name for log file")
    parser.add_argument("--duration", type=int, default=30, help="Seconds to keep server alive")
    args = parser.parse_args()

    cfg = load_config(args.config)
    with serve_model(args.model, cfg, args.scheme) as proc:
        logger.info("Server running (pid=%s). Waiting %ds...", proc.pid, args.duration)
        time.sleep(args.duration)
    logger.info("Done.")
