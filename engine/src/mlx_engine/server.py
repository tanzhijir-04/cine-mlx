from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import traceback
from pathlib import Path

import mlx.core as mx

from mlx_engine.models import download_models, model_status
from mlx_engine.pipeline import ChunkPipeline


def _send_json(conn: socket.socket, payload: dict) -> None:
    data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    conn.sendall(data)


def run_server(socket_path: str) -> None:
    p = Path(socket_path)
    if p.exists():
        p.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(socket_path)
    srv.listen(1)

    pipeline = ChunkPipeline()
    should_exit = False

    try:
        while not should_exit:
            conn, _ = srv.accept()
            with conn:
                reader = conn.makefile("r", encoding="utf-8")
                for line in reader:
                    line = line.strip()
                    if not line:
                        continue
                    req_id = None
                    try:
                        msg = json.loads(line)
                        req_id = msg.get("id")
                        method = msg.get("method", "")
                        params = msg.get("params", {}) or {}

                        if method == "ping":
                            _send_json(
                                conn,
                                {
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "result": {
                                        "mlx_version": getattr(mx, "__version__", "unknown"),
                                        "device": str(mx.default_device()),
                                        "active_memory_mb": round(
                                            mx.get_active_memory() / (1024 * 1024), 2
                                        ),
                                        "models": model_status(),
                                    },
                                },
                            )
                        elif method == "download_models":
                            which = str(params.get("which", "all"))
                            res = download_models(
                                which=which,
                                log_fn=lambda m: _send_json(
                                    conn,
                                    {
                                        "jsonrpc": "2.0",
                                        "method": "log",
                                        "params": {"message": m},
                                    },
                                ),
                            )
                            _send_json(
                                conn,
                                {"jsonrpc": "2.0", "id": req_id, "result": res},
                            )
                        elif method == "process_chunk":
                            res = pipeline.process_chunk(
                                params,
                                on_progress=lambda prog: _send_json(
                                    conn,
                                    {
                                        "jsonrpc": "2.0",
                                        "method": "progress",
                                        "params": prog,
                                    },
                                ),
                            )
                            _send_json(
                                conn,
                                {"jsonrpc": "2.0", "id": req_id, "result": res},
                            )
                        elif method == "shutdown":
                            _send_json(
                                conn,
                                {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}},
                            )
                            should_exit = True
                            break
                        else:
                            _send_json(
                                conn,
                                {
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "error": {
                                        "code": -32601,
                                        "message": f"Unknown method: {method}",
                                    },
                                },
                            )
                    except Exception as exc:
                        tb = traceback.format_exc()
                        print(tb, file=sys.stderr, flush=True)
                        _send_json(
                            conn,
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {"code": -32000, "message": str(exc)},
                            },
                        )
    finally:
        srv.close()
        if p.exists():
            os.unlink(p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cine-Upscale MLX Unix Socket Worker")
    parser.add_argument("--socket", required=True, help="Unix domain socket path")
    args = parser.parse_args()
    run_server(args.socket)


if __name__ == "__main__":
    main()
