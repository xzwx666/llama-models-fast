#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 xzwx666
"""
llama.cpp 模型推理会话（支持 RPC 节点聚合启动）
=============================================
基于 llama-server 的 HTTP API：
    - /health                  就绪探测
    - /props                   读取实际运行参数
    - /completion              文本补全（支持流式）
    - /v1/chat/completions     OpenAI 兼容对话（支持流式）

仅使用 Python 标准库。
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence

from llama_rpc import rpc_cli_args

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class InferCancelled(Exception):
    pass


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


@dataclass
class InferenceConfig:
    server_path: str
    model_path: str
    cfg_args: List[str] = field(default_factory=list)
    rpc_endpoints: str = ""
    host: str = "127.0.0.1"
    port: int = 8080
    api_key: str = field(default_factory=lambda: secrets.token_hex(12))
    webui: bool = True
    extra_args: List[str] = field(default_factory=list)
    startup_timeout: float = 600.0
    request_timeout: float = 600.0
    cwd: str = ""

    def build_args(self, port: Optional[int] = None) -> List[str]:
        args = [self.server_path, "-m", self.model_path]
        args.extend(self.cfg_args)
        args.extend(
            [
                "--host",
                self.host,
                "--port",
                str(self.port if port is None else port),
                "--api-key",
                self.api_key,
                "--jinja",
            ]
        )
        if not self.webui:
            args.append("--no-webui")
        args.extend(rpc_cli_args(self.rpc_endpoints))
        args.extend(self.extra_args)
        return args


class InferenceClient:
    """调用已运行的 llama-server HTTP API。"""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        request_timeout: float = 600.0,
        stop_event: Optional[threading.Event] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.request_timeout = float(request_timeout)
        self.stop_event = stop_event or threading.Event()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _headers(self, json_body: bool = False) -> Dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _check_cancel(self) -> None:
        if self.stop_event.is_set():
            raise InferCancelled()

    def _request_json(
        self, method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        self._check_cancel()
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=self._headers(json_body=data is not None),
            method=method,
        )
        try:
            with self._opener.open(req, timeout=timeout or self.request_timeout) as resp:
                raw = resp.read()
                status = int(resp.status)
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            status = int(exc.code)
            text = raw.decode("utf-8", "replace") if raw else ""
            if self.stop_event.is_set():
                raise InferCancelled() from exc
            raise RuntimeError(f"HTTP {status} {path}: {text[:600]}") from exc
        except Exception as exc:  # noqa: BLE001
            if self.stop_event.is_set():
                raise InferCancelled() from exc
            raise RuntimeError(f"请求失败 {path}: {exc}") from exc
        if status != 200:
            raise RuntimeError(f"HTTP {status} {path}")
        try:
            obj = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"服务器返回非 JSON 数据: {path}") from exc
        return obj if isinstance(obj, dict) else {}

    def health(self, timeout: float = 3.0) -> bool:
        req = urllib.request.Request(self.base_url + "/health", headers=self._headers(), method="GET")
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                return int(resp.status) == 200
        except Exception:
            return False

    def props(self) -> Dict[str, Any]:
        return self._request_json("GET", "/props", timeout=15.0)

    def _stream_lines(
        self,
        path: str,
        payload: Dict[str, Any],
        on_token: Optional[Callable[[str], None]],
    ) -> Dict[str, Any]:
        """解析 SSE 流，逐 token 回调，返回聚合结果。"""
        self._check_cancel()
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path, data=body, headers=self._headers(json_body=True), method="POST"
        )
        chunks: List[str] = []
        reasoning_chunks: List[str] = []
        timings: Dict[str, Any] = {}
        started = time.monotonic()
        with self._opener.open(req, timeout=self.request_timeout) as resp:
            for raw_line in resp:
                self._check_cancel()
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                if isinstance(obj.get("timings"), dict):
                    timings = obj["timings"]
                token = ""
                reasoning = ""
                if "choices" in obj:
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        token = str(delta.get("content") or "")
                        reasoning = str(delta.get("reasoning_content") or "")
                elif "content" in obj or "reasoning_content" in obj:
                    token = str(obj.get("content") or "")
                    reasoning = str(obj.get("reasoning_content") or "")
                if reasoning:
                    reasoning_chunks.append(reasoning)
                    if on_token:
                        on_token(reasoning)
                if token:
                    chunks.append(token)
                    if on_token:
                        on_token(token)
                if obj.get("stop") is True or obj.get("done") is True:
                    if "timings" in obj:
                        timings = obj["timings"]
                    break
        return {
            "content": "".join(chunks),
            "reasoning_content": "".join(reasoning_chunks),
            "timings": timings,
            "elapsed": time.monotonic() - started,
        }

    def complete(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        stream: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
        on_timings: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "prompt": prompt,
            "n_predict": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repeat_penalty": float(repeat_penalty),
            "stream": bool(stream),
            "cache_prompt": True,
        }
        if stream:
            result = self._stream_lines("/completion", payload, on_token)
        else:
            obj = self._request_json("POST", "/completion", payload)
            result = {
                "content": str(obj.get("content") or ""),
                "reasoning_content": str(obj.get("reasoning_content") or ""),
                "timings": obj.get("timings") or {},
                "elapsed": 0.0,
            }
        if on_timings and result.get("timings"):
            on_timings(result["timings"])
        return result

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        stream: bool = True,
        on_token: Optional[Callable[[str], None]] = None,
        on_timings: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "messages": list(messages),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repeat_penalty": float(repeat_penalty),
            "stream": bool(stream),
            "cache_prompt": True,
        }
        if stream:
            result = self._stream_lines("/v1/chat/completions", payload, on_token)
        else:
            obj = self._request_json("POST", "/v1/chat/completions", payload)
            choices = obj.get("choices") or []
            content = ""
            reasoning_content = ""
            if choices:
                message = choices[0].get("message") or {}
                content = str(message.get("content") or "")
                reasoning_content = str(message.get("reasoning_content") or "")
            result = {
                "content": content,
                "reasoning_content": reasoning_content,
                "timings": obj.get("timings") or {},
                "elapsed": 0.0,
            }
        if on_timings and result.get("timings"):
            on_timings(result["timings"])
        return result


class InferenceSession:
    """启动并管理一个常驻 llama-server，提供推理接口。"""

    def __init__(
        self,
        config: InferenceConfig,
        log: Optional[Callable[[str], None]] = None,
        status: Optional[Callable[[str], None]] = None,
    ):
        self.config = config
        self._log = log or (lambda _msg: None)
        self._status = status or (lambda _msg: None)
        self.stop_event = threading.Event()
        self.proc: Optional[subprocess.Popen] = None
        self.port = int(config.port)
        self.log_tail: Deque[str] = deque(maxlen=300)
        self._log_lock = threading.Lock()
        self._reader: Optional[threading.Thread] = None
        self.client: Optional[InferenceClient] = None
        self.props: Dict[str, Any] = {}
        self._started_at = 0.0

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.port}"

    @property
    def command_line(self) -> str:
        from llama_autotune import command_line

        args = self.config.build_args(self.port)
        masked: List[str] = []
        hide_next = False
        for arg in args:
            if hide_next:
                masked.append("***")
                hide_next = False
            elif arg == "--api-key":
                masked.append(arg)
                hide_next = True
            else:
                masked.append(arg)
        return command_line(masked)

    def _emit(self, msg: str) -> None:
        try:
            self._log(msg)
        except Exception:
            pass

    def _emit_status(self, msg: str) -> None:
        try:
            self._status(msg)
        except Exception:
            pass

    def _read_logs(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                line = line.rstrip("\r\n")
                with self._log_lock:
                    self.log_tail.append(line)
                self._emit(line)
        except Exception:
            pass

    def tail_text(self, n: int = 40) -> str:
        with self._log_lock:
            lines = list(self.log_tail)[-n:]
        return "\n".join(lines)

    def start(self) -> Dict[str, Any]:
        if self.stop_event.is_set():
            raise InferCancelled()
        cmd = self.config.build_args()
        cwd = self.config.cwd or str(Path(self.config.server_path).parent)
        self._emit("启动推理服务: " + self.command_line)
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=CREATE_NO_WINDOW,
            )
        except OSError as exc:
            raise RuntimeError(f"无法启动 llama-server: {exc}") from exc
        self._started_at = time.monotonic()
        self._reader = threading.Thread(target=self._read_logs, name="infer-log", daemon=True)
        self._reader.start()
        self.client = InferenceClient(
            self.base_url,
            api_key=self.config.api_key,
            request_timeout=self.config.request_timeout,
            stop_event=self.stop_event,
        )

        deadline = self._started_at + self.config.startup_timeout
        while True:
            if self.stop_event.is_set():
                self.stop()
                raise InferCancelled()
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server 提前退出（exit={self.proc.returncode}）。\n{self.tail_text()}"
                )
            if time.monotonic() > deadline:
                self.stop()
                raise RuntimeError(
                    f"等待推理服务就绪超时（{self.config.startup_timeout:.0f}s）。\n{self.tail_text()}"
                )
            self._emit_status("正在加载模型" + ("与 RPC 节点…" if self.config.rpc_endpoints else "…"))
            if self.client.health(timeout=3.0):
                break
            time.sleep(0.6)

        try:
            self.props = self.client.props()
        except Exception:
            self.props = {}
        load_seconds = time.monotonic() - self._started_at
        self._emit(f"推理服务就绪: {self.base_url}（加载耗时 {load_seconds:.1f}s）")
        return {"url": self.base_url, "load_seconds": load_seconds, "props": self.props}

    def cancel_generation(self) -> None:
        """只中断当前生成，不停止服务器。"""
        self.stop_event.set()
        self.client = InferenceClient(
            self.base_url,
            api_key=self.config.api_key,
            request_timeout=self.config.request_timeout,
            stop_event=self.stop_event,
        )
        self.stop_event.clear()

    def new_client(self) -> InferenceClient:
        return InferenceClient(
            self.base_url,
            api_key=self.config.api_key,
            request_timeout=self.config.request_timeout,
        )

    def stop(self) -> None:
        self.stop_event.set()
        proc = self.proc
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            self.proc = None
        if self._reader and self._reader.is_alive():
            self._reader.join(timeout=2.0)
        self.client = None
        self._emit("推理服务已停止。")
