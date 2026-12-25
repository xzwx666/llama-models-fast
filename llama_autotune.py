#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 xzwx666
"""
llama.cpp 自动调优器 + 模型推理 / RPC 节点聚合
=============================================
根据 GGUF 模型参数、上下文长度和当前机器资源，自动生成候选启动配置，
通过临时启动 llama-server 实测生成/预填充速度与显存余量，最后给出推荐参数。

并支持：
- 自动发现局域网内的 llama.cpp rpc-server / ggml-rpc-server 节点（HELLO 握手校验）
- 将多个 RPC 节点聚合为 --rpc 端点列表，与推荐配置一起启动 llama-server
- 直接进行文本补全 / OpenAI 兼容对话推理（含流式输出）

依赖：Python 3.9+，仅使用标准库；桌面界面使用 tkinter。
适用：Windows 上带 llama-server.exe 的 llama.cpp（支持 --n-cpu-moe、--fit、
      --load-mode、--threads-batch、--rpc 等较新参数）。
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import platform
import queue
import re
import secrets
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from llama_infer import InferenceConfig, InferenceSession, InferCancelled
from llama_rpc import (
    DEFAULT_RPC_PORT,
    NODES_FILE,
    RPC_MAX_SERVERS,
    RpcNode,
    RpcServerConfig,
    RpcServerSession,
    app_base_dir,
    discover_rpc_nodes,
    format_endpoint,
    format_rpc_endpoints,
    parse_endpoint,
    parse_endpoints,
    probe_rpc_node,
    rpc_cli_args,
)

try:  # CLI 模式即使没有 tkinter 也能使用
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import filedialog, messagebox, simpledialog, ttk

    TK_AVAILABLE = True
except Exception:  # pragma: no cover - 运行环境缺少 tkinter 时
    TK_AVAILABLE = False


# ---------------------------------------------------------------------------
# 常量与基础工具
# ---------------------------------------------------------------------------

APP_NAME = "llama.cpp 自动调优器"
APP_VERSION = "1.1.1"

RPC_HEALTH_INTERVAL = 4.0
RPC_HEALTH_TIMEOUT = 0.7
RPC_OFFLINE_THRESHOLD = 2
RPC_CONFIG_FILE = app_base_dir() / "rpc_node_config.json"

IS_WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WINDOWS else 0


def fmt_gib(n_bytes: float) -> str:
    return f"{n_bytes / (1024 ** 3):.2f} GiB"


def fmt_mib(n_bytes: float) -> str:
    return f"{n_bytes / (1024 ** 2):.1f} MiB"


def run_capture(
    cmd: Sequence[str], timeout: float = 30.0, cwd: Optional[str] = None
) -> Tuple[int, str, str]:
    """运行命令并捕获 stdout/stderr；不弹出控制台窗口。"""
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=cwd,
            creationflags=CREATE_NO_WINDOW,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"
    except Exception as exc:  # noqa: BLE001
        return 1, "", str(exc)


def find_free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def quote_arg(arg: str) -> str:
    """Windows 命令行展示用引号处理。"""
    if arg == "":
        return '""'
    if any(ch.isspace() for ch in arg) or any(ch in '&|<>^' for ch in arg):
        return '"' + arg.replace('"', '\\"') + '"'
    return arg


def command_line(args: Sequence[str]) -> str:
    return " ".join(quote_arg(a) for a in args)


def default_section_name(model_path: str) -> str:
    p = Path(model_path)
    return p.parent.name if p.parent.name else p.stem


def get_ram_bytes() -> Tuple[int, int]:
    """返回 (物理内存总量, 当前可用物理内存)，单位字节。"""
    if IS_WINDOWS:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys), int(status.ullAvailPhys)
        return 0, 0
    try:
        total = avail = 0
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
        return total, avail
    except Exception:  # noqa: BLE001
        return 0, 0


def detect_cpu() -> Tuple[str, int, int]:
    logical = os.cpu_count() or 1
    physical = logical
    name = platform.processor() or ""
    # Windows 下 WMI/PowerShell 能同时给出物理核心数和 CPU 型号。
    if IS_WINDOWS:
        ps = [
            "powershell",
            "-NoProfile",
            "-Command",
            "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
            "Get-CimInstance Win32_Processor | Select-Object -First 1 "
            "Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress",
        ]
        rc, out, _ = run_capture(ps, timeout=20)
        if rc == 0 and out.strip():
            try:
                obj = json.loads(out.strip())
                name = str(obj.get("Name") or name).strip()
                physical = int(obj.get("NumberOfCores") or physical)
                logical = int(obj.get("NumberOfLogicalProcessors") or logical)
            except Exception:
                pass
    return name, max(1, physical), max(1, logical)


# ---------------------------------------------------------------------------
# GGUF 解析
# ---------------------------------------------------------------------------

# ggml type id -> (name, block size, type size in bytes)
# K-quant 的块大小：Q2_K=84, Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210, Q8_K=292
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    31: ("Q4_0_4_4", 32, 18),
    32: ("Q4_0_4_8", 32, 18),
    33: ("Q4_0_8_8", 32, 18),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    36: ("IQ4_NL_4_4", 32, 18),
    37: ("IQ4_NL_4_8", 32, 18),
    38: ("IQ4_NL_8_8", 32, 18),
    39: ("MXFP4", 32, 17),
}

# KV cache 支持的类型 -> 每元素平均字节数
KV_TYPE_BYTES: Dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 34.0 / 32.0,
    "q8_1": 36.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

# GGUF 的 general.file_type -> 显示名称
GGUF_FTYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
}

_GGUF_WANTED_EXACT = {
    "general.architecture",
    "general.name",
    "general.file_type",
    "general.size_label",
    "general.type",
    "general.quantization_version",
    "split.count",
}
_GGUF_WANTED_SUFFIXES = (
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.sliding_window",
    ".rope.dimension_count",
    ".rope.freq_base",
    ".expert_count",
    ".expert_used_count",
    ".expert_feed_forward_length",
    ".expert_shared_count",
    ".leading_dense_block_count",
    ".feed_forward_length",
)

_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_SCALAR_FMTS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}


def _read_gguf_string(f: Any) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _read_gguf_value(f: Any, vtype: int) -> Any:
    if vtype == 8:
        return _read_gguf_string(f)
    if vtype == 9:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        return [_read_gguf_value(f, elem_type) for _ in range(count)]
    fmt = _SCALAR_FMTS.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")
    size = _SCALAR_SIZES[vtype]
    raw = f.read(size)
    value = struct.unpack("<" + fmt, raw)[0]
    if vtype == 7:
        return bool(value)
    return value


def _skip_gguf_value(f: Any, vtype: int) -> None:
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        for _ in range(count):
            _skip_gguf_value(f, elem_type)
    else:
        size = _SCALAR_SIZES.get(vtype)
        if size is None:
            raise ValueError(f"Unsupported GGUF value type: {vtype}")
        f.seek(size, 1)


def _is_wanted_metadata(key: str) -> bool:
    return key in _GGUF_WANTED_EXACT or key.endswith(_GGUF_WANTED_SUFFIXES)


@dataclass
class ModelInfo:
    path: str
    arch: str
    name: str
    ftype: str
    n_params: int
    n_layer: int
    n_ctx_train: int
    n_embd: int
    n_head: int
    n_head_kv: int
    key_len: int
    value_len: int
    n_experts: int
    n_experts_used: int
    n_ff: int
    n_expert_ff: int
    leading_dense: int
    total_bytes: int
    expert_bytes: int
    non_expert_bytes: int
    expert_layer_bytes: Dict[int, int]
    layer_bytes: Dict[int, int]
    non_layer_bytes: int
    is_moe: bool
    warnings: List[str] = field(default_factory=list)

    @property
    def kv_heads(self) -> int:
        return self.n_head_kv if self.n_head_kv > 0 else self.n_head

    @property
    def moe_layer_count(self) -> int:
        return len(self.expert_layer_bytes)

    def kv_bytes_per_token(self, k_type: str, v_type: str) -> int:
        k_elems = self.kv_heads * max(1, self.key_len)
        v_elems = self.kv_heads * max(1, self.value_len)
        k_bpe = KV_TYPE_BYTES.get(k_type.lower())
        v_bpe = KV_TYPE_BYTES.get(v_type.lower())
        if k_bpe is None:
            raise ValueError(f"不支持的 KV 类型: {k_type}")
        if v_bpe is None:
            raise ValueError(f"不支持的 KV 类型: {v_type}")
        return int(round(self.n_layer * (k_elems * k_bpe + v_elems * v_bpe)))

    def kv_bytes(self, ctx: int, k_type: str, v_type: str) -> int:
        return self.kv_bytes_per_token(k_type, v_type) * int(ctx)

    def moe_gpu_expert_bytes(self, n_cpu_moe: int) -> int:
        """--n-cpu-moe N：前 N 层的专家放 CPU，返回 GPU 上剩余的专家权重字节数。"""
        return sum(b for layer, b in self.expert_layer_bytes.items() if layer >= n_cpu_moe)

    def moe_min_cpu_layers(self, budget_bytes: float) -> int:
        """在给定 GPU 专家预算下，最少需要放到 CPU 的前置层数。"""
        if budget_bytes < 0:
            return self.n_layer
        used = 0
        k = self.n_layer
        for layer in range(self.n_layer - 1, -1, -1):
            b = self.expert_layer_bytes.get(layer, 0)
            if used + b <= budget_bytes:
                used += b
                k = layer
            else:
                break
        return k

    def dense_gpu_weight_bytes(self, n_gpu_layers: int) -> int:
        if n_gpu_layers >= self.n_layer:
            return self.total_bytes
        if n_gpu_layers <= 0:
            return 0
        layers = sorted(self.layer_bytes.keys(), reverse=True)[:n_gpu_layers]
        return sum(self.layer_bytes[i] for i in layers)

    def dense_ngl_for_budget(self, budget_bytes: float) -> int:
        if budget_bytes >= self.total_bytes:
            return self.n_layer
        if budget_bytes <= 0:
            return 0
        used = 0
        ngl = 0
        for layer in sorted(self.layer_bytes.keys(), reverse=True):
            b = self.layer_bytes[layer]
            if used + b > budget_bytes:
                break
            used += b
            ngl += 1
        return min(ngl, self.n_layer)

    def summary(self) -> str:
        params = self.n_params / 1e9 if self.n_params else 0.0
        bits = []
        bits.append(f"{self.name or Path(self.path).name}")
        bits.append(f"架构 {self.arch or '?'}")
        bits.append(f"量化 {self.ftype}")
        bits.append(f"参数 {params:.2f}B")
        bits.append(f"{self.n_layer} 层")
        if self.is_moe:
            bits.append(f"MoE {self.n_experts} 专家 / 激活 {self.n_experts_used}")
        bits.append(f"原生上下文 {self.n_ctx_train or '?'}")
        bits.append(f"模型数据 {fmt_gib(self.total_bytes)}")
        return " | ".join(bits)


def parse_gguf(path: str) -> ModelInfo:
    """解析 GGUF 元数据和张量表，估算权重、专家、KV 大小。"""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError("不是有效的 GGUF 文件（缺少 GGUF 魔数）")
        version = struct.unpack("<I", f.read(4))[0]
        if version not in (2, 3):
            raise ValueError(f"暂不支持 GGUF 版本 {version}")
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        meta: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if _is_wanted_metadata(key):
                meta[key] = _read_gguf_value(f, vtype)
            else:
                _skip_gguf_value(f, vtype)

        arch = str(meta.get("general.architecture", "") or "")
        try:
            split_count = int(meta.get("split.count", 1) or 1)
        except Exception:
            split_count = 1
        if split_count > 1:
            raise ValueError(
                f"检测到分片 GGUF 模型（split.count={split_count}）；"
                "当前版本暂不支持多文件分片，请合并为单个 GGUF 或使用 llama-gguf-split --merge。"
            )
        prefix = arch + "." if arch else ""

        def m(key: str, default: int = 0) -> int:
            try:
                value = meta.get(prefix + key, meta.get(key, default))
                return int(value)
            except Exception:
                return default

        n_layer = m("block_count")
        n_ctx_train = m("context_length")
        n_embd = m("embedding_length")
        n_head = m("attention.head_count", 1)
        n_head_kv = m("attention.head_count_kv", n_head)
        key_len = m("attention.key_length")
        value_len = m("attention.value_length")
        n_experts = m("expert_count")
        n_experts_used = m("expert_used_count")
        n_ff = m("feed_forward_length")
        n_expert_ff = m("expert_feed_forward_length")
        leading_dense = m("leading_dense_block_count")
        if key_len <= 0:
            key_len = max(1, n_embd // max(1, n_head))
        if value_len <= 0:
            value_len = key_len

        total_bytes = 0
        n_params = 0
        expert_bytes = 0
        layer_bytes: Dict[int, int] = {}
        expert_layer_bytes: Dict[int, int] = {}
        unknown_types: set[int] = set()
        max_layer = -1

        layer_re = re.compile(r"^(?:blk|layers)\.(\d+)\.")
        for _ in range(n_tensors):
            name = _read_gguf_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ttype = struct.unpack("<I", f.read(4))[0]
            _offset = struct.unpack("<Q", f.read(8))[0]

            n_elem = 1
            for d in dims:
                n_elem *= int(d)
            n_params += n_elem

            traits = GGML_TYPES.get(ttype)
            if traits is None:
                unknown_types.add(ttype)
                nbytes = 0
            else:
                _tname, blck, tsize = traits
                nbytes = (n_elem // blck) * tsize
            total_bytes += nbytes

            lm = layer_re.match(name)
            if lm:
                layer_idx = int(lm.group(1))
                max_layer = max(max_layer, layer_idx)
                layer_bytes[layer_idx] = layer_bytes.get(layer_idx, 0) + nbytes
            low = name.lower()
            is_expert_tensor = (
                n_experts > 1
                and name.endswith(".weight")
                and ("exps" in low or "experts" in low)
                and "shexp" not in low
                and "shared" not in low
            )
            if is_expert_tensor:
                expert_bytes += nbytes
                if lm:
                    ei = int(lm.group(1))
                    expert_layer_bytes[ei] = expert_layer_bytes.get(ei, 0) + nbytes

        if n_layer <= 0:
            n_layer = max_layer + 1 if max_layer >= 0 else 0
        if n_layer <= 0:
            raise ValueError("无法从 GGUF 确定层数")

        non_expert_bytes = total_bytes - expert_bytes
        non_layer_bytes = max(0, total_bytes - sum(layer_bytes.values()))
        is_moe = bool(n_experts > 1 and expert_bytes > 0)
        warnings: List[str] = []
        if unknown_types:
            warnings.append(
                "存在未识别的张量量化类型: "
                + ", ".join(str(t) for t in sorted(unknown_types))
                + "，显存估算可能偏小"
            )
        if n_experts > 1 and not is_moe:
            warnings.append(
                "模型元数据声明为 MoE，但未识别到 *_exps.weight 张量；专家内存估算可能不准确"
            )
        if n_ctx_train <= 0:
            warnings.append("模型元数据未提供原生上下文长度")

        ftype_id = int(meta.get("general.file_type", -1) or -1)
        ftype = GGUF_FTYPE_NAMES.get(ftype_id, f"file_type={ftype_id}" if ftype_id >= 0 else "未知")
        name = str(meta.get("general.name", "") or Path(path).stem)

        return ModelInfo(
            path=str(Path(path).resolve()),
            arch=arch,
            name=name,
            ftype=ftype,
            n_params=n_params,
            n_layer=n_layer,
            n_ctx_train=n_ctx_train,
            n_embd=n_embd,
            n_head=n_head,
            n_head_kv=n_head_kv,
            key_len=key_len,
            value_len=value_len,
            n_experts=n_experts,
            n_experts_used=n_experts_used,
            n_ff=n_ff,
            n_expert_ff=n_expert_ff,
            leading_dense=leading_dense,
            total_bytes=total_bytes,
            expert_bytes=expert_bytes,
            non_expert_bytes=non_expert_bytes,
            expert_layer_bytes=dict(sorted(expert_layer_bytes.items())),
            layer_bytes=dict(sorted(layer_bytes.items())),
            non_layer_bytes=non_layer_bytes,
            is_moe=is_moe,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# 硬件探测
# ---------------------------------------------------------------------------


@dataclass
class GpuDevice:
    device_id: str
    name: str
    total_mb: int
    free_mb: int


@dataclass
class HardwareInfo:
    server_path: str
    llama_version: str
    cpu_name: str
    physical_cores: int
    logical_cores: int
    ram_total_bytes: int
    ram_available_bytes: int
    gpu_name: str
    gpu_device_id: str
    vram_total_mb: int
    vram_free_mb: int
    driver_version: str
    gpu_usable: bool
    can_query_vram: bool
    gpu_devices: List[GpuDevice] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def get_gpu_free_mb(self) -> Optional[int]:
        """动态查询显存余量（NVIDIA）；非 NVIDIA 或查询失败返回 None。"""
        if not self.can_query_vram:
            return None
        rc, out, _ = run_capture(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            timeout=10,
        )
        if rc != 0:
            return None
        try:
            return int(out.strip().splitlines()[0].strip())
        except Exception:
            return None

    def summary(self) -> str:
        gpu = (
            f"{self.gpu_name} {self.vram_total_mb} MiB，当前可用 {self.vram_free_mb} MiB"
            if self.gpu_usable
            else "未检测到 llama.cpp 可用的 GPU，将按 CPU 模式调优"
        )
        ram = f"{self.ram_total_bytes / (1024 ** 3):.1f} GiB 内存，可用 {self.ram_available_bytes / (1024 ** 3):.1f} GiB"
        return (
            f"CPU: {self.cpu_name}（{self.physical_cores} 核 / {self.logical_cores} 线程） | "
            f"RAM: {ram} | GPU: {gpu}"
        )


def _parse_nvidia_smi() -> List[Dict[str, Any]]:
    rc, out, _ = run_capture(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=15,
    )
    if rc != 0:
        return []
    gpus: List[Dict[str, Any]] = []
    for row in csv.reader(out.splitlines()):
        if len(row) < 6:
            continue
        try:
            gpus.append(
                {
                    "index": int(row[0].strip()),
                    "name": row[1].strip(),
                    "total_mb": int(float(row[2].strip())),
                    "free_mb": int(float(row[3].strip())),
                    "used_mb": int(float(row[4].strip())),
                    "driver": row[5].strip(),
                }
            )
        except Exception:
            continue
    return gpus


def _parse_llama_devices(server_path: str) -> List[GpuDevice]:
    if not server_path or not Path(server_path).is_file():
        return []
    rc, out, err = run_capture([server_path, "--list-devices"], timeout=30, cwd=str(Path(server_path).parent))
    text = (out or "") + "\n" + (err or "")
    devices: List[GpuDevice] = []
    pat = re.compile(r"^\s*([A-Za-z0-9_.+-]+):\s*(.*?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)\s*$")
    for line in text.splitlines():
        m = pat.match(line)
        if m:
            devices.append(GpuDevice(m.group(1), m.group(2).strip(), int(m.group(3)), int(m.group(4))))
    return devices


def detect_hardware(server_path: str) -> HardwareInfo:
    cpu_name, physical, logical = detect_cpu()
    ram_total, ram_avail = get_ram_bytes()
    warnings: List[str] = []

    nv = _parse_nvidia_smi()
    devices = _parse_llama_devices(server_path)
    version = ""
    if server_path and Path(server_path).is_file():
        rc, out, err = run_capture([server_path, "--version"], timeout=20, cwd=str(Path(server_path).parent))
        text = (out or "") + (err or "")
        for line in text.splitlines():
            if line.lower().startswith("version:"):
                version = line.split(":", 1)[1].strip()
                break

    # 优先选择 llama.cpp 实际可用的 CUDA 设备；没有设备信息则退化为 nvidia-smi。
    chosen: Optional[GpuDevice] = None
    if devices:
        for d in devices:
            if d.device_id.upper().startswith("CUDA"):
                chosen = d
                break
        if chosen is None:
            chosen = devices[0]
    elif nv:
        g0 = nv[0]
        chosen = GpuDevice("CUDA0", g0["name"], g0["total_mb"], g0["free_mb"])

    driver = nv[0]["driver"] if nv else ""
    # 只有 llama.cpp 的 --list-devices 真的列出设备时才认为 GPU 可用；
    # 仅 nvidia-smi 能看到显卡但 llama.cpp 看不到，通常是缺少 CUDA 运行库。
    gpu_usable = bool(devices) and chosen is not None
    if nv and not devices:
        warnings.append(
            "nvidia-smi 检测到 NVIDIA 显卡，但 llama.cpp 的 --list-devices 没有列出 GPU。"
            "通常是缺少 CUDA 运行库或驱动不兼容，本次将按 CPU 模式调优。"
        )
    elif not nv and devices:
        warnings.append("未找到 nvidia-smi；只能使用 llama.cpp 报告的总显存/初始可用显存，无法动态检查显存余量。")
    elif len(devices) > 1 or len(nv) > 1:
        warnings.append("检测到多张显卡；本次仅按第一张显卡的显存进行估算和调优。")

    return HardwareInfo(
        server_path=str(Path(server_path).resolve()) if server_path else "",
        llama_version=version,
        cpu_name=cpu_name,
        physical_cores=physical,
        logical_cores=logical,
        ram_total_bytes=ram_total,
        ram_available_bytes=ram_avail,
        gpu_name=chosen.name if chosen else "",
        gpu_device_id=chosen.device_id if chosen else "",
        vram_total_mb=chosen.total_mb if chosen else 0,
        vram_free_mb=chosen.free_mb if chosen else 0,
        driver_version=driver,
        gpu_usable=bool(gpu_usable),
        can_query_vram=bool(nv),
        gpu_devices=devices,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 配置、候选与内存估算
# ---------------------------------------------------------------------------


@dataclass
class TuneSettings:
    server_path: str
    model_path: str
    ctx: int = 262144
    kv_type: str = "q8_0"
    target: str = "balanced"  # balanced | chat | prefill
    safety_mb: int = 384
    prefill_tokens: int = 2048
    gen_tokens: int = 96
    repeats: int = 2
    deep: bool = True
    startup_timeout: float = 180.0
    request_timeout: float = 600.0
    batch: int = 2048
    parallel: int = 1
    section: str = ""
    rpc: str = ""  # 逗号分隔的 RPC 端点，调优时一并接入

    def weights(self) -> Tuple[float, float]:
        if self.target == "chat":
            return 0.8, 0.2
        if self.target == "prefill":
            return 0.3, 0.7
        return 0.6, 0.4


TARGET_LABELS = {
    "balanced": "平衡",
    "chat": "对话/生成优先",
    "prefill": "长文档/预填充优先",
}

KV_CHOICES = ["q8_0", "q5_1", "q4_0", "f16"]


def kv_fallback_chain(preferred: str) -> List[str]:
    preferred = preferred.lower()
    if preferred == "f16":
        return ["f16", "q8_0", "q5_1", "q4_0"]
    if preferred == "q8_0":
        return ["q8_0", "q5_1", "q4_0"]
    if preferred == "q5_1":
        return ["q5_1", "q4_0"]
    if preferred == "q4_0":
        return ["q4_0"]
    return [preferred]


@dataclass
class ServerConfig:
    ctx: int
    ngl: int
    n_cpu_moe: Optional[int] = None
    cpu_moe: bool = False
    kv_k: str = "q8_0"
    kv_v: str = "q8_0"
    flash_attn: bool = True
    batch: int = 2048
    ubatch: int = 512
    threads: int = 8
    threads_batch: int = 8
    load_mode: str = "mmap"
    fit_off: bool = True
    parallel: int = 1
    no_kv_offload: bool = False
    rpc: str = ""

    def signature(self) -> Tuple[Any, ...]:
        return (
            self.ctx,
            self.ngl,
            self.n_cpu_moe,
            self.cpu_moe,
            self.kv_k,
            self.kv_v,
            self.flash_attn,
            self.batch,
            self.ubatch,
            self.threads,
            self.threads_batch,
            self.load_mode,
            self.fit_off,
            self.parallel,
            self.no_kv_offload,
            self.rpc,
        )

    def to_cli_args(self) -> List[str]:
        args: List[str] = [
            "-c",
            str(self.ctx),
            "-np",
            str(self.parallel),
            "-ngl",
            str(self.ngl),
        ]
        if self.cpu_moe:
            args.append("--cpu-moe")
        elif self.n_cpu_moe is not None:
            args.extend(["--n-cpu-moe", str(self.n_cpu_moe)])
        args.extend(
            [
                "-fa",
                "on" if self.flash_attn else "off",
                "-ctk",
                self.kv_k,
                "-ctv",
                self.kv_v,
                "-b",
                str(self.batch),
                "-ub",
                str(self.ubatch),
                "-t",
                str(self.threads),
                "-tb",
                str(self.threads_batch),
            ]
        )
        if self.load_mode:
            args.extend(["--load-mode", self.load_mode])
        if self.fit_off:
            args.extend(["--fit", "off"])
        if self.no_kv_offload:
            args.append("--no-kv-offload")
        args.extend(rpc_cli_args(self.rpc))
        return args

    def label(self, model: ModelInfo) -> str:
        bits: List[str] = []
        if model.is_moe:
            if self.ngl == 0:
                bits.append("CPU-only")
            elif self.cpu_moe or (
                self.n_cpu_moe is not None and self.n_cpu_moe >= model.n_layer
            ):
                bits.append(f"MoE专家CPU全部/{model.n_layer}层")
            elif self.n_cpu_moe is not None:
                bits.append(f"MoE专家CPU前{self.n_cpu_moe}/{model.n_layer}层")
            else:
                bits.append("MoE专家全GPU")
        else:
            bits.append("ngl=" + ("all" if self.ngl >= model.n_layer else str(self.ngl)))
        bits.append(f"KV {self.kv_k}/{self.kv_v}")
        bits.append(f"ub={self.ubatch}")
        bits.append(f"t={self.threads}/{self.threads_batch}")
        bits.append(f"load={self.load_mode}")
        if self.rpc:
            bits.append(f"RPC×{len(parse_endpoints(self.rpc))}")
        return " | ".join(bits)


def scratch_estimate_bytes(ubatch: int) -> int:
    """CUDA 计算缓冲/CUDA graph/驱动开销的粗估；实际测试时以 nvidia-smi 为准。"""
    return int((384.0 + 0.30 * ubatch) * 1024 * 1024)


def gpu_weight_bytes(model: ModelInfo, cfg: ServerConfig, hw: HardwareInfo) -> int:
    if not hw.gpu_usable or cfg.ngl <= 0:
        return 0
    if model.is_moe:
        if cfg.cpu_moe or (cfg.n_cpu_moe is not None and cfg.n_cpu_moe >= model.n_layer):
            return model.non_expert_bytes
        k = cfg.n_cpu_moe if cfg.n_cpu_moe is not None else 0
        return model.non_expert_bytes + model.moe_gpu_expert_bytes(k)
    return model.dense_gpu_weight_bytes(cfg.ngl)


def kv_on_gpu_bytes(model: ModelInfo, cfg: ServerConfig, hw: HardwareInfo) -> int:
    if not hw.gpu_usable or cfg.ngl <= 0 or cfg.no_kv_offload:
        return 0
    return model.kv_bytes(cfg.ctx, cfg.kv_k, cfg.kv_v)


def host_kv_bytes(model: ModelInfo, cfg: ServerConfig, hw: HardwareInfo) -> int:
    if not hw.gpu_usable or cfg.ngl <= 0 or cfg.no_kv_offload:
        return model.kv_bytes(cfg.ctx, cfg.kv_k, cfg.kv_v)
    return 0


def predicted_gpu_used_bytes(model: ModelInfo, cfg: ServerConfig, hw: HardwareInfo) -> int:
    if not hw.gpu_usable:
        return 0
    return (
        gpu_weight_bytes(model, cfg, hw)
        + kv_on_gpu_bytes(model, cfg, hw)
        + scratch_estimate_bytes(cfg.ubatch)
    )


def cpu_weight_bytes(model: ModelInfo, cfg: ServerConfig, hw: HardwareInfo) -> int:
    if not hw.gpu_usable:
        return model.total_bytes
    return max(0, model.total_bytes - gpu_weight_bytes(model, cfg, hw))


def load_mode_for(model: ModelInfo, cfg: ServerConfig, hw: HardwareInfo) -> str:
    """根据当前可用内存决定是否使用 --load-mode none。"""
    need = (
        cpu_weight_bytes(model, cfg, hw)
        + host_kv_bytes(model, cfg, hw)
        + int(1.5 * 1024 ** 3)
    )
    return "none" if hw.ram_available_bytes >= need else "mmap"


def config_key(cfg: ServerConfig) -> Tuple[Any, ...]:
    return cfg.signature()


def target_score(gen_tps: float, prefill_tps: float, weights: Tuple[float, float]) -> float:
    wg, wp = weights
    if gen_tps <= 0 or prefill_tps <= 0:
        return 0.0
    return (gen_tps ** wg) * (prefill_tps ** wp)


def validate_tune_settings(
    settings: TuneSettings, model: ModelInfo
) -> List[str]:
    """返回错误列表；空列表表示可以开始。"""
    errors: List[str] = []
    if not settings.model_path or not Path(settings.model_path).is_file():
        errors.append("模型 GGUF 文件不存在")
    if not settings.server_path or not Path(settings.server_path).is_file():
        errors.append("llama-server.exe 不存在")
    if settings.ctx < 1024:
        errors.append("上下文长度至少为 1024")
    if settings.ctx > 100_000_000:
        errors.append("上下文长度过大")
    if settings.safety_mb < 0:
        errors.append("显存安全余量不能为负数")
    if settings.prefill_tokens < 64:
        errors.append("预填充测试 token 至少为 64")
    if settings.gen_tokens < 8:
        errors.append("生成测试 token 至少为 8")
    if settings.repeats < 1:
        errors.append("重复次数至少为 1")
    if settings.batch < 1:
        errors.append("batch 必须大于 0")
    if settings.kv_type.lower() not in KV_TYPE_BYTES:
        errors.append(f"不支持的 KV 缓存类型: {settings.kv_type}")
    if settings.prefill_tokens + settings.gen_tokens + 64 > settings.ctx:
        errors.append("上下文长度太短，无法容纳基准测试的提示和生成 token")
    if settings.target not in TARGET_LABELS:
        errors.append("未知的调优目标")
    return errors


def tune_warnings(settings: TuneSettings, model: ModelInfo) -> List[str]:
    warnings: List[str] = []
    if model.n_ctx_train and settings.ctx > model.n_ctx_train:
        warnings.append(
            f"请求上下文 {settings.ctx} 大于模型原生上下文 {model.n_ctx_train}；"
            "脚本不会自动添加 RoPE/YaRN 参数，请确认模型本身能处理该长度。"
        )
    if model.is_moe and model.n_experts > 0:
        warnings.append(
            f"MoE 模型：总专家 {model.n_experts}，每次激活 {model.n_experts_used}；"
            "未激活专家仍会占用显存或内存。"
        )
    return warnings


def ui_or_default_section(settings: TuneSettings, model: ModelInfo) -> str:
    return settings.section.strip() or default_section_name(model.path)


# ---------------------------------------------------------------------------
# 临时 llama-server 会话
# ---------------------------------------------------------------------------


class TuneCancelled(Exception):
    pass


class ServerSession:
    """启动一个临时 llama-server，在固定端口上做基准测试。"""

    def __init__(
        self,
        cfg: ServerConfig,
        model: ModelInfo,
        hw: HardwareInfo,
        stop_event: threading.Event,
        request_timeout: float = 600.0,
        startup_timeout: float = 180.0,
    ):
        self.cfg = cfg
        self.model = model
        self.hw = hw
        self.stop_event = stop_event
        self.request_timeout = float(request_timeout)
        self.startup_timeout = float(startup_timeout)
        self.api_key = secrets.token_hex(12)
        self.port = find_free_port()
        self.proc: Optional[subprocess.Popen] = None
        self.log_tail: deque = deque(maxlen=120)
        self._log_lock = threading.Lock()
        self._reader: Optional[threading.Thread] = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._started_at = 0.0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _check_cancel(self) -> None:
        if self.stop_event.is_set():
            raise TuneCancelled()

    def _args(self) -> List[str]:
        args = [
            self.hw.server_path,
            "-m",
            self.model.path,
        ]
        args.extend(self.cfg.to_cli_args())
        args.extend(
            [
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--api-key",
                self.api_key,
                "--no-webui",
                "--jinja",
                "--log-verbosity",
                "2",
            ]
        )
        return args

    def start(self) -> Dict[str, Any]:
        self._check_cancel()
        cmd = self._args()
        cwd = str(Path(self.hw.server_path).parent)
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
        self._reader = threading.Thread(target=self._read_logs, name="llama-log", daemon=True)
        self._reader.start()

        deadline = self._started_at + self.startup_timeout
        while True:
            self._check_cancel()
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server 提前退出（exit={self.proc.returncode}）。\n{self.tail_text()}"
                )
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"等待 llama-server 就绪超时（{self.startup_timeout:.0f}s）。\n{self.tail_text()}"
                )
            try:
                status, _ = self._request(
                    "GET", "/health", timeout=3.0, allow_http_error=True
                )
            except TuneCancelled:
                raise
            except RuntimeError:
                # 模型仍在加载时端口可能尚未开始监听，继续轮询。
                status = 0
            if status == 200:
                break
            time.sleep(0.5)

        load_seconds = time.monotonic() - self._started_at
        # 验证实际分配的上下文与请求一致，避免 --fit 等机制悄悄缩小上下文。
        status, props = self._request_json("GET", "/props", timeout=15.0)
        if status != 200 or not isinstance(props, dict):
            raise RuntimeError("无法读取 /props 验证上下文大小")
        actual_ctx = 0
        try:
            actual_ctx = int(
                props.get("default_generation_settings", {}).get("n_ctx")
                or props.get("n_ctx")
                or 0
            )
        except Exception:
            actual_ctx = 0
        if actual_ctx and actual_ctx != self.cfg.ctx:
            raise RuntimeError(
                f"服务器实际上下文为 {actual_ctx}，与请求的 {self.cfg.ctx} 不一致"
            )

        free_mb = self.hw.get_gpu_free_mb()
        return {"load_seconds": load_seconds, "vram_free_mb": free_mb, "actual_ctx": actual_ctx}

    def _read_logs(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                line = line.rstrip("\r\n")
                with self._log_lock:
                    self.log_tail.append(line)
        except Exception:
            pass

    def tail_text(self, n: int = 14) -> str:
        with self._log_lock:
            lines = list(self.log_tail)[-n:]
        return "\n".join(lines)

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = 60.0,
        allow_http_error: bool = False,
    ) -> Tuple[int, Any]:
        self._check_cancel()
        url = self.base_url + path
        data = None
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                raw = resp.read()
                return int(resp.status), raw
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            if allow_http_error:
                return int(exc.code), raw
            text = raw.decode("utf-8", "replace") if raw else ""
            raise RuntimeError(f"HTTP {exc.code} {path}: {text[:500]}") from exc
        except Exception as exc:  # noqa: BLE001
            if self.stop_event.is_set():
                raise TuneCancelled() from exc
            raise RuntimeError(f"请求失败 {path}: {exc}") from exc

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = 60.0,
    ) -> Tuple[int, Any]:
        status, raw = self._request(method, path, payload, timeout)
        try:
            obj = json.loads(raw.decode("utf-8")) if raw else None
        except Exception as exc:
            raise RuntimeError(f"服务器返回了非 JSON 数据: {path}") from exc
        return status, obj

    def tokenize(self, text: str) -> Dict[str, Any]:
        status, obj = self._request_json(
            "POST", "/tokenize", {"content": text}, timeout=self.request_timeout
        )
        if status != 200 or not isinstance(obj, dict):
            raise RuntimeError("调用 /tokenize 失败")
        return obj

    def completion(
        self,
        prompt: str,
        n_predict: int,
        ignore_eos: bool = True,
    ) -> Dict[str, Any]:
        payload = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": False,
            "stream": False,
            "ignore_eos": bool(ignore_eos),
        }
        status, obj = self._request_json(
            "POST", "/completion", payload, timeout=self.request_timeout
        )
        if status != 200 or not isinstance(obj, dict):
            raise RuntimeError("调用 /completion 失败")
        if "timings" not in obj:
            raise RuntimeError("completion 响应缺少 timings")
        return obj

    def gpu_free_mb(self) -> Optional[int]:
        return self.hw.get_gpu_free_mb()

    def _terminate(self) -> None:
        proc = self.proc
        if proc is None:
            return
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
        if self._reader and self._reader.is_alive():
            self._reader.join(timeout=2.0)
        self.proc = None

    def stop(self) -> None:
        self._terminate()

    def terminate_now(self) -> None:
        """给取消按钮使用：非阻塞地结束当前进程。"""
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 基准测试
# ---------------------------------------------------------------------------

_BENCH_SENTENCE = (
    "The quick brown fox jumps over the lazy dog while the sun sets slowly "
    "behind the distant hills. "
)
_GEN_PROMPT = "Write one short paragraph about the ocean and its tides."


def _benchmark_prefill_prompt(
    session: ServerSession, target_tokens: int, max_tokens: int
) -> str:
    """按目标 token 数构造重复提示；实际 token 数以服务器返回的 prompt_n 为准。"""
    probe = _BENCH_SENTENCE * 8
    tok = session.tokenize(probe)
    tokens = tok.get("tokens") if isinstance(tok, dict) else None
    per_repeat = max(1.0, (len(tokens) if isinstance(tokens, list) else 0) / 8.0)
    target_tokens = max(64, min(int(target_tokens), int(max_tokens)))
    reps = max(1, int(round(target_tokens / per_repeat)))
    while reps > 1 and reps * per_repeat > max_tokens:
        reps -= 1
    return _BENCH_SENTENCE * reps


def run_benchmark(
    session: ServerSession,
    settings: TuneSettings,
    hw: HardwareInfo,
    ctx: int,
) -> Dict[str, Any]:
    """在一个已启动的服务器上测预填充与生成速度。"""
    # 给输出留出余量，避免接近上下文上限。
    max_prefill_tokens = max(64, ctx - max(settings.gen_tokens, 8) - 128)
    long_prompt = _benchmark_prefill_prompt(
        session, settings.prefill_tokens, max_prefill_tokens
    )

    # 预热：先让图分配、线程池和 CUDA kernel 进入稳定状态。
    session.completion("Hello.", 8, ignore_eos=True)
    session.completion(long_prompt, 1, ignore_eos=True)

    vram_samples: List[int] = []

    def sample_vram() -> None:
        value = session.gpu_free_mb()
        if value is not None:
            vram_samples.append(int(value))

    sample_vram()
    gen_samples: List[float] = []
    prefill_samples: List[float] = []
    prompt_n_last = 0
    gen_n_last = 0

    for _ in range(max(1, int(settings.repeats))):
        r_gen = session.completion(_GEN_PROMPT, int(settings.gen_tokens), ignore_eos=True)
        timings = r_gen.get("timings", {})
        gen_tps = float(timings.get("predicted_per_second") or 0.0)
        if gen_tps > 0:
            gen_samples.append(gen_tps)
        gen_n_last = int(timings.get("predicted_n") or 0)

        r_pref = session.completion(long_prompt, 1, ignore_eos=True)
        timings2 = r_pref.get("timings", {})
        prefill_tps = float(timings2.get("prompt_per_second") or 0.0)
        if prefill_tps > 0:
            prefill_samples.append(prefill_tps)
        prompt_n_last = int(timings2.get("prompt_n") or 0)
        sample_vram()

    gen_tps = statistics.median(gen_samples) if gen_samples else 0.0
    prefill_tps = statistics.median(prefill_samples) if prefill_samples else 0.0
    return {
        "gen_tps": gen_tps,
        "prefill_tps": prefill_tps,
        "gen_samples": gen_samples,
        "prefill_samples": prefill_samples,
        "prompt_n": prompt_n_last,
        "gen_n": gen_n_last,
        "vram_min_mb": min(vram_samples) if vram_samples else None,
    }


# ---------------------------------------------------------------------------
# 自动调优
# ---------------------------------------------------------------------------


class AutoTuner:
    """生成候选配置 -> 实际启动服务器测试 -> 选优。"""

    def __init__(
        self,
        settings: TuneSettings,
        model: ModelInfo,
        hw: HardwareInfo,
        log: Optional[Callable[[str], None]] = None,
        status: Optional[Callable[[str], None]] = None,
        on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.settings = settings
        self.model = model
        self.hw = hw
        self._log = log or (lambda msg: print(msg, flush=True))
        self._status = status or (lambda msg: None)
        self._on_result = on_result or (lambda result: None)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._session: Optional[ServerSession] = None
        self.results: List[Dict[str, Any]] = []
        self._results_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self.best: Optional[Dict[str, Any]] = None
        self._weight_gen, self._weight_prefill = settings.weights()

    # ---- 取消与日志 -----------------------------------------------------

    def cancel(self) -> None:
        self._stop_event.set()
        with self._lock:
            session = self._session
        if session is not None:
            session.terminate_now()

    def _check_cancel(self) -> None:
        if self._stop_event.is_set():
            raise TuneCancelled()

    def _emit(self, message: str) -> None:
        try:
            self._log(message)
        except Exception:
            pass

    def _emit_status(self, message: str) -> None:
        try:
            self._status(message)
        except Exception:
            pass

    # ---- 内存/候选 ------------------------------------------------------

    def _gpu_free_mb_now(self) -> Optional[int]:
        value = self.hw.get_gpu_free_mb()
        if value is not None:
            return int(value)
        if self.hw.gpu_usable:
            return int(self.hw.vram_free_mb)
        return None

    def _kv_might_fit(self, kv_type: str) -> bool:
        if not self.hw.gpu_usable:
            return True
        free_mb = self._gpu_free_mb_now()
        if free_mb is None:
            return True
        if self.model.is_moe:
            needed = (
                self.model.non_expert_bytes
                + self.model.kv_bytes(self.settings.ctx, kv_type, kv_type)
                + scratch_estimate_bytes(512)
                + self.settings.safety_mb * 1024 * 1024
            )
            if needed > free_mb * 1024 * 1024 + 256 * 1024 * 1024:
                self._emit(
                    f"  KV {kv_type}: 即使全部专家放内存，估算也超过显存，跳过"
                )
                return False
        return True

    def _ubatch_options(self, kv_type: str) -> List[int]:
        if self.settings.deep:
            return [1024, 512]
        # 快速模式：优先 prefill 吞吐高的 1024，但必须至少放得下“全部专家在内存”。
        free_mb = self._gpu_free_mb_now()
        if self.hw.gpu_usable and free_mb is not None and self.model.is_moe:
            needed = (
                self.model.non_expert_bytes
                + self.model.kv_bytes(self.settings.ctx, kv_type, kv_type)
                + scratch_estimate_bytes(1024)
                + self.settings.safety_mb * 1024 * 1024
            )
            if needed > free_mb * 1024 * 1024:
                return [512]
        return [1024]

    def _build_base_candidates(self, kv_type: str) -> List[ServerConfig]:
        s = self.settings
        cfg_list: List[ServerConfig] = []
        seen: set[Tuple[Any, ...]] = set()
        safety_bytes = s.safety_mb * 1024 * 1024
        threads = self.hw.physical_cores
        threads_batch = self.hw.logical_cores

        for ubatch in self._ubatch_options(kv_type):
            scratch = scratch_estimate_bytes(ubatch)
            free_mb = self._gpu_free_mb_now() if self.hw.gpu_usable else None
            free_bytes = (free_mb or 0) * 1024 * 1024

            raw: List[ServerConfig] = []
            if not self.hw.gpu_usable:
                raw.append(
                    ServerConfig(
                        ctx=s.ctx,
                        ngl=0,
                        n_cpu_moe=None,
                        cpu_moe=False,
                        kv_k=kv_type,
                        kv_v=kv_type,
                        flash_attn=True,
                        batch=s.batch,
                        ubatch=ubatch,
                        threads=threads,
                        threads_batch=threads_batch,
                        load_mode="mmap",
                        fit_off=True,
                        parallel=s.parallel,
                        rpc=s.rpc,
                    )
                )
            elif self.model.is_moe:
                kv_bytes = self.model.kv_bytes(s.ctx, kv_type, kv_type)
                budget = (
                    free_bytes
                    - self.model.non_expert_bytes
                    - kv_bytes
                    - scratch
                    - safety_bytes
                )
                k_min = self.model.moe_min_cpu_layers(budget)
                ks = sorted({min(self.model.n_layer, k_min), min(self.model.n_layer, k_min + 1)})
                for k in ks:
                    raw.append(
                        ServerConfig(
                            ctx=s.ctx,
                            ngl=99,
                            n_cpu_moe=None if k >= self.model.n_layer else k,
                            cpu_moe=(k >= self.model.n_layer),
                            kv_k=kv_type,
                            kv_v=kv_type,
                            flash_attn=True,
                            batch=s.batch,
                            ubatch=ubatch,
                            threads=threads,
                            threads_batch=threads_batch,
                            load_mode="mmap",
                            fit_off=True,
                            parallel=s.parallel,
                            rpc=s.rpc,
                        )
                    )
            else:
                kv_bytes = self.model.kv_bytes(s.ctx, kv_type, kv_type)
                budget = free_bytes - kv_bytes - scratch - safety_bytes
                ngl = self.model.dense_ngl_for_budget(budget)
                for n in sorted({ngl, max(0, ngl - 1)}, reverse=True):
                    raw.append(
                        ServerConfig(
                            ctx=s.ctx,
                            ngl=n,
                            n_cpu_moe=None,
                            cpu_moe=False,
                            kv_k=kv_type,
                            kv_v=kv_type,
                            flash_attn=True,
                            batch=s.batch,
                            ubatch=ubatch,
                            threads=threads,
                            threads_batch=threads_batch,
                            load_mode="mmap",
                            fit_off=True,
                            parallel=s.parallel,
                            rpc=s.rpc,
                        )
                    )

            for cfg in raw:
                cfg.load_mode = load_mode_for(self.model, cfg, self.hw)
                key = cfg.signature()
                if key in seen:
                    continue
                seen.add(key)
                cfg_list.append(cfg)
        return cfg_list

    # ---- 启动与测量 -----------------------------------------------------

    def _wait_gpu_release(self, free_before: Optional[int]) -> None:
        if free_before is None:
            time.sleep(0.4)
            return
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            cur = self.hw.get_gpu_free_mb()
            if cur is None or cur >= free_before - 96:
                return
            time.sleep(0.25)

    def test_candidate(self, cfg: ServerConfig, phase: str) -> Dict[str, Any]:
        self._check_cancel()
        key = cfg.signature()
        cached = self._results_by_key.get(key)
        if cached is not None:
            return cached

        free_before = self.hw.get_gpu_free_mb()
        self._status(f"测试: {cfg.label(self.model)}")
        self._emit(f"[{phase}] 启动测试：{cfg.label(self.model)}")
        session = ServerSession(
            cfg,
            self.model,
            self.hw,
            self._stop_event,
            request_timeout=self.settings.request_timeout,
            startup_timeout=self.settings.startup_timeout,
        )
        with self._lock:
            self._session = session

        row: Dict[str, Any] = {
            "id": len(self.results) + 1,
            "phase": phase,
            "config": cfg,
            "label": cfg.label(self.model),
            "ok": False,
            "safe": False,
            "score": 0.0,
            "gen_tps": 0.0,
            "prefill_tps": 0.0,
            "vram_free_mb": None,
            "load_seconds": None,
            "status": "",
            "error": "",
            "prompt_n": 0,
            "gen_n": 0,
        }
        try:
            load_info = session.start()
            bench = run_benchmark(session, self.settings, self.hw, cfg.ctx)
            row["ok"] = True
            row["gen_tps"] = float(bench["gen_tps"])
            row["prefill_tps"] = float(bench["prefill_tps"])
            row["load_seconds"] = float(load_info.get("load_seconds") or 0.0)
            row["prompt_n"] = int(bench.get("prompt_n") or 0)
            row["gen_n"] = int(bench.get("gen_n") or 0)
            vram_values: List[int] = []
            for value in (load_info.get("vram_free_mb"), bench.get("vram_min_mb")):
                if value is not None:
                    vram_values.append(int(value))
            row["vram_free_mb"] = min(vram_values) if vram_values else None
            row["score"] = target_score(
                row["gen_tps"], row["prefill_tps"], (self._weight_gen, self._weight_prefill)
            )
            if not self.hw.gpu_usable:
                row["safe"] = True
                row["status"] = "通过（CPU）"
            elif row["vram_free_mb"] is None:
                row["safe"] = True
                row["status"] = "通过（显存未验证）"
            else:
                row["safe"] = row["vram_free_mb"] >= self.settings.safety_mb
                row["status"] = (
                    "通过"
                    if row["safe"]
                    else f"余量不足(<{self.settings.safety_mb}MiB)"
                )
            margin = (
                f"{row['vram_free_mb']} MiB"
                if row["vram_free_mb"] is not None
                else "未知"
            )
            self._emit(
                f"    生成 {row['gen_tps']:.2f} t/s | 预填充 {row['prefill_tps']:.1f} t/s | "
                f"显存余量 {margin} | 得分 {row['score']:.2f} | {row['status']}"
            )
        except TuneCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if self._stop_event.is_set():
                # 取消操作通常会杀死当前服务器进程，由此产生的连接/退出错误
                # 不应记为候选配置失败。
                raise TuneCancelled() from exc
            row["ok"] = False
            row["safe"] = False
            tail = session.tail_text()
            row["error"] = str(exc)
            row["status"] = "失败"
            self._emit(f"    失败：{exc}")
            if tail:
                self._emit("    llama-server 日志末尾：")
                for line in tail.splitlines()[-10:]:
                    self._emit("      " + line)
        finally:
            with self._lock:
                if self._session is session:
                    self._session = None
            session.stop()
            self._wait_gpu_release(free_before)

        self.results.append(row)
        self._results_by_key[key] = row
        try:
            self._on_result(row)
        except Exception:
            pass
        return row

    # ---- 选优与深入调优 -------------------------------------------------

    def _safe_best(self, rows: Iterable[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        safe = [r for r in rows if r.get("ok") and r.get("safe")]
        if not safe:
            return None
        return max(safe, key=lambda r: float(r.get("score") or 0.0))

    def _refine_load_mode(self, best: Dict[str, Any]) -> Dict[str, Any]:
        if not self.settings.deep:
            return best
        cfg: ServerConfig = best["config"]
        target_mode = "mmap" if cfg.load_mode == "none" else "none"
        if target_mode == "none" and load_mode_for(self.model, cfg, self.hw) != "none":
            self._emit("  [load] 可用内存不足，跳过 --load-mode none 对比")
            return best
        alt = ServerConfig(**{**cfg.__dict__, "load_mode": target_mode})
        if alt.signature() == cfg.signature():
            return best
        self._emit_status("对比加载方式...")
        alt_row = self.test_candidate(alt, "load")
        current_row = self._results_by_key.get(cfg.signature(), best)
        chosen = self._safe_best([current_row, alt_row])
        if chosen is None:
            return best
        return chosen

    def _thread_threads(self) -> List[int]:
        p = max(1, self.hw.physical_cores)
        l = max(p, self.hw.logical_cores)
        candidates = {p, l}
        for value in (p - 2, p + 2):
            if 1 <= value <= l:
                candidates.add(value)
        # 物理核心数优先，其次逻辑核心，再尝试两侧。
        ordered = [p, l] + sorted(candidates - {p, l})
        return ordered

    def _refine_threads(self, best: Dict[str, Any]) -> Dict[str, Any]:
        if not self.settings.deep:
            return best
        current_result = best
        current_cfg: ServerConfig = current_result["config"]
        tb = self.hw.logical_cores
        tested: List[Dict[str, Any]] = [current_result]
        self._emit_status("测试生成线程数...")
        for threads in self._thread_threads():
            if threads == current_cfg.threads and tb == current_cfg.threads_batch:
                continue
            cfg = ServerConfig(
                **{**current_cfg.__dict__, "threads": threads, "threads_batch": tb}
            )
            tested.append(self.test_candidate(cfg, "threads"))
        chosen = self._safe_best(tested)
        if chosen is not None:
            current_result = chosen
        return current_result

    def _refine_batch_threads(self, best: Dict[str, Any]) -> Dict[str, Any]:
        if not self.settings.deep:
            return best
        current_result = best
        current_cfg: ServerConfig = current_result["config"]
        candidates = sorted({self.hw.logical_cores, current_cfg.threads})
        tested: List[Dict[str, Any]] = [current_result]
        self._emit_status("测试批处理线程数...")
        for tb in candidates:
            if tb == current_cfg.threads_batch:
                continue
            cfg = ServerConfig(**{**current_cfg.__dict__, "threads_batch": tb})
            tested.append(self.test_candidate(cfg, "threads_batch"))
        chosen = self._safe_best(tested)
        if chosen is not None:
            current_result = chosen
        return current_result

    def _build_safety_candidates(self, kv_type: str) -> List[ServerConfig]:
        """最后一道保险：把专家全部放内存（或整模型 CPU），只保留 GPU 加速注意力。"""
        s = self.settings
        cfg = ServerConfig(
            ctx=s.ctx,
            # MoE 保留注意力/输出在 GPU，专家全放 CPU；dense 模型退回纯 CPU。
            ngl=99 if (self.hw.gpu_usable and self.model.is_moe) else 0,
            n_cpu_moe=None,
            cpu_moe=bool(self.hw.gpu_usable and self.model.is_moe),
            kv_k=kv_type,
            kv_v=kv_type,
            flash_attn=True,
            batch=s.batch,
            ubatch=512,
            threads=self.hw.physical_cores,
            threads_batch=self.hw.logical_cores,
            load_mode="mmap",
            fit_off=True,
            parallel=s.parallel,
            rpc=s.rpc,
        )
        cfg.load_mode = load_mode_for(self.model, cfg, self.hw)
        return [cfg]

    # ---- 主流程 ---------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        s = self.settings
        errors = validate_tune_settings(s, self.model)
        if errors:
            raise ValueError("；".join(errors))
        # 可用内存可能已经变化（检测发生在几秒之前）。
        _, ram_avail_now = get_ram_bytes()
        if ram_avail_now:
            self.hw.ram_available_bytes = ram_avail_now

        self._emit("=" * 72)
        self._emit(f"{APP_NAME} v{APP_VERSION}")
        self._emit(f"模型: {self.model.summary()}")
        self._emit(f"资源: {self.hw.summary()}")
        if s.rpc:
            self._emit(f"RPC 节点: {s.rpc}（{len(parse_endpoints(s.rpc))} 个）")
        if self.hw.llama_version:
            self._emit(f"llama.cpp: {self.hw.llama_version}")
        self._emit(
            f"目标: {TARGET_LABELS.get(s.target, s.target)} | 上下文: {s.ctx} | "
            f"KV: {s.kv_type} | 显存安全余量: {s.safety_mb} MiB | "
            f"基准预填充: {s.prefill_tokens} tokens | 生成: {s.gen_tokens} tokens | "
            f"重复: {s.repeats}"
        )
        if not s.deep:
            self._emit("深度调优已关闭：只比较 GPU 专家分配，不测试批大小、线程和加载方式。")
        self._emit(
            "说明: 显存按完整上下文预分配；速度测试使用短提示，实际填满长上下文后"
            "逐 token 生成速度会明显低于此处的生成基准。"
        )
        for warning in self.model.warnings:
            self._emit("提示: " + warning)
        for warning in self.hw.warnings:
            self._emit("提示: " + warning)
        for warning in tune_warnings(s, self.model):
            self._emit("提示: " + warning)
        if self.hw.gpu_usable:
            filled = self.model.kv_bytes_per_token(s.kv_type, s.kv_type)
            self._emit(
                f"KV 缓存: {s.kv_type}/{s.kv_type} ≈ {filled / 1024:.2f} KiB/token，"
                f"{s.ctx} tokens ≈ {fmt_gib(filled * s.ctx)}"
            )
        self._emit("-" * 72)

        best: Optional[Dict[str, Any]] = None
        chosen_kv = s.kv_type
        for kv_type in kv_fallback_chain(s.kv_type):
            self._check_cancel()
            if not self._kv_might_fit(kv_type):
                continue
            self._emit_status(f"生成候选配置（KV {kv_type}）...")
            candidates = self._build_base_candidates(kv_type)
            if not candidates:
                self._emit(f"KV {kv_type}: 没有生成出可行的候选配置")
                continue
            self._emit(f"KV {kv_type}: {len(candidates)} 个基础候选")
            for cfg in candidates:
                self.test_candidate(cfg, "base")
            base_rows = [
                r
                for r in self.results
                if r.get("phase") == "base"
                and r.get("config")
                and r["config"].kv_k == kv_type
            ]
            base_best = self._safe_best(base_rows)
            if base_best is not None:
                best = base_best
                chosen_kv = kv_type
                break
            # 估算可能偏乐观；再用最保守的“专家全在内存”配置试一次。
            if self.hw.gpu_usable:
                self._emit(
                    f"KV {kv_type}: 上面的候选都不安全，尝试保守配置（专家全部放内存）..."
                )
                for cfg in self._build_safety_candidates(kv_type):
                    self.test_candidate(cfg, "base")
                base_rows = [
                    r
                    for r in self.results
                    if r.get("phase") == "base"
                    and r.get("config")
                    and r["config"].kv_k == kv_type
                ]
                base_best = self._safe_best(base_rows)
                if base_best is not None:
                    best = base_best
                    chosen_kv = kv_type
                    break
            self._emit(f"KV {kv_type}: 没有安全可用的配置，尝试更低精度 KV...")

        if best is None:
            raise RuntimeError(
                "没有找到满足显存安全余量的配置。请降低上下文长度、"
                "降低 KV 缓存精度，或关闭占用显存的其他程序。"
            )

        if chosen_kv != s.kv_type:
            self._emit(
                f"注意: 首选 KV {s.kv_type} 不可用，自动回退到 {chosen_kv}，"
                "长上下文质量可能下降。"
            )

        self._emit("-" * 72)
        self._emit("基础最优配置确定，开始细化加载方式与线程..." if s.deep else "基础最优配置确定。")
        best = self._refine_load_mode(best)
        best = self._refine_threads(best)
        best = self._refine_batch_threads(best)
        self._check_cancel()

        cfg: ServerConfig = best["config"]
        self.best = best
        self._emit("=" * 72)
        self._emit("推荐配置")
        self._emit(f"  {cfg.label(self.model)}")
        self._emit(
            f"  生成 {best['gen_tps']:.2f} t/s | 预填充 {best['prefill_tps']:.1f} t/s | "
            f"显存余量 {best['vram_free_mb'] if best['vram_free_mb'] is not None else '未知'} MiB"
        )
        self._emit(f"  基准提示实际 token 数: {best.get('prompt_n', 0)}")
        self._status("调优完成")
        return best


# ---------------------------------------------------------------------------
# 配置输出与 INI 写入
# ---------------------------------------------------------------------------


def ini_pairs(cfg: ServerConfig, model: ModelInfo) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = [
        ("c", str(cfg.ctx)),
        ("n-gpu-layers", str(cfg.ngl)),
    ]
    if model.is_moe and cfg.ngl > 0:
        if cfg.cpu_moe or (
            cfg.n_cpu_moe is not None and cfg.n_cpu_moe >= model.n_layer
        ):
            pairs.append(("cpu-moe", "true"))
        elif cfg.n_cpu_moe is not None:
            pairs.append(("n-cpu-moe", str(cfg.n_cpu_moe)))
    pairs.extend(
        [
            ("flash-attn", "on" if cfg.flash_attn else "off"),
            ("cache-type-k", cfg.kv_k),
            ("cache-type-v", cfg.kv_v),
            ("batch-size", str(cfg.batch)),
            ("ubatch-size", str(cfg.ubatch)),
            ("threads", str(cfg.threads)),
            ("threads-batch", str(cfg.threads_batch)),
            ("load-mode", cfg.load_mode),
        ]
    )
    if cfg.fit_off:
        pairs.append(("fit", "off"))
    if cfg.no_kv_offload:
        pairs.append(("no-kv-offload", "true"))
    pairs.append(("parallel", str(cfg.parallel)))
    if cfg.rpc:
        pairs.append(("rpc", cfg.rpc))
    return pairs


def build_ini_section(section: str, cfg: ServerConfig, model: ModelInfo) -> str:
    lines = [f"[{section}]"]
    for key, value in ini_pairs(cfg, model):
        lines.append(f"{key} = {value}")
    return "\n".join(lines)


def build_command(server_path: str, model_path: str, cfg: ServerConfig) -> str:
    args = [server_path, "-m", model_path] + cfg.to_cli_args() + ["--jinja", "--no-webui"]
    return command_line(args)


def update_ini_section(path: str, section: str, content: str) -> None:
    """替换/追加一个 [section]，保留文件内其他模型配置。"""
    p = Path(path)
    newline = "\n"
    bom = False
    lines: List[str] = []
    if p.exists():
        raw = p.read_bytes()
        bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig", errors="replace")
        if "\r\n" in text:
            newline = "\r\n"
        lines = text.splitlines()

    new_lines = content.splitlines()
    header = f"[{section}]"
    start = -1
    for i, line in enumerate(lines):
        if line.strip().lower() == header.lower():
            start = i
            break

    if start >= 0:
        end = len(lines)
        for j in range(start + 1, len(lines)):
            if re.match(r"^\s*\[.*\]\s*$", lines[j]):
                end = j
                break
        lines[start:end] = new_lines
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend(new_lines)

    text = newline.join(lines) + newline
    data = text.encode("utf-8")
    if bom:
        data = b"\xef\xbb\xbf" + data
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def load_ini_section(path: str, section: str = "") -> Dict[str, str]:
    """读取 INI 中指定分组的键值；section 为空时自动选第一个含 c 的分组。"""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    sections: Dict[str, Dict[str, str]] = {}
    current: Optional[str] = None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", ";")):
            continue
        if s.startswith("[") and s.endswith("]"):
            current = s[1:-1].strip().lower()
            sections.setdefault(current, {})
            continue
        if current is not None and "=" in s:
            key, value = s.split("=", 1)
            sections[current][key.strip().lower()] = value.strip()
    if section:
        data = sections.get(section.strip().lower())
        if data is None:
            raise ValueError(f"INI 文件中找不到分组 [{section}]")
        return data
    for name, data in sections.items():
        if "c" in data:
            return data
    raise ValueError("INI 文件中没有可用的模型配置分组")


def config_from_ini(
    path: str,
    section: str = "",
    model_path: str = "",
    server_path: str = "",
) -> Tuple[ServerConfig, str, str]:
    """从模型预设 INI 还原 ServerConfig；返回 (cfg, model_path, server_path)。"""
    data = load_ini_section(path, section)

    def get_int(key: str, default: int) -> int:
        try:
            return int(str(data.get(key, default)).strip())
        except ValueError:
            return default

    def get_bool(key: str, default: bool) -> bool:
        value = str(data.get(key, "")).strip().lower()
        if value in ("1", "true", "on", "yes"):
            return True
        if value in ("0", "false", "off", "no"):
            return False
        return default

    cpu_moe = get_bool("cpu-moe", False)
    n_cpu_moe: Optional[int] = None
    if "n-cpu-moe" in data:
        try:
            n_cpu_moe = int(data["n-cpu-moe"])
        except ValueError:
            n_cpu_moe = None

    cfg = ServerConfig(
        ctx=get_int("c", 262144),
        ngl=get_int("n-gpu-layers", 99),
        n_cpu_moe=n_cpu_moe,
        cpu_moe=cpu_moe,
        kv_k=str(data.get("cache-type-k", "q8_0")).strip(),
        kv_v=str(data.get("cache-type-v", "q8_0")).strip(),
        flash_attn=get_bool("flash-attn", True),
        batch=get_int("batch-size", 2048),
        ubatch=get_int("ubatch-size", 512),
        threads=get_int("threads", 8),
        threads_batch=get_int("threads-batch", 8),
        load_mode=str(data.get("load-mode", "mmap")).strip(),
        fit_off=get_bool("fit", True),
        parallel=get_int("parallel", 1),
        no_kv_offload=get_bool("no-kv-offload", False),
        rpc=str(data.get("rpc", "")).strip(),
    )
    return cfg, str(data.get("model", model_path) or model_path), str(
        data.get("server", server_path) or server_path
    )


# ---------------------------------------------------------------------------
# 头less CLI
# ---------------------------------------------------------------------------


def _split_csv(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return [part.strip() for part in re.split(r"[,;\s]+", text) if part.strip()]


def _print_rpc_nodes(nodes: Sequence[RpcNode]) -> None:
    if not nodes:
        print("未发现 RPC 节点。请确认远端已运行 ggml-rpc-server / rpc-server -H 0.0.0.0 -p 50052，")
        print("并放通防火墙端口；也可使用 --rpc-hosts 或 rpc_nodes.txt 指定节点。")
        return
    print(f"发现 {len(nodes)} 个 RPC 节点：")
    for node in nodes:
        print(
            f"  {node.endpoint:<28} 协议 v{node.version or '?':<10}"
            f" cache={'on' if node.cache else 'off':<4}"
            f" {node.latency_ms:>6.1f} ms  来源 {node.source}"
        )
    print("聚合参数: --rpc " + format_rpc_endpoints(nodes))


def _cli_discover_options(args: argparse.Namespace) -> Dict[str, Any]:
    subnets: Optional[List[str]]
    if args.no_scan_subnet:
        subnets = []
    elif args.rpc_subnet:
        subnets = _split_csv(args.rpc_subnet)
    else:
        subnets = None
    ports: List[int] = []
    for part in _split_csv(args.rpc_port):
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"--rpc-port 包含无效端口: {part}") from exc
        if not 1 <= value <= 65535:
            raise ValueError(f"--rpc-port 端口超出范围: {part}")
        ports.append(value)
    ports = ports or [DEFAULT_RPC_PORT]
    return {
        "subnets": subnets,
        "ports": ports,
        "hosts": _split_csv(args.rpc_hosts),
        "nodes_file": args.rpc_file,
        "timeout": args.rpc_timeout,
    }


def _print_timings(result: Dict[str, Any]) -> None:
    timings = result.get("timings") or {}
    gen = timings.get("predicted_per_second")
    prompt = timings.get("prompt_per_second")
    n_predict = timings.get("predicted_n")
    bits: List[str] = []
    if gen:
        bits.append(f"生成 {float(gen):.2f} t/s")
    if prompt:
        bits.append(f"预填充 {float(prompt):.1f} t/s")
    if n_predict:
        bits.append(f"{int(n_predict)} tokens")
    if result.get("elapsed"):
        bits.append(f"耗时 {float(result['elapsed']):.2f}s")
    if bits:
        print("[" + " | ".join(bits) + "]", flush=True)


def run_interactive_inference(
    cfg: ServerConfig,
    server_path: str,
    model_path: str,
    args: argparse.Namespace,
) -> int:
    """启动常驻 llama-server 并进行单次或交互式推理。"""
    port = int(args.port) if int(args.port) > 0 else find_free_port(args.host)
    infer_cfg = InferenceConfig(
        server_path=server_path,
        model_path=model_path,
        cfg_args=ServerConfig(**{**cfg.__dict__, "rpc": ""}).to_cli_args(),
        rpc_endpoints=cfg.rpc,
        host=args.host,
        port=port,
        webui=not args.no_webui,
        startup_timeout=args.startup_timeout,
        request_timeout=args.request_timeout,
    )
    session = InferenceSession(infer_cfg)
    try:
        try:
            info = session.start()
        except Exception as exc:  # noqa: BLE001
            print(f"启动推理服务失败: {exc}", file=sys.stderr)
            return 1
        print(f"API 地址: {info['url']}")
        if cfg.rpc:
            print(f"聚合 RPC 节点: {cfg.rpc}")
        client = session.new_client()
        sampling = {
            "temperature": args.temp,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        }
        if args.prompt is not None:
            print()
            if args.chat:
                messages = [{"role": "user", "content": args.prompt}]
                result = client.chat(messages, **sampling, stream=True, on_token=lambda t: print(t, end="", flush=True))
            else:
                result = client.complete(args.prompt, **sampling, stream=True, on_token=lambda t: print(t, end="", flush=True))
            print()
            _print_timings(result)
            return 0

        print("交互式推理：直接输入内容并回车；/exit 退出，/clear 清空上下文，")
        print("  /complete 切换补全模式，/chat 切换对话模式，/help 显示帮助。")
        messages: List[Dict[str, str]] = []
        complete_mode = False
        while True:
            try:
                line = input("You> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            text = line.strip()
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/clear":
                messages.clear()
                print("上下文已清空。")
                continue
            if text == "/complete":
                complete_mode = True
                print("已切换到文本补全模式。")
                continue
            if text == "/chat":
                complete_mode = False
                print("已切换到对话模式。")
                continue
            if text == "/help":
                print("/exit 退出 | /clear 清空上下文 | /chat 对话模式 | /complete 补全模式")
                continue
            print("Assistant> ", end="", flush=True)
            try:
                if complete_mode:
                    result = client.complete(text, **sampling, stream=True, on_token=lambda t: print(t, end="", flush=True))
                else:
                    messages.append({"role": "user", "content": text})
                    buf: List[str] = []
                    result = client.chat(
                        messages,
                        **sampling,
                        stream=True,
                        on_token=lambda t, b=buf: (b.append(t), print(t, end="", flush=True)),
                    )
                    messages.append({"role": "assistant", "content": "".join(buf)})
                print()
                _print_timings(result)
            except InferCancelled:
                print("\n已停止生成。")
            except Exception as exc:  # noqa: BLE001
                print(f"\n推理失败: {exc}")
    finally:
        session.stop()
    return 0


def run_cli(args: argparse.Namespace) -> int:
    if args.discover_rpc:
        try:
            nodes = discover_rpc_nodes(**_cli_discover_options(args))
        except Exception as exc:  # noqa: BLE001
            print(f"RPC 节点发现失败: {exc}", file=sys.stderr)
            return 2
        _print_rpc_nodes(nodes)
        return 0

    rpc_endpoints = str(args.rpc or "").strip()
    if args.auto_rpc and not rpc_endpoints:
        try:
            nodes = discover_rpc_nodes(**_cli_discover_options(args))
        except Exception as exc:  # noqa: BLE001
            print(f"RPC 节点发现失败: {exc}", file=sys.stderr)
            return 2
        _print_rpc_nodes(nodes)
        rpc_endpoints = format_rpc_endpoints(nodes)

    model_path = args.model or ""
    server_path = args.server or ""
    settings: Optional[TuneSettings] = None
    cfg: Optional[ServerConfig] = None
    model: Optional[ModelInfo] = None

    if args.load_ini:
        try:
            cfg, ini_model, ini_server = config_from_ini(
                args.load_ini, args.section or "", model_path, server_path
            )
        except Exception as exc:  # noqa: BLE001
            print(f"读取预设 INI 失败: {exc}", file=sys.stderr)
            return 2
        model_path = model_path or ini_model
        server_path = server_path or ini_server
        if not model_path or not server_path:
            print("需要 --model 和 --server（或写入 INI 的 model/server 字段）", file=sys.stderr)
            return 2
        if cfg.rpc and not rpc_endpoints:
            rpc_endpoints = cfg.rpc
        cfg = ServerConfig(**{**cfg.__dict__, "rpc": rpc_endpoints})
        try:
            model = parse_gguf(model_path)
        except Exception as exc:  # noqa: BLE001
            print(f"读取模型失败: {exc}", file=sys.stderr)
            return 2
        hw = detect_hardware(server_path)
        settings = TuneSettings(
            server_path=str(Path(server_path).resolve()),
            model_path=str(Path(model_path).resolve()),
            ctx=cfg.ctx,
            kv_type=cfg.kv_k,
            section=args.section or "",
            rpc=cfg.rpc,
        )
    else:
        if not model_path or not server_path:
            print("CLI 模式需要同时提供 --model 和 --server（或用 --load-ini 加载预设）", file=sys.stderr)
            return 2
        try:
            model = parse_gguf(model_path)
        except Exception as exc:  # noqa: BLE001
            print(f"读取模型失败: {exc}", file=sys.stderr)
            return 2
        hw = detect_hardware(server_path)
        settings = TuneSettings(
            server_path=str(Path(server_path).resolve()),
            model_path=str(Path(model_path).resolve()),
            ctx=args.ctx,
            kv_type=args.kv,
            target=args.target,
            safety_mb=args.safety_mb,
            prefill_tokens=args.prefill_tokens,
            gen_tokens=args.gen_tokens,
            repeats=args.repeats,
            deep=not args.quick,
            startup_timeout=args.startup_timeout,
            request_timeout=args.request_timeout,
            batch=args.batch,
            section=args.section or "",
            rpc=rpc_endpoints,
        )

        def log(msg: str) -> None:
            print(msg, flush=True)

        tuner = AutoTuner(settings, model, hw, log=log, status=lambda _msg: None)
        try:
            best = tuner.run()
        except TuneCancelled:
            log("已取消。")
            return 130
        except Exception as exc:  # noqa: BLE001
            print(f"调优失败: {exc}", file=sys.stderr)
            return 1
        cfg = ServerConfig(**{**best["config"].__dict__, "rpc": rpc_endpoints})

    assert cfg is not None and model is not None and settings is not None
    section = ui_or_default_section(settings, model)
    if not args.infer:
        print()
        print("----- 直接启动命令 -----")
        print(build_command(settings.server_path, settings.model_path, cfg))
        print()
        print("----- 预设 INI 片段 -----")
        print(build_ini_section(section, cfg, model))
        if args.write_ini:
            try:
                update_ini_section(
                    args.write_ini,
                    section,
                    build_ini_section(section, cfg, model),
                )
                print()
                print(f"已写入 {args.write_ini} 的 [{section}]，其他分组保持不变。")
            except Exception as exc:  # noqa: BLE001
                print(f"写入 INI 失败: {exc}", file=sys.stderr)
                return 1
        return 0

    if args.write_ini:
        try:
            update_ini_section(args.write_ini, section, build_ini_section(section, cfg, model))
            print(f"已写入 {args.write_ini} 的 [{section}]")
        except Exception as exc:  # noqa: BLE001
            print(f"写入 INI 失败: {exc}", file=sys.stderr)
            return 1
    return run_interactive_inference(cfg, settings.server_path, settings.model_path, args)


# ---------------------------------------------------------------------------
# 桌面界面
# ---------------------------------------------------------------------------


class TunerApp:
    def __init__(self, root: "tk.Tk"):
        self.root = root
        self.root.title(f"{APP_NAME} v{APP_VERSION}")
        self._build_style()

        self._queue: "queue.Queue[Tuple[Any, ...]]" = queue.Queue()
        self._closing = False
        self._running = False
        self._detecting = False
        self._stopping = False
        self._detect_seq = 0
        self._detect_thread: Optional[threading.Thread] = None
        self._tune_thread: Optional[threading.Thread] = None
        self._tuner: Optional[AutoTuner] = None
        self.model_info: Optional[ModelInfo] = None
        self.hardware: Optional[HardwareInfo] = None
        self._detected_paths: Optional[Tuple[str, str]] = None
        self._best: Optional[Dict[str, Any]] = None
        self._cfg: Optional[ServerConfig] = None
        self._cmd_text = ""
        self._ini_text = ""
        self._last_ini_dir = ""
        self._path_widgets: List[Tuple[Any, str]] = []

        # RPC 与推理状态
        self._rpc_nodes: List[RpcNode] = []
        self._rpc_discovering = False
        self._rpc_discover_thread: Optional[threading.Thread] = None
        self._rpc_server_session: Optional[RpcServerSession] = None
        self._rpc_server_starting = False
        self._rpc_start_seq = 0
        self._infer_session: Optional[InferenceSession] = None
        self._infer_starting = False
        self._infer_cancel_requested = False
        self._infer_generating = False
        self._infer_use_rpc = False
        self._infer_rpc_endpoints = ""
        self._infer_rpc_ids = ""
        self._infer_auto = False
        self._aggregate_auto_resume = False
        self._aggregate_pending = False
        self._aggregate_restart_job: Optional[str] = None
        self._infer_thread: Optional[threading.Thread] = None
        self._gen_stop_event = threading.Event()
        self._chat_messages: List[Dict[str, str]] = []
        self._aggregate_cmd = ""
        self._local_cmd_text = ""
        self._loaded_ini_path = ""
        self._rpc_health_checking = False
        self._rpc_monitor_stop = threading.Event()
        self._rpc_monitor_wake = threading.Event()
        self._rpc_monitor_thread = threading.Thread(
            target=self._rpc_monitor_loop, name="rpc-health", daemon=True
        )
        self._rpc_node_ids: Dict[str, str] = {}
        self._aggregate_ids: Set[str] = set()
        self._load_rpc_node_config()

        # 变量
        self.model_var = tk.StringVar(value="")
        self.server_var = tk.StringVar(value="")
        self.ctx_var = tk.StringVar(value="262144")
        self.kv_var = tk.StringVar(value="q8_0")
        self.target_var = tk.StringVar(value=TARGET_LABELS["balanced"])
        self.safety_var = tk.StringVar(value="384")
        self.prefill_var = tk.StringVar(value="2048")
        self.gen_var = tk.StringVar(value="96")
        self.repeats_var = tk.StringVar(value="2")
        self.startup_timeout_var = tk.StringVar(value="180")
        self.request_timeout_var = tk.StringVar(value="600")
        self.deep_var = tk.BooleanVar(value=True)
        self.section_var = tk.StringVar(value="")
        self.model_info_var = tk.StringVar(value="尚未检测模型")
        self.hw_info_var = tk.StringVar(value="选择 GGUF 模型后点击“检测模型与硬件”")
        self.status_var = tk.StringVar(value="就绪")

        self.rpc_server_var = tk.StringVar(value="")
        self.rpc_bind_var = tk.StringVar(value="0.0.0.0")
        self.rpc_listen_port_var = tk.StringVar(value=str(DEFAULT_RPC_PORT))
        self.rpc_cache_var = tk.BooleanVar(value=True)
        self.rpc_threads_var = tk.StringVar(value="")
        self.rpc_extra_var = tk.StringVar(value="")
        self.rpc_server_status_var = tk.StringVar(value="本机 RPC 服务未运行")

        self.rpc_subnet_var = tk.StringVar(value="")
        self.rpc_port_var = tk.StringVar(value=str(DEFAULT_RPC_PORT))
        self.rpc_hosts_var = tk.StringVar(value="")
        self.rpc_no_scan_var = tk.BooleanVar(value=False)
        self.rpc_summary_var = tk.StringVar(value="未发现 RPC 节点")
        self.aggregate_ids_var = tk.StringVar(
            value=", ".join(sorted(self._aggregate_ids))
        )
        self.infer_rpc_link_var = tk.StringVar(value="聚合推理节点 ID：未配置")
        self.infer_status_var = tk.StringVar(value="推理服务未启动")
        self.infer_port_var = tk.StringVar(value="8080")
        self.temp_var = tk.StringVar(value="0.7")
        self.top_p_var = tk.StringVar(value="0.9")
        self.max_tokens_var = tk.StringVar(value="512")
        self.stream_var = tk.BooleanVar(value=True)
        self.chat_mode_var = tk.BooleanVar(value=True)
        self.webui_var = tk.BooleanVar(value=True)

        base_dir = app_base_dir()
        default_server = base_dir / "llama-server.exe"
        if default_server.is_file():
            self.server_var.set(str(default_server))
        elif Path("D:/AI/llama/llama-server.exe").is_file():
            self.server_var.set("D:/AI/llama/llama-server.exe")
        for candidate in (base_dir / "ggml-rpc-server.exe", base_dir / "rpc-server.exe",
                          Path("D:/AI/llama/ggml-rpc-server.exe"), Path("D:/AI/llama/rpc-server.exe")):
            if candidate.is_file():
                self.rpc_server_var.set(str(candidate))
                break

        self._build_ui()
        self._bind_path_traces()
        self._update_rpc_cmd()
        self._update_widget_states()
        self.rpc_summary_var.set(self._rpc_summary_text())
        self._append_log(
            "已就绪。选择 GGUF 模型后点击“检测模型与硬件”；检测完成后才能开始自动调优。"
        )
        self._append_rpc_log(
            "可在“RPC 服务与节点发现”启动本机 ggml-rpc-server，并发现/勾选局域网节点。"
            "节点 ID 与聚合 ID 列表保存在 rpc_node_config.json。"
        )
        self._append_log(
            "调优会在本机临时启动测试服务器并实际推理，期间请勿运行其他占用显卡/CPU 的程序。"
        )
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_queue)
        self._rpc_monitor_thread.start()

    # ---- 样式与界面构建 -------------------------------------------------

    def _build_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            for theme in ("vista", "clam"):
                if theme in style.theme_names():
                    style.theme_use(theme)
                    break
        except Exception:
            pass
        try:
            style.configure("Title.TLabel", font=("Microsoft YaHei UI", 16, "bold"))
            style.configure("Subtitle.TLabel", font=("Microsoft YaHei UI", 9))
            style.configure("Info.TLabel", font=("Microsoft YaHei UI", 9))
        except Exception:
            pass
        try:
            style.configure("Treeview", rowheight=23)
        except Exception:
            pass

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # 顶部标题
        title_frame = ttk.Frame(outer)
        title_frame.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            title_frame, text=f"{APP_NAME} v{APP_VERSION}", style="Title.TLabel"
        ).pack(anchor=tk.W)
        ttk.Label(
            title_frame,
            text="自动调优 llama-server 参数；自动发现并聚合 RPC 节点，直接启动模型推理。",
            style="Subtitle.TLabel",
        ).pack(anchor=tk.W, pady=(2, 0))

        # 路径与检测
        paths_lf = ttk.LabelFrame(outer, text="1. 模型与运行环境", padding=(10, 6))
        paths_lf.pack(fill=tk.X, pady=(0, 6))
        paths_lf.columnconfigure(1, weight=1)
        self._paths_lf = paths_lf

        ttk.Label(paths_lf, text="模型 GGUF").grid(row=0, column=0, sticky=tk.W, padx=(0, 8), pady=3)
        self.model_entry = ttk.Entry(paths_lf, textvariable=self.model_var)
        self.model_entry.grid(row=0, column=1, sticky=tk.EW, pady=3)
        self.model_browse_btn = ttk.Button(paths_lf, text="浏览…", command=self._browse_model)
        self.model_browse_btn.grid(row=0, column=2, padx=(6, 0), pady=3)

        ttk.Label(paths_lf, text="llama-server.exe").grid(
            row=1, column=0, sticky=tk.W, padx=(0, 8), pady=3
        )
        self.server_entry = ttk.Entry(paths_lf, textvariable=self.server_var)
        self.server_entry.grid(row=1, column=1, sticky=tk.EW, pady=3)
        self.server_browse_btn = ttk.Button(paths_lf, text="浏览…", command=self._browse_server)
        self.server_browse_btn.grid(row=1, column=2, padx=(6, 0), pady=3)

        self.model_info_label = ttk.Label(
            paths_lf,
            textvariable=self.model_info_var,
            style="Info.TLabel",
            justify=tk.LEFT,
            anchor=tk.W,
            wraplength=1080,
        )
        self.model_info_label.grid(row=2, column=0, columnspan=3, sticky=tk.W, pady=(6, 0))
        self.hw_info_label = ttk.Label(
            paths_lf,
            textvariable=self.hw_info_var,
            style="Info.TLabel",
            justify=tk.LEFT,
            anchor=tk.W,
            wraplength=1080,
        )
        self.hw_info_label.grid(row=3, column=0, columnspan=3, sticky=tk.W, pady=(2, 0))

        self.detect_btn = ttk.Button(
            paths_lf, text="检测模型与硬件", command=self._start_detect
        )
        self.detect_btn.grid(row=4, column=0, sticky=tk.W, pady=(6, 0))
        ttk.Label(
            paths_lf,
            text="选择模型后通常会自动检测；手工修改路径后请再次点击此按钮。",
            style="Subtitle.TLabel",
        ).grid(row=4, column=1, columnspan=2, sticky=tk.W, padx=(10, 0), pady=(6, 0))
        paths_lf.bind("<Configure>", self._resize_wrap)

        # 三界面：自动调优 / RPC 服务与节点发现 / 模型推理
        main_nb = ttk.Notebook(outer)
        main_nb.pack(fill=tk.BOTH, expand=True, pady=(2, 0))
        self.main_nb = main_nb
        tune_tab = ttk.Frame(main_nb, padding=(6, 6))
        rpc_tab = ttk.Frame(main_nb, padding=(6, 6))
        infer_tab = ttk.Frame(main_nb, padding=(6, 6))
        self.tune_tab = tune_tab
        self.rpc_tab = rpc_tab
        self.infer_tab = infer_tab
        main_nb.add(tune_tab, text="自动调优")
        main_nb.add(rpc_tab, text="RPC 服务与节点发现")
        main_nb.add(infer_tab, text="模型推理")
        outer = tune_tab

        # 选项
        options = ttk.Frame(outer)
        options.pack(fill=tk.X, pady=(0, 6))
        options.columnconfigure(0, weight=1)
        options.columnconfigure(1, weight=1)

        left_lf = ttk.LabelFrame(options, text="2. 上下文、精度和目标", padding=(8, 5))
        left_lf.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 4))
        right_lf = ttk.LabelFrame(options, text="基准测试设置", padding=(8, 5))
        right_lf.grid(row=0, column=1, sticky=tk.NSEW, padx=(4, 0))

        ttk.Label(left_lf, text="上下文长度").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.ctx_combo = ttk.Combobox(
            left_lf,
            textvariable=self.ctx_var,
            values=["8192", "16384", "32768", "65536", "131072", "262144", "524288"],
            width=11,
        )
        self.ctx_combo.grid(row=0, column=1, sticky=tk.W, padx=(4, 14), pady=2)
        ttk.Label(left_lf, text="KV 缓存").grid(row=0, column=2, sticky=tk.W, pady=2)
        self.kv_combo = ttk.Combobox(
            left_lf,
            textvariable=self.kv_var,
            values=KV_CHOICES,
            state="readonly",
            width=7,
        )
        self.kv_combo.grid(row=0, column=3, sticky=tk.W, padx=(4, 14), pady=2)
        ttk.Label(left_lf, text="调优目标").grid(row=0, column=4, sticky=tk.W, pady=2)
        self.target_combo = ttk.Combobox(
            left_lf,
            textvariable=self.target_var,
            values=list(TARGET_LABELS.values()),
            state="readonly",
            width=17,
        )
        self.target_combo.grid(row=0, column=5, sticky=tk.W, padx=(4, 0), pady=2)

        ttk.Label(left_lf, text="显存安全余量(MiB)").grid(
            row=1, column=0, sticky=tk.W, pady=2
        )
        self.safety_entry = ttk.Entry(left_lf, textvariable=self.safety_var, width=9)
        self.safety_entry.grid(row=1, column=1, sticky=tk.W, padx=(4, 14), pady=2)
        self.deep_check = ttk.Checkbutton(
            left_lf,
            text="深度调优（对比加载方式和线程组合）",
            variable=self.deep_var,
        )
        self.deep_check.grid(row=1, column=2, columnspan=4, sticky=tk.W, pady=2)

        ttk.Label(right_lf, text="预填充 token").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.prefill_entry = ttk.Entry(right_lf, textvariable=self.prefill_var, width=9)
        self.prefill_entry.grid(row=0, column=1, sticky=tk.W, padx=(4, 12), pady=2)
        ttk.Label(right_lf, text="生成 token").grid(row=0, column=2, sticky=tk.W, pady=2)
        self.gen_entry = ttk.Entry(right_lf, textvariable=self.gen_var, width=9)
        self.gen_entry.grid(row=0, column=3, sticky=tk.W, padx=(4, 12), pady=2)
        ttk.Label(right_lf, text="重复次数").grid(row=0, column=4, sticky=tk.W, pady=2)
        self.repeats_entry = ttk.Entry(right_lf, textvariable=self.repeats_var, width=7)
        self.repeats_entry.grid(row=0, column=5, sticky=tk.W, padx=(4, 0), pady=2)

        ttk.Label(right_lf, text="启动超时(s)").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.startup_entry = ttk.Entry(
            right_lf, textvariable=self.startup_timeout_var, width=9
        )
        self.startup_entry.grid(row=1, column=1, sticky=tk.W, padx=(4, 12), pady=2)
        ttk.Label(right_lf, text="请求超时(s)").grid(row=1, column=2, sticky=tk.W, pady=2)
        self.request_entry = ttk.Entry(
            right_lf, textvariable=self.request_timeout_var, width=9
        )
        self.request_entry.grid(row=1, column=3, sticky=tk.W, padx=(4, 12), pady=2)

        # 操作区
        action = ttk.Frame(outer)
        action.pack(fill=tk.X, pady=(0, 6))
        action.columnconfigure(3, weight=1)
        self.start_btn = ttk.Button(action, text="开始自动调优", command=self._start_tuning)
        self.start_btn.grid(row=0, column=0, sticky=tk.W)
        self.stop_btn = ttk.Button(action, text="停止", command=self._stop_tuning)
        self.stop_btn.grid(row=0, column=1, sticky=tk.W, padx=(6, 0))
        self.progress = ttk.Progressbar(
            action, mode="determinate", maximum=100, value=0, length=180
        )
        self.progress.grid(row=0, column=2, sticky=tk.W, padx=(14, 10))
        ttk.Label(action, textvariable=self.status_var).grid(
            row=0, column=3, sticky=tk.W
        )

        # ---- 界面 2：RPC 服务启动与节点发现 ----
        outer = rpc_tab
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        rpc_server_lf = ttk.LabelFrame(outer, text="本机 RPC 服务启动", padding=(8, 5))
        rpc_server_lf.pack(fill=tk.X, pady=(0, 6))
        rpc_server_lf.columnconfigure(1, weight=1)

        ttk.Label(rpc_server_lf, text="RPC 服务程序").grid(
            row=0, column=0, sticky=tk.W, pady=2
        )
        self.rpc_server_entry = ttk.Entry(
            rpc_server_lf, textvariable=self.rpc_server_var
        )
        self.rpc_server_entry.grid(row=0, column=1, sticky=tk.EW, padx=(4, 6), pady=2)
        self.rpc_server_browse_btn = ttk.Button(
            rpc_server_lf, text="浏览…", command=self._browse_rpc_server, width=8
        )
        self.rpc_server_browse_btn.grid(row=0, column=2, sticky=tk.W, pady=2)
        self.rpc_start_btn = ttk.Button(
            rpc_server_lf, text="启动 RPC 服务", command=self._start_rpc_server
        )
        self.rpc_start_btn.grid(row=0, column=3, sticky=tk.W, padx=(10, 4), pady=2)
        self.rpc_stop_btn = ttk.Button(
            rpc_server_lf, text="停止 RPC 服务", command=self._stop_rpc_server
        )
        self.rpc_stop_btn.grid(row=0, column=4, sticky=tk.W, pady=2)

        ttk.Label(rpc_server_lf, text="监听地址").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.rpc_bind_entry = ttk.Entry(
            rpc_server_lf, textvariable=self.rpc_bind_var, width=14
        )
        self.rpc_bind_entry.grid(row=1, column=1, sticky=tk.W, padx=(4, 10), pady=2)
        ttk.Label(rpc_server_lf, text="端口").grid(row=1, column=2, sticky=tk.W, pady=2)
        self.rpc_listen_port_entry = ttk.Entry(
            rpc_server_lf, textvariable=self.rpc_listen_port_var, width=8
        )
        self.rpc_listen_port_entry.grid(row=1, column=3, sticky=tk.W, padx=(4, 10), pady=2)
        self.rpc_cache_check = ttk.Checkbutton(
            rpc_server_lf, text="本地权重缓存 (-c)", variable=self.rpc_cache_var
        )
        self.rpc_cache_check.grid(row=1, column=4, sticky=tk.W, pady=2)
        ttk.Label(rpc_server_lf, text="CPU 线程").grid(row=1, column=5, sticky=tk.W, padx=(10, 0), pady=2)
        self.rpc_threads_entry = ttk.Entry(
            rpc_server_lf, textvariable=self.rpc_threads_var, width=6
        )
        self.rpc_threads_entry.grid(row=1, column=6, sticky=tk.W, padx=(4, 10), pady=2)
        ttk.Label(rpc_server_lf, text="额外参数").grid(row=1, column=7, sticky=tk.W, pady=2)
        self.rpc_extra_entry = ttk.Entry(
            rpc_server_lf, textvariable=self.rpc_extra_var, width=18
        )
        self.rpc_extra_entry.grid(row=1, column=8, sticky=tk.EW, padx=(4, 0), pady=2)

        ttk.Label(
            rpc_server_lf, textvariable=self.rpc_server_status_var, style="Info.TLabel"
        ).grid(row=2, column=0, columnspan=9, sticky=tk.W, pady=(4, 0))
        self.rpc_cmd_text = tk.Text(
            rpc_server_lf,
            height=2,
            wrap=tk.CHAR,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.rpc_cmd_text.grid(row=3, column=0, columnspan=9, sticky=tk.EW, pady=(4, 0))

        rpc_lf = ttk.LabelFrame(outer, text="RPC 节点发现与聚合", padding=(8, 5))
        rpc_lf.pack(fill=tk.X, pady=(0, 6))
        rpc_lf.columnconfigure(1, weight=1)
        rpc_lf.columnconfigure(5, weight=1)
        rpc_lf.rowconfigure(1, weight=1)

        ttk.Label(rpc_lf, text="扫描子网").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.rpc_subnet_entry = ttk.Entry(rpc_lf, textvariable=self.rpc_subnet_var, width=20)
        self.rpc_subnet_entry.grid(row=0, column=1, sticky=tk.EW, padx=(4, 10), pady=2)
        ttk.Label(rpc_lf, text="端口").grid(row=0, column=2, sticky=tk.W, pady=2)
        self.rpc_port_entry = ttk.Entry(rpc_lf, textvariable=self.rpc_port_var, width=10)
        self.rpc_port_entry.grid(row=0, column=3, sticky=tk.W, padx=(4, 10), pady=2)
        ttk.Label(rpc_lf, text="手工主机").grid(row=0, column=4, sticky=tk.W, pady=2)
        self.rpc_hosts_entry = ttk.Entry(rpc_lf, textvariable=self.rpc_hosts_var)
        self.rpc_hosts_entry.grid(row=0, column=5, sticky=tk.EW, padx=(4, 8), pady=2)
        self.rpc_discover_btn = ttk.Button(
            rpc_lf, text="发现 RPC 节点", command=self._start_rpc_discover
        )
        self.rpc_discover_btn.grid(row=0, column=6, sticky=tk.E, padx=(0, 6), pady=2)
        self.rpc_add_btn = ttk.Button(rpc_lf, text="添加节点…", command=self._add_rpc_node)
        self.rpc_add_btn.grid(row=0, column=7, sticky=tk.E, pady=2)

        rpc_columns = ("on", "node_id", "endpoint", "status", "version", "cache", "latency", "source")
        self.rpc_tree = ttk.Treeview(
            rpc_lf, columns=rpc_columns, show="headings", height=4, selectmode="extended"
        )
        self.rpc_tree.tag_configure("offline", foreground="#8a8a8a")
        rpc_headings = {
            "on": ("聚合", 44, tk.CENTER),
            "node_id": ("节点 ID", 82, tk.W),
            "endpoint": ("端点 host:port", 165, tk.W),
            "status": ("状态", 50, tk.CENTER),
            "version": ("协议版本", 78, tk.CENTER),
            "cache": ("缓存", 46, tk.CENTER),
            "latency": ("延迟 ms", 66, tk.CENTER),
            "source": ("来源", 58, tk.CENTER),
        }
        for key, (label, width, anchor) in rpc_headings.items():
            self.rpc_tree.heading(key, text=label)
            self.rpc_tree.column(key, width=width, minwidth=width, anchor=anchor, stretch=(key == "endpoint"))
        self.rpc_tree.grid(row=1, column=0, columnspan=6, sticky=tk.NSEW, pady=(4, 0))
        self.rpc_tree.bind("<Button-1>", self._on_rpc_tree_click)
        rpc_scroll = ttk.Scrollbar(rpc_lf, orient=tk.VERTICAL, command=self.rpc_tree.yview)
        self.rpc_tree.configure(yscrollcommand=rpc_scroll.set)
        rpc_scroll.grid(row=1, column=6, sticky=tk.NS, pady=(4, 0))

        rpc_btns = ttk.Frame(rpc_lf)
        rpc_btns.grid(row=1, column=7, sticky=tk.N, padx=(6, 0), pady=(4, 0))
        self.rpc_health_btn = ttk.Button(
            rpc_btns, text="刷新状态", command=self._refresh_rpc_health, width=10
        )
        self.rpc_health_btn.pack(fill=tk.X, pady=1)
        ttk.Button(rpc_btns, text="改 ID…", command=self._rename_rpc_node_id, width=10).pack(fill=tk.X, pady=1)
        ttk.Button(rpc_btns, text="移除", command=self._remove_rpc_nodes, width=10).pack(fill=tk.X, pady=1)
        ttk.Button(rpc_btns, text="全选", command=lambda: self._set_all_rpc_nodes(True), width=10).pack(fill=tk.X, pady=1)
        ttk.Button(rpc_btns, text="清空", command=self._clear_rpc_nodes, width=10).pack(fill=tk.X, pady=1)

        rpc_action = ttk.Frame(rpc_lf)
        rpc_action.grid(row=2, column=0, columnspan=8, sticky=tk.EW, pady=(5, 0))
        ttk.Label(rpc_action, textvariable=self.rpc_summary_var, style="Info.TLabel").pack(side=tk.LEFT)
        ttk.Checkbutton(
            rpc_action, text="仅手工主机/清单", variable=self.rpc_no_scan_var
        ).pack(side=tk.RIGHT, padx=(8, 0))
        self.rpc_to_infer_btn = ttk.Button(
            rpc_action, text="用聚合节点启动推理", command=self._goto_infer_and_start
        )
        self.rpc_to_infer_btn.pack(side=tk.RIGHT, padx=(8, 0))

        rpc_log_lf = ttk.LabelFrame(outer, text="RPC 服务与发现日志", padding=(6, 5))
        rpc_log_lf.pack(fill=tk.BOTH, expand=True)
        rpc_log_lf.columnconfigure(0, weight=1)
        rpc_log_lf.rowconfigure(0, weight=1)
        self.rpc_log_text = tk.Text(
            rpc_log_lf,
            width=20,
            height=6,
            wrap=tk.WORD,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.rpc_log_text.grid(row=0, column=0, sticky=tk.NSEW)
        rpc_log_scroll = ttk.Scrollbar(
            rpc_log_lf, orient=tk.VERTICAL, command=self.rpc_log_text.yview
        )
        self.rpc_log_text.configure(yscrollcommand=rpc_log_scroll.set)
        rpc_log_scroll.grid(row=0, column=1, sticky=tk.NS)

        # ---- 界面 1：自动调优结果与推荐输出 ----
        outer = tune_tab
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=1)

        # 结果表
        result_lf = ttk.LabelFrame(outer, text="测试结果", padding=(8, 5))
        result_lf.pack(fill=tk.BOTH, expand=False, pady=(0, 6))
        result_lf.columnconfigure(0, weight=1)
        result_lf.rowconfigure(0, weight=1)
        columns = ("idx", "config", "gen", "prefill", "margin", "score", "status")
        self.result_tree = ttk.Treeview(
            result_lf, columns=columns, show="headings", height=5, selectmode="browse"
        )
        headings = {
            "idx": ("#", 40, tk.CENTER),
            "config": ("配置", 430, tk.W),
            "gen": ("生成 t/s", 80, tk.CENTER),
            "prefill": ("预填充 t/s", 95, tk.CENTER),
            "margin": ("显存余量 MiB", 100, tk.CENTER),
            "score": ("得分", 75, tk.CENTER),
            "status": ("状态", 150, tk.W),
        }
        for key, (label, width, anchor) in headings.items():
            self.result_tree.heading(key, text=label)
            self.result_tree.column(key, width=width, minwidth=width, anchor=anchor, stretch=(key == "config"))
        self.result_tree.grid(row=0, column=0, sticky=tk.NSEW)
        result_scroll = ttk.Scrollbar(
            result_lf, orient=tk.VERTICAL, command=self.result_tree.yview
        )
        self.result_tree.configure(yscrollcommand=result_scroll.set)
        result_scroll.grid(row=0, column=1, sticky=tk.NS)
        self.result_tree.tag_configure("fail", background="#fde7e9")
        self.result_tree.tag_configure("unsafe", background="#fff4ce")
        self.result_tree.tag_configure("best", background="#dff6dd")

        # 调优日志 + 推荐输出
        bottom = ttk.Frame(outer)
        bottom.pack(fill=tk.BOTH, expand=True)
        bottom.columnconfigure(0, weight=1)
        bottom.columnconfigure(1, weight=1)
        bottom.rowconfigure(0, weight=1)

        log_lf = ttk.LabelFrame(bottom, text="调优日志", padding=(6, 5))
        log_lf.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 4))
        log_lf.columnconfigure(0, weight=1)
        log_lf.rowconfigure(0, weight=1)
        self.log_text = tk.Text(
            log_lf,
            width=20,
            height=9,
            wrap=tk.WORD,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.log_text.grid(row=0, column=0, sticky=tk.NSEW)
        log_scroll = ttk.Scrollbar(log_lf, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.grid(row=0, column=1, sticky=tk.NS)

        out_lf = ttk.LabelFrame(bottom, text="推荐输出", padding=(6, 5))
        out_lf.grid(row=0, column=1, sticky=tk.NSEW, padx=(4, 0))
        out_lf.columnconfigure(0, weight=1)
        out_lf.rowconfigure(1, weight=1)

        out_head = ttk.Frame(out_lf)
        out_head.grid(row=0, column=0, sticky=tk.EW, pady=(0, 4))
        out_head.columnconfigure(1, weight=1)
        ttk.Label(out_head, text="预设分组名").grid(row=0, column=0, sticky=tk.W)
        self.section_entry = ttk.Entry(out_head, textvariable=self.section_var)
        self.section_entry.grid(row=0, column=1, sticky=tk.EW, padx=(5, 8))
        self.write_btn = ttk.Button(
            out_head, text="写入预设文件…", command=self._write_preset
        )
        self.write_btn.grid(row=0, column=2, sticky=tk.E)

        self.output_notebook = ttk.Notebook(out_lf)
        self.output_notebook.grid(row=1, column=0, sticky=tk.NSEW)
        cmd_tab = ttk.Frame(self.output_notebook)
        ini_tab = ttk.Frame(self.output_notebook)
        self.output_notebook.add(cmd_tab, text="启动命令")
        self.output_notebook.add(ini_tab, text="预设 INI")
        for tab in (cmd_tab, ini_tab):
            tab.columnconfigure(0, weight=1)
            tab.rowconfigure(0, weight=1)
        self.cmd_text = tk.Text(
            cmd_tab,
            width=20,
            height=6,
            wrap=tk.CHAR,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.cmd_text.grid(row=0, column=0, sticky=tk.NSEW)
        cmd_scroll_y = ttk.Scrollbar(cmd_tab, orient=tk.VERTICAL, command=self.cmd_text.yview)
        self.cmd_text.configure(yscrollcommand=cmd_scroll_y.set)
        cmd_scroll_y.grid(row=0, column=1, sticky=tk.NS)
        self.ini_text = tk.Text(
            ini_tab,
            width=20,
            height=6,
            wrap=tk.NONE,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.ini_text.grid(row=0, column=0, sticky=tk.NSEW)
        ini_scroll_y = ttk.Scrollbar(ini_tab, orient=tk.VERTICAL, command=self.ini_text.yview)
        self.ini_text.configure(yscrollcommand=ini_scroll_y.set)
        ini_scroll_y.grid(row=0, column=1, sticky=tk.NS)

        out_buttons = ttk.Frame(out_lf)
        out_buttons.grid(row=2, column=0, sticky=tk.EW, pady=(5, 0))
        self.copy_cmd_btn = ttk.Button(
            out_buttons, text="复制启动命令", command=self._copy_command
        )
        self.copy_cmd_btn.pack(side=tk.LEFT)
        self.copy_ini_btn = ttk.Button(
            out_buttons, text="复制预设 INI", command=self._copy_ini
        )
        self.copy_ini_btn.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(
            out_buttons,
            text="写入时只替换该分组，其他模型配置保留",
            style="Subtitle.TLabel",
        ).pack(side=tk.RIGHT)

        # ---- 界面 3：模型推理 ----
        outer = infer_tab
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        infer_ctrl_lf = ttk.LabelFrame(outer, text="推理服务控制", padding=(8, 5))
        infer_ctrl_lf.pack(fill=tk.X, pady=(0, 6))
        infer_ctrl_lf.columnconfigure(8, weight=1)

        infer_params = ttk.Frame(infer_ctrl_lf)
        infer_params.grid(row=0, column=0, columnspan=9, sticky=tk.EW, pady=(0, 4))
        ttk.Label(infer_params, text="端口").pack(side=tk.LEFT)
        self.infer_port_entry = ttk.Entry(infer_params, textvariable=self.infer_port_var, width=7)
        self.infer_port_entry.pack(side=tk.LEFT, padx=(3, 10))
        ttk.Label(infer_params, text="温度").pack(side=tk.LEFT)
        ttk.Entry(infer_params, textvariable=self.temp_var, width=5).pack(side=tk.LEFT, padx=(3, 8))
        ttk.Label(infer_params, text="top_p").pack(side=tk.LEFT)
        ttk.Entry(infer_params, textvariable=self.top_p_var, width=5).pack(side=tk.LEFT, padx=(3, 8))
        ttk.Label(infer_params, text="max tokens").pack(side=tk.LEFT)
        ttk.Entry(infer_params, textvariable=self.max_tokens_var, width=7).pack(side=tk.LEFT, padx=(3, 10))
        ttk.Checkbutton(infer_params, text="流式", variable=self.stream_var).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Checkbutton(infer_params, text="对话模式", variable=self.chat_mode_var).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Checkbutton(infer_params, text="WebUI", variable=self.webui_var).pack(side=tk.LEFT)

        infer_actions = ttk.Frame(infer_ctrl_lf)
        infer_actions.grid(row=1, column=0, columnspan=9, sticky=tk.EW, pady=(2, 0))
        self.local_infer_btn = ttk.Button(
            infer_actions, text="本地推理（不附加 RPC）", command=self._start_local_inference
        )
        self.local_infer_btn.pack(side=tk.LEFT)
        self.start_infer_btn = ttk.Button(
            infer_actions, text="聚合推理（RPC）", command=self._start_aggregate_inference
        )
        self.start_infer_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.stop_infer_btn = ttk.Button(
            infer_actions, text="停止推理服务", command=self._stop_inference
        )
        self.stop_infer_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.open_webui_btn = ttk.Button(
            infer_actions, text="打开 WebUI", command=self._open_webui
        )
        self.open_webui_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.load_ini_btn = ttk.Button(
            infer_actions, text="加载预设 INI…", command=self._load_ini_config
        )
        self.load_ini_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.copy_agg_btn = ttk.Button(
            infer_actions, text="复制聚合命令", command=self._copy_aggregate
        )
        self.copy_agg_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.copy_local_btn = ttk.Button(
            infer_actions, text="复制本地命令", command=self._copy_local_command
        )
        self.copy_local_btn.pack(side=tk.LEFT, padx=(6, 0))

        agg_ids_bar = ttk.Frame(infer_ctrl_lf)
        agg_ids_bar.grid(row=2, column=0, columnspan=9, sticky=tk.EW, pady=(5, 0))
        ttk.Label(agg_ids_bar, text="聚合节点 ID").pack(side=tk.LEFT)
        self.aggregate_ids_entry = ttk.Entry(
            agg_ids_bar, textvariable=self.aggregate_ids_var, width=32
        )
        self.aggregate_ids_entry.pack(side=tk.LEFT, padx=(5, 0))
        self.aggregate_ids_entry.bind("<Return>", lambda _e: self._apply_aggregate_ids())
        self.apply_agg_ids_btn = ttk.Button(
            agg_ids_bar, text="应用 ID", command=self._apply_aggregate_ids
        )
        self.apply_agg_ids_btn.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(
            agg_ids_bar,
            text="多个 ID 用逗号分隔；仅聚合这些节点（离线自动剔除）",
            style="Subtitle.TLabel",
        ).pack(side=tk.LEFT, padx=(8, 0))

        rpc_link_bar = ttk.Frame(infer_ctrl_lf)
        rpc_link_bar.grid(row=3, column=0, columnspan=9, sticky=tk.EW, pady=(5, 0))
        ttk.Label(rpc_link_bar, textvariable=self.infer_rpc_link_var, style="Info.TLabel").pack(
            side=tk.LEFT
        )
        ttk.Label(rpc_link_bar, textvariable=self.infer_status_var, style="Info.TLabel").pack(
            side=tk.RIGHT, padx=(10, 0)
        )
        self.goto_rpc_btn = ttk.Button(
            rpc_link_bar, text="前往 RPC 节点配置…", command=self._goto_rpc_tab
        )
        self.goto_rpc_btn.pack(side=tk.RIGHT)

        agg_lf = ttk.LabelFrame(outer, text="启动命令（聚合 / 本地）", padding=(6, 5))
        agg_lf.pack(fill=tk.X, pady=(0, 6))
        agg_lf.columnconfigure(0, weight=1)
        agg_lf.rowconfigure(0, weight=1)
        self.agg_notebook = ttk.Notebook(agg_lf)
        self.agg_notebook.grid(row=0, column=0, sticky=tk.NSEW)
        agg_tab = ttk.Frame(self.agg_notebook)
        local_tab = ttk.Frame(self.agg_notebook)
        self.agg_notebook.add(agg_tab, text="聚合启动命令（--rpc）")
        self.agg_notebook.add(local_tab, text="本地启动命令（无 --rpc）")
        for tab in (agg_tab, local_tab):
            tab.columnconfigure(0, weight=1)
            tab.rowconfigure(0, weight=1)
        self.agg_text = tk.Text(
            agg_tab,
            width=20,
            height=3,
            wrap=tk.CHAR,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.agg_text.grid(row=0, column=0, sticky=tk.NSEW)
        agg_scroll_y = ttk.Scrollbar(agg_tab, orient=tk.VERTICAL, command=self.agg_text.yview)
        self.agg_text.configure(yscrollcommand=agg_scroll_y.set)
        agg_scroll_y.grid(row=0, column=1, sticky=tk.NS)
        self.local_cmd_text = tk.Text(
            local_tab,
            width=20,
            height=3,
            wrap=tk.CHAR,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.local_cmd_text.grid(row=0, column=0, sticky=tk.NSEW)
        local_scroll_y = ttk.Scrollbar(local_tab, orient=tk.VERTICAL, command=self.local_cmd_text.yview)
        self.local_cmd_text.configure(yscrollcommand=local_scroll_y.set)
        local_scroll_y.grid(row=0, column=1, sticky=tk.NS)

        infer_bottom = ttk.Frame(outer)
        infer_bottom.pack(fill=tk.BOTH, expand=True)
        infer_bottom.columnconfigure(0, weight=1)
        infer_bottom.columnconfigure(1, weight=1)
        infer_bottom.rowconfigure(0, weight=1)

        infer_log_lf = ttk.LabelFrame(infer_bottom, text="推理服务日志", padding=(6, 5))
        infer_log_lf.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 4))
        infer_log_lf.columnconfigure(0, weight=1)
        infer_log_lf.rowconfigure(0, weight=1)
        self.infer_log_text = tk.Text(
            infer_log_lf,
            width=20,
            height=9,
            wrap=tk.WORD,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.infer_log_text.grid(row=0, column=0, sticky=tk.NSEW)
        infer_log_scroll = ttk.Scrollbar(
            infer_log_lf, orient=tk.VERTICAL, command=self.infer_log_text.yview
        )
        self.infer_log_text.configure(yscrollcommand=infer_log_scroll.set)
        infer_log_scroll.grid(row=0, column=1, sticky=tk.NS)

        chat_lf = ttk.LabelFrame(infer_bottom, text="模型推理", padding=(6, 5))
        chat_lf.grid(row=0, column=1, sticky=tk.NSEW, padx=(4, 0))
        chat_lf.columnconfigure(0, weight=1)
        chat_lf.rowconfigure(0, weight=1)
        chat_lf.rowconfigure(1, weight=1)

        self.chat_display = tk.Text(
            chat_lf,
            width=20,
            height=8,
            wrap=tk.WORD,
            font=("Microsoft YaHei UI", 9),
            state=tk.DISABLED,
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.chat_display.grid(row=0, column=0, sticky=tk.NSEW)
        chat_scroll = ttk.Scrollbar(chat_lf, orient=tk.VERTICAL, command=self.chat_display.yview)
        self.chat_display.configure(yscrollcommand=chat_scroll.set)
        chat_scroll.grid(row=0, column=1, sticky=tk.NS)

        chat_bottom = ttk.Frame(chat_lf)
        chat_bottom.grid(row=1, column=0, sticky=tk.NSEW, pady=(5, 0))
        chat_bottom.columnconfigure(0, weight=1)
        chat_bottom.rowconfigure(0, weight=1)
        self.chat_input = tk.Text(
            chat_bottom,
            height=3,
            wrap=tk.WORD,
            font=("Microsoft YaHei UI", 9),
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.chat_input.grid(row=0, column=0, sticky=tk.NSEW)
        self.chat_input.bind("<Control-Return>", lambda _e: self._send_chat())
        self.chat_send_btn = ttk.Button(chat_bottom, text="发送", command=self._send_chat)
        self.chat_send_btn.grid(row=0, column=1, sticky=tk.N, padx=(6, 0))
        self.chat_stop_btn = ttk.Button(
            chat_bottom, text="停止生成", command=self._stop_generation
        )
        self.chat_stop_btn.grid(row=1, column=1, sticky=tk.N, padx=(6, 2))
        ttk.Button(chat_bottom, text="清空对话", command=self._clear_chat).grid(
            row=2, column=1, sticky=tk.N, padx=(6, 0)
        )

        # 按界面拆分可编辑控件，避免调优时锁死 RPC / 推理界面
        self._path_widgets = [
            (self.model_entry, "normal"),
            (self.server_entry, "normal"),
            (self.model_browse_btn, "normal"),
            (self.server_browse_btn, "normal"),
        ]
        self._tune_editable = [
            (self.ctx_combo, "normal"),
            (self.kv_combo, "readonly"),
            (self.target_combo, "readonly"),
            (self.safety_entry, "normal"),
            (self.deep_check, "normal"),
            (self.prefill_entry, "normal"),
            (self.gen_entry, "normal"),
            (self.repeats_entry, "normal"),
            (self.startup_entry, "normal"),
            (self.request_entry, "normal"),
            (self.section_entry, "normal"),
        ]
        self._rpc_server_editable = [
            (self.rpc_server_entry, "normal"),
            (self.rpc_server_browse_btn, "normal"),
            (self.rpc_bind_entry, "normal"),
            (self.rpc_listen_port_entry, "normal"),
            (self.rpc_cache_check, "normal"),
            (self.rpc_threads_entry, "normal"),
            (self.rpc_extra_entry, "normal"),
        ]
        self._rpc_discover_editable = [
            (self.rpc_subnet_entry, "normal"),
            (self.rpc_port_entry, "normal"),
            (self.rpc_hosts_entry, "normal"),
        ]
        self._infer_editable = [
            (self.infer_port_entry, "normal"),
        ]

    def _resize_wrap(self, event: Any) -> None:
        width = max(400, int(event.width) - 30)
        try:
            self.model_info_label.configure(wraplength=width)
            self.hw_info_label.configure(wraplength=width)
        except Exception:
            pass

    # ---- 状态管理 -------------------------------------------------------

    @staticmethod
    def _apply_widget_states(
        pairs: Iterable[Tuple[Any, str]], enabled: bool
    ) -> None:
        for widget, normal_state in pairs:
            try:
                widget.configure(state=normal_state if enabled else "disabled")
            except Exception:
                pass

    def _update_widget_states(self) -> None:
        if self._running:
            self._apply_widget_states(self._path_widgets, False)
            self._apply_widget_states(self._tune_editable, False)
            self.detect_btn.configure(state="disabled")
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal" if not self._stopping else "disabled")
            self.write_btn.configure(state="disabled")
            self.copy_cmd_btn.configure(state="disabled")
            self.copy_ini_btn.configure(state="disabled")
            self._update_rpc_infer_states()
            return

        if self._detecting:
            self._apply_widget_states(self._path_widgets, False)
            self._apply_widget_states(self._tune_editable, True)
            self.detect_btn.configure(state="disabled")
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="disabled")
            self._update_output_buttons()
            self._update_rpc_infer_states()
            return

        self._apply_widget_states(self._path_widgets, True)
        self._apply_widget_states(self._tune_editable, True)
        self.detect_btn.configure(state="normal")
        can_start = self.model_info is not None and self.hardware is not None
        self.start_btn.configure(state="normal" if can_start else "disabled")
        self.stop_btn.configure(state="disabled")
        self._update_output_buttons()
        self._update_rpc_infer_states()

    def _update_rpc_infer_states(self) -> None:
        def set_state(widget: Any, enabled: bool) -> None:
            try:
                widget.configure(state="normal" if enabled else "disabled")
            except Exception:
                pass

        rpc_srv_alive = self._rpc_server_session is not None or self._rpc_server_starting
        self._apply_widget_states(self._rpc_server_editable, not rpc_srv_alive)
        set_state(self.rpc_start_btn, not rpc_srv_alive and bool(self.rpc_server_var.get().strip()))
        set_state(self.rpc_stop_btn, rpc_srv_alive)

        discover_ok = not self._detecting and not self._rpc_discovering and not rpc_srv_alive
        self._apply_widget_states(self._rpc_discover_editable, discover_ok)
        set_state(self.rpc_discover_btn, discover_ok)
        set_state(self.rpc_add_btn, discover_ok)
        set_state(self.rpc_health_btn, bool(self._rpc_nodes) and not self._rpc_discovering)

        busy = self._running or self._detecting
        infer_alive = self._infer_session is not None or self._infer_starting
        can_start = bool(self.model_var.get().strip() and self.server_var.get().strip())
        eps = self._selected_rpc_endpoints()
        agg_nodes = self._aggregate_nodes()
        online_agg = [n for n in agg_nodes if n.online]
        offline_agg = [n for n in agg_nodes if not n.online]
        ready = not busy and not infer_alive and can_start
        if eps:
            details = "、".join(
                f"{n.node_id}@{n.endpoint}" + (f"(v{n.version})" if n.version else "")
                for n in online_agg[:3]
            )
            more = f" 等 {len(online_agg)} 个" if len(online_agg) > 3 else ""
            offline_note = (
                f"；离线 {len(offline_agg)} 个已自动剔除" if offline_agg else ""
            )
            self.infer_rpc_link_var.set(f"聚合推理节点 ID：{details}{more}{offline_note}")
        elif offline_agg:
            names = ",".join(n.node_id for n in offline_agg)
            self.infer_rpc_link_var.set(
                f"聚合推理节点 ID：{names} 均离线（等待恢复，或可点「本地推理」）"
            )
        elif self._aggregate_ids:
            ids_text = ",".join(sorted(self._aggregate_ids))
            self.infer_rpc_link_var.set(
                f"聚合推理节点 ID：{ids_text}（未发现或不在节点列表）"
            )
        else:
            self.infer_rpc_link_var.set(
                "聚合推理节点 ID：未配置（可点「本地推理」或前往 RPC 界面勾选节点）"
            )
        set_state(self.local_infer_btn, ready)
        set_state(self.start_infer_btn, ready and bool(eps))
        set_state(self.rpc_to_infer_btn, ready and bool(eps))
        set_state(self.stop_infer_btn, infer_alive)
        set_state(self.load_ini_btn, not busy and not infer_alive)
        set_state(
            self.open_webui_btn,
            infer_alive and self._infer_session is not None and not self._infer_starting,
        )
        set_state(self.infer_port_entry, not infer_alive)
        set_state(self.chat_input, infer_alive and not self._infer_generating)
        set_state(self.chat_send_btn, infer_alive and not self._infer_generating)
        set_state(self.chat_stop_btn, self._infer_generating)

    def _update_output_buttons(self) -> None:
        has_cfg = self._cfg is not None
        state = "normal" if has_cfg else "disabled"
        agg_state = "normal" if (self._cfg is not None or self._aggregate_cmd) else "disabled"
        for widget in (self.write_btn, self.copy_cmd_btn, self.copy_ini_btn):
            try:
                widget.configure(state=state)
            except Exception:
                pass
        for widget in (self.copy_agg_btn, self.copy_local_btn):
            try:
                widget.configure(state=agg_state)
            except Exception:
                pass

    def _bind_path_traces(self) -> None:
        self.model_var.trace_add("write", self._on_path_changed)
        self.server_var.trace_add("write", self._on_path_changed)
        self.section_var.trace_add("write", self._on_section_changed)
        for var in (
            self.rpc_server_var,
            self.rpc_bind_var,
            self.rpc_listen_port_var,
            self.rpc_cache_var,
            self.rpc_threads_var,
            self.rpc_extra_var,
        ):
            var.trace_add(
                "write", lambda *_a: (self._update_rpc_cmd(), self._update_rpc_infer_states())
            )

    def _on_section_changed(self, *_args: Any) -> None:
        if self._cfg is None or self.model_info is None or self._running:
            return
        section = self.section_var.get().strip()
        if not section:
            return
        try:
            self._ini_text = build_ini_section(section, self._cfg, self.model_info)
            self._set_text_widget(self.ini_text, self._ini_text)
        except Exception:
            pass

    def _on_path_changed(self, *_args: Any) -> None:
        if self._detected_paths is None and self.model_info is None:
            return
        current = (self.model_var.get().strip(), self.server_var.get().strip())
        if self._detected_paths is not None and current != self._detected_paths:
            self._invalidate_detection()
        self._update_aggregate_command()
        self._update_rpc_infer_states()

    def _invalidate_detection(self) -> None:
        if self._running or self._detecting:
            return
        if self._infer_session is not None:
            self._stop_inference()
        self.model_info = None
        self.hardware = None
        self._detected_paths = None
        self.model_info_var.set("尚未检测模型")
        self.hw_info_var.set("模型或程序路径已变化，请点击“检测模型与硬件”")
        self._clear_results()
        self._clear_output()
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self._update_widget_states()

    # ---- 日志与结果显示 -------------------------------------------------

    @staticmethod
    def _trim_text_widget(widget: Any, max_lines: int = 2000) -> None:
        try:
            total = int(widget.index("end-1c").split(".")[0])
            if total > max_lines:
                widget.delete("1.0", f"{total - max_lines + 1}.0")
        except Exception:
            pass

    def _append_log(self, text: str) -> None:
        if not text:
            return
        prefix = ""
        if not text.startswith((" ", "\t")):
            prefix = f"[{time.strftime('%H:%M:%S')}] "
        try:
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.insert(tk.END, prefix + text + "\n")
            self._trim_text_widget(self.log_text)
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)
        except Exception:
            pass

    def _clear_results(self) -> None:
        try:
            for iid in self.result_tree.get_children():
                self.result_tree.delete(iid)
        except Exception:
            pass

    def _clear_output(self) -> None:
        self._best = None
        self._cfg = None
        self._cmd_text = ""
        self._ini_text = ""
        self._aggregate_cmd = ""
        self._local_cmd_text = ""
        for widget in (self.cmd_text, self.ini_text, self.agg_text, self.local_cmd_text):
            try:
                widget.configure(state=tk.NORMAL)
                widget.delete("1.0", tk.END)
                widget.configure(state=tk.DISABLED)
            except Exception:
                pass
        self._update_output_buttons()

    def _append_infer_log(self, text: str) -> None:
        if not text:
            return
        try:
            self.infer_log_text.configure(state=tk.NORMAL)
            self.infer_log_text.insert(tk.END, text + "\n")
            self._trim_text_widget(self.infer_log_text)
            self.infer_log_text.see(tk.END)
            self.infer_log_text.configure(state=tk.DISABLED)
        except Exception:
            pass

    def _append_rpc_log(self, text: str) -> None:
        if not text:
            return
        try:
            self.rpc_log_text.configure(state=tk.NORMAL)
            self.rpc_log_text.insert(tk.END, text + "\n")
            self._trim_text_widget(self.rpc_log_text)
            self.rpc_log_text.see(tk.END)
            self.rpc_log_text.configure(state=tk.DISABLED)
        except Exception:
            pass

    def _update_rpc_cmd(self) -> None:
        try:
            threads = int(self.rpc_threads_var.get().strip() or "0")
        except ValueError:
            threads = 0
        try:
            port = int(self.rpc_listen_port_var.get().strip() or DEFAULT_RPC_PORT)
        except ValueError:
            port = DEFAULT_RPC_PORT
        extra = [p for p in re.split(r"[\s,;]+", self.rpc_extra_var.get().strip()) if p]
        cfg = RpcServerConfig(
            server_path=self.rpc_server_var.get().strip() or "ggml-rpc-server.exe",
            host=self.rpc_bind_var.get().strip() or "0.0.0.0",
            port=port,
            cache=bool(self.rpc_cache_var.get()),
            threads=max(0, threads),
            extra_args=extra,
        )
        self._set_text_widget(self.rpc_cmd_text, cfg.command_line)

    def _append_chat(self, text: str, tag: str = "") -> None:
        try:
            self.chat_display.configure(state=tk.NORMAL)
            self.chat_display.insert(tk.END, text)
            self.chat_display.see(tk.END)
            self.chat_display.configure(state=tk.DISABLED)
        except Exception:
            pass

    def _set_text_widget(self, widget: tk.Text, text: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert("1.0", text)
        widget.configure(state=tk.DISABLED)

    def _add_result(self, row: Dict[str, Any]) -> None:
        gen = f"{row.get('gen_tps', 0.0):.2f}" if row.get("ok") else "—"
        prefill = f"{row.get('prefill_tps', 0.0):.1f}" if row.get("ok") else "—"
        margin_raw = row.get("vram_free_mb")
        margin = "—" if margin_raw is None else str(int(margin_raw))
        score = f"{row.get('score', 0.0):.2f}" if row.get("ok") else "—"
        status = str(row.get("status", ""))
        tags: Tuple[str, ...] = ()
        if not row.get("ok"):
            tags = ("fail",)
        elif not row.get("safe"):
            tags = ("unsafe",)
        try:
            iid = str(row.get("id"))
            if self.result_tree.exists(iid):
                self.result_tree.item(
                    iid,
                    values=(
                        row.get("id"),
                        row.get("label"),
                        gen,
                        prefill,
                        margin,
                        score,
                        status,
                    ),
                    tags=tags,
                )
            else:
                self.result_tree.insert(
                    "",
                    tk.END,
                    iid=iid,
                    values=(
                        row.get("id"),
                        row.get("label"),
                        gen,
                        prefill,
                        margin,
                        score,
                        status,
                    ),
                    tags=tags,
                )
            self.result_tree.yview_moveto(1.0)
        except Exception:
            pass

    # ---- 浏览与检测 -----------------------------------------------------

    def _browse_model(self) -> None:
        if self._running or self._detecting:
            return
        current = self.model_var.get().strip()
        initialdir = str(Path(current).parent) if current and Path(current).parent.exists() else "."
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择 GGUF 模型",
            initialdir=initialdir,
            filetypes=[("GGUF 模型", "*.gguf"), ("所有文件", "*.*")],
        )
        if path:
            self.model_var.set(path)
            self._start_detect()

    def _browse_server(self) -> None:
        if self._running or self._detecting:
            return
        current = self.server_var.get().strip()
        initialdir = str(Path(current).parent) if current and Path(current).parent.exists() else "."
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择 llama-server.exe",
            initialdir=initialdir,
            filetypes=[("llama-server", "llama-server.exe"), ("可执行文件", "*.exe"), ("所有文件", "*.*")],
        )
        if path:
            self.server_var.set(path)
            if self.model_var.get().strip() and Path(self.model_var.get().strip()).is_file():
                self._start_detect()

    def _start_detect(self) -> None:
        if self._running or self._detecting:
            return
        model_path = self.model_var.get().strip()
        server_path = self.server_var.get().strip()
        if not model_path or not Path(model_path).is_file():
            messagebox.showwarning("缺少模型", "请选择一个存在的 GGUF 模型文件。", parent=self.root)
            return
        if not server_path or not Path(server_path).is_file():
            messagebox.showwarning(
                "缺少程序", "请选择 llama-server.exe。", parent=self.root
            )
            return
        self._detect_seq += 1
        seq = self._detect_seq
        self._detecting = True
        self.model_info = None
        self.hardware = None
        self._detected_paths = None
        self.model_info_var.set("正在读取模型元数据…")
        self.hw_info_var.set("正在检测 CPU / 内存 / GPU…")
        self.status_var.set("检测模型与硬件…")
        self._clear_results()
        self._clear_output()
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self._update_widget_states()
        self._detect_thread = threading.Thread(
            target=self._detect_worker,
            args=(seq, model_path, server_path),
            name="detect",
            daemon=True,
        )
        self._detect_thread.start()

    def _detect_worker(self, seq: int, model_path: str, server_path: str) -> None:
        try:
            model = parse_gguf(model_path)
            hw = detect_hardware(server_path)
            self._queue.put(("detect_ok", seq, model, hw, model_path, server_path))
        except Exception as exc:  # noqa: BLE001
            self._queue.put(
                ("detect_err", seq, str(exc), traceback.format_exc())
            )

    def _on_detect_ok(
        self,
        seq: int,
        model: ModelInfo,
        hw: HardwareInfo,
        model_path: str,
        server_path: str,
    ) -> None:
        if seq != self._detect_seq:
            return
        self._detecting = False
        self.model_info = model
        self.hardware = hw
        self._detected_paths = (model_path, server_path)
        self.model_info_var.set(model.summary())
        self.hw_info_var.set(hw.summary())
        self.section_var.set(default_section_name(model.path))
        self.status_var.set("检测完成，可以开始自动调优")
        self._append_log("模型: " + model.summary())
        self._append_log("资源: " + hw.summary())
        if hw.llama_version:
            self._append_log("llama.cpp: " + hw.llama_version)
        for warning in model.warnings + hw.warnings:
            self._append_log("提示: " + warning)
        try:
            interval = int(self.ctx_var.get().strip())
            kv = self.kv_var.get().strip()
            kv_gib = model.kv_bytes(interval, kv, kv) / (1024 ** 3)
            self._append_log(
                f"当前选择：上下文 {interval} tokens，KV {kv}/{kv}，估算 KV 占用 {kv_gib:.2f} GiB"
            )
        except Exception:
            pass
        self._update_aggregate_command()
        self._update_widget_states()

    def _on_detect_err(self, seq: int, message: str, tb: str) -> None:
        if seq != self._detect_seq:
            return
        self._detecting = False
        self.model_info = None
        self.hardware = None
        self._detected_paths = None
        self.model_info_var.set("模型读取失败")
        self.hw_info_var.set("请检查模型文件和 llama-server.exe 路径")
        self.status_var.set("检测失败")
        self._append_log("检测失败: " + message)
        if tb:
            for line in tb.splitlines()[-8:]:
                self._append_log("    " + line)
        self._update_widget_states()
        messagebox.showerror("检测失败", message, parent=self.root)

    # ---- 调优流程 -------------------------------------------------------

    def _collect_settings(self) -> Optional[TuneSettings]:
        assert self.model_info is not None and self.hardware is not None
        def to_int(name: str, text: str) -> int:
            try:
                value = int(str(text).strip())
            except Exception as exc:
                raise ValueError(f"{name} 必须是整数") from exc
            return value

        target_label = self.target_var.get()
        target_key = next(
            (k for k, v in TARGET_LABELS.items() if v == target_label), None
        )
        if target_key is None:
            raise ValueError("调优目标无效")
        model_path = self.model_var.get().strip()
        server_path = self.server_var.get().strip()
        settings = TuneSettings(
            server_path=str(Path(server_path).resolve()),
            model_path=str(Path(model_path).resolve()),
            ctx=to_int("上下文长度", self.ctx_var.get()),
            kv_type=self.kv_var.get().strip(),
            target=target_key,
            safety_mb=to_int("显存安全余量", self.safety_var.get()),
            prefill_tokens=to_int("预填充 token", self.prefill_var.get()),
            gen_tokens=to_int("生成 token", self.gen_var.get()),
            repeats=to_int("重复次数", self.repeats_var.get()),
            deep=bool(self.deep_var.get()),
            startup_timeout=float(to_int("启动超时", self.startup_timeout_var.get())),
            request_timeout=float(to_int("请求超时", self.request_timeout_var.get())),
            batch=2048,
            parallel=1,
            section=self.section_var.get().strip(),
        )
        errors = validate_tune_settings(settings, self.model_info)
        if errors:
            raise ValueError("；".join(errors))
        return settings

    def _start_tuning(self) -> None:
        if self._running or self._detecting:
            return
        if (
            self.model_info is None
            or self.hardware is None
            or self._detected_paths
            != (self.model_var.get().strip(), self.server_var.get().strip())
        ):
            messagebox.showwarning(
                "尚未检测",
                "请先点击“检测模型与硬件”，检测完成后再开始调优。",
                parent=self.root,
            )
            return
        try:
            settings = self._collect_settings()
        except ValueError as exc:
            messagebox.showwarning("参数错误", str(exc), parent=self.root)
            return
        if settings is None:
            return

        self._clear_results()
        self._clear_output()
        self._running = True
        self._stopping = False
        self.status_var.set("准备调优…")
        self.progress.stop()
        self.progress.configure(mode="indeterminate", value=0)
        self.progress.start(12)
        self._update_widget_states()
        self._append_log("=" * 64)
        self._append_log("开始自动调优...")

        tuner = AutoTuner(
            settings,
            self.model_info,
            self.hardware,
            log=lambda msg: self._queue.put(("log", msg)),
            status=lambda msg: self._queue.put(("status", msg)),
            on_result=lambda row: self._queue.put(("result", row)),
        )
        self._tuner = tuner
        self._tune_thread = threading.Thread(
            target=self._tune_worker, args=(tuner,), name="autotune", daemon=True
        )
        self._tune_thread.start()

    def _tune_worker(self, tuner: AutoTuner) -> None:
        try:
            best = tuner.run()
            self._queue.put(("tune_ok", best))
        except TuneCancelled:
            self._queue.put(("tune_cancel",))
        except Exception as exc:  # noqa: BLE001
            self._queue.put(("tune_err", str(exc), traceback.format_exc()))

    def _stop_tuning(self) -> None:
        if not self._running or self._stopping:
            return
        self._stopping = True
        self.status_var.set("正在停止...")
        self.stop_btn.configure(state="disabled")
        self._append_log("已请求停止，正在终止测试服务器...")
        if self._tuner is not None:
            self._tuner.cancel()

    def _on_tune_ok(self, best: Dict[str, Any]) -> None:
        self._running = False
        self._stopping = False
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=100, value=100)
        self._best = best
        self._cfg = best["config"]
        self._append_log("调优完成。")
        self._render_best(best)
        try:
            iid = str(best.get("id"))
            if self.result_tree.exists(iid):
                self.result_tree.item(iid, tags=("best",))
                self.result_tree.selection_set(iid)
                self.result_tree.focus(iid)
                self.result_tree.see(iid)
        except Exception:
            pass
        cfg: ServerConfig = self._cfg
        self.status_var.set(
            f"完成: 生成 {best['gen_tps']:.2f} t/s，预填充 {best['prefill_tps']:.1f} t/s"
        )
        self._update_widget_states()

    def _render_best(self, best: Dict[str, Any]) -> None:
        assert self.model_info is not None
        assert self.hardware is not None
        cfg: ServerConfig = best["config"]
        section = self.section_var.get().strip() or default_section_name(self.model_info.path)
        self.section_var.set(section)
        self._cmd_text = build_command(self.hardware.server_path, self.model_info.path, cfg)
        self._ini_text = build_ini_section(section, cfg, self.model_info)
        self._set_text_widget(self.cmd_text, self._cmd_text)
        self._set_text_widget(self.ini_text, self._ini_text)
        self._update_aggregate_command()

    def _on_tune_cancel(self) -> None:
        self._running = False
        self._stopping = False
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=100, value=0)
        self.status_var.set("已取消")
        self._append_log("调优已取消。")
        self._update_widget_states()

    def _on_tune_err(self, message: str, tb: str) -> None:
        self._running = False
        self._stopping = False
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=100, value=0)
        self.status_var.set("调优失败")
        self._append_log("调优失败: " + message)
        if tb:
            for line in tb.splitlines()[-10:]:
                self._append_log("    " + line)
        self._update_widget_states()
        messagebox.showerror("调优失败", message, parent=self.root)

    # ---- RPC 节点发现与聚合 ---------------------------------------------

    # ---- 节点 ID 与配置持久化 ---------------------------------------------

    def _load_rpc_node_config(self) -> None:
        self._rpc_node_ids = {}
        self._aggregate_ids = set()
        try:
            path = Path(RPC_CONFIG_FILE)
            if not path.is_file():
                return
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            ids = data.get("ids")
            if isinstance(ids, dict):
                for endpoint, node_id in ids.items():
                    if isinstance(endpoint, str) and isinstance(node_id, str):
                        endpoint = endpoint.strip()
                        node_id = node_id.strip()
                        if endpoint and node_id:
                            self._rpc_node_ids[endpoint] = node_id
            agg = data.get("aggregate_ids")
            if isinstance(agg, list):
                self._aggregate_ids = {
                    str(item).strip() for item in agg if str(item).strip()
                }
        except Exception:
            self._rpc_node_ids = {}
            self._aggregate_ids = set()

    def _save_rpc_node_config(self) -> None:
        try:
            payload = {
                "ids": dict(sorted(self._rpc_node_ids.items())),
                "aggregate_ids": sorted(self._aggregate_ids),
            }
            Path(RPC_CONFIG_FILE).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            self._append_rpc_log("保存节点 ID 配置失败: " + str(exc))

    def _sync_aggregate_ids_var(self) -> None:
        ordered = [n.node_id for n in self._rpc_nodes if n.node_id in self._aggregate_ids]
        extras = sorted(self._aggregate_ids - set(ordered))
        self.aggregate_ids_var.set(", ".join(ordered + extras))

    def _ensure_node_id(self, endpoint: str) -> str:
        existing = self._rpc_node_ids.get(endpoint)
        if existing:
            return existing
        used = set(self._rpc_node_ids.values()) | {
            n.node_id for n in self._rpc_nodes if n.node_id
        }
        index = 1
        while f"rpc-{index}" in used:
            index += 1
        node_id = f"rpc-{index}"
        self._rpc_node_ids[endpoint] = node_id
        return node_id

    def _aggregate_nodes(self) -> List[RpcNode]:
        return [n for n in self._rpc_nodes if n.node_id in self._aggregate_ids]

    def _online_aggregate_nodes(self) -> List[RpcNode]:
        return [n for n in self._aggregate_nodes() if n.online]

    def _selected_rpc_endpoints(self) -> str:
        """聚合推理严格按已选节点 ID 取在线节点端点。"""
        nodes = self._online_aggregate_nodes()[:RPC_MAX_SERVERS]
        return ",".join(n.endpoint for n in nodes)

    def _rpc_summary_text(self) -> str:
        eps = self._selected_rpc_endpoints()
        agg_nodes = self._aggregate_nodes()
        online_agg = [n for n in agg_nodes if n.online]
        offline_agg = [n for n in agg_nodes if not n.online]
        total = len(self._rpc_nodes)
        if not total:
            if self._aggregate_ids:
                return (
                    f"已配置聚合节点 ID：{', '.join(sorted(self._aggregate_ids))}"
                    "（未发现节点）"
                )
            return "未发现 RPC 节点"
        if not agg_nodes and not self._aggregate_ids:
            return f"已发现 {total} 个 RPC 节点，未配置聚合节点 ID（勾选「聚合」列或输入 ID）"
        if self._aggregate_ids and not agg_nodes:
            return (
                f"聚合节点 ID：{', '.join(sorted(self._aggregate_ids))} 未匹配到节点"
                f"（当前 {total} 个节点）"
            )
        summary = f"聚合节点 {len(agg_nodes)}/{total} 个，在线 {len(online_agg)}"
        if offline_agg:
            summary += f"（离线 {len(offline_agg)} 个已自动剔除）"
        if eps:
            summary += f"：{eps}"
        elif agg_nodes:
            summary += "（所选节点均离线）"
        return summary

    def _rpc_node_values(self, node: RpcNode) -> Tuple[Any, ...]:
        if node.online:
            latency = "超时" if node.failures > 0 else f"{node.latency_ms:.0f}"
        else:
            latency = "—"
        return (
            "✓" if node.node_id in self._aggregate_ids else " ",
            node.node_id or "?",
            node.endpoint,
            "在线" if node.online else "离线",
            node.version or "?",
            "on" if node.cache else "off",
            latency,
            node.source,
        )

    def _render_rpc_nodes(self) -> None:
        selected = tuple(self.rpc_tree.selection())
        for iid in self.rpc_tree.get_children():
            self.rpc_tree.delete(iid)
        for node in self._rpc_nodes:
            self.rpc_tree.insert(
                "",
                tk.END,
                iid=node.endpoint,
                values=self._rpc_node_values(node),
                tags=() if node.online else ("offline",),
            )
        for iid in selected:
            if self.rpc_tree.exists(iid):
                self.rpc_tree.selection_add(iid)
        self._sync_aggregate_ids_var()
        self.rpc_summary_var.set(self._rpc_summary_text())
        self._update_aggregate_command()
        self._update_rpc_infer_states()
        self._sync_aggregate_inference()

    def _refresh_rpc_node_rows(self) -> None:
        for node in self._rpc_nodes:
            if self.rpc_tree.exists(node.endpoint):
                self.rpc_tree.item(
                    node.endpoint,
                    values=self._rpc_node_values(node),
                    tags=() if node.online else ("offline",),
                )

    def _apply_aggregate_ids(self) -> None:
        raw = self.aggregate_ids_var.get().strip()
        tokens = [t for t in re.split(r"[,;\s]+", raw) if t]
        invalid = [
            t for t in tokens if not re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", t)
        ]
        if invalid:
            messagebox.showwarning(
                "节点 ID 无效",
                "节点 ID 仅支持字母、数字、._-，长度 1-32：\n" + ", ".join(invalid),
                parent=self.root,
            )
            self._sync_aggregate_ids_var()
            return
        known = set(self._rpc_node_ids.values()) | {
            n.node_id for n in self._rpc_nodes if n.node_id
        }
        unknown = [t for t in tokens if t not in known]
        if unknown:
            available = sorted(known)
            messagebox.showwarning(
                "未知节点 ID",
                "以下节点 ID 不存在：\n"
                + ", ".join(unknown)
                + "\n\n可用 ID："
                + (", ".join(available) if available else "（暂无，请先发现节点）"),
                parent=self.root,
            )
            self._sync_aggregate_ids_var()
            return
        unique = list(dict.fromkeys(tokens))
        self._aggregate_ids = set(unique)
        self._save_rpc_node_config()
        self._render_rpc_nodes()
        self._append_rpc_log(
            "聚合节点 ID 已更新为: " + (", ".join(unique) if unique else "（空）")
        )

    def _rename_rpc_node_id(self) -> None:
        selected = self.rpc_tree.selection()
        if len(selected) != 1:
            messagebox.showwarning(
                "请选择节点", "请在节点列表中选择一个节点后再修改 ID。", parent=self.root
            )
            return
        endpoint = selected[0]
        node = next((n for n in self._rpc_nodes if n.endpoint == endpoint), None)
        if node is None:
            return
        value = simpledialog.askstring(
            "修改节点 ID",
            f"为 {endpoint} 设置新的节点 ID（字母/数字/._-，1-32 位）：",
            initialvalue=node.node_id,
            parent=self.root,
        )
        if value is None:
            return
        new_id = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", new_id):
            messagebox.showwarning(
                "节点 ID 无效",
                "节点 ID 仅支持字母、数字、._-，长度 1-32。",
                parent=self.root,
            )
            return
        if new_id == node.node_id:
            return
        for other_endpoint, other_id in self._rpc_node_ids.items():
            if other_id == new_id and other_endpoint != endpoint:
                messagebox.showwarning(
                    "ID 冲突",
                    f"节点 ID「{new_id}」已被 {other_endpoint} 使用。",
                    parent=self.root,
                )
                return
        old_id = node.node_id
        self._rpc_node_ids[endpoint] = new_id
        node.node_id = new_id
        if old_id in self._aggregate_ids:
            self._aggregate_ids.discard(old_id)
            self._aggregate_ids.add(new_id)
        self._save_rpc_node_config()
        self._render_rpc_nodes()
        self._append_rpc_log(f"节点 ID 已修改: {old_id} → {new_id}（{endpoint}）")
        if (
            self._infer_session is not None
            and self._infer_use_rpc
            and not self._infer_starting
        ):
            self._infer_rpc_ids = ",".join(
                n.node_id for n in self._online_aggregate_nodes()
            )
            self.infer_status_var.set(
                f"聚合推理就绪 {self._infer_session.base_url} | "
                f"RPC {len(parse_endpoints(self._infer_rpc_endpoints))} 节点"
                f"（ID: {self._infer_rpc_ids}）"
            )

    # ---- RPC 节点状态监测 -------------------------------------------------

    def _refresh_rpc_health(self) -> None:
        if not self._rpc_nodes:
            self._append_rpc_log("当前没有可检测的 RPC 节点。")
            return
        self.rpc_summary_var.set("正在检测 RPC 节点状态…")
        self._rpc_monitor_wake.set()

    def _rpc_monitor_loop(self) -> None:
        while not self._rpc_monitor_stop.is_set():
            woken = self._rpc_monitor_wake.wait(timeout=RPC_HEALTH_INTERVAL)
            self._rpc_monitor_wake.clear()
            if self._rpc_monitor_stop.is_set():
                break
            if woken and self._rpc_health_checking:
                continue
            if self._rpc_health_checking or self._rpc_discovering:
                continue
            nodes = list(self._rpc_nodes)
            if not nodes:
                continue
            self._rpc_health_checking = True
            try:
                results = self._probe_node_health(nodes)
            except Exception:
                results = []
            finally:
                self._rpc_health_checking = False
            if results and not self._rpc_monitor_stop.is_set():
                self._queue.put(("rpc_health_ok", results))

    def _probe_node_health(
        self,
        nodes: Sequence[RpcNode],
    ) -> List[Tuple[str, Optional[RpcNode]]]:
        session = self._rpc_server_session
        local_endpoint = (
            format_endpoint(session.probe_host, session.config.port)
            if session is not None
            else ""
        )
        results: List[Tuple[str, Optional[RpcNode]]] = []
        remote: List[Tuple[str, str, int, str]] = []
        for node in nodes:
            if local_endpoint and node.endpoint == local_endpoint:
                # 本机 RPC 服务由本进程托管，直接看进程是否存活，不再发 HELLO 探测，
                # 避免服务日志被周期性连接/断开刷屏
                if session is not None and session.running:
                    results.append(
                        (
                            node.endpoint,
                            RpcNode(
                                endpoint=node.endpoint,
                                host=node.host,
                                port=node.port,
                                version=node.version,
                                flags=node.flags,
                                cache=node.cache,
                                latency_ms=node.latency_ms,
                                source=node.source,
                            ),
                        )
                    )
                else:
                    results.append((node.endpoint, None))
                continue
            remote.append((node.endpoint, node.host, node.port, node.source))
        if not remote:
            return results
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(remote)))) as pool:
            futures = {
                pool.submit(
                    probe_rpc_node, host, port, RPC_HEALTH_TIMEOUT, source
                ): endpoint
                for endpoint, host, port, source in remote
            }
            for fut in as_completed(futures):
                endpoint = futures[fut]
                try:
                    results.append((endpoint, fut.result()))
                except Exception:
                    results.append((endpoint, None))
        return results

    def _apply_rpc_health_results(
        self, results: Sequence[Tuple[str, Optional[RpcNode]]]
    ) -> None:
        if self._closing or self._rpc_discovering:
            return
        by_endpoint = {n.endpoint: n for n in self._rpc_nodes}
        now = time.monotonic()
        state_changed = False
        transitions: List[str] = []
        busy_endpoints: Set[str] = set()
        if self._infer_use_rpc and (self._infer_generating or self._infer_starting):
            busy_endpoints = {
                format_endpoint(h, p)
                for h, p in parse_endpoints(self._infer_rpc_endpoints)
            }
        for endpoint, fresh in results:
            node = by_endpoint.get(endpoint)
            if node is None:
                continue
            node.last_check = now
            if fresh is not None:
                was_online = node.online
                node.online = True
                node.failures = 0
                if fresh.version:
                    node.version = fresh.version
                node.cache = fresh.cache
                node.latency_ms = fresh.latency_ms
                if not was_online:
                    transitions.append(
                        f"RPC 节点恢复在线: {node.node_id or '?'}({node.endpoint})"
                    )
                    state_changed = True
            else:
                if endpoint in busy_endpoints:
                    # 聚合推理加载/生成期间节点忙于计算，HELLO 超时不代表离线
                    node.failures = 0
                    continue
                node.failures += 1
                if node.online and node.failures >= RPC_OFFLINE_THRESHOLD:
                    node.online = False
                    transitions.append(
                        f"RPC 节点离线: {node.node_id or '?'}({node.endpoint})"
                        f"（连续 {node.failures} 次探测失败）"
                    )
                    state_changed = True
        for line in transitions:
            self._append_rpc_log(line)
            self._append_infer_log(line)
        self._refresh_rpc_node_rows()
        self.rpc_summary_var.set(self._rpc_summary_text())
        self._update_aggregate_command()
        self._update_rpc_infer_states()
        if state_changed:
            self._sync_aggregate_inference()

    def _merge_rpc_nodes(self, nodes: Sequence[RpcNode]) -> None:
        existing = {n.endpoint: n for n in self._rpc_nodes}
        for node in nodes:
            old = existing.get(node.endpoint)
            if old is not None:
                node.enabled = old.enabled
            node.node_id = self._ensure_node_id(node.endpoint)
            existing[node.endpoint] = node
        self._rpc_nodes = sorted(existing.values(), key=lambda n: (n.host, n.port))
        self._save_rpc_node_config()
        self._render_rpc_nodes()

    def _on_rpc_tree_click(self, event: Any) -> None:
        if self.rpc_tree.identify_region(event.x, event.y) != "cell":
            return
        if self.rpc_tree.identify_column(event.x) != "#1":
            return
        iid = self.rpc_tree.identify_row(event.y)
        if not iid:
            return
        for node in self._rpc_nodes:
            if node.endpoint == iid:
                if node.node_id in self._aggregate_ids:
                    self._aggregate_ids.discard(node.node_id)
                    action = "移出聚合"
                else:
                    self._aggregate_ids.add(node.node_id)
                    action = "加入聚合"
                self._append_rpc_log(
                    f"{action}: {node.node_id}({node.endpoint})"
                )
                break
        self._save_rpc_node_config()
        self._render_rpc_nodes()
        return "break"

    def _set_all_rpc_nodes(self, enabled: bool) -> None:
        if enabled:
            self._aggregate_ids = {n.node_id for n in self._rpc_nodes if n.node_id}
        else:
            self._aggregate_ids = set()
        self._save_rpc_node_config()
        self._render_rpc_nodes()

    def _remove_rpc_nodes(self) -> None:
        selected = set(self.rpc_tree.selection())
        if not selected:
            return
        removed_ids = {
            n.node_id for n in self._rpc_nodes if n.endpoint in selected
        }
        self._rpc_nodes = [n for n in self._rpc_nodes if n.endpoint not in selected]
        self._aggregate_ids -= removed_ids
        self._save_rpc_node_config()
        self._render_rpc_nodes()

    def _clear_rpc_nodes(self) -> None:
        self._rpc_nodes = []
        self._aggregate_ids = set()
        self._save_rpc_node_config()
        self._render_rpc_nodes()

    # ---- 本机 RPC 服务启动与停止 ---------------------------------------

    def _browse_rpc_server(self) -> None:
        if self._rpc_server_session is not None or self._rpc_server_starting:
            return
        current = self.rpc_server_var.get().strip()
        initialdir = str(Path(current).parent) if current and Path(current).parent.exists() else "."
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择 ggml-rpc-server / rpc-server",
            initialdir=initialdir,
            filetypes=[("RPC 服务程序", "*.exe"), ("所有文件", "*.*")],
        )
        if path:
            self.rpc_server_var.set(path)

    def _rpc_server_config(self) -> RpcServerConfig:
        try:
            port = int(self.rpc_listen_port_var.get().strip())
        except ValueError as exc:
            raise ValueError("RPC 监听端口必须是整数") from exc
        if not 1 <= port <= 65535:
            raise ValueError("RPC 监听端口必须在 1-65535 之间")
        try:
            threads = int(self.rpc_threads_var.get().strip() or "0")
        except ValueError as exc:
            raise ValueError("CPU 线程数必须是整数") from exc
        extra = [p for p in re.split(r"[\s,;]+", self.rpc_extra_var.get().strip()) if p]
        return RpcServerConfig(
            server_path=self.rpc_server_var.get().strip(),
            host=self.rpc_bind_var.get().strip() or "0.0.0.0",
            port=port,
            cache=bool(self.rpc_cache_var.get()),
            threads=max(0, threads),
            extra_args=extra,
            startup_timeout=15.0,
        )

    def _start_rpc_server(self) -> None:
        if self._rpc_server_session is not None or self._rpc_server_starting:
            return
        try:
            cfg = self._rpc_server_config()
        except ValueError as exc:
            messagebox.showwarning("参数错误", str(exc), parent=self.root)
            return
        if not cfg.server_path or not Path(cfg.server_path).is_file():
            messagebox.showwarning("缺少程序", "请选择有效的 ggml-rpc-server.exe / rpc-server.exe。", parent=self.root)
            return
        if cfg.host not in ("127.0.0.1", "localhost", "::1"):
            self._append_rpc_log(
                "安全提示：RPC 协议无认证与加密，绑定非回环地址仅限可信局域网使用。"
            )
        self._rpc_server_starting = True
        self._rpc_start_seq += 1
        seq = self._rpc_start_seq
        self.rpc_server_status_var.set("正在启动本机 RPC 服务…")
        self._append_rpc_log("启动本机 RPC 服务: " + cfg.command_line)
        self._update_rpc_infer_states()
        threading.Thread(
            target=self._rpc_server_worker, args=(cfg, seq), name="rpc-server-start", daemon=True
        ).start()

    def _rpc_server_worker(self, cfg: RpcServerConfig, seq: int) -> None:
        session = RpcServerSession(
            cfg,
            log=lambda m: self._queue.put(("rpc_srv_log", m)),
            status=lambda m: self._queue.put(("rpc_srv_status", m)),
        )
        try:
            node = session.start()
            if seq != self._rpc_start_seq or self._closing:
                try:
                    session.stop()
                except Exception:
                    pass
                return
            self._queue.put(("rpc_srv_ok", node, session, seq))
        except Exception as exc:  # noqa: BLE001
            try:
                session.stop()
            except Exception:
                pass
            if seq != self._rpc_start_seq or self._closing:
                return
            self._queue.put(("rpc_srv_err", str(exc), traceback.format_exc(), seq))

    def _on_rpc_server_ok(
        self, node: RpcNode, session: Optional[RpcServerSession] = None, seq: Optional[int] = None
    ) -> None:
        if seq is not None and seq != self._rpc_start_seq:
            if session is not None:
                try:
                    session.stop()
                except Exception:
                    pass
            return
        self._rpc_server_starting = False
        if session is not None:
            self._rpc_server_session = session
        self._merge_rpc_nodes([node])
        self.rpc_server_status_var.set(f"本机 RPC 服务运行中: {node.label}")
        self._append_rpc_log(
            f"本机 RPC 服务已就绪: {node.label}（可在节点列表勾选「聚合」加入聚合）"
        )
        self._update_rpc_infer_states()

    def _on_rpc_server_err(self, message: str, tb: str, seq: Optional[int] = None) -> None:
        if seq is not None and seq != self._rpc_start_seq:
            return
        self._rpc_server_starting = False
        self.rpc_server_status_var.set("本机 RPC 服务启动失败")
        self._append_rpc_log("本机 RPC 服务启动失败: " + message)
        if tb:
            for line in tb.splitlines()[-6:]:
                self._append_rpc_log("    " + line)
        self._update_rpc_infer_states()
        messagebox.showerror("RPC 服务启动失败", message, parent=self.root)

    def _stop_rpc_server(self) -> None:
        self._rpc_server_starting = False
        self._rpc_start_seq += 1
        session = self._rpc_server_session
        self._rpc_server_session = None
        if session is not None:
            endpoint = format_endpoint(session.probe_host, session.config.port)
            removed_ids = {
                n.node_id for n in self._rpc_nodes if n.endpoint == endpoint
            }
            self._rpc_nodes = [n for n in self._rpc_nodes if n.endpoint != endpoint]
            self._aggregate_ids -= removed_ids
            self._save_rpc_node_config()
            self._render_rpc_nodes()
            threading.Thread(target=session.stop, name="rpc-server-stop", daemon=True).start()
        self.rpc_server_status_var.set("本机 RPC 服务未运行")
        self._update_rpc_infer_states()

    def _start_rpc_discover(self) -> None:
        if self._rpc_discovering or self._detecting:
            return
        if self._rpc_server_session is not None or self._rpc_server_starting:
            return
        subnet_text = self.rpc_subnet_var.get().strip()
        subnets: Optional[List[str]]
        if self.rpc_no_scan_var.get():
            subnets = []
        else:
            subnets = None if not subnet_text else [
                s.strip() for s in re.split(r"[,;\s]+", subnet_text) if s.strip()
            ]
        ports: List[int] = []
        for part in re.split(r"[,;\s]+", self.rpc_port_var.get()):
            if part.strip().isdigit() and 1 <= int(part) <= 65535:
                ports.append(int(part))
        ports = ports or [DEFAULT_RPC_PORT]
        hosts = [s.strip() for s in re.split(r"[,;\s]+", self.rpc_hosts_var.get()) if s.strip()]
        self._rpc_discovering = True
        self.rpc_summary_var.set("正在扫描 RPC 节点…")
        scope = "仅手工主机/清单" if self.rpc_no_scan_var.get() else (
            f"子网 {subnet_text}" if subnet_text else "自动本机网段"
        )
        self._append_rpc_log(
            f"开始发现 RPC 节点（{scope}），端口 {','.join(str(p) for p in ports)}（跳过本机地址）"
        )
        self._update_rpc_infer_states()
        self._rpc_discover_thread = threading.Thread(
            target=self._rpc_discover_worker,
            args=(subnets, ports, hosts),
            name="rpc-discover",
            daemon=True,
        )
        self._rpc_discover_thread.start()

    def _rpc_discover_worker(
        self, subnets: Optional[List[str]], ports: List[int], hosts: List[str]
    ) -> None:
        try:
            nodes = discover_rpc_nodes(
                subnets=subnets,
                ports=ports,
                hosts=hosts,
                timeout=0.45,
                progress=lambda done, total, found: self._queue.put(
                    ("rpc_progress", done, total, found)
                ),
            )
            self._queue.put(("rpc_discover_ok", nodes))
        except Exception as exc:  # noqa: BLE001
            self._queue.put(("rpc_discover_err", str(exc)))

    def _add_rpc_node(self) -> None:
        if self._rpc_discovering or self._detecting:
            return
        if self._rpc_server_session is not None or self._rpc_server_starting:
            return
        text = simpledialog.askstring(
            "添加 RPC 节点", "输入 host:port（例如 192.168.1.20:50052）：", parent=self.root
        )
        if not text:
            return
        ep = parse_endpoint(text)
        if ep is None:
            messagebox.showwarning("地址无效", "请输入 host[:port] 格式的节点地址。", parent=self.root)
            return
        node = probe_rpc_node(ep[0], ep[1], timeout=1.0, source="manual")
        if node is None:
            messagebox.showerror(
                "未检测到 RPC 节点",
                f"{ep[0]}:{ep[1]} 未响应 llama.cpp RPC HELLO 握手。\n"
                "请确认该主机已运行 ggml-rpc-server / rpc-server 且防火墙已放通端口。",
                parent=self.root,
            )
            return
        self._merge_rpc_nodes([node])
        self._append_rpc_log(f"已添加 RPC 节点: {node.label}")

    def _fallback_config(self) -> Optional[ServerConfig]:
        try:
            ctx = int(self.ctx_var.get().strip())
            kv = self.kv_var.get().strip().lower()
        except ValueError:
            ctx, kv = 262144, "q8_0"
        if kv not in KV_TYPE_BYTES:
            kv = "q8_0"
        physical = self.hardware.physical_cores if self.hardware else max(1, os.cpu_count() or 1)
        logical = self.hardware.logical_cores if self.hardware else max(1, os.cpu_count() or 1)
        ngl = 99 if (self.hardware and self.hardware.gpu_usable) else 0
        return ServerConfig(
            ctx=ctx,
            ngl=ngl,
            kv_k=kv,
            kv_v=kv,
            batch=2048,
            ubatch=1024,
            threads=physical,
            threads_batch=logical,
            load_mode="mmap",
            fit_off=True,
            parallel=1,
        )

    def _update_aggregate_command(self) -> None:
        cfg = self._cfg or self._fallback_config()
        if cfg is None:
            return
        server = self.server_var.get().strip() or (self.hardware.server_path if self.hardware else "")
        model = self.model_var.get().strip() or (self.model_info.path if self.model_info else "")
        if not server or not model:
            return
        agg_cfg = ServerConfig(**{**cfg.__dict__, "rpc": self._selected_rpc_endpoints()})
        self._aggregate_cmd = build_command(server, model, agg_cfg)
        local_cfg = ServerConfig(**{**cfg.__dict__, "rpc": ""})
        self._local_cmd_text = build_command(server, model, local_cfg)
        self._set_text_widget(self.agg_text, self._aggregate_cmd)
        self._set_text_widget(self.local_cmd_text, self._local_cmd_text)
        self._update_output_buttons()

    # ---- 模型推理 -------------------------------------------------------

    def _infer_sampling(self) -> Dict[str, Any]:
        def parse_float(name: str, text: str, default: float) -> float:
            try:
                return float(str(text).strip())
            except ValueError:
                return default

        def parse_int(name: str, text: str, default: int) -> int:
            try:
                return max(1, int(str(text).strip()))
            except ValueError:
                return default

        return {
            "temperature": parse_float("温度", self.temp_var.get(), 0.7),
            "top_p": parse_float("top_p", self.top_p_var.get(), 0.9),
            "max_tokens": parse_int("max_tokens", self.max_tokens_var.get(), 512),
        }

    def _load_ini_config(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="加载模型预设 INI",
            initialdir=self._last_ini_dir or None,
            filetypes=[("INI 配置", "*.ini"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            cfg, _, _ = config_from_ini(
                path,
                self.section_var.get().strip(),
                self.model_var.get().strip(),
                self.server_var.get().strip(),
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("加载失败", str(exc), parent=self.root)
            return
        self._loaded_ini_path = path
        self._last_ini_dir = str(Path(path).parent)
        self._cfg = cfg
        if self.model_info is not None:
            section = self.section_var.get().strip() or default_section_name(self.model_info.path)
            self.section_var.set(section)
            self._ini_text = build_ini_section(section, cfg, self.model_info)
            self._set_text_widget(self.ini_text, self._ini_text)
        server = self.server_var.get().strip()
        model = self.model_var.get().strip()
        if server and model:
            self._cmd_text = build_command(server, model, cfg)
            self._set_text_widget(self.cmd_text, self._cmd_text)
        self._update_aggregate_command()
        self._append_log(f"已从 {path} 加载预设配置，可直接聚合启动推理。")

    def _goto_rpc_tab(self) -> None:
        try:
            self.main_nb.select(self.rpc_tab)
        except Exception:
            pass

    def _goto_infer_and_start(self) -> None:
        try:
            self.main_nb.select(self.infer_tab)
        except Exception:
            pass
        self._start_aggregate_inference()

    def _start_local_inference(self) -> None:
        """只启动本地推理服务，不附加 --rpc。"""
        self._start_inference(use_rpc=False)

    def _start_aggregate_inference(self) -> None:
        """使用已选节点 ID 中在线的节点启动聚合推理。"""
        self._start_inference(use_rpc=True)

    def _cancel_aggregate_restart_job(self) -> None:
        job = self._aggregate_restart_job
        self._aggregate_restart_job = None
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass

    def _schedule_aggregate_adjustment(self, delay_ms: int = 700) -> None:
        if self._closing or self._aggregate_restart_job is not None:
            return
        try:
            self._aggregate_restart_job = self.root.after(
                delay_ms, self._apply_aggregate_adjustment
            )
        except Exception:
            self._aggregate_restart_job = None

    def _sync_aggregate_inference(self) -> None:
        """按已选节点 ID 的在线状态动态调整聚合推理服务。"""
        if self._closing:
            return
        running = self._infer_session is not None
        if not self._infer_use_rpc and (running or self._infer_starting):
            return  # 本地推理不受 RPC 节点状态影响
        target = self._selected_rpc_endpoints()
        if running:
            if target == self._infer_rpc_endpoints:
                if self._aggregate_pending and target == self._infer_rpc_endpoints:
                    self._aggregate_pending = False
                return
            if self._infer_generating and not target:
                if not self._aggregate_pending:
                    self._aggregate_pending = True
                    self._append_infer_log(
                        "已选聚合节点当前均离线，等待当前生成结束后再停止聚合推理。"
                    )
                    self.infer_status_var.set(
                        "聚合推理：已选节点暂不可用，待当前生成结束后调整"
                    )
                return
            if not target:
                has_selected = bool(self._aggregate_ids)
                self._aggregate_auto_resume = has_selected
                self._aggregate_pending = False
                self._cancel_aggregate_restart_job()
                self._append_infer_log(
                    "已选聚合节点无在线节点，停止当前聚合推理服务。"
                )
                self._append_chat("--- 已选聚合节点均离线或已移除，聚合推理已自动停止 ---\n")
                self._stop_inference(auto=True, keep_status=True)
                if has_selected:
                    self.infer_status_var.set(
                        "聚合推理已停止：已选 RPC 节点离线，等待恢复后自动重启"
                    )
                else:
                    self.infer_status_var.set("聚合推理已停止：未配置聚合节点 ID")
                self._update_rpc_infer_states()
                return
            if self._infer_generating:
                if not self._aggregate_pending:
                    self._aggregate_pending = True
                    self._append_infer_log(
                        "已选节点在线状态变化，当前生成结束后按最新在线节点重启聚合推理。"
                    )
                    self.infer_status_var.set(
                        f"聚合推理：节点状态变化，待生成结束后调整（在线 {len(parse_endpoints(target))} 节点）"
                    )
                return
            self._aggregate_auto_resume = True
            if self._aggregate_restart_job is None:
                self._append_infer_log(
                    f"已选节点在线状态变化：聚合推理将按最新在线节点重启（{target}）。"
                )
                self.infer_status_var.set("聚合推理：节点状态变化，正在按最新在线节点调整…")
                self._schedule_aggregate_adjustment()
            return
        if self._infer_starting:
            return  # 启动完成后 _on_infer_start_ok 会再次同步
        if self._aggregate_auto_resume and target:
            self._schedule_aggregate_adjustment()

    def _apply_aggregate_adjustment(self) -> None:
        self._aggregate_restart_job = None
        if self._closing:
            return
        target = self._selected_rpc_endpoints()
        if not target:
            if self._aggregate_auto_resume and self._aggregate_ids:
                self.infer_status_var.set("聚合推理：等待已选 RPC 节点上线…")
            self._update_rpc_infer_states()
            return
        if self._infer_generating:
            self._aggregate_pending = True
            return
        if self._infer_session is None and not self._infer_starting:
            if self._aggregate_auto_resume:
                self._append_infer_log(f"已选 RPC 节点在线，自动启动聚合推理：{target}")
                self._start_inference(use_rpc=True, auto=True)
            return
        if not self._infer_use_rpc or self._infer_starting:
            return
        if target == self._infer_rpc_endpoints:
            return
        old = self._infer_session
        self._infer_session = None
        self._infer_rpc_endpoints = ""
        self._infer_rpc_ids = ""
        self._infer_cancel_requested = True
        self._aggregate_auto_resume = True
        self._infer_starting = True
        self._infer_auto = True
        ids_text = ",".join(n.node_id for n in self._online_aggregate_nodes())
        self.infer_status_var.set(
            f"聚合推理：正在按最新节点重启（ID: {ids_text}，{len(parse_endpoints(target))} 节点）…"
        )
        self._append_chat(
            f"--- 已选节点状态变化，按最新在线节点重启聚合推理（ID: {ids_text}）：{target} ---\n"
        )
        self._update_rpc_infer_states()
        threading.Thread(
            target=self._restart_aggregate_worker,
            args=(old,),
            name="infer-adjust",
            daemon=True,
        ).start()

    def _restart_aggregate_worker(self, old: Optional[InferenceSession]) -> None:
        try:
            if old is not None:
                old.stop()
        except Exception:
            pass
        self._queue.put(("infer_adjust_ready",))

    def _on_infer_adjust_ready(self) -> None:
        self._infer_starting = False
        if self._closing or not self._aggregate_auto_resume:
            self._update_rpc_infer_states()
            return
        if not self._selected_rpc_endpoints():
            self._aggregate_auto_resume = bool(self._aggregate_ids)
            self.infer_status_var.set(
                "聚合推理：等待已选 RPC 节点上线…"
                if self._aggregate_auto_resume
                else "聚合推理已停止：未配置聚合节点 ID"
            )
            self._update_rpc_infer_states()
            return
        self._start_inference(use_rpc=True, auto=True)

    def _start_inference(self, use_rpc: bool = True, auto: bool = False) -> None:
        if self._infer_session is not None or self._infer_starting:
            return
        server = self.server_var.get().strip()
        model = self.model_var.get().strip()
        if not server or not Path(server).is_file():
            messagebox.showwarning("缺少程序", "请选择有效的 llama-server 可执行文件。", parent=self.root)
            return
        if not model or not Path(model).is_file():
            messagebox.showwarning("缺少模型", "请选择有效的 GGUF 模型文件。", parent=self.root)
            return
        cfg = self._cfg or self._fallback_config()
        if cfg is None:
            return
        eps = self._selected_rpc_endpoints() if use_rpc else ""
        ids_text = (
            ",".join(n.node_id for n in self._online_aggregate_nodes()) if use_rpc else ""
        )
        if not auto:
            self._aggregate_auto_resume = False
            self._aggregate_pending = False
            self._cancel_aggregate_restart_job()
        if use_rpc and not eps:
            if auto:
                self.infer_status_var.set(
                    "聚合推理：等待已选 RPC 节点上线…"
                    if self._aggregate_ids
                    else "聚合推理未启动：未配置聚合节点 ID"
                )
                self._update_rpc_infer_states()
                return
            offline = [
                n for n in self._aggregate_nodes() if not n.online
            ]
            if offline:
                messagebox.showwarning(
                    "RPC 节点离线",
                    "已选聚合节点当前均离线：\n"
                    + "\n".join(f"{n.node_id}  {n.endpoint}" for n in offline)
                    + "\n\n请等待节点恢复或点击「刷新状态」；\n也可以使用「本地推理」仅启动本地服务。",
                    parent=self.root,
                )
                return
            if self._aggregate_ids:
                available = sorted(set(self._rpc_node_ids.values()))
                messagebox.showwarning(
                    "聚合节点未匹配",
                    "已配置的聚合节点 ID 未匹配到当前节点：\n"
                    + ", ".join(sorted(self._aggregate_ids))
                    + "\n\n请先在 RPC 页发现/添加节点，或在推理页重新填写聚合节点 ID。\n"
                    "可用 ID：" + (", ".join(available) if available else "（暂无）"),
                    parent=self.root,
                )
                return
            if messagebox.askyesno(
                "未配置聚合节点 ID",
                "当前没有配置聚合节点 ID。\n"
                "请在“RPC 服务与节点发现”页勾选节点的「聚合」列，\n"
                "或在“模型推理”页输入“聚合节点 ID”并点击“应用 ID”。\n\n是否前往 RPC 界面？",
                parent=self.root,
            ):
                self._goto_rpc_tab()
            return
        cfg = ServerConfig(**{**cfg.__dict__, "rpc": eps})
        if use_rpc:
            excluded = [
                n for n in self._aggregate_nodes() if not n.online
            ]
            if excluded:
                self._append_infer_log(
                    "已自动剔除离线的已选节点: "
                    + ", ".join(f"{n.node_id}({n.endpoint})" for n in excluded)
                )
            if auto:
                self._append_infer_log(
                    f"自动按已选节点 ID 启动聚合推理：{ids_text}"
                )
        if self._cfg is None:
            self._append_log("未进行自动调优，将按当前界面参数直接启动推理服务。")
        try:
            port = int(self.infer_port_var.get().strip())
        except ValueError:
            port = 8080
        if not 1 <= port <= 65535:
            messagebox.showwarning(
                "端口无效", "推理服务端口必须在 1-65535 之间。", parent=self.root
            )
            return
        self._infer_use_rpc = bool(use_rpc)
        self._infer_rpc_endpoints = eps
        self._infer_rpc_ids = ids_text
        self._infer_auto = bool(auto)
        self._infer_starting = True
        self._infer_cancel_requested = False
        mode = "聚合推理" if use_rpc else "本地推理"
        self.infer_status_var.set(
            (
                f"正在启动{mode}服务（ID: {ids_text}，RPC: {eps}）…"
                if use_rpc
                else "正在启动本地推理服务（不附加 RPC）…"
            )
        )
        self._append_chat(
            f"\n--- 启动{mode}服务（"
            + (f"节点 ID: {ids_text}，RPC: {eps}" if use_rpc else "无 RPC，仅本地")
            + "） ---\n",
        )
        self._update_rpc_infer_states()
        try:
            startup_timeout = max(600.0, float(self.startup_timeout_var.get() or 600))
        except ValueError:
            startup_timeout = 600.0
        try:
            request_timeout = max(600.0, float(self.request_timeout_var.get() or 600))
        except ValueError:
            request_timeout = 600.0
        webui = bool(self.webui_var.get())
        self._infer_thread = threading.Thread(
            target=self._infer_start_worker,
            args=(
                cfg, server, model, port, startup_timeout, request_timeout, webui
            ),
            name="infer-start",
            daemon=True,
        )
        self._infer_thread.start()

    def _infer_start_worker(
        self,
        cfg: ServerConfig,
        server_path: str,
        model_path: str,
        port: int,
        startup_timeout: float,
        request_timeout: float,
        webui: bool,
    ) -> None:
        try:
            icfg = InferenceConfig(
                server_path=server_path,
                model_path=model_path,
                cfg_args=ServerConfig(**{**cfg.__dict__, "rpc": ""}).to_cli_args(),
                rpc_endpoints=cfg.rpc,
                host="127.0.0.1",
                port=port,
                webui=webui,
                startup_timeout=startup_timeout,
                request_timeout=request_timeout,
            )
            session = InferenceSession(
                icfg,
                log=lambda m: self._queue.put(("infer_log", m)),
                status=lambda m: self._queue.put(("infer_status", m)),
            )
            if self._infer_cancel_requested:
                session.stop()
                self._queue.put(("infer_cancelled",))
                return
            info = session.start()
            if self._infer_cancel_requested:
                session.stop()
                self._queue.put(("infer_cancelled",))
                return
            self._infer_session = session
            self._queue.put(("infer_start_ok", info))
        except InferCancelled:
            self._queue.put(("infer_cancelled",))
        except Exception as exc:  # noqa: BLE001
            self._queue.put(("infer_start_err", str(exc)))

    def _on_infer_start_ok(self, info: Dict[str, Any]) -> None:
        self._infer_starting = False
        self._infer_auto = False
        mode = "聚合推理" if self._infer_use_rpc else "本地推理"
        if self._infer_use_rpc:
            id_part = f"（ID: {self._infer_rpc_ids}）" if self._infer_rpc_ids else ""
            extra = (
                f" | RPC {len(parse_endpoints(self._infer_rpc_endpoints))} 节点{id_part}"
            )
        else:
            extra = " | 无 RPC"
        self.infer_status_var.set(f"{mode}就绪 {info['url']}{extra}")
        self._append_chat(f"{mode}服务已就绪：{info['url']}{extra}\n")
        try:
            self.main_nb.select(self.infer_tab)
        except Exception:
            pass
        self._update_rpc_infer_states()
        if self._infer_use_rpc:
            self._sync_aggregate_inference()

    def _on_infer_start_err(self, message: str) -> None:
        auto = self._infer_auto
        self._infer_starting = False
        self._infer_auto = False
        if auto:
            self._aggregate_auto_resume = False
            self.infer_status_var.set("聚合推理自动重启失败")
            self._append_infer_log("聚合推理自动重启失败: " + message)
            self._append_chat("聚合推理自动重启失败：" + message + "\n")
            self._update_rpc_infer_states()
            return
        self.infer_status_var.set("推理服务启动失败")
        self._append_infer_log("启动失败: " + message)
        self._append_chat("推理服务启动失败：" + message + "\n")
        self._update_rpc_infer_states()
        messagebox.showerror("推理服务启动失败", message, parent=self.root)

    def _stop_inference(self, auto: bool = False, keep_status: bool = False) -> None:
        self._infer_cancel_requested = True
        self._infer_starting = False
        self._infer_auto = False
        if not auto:
            self._aggregate_auto_resume = False
            self._aggregate_pending = False
            self._cancel_aggregate_restart_job()
        session = self._infer_session
        self._infer_session = None
        if session is not None:
            threading.Thread(target=session.stop, name="infer-stop", daemon=True).start()
        if not keep_status:
            self._infer_rpc_endpoints = ""
            self._infer_rpc_ids = ""
        if not keep_status:
            self.infer_status_var.set("推理服务已停止" if session is not None else "推理服务未启动")
            self._append_chat("--- 推理服务已停止 ---\n")
        self._update_rpc_infer_states()

    def _open_webui(self) -> None:
        session = self._infer_session
        if session is None or self._infer_starting:
            return
        try:
            webbrowser.open(session.base_url)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("打开失败", str(exc), parent=self.root)

    def _send_chat(self) -> None:
        session = self._infer_session
        if session is None or self._infer_generating:
            return
        text = self.chat_input.get("1.0", tk.END).strip()
        if not text:
            return
        self.chat_input.delete("1.0", tk.END)
        self._append_chat(f"\n[你] {text}\n[助手] ")
        client = session.new_client()
        self._gen_stop_event = threading.Event()
        client.stop_event = self._gen_stop_event
        self._infer_generating = True
        self._update_rpc_infer_states()
        chat_mode = bool(self.chat_mode_var.get())
        stream = bool(self.stream_var.get())
        messages = list(self._chat_messages)
        if chat_mode:
            messages.append({"role": "user", "content": text})
        threading.Thread(
            target=self._chat_worker,
            args=(client, text, messages, self._infer_sampling(), chat_mode, stream),
            name="chat",
            daemon=True,
        ).start()

    def _chat_worker(
        self,
        client: Any,
        text: str,
        messages: List[Dict[str, str]],
        sampling: Dict[str, Any],
        chat_mode: bool,
        stream: bool,
    ) -> None:
        buf: List[str] = []

        def on_token(token: str) -> None:
            buf.append(token)
            self._queue.put(("infer_token", token))

        try:
            if chat_mode:
                result = client.chat(messages, stream=stream, on_token=on_token, **sampling)
            else:
                result = client.complete(text, stream=stream, on_token=on_token, **sampling)
            if chat_mode:
                reply = str(result.get("content") or result.get("reasoning_content") or "")
                self._chat_messages.append({"role": "user", "content": text})
                self._chat_messages.append({"role": "assistant", "content": reply})
            if isinstance(result, dict):
                result["_streamed"] = stream
            self._queue.put(("infer_done", result))
        except InferCancelled:
            if chat_mode:
                self._chat_messages.append({"role": "user", "content": text})
                self._chat_messages.append({"role": "assistant", "content": "".join(buf)})
            self._queue.put(("infer_done", {}))
        except Exception as exc:  # noqa: BLE001
            self._queue.put(("infer_err", str(exc)))

    def _stop_generation(self) -> None:
        if not self._infer_generating:
            return
        self._gen_stop_event.set()

    def _clear_chat(self) -> None:
        self._chat_messages = []
        for widget in (self.chat_display,):
            try:
                widget.configure(state=tk.NORMAL)
                widget.delete("1.0", tk.END)
                widget.configure(state=tk.DISABLED)
            except Exception:
                pass

    def _on_infer_done(self, result: Dict[str, Any]) -> None:
        self._infer_generating = False
        timings = result.get("timings") or {}
        bits: List[str] = []
        try:
            if timings.get("predicted_per_second"):
                bits.append(f"{float(timings['predicted_per_second']):.2f} t/s")
            if timings.get("prompt_per_second"):
                bits.append(f"预填充 {float(timings['prompt_per_second']):.1f} t/s")
            if timings.get("predicted_n"):
                bits.append(f"{int(timings['predicted_n'])} tokens")
        except Exception:
            pass
        if not result.get("_streamed"):
            text = str(result.get("content") or result.get("reasoning_content") or "")
            if text:
                self._append_chat(text)
        self._append_chat(" [" + " | ".join(bits) + "]\n" if bits else "\n")
        self._update_rpc_infer_states()
        if self._aggregate_pending:
            self._aggregate_pending = False
            self._sync_aggregate_inference()

    # ---- 输出操作 -------------------------------------------------------

    def _copy_command(self) -> None:
        if not self._cmd_text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._cmd_text)
        self._append_log("已复制启动命令到剪贴板。")

    def _copy_ini(self) -> None:
        if not self._ini_text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._ini_text)
        self._append_log("已复制预设 INI 到剪贴板。")

    def _copy_aggregate(self) -> None:
        if not self._aggregate_cmd:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._aggregate_cmd)
        self._append_log("已复制聚合启动命令到剪贴板。")

    def _copy_local_command(self) -> None:
        if not self._local_cmd_text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._local_cmd_text)
        self._append_log("已复制本地启动命令（无 --rpc）到剪贴板。")

    def _write_preset(self) -> None:
        if self._cfg is None or self.model_info is None:
            return
        section = self.section_var.get().strip()
        if not section:
            section = default_section_name(self.model_info.path)
            self.section_var.set(section)
        if any(ch in section for ch in "[]\r\n"):
            messagebox.showwarning(
                "分组名无效", "预设分组名不能包含方括号或换行。", parent=self.root
            )
            return

        initialdir = self._last_ini_dir or str(Path(self.model_info.path).parent)
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="写入模型预设",
            initialdir=initialdir,
            initialfile="model.ini",
            defaultextension=".ini",
            filetypes=[("INI 配置", "*.ini"), ("所有文件", "*.*")],
        )
        if not path:
            return
        if Path(path).exists():
            try:
                existing = Path(path).read_text(encoding="utf-8-sig", errors="replace")
                if any(
                    line.strip().lower() == f"[{section}]".lower()
                    for line in existing.splitlines()
                ):
                    if not messagebox.askyesno(
                        "确认覆盖分组",
                        f"文件中已存在 [{section}]，是否替换该分组？\n其他模型分组会保留。",
                        parent=self.root,
                    ):
                        return
            except Exception:
                pass

        content = build_ini_section(section, self._cfg, self.model_info)
        try:
            update_ini_section(path, section, content)
        except Exception as exc:  # noqa: BLE001
            self._append_log("写入预设失败: " + str(exc))
            messagebox.showerror("写入失败", str(exc), parent=self.root)
            return
        self._last_ini_dir = str(Path(path).parent)
        self._append_log(f"已写入预设: {path} [{section}]")
        messagebox.showinfo(
            "写入成功",
            f"已写入 [{section}] 到：\n{path}\n其他分组保持不变。",
            parent=self.root,
        )

    # ---- 事件循环 -------------------------------------------------------

    def _poll_queue(self) -> None:
        if self._closing:
            return
        try:
            while True:
                message = self._queue.get_nowait()
                kind = message[0] if message else ""
                if kind == "log":
                    self._append_log(str(message[1]))
                elif kind == "status":
                    self.status_var.set(str(message[1]))
                elif kind == "result":
                    self._add_result(message[1])
                elif kind == "detect_ok":
                    self._on_detect_ok(*message[1:])
                elif kind == "detect_err":
                    self._on_detect_err(*message[1:])
                elif kind == "tune_ok":
                    self._on_tune_ok(message[1])
                elif kind == "tune_cancel":
                    self._on_tune_cancel()
                elif kind == "tune_err":
                    self._on_tune_err(message[1], message[2])
                elif kind == "rpc_progress":
                    done, total, found = message[1], message[2], message[3]
                    self.rpc_summary_var.set(
                        f"正在扫描 RPC 节点… 已探测 {done}/{total}，发现 {found} 个"
                    )
                elif kind == "rpc_health_ok":
                    self._apply_rpc_health_results(message[1])
                elif kind == "rpc_discover_ok":
                    self._rpc_discovering = False
                    nodes = message[1]
                    self._merge_rpc_nodes(nodes)
                    self._append_rpc_log(f"RPC 节点发现完成，共 {len(nodes)} 个。")
                    self._update_rpc_infer_states()
                elif kind == "rpc_discover_err":
                    self._rpc_discovering = False
                    self.rpc_summary_var.set("RPC 节点发现失败")
                    self._append_rpc_log("RPC 节点发现失败: " + str(message[1]))
                    self._update_rpc_infer_states()
                elif kind == "rpc_srv_log":
                    self._append_rpc_log(str(message[1]))
                elif kind == "rpc_srv_status":
                    self.rpc_server_status_var.set(str(message[1]))
                elif kind == "rpc_srv_ok":
                    self._on_rpc_server_ok(*message[1:])
                elif kind == "rpc_srv_err":
                    self._on_rpc_server_err(*message[1:])
                elif kind == "infer_log":
                    self._append_infer_log(str(message[1]))
                elif kind == "infer_status":
                    self.infer_status_var.set(str(message[1]))
                elif kind == "infer_start_ok":
                    self._on_infer_start_ok(message[1])
                elif kind == "infer_start_err":
                    self._on_infer_start_err(str(message[1]))
                elif kind == "infer_cancelled":
                    self._infer_starting = False
                    self._infer_auto = False
                    self._append_chat("--- 已取消启动推理服务 ---\n")
                    self._update_rpc_infer_states()
                elif kind == "infer_adjust_ready":
                    self._on_infer_adjust_ready()
                elif kind == "infer_token":
                    self._append_chat(str(message[1]))
                elif kind == "infer_done":
                    self._on_infer_done(message[1])
                elif kind == "infer_err":
                    self._infer_generating = False
                    self._append_chat("\n[推理失败] " + str(message[1]) + "\n")
                    self._update_rpc_infer_states()
                    if self._aggregate_pending:
                        self._aggregate_pending = False
                        self._sync_aggregate_inference()
        except queue.Empty:
            pass
        except Exception:
            traceback.print_exc()
        finally:
            if not self._closing:
                try:
                    self.root.after(100, self._poll_queue)
                except Exception:
                    pass

    def _on_close(self) -> None:
        if self._running:
            if not messagebox.askyesno(
                "退出确认",
                "自动调优正在进行，退出会终止当前的测试服务器。确定退出吗？",
                parent=self.root,
            ):
                return
        if self._infer_session is not None or self._infer_starting:
            if not messagebox.askyesno(
                "退出确认",
                "推理服务正在运行，退出会终止该服务。确定退出吗？",
                parent=self.root,
            ):
                return
        if self._rpc_server_session is not None or self._rpc_server_starting:
            if not messagebox.askyesno(
                "退出确认",
                "本机 RPC 服务正在运行，退出会终止该服务。确定退出吗？",
                parent=self.root,
            ):
                return
        self._closing = True
        self._infer_cancel_requested = True
        self._rpc_monitor_stop.set()
        self._rpc_monitor_wake.set()
        self._cancel_aggregate_restart_job()
        if self._rpc_server_session is not None:
            try:
                self._rpc_server_session.stop()
                self._rpc_server_session = None
            except Exception:
                pass
        try:
            if self._tuner is not None:
                self._tuner.cancel()
        except Exception:
            pass
        try:
            if self._infer_session is not None:
                self._infer_session.stop()
                self._infer_session = None
        except Exception:
            pass
        deadline = time.time() + 3.0
        while time.time() < deadline and self._tune_thread is not None and self._tune_thread.is_alive():
            try:
                self.root.update()
            except Exception:
                break
            time.sleep(0.05)
        try:
            self.root.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="llama.cpp 自动调优器：按模型/上下文/硬件自动跑分并生成配置，"
        "支持 RPC 节点自动发现、聚合启动与模型推理。"
    )
    parser.add_argument("--cli", action="store_true", help="使用命令行模式，不打开界面")
    parser.add_argument("--model", help="GGUF 模型路径")
    parser.add_argument("--server", help="llama-server.exe 路径")
    parser.add_argument("--ctx", type=int, default=262144, help="上下文长度")
    parser.add_argument("--kv", choices=KV_CHOICES, default="q8_0", help="KV 缓存精度")
    parser.add_argument(
        "--target",
        choices=list(TARGET_LABELS.keys()),
        default="balanced",
        help="调优目标",
    )
    parser.add_argument("--safety-mb", type=int, default=384, help="显存安全余量 MiB")
    parser.add_argument("--prefill-tokens", type=int, default=2048, help="预填充测试 token")
    parser.add_argument("--gen-tokens", type=int, default=96, help="生成测试 token")
    parser.add_argument("--repeats", type=int, default=2, help="基准重复次数")
    parser.add_argument("--quick", action="store_true", help="关闭深度调优")
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="服务器启动超时秒数")
    parser.add_argument("--request-timeout", type=float, default=600.0, help="请求超时秒数")
    parser.add_argument("--batch", type=int, default=2048, help="batch 大小")
    parser.add_argument("--write-ini", help="把结果写入指定 INI 文件")
    parser.add_argument("--section", help="预设 INI 分组名")

    rpc_group = parser.add_argument_group("RPC 节点发现与聚合")
    rpc_group.add_argument("--rpc", default="", help="RPC 端点列表 host:port[,host:port...]，聚合启动")
    rpc_group.add_argument("--auto-rpc", action="store_true", help="自动发现并聚合全部可用 RPC 节点")
    rpc_group.add_argument("--discover-rpc", action="store_true", help="仅发现并列出 RPC 节点后退出")
    rpc_group.add_argument("--rpc-subnet", help="扫描的 CIDR 子网，逗号分隔；默认自动本机 /24")
    rpc_group.add_argument("--rpc-port", default=str(DEFAULT_RPC_PORT), help="扫描端口，逗号分隔")
    rpc_group.add_argument("--rpc-hosts", help="额外探测的主机列表 host[:port]")
    rpc_group.add_argument("--rpc-file", help=f"RPC 节点清单文件（默认 {NODES_FILE}）")
    rpc_group.add_argument("--rpc-timeout", type=float, default=0.45, help="RPC 握手探测超时秒数")
    rpc_group.add_argument("--no-scan-subnet", action="store_true", help="不扫描局域网子网，仅探测指定主机")

    infer_group = parser.add_argument_group("模型推理")
    infer_group.add_argument("--infer", action="store_true", help="启动常驻推理服务并进入推理")
    infer_group.add_argument("--load-ini", help="从模型预设 INI 加载配置，跳过调优直接启动")
    infer_group.add_argument("--prompt", help="单次推理提示词（配合 --infer）")
    infer_group.add_argument("--chat", action="store_true", help="单次提示使用 /v1/chat/completions 对话接口")
    infer_group.add_argument("--host", default="127.0.0.1", help="推理服务监听地址")
    infer_group.add_argument("--port", type=int, default=8080, help="推理服务 HTTP 端口（0 表示自动分配）")
    infer_group.add_argument("--temp", type=float, default=0.7, help="推理温度")
    infer_group.add_argument("--top-p", type=float, default=0.9, help="推理 top_p")
    infer_group.add_argument("--max-tokens", type=int, default=512, help="最大生成 token 数")
    infer_group.add_argument("--no-webui", action="store_true", help="关闭 llama-server 内置 WebUI")
    return parser


def _hide_own_console() -> None:
    """双击启动图形界面时隐藏本进程独占的控制台窗口；从终端启动时保留终端输出。"""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        buf = (ctypes.c_uint32 * 8)()
        count = kernel32.GetConsoleProcessList(buf, 8)
        if 0 < count <= 1:
            hwnd = kernel32.GetConsoleWindow()
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 0)  # SW_HIDE
    except Exception:
        pass


def _setup_cli_console(allocate: bool) -> None:
    """便携窗口版 exe 带命令行参数启动时，附加/接管控制台以便输出日志。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        import msvcrt

        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.restype = ctypes.c_void_p
        kernel32.GetFileType.argtypes = [ctypes.c_void_p]
        kernel32.GetFileType.restype = ctypes.c_uint32
        kernel32.AttachConsole.argtypes = [ctypes.c_uint32]
        kernel32.AttachConsole.restype = ctypes.c_int
        kernel32.AllocConsole.restype = ctypes.c_int

        attached = bool(kernel32.AttachConsole(0xFFFFFFFF))  # ATTACH_PARENT_PROCESS
        if not attached:
            if not allocate:
                return
            kernel32.AllocConsole()
        invalid = ctypes.c_void_p(-1).value

        def wrap(std_id: int, mode: str, fallback: str):
            handle = kernel32.GetStdHandle(std_id)
            if handle not in (0, None, invalid) and kernel32.GetFileType(handle) != 0:
                try:
                    flags = os.O_WRONLY if "w" in mode else os.O_RDONLY
                    fd = msvcrt.open_osfhandle(int(handle), flags)
                    return os.fdopen(
                        fd, mode, encoding="utf-8", errors="replace", buffering=1
                    )
                except Exception:
                    pass
            try:
                return open(fallback, mode, encoding="utf-8", errors="replace", buffering=1)
            except Exception:
                return None

        out = wrap(-11, "w", "CONOUT$")  # STD_OUTPUT_HANDLE
        err = wrap(-12, "w", "CONOUT$")  # STD_ERROR_HANDLE
        if out is not None:
            sys.stdout = out
        if err is not None:
            sys.stderr = err
        if attached:
            inp = wrap(-10, "r", "CONIN$")  # STD_INPUT_HANDLE
            if inp is not None:
                sys.stdin = inp
    except Exception:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if (
        getattr(sys, "frozen", False)
        and os.name == "nt"
        and raw_args
    ):
        _setup_cli_console(allocate="--cli" in raw_args)
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cli:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        return run_cli(args)

    _hide_own_console()

    if not TK_AVAILABLE:
        print(
            "当前 Python 没有 tkinter，无法打开界面。\n"
            "可以改用命令行模式：llama_autotune.py --cli --model ... --server ..."
        )
        return 2

    root = tk.Tk()
    try:
        root.minsize(1180, 840)
        try:
            screen_w = root.winfo_screenwidth()
            screen_h = root.winfo_screenheight()
            width = min(1340, max(1180, screen_w - 80))
            height = min(1020, max(860, screen_h - 100))
            x = max(0, (screen_w - width) // 2)
            y = max(0, (screen_h - height) // 2)
            root.geometry(f"{width}x{height}+{x}+{y}")
        except Exception:
            root.geometry("1340x1020")
        TunerApp(root)
        root.mainloop()
    except Exception as exc:  # noqa: BLE001
        try:
            messagebox.showerror(APP_NAME, f"界面启动失败:\n{exc}")
        except Exception:
            print(f"界面启动失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
