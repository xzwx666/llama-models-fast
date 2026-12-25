#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 xzwx666
"""
llama.cpp RPC 节点自动发现与聚合
==============================
通过 ggml-rpc 的 HELLO 握手帧识别局域网内的 rpc-server / ggml-rpc-server 节点，
并将多个端点聚合成 llama-server 的 --rpc 参数列表。

协议参考（llama.cpp ggml/src/ggml-rpc/ggml-rpc.cpp）：
    请求 : | cmd(1B)=14 | size(8B, LE) | conn_caps(size B) |
    响应 : | size(8B, LE) | major(1B) | minor(1B) | patch(1B) | flags(1B) | conn_caps |

仅使用 Python 标准库。RPC 协议无认证和加密，请仅在可信网络内使用。
"""

from __future__ import annotations

import ipaddress
import os
import shlex
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

DEFAULT_RPC_PORT = 50052
RPC_CMD_HELLO = 14
RPC_MAX_SERVERS = 16  # GGML_RPC_MAX_SERVERS
NODES_FILE = "rpc_nodes.txt"
MAX_SUBNET_HOSTS = 4096
MAX_DISCOVERY_TARGETS = 8192


def app_base_dir() -> Path:
    """程序资源/配置所在目录：源码模式为脚本目录，PyInstaller 单文件为 exe 所在目录。"""
    if getattr(sys, "frozen", False):
        try:
            return Path(sys.executable).resolve().parent
        except OSError:
            pass
    return Path(__file__).resolve().parent

# 优先尝试当前 llama.cpp 的 RPC_CONN_CAPS_SIZE=24，再兼容旧版/其他实现的长度。
_HELLO_CAPS_SIZES = (24, 0, 8, 16, 4, 32, 1, 2)


@dataclass
class RpcNode:
    endpoint: str
    host: str
    port: int
    version: str = ""
    flags: int = 0
    cache: bool = False
    latency_ms: float = 0.0
    source: str = "scan"
    node_id: str = ""
    enabled: bool = True
    online: bool = True
    failures: int = 0
    last_check: float = 0.0

    @property
    def label(self) -> str:
        bits = []
        if self.node_id:
            bits.append(f"ID={self.node_id}")
        bits.append(self.endpoint)
        if self.version:
            bits.append(f"v{self.version}")
        if self.cache:
            bits.append("cache")
        if self.latency_ms > 0:
            bits.append(f"{self.latency_ms:.0f}ms")
        return " | ".join(bits)


def parse_endpoint(text: str, default_port: int = DEFAULT_RPC_PORT) -> Optional[Tuple[str, int]]:
    """解析 host[:port] 或 IPv6 [addr]:port；失败返回 None。"""
    raw = str(text or "").strip()
    if not raw or raw.startswith("#"):
        return None
    if raw.startswith("["):
        close = raw.find("]")
        if close < 0:
            return None
        host = raw[1:close].strip()
        rest = raw[close + 1 :].strip()
        if rest.startswith(":"):
            rest = rest[1:]
        port = default_port
        if rest:
            try:
                port = int(rest)
            except ValueError:
                return None
        return (host, port) if host and 1 <= port <= 65535 else None
    if raw.count(":") == 1:
        host, port_s = raw.rsplit(":", 1)
        try:
            port = int(port_s.strip())
        except ValueError:
            return None
        return (host.strip(), port) if host.strip() and 1 <= port <= 65535 else None
    # 纯 IPv6 地址（不含端口）
    if raw.count(":") >= 2:
        return (raw, default_port)
    return (raw, default_port)


def format_endpoint(host: str, port: int) -> str:
    """格式化 host:port，IPv6 地址自动加方括号。"""
    h = str(host or "").strip()
    if ":" in h and not h.startswith("["):
        h = f"[{h}]"
    return f"{h}:{int(port)}"


def parse_endpoints(
    text: str, default_port: int = DEFAULT_RPC_PORT
) -> List[Tuple[str, int]]:
    """解析逗号/分号/空白分隔的多个 host[:port]。"""
    for sep in (",", ";", "\n", " "):
        text = text.replace(sep, " ")
    out: List[Tuple[str, int]] = []
    seen: Set[Tuple[str, int]] = set()
    for part in text.split():
        ep = parse_endpoint(part, default_port)
        if ep and ep not in seen:
            seen.add(ep)
            out.append(ep)
    return out


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    deadline = time.monotonic() + (sock.gettimeout() or 1.0)
    while len(buf) < n:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            sock.settimeout(remaining)
            chunk = sock.recv(n - len(buf))
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def probe_rpc_node(
    host: str,
    port: int = DEFAULT_RPC_PORT,
    timeout: float = 0.45,
    source: str = "scan",
) -> Optional[RpcNode]:
    """对单个 host:port 发送 HELLO 握手，确认是 llama.cpp RPC 节点。"""
    t0 = time.monotonic()
    for caps_size in _HELLO_CAPS_SIZES:
        try:
            with socket.create_connection((host, int(port)), timeout=timeout) as sock:
                sock.settimeout(max(0.2, timeout))
                request = struct.pack("<BQ", RPC_CMD_HELLO, caps_size) + (b"\x00" * caps_size)
                sock.sendall(request)
                head = _recv_exact(sock, 8)
                if head is None:
                    continue
                (resp_size,) = struct.unpack("<Q", head)
                # 响应结构固定为 4 字节版本/标志 + conn_caps
                if resp_size < 4 or resp_size > 64 or resp_size != 4 + caps_size:
                    continue
                body = _recv_exact(sock, resp_size)
                if body is None:
                    continue
                major, minor, patch, flags = body[:4]
                if not (1 <= major <= 32 and minor <= 128 and patch <= 128):
                    continue
                latency = (time.monotonic() - t0) * 1000.0
                return RpcNode(
                    endpoint=format_endpoint(host, port),
                    host=host,
                    port=int(port),
                    version=f"{major}.{minor}.{patch}",
                    flags=int(flags),
                    cache=bool(flags & 0x01),
                    latency_ms=round(latency, 1),
                    source=source,
                )
        except OSError as exc:
            # 连接不到就是连接不到，没必要再试其他 caps 长度
            if isinstance(exc, (ConnectionRefusedError, TimeoutError, socket.timeout)):
                return None
            continue
    return None


def local_ipv4_subnets() -> List[str]:
    """根据本机网卡推断同网段 /24（不含回环），供局域网扫描使用。"""
    subnets: List[str] = []
    try:
        # UDP connect 不会真正发包，只用于选择本机出口 IP
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
        net = ipaddress.ip_network(f"{local_ip}/24", strict=False)
        if not net.network_address.is_loopback:
            subnets.append(str(net))
    except OSError:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip.startswith("127."):
                continue
            net = ipaddress.ip_network(f"{ip}/24", strict=False)
            if str(net) not in subnets:
                subnets.append(str(net))
    except OSError:
        pass
    return subnets


def subnet_hosts(cidr: str) -> Iterable[str]:
    """展开 CIDR 内的主机地址；也允许直接传入单个 IP 或 host:port。"""
    text = cidr.strip()
    if not text:
        return
    ep = parse_endpoint(text)
    if ep and ("/" not in text):
        yield ep[0]
        return
    try:
        net = ipaddress.ip_network(text, strict=False)
    except ValueError:
        return
    if net.version == 6:
        # IPv6 子网通常很大，只枚举前 64 个地址
        for i, addr in enumerate(net.hosts()):
            if i >= 64:
                break
            yield str(addr)
        return
    host_count = max(0, net.num_addresses - 2) if net.prefixlen < 31 else net.num_addresses
    if host_count > MAX_SUBNET_HOSTS:
        raise ValueError(
            f"子网 {text} 过大（约 {host_count} 个地址，上限 {MAX_SUBNET_HOSTS}），"
            "请使用更小的子网（例如 /24）或“仅手工主机/清单”"
        )
    for addr in net.hosts():
        yield str(addr)


def load_nodes_file(path: Optional[str] = None) -> List[Tuple[str, int]]:
    """读取 rpc_nodes.txt：每行 host[:port]，# 开头为注释。"""
    p = Path(path) if path else app_base_dir() / NODES_FILE
    if not p.is_file():
        return []
    try:
        text = p.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    return parse_endpoints(text)


def local_host_ips() -> Set[str]:
    """返回本机回环与网卡 IP 地址集合，用于发现时排除本机。"""
    ips: Set[str] = {"127.0.0.1", "::1"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None):
            raw = str(info[4][0]).split("%", 1)[0]
            try:
                ips.add(str(ipaddress.ip_address(raw)))
            except ValueError:
                ips.add(raw)
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ips.add(str(ipaddress.ip_address(s.getsockname()[0])))
    except (OSError, ValueError):
        pass
    return ips


def is_local_host(host: str, local_ips: Optional[Set[str]] = None) -> bool:
    """判断主机名 / IP 是否指向本机（含回环、localhost、本机网卡地址）。"""
    text = str(host or "").strip().strip("[]").lower()
    if not text:
        return False
    try:
        if text == socket.gethostname().lower():
            return True
    except OSError:
        pass
    if text == "localhost" or text.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return False
    if ip.is_loopback or ip.is_unspecified:
        return True
    if local_ips is None:
        local_ips = local_host_ips()
    return str(ip) in local_ips


def discover_rpc_nodes(
    subnets: Optional[Sequence[str]] = None,
    ports: Sequence[int] = (DEFAULT_RPC_PORT,),
    hosts: Sequence[str] = (),
    nodes_file: Optional[str] = None,
    timeout: float = 0.45,
    max_workers: int = 32,
    stop_event: Optional[threading.Event] = None,
    progress: Optional[Callable[[int, int, int], None]] = None,
) -> List[RpcNode]:
    """并发发现 RPC 节点。

    - hosts: 手工指定的 host[:port]，优先级最高
    - nodes_file: 默认读取脚本同目录的 rpc_nodes.txt
    - subnets: None 表示自动扫描本机 /24；[] 表示只探测 hosts/文件里的节点
    - ports: 子网扫描使用的端口列表
    - 本机地址（localhost、127.0.0.1、本机网卡 IP）会被跳过：本机 RPC 服务由
      「本机 RPC 服务启动」单独管理，发现只用于远端节点
    """
    targets: Dict[Tuple[str, int], str] = {}
    port_list = [int(p) for p in ports if 1 <= int(p) <= 65535] or [DEFAULT_RPC_PORT]
    local_ips = local_host_ips()

    def add_target(host: str, port: int, source: str) -> None:
        if is_local_host(host, local_ips):
            return
        targets.setdefault((host, port), source)
        if len(targets) > MAX_DISCOVERY_TARGETS:
            raise ValueError(
                f"扫描目标过多（超过 {MAX_DISCOVERY_TARGETS} 个），请缩小子网范围或减少端口"
            )

    for item in hosts:
        raw = str(item).strip()
        if not raw or raw.startswith("#"):
            continue
        if "/" in raw:
            for h in subnet_hosts(raw):
                for p in port_list:
                    add_target(h, p, "manual")
        else:
            ep = parse_endpoint(raw)
            if ep:
                add_target(ep[0], ep[1], "manual")

    for ep in load_nodes_file(nodes_file):
        add_target(ep[0], ep[1], "file")

    if subnets is None:
        scan_nets = local_ipv4_subnets()
    else:
        scan_nets = list(subnets)
    for cidr in scan_nets:
        for h in subnet_hosts(cidr):
            for p in port_list:
                add_target(h, p, "scan")

    items = list(targets.items())
    total = len(items)
    found: Dict[str, RpcNode] = {}
    done = 0
    if progress:
        progress(0, total, 0)

    with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), 96))) as pool:
        futures = {
            pool.submit(probe_rpc_node, host, port, timeout, source): (host, port)
            for (host, port), source in items
        }
        for fut in as_completed(futures):
            done += 1
            if stop_event is not None and stop_event.is_set():
                for pending in futures:
                    pending.cancel()
                break
            try:
                node = fut.result()
            except Exception:
                node = None
            if node is not None:
                # 手工/文件来源优先于扫描来源
                prev = found.get(node.endpoint)
                if prev is None or _source_rank(node.source) > _source_rank(prev.source):
                    found[node.endpoint] = node
            if progress:
                progress(done, total, len(found))

    return sorted(found.values(), key=lambda n: (n.host, n.port))


def _source_rank(source: str) -> int:
    return {"manual": 3, "file": 2, "scan": 1}.get(source, 0)


def format_rpc_endpoints(nodes: Iterable[RpcNode]) -> str:
    """返回逗号分隔的 host:port 列表，最多 RPC_MAX_SERVERS 个。"""
    enabled = [n.endpoint for n in nodes if getattr(n, "enabled", True)]
    return ",".join(enabled[:RPC_MAX_SERVERS])


def rpc_cli_args(endpoints: str) -> List[str]:
    """生成 llama-server 的 --rpc 参数；空端点返回空列表。"""
    eps = [format_endpoint(h, p) for h, p in parse_endpoints(endpoints)][:RPC_MAX_SERVERS]
    return ["--rpc", ",".join(eps)] if eps else []


def _quote_arg(arg: str) -> str:
    if os.name == "nt":
        return f'"{arg}"' if (" " in arg or "\t" in arg) and not arg.startswith('"') else arg
    return shlex.quote(arg)


@dataclass
class RpcServerConfig:
    """本机 ggml-rpc-server / rpc-server 启动配置。"""

    server_path: str
    host: str = "0.0.0.0"
    port: int = DEFAULT_RPC_PORT
    cache: bool = True
    threads: int = 0
    extra_args: List[str] = field(default_factory=list)
    startup_timeout: float = 15.0

    def build_args(self) -> List[str]:
        args = [self.server_path, "-H", self.host, "-p", str(int(self.port))]
        if self.cache:
            args.append("-c")
        if int(self.threads) > 0:
            args.extend(["-t", str(int(self.threads))])
        args.extend(self.extra_args)
        return args

    @property
    def command_line(self) -> str:
        return " ".join(_quote_arg(str(a)) for a in self.build_args())


class RpcServerSession:
    """启动并管理本机 RPC 服务进程。"""

    def __init__(
        self,
        config: RpcServerConfig,
        log: Optional[Callable[[str], None]] = None,
        status: Optional[Callable[[str], None]] = None,
    ):
        self.config = config
        self._log = log or (lambda _msg: None)
        self._status = status or (lambda _msg: None)
        self.proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self.log_tail: Deque[str] = deque(maxlen=300)
        self._log_lock = threading.Lock()
        self.node: Optional[RpcNode] = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def probe_host(self) -> str:
        host = (self.config.host or "").strip()
        return "127.0.0.1" if host in ("", "0.0.0.0", "::", "*") else host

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

    def start(self) -> RpcNode:
        if self.running:
            raise RuntimeError("本机 RPC 服务已在运行")
        cmd = self.config.build_args()
        cwd = str(Path(self.config.server_path).resolve().parent)
        self._emit("启动本机 RPC 服务: " + self.config.command_line)
        self._emit_status("正在启动本机 RPC 服务…")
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
            raise RuntimeError(f"无法启动 RPC 服务: {exc}") from exc
        self._reader = threading.Thread(target=self._read_logs, name="rpc-server-log", daemon=True)
        self._reader.start()
        deadline = time.monotonic() + max(1.0, float(self.config.startup_timeout))
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"RPC 服务提前退出（exit={self.proc.returncode}）。\n{self.tail_text()}"
                )
            node = probe_rpc_node(self.probe_host, self.config.port, timeout=0.35, source="manual")
            if node is not None:
                self.node = node
                self._emit(f"本机 RPC 服务就绪: {node.label}")
                self._emit_status(f"本机 RPC 服务运行中: {node.endpoint}")
                return node
            if time.monotonic() > deadline:
                self.stop()
                raise RuntimeError(
                    f"等待本机 RPC 服务就绪超时（{self.config.startup_timeout:.0f}s）。\n{self.tail_text()}"
                )
            time.sleep(0.25)

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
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
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout=2.0)
        self.node = None
        self._emit("本机 RPC 服务已停止。")
        self._emit_status("本机 RPC 服务未运行")
