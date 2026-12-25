# llama-models-fast

本地 `llama.cpp` / `llama-server` 启动参数自动调优与模型推理工具。

它根据 GGUF 模型结构、目标上下文长度和当前机器的 CPU / 内存 / 显存，自动生成候选启动配置，实际启动临时 `llama-server` 跑分，最后给出适合当前硬件的参数。

同时支持自动发现局域网内的 `rpc-server` / `ggml-rpc-server` 节点，把多个节点聚合成 `--rpc` 端点列表，与推荐配置一起启动常驻推理服务，并直接进行对话 / 文本补全推理。

![自动调优器界面](docs/llama_autotune_ui_v1.1.1.png)

## 特点

- **不是只给公式估算**：会实际启动 `llama-server`，通过 API 测生成速度和预填充速度。
- **自动利用 MoE 模型特性**：估算每层专家权重大小，计算显存放得下多少层专家，其余专家留在内存。
- **支持 256K 等长上下文**：按目标上下文长度估算 KV 缓存，并通过服务器 `/props` 验证实际分配的 `n_ctx`。
- **安全余量控制**：显存不足的配置会被剔除，不会只看速度；可用空间可通过界面调整。
- **自动调优**：比较专家分配、ubatch、线程数、`--load-mode none/mmap` 等组合。
- **给出可直接使用的配置**：输出完整启动命令和 `model.ini` / `models.ini` 预设片段，写入时只替换对应模型分组。
- **自动发现 RPC 节点**：并发扫描本机网段或指定 CIDR，通过 `ggml-rpc` 的 HELLO 握手帧确认真实节点，读取协议版本和缓存能力，也支持手工端点与 `rpc_nodes.txt` 清单。
- **聚合启动与分布式推理**：为每个 RPC 节点分配可编辑的节点 ID，按精确的节点 ID 列表生成 `--rpc host:port,host:port` 聚合命令，按推荐配置常驻启动 `llama-server`，并在界面或命令行直接对话 / 补全（支持流式输出）。
- **按节点 ID 精确控制 + 状态动态调整**：聚合推理只使用显式选中的节点 ID（支持在 RPC 页勾选或推理页直接输入 ID 列表），未选中的节点即使在线也不会被聚合；持续探测所选节点的 HELLO 状态（默认 4 秒，连续 2 次失败判定离线），离线节点自动从聚合命令中剔除；运行中的聚合推理在所选节点变化后自动按最新在线节点重启，所选节点全部离线时自动停止并在恢复后自动拉起，清空所选 ID 则停止且不再自动恢复。本地推理不受影响。
- **图形界面 + 命令行**：不需要第三方 Python 库，仅依赖标准库和 tkinter。

## 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10/11（开发和完整测试环境）；Linux 提供 `run_llama_autotune.sh` 启动脚本（需要 Python 3 + tkinter，GUI 需要图形显示） |
| Python | 3.9+，带 tkinter |
| llama.cpp | 带有 `llama-server.exe`，支持 `--n-cpu-moe`、`--fit`、`--load-mode`、`--threads-batch` 等较新参数（本机测试版本为 build 13304）；RPC 聚合另需带 RPC 后端编译的 `rpc-server.exe` / `ggml-rpc-server.exe` 与 `ggml-rpc.dll`，且主节点与从节点构建版本需兼容 |
| 模型 | 单个 GGUF 文件；分片 GGUF 暂不支持 |
| 显卡 | 推荐 NVIDIA GPU；没有可用 GPU 时会走 CPU 模式 |
| RPC 网络 | 仅在可信局域网使用；从节点需监听 `0.0.0.0` 并放通 TCP 端口（默认 50052） |

工具不会下载模型，也不包含 `llama-server.exe` 或 GGUF 文件。

### 依赖文件

Python 侧的依赖声明见 [requirements.txt](requirements.txt)。本工具没有第三方 Python 依赖，该文件主要记录 Python、tkinter 以及外部程序的版本要求；运行 `pip install -r requirements.txt` 不会安装任何包。

如果使用 llama.cpp 的 CUDA 后端，需要与 llama.cpp 构建版本匹配的 CUDA 运行库。例如 Windows 的 CUDA 13 构建通常需要把 `cublas64_13.dll`、`cublasLt64_13.dll`、`cudart64_13.dll` 放到 `llama-server.exe` 同目录或加入 `PATH`。缺少这些文件时，`llama-server --list-devices` 可能看不到 GPU，本工具会退回 CPU 调优。

## 快速开始

### 图形界面

Windows 下直接双击：

```text
run_llama_autotune.bat
```

或者从终端运行：

```powershell
py -3 llama_autotune.py
```

Linux / macOS 终端：

```bash
chmod +x run_llama_autotune.sh
./run_llama_autotune.sh
```

Linux 下需要 `python3` 和 tkinter（例如 Debian/Ubuntu：`sudo apt-get install python3-tk`）；无图形显示的环境请使用 `--cli` 命令行模式。

界面分为三个页签，顶部共享“模型与运行环境”（GGUF 模型、`llama-server.exe`、检测按钮）：

| 页签 | 功能 |
|---|---|
| 自动调优 | 上下文 / KV / 目标 / 基准参数、开始/停止调优、测试结果表、调优日志、推荐输出（启动命令、预设 INI、写入预设文件） |
| RPC 服务与节点发现 | 启动/停止本机 `ggml-rpc-server`、发现局域网节点、按节点 ID 管理/改 ID/勾选聚合、`用聚合节点启动推理`、RPC 日志 |
| 模型推理 | 推理采样参数、聚合节点 ID 输入框、`本地推理` / `聚合推理（RPC）`、停止、打开 WebUI、加载预设 INI、聚合/本地启动命令、推理服务日志、对话/补全 |

操作步骤：

1. 在顶部选择 GGUF 模型和 `llama-server.exe`，工具会自动检测模型参数和系统资源。
2. 在“自动调优”设置上下文长度、KV 缓存精度、调优目标、显存安全余量，按需勾选“深度调优”，点击“开始自动调优”。
3. 调优完成后，复制启动命令 / 预设 INI，或点击“写入预设文件”写入现有 `model.ini` / `models.ini`。
4. 切换到“RPC 服务与节点发现”：
   - 可在本机启动 `ggml-rpc-server.exe` / `rpc-server.exe`（默认 `-H 0.0.0.0 -p 50052 -c`）；
   - 点击“发现 RPC 节点”（默认扫描本机 `/24` 网段，端口 `50052`），填写“手工主机”可指定目标，勾选“仅手工主机/清单”可跳过子网扫描；也可点击“添加节点…”逐个探测加入；
   - 每个节点会自动分配节点 ID（如 `rpc-1`，显示在节点列表）；点击“改 ID…”可重命名。勾选节点行的“聚合”列，或在推理页直接输入节点 ID 列表（逗号分隔）并点击“应用 ID”，即可精确控制聚合成员。
   - 点击“用聚合节点启动推理”可直接跳转到推理页并启动。
5. 切换到“模型推理”：
   - **本地推理**：点击“本地推理（不附加 RPC）”，只启动本地 `llama-server`，命令中不含 `--rpc`；
   - **聚合推理**：点击“聚合推理（RPC）”，只使用“聚合节点 ID”中列出且在线的节点合成 `--rpc` 参数启动。未配置 ID 或所选节点全部离线时按钮不可用，界面会显示节点 ID 清单并提供“前往 RPC 节点配置…”。
   - 两个命令页签分别显示聚合与本地启动命令，可分别复制。
6. 输入内容并发送；可切换对话 / 补全模式、流式输出、温度与最大 token，也可点击“打开 WebUI”使用 llama.cpp 内置页面。

RPC 页与推理页的联动：节点会自动获得唯一节点 ID（默认 `rpc-1`、`rpc-2`…，可点“改 ID…”重命名），节点 ID 与聚合 ID 列表持久化在脚本同目录的 `rpc_node_config.json`。发现/添加节点、点击「聚合」列、修改 ID、修改“聚合节点 ID”输入框或启停本机 RPC 服务，都会立即更新聚合命令、推理页“聚合推理节点 ID”提示与按钮状态；停止本机 RPC 服务会把该本地节点移出节点列表和聚合 ID 列表。

节点状态监测：RPC 节点列表显示“节点 ID / 状态 / 延迟”，点击“刷新状态”可立即探测；监测线程会持续刷新延迟并标记离线节点。聚合推理严格只使用“聚合节点 ID”列出的节点（未列出的节点即使在线也不会加入，新发现节点也不会自动加入），其中离线节点自动从聚合命令和聚合推理中剔除。聚合推理运行中若所选节点状态或 ID 集合变化，会等待当前生成结束后自动按最新在线节点重启；所选节点全部离线时自动停止并等待恢复后自动拉起；清空聚合节点 ID 则立即停止且不再自动恢复。本地推理始终不使用 RPC 节点，不受节点状态变化影响。

“深度调优”会额外比较加载方式、生成线程数和批处理线程数，耗时通常更长；关闭后只比较 GPU 专家分配和基础批大小候选。

RPC 节点也可以不调优直接使用：在“模型推理”点击“加载预设 INI…”导入已有的调优配置，或直接按当前界面参数启动。

### 命令行

Linux 下可以直接使用 `./run_llama_autotune.sh --cli ...`，参数与下面的 PowerShell 示例完全相同。

```powershell
py -3 llama_autotune.py --cli ^
  --model "D:\AI\model\MiniCPM5-15B-A2.5B\MiniCPM5-15B-A2.5B.gguf" ^
  --server "D:\AI\llama\llama-server.exe" ^
  --ctx 262144 --kv q8_0 --target balanced
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--cli` | 命令行模式，不打开窗口 |
| `--model` | GGUF 模型路径 |
| `--server` | `llama-server` 可执行文件路径 |
| `--ctx` | 上下文长度，默认 `262144` |
| `--kv` | KV 缓存精度：`f16`、`q8_0`、`q5_1`、`q4_0` |
| `--target` | `balanced`（平衡）、`chat`（生成优先）、`prefill`（预填充优先） |
| `--safety-mb` | 显存安全余量，默认 `384` MiB |
| `--prefill-tokens` | 预填充测试长度，默认 `2048` |
| `--gen-tokens` | 生成测试 token 数，默认 `96` |
| `--repeats` | 重复次数，默认 `2` |
| `--quick` | 关闭深度调优 |
| `--write-ini PATH` | 直接把结果写入指定 INI 文件 |
| `--section NAME` | 手动指定预设分组名；默认使用模型所在目录名 |

RPC 与推理参数：

| 参数 | 说明 |
|---|---|
| `--rpc HOST:PORT[,HOST:PORT]` | 手工指定 RPC 端点，聚合为 `--rpc` 参数 |
| `--auto-rpc` | 自动发现并聚合全部可用 RPC 节点 |
| `--discover-rpc` | 仅发现并列出 RPC 节点后退出 |
| `--rpc-subnet CIDR` | 扫描指定子网（逗号分隔）；默认自动本机 `/24` |
| `--rpc-port PORT` | 扫描端口（逗号分隔），默认 `50052` |
| `--rpc-hosts HOSTS` | 额外探测的 `host[:port]` 列表 |
| `--rpc-file PATH` | RPC 节点清单文件，默认同目录 `rpc_nodes.txt` |
| `--rpc-timeout SEC` | 单次握手探测超时，默认 `0.45` |
| `--no-scan-subnet` | 不扫描局域网，仅探测 `--rpc-hosts` / 清单文件 |
| `--infer` | 调优后启动常驻推理服务并进入交互对话 |
| `--load-ini PATH` | 从预设 INI 加载配置，跳过调优直接启动推理 |
| `--prompt TEXT` | 单次推理提示词（配合 `--infer`） |
| `--chat` | 单次提示使用 `/v1/chat/completions` 对话接口 |
| `--host` / `--port` | 推理服务监听地址与端口，默认 `127.0.0.1:8080`（`0` 自动分配） |
| `--temp` / `--top-p` / `--max-tokens` | 推理采样参数，默认 `0.7` / `0.9` / `512` |
| `--no-webui` | 关闭 llama-server 内置 WebUI |

常见用法：

```powershell
# 1) 自动发现 RPC 节点
py -3 llama_autotune.py --cli --discover-rpc

# 2) 自动发现并聚合节点，调优后直接启动推理
py -3 llama_autotune.py --cli --auto-rpc ^
  --model "D:\AI\model\MiniCPM5-15B-A2.5B\MiniCPM5-15B-A2.5B.gguf" ^
  --server "D:\AI\llama\llama-server.exe" --infer

# 3) 使用已调优的 INI 预设 + 指定节点，单次推理
py -3 llama_autotune.py --cli --load-ini model.ini --section MiniCPM5-15B-A2.5B ^
  --rpc 192.168.1.20:50052,192.168.1.21:50052 --infer --chat --prompt "你好"
```

交互模式下可用 `/exit`、`/clear`、`/chat`、`/complete`、`/help`。

## 便携 EXE

Release 页面提供单文件窗口版便携包（例如 `llama-models-fast-v1.1.1-portable.exe`，约 12 MB，无需安装 Python）：

- 双击直接打开图形界面，不弹出 cmd 窗口；`rpc_node_config.json`、`rpc_nodes.txt` 以及默认 `llama-server.exe` / `ggml-rpc-server.exe` 探测均在 exe 同目录查找。
- 命令行模式从终端运行（输出自动附加到当前终端）：`llama-models-fast.exe --cli --discover-rpc --no-scan-subnet --rpc-hosts 192.168.1.20:50052`。
- 重新构建：运行 `build_exe.bat`（需要 `py -3 -m pip install pyinstaller`），输出 `dist\llama-models-fast.exe`。

## 调优原理

1. **解析 GGUF**
   - 读取层数、注意力 KV 头数、专家数量、量化类型等元数据。
   - 汇总非专家权重、每层专家权重和 KV 缓存大小。
   - 例如：MoE 模型的专家权重通常是总权重的主要部分，全部放 GPU 往往放不下。

2. **计算资源**
   - CPU 物理核数 / 逻辑线程数。
   - 物理内存总量和当前可用量。
   - `llama-server --list-devices` 报告的可用设备。
   - `nvidia-smi` 报告的显存总量和可用量。

3. **生成候选**
   - 根据“显存可用量 - KV 缓存 - 非专家权重 - 计算缓冲 - 安全余量”计算可放到 GPU 的专家层数。
   - MoE 使用 `--n-cpu-moe N` 把前 N 层专家留在内存，其余专家放 GPU。
   - Dense 模型估算 `--n-gpu-layers`。
   - 比较 ubatch 512 / 1024；深度模式再比较 `--load-mode none/mmap`、生成线程和批处理线程。
   - 如果首选 KV 精度放不下，会依次尝试更低精度并记录警告。

4. **实际跑分**
   - 每次候选配置都会在一个随机本地端口启动临时 `llama-server`。
   - 用 `/tokenize` 校准提示长度，用 `/completion` 测量生成 token/s 和预填充 token/s。
   - 用 `nvidia-smi` 测量加载后的最小可用显存。
   - 验证 `/props` 中的 `n_ctx` 与请求一致。
   - 测试完成后立即停止服务器。

5. **选优**
   - 只有满足显存安全余量的候选才能成为最终推荐。
   - 按目标权重计算综合得分：
     - `balanced`: 生成 0.6 / 预填充 0.4
     - `chat`: 生成 0.8 / 预填充 0.2
     - `prefill`: 生成 0.3 / 预填充 0.7

## RPC 节点发现与聚合

### 本机 RPC 服务启动

“RPC 服务与节点发现”页签可直接启动/停止本机 RPC 服务（需 `ggml-rpc-server.exe` 或 `rpc-server.exe`），支持设置监听地址（默认 `0.0.0.0`）、端口（默认 `50052`）、本地权重缓存 `-c`、CPU 线程数和额外参数。启动后会通过 HELLO 握手确认就绪，并自动把该节点加入节点列表；进程输出显示在“RPC 服务与发现日志”。

### 节点发现

`llama.cpp` 的 RPC 后端没有内置广播发现协议，本工具通过主动探测实现：

1. 生成候选地址：本机 IPv4 所在 `/24` 网段、`--rpc-hosts` / 界面“手工主机”、以及同目录 `rpc_nodes.txt`（每行 `host[:port]`，`#` 为注释）。`localhost`、回环地址、本机网卡 IP（含主机名）会被自动跳过，本机 RPC 服务只由“本机 RPC 服务启动”单独管理。
2. 并发 TCP 连接并发送 `ggml-rpc` 的 `RPC_CMD_HELLO`（命令字节 `14`）握手帧；按不同协议版本的 `conn_caps` 长度做兼容尝试。
3. 只有返回合法响应（含主/次/补丁版本号与 capability flags）的端点才认定为 RPC 节点，避免把普通开放端口误判为计算节点；`flags & 0x01` 表示节点启用了本地权重缓存。
4. 按端点去重，手工 / 文件来源优先于扫描来源；结果包含端点、协议版本、缓存开关、探测延迟和来源。

从节点启动示例（在每台提供算力的机器上）：

```powershell
.\rpc-server.exe -H 0.0.0.0 -p 50052 -c
```

`-c` 启用本地权重缓存，可显著减少重复加载时的网络传输。Windows 防火墙需放行 TCP 50052。

### 聚合启动

在 RPC 页勾选节点的「聚合」列，或在推理页“聚合节点 ID”中输入精确 ID 列表（如 `rpc-1,gpu-a`，逗号分隔）并点击“应用 ID”后，工具按这些节点中当前在线的端点生成 `--rpc 192.168.1.20:50052,192.168.1.21:50052` 参数（最多 16 个，对应 `GGML_RPC_MAX_SERVERS`），并写入启动命令与预设 INI 的 `rpc` 字段。未选中的节点（即便在线）不会参与聚合；未知 ID 会被拒绝并提示可用 ID。`llama-server` 会按各设备可用内存比例把权重和 KV 缓存分布到本地与远端设备；如需手工分配比例，可在“推理服务日志”侧确认节点接入后，为命令追加 `--tensor-split`。

> **安全提示**：`ggml-rpc` 协议没有认证与加密，权重和推理数据以明文传输。仅在可信局域网内使用，不要暴露到公网。

### RPC 连通性实测

对节点 `10.52.16.11:50052` 的验证结果：

- HELLO 握手通过：协议版本 `11.0.0`，`flags=0`（未开启本地缓存），延迟约 38 ms；与本机构建版本一致。
- 使用 `llama-server.exe --rpc 10.52.16.11:50052` 加载 `MiniCPM5-1B-F16.gguf` 并请求 `/completion`，3.0 s 就绪，返回 `" 2\n"`（提问“你好，1+1等于几？”）。
- 详细日志确认远端设备实际参与：`using device RPC0 (10.52.16.11:50052) - 11074 MiB free`，节点总内存 12203 MiB。
- 本机 `ggml-rpc-server.exe -H 0.0.0.0 -p 50053 -c` 启动/就绪探测/停止流程通过，HELLO 同样返回 `11.0.0`。

## 模型推理

“按推荐配置聚合启动推理”会启动一个常驻 `llama-server`（默认 `127.0.0.1:8080`，加载超时放宽到 600s 以适应 RPC 权重传输），就绪后提供两类推理：

- **对话模式**：`/v1/chat/completions`，使用模型自带的 chat template（启动参数含 `--jinja`），多轮对话自动维护上下文。
- **补全模式**：`/completion`，直接对输入文本续写。

两种模式均支持 SSE 流式输出，逐 token 显示在界面并给出生成 / 预填充速度与 token 数。可随时“停止生成”或“停止推理服务”，也可点击“打开 WebUI”在浏览器中访问 llama.cpp 内置页面。

## 实测参考

测试环境：

| 项目 | 值 |
|---|---|
| CPU | Intel Core i7-12650H（10 核 16 线程） |
| 内存 | 32 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU 8 GB |
| llama.cpp | 1.1.1-dev（build 13304） |
| 模型 | MiniCPM5-15B-A2.5B，Q4_K_M，15B 参数，160 专家 / 激活 16 |

在 256K 上下文、`q8_0` KV 缓存下，自动调优得到的配置与手工调优一致：

```ini
[MiniCPM5-15B-A2.5B]
c = 262144
n-gpu-layers = 99
n-cpu-moe = 24
flash-attn = on
cache-type-k = q8_0
cache-type-v = q8_0
batch-size = 2048
ubatch-size = 1024
threads = 10
threads-batch = 16
load-mode = none
fit = off
parallel = 1
```

关键结果：

- 28 层中前 24 层的专家权重留在内存，最后 4 层专家放到显卡。
- 256K 的 `q8_0` KV 缓存约 3.72 GiB。
- 显存占用约 7.4–7.5 GiB，剩余约 0.4–0.5 GiB。
- 短上下文生成约 28–33 token/s。
- 1K token 级预填充约 1.2K–1.4K token/s。

作为长上下文参考，同一配置下 247K token 预填充约耗时 11.5 分钟（平均 357 token/s），在 247K 上下文继续生成约 6.1 token/s。这符合预期：填满长上下文后注意力计算量明显增加。

> 这些数字只用于说明量级，实际速度会受驱动、温度、后台程序、重复次数和模型文件影响。

## 注意事项

- **调优期间不要运行其他占用显卡或 CPU 的大型程序**，否则候选配置的显存余量会改变，跑分也会有波动。
- 显存按完整上下文分配；速度测试使用的是短提示。因此结果表中的生成速度代表短上下文基准，不代表填满 256K 后的逐 token 速度。
- 对 256K 这类超长上下文，“能装下”和“实际填满要多久”是两回事。长上下文预填充会非常耗时。
- 工具不会自动添加 RoPE / YaRN 参数。请求的上下文大于模型原生上下文时会给出警告，但不保证模型效果。
- 已有的 `model.ini` / `models.ini` 不会被自动修改；只有点击“写入预设文件”并确认后才会写入，而且只替换当前模型分组。
- 多卡环境下目前按第一张显卡估算显存，不会自动优化多卡分配。
- 分片 GGUF（`split.count > 1`）暂不支持，请先合并成一个 GGUF，或使用 `llama-gguf-split --merge`。
- RPC 节点必须与主节点使用兼容的 llama.cpp / ggml-rpc 构建；协议主版本不一致时 `llama-server` 会拒绝连接。
- RPC 协议无认证和加密；子网扫描只发送 HELLO 握手探测，请勿在不可信网络中使用。
- 分布式推理的速度瓶颈通常是网络带宽；从节点开启 `-c` 缓存、并使用有线千兆以上网络效果更好。首次聚合加载需要把权重传输到各节点，耗时会明显长于单机。

## 项目结构

```text
llama-models-fast/
├─ llama_autotune.py           # 调优器主程序（GUI + CLI）
├─ llama_rpc.py                # RPC 节点 HELLO 探测、自动发现与端点聚合
├─ llama_infer.py              # 常驻推理服务与流式 API 客户端
├─ rpc_nodes.txt               # 可选：固定 RPC 节点清单（每行 host[:port]）
├─ run_llama_autotune.bat      # Windows 启动脚本
├─ run_llama_autotune.sh       # Linux / macOS 启动脚本
├─ requirements.txt            # Python / 外部依赖说明
├─ docs/
│  └─ llama_autotune_ui_v1.1.1.png  # 界面截图
├─ README.md
├─ LICENSE
├─ .gitattributes
└─ .gitignore
```

## License

本项目使用 [MIT License](LICENSE)。

Copyright (c) 2026 xzwx666
