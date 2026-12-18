# llama-models-fast

本地 `llama.cpp` / `llama-server` 启动参数自动调优工具。

它根据 GGUF 模型结构、目标上下文长度和当前机器的 CPU / 内存 / 显存，自动生成候选启动配置，实际启动临时 `llama-server` 跑分，最后给出适合当前硬件的参数。

![自动调优器界面](docs/llama_autotune_ui.png)

## 特点

- **不是只给公式估算**：会实际启动 `llama-server`，通过 API 测生成速度和预填充速度。
- **自动利用 MoE 模型特性**：估算每层专家权重大小，计算显存放得下多少层专家，其余专家留在内存。
- **支持 256K 等长上下文**：按目标上下文长度估算 KV 缓存，并通过服务器 `/props` 验证实际分配的 `n_ctx`。
- **安全余量控制**：显存不足的配置会被剔除，不会只看速度；可用空间可通过界面调整。
- **自动调优**：比较专家分配、ubatch、线程数、`--load-mode none/mmap` 等组合。
- **给出可直接使用的配置**：输出完整启动命令和 `model.ini` / `models.ini` 预设片段，写入时只替换对应模型分组。
- **图形界面 + 命令行**：不需要第三方 Python 库，仅依赖标准库和 tkinter。

## 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10/11（开发和完整测试环境）；Linux 提供 `run_llama_autotune.sh` 启动脚本（需要 Python 3 + tkinter，GUI 需要图形显示） |
| Python | 3.9+，带 tkinter |
| llama.cpp | 带有 `llama-server.exe`，支持 `--n-cpu-moe`、`--fit`、`--load-mode`、`--threads-batch` 等较新参数（本机测试版本为 build 13304） |
| 模型 | 单个 GGUF 文件；分片 GGUF 暂不支持 |
| 显卡 | 推荐 NVIDIA GPU；没有可用 GPU 时会走 CPU 模式 |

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

界面操作步骤：

1. 选择 GGUF 模型和 `llama-server.exe`，工具会自动检测模型参数和系统资源。
2. 设置上下文长度、KV 缓存精度、调优目标、显存安全余量。
3. 根据需要决定是否勾选“深度调优”。
4. 点击“开始自动调优”，等待测试结果表填充。
5. 完成之后：
   - 复制启动命令；
   - 复制预设 INI；
   - 或点击“写入预设文件”，把结果写入现有 `model.ini` / `models.ini`。

“深度调优”会额外比较加载方式、生成线程数和批处理线程数，耗时通常更长；关闭后只比较 GPU 专家分配和基础批大小候选。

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

## 项目结构

```text
llama-models-fast/
├─ llama_autotune.py           # 调优器主程序（GUI + CLI）
├─ run_llama_autotune.bat      # Windows 启动脚本
├─ run_llama_autotune.sh       # Linux / macOS 启动脚本
├─ requirements.txt            # Python / 外部依赖说明
├─ docs/
│  └─ llama_autotune_ui.png    # 界面截图
├─ README.md
├─ LICENSE
├─ .gitattributes
└─ .gitignore
```

## License

本项目使用 [MIT License](LICENSE)。

Copyright (c) 2026 xzwx666
