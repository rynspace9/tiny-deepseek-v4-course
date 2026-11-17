[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/1aJOOhy1ph4Kp_qT0N3advUQie8o8n6My/view?usp=drivesdk) · [仓库内 Notebook](00_start.ipynb)


# 00 · 学习地图与环境准备

预计主动学习时间：**15–20 分钟**，训练等待另计。

今天只需完成本节。中途可以保存并关闭；下次先“重新启动内核并全部运行”。本节自带所需前置定义，无需运行其他文件，也不会读取其他 Notebook 的内存。


**审校版本：2026-11-17 r3。** 本系列是 V4 机制教学模型；并非仅缩小参数的官方等价模型。CSA 双投影已补齐，验证窗口已固定。索引器目标、位置编码策略、mHC 初始化和 Muon 仍有明确的教学选择；详见 `AUDIT.md`。 本轮进一步统一层内 RoPE、改用压缩块起点位置，并让 MTP 保留主干多流。

## 你会得到什么

最终从随机权重训练一个约百万级参数的自回归语言模型。本课程以 **DeepSeek-V4-Flash 公开架构**为固定学习对象，不跟随 V4.1；不下载原模型权重。模型只学习合成短故事续写，不具备聊天或通用推理能力。

这里的“从零”指：用 PyTorch 的 Tensor、Linear、autograd 自己组装模块，不指重写反向传播或矩阵乘法库。你需要能读 Python 函数、类和张量索引；不熟悉时先用本节张量小练习。

**实施边界**：这是 V4 机制的微型教学实现，非逐算子数值复刻。局部与压缩分支、共享 K=V、部分 RoPE、attention sink、低秩输出、可训练 indexer、共享/路由专家、动态 mHC、顺序 MTP 和增量缓存均有可执行实现。官方量化、分布式并行、YaRN 长上下文缩放与完整训练配方不在本项目范围。


## 碎片时间学习路线

每次只学一节；05 可拆为“索引器”和“缓存”两次。

| 顺序 | 本节目标 | 主动学习时间 | 文件 |
|---|---|---|---|
| 00 | 学习地图与环境准备 | 15–20 分钟 | `00_start.ipynb` |
| 01 | 文本、Token 与右移标签 | 20–30 分钟 | `01_tokens.ipynb` |
| 02 | RMSNorm、RoPE 与 SwiGLU | 25–35 分钟 | `02_basics.ipynb` |
| 03 | 共享 KV 与滑窗注意力 | 25–35 分钟 | `03_local_attention.ipynb` |
| 04 | HCA 与重叠压缩池 | 20–30 分钟 | `04_compression.ipynb` |
| 05 | CSA 索引器与增量缓存 | 35–45 分钟 | `05_csa_cache.ipynb` |
| 06 | 共享专家、Hash MoE 与负载均衡 | 25–35 分钟 | `06_moe.ipynb` |
| 07 | mHC 多路残差与 Sinkhorn | 25–35 分钟 | `07_mhc.ipynb` |
| 08 | 组装微型 V4 与顺序 MTP | 30–40 分钟 | `08_model_mtp.ipynb` |
| 09 | 训练、验证、保存与续训 | 25–40 分钟 | `09_training.ipynb` |
| 10 | Muon 对照与下一轮实验 | 25–35 分钟 | `10_muon.ipynb` |

每节顺序：读概念 → 运行代码 → 看断言/图 → 改一个参数 → 留下一句话。不要一开始就跑长训练。


## Mac / 3060 / Colab 如何打开

**M4 MacBook Air 16GB**：安装原生 arm64 的 Python 3.11 或 3.12。在终端创建虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch matplotlib jupyterlab
python -m jupyter lab
```

从 Drive 下载本节 `.ipynb` 后打开。Mac 本机使用 MPS；Colab 使用的是云端 GPU，与你的 Mac GPU 无关。

**Colab**：在 Drive 中右键 Notebook → 打开方式 → Google Colaboratory。若未关联，先在 Colab 的“文件 → 打开笔记本 → Google Drive”选择文件。CPU 足以先学习；训练时可在“运行时 → 更改运行时类型”选择 GPU，实际型号及额度以账户为准。

**RTX 3060 12GB**：使用相同代码，按 PyTorch 官网安装适配本机 CUDA 的版本。依赖仅 PyTorch 与 matplotlib；不需要 Transformers、FlashAttention 或任何 CUDA 专用内核。

下面的安装单元默认不执行，因为 Colab 常已带依赖。仅缺包时取消注释运行；安装依赖需要联网，后续默认语料训练不需要。


```python
# %pip install torch matplotlib
# 安装/升级后，重新启动内核。
```


## 设备选择与张量入门

B 是 batch，T 是序列长度，D 是特征宽度。张量 `[B,T,D]` 表示 B 条序列、每条 T 个 token、每个 token 有 D 个数字。CPU / MPS / CUDA 只改变张量计算的位置。


```python
import math, time, random, json, copy
from pathlib import Path
from dataclasses import dataclass, asdict
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
SEED=42
random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(min(4, torch.get_num_threads()))
DEVICE_OVERRIDE=None  # 可改为 'cpu'、'mps' 或 'cuda'
device=torch.device(DEVICE_OVERRIDE or ('cuda' if torch.cuda.is_available() else
    'mps' if torch.backends.mps.is_available() else 'cpu'))
def sync():
    if device.type=='cuda': torch.cuda.synchronize()
    elif device.type=='mps': torch.mps.synchronize()
print('PyTorch',torch.__version__,'device',device)
```


<details><summary>示例输出</summary>

```text
PyTorch 2.15.0+cpu device cpu
```

</details>


```python
x=torch.arange(24,dtype=torch.float32,device=device).reshape(2,3,4)
print('shape:',x.shape,'第一个 token:',x[0,0])
assert x.mean(-1).shape==(2,3)
y=nn.Linear(4,8).to(device)(x)
assert y.shape==(2,3,8)
```


<details><summary>示例输出</summary>

```text
shape: torch.Size([2, 3, 4]) 第一个 token: tensor([0., 1., 2., 3.])
```

</details>


## 配置信息与预期

默认主干宽度 128、4 层、8 个路由专家、每 token 选择 2 个、4 路残差流。完整参数量由第 08 节实际统计；不要把“激活参数”当作本实现的实际 FLOPs。

默认练习长度 32～64；训练起步长度 64、batch=2、FP32。可逐步增加到 128/256；不要直接改为百万上下文。训练单元会显示实测每步时间。MacBook Air 长训可能降频，16GB 统一内存也由系统共享。

MPS 若出现不支持的算子，先把 `DEVICE_OVERRIDE='cpu'` 跑通并记录 PyTorch 版本；本课程当前只在 Linux CPU 验证，未在你的 M4、3060 或 Colab 实测。不要为消除报错悄悄改动遮罩。


## 资料与复现边界

核对日期：2026-11-17。架构参照 V4-Flash；本课程所有实现均是独立教学代码。

- [官方 V4-Flash 模型页](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- [官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
- [官方推理实现](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py)，检索时页面 revision 前缀 `2b2bebc`
- [Transformers V4 实现说明](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
- [技术报告](https://arxiv.org/html/2606.19348v1)，重点 §2；可作为延伸阅读
- [PyTorch MPS 说明](https://docs.pytorch.org/docs/stable/notes/mps.html)

教学区别集中列在 `README.md`，并在相关章节重复提醒。官方代码的未来更新可能改变细节。


## 完成检查与暂停点

- 设备打印正确，张量练习断言通过。
- 知道本课程学习机制，并不训练 DeepSeek 级能力。

**一分钟自测：** 参数很小，为什么仍可能慢？

<details><summary>展开答案</summary>

这里用 Python 循环与显式注意力矩阵；序列中间结果、专家计算和设备调度也消耗时间。

</details>

在下方记录一句话，然后保存 Notebook。下次从下一节开始。


```python
learning_note = ''  # 例如：我理解了……；还没明白……
print(learning_note or '可在这里留下下次继续的线索。')
```


<details><summary>示例输出</summary>

```text
可在这里留下下次继续的线索。
```

</details>


下一节：**01_tokens.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
