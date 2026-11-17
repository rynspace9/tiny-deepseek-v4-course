# 从零搭建微型 DeepSeek-V4

一套适合碎片时间学习的中文课程。从数据处理开始，逐步实现 V4 风格的注意力、MoE、mHC、MTP 与训练流程。每节 Markdown 中包含讲解、代码和实验示例；要运行代码，请打开对应 Notebook。

| 章节 | 课程 | Google Drive |
|---|---|---|
| 00 | [学习地图与环境准备](00_start.md) | [Notebook](https://drive.google.com/file/d/1aJOOhy1ph4Kp_qT0N3advUQie8o8n6My/view?usp=drivesdk) |
| 01 | [文本、Token 与右移标签](01_tokens.md) | [Notebook](https://drive.google.com/file/d/1CcDYyuMmem5tO7FJEVQQdPOm8zuI6r0I/view?usp=drivesdk) |
| 02 | [RMSNorm、RoPE 与 SwiGLU](02_basics.md) | [Notebook](https://drive.google.com/file/d/11j7wlO1APBtLhWdctRAK3DI670qqf1_u/view?usp=drivesdk) |
| 03 | [共享 KV 与滑窗注意力](03_local_attention.md) | [Notebook](https://drive.google.com/file/d/1egh3XmBp5PhcEUvGuQ3hMBzSBVAM7YYa/view?usp=drivesdk) |
| 04 | [HCA 与重叠压缩池](04_compression.md) | [Notebook](https://drive.google.com/file/d/1LPkTx7RC-lGGVuSkSV-J78ge7JN6tTDp/view?usp=drivesdk) |
| 05 | [CSA 索引器与增量缓存](05_csa_cache.md) | [Notebook](https://drive.google.com/file/d/1fjt-rbLeENyo7nAbfiy97hKtqV5I-Atk/view?usp=drivesdk) |
| 06 | [共享专家、Hash MoE 与负载均衡](06_moe.md) | [Notebook](https://drive.google.com/file/d/1fbcW9DgNRQIQ-LWwk2p0yJSTU9g5COG8/view?usp=drivesdk) |
| 07 | [mHC 多路残差与 Sinkhorn](07_mhc.md) | [Notebook](https://drive.google.com/file/d/1Sbgsf6KQ65O95cJyZhyqBhIKAX0TYwqT/view?usp=drivesdk) |
| 08 | [组装微型 V4 与顺序 MTP](08_model_mtp.md) | [Notebook](https://drive.google.com/file/d/1pjjpbxLoklG0cZZR89qPBGNpR5E60E22/view?usp=drivesdk) |
| 09 | [训练、验证、保存与续训](09_training.md) | [Notebook](https://drive.google.com/file/d/1RPuS6Brz9fhxwG5g_d9nSS8E2cSWfkUH/view?usp=drivesdk) |
| 10 | [Muon 对照与下一轮实验](10_muon.md) | [Notebook](https://drive.google.com/file/d/1SuzNcvCRcuiPyG-2ksW2v_6yduS4bkNo/view?usp=drivesdk) |

## 运行环境与说明

模型为教学实现，默认 2,005,738 个参数；机制和官方实现之间的差异见 [AUDIT.md](AUDIT.md)。已在 Linux CPU 上按单元执行验证；MPS、CUDA 和实际 Jupyter/Colab 内核尚未实测。旧版 r1/r2 checkpoint 与 r3 不兼容。

Notebook 本身和 `tiny_v4.py`、`requirements.txt` 均在仓库中。[Google Drive 课程文件夹](https://drive.google.com/drive/folders/1ecaozL76CxQBAD6k0_PHwKDrYPPoN7hk)中的文件维持原有访问权限。
