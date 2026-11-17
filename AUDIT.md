# 2026-11-17 r3 审校报告

结论：原版可运行，但不等于准确复现官方架构。三个独立审查分别检查架构、代码和教学一致性，关键修补另行交叉复核。当前为可训练、可解释的 V4 机制教学模型，不能称为仅缩小参数后的官方等价模型。

## 已修复

1. CSA 由共享投影重叠池化，改为当前块 a / 前一块 b 的独立 value、gate 投影；首块不纳入不存在的前块。第04节补充双分支公式说明。
2. CSA/HCA 层 local 与 compressed 分支使用同一 RoPE theta；压缩条目的位置编码用块起点，因果可见性仍用块末尾。两者不能混为一谈。
3. Q 最后的逐头 RMSNorm 移除可学习尺度，local KV 的可学习 RMSNorm 保留。
4. Indexer 的头权重由强制正值改为有符号线性权重；教师条件分布先按头 softmax 再平均，避免误用 softmax(mean(logits))。
5. MTP 保留主干 [B,T,n,D] 多路残差进入附加模块，避免先汇流再复制丢失各流差异。共享下一 token embedding 与每流 hidden 线性融合。
6. 验证使用固定 RNG seed 90210；相同 batches/length 比较同一组验证窗口，不推进训练 sampler。
7. Muon 分组排除压缩位置偏置与 indexer 头控制权重，与文案一致。
8. MoE 使用 one_hot 汇总专家次数，减少 bincount 后端依赖；删除“保证 MPS 兼容”的过度承诺。
9. 非法 split、空生成 prompt 等增加输入检查；checkpoint 具有 format_version=3 检查。

## 使用影响

r1 checkpoint 因新增 CSA 参数而不兼容。请在第09节 RESUME=False 重新训练。不会通过 strict=False 忽略缺失权重并声称等价恢复。当前默认总参数为 2,005,738，约201万，含一层 MTP。

## 仍保留的教学简化

- 字符级 tokenizer、短故事模板数据；验证只衡量模板组合，不代表自然语言泛化。
- CSA indexer 未完全复刻官方共享低秩 Q 路径、位置变换、低精度变换和预热日程；使用全部可见压缩条目的条件概率 KL，而非官方完整教师目标。因此不是逐值等价 indexer。
- mHC 核心约束保留；归一化权重、初始化、HyperHead 参数化、数值 epsilon 细节不同。
- Muon 是通用5步固定系数 Newton–Schulz 教学版。官方使用8步快速加2步稳定迭代、不同缩放；不能把本章实验称为官方优化器复现。
- 全专家先密集计算再乘权重、注意力先密集计算再遮罩；没有官方稀疏内核速度收益。
- FP32，无 YaRN、量化和分布式；固定层数/宽度/压缩率/路由表/损失权重为教学配置。
- MTP 训练保留顺序机制，但未实现投机解码。

## 验证与限制

全部11本 Notebook 的 Python 单元在独立命名空间逐节顺序执行通过。当前环境禁止 Jupyter 本地 socket，故不是通过 Jupyter 内核运行；图表和输出由顺序执行器采集。

检查包括：未来 token 替换与梯度因果性、不同短长度和块边界的增量缓存一致性、CLM标签手工CE核对、MTP梯度与目标不可见性、固定小批次学习、保存恢复logits与下一训练步一致、Muon+AdamW有限更新。详见 validation_report.json。

CPU 验证通过不代表 MPS/CUDA 已实测；两者仍未验证。有限测试无法证明所有自定义配置正确，也不能保证以后 PyTorch 更新无兼容问题。

## 对照来源

官方推理实现：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py
官方配置：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json
技术报告：https://arxiv.org/html/2606.19348v1 （§2）
辅助说明：https://huggingface.co/docs/transformers/model_doc/deepseek_v4
Reddit 与 X 域名搜索已执行，仅作线索，不作为架构定论依据。

补充修复：`balance()` 只在本步启用 MTP 时更新其专家偏置；实测从启用切换为禁用后偏置保持不变。


## 第二轮独立审查与交叉验证（r3）

新增独立 MTP 输出 RMSNorm，与官方仅共享 embedding/词表 head 的安排对齐。第02节补充无可学习尺度的 Q-head RMSNorm 例外，第06节修正 MPS 兼容措辞，README 精确描述已对齐的 CSA 边界。

增强 evaluate() 的状态保护：使用 try/finally 恢复训练模式、采样器 RNG 和专家计数，避免在 objective 与 balance 之间插入验证污染训练统计，且错误路径仍能恢复。

当前参数为 2,005,738；checkpoint format_version=3。r1/r2 权重不直接兼容，请重新训练。

第二轮三名独立审查者对架构/教学/代码交叉核查；最终主代理重跑11本顺序代码、保存恢复、下一步训练及完整可选优化器对照。独立代码审查覆盖78个注意力案例、未来梯度、MTP启停及独立norm梯度。验证仅能支持“未发现已覆盖范围内的剩余错误”，不能证明所有输入、配置、设备绝对无错。原审校记录保留为历史。
