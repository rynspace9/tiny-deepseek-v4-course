[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/1CcDYyuMmem5tO7FJEVQQdPOm8zuI6r0I/view?usp=drivesdk) · [仓库内 Notebook](01_tokens.ipynb)


# 01 · 文本、Token 与右移标签

预计主动学习时间：**20–30 分钟**，训练等待另计。

今天只需完成本节。中途可以保存并关闭；下次先“重新启动内核并全部运行”。本节自带所需前置定义，无需运行其他文件，也不会读取其他 Notebook 的内存。


**审校版本：2026-11-17 r3。** 本系列是 V4 机制教学模型；并非仅缩小参数的官方等价模型。CSA 双投影已补齐，验证窗口已固定。索引器目标、位置编码策略、mHC 初始化和 Muon 仍有明确的教学选择；详见 `AUDIT.md`。 本轮进一步统一层内 RoPE、改用压缩块起点位置，并让 MTP 保留主干多流。

## 恢复起点（约 1 分钟）
下面是此前章节已解释的代码快照，用于让本文件独立运行。首次学到这里可以只运行；想复习时再展开阅读。核心代码没有调用现成 DeepSeek 模型。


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


## 文本为什么要变成整数

Embedding 是一个 `[V,D]` 可训练表。字符映射到整数，再按行查表，得到 `[B,T,D]`。字符级 tokenizer 最透明；它和官方 BPE 不同，同样一段文字的 token 数不可直接比较。

本课程生成不同主角/地点/天气的故事文档，先按文档划分，再只用训练集建立词表。验证文档不相同，但模板相同，所以这是**组合泛化的玩具检查**，不代表真实语言泛化。`<unk>` 专门表示新字符。


```python
# 自编的可重复合成语料，不下载数据，不依赖外网。
# 按完整文档先拆分，再用训练文档建立词表，避免重复文档跨集合。
def make_documents():
    docs=[]
    for name in ['小猫','小鸟','小鹿','小鱼','小兔','小熊']:
        for place in ['花园','森林','河边','山坡','院子','田野']:
            for weather in ['晴天','雨天','阴天','雪天']:
                docs.append(f'{weather}，{name}来到{place}。{name}发现一片叶子，停下来仔细观察。'
                            f'天黑以前，{name}回到家里，讲起今天在{place}的故事。\n')
    rng=random.Random(123); rng.shuffle(docs)
    return docs
class CharTokenizer:
    def __init__(self, chars):
        self.chars=list(chars)
        self.itos=['<unk>']+self.chars
        self.stoi={s:i for i,s in enumerate(self.itos)}
    def encode(self,text): return [self.stoi.get(c,0) for c in text]
    def decode(self,ids): return ''.join(self.itos[int(i)] for i in ids)
    def __len__(self): return len(self.itos)
documents=make_documents(); cut=int(.85*len(documents))
train_docs,val_docs=documents[:cut],documents[cut:]
assert not set(train_docs)&set(val_docs)
tokenizer=CharTokenizer(sorted(set(''.join(train_docs))))
train_ids=torch.tensor(tokenizer.encode(''.join(train_docs)),dtype=torch.long)
val_ids=torch.tensor(tokenizer.encode(''.join(val_docs)),dtype=torch.long)
# 独立 CPU RNG 让采样能精确保存；返回 T+2 个 token，同时供 CLM 与 MTP 使用。
sample_rng=torch.Generator().manual_seed(2026)
def get_batch(split='train',batch=2,length=64):
    assert split in ('train','val'), 'split 必须为 train 或 val'
    source=train_ids if split=='train' else val_ids
    assert len(source)>=length+2
    starts=torch.randint(len(source)-length-1,(batch,),generator=sample_rng)
    return torch.stack([source[int(s):int(s)+length+2] for s in starts]).to(device)
print('vocab',len(tokenizer),'train tokens',len(train_ids),'validation tokens',len(val_ids))
```


<details><summary>示例输出</summary>

```text
vocab 54 train tokens 6222 validation tokens 1122
```

</details>


## CLM 与 MTP 标签对齐

给定原始 token $[x_0,x_1,\ldots,x_{T+1}]$：

- 输入 `tokens[:,:-2]` 为 $x_0\ldots x_{T-1}$。
- CLM 标签 `tokens[:,1:-1]` 为 $x_1\ldots x_T$。
- MTP 标签 `tokens[:,2:]` 为 $x_2\ldots x_{T+1}$。

普通 CLM 的损失为 $-\frac{1}{BT}\sum_{b,t}\log p(x_{t+1}|x_{\le t})$。训练每个位置都能并行计算，但注意力只能看当前位置与过去。MTP 的正确输入组合在第 08 节实现；这里先把标签排清楚。


```python
tok=get_batch(batch=2,length=8)
x,y1,y2=tok[:,:-2],tok[:,1:-1],tok[:,2:]
print('输入:',tokenizer.decode(x[0]))
print('下一 token:',tokenizer.decode(y1[0]))
print('下下 token:',tokenizer.decode(y2[0]))
assert x.shape==y1.shape==y2.shape==(2,8)
assert torch.equal(y1[:,:-1],x[:,1:])
assert tokenizer.decode(tokenizer.encode('小猫'))=='小猫'
assert tokenizer.encode('🪐')==[0]
```


<details><summary>示例输出</summary>

```text
输入: 片叶子，停下来仔
下一 token: 叶子，停下来仔细
下下 token: 子，停下来仔细观
```

</details>


## 替换为自己的文本（可选，不影响默认流程）

真正训练建议使用你有权使用的纯文本，优先同一种语言和窄主题。下面函数按文档拆分并重新建词表；**必须在创建模型前调用**。空行用于分隔文档；至少 10 个不同文档，且两边 token 数都要长于训练窗口。小于阈值时明确报错，避免无声复用同一篇验证。


```python
def use_local_text(path):
    global tokenizer,train_docs,val_docs,train_ids,val_ids
    text=Path(path).read_text(encoding='utf-8')
    docs=list(dict.fromkeys(s.strip()+'\n' for s in text.split('\n\n') if s.strip()))
    assert len(docs)>=10,'请提供至少 10 个以空行分隔的不同文档'
    random.Random(123).shuffle(docs); n=int(.85*len(docs))
    train_docs,val_docs=docs[:n],docs[n:]
    tokenizer=CharTokenizer(sorted(set(''.join(train_docs))))
    train_ids=torch.tensor(tokenizer.encode(''.join(train_docs)),dtype=torch.long)
    val_ids=torch.tensor(tokenizer.encode(''.join(val_docs)),dtype=torch.long)
    print('vocab',len(tokenizer),'tokens',len(train_ids),len(val_ids))
# use_local_text('my_corpus.txt')
```


## 完成检查与暂停点

- 能指出输入、CLM 标签、MTP 标签各自的首尾位置。
- 验证文档没有与训练文档完全重复。

**一分钟自测：** 词表能从完整语料构建吗？

<details><summary>展开答案</summary>

教学上可行，但严格验证应只用训练集；否则提前知道验证集符号。这里将未见字符映射为 <unk>。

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


下一节：**02_basics.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
