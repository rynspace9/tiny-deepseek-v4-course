[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/1LPkTx7RC-lGGVuSkSV-J78ge7JN6tTDp/view?usp=drivesdk) · [仓库内 Notebook](04_compression.ipynb)


# 04 · HCA 与重叠压缩池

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


```python
class RMSNorm(nn.Module):
    def __init__(self,d,eps=1e-6,affine=True):
        super().__init__(); self.eps=eps
        if affine: self.weight=nn.Parameter(torch.ones(d))
        else: self.register_buffer('weight',torch.ones(d))
    def forward(self,x):
        return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight

def rope(x,positions,rd=8,theta=10000.):
    # x: [B,T,...,D]；仅旋转末尾 rd 维；positions: [T]
    assert rd%2==0 and rd<=x.shape[-1]
    freq=theta**(-torch.arange(0,rd,2,device=x.device,dtype=torch.float32)/rd)
    phase=positions.float()[:,None]*freq[None,:]
    shape=[1,len(positions)]+[1]*(x.ndim-3)+[rd//2]
    cs,sn=phase.cos().reshape(shape),phase.sin().reshape(shape)
    z=x[...,-rd:].reshape(*x.shape[:-1],rd//2,2)
    a,b=z[...,0],z[...,1]
    rotated=torch.stack((a*cs-b*sn,a*sn+b*cs),-1).flatten(-2)
    return torch.cat((x[...,:-rd],rotated.to(x.dtype)),-1)

class SwiGLU(nn.Module):
    def __init__(self,d,hidden,limit=10.):
        super().__init__(); self.gate=nn.Linear(d,hidden,bias=False)
        self.up=nn.Linear(d,hidden,bias=False); self.down=nn.Linear(hidden,d,bias=False)
        self.limit=limit
    def forward(self,x):
        g=self.gate(x).clamp(max=self.limit)
        u=self.up(x).clamp(-self.limit,self.limit)
        return self.down(F.silu(g)*u)

class GroupedOutput(nn.Module):
    def __init__(self,heads,hd,d,groups=2,rank=16):
        super().__init__(); assert heads%groups==0
        self.groups=groups; self.in_group=heads//groups*hd
        self.a=nn.Parameter(torch.randn(groups,self.in_group,rank)*.02)
        self.b=nn.Linear(groups*rank,d,bias=False)
    def forward(self,z):  # [B,T,H,Dh] → [B,T,D]
        z=z.reshape(*z.shape[:2],self.groups,self.in_group)
        return self.b(torch.einsum('btgi,gir->btgr',z,self.a).flatten(-2))
```


## 把时间轴压缩，而非特征维

输入 `[B,T,D]`，每 r 个位置生成一个压缩条目 `[B,floor(T/r),Dh]`。本课程用可训练逐通道门控池化：

$$c_j=\mathrm{RMSNorm}\left(\sum_{i\in W_j}\mathrm{softmax}_{i}(W_gx_i+b_i)\odot W_vx_i\right).$$

HCA 使用不重叠窗口；CSA 用步长 r、宽度 2r 的重叠窗口。最开头窗口截短，而非填充可见未来 token。CSA 当前块和前一块分别使用 a/b 两套投影与位置偏置，首块只保留当前块。保留两套投影机制；初始化、压缩条目位置编码与短上下文配置仍非官方逐值复刻。

关键是**完成时间**：条目 0 覆盖 `0..r-1`，只有查询 `t>=r-1` 才能看到它。哪怕训练一次处理整个序列，也必须按每条目的最晚源位置遮罩。


上式的单套投影直接对应 HCA。CSA 则先对当前块做 $(C^a,Z^a)$ 投影、前一块做独立 $(C^b,Z^b)$ 投影，再拼接 $[Z^b+B^b;Z^a+B^a]$，跨全部 2r 个位置 softmax，加权对应的 $[C^b;C^a]$。这不是对同一套投影结果简单扩大池化窗口。

```python
class Compressor(nn.Module):
    def __init__(self,d,out,ratio,overlap=False):
        super().__init__(); self.ratio=ratio; self.overlap=overlap
        self.value=nn.Linear(d,out,bias=False); self.gate=nn.Linear(d,out,bias=False)
        # CSA 的当前块 a 与前一块 b 使用独立投影（报告式 9–12）。
        self.value_prev=nn.Linear(d,out,bias=False) if overlap else None
        self.gate_prev=nn.Linear(d,out,bias=False) if overlap else None
        self.width=ratio*(2 if overlap else 1)
        self.position_bias=nn.Parameter(torch.zeros(self.width,out))
        self.norm=RMSNorm(out)
    def pool(self,chunk):
        # 每个输出通道独立对时间维 softmax；不是固定平均池化。
        n=chunk.shape[1]
        if self.overlap:
            current=chunk[:,-self.ratio:]
            previous=chunk[:,:-self.ratio]
            values=self.value(current)
            scores=self.gate(current)+self.position_bias[-self.ratio:]
            if previous.shape[1]:
                values=torch.cat((self.value_prev(previous),values),1)
                scores=torch.cat((self.gate_prev(previous)+self.position_bias[:previous.shape[1]],scores),1)
            # 首块没有 previous：省略这些位置等价于对其填 -inf 再 softmax。
        else:
            values=self.value(chunk)
            scores=self.gate(chunk)+self.position_bias[-n:]
        w=scores.softmax(dim=1)
        return self.norm((w*values).sum(dim=1))
    def forward(self,x):
        B,T,_=x.shape; values=[]; ends=[]
        for end in range(self.ratio-1,T,self.ratio):
            start=max(0,end+1-self.width)
            values.append(self.pool(x[:,start:end+1])); ends.append(end)
        if not values:
            return x.new_empty(B,0,self.value.out_features),torch.empty(0,device=x.device,dtype=torch.long)
        return torch.stack(values,1),torch.tensor(ends,device=x.device)
```


```python
x=torch.randn(1,48,128,device=device)
hca=Compressor(128,32,16,False).to(device)
csa=Compressor(128,32,4,True).to(device)
h,he=hca(x); s,se=csa(x)
assert h.shape==(1,3,32) and s.shape==(1,12,32)
assert he.tolist()==[15,31,47]
assert se.tolist()==list(range(3,48,4))
mask=torch.arange(48,device=device)[:,None]>=he[None,:]
assert not mask[:15,0].any() and mask[15,0]
plt.figure(figsize=(5,4)); plt.imshow(mask.cpu().numpy(),aspect='auto'); plt.xlabel('Compressed block'); plt.ylabel('Query position'); plt.title('HCA block visibility'); plt.show()
```


![第 04 章实验输出图 1](fig_04_01.png)


## 为什么不会自动更快

压缩减少的是 long-range KV 条目数。本课程训练仍显式创建 local `[T,T]` 分数；CSA 也先算全部压缩条目再遮罩。因此它能验证计算语义，不能展示官方稀疏 kernel 的实际加速。第 05 节增量缓存会实际减少保存的历史状态。

小实验：把 HCA 的 r 从 16 改成 8，比较条目数；把 CSA 的窗口改成不重叠，观察同一源 token 会参与几个池化条目。


## 完成检查与暂停点

- 能计算 48 token、r=16 时得到 3 个条目。
- 完成前的压缩条目不可见。

**一分钟自测：** 如果压缩条目包含 0..15，查询 14 能否访问？

<details><summary>展开答案</summary>

不能，因为它会提前拿到位置 15 的信息。查询 15 可以访问，因为输入 token 15 此时已经可见。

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


下一节：**05_csa_cache.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
