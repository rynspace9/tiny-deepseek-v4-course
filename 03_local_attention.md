[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/1egh3XmBp5PhcEUvGuQ3hMBzSBVAM7YYa/view?usp=drivesdk) · [仓库内 Notebook](03_local_attention.ipynb)


# 03 · 共享 KV 与滑窗注意力

预计主动学习时间：**25–35 分钟**，训练等待另计。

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


## 用共享 K=V 理解注意力

普通注意力常有不同的 K 与 V。本实现先得到一个 `[B,T,Dh]` 张量，同时作为 K 与 V，所有 Q 头共享它。Q 是 `[B,T,H,Dh]`，分数是 `[B,H,T,T]`。

允许注意的位置为 $t-W<s\le t$，W 是窗口。先把不允许的分数置为 $-\infty$，再做 softmax。**先 softmax 后遮罩会改变归一化，结果不等价。**

每个头还有一个学习的 sink logit，它参与分母、对应 value=0。因为 V 的末尾也经过 RoPE，输出末尾再执行负位置旋转。该细节用于学习共享 K/V 的相对位置信息；不是通常 MHA 的照搬。


```python
class LocalAttention(nn.Module):
    def __init__(self,d=128,heads=4,hd=32,rd=8,window=16):
        super().__init__(); self.heads=heads; self.hd=hd; self.rd=rd; self.window=window
        self.q=nn.Sequential(nn.Linear(d,32,bias=False),RMSNorm(32),nn.Linear(32,heads*hd,bias=False))
        self.kv=nn.Linear(d,hd,bias=False); self.kn=RMSNorm(hd); self.qn=RMSNorm(hd,affine=False)
        self.sink=nn.Parameter(torch.zeros(heads)); self.out=GroupedOutput(heads,hd,d)
    def forward(self,x):
        B,T,_=x.shape; pos=torch.arange(T,device=x.device)
        q=rope(self.qn(self.q(x).reshape(B,T,self.heads,self.hd)),pos,self.rd)
        kv=rope(self.kn(self.kv(x)),pos,self.rd)
        scores=torch.einsum('bthd,bsd->bhts',q,kv)/math.sqrt(self.hd)
        mask=(pos[None,:]<=pos[:,None]) & (pos[None,:]>pos[:,None]-self.window)
        scores=scores.masked_fill(~mask[None,None],-torch.inf)
        # sink 有 logit 但 value 为 0；它占据归一化概率，不是普通的首 token。
        sink=self.sink[None,:,None,None].expand(B,-1,T,1)
        probs=torch.cat((scores,sink),-1).softmax(-1)[...,:T]
        z=torch.einsum('bhts,bsd->bthd',probs,kv)
        z=rope(z,-pos,self.rd)  # K=V 时对输出做反向旋转
        return self.out(z)
```


```python
attn=LocalAttention().to(device).eval()
x=torch.randn(2,32,128,device=device)
y=attn(x)
changed=x.clone(); changed[:,17:]=torch.randn_like(changed[:,17:])*10
assert torch.allclose(y[:,:17],attn(changed)[:,:17],atol=1e-5)
positions=torch.arange(32)
mask=(positions[None,:]<=positions[:,None])&(positions[None,:]>positions[:,None]-16)
plt.figure(figsize=(6,4)); plt.imshow(mask.numpy(),origin='upper'); plt.xlabel('Key position'); plt.ylabel('Query position'); plt.title('Local causal mask'); plt.show()
print('改变未来不会影响过去：通过')
```


<details><summary>示例输出</summary>

```text
改变未来不会影响过去：通过
```

</details>


![第 03 章实验输出图 1](fig_03_01.png)


## 完成检查与暂停点

- 因果检查通过；图中每行只能看到对角线及其左侧窗口。

**一分钟自测：** 窗口 W=16 时，位置 t 最多能看到多少个原始 token？

<details><summary>展开答案</summary>

包括自己在内最多 16 个。堆叠多层后感受野可能扩大，但单层仍只看这个窗口。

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


下一节：**04_compression.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
