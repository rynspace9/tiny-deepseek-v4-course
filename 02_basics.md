[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/11j7wlO1APBtLhWdctRAK3DI670qqf1_u/view?usp=drivesdk) · [仓库内 Notebook](02_basics.ipynb)


# 02 · RMSNorm、RoPE 与 SwiGLU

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


## 先记住三个形状

本节输入 $X\in\mathbb{R}^{B\times T\times D}$。RMSNorm 保持形状；RoPE 保持形状但旋转指定通道；SwiGLU 先把 D 扩展到 F，再投影回 D。

**RMSNorm**：$\mathrm{RMSNorm}(x)=g\odot x/\sqrt{\mathrm{mean}(x^2)+\epsilon}$，不减均值。默认 `g` 是可训练尺度；`affine=False` 时固定为 1，后续注意力 Q-head 最后一次 RMSNorm 使用这个无可训练尺度的模式。

**部分 RoPE**：每两维执行二维旋转 $[a\cos\theta-b\sin\theta, a\sin\theta+b\cos\theta]$，本课程只旋转最后 8 维。它改变 Q/K 的相对位置相似度，不是把位置向量加到 embedding。

**SwiGLU**：$W_d(\mathrm{SiLU}(W_gx)\odot W_ux)$。教学实现带上截断；门和 up 的截断规则不同。

**分组低秩输出**：把 H 个注意力头分成 G 组，各组先压到 R 维，再将所有组拼接映射到 D。R 是真正的矩阵秩瓶颈，不是额外专家。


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


```python
x=torch.randn(2,7,32,device=device)
norm=RMSNorm(32).to(device)
assert torch.allclose(norm(x).square().mean(-1),torch.ones(2,7,device=device),atol=1e-4)
p=torch.arange(7,device=device)
rot=rope(x,p,8); recovered=rope(rot,-p,8)
assert torch.allclose(x,recovered,atol=1e-5)
assert torch.equal(x[...,:24],rot[...,:24])
ff=SwiGLU(32,48).to(device)
loss=ff(x).square().mean(); loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ff.parameters())
print('归一化、逆旋转与梯度检查通过')
```


<details><summary>示例输出</summary>

```text
归一化、逆旋转与梯度检查通过
```

</details>


## 完成检查与暂停点

- 三个模块保持最后输出宽度不变。
- 逆旋转恢复输入，FFN 参数有梯度。

**一分钟自测：** RoPE 是否改变每个二维对子向量的长度？

<details><summary>展开答案</summary>

理论上不改变，因为旋转矩阵正交。FP32 会有很小的舍入误差。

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


下一节：**03_local_attention.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
