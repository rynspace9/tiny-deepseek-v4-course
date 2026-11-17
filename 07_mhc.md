[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/1Sbgsf6KQ65O95cJyZhyqBhIKAX0TYwqT/view?usp=drivesdk) · [仓库内 Notebook](07_mhc.ipynb)


# 07 · mHC 多路残差与 Sinkhorn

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


## 从一条残差扩展到多条流

普通残差是 $x'=x+f(x)$。现在保留 $X\in\mathbb{R}^{B\times T\times n\times D}$，n=4。pre 把多流加权汇成一条送入子层；post 把子层输出分发回多流；mix 负责残差流之间的混合：

$$h=\sum_j pre_jX_j,\qquad X'_i=\sum_j M_{ij}X_j+post_i f(h).$$

pre/post/mix 由当前多流内容生成，不是三个固定常数。残差混合矩阵经 Sinkhorn 迭代，使行和列的和接近 1。这个约束只描述混合支路，不保证包含非线性子层的整个网络都是不扩张映射。

我们用 FP32 log 域 Sinkhorn，有限次迭代不是精确投影。动态投影、sigmoid 门、可学习缩放均保留；初始化和最终 HyperHead 是教学选择。


```python
def sinkhorn(logits,iterations=20):
    # log 域归一化避免 exp 大数溢出；有限步只是近似双随机。
    z=logits.float()
    for _ in range(iterations):
        z=z-torch.logsumexp(z,-1,keepdim=True)
        z=z-torch.logsumexp(z,-2,keepdim=True)
    return z.exp()
class HyperConnection(nn.Module):
    def __init__(self,d,streams=4):
        super().__init__(); self.n=streams
        self.norm=RMSNorm(d*streams)
        self.dynamic=nn.Linear(d*streams,streams*streams+2*streams,bias=False)
        nn.init.normal_(self.dynamic.weight,std=.01)
        self.scale=nn.Parameter(torch.full((3,),.01))
        self.bias=nn.Parameter(torch.zeros(streams*streams+2*streams))
        with torch.no_grad():
            self.bias[2*streams:]=torch.eye(streams).flatten()*3
    def split(self,X):
        n=self.n; raw=self.dynamic(self.norm(X.flatten(-2)))
        a,b,c=raw.split([n,n,n*n],-1)
        ba,bb,bc=self.bias.split([n,n,n*n])
        pre=torch.sigmoid(self.scale[0]*a+ba)
        post=2*torch.sigmoid(self.scale[1]*b+bb)
        mix=sinkhorn((self.scale[2]*c+bc).reshape(*X.shape[:2],n,n))
        h=(X*pre[...,None]).sum(-2)
        return h,(mix,post)
    def merge(self,X,y,context):
        mix,post=context
        return torch.einsum('btij,btjd->btid',mix,X)+post[...,None]*y[...,None,:]
class HyperHead(nn.Module):
    def __init__(self,d,streams):
        super().__init__(); self.norm=RMSNorm(d*streams)
        self.proj=nn.Linear(d*streams,streams,bias=True)
    def forward(self,X):
        weights=torch.sigmoid(self.proj(self.norm(X.flatten(-2))))
        return (X*weights[...,None]).sum(-2)
```


```python
hc=HyperConnection(32,4).to(device)
X=torch.randn(2,9,4,32,device=device,requires_grad=True)
h,ctx=hc.split(X); M,post=ctx
assert h.shape==(2,9,32)
row_error=(M.sum(-1)-1).abs().max().item()
col_error=(M.sum(-2)-1).abs().max().item()
assert row_error<1e-4 and col_error<1e-4
Y=hc.merge(X,torch.tanh(h),ctx)
assert Y.shape==X.shape
Y.square().mean().backward()
assert hc.dynamic.weight.grad is not None
plt.imshow(M[0,0].detach().cpu().numpy()); plt.colorbar(); plt.title('Residual mixing matrix'); plt.show()
print('row error',row_error,'column error',col_error)
```


<details><summary>示例输出</summary>

```text
row error 3.5762786865234375e-07 column error 1.1920928955078125e-07
```

</details>


![第 07 章实验输出图 1](fig_07_01.png)


## 完成检查与暂停点

- 可以说出 `[B,T,n,D]` 中每一维是什么。
- 双随机矩阵的行和、列和检查通过。

**一分钟自测：** 只对每行做一次 softmax 就是双随机吗？

<details><summary>展开答案</summary>

不是。它只保证行和为 1；列和一般不为 1，需要交替归一化。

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


下一节：**08_model_mtp.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
