[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/1fbcW9DgNRQIQ-LWwk2p0yJSTU9g5COG8/view?usp=drivesdk) · [仓库内 Notebook](06_moe.ipynb)


# 06 · 共享专家、Hash MoE 与负载均衡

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


## 专家是多个 FFN

共享专家处理所有 token；E 个路由专家中选 k 个，输出为：

$$y=f_{shared}(x)+\sum_{e\in TopK(x)}w_e f_e(x).$$

V4 的路由 affinity 用 $\sqrt{\mathrm{softplus}(Wx)}$。选择专家时加上无梯度校正偏置；加权输出时使用**原始 affinity**，不把偏置当权重。归一化后乘 1.5 是本课程采用的缩小配置之一。

前面若干层使用固定 token→专家索引表，但权重仍可学习。我们用确定性散列生成表，无法还原官方训练后表。主模型只设一个 hash 层，避免 4 层模型几乎全用 hash。


```python
class TinyMoE(nn.Module):
    def __init__(self,d=128,hidden=96,experts=8,k=2,vocab=100,hash_route=False):
        super().__init__(); self.E=experts; self.k=k; self.hash_route=hash_route
        self.router=nn.Linear(d,experts,bias=False)
        self.experts=nn.ModuleList([SwiGLU(d,hidden) for _ in range(experts)])
        self.shared=SwiGLU(d,hidden)
        self.register_buffer('route_bias',torch.zeros(experts))
        # 每个 token 固定 k 个互异专家；教学用循环散列替代官方 checkpoint 中的表。
        self.register_buffer('tid2eid',(torch.arange(vocab)[:,None]*3+torch.arange(k)[None])%experts)
        self.register_buffer('counts',torch.zeros(experts),persistent=False)
    def forward(self,x,ids):
        original=x.shape; flat=x.reshape(-1,original[-1]); ids=ids.reshape(-1)
        affinity=F.softplus(self.router(flat)).sqrt()
        idx=self.tid2eid[ids] if self.hash_route else (affinity+self.route_bias).topk(self.k,-1).indices
        weights=affinity.gather(-1,idx); weights=1.5*weights/weights.sum(-1,keepdim=True)
        y=self.shared(flat)
        # 为减少动态索引操作，对全 token 计算每位专家后乘路由遮罩；MPS 仍需实测。
        # 数学上稀疏，算力上是密集教学实现，不可据此声称 MoE 加速。
        for e,expert in enumerate(self.experts):
            w=(weights*(idx==e)).sum(-1,keepdim=True)
            y=y+expert(flat)*w
        self.counts.copy_(F.one_hot(idx,self.E).sum((0,1)).float().detach())
        # 每序列辅助均衡损失；偏置校正是另一个独立机制。
        P=affinity.reshape(*original[:2],self.E)
        P=P/P.sum(-1,keepdim=True)
        freq=F.one_hot(idx,self.E).float().reshape(*original[:2],self.k,self.E).mean((1,2))
        seq_aux=self.E*(freq.detach()*P.mean(1)).sum(-1).mean()
        return y.reshape(original),seq_aux
    @torch.no_grad()
    def balance(self,rate=.001):
        if not self.hash_route:
            self.route_bias.add_(rate*torch.sign(self.counts.mean()-self.counts))
            self.route_bias.sub_(self.route_bias.mean())
```


## 两种均衡机制

路由偏置在 `optimizer.step()` 以后，根据本 batch 的专家使用次数调整：过载专家偏置减小，低载专家增大。该偏置是 buffer，不参与梯度。

另有小系数的序列级辅助均衡损失，给路由 affinity 提供可微反馈。因此“无辅助损失均衡”不能被理解成训练绝对没有任何额外 loss。本课程使用简化的逐 batch 偏置校正；不复刻官方的分布式统计和训练日程。


```python
ids=torch.arange(64,device=device).reshape(2,32)%80
x=torch.randn(2,32,128,device=device)
moe=TinyMoE(vocab=80).to(device)
y,aux=moe(x,ids); (y.square().mean()+.001*aux).backward()
assert moe.router.weight.grad is not None
before=moe.route_bias.clone(); moe.balance()
assert 'route_bias' not in dict(moe.named_parameters())
plt.bar(range(moe.E),moe.counts.cpu().numpy()); plt.xlabel('Expert'); plt.ylabel('Selected tokens'); plt.show()
print('总选择次数',moe.counts.sum().item(),'期望',ids.numel()*moe.k)
assert moe.counts.sum()==ids.numel()*moe.k
hash_moe=TinyMoE(vocab=80,hash_route=True).to(device)
assert torch.unique(hash_moe.tid2eid[5]).numel()==2
print('总参数:',sum(p.numel() for p in moe.parameters()))
expert_n=sum(p.numel() for p in moe.experts[0].parameters())
active=sum(p.numel() for p in moe.shared.parameters())+moe.k*expert_n+sum(p.numel() for p in moe.router.parameters())
print('每 token 参与路径的参数估计:',active,'（不是当前实现实际计算量）')
```


<details><summary>示例输出</summary>

```text
总选择次数 128.0 期望 128
总参数: 332800
每 token 参与路径的参数估计: 111616 （不是当前实现实际计算量）
```

</details>


![第 06 章实验输出图 1](fig_06_01.png)


## 本实现的性能边界

为减少动态索引操作并保持代码短（MPS 仍需实测），我们计算每个专家的完整 batch 输出，再用路由权重筛选。因此未选专家输出贡献为 0，但实际仍做了计算；不具备稀疏 dispatch 的 FLOPs 收益。后续可写“按专家 gather → FFN → scatter_add”版本做扩展。先确保语义正确，再优化。


## 完成检查与暂停点

- 使用次数之和等于 B×T×k。
- 分清偏置选择和 affinity 加权。

**一分钟自测：** Hash 路由是否等于整个 MoE 无需训练？

<details><summary>展开答案</summary>

不是。专家 FFN、共享专家和所选专家的 affinity 权重仍在训练，只有专家索引固定。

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


下一节：**07_mhc.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
