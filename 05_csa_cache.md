[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/1fjt-rbLeENyo7nAbfiy97hKtqV5I-Atk/view?usp=drivesdk) · [仓库内 Notebook](05_csa_cache.ipynb)


# 05 · CSA 索引器与增量缓存

预计主动学习时间：**35–45 分钟**，训练等待另计。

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


## A · 用 indexer 选择少数历史块（约 20 分钟）

HCA 对可见的所有高压缩块做注意力；CSA 对低压缩池做 Top-k 选择，然后与局部分支共同归一化。

Indexer 是独立的小网络：多头 Q 与压缩索引 K 做相似度，再用 ReLU 与头权重汇总分数。`topk` 返回离散索引，不能依靠核心语言模型损失反传到“选择动作”；因此本课程还用**停止梯度的压缩分支条件注意力分布**指导 indexer：$D_{KL}(p_{teacher}\Vert p_{index})$。这是压缩分支内部的教学蒸馏目标，未复现官方的完整预热和联合训练日程。

本实现省略 indexer 的低精度变换；训练中将未选择块遮罩，使用密集矩阵实现选择语义。Top-k=2，小于长序列中的可用块数，避免“全选”的退化演示。


```python
class HybridAttention(LocalAttention):
    def __init__(self,d=128,kind='csa',heads=4,hd=32,rd=8,window=16,
                 csa_ratio=4,hca_ratio=16,topk=2):
        super().__init__(d,heads,hd,rd,window)
        assert kind in ('local','csa','hca') and topk>=1
        self.theta=10000. if kind=='local' else 160000.
        self.kind=kind; self.topk=topk; self.index_dim=16; self.index_heads=2
        if kind!='local':
            r=csa_ratio if kind=='csa' else hca_ratio
            self.comp=Compressor(d,hd,r,kind=='csa')
        if kind=='csa':
            self.icomp=Compressor(d,self.index_dim,csa_ratio,True)
            self.iq=nn.Linear(d,self.index_heads*self.index_dim,bias=False)
            self.iw=nn.Linear(d,self.index_heads,bias=False)
    def index_scores(self,x,keys):
        B,T,_=x.shape
        q=self.iq(x).reshape(B,T,self.index_heads,self.index_dim)
        # 多头 ReLU 相似度的加权和。省略官方量化与旋转变换，保留独立可训练 indexer。
        sim=F.relu(torch.einsum('bthd,bsd->bths',q,keys)/math.sqrt(self.index_dim))
        return (sim*self.iw(x)[...,None]).sum(2)
    def _attend(self,x,positions,local_kv,local_positions,pool,ends,ikeys):
        B,T,_=x.shape; S=local_kv.shape[1]
        q=rope(self.qn(self.q(x).reshape(B,T,self.heads,self.hd)),positions,self.rd,theta=self.theta)
        kv=rope(self.kn(local_kv),local_positions,self.rd,theta=self.theta)
        local_scores=torch.einsum('bthd,bsd->bhts',q,kv)/math.sqrt(self.hd)
        lm=(local_positions[None,:]<=positions[:,None]) & (local_positions[None,:]>positions[:,None]-self.window)
        local_scores=local_scores.masked_fill(~lm[None,None],-torch.inf)
        allkv=kv; scores=local_scores; aux=x.sum()*0
        self.last_index_loss=aux
        if pool is not None and pool.shape[1]:
            pk=rope(pool,ends-self.comp.ratio+1,self.rd,theta=self.theta)
            # 同一层的 local/压缩分支统一 theta；块可见性用末尾，RoPE 位置用起点。
            cq=rope(self.qn(self.q(x).reshape(B,T,self.heads,self.hd)),positions,self.rd,theta=self.theta)
            cs=torch.einsum('bthd,bsd->bhts',cq,pk)/math.sqrt(self.hd)
            visible=ends[None,:]<=positions[:,None]
            select=visible[None].expand(B,-1,-1)
            if self.kind=='csa':
                ix=self.index_scores(x,ikeys)
                # 稳定排序使分数相同时优先较早块；否则全序列/缓存候选数不同会选出不同并列项。
                pick=ix.detach().masked_fill(~select,-torch.inf).argsort(dim=-1,descending=True,stable=True)[...,:min(self.topk,len(ends))]
                selected=torch.zeros_like(select).scatter_(-1,pick,True)&select
                # top-k 不能通过索引反传；用核心 attention 的软分布指导 indexer。
                # 这里用压缩分支条件分布作教学目标，与官方训练日程并不完全相同。
                safe=select.clone(); safe[...,0] |= ~select.any(-1)
                # 先对各头概率归一化再平均；不能用 softmax(mean(logits)) 替代。
                teacher=cs.detach().masked_fill(~safe[:,None],-torch.inf).softmax(-1).mean(1)
                log_student=ix.masked_fill(~safe,-torch.inf).log_softmax(-1)
                kl=(teacher*(teacher.clamp_min(1e-8).log()-log_student.masked_fill(~safe,0))).sum(-1)
                valid=select.any(-1)
                aux=(kl*valid).sum()/valid.sum().clamp_min(1)
                self.last_index_loss=aux
                select=selected
            cs=cs.masked_fill(~select[:,None],-torch.inf)
            scores=torch.cat((local_scores,cs),-1); allkv=torch.cat((kv,pk),1)
        sink=self.sink[None,:,None,None].expand(B,-1,T,1)
        probs=torch.cat((scores,sink),-1).softmax(-1)[...,:scores.shape[-1]]
        zl=torch.einsum('bhts,bsd->bthd',probs[...,:S],kv)
        z=rope(zl,-positions,self.rd,theta=self.theta)
        if allkv.shape[1]>S:
            zc=torch.einsum('bhts,bsd->bthd',probs[...,S:],allkv[:,S:])
            z=z+rope(zc,-positions,self.rd,theta=self.theta)
        return self.out(z),aux
    def forward(self,x):
        pos=torch.arange(x.shape[1],device=x.device)
        pool=ends=ikeys=None
        if self.kind!='local': pool,ends=self.comp(x)
        if self.kind=='csa': ikeys,_=self.icomp(x)
        return self._attend(x,pos,self.kv(x),pos,pool,ends,ikeys)
    @torch.no_grad()
    def step(self,x,state=None):
        # 一次输入一个 token；只缓存滑窗、压缩池与不足一块的尾部。
        assert x.shape[1]==1 and not self.training
        if state is None: state={'t':0,'local':None,'tail':None,'pool':None,'ends':[],'ikeys':None}
        t=state['t']; raw=self.kv(x)
        local=raw if state['local'] is None else torch.cat((state['local'],raw),1)
        local=local[:,-self.window:]; state['local']=local
        if self.kind!='local':
            tail=x if state['tail'] is None else torch.cat((state['tail'],x),1)
            state['tail']=tail[:,-self.comp.width:]
            if (t+1)%self.comp.ratio==0:
                p=self.comp.pool(state['tail'])[:,None]
                state['pool']=p if state['pool'] is None else torch.cat((state['pool'],p),1)
                state['ends'].append(t)
                if self.kind=='csa':
                    k=self.icomp.pool(state['tail'])[:,None]
                    state['ikeys']=k if state['ikeys'] is None else torch.cat((state['ikeys'],k),1)
        pos=torch.tensor([t],device=x.device)
        lp=torch.arange(t-local.shape[1]+1,t+1,device=x.device)
        ends=torch.tensor(state['ends'],device=x.device,dtype=torch.long)
        y,_=self._attend(x,pos,local,lp,state['pool'],ends,state['ikeys'])
        state['t']=t+1
        return y,state
```


```python
x=torch.randn(1,48,128,device=device)
for kind in ['local','csa','hca']:
    attn=HybridAttention(kind=kind).to(device).eval()
    y,aux=attn(x)
    changed=x.clone(); changed[:,21:]+=torch.randn_like(changed[:,21:])*9
    y2,_=attn(changed)
    assert torch.allclose(y[:,:21],y2[:,:21],atol=2e-5),kind
    assert torch.isfinite(y).all() and torch.isfinite(aux)
    print(kind,'shape',tuple(y.shape),'index KL',aux.item())
attn=HybridAttention(kind='csa').to(device)
y,kl=attn(x); (y.square().mean()+kl).backward()
assert attn.iq.weight.grad is not None and attn.iq.weight.grad.abs().sum()>0
print('indexer 获得梯度')
```


<details><summary>示例输出</summary>

```text
local shape (1, 48, 128) index KL 0.0
csa shape (1, 48, 128) index KL 0.10641150176525116
hca shape (1, 48, 128) index KL 0.0
indexer 获得梯度
```

</details>


## B · 增量缓存（可下次继续，约 20 分钟）

全序列 forward 用于训练；`step()` 用于生成，每次处理一个 token。保存三种状态：最近 W 个原始 KV、已经完成的压缩条目、下一个压缩块需要的尾部输入。CSA 另存索引压缩池。

每遇到 `(t+1)%r==0`，才向压缩池追加条目。缓存使用全局位置，滑窗滚动时不能把位置重新从零编号。下面逐 token 的输出应与一次性前向一致；这比只比较张量大小更能发现边界错误。

**暂停方式**：完成 A 后保存文件。回来重新全部运行至 A，再读 B；这里的短实验无需保存模型。


```python
for kind in ['local','csa','hca']:
    attn=HybridAttention(kind=kind).to(device).eval()
    with torch.no_grad():
        full,_=attn(x); state=None; rows=[]
        for t in range(x.shape[1]):
            z,state=attn.step(x[:,t:t+1],state); rows.append(z)
        incremental=torch.cat(rows,1)
    error=(full-incremental).abs().max().item()
    assert torch.allclose(full,incremental,atol=3e-5,rtol=1e-4),(kind,error)
    tensors=[v for v in state.values() if isinstance(v,torch.Tensor)]
    bytes_used=sum(v.numel()*v.element_size() for v in tensors)+8*len(state['ends'])
    print(kind,'max error',error,'cache payload bytes',bytes_used)
    assert state['local'].shape[1]<=attn.window
```


<details><summary>示例输出</summary>

```text
local max error 8.800998330116272e-08 cache payload bytes 2048
csa max error 9.499490261077881e-08 cache payload bytes 8544
hca max error 8.195638656616211e-08 cache payload bytes 10648
```

</details>


## 完成检查与暂停点

- 三种注意力因果检查与增量一致性均通过。
- indexer 梯度不是 0。

**一分钟自测：** 为什么只保存压缩 KV，不保留尾部输入仍然不够？

<details><summary>展开答案</summary>

新条目尚未完成时必须积累尾部信息；CSA 重叠池化还需要上一块输入。真正的缓存包括这些状态，不只是压缩池。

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


下一节：**06_moe.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
