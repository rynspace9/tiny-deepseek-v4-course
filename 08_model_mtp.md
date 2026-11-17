[← 课程目录](README.md) · [在 Google Drive 打开 Notebook](https://drive.google.com/file/d/1pjjpbxLoklG0cZZR89qPBGNpR5E60E22/view?usp=drivesdk) · [仓库内 Notebook](08_model_mtp.ipynb)


# 08 · 组装微型 V4 与顺序 MTP

预计主动学习时间：**30–40 分钟**，训练等待另计。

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
```


<details><summary>示例输出</summary>

```text
vocab 54 train tokens 6222 validation tokens 1122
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


## 先画清完整数据流

Embedding → 扩成 4 路残差 → 4 个 Block → HyperHead 汇流 → RMSNorm → 词表 logits。每个 Block 都有 attention 的 mHC 和 FFN 的 mHC。

默认层类型为 local / CSA / HCA / CSA；这是 4 层教学日程，不能保持官方数十层的全部比例。宽度 128、4 个 Q 头、每头 32 维。缩小 HCA 压缩率到 16，让 64 token 中就能出现多个长程条目。

MTP 使用一层顺序预测模块：主干位置 t 的各路残差表示（保留 `[B,T,n,D]`）与真实 $x_{t+1}$ embedding 组合，通过额外 Block 预测 $x_{t+2}$，共享 embedding 与词表投影。由于下一 token 已作为 MTP 输入，**不能把 MTP 结果当作主干无条件多步预测的准确率**。

训练目标：$L=L_{CLM}+0.1L_{MTP}+0.01L_{index}+0.001L_{balance}$。系数是教学起点，不是官方配方。MTP 的真实下一 token 是 teacher forcing；主干 CLM 路径没有访问它。


MTP 输出使用独立的 `mtp_norm`；共享的是 embedding 和词表投影，不共享主干输出 RMSNorm。

```python
@dataclass
class Config:
    vocab:int=100
    d:int=128
    hidden:int=96
    experts:int=8
    k:int=2
    streams:int=4
    schedule:tuple=('local','csa','hca','csa')
    hash_layers:int=1
class Block(nn.Module):
    def __init__(self,c,kind,hash_route=False):
        super().__init__(); self.ah=HyperConnection(c.d,c.streams); self.fh=HyperConnection(c.d,c.streams)
        self.an=RMSNorm(c.d); self.fn=RMSNorm(c.d)
        self.attn=HybridAttention(c.d,kind)
        self.moe=TinyMoE(c.d,c.hidden,c.experts,c.k,c.vocab,hash_route)
    def forward(self,X,ids):
        h,ctx=self.ah.split(X); y,ia=self.attn(self.an(h)); X=self.ah.merge(X,y,ctx)
        h,ctx=self.fh.split(X); y,ma=self.moe(self.fn(h),ids); X=self.fh.merge(X,y,ctx)
        return X,ia,ma
    @torch.no_grad()
    def step(self,X,ids,state=None):
        h,ctx=self.ah.split(X); y,state=self.attn.step(self.an(h),state); X=self.ah.merge(X,y,ctx)
        h,ctx=self.fh.split(X); y,_=self.moe(self.fn(h),ids)
        return self.fh.merge(X,y,ctx),state
class TinyV4(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c
        self.emb=nn.Embedding(c.vocab,c.d)
        self.blocks=nn.ModuleList([Block(c,k,i<c.hash_layers) for i,k in enumerate(c.schedule)])
        self.hyper_head=HyperHead(c.d,c.streams); self.norm=RMSNorm(c.d)
        self.lm_head=nn.Linear(c.d,c.vocab,bias=False)
        # 一个顺序 MTP 模块：hidden_t + embedding(token_{t+1}) → hidden'_t → token_{t+2}
        self.mtp_hnorm=RMSNorm(c.d); self.mtp_enorm=RMSNorm(c.d)
        self.mtp_merge=nn.Linear(2*c.d,c.d,bias=False)
        self.mtp_block=Block(c,'local',False)
        self.mtp_head=HyperHead(c.d,c.streams)
        self.mtp_norm=RMSNorm(c.d)  # MTP 独立输出归一化，仅共享 embedding 与词表 head
    def backbone(self,ids):
        X=self.emb(ids)[:,:,None,:].expand(-1,-1,self.c.streams,-1)
        ia=X.sum()*0; ma=ia
        for b in self.blocks:
            X,a,m=b(X,ids); ia=ia+a; ma=ma+m
        h=self.hyper_head(X)
        return h,ia/len(self.blocks),ma/len(self.blocks),X
    def forward(self,ids):
        h,ia,ma,X=self.backbone(ids)
        return self.lm_head(self.norm(h)),X,ia,ma
    def objective(self,tokens,mtp_weight=.1,index_weight=.01,moe_weight=.001):
        self._mtp_active=bool(mtp_weight)
        ids=tokens[:,:-2]; logits,h,ia,ma=self(ids)
        target=tokens[:,1:-1]; future=tokens[:,2:]
        clm=F.cross_entropy(logits.reshape(-1,self.c.vocab),target.reshape(-1))
        mtp=clm*0
        if mtp_weight:
            e=self.mtp_enorm(self.emb(target))[:,:,None,:].expand(-1,-1,self.c.streams,-1)
            X=self.mtp_merge(torch.cat((self.mtp_hnorm(h),e),-1))  # 保留主干各路残差
            # 相对位移不改变 local RoPE；MTP 全序列从 0 编号即可。
            X,mi,mm=self.mtp_block(X,target)
            ml=self.lm_head(self.mtp_norm(self.mtp_head(X)))
            mtp=F.cross_entropy(ml.reshape(-1,self.c.vocab),future.reshape(-1))
            ma=ma+mm  # 教学统一系数，非官方训练配比
        total=clm+mtp_weight*mtp+index_weight*ia+moe_weight*ma
        return total,{'clm':clm.detach(),'mtp':mtp.detach(),'index':ia.detach(),'moe':ma.detach()}
    @torch.no_grad()
    def balance(self):
        for m in self.modules():
            if isinstance(m,TinyMoE) and (m is not self.mtp_block.moe or getattr(self,'_mtp_active',False)):
                m.balance()
    @torch.no_grad()
    def step(self,ids,states=None):
        assert not self.training and ids.shape[1]==1
        if states is None: states=[None]*len(self.blocks)
        X=self.emb(ids)[:,:,None,:].expand(-1,-1,self.c.streams,-1)
        new=[]
        for b,s in zip(self.blocks,states):
            X,s=b.step(X,ids,s); new.append(s)
        return self.lm_head(self.norm(self.hyper_head(X))),new
```


```python
model=TinyV4(Config(vocab=len(tokenizer))).to(device)
total=sum(p.numel() for p in model.parameters())
print('总参数量（含 MTP）:',f'{total:,}')
print('FP32 参数本身约 MiB:',total*4/2**20)
print('注意：梯度、优化器与激活另外占内存')
tok=get_batch(length=32)
loss,parts=model.objective(tok); loss.backward()
for name in ['emb.weight','blocks.1.attn.iq.weight','blocks.2.attn.comp.value.weight','mtp_merge.weight']:
    p=dict(model.named_parameters())[name]
    assert p.grad is not None and torch.isfinite(p.grad).all(),name
print('loss',loss.item(),{k:v.item() for k,v in parts.items()})
```


<details><summary>示例输出</summary>

```text
总参数量（含 MTP）: 2,005,738
FP32 参数本身约 MiB: 7.651283264160156
注意：梯度、优化器与激活另外占内存
loss 4.472423553466797 {'clm': 4.055907726287842, 'mtp': 4.140680313110352, 'index': 0.04327532649040222, 'moe': 2.0147039890289307}
```

</details>


## 主干未来泄漏与全模型缓存一致性

未来替换检查针对主干 logits，不针对使用真实下一 token 的 MTP。缓存检查跨越 CSA/HCA 块边界，验证 mHC + attention + MoE 组合后的行为。


```python
model.eval()
ids=tok[:,:-2]
with torch.no_grad():
    full,*_=model(ids)
    changed=ids.clone(); changed[:,17:]=(changed[:,17:]+7)%len(tokenizer)
    other,*_=model(changed)
    assert torch.allclose(full[:,:17],other[:,:17],atol=1e-4,rtol=1e-4)
    states=None; parts=[]
    for t in range(ids.shape[1]):
        p,states=model.step(ids[:,t:t+1],states); parts.append(p)
    cached=torch.cat(parts,1)
    error=(full-cached).abs().max().item()
    assert torch.allclose(full,cached,atol=2e-4,rtol=2e-4),error
print('完整模型因果与缓存检查通过，max error',error)
```


<details><summary>示例输出</summary>

```text
完整模型因果与缓存检查通过，max error 9.5367431640625e-07
```

</details>


## 完成检查与暂停点

- 实际打印总参数量；完整损失可反向传播。
- 因果与缓存一致性检查通过。

**一分钟自测：** 加入 MTP 是否就已经实现投机解码加速？

<details><summary>展开答案</summary>

没有。这里训练 MTP，但生成仍按主干逐 token 采样。投机解码还需候选生成、主干批量验证和正确的接受/拒绝规则。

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


下一节：**09_training.ipynb**。在 Google Drive 文件夹中打开；Google Colab 不一定支持相对文件链接。
