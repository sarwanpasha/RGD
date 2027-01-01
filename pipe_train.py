# Real multi-GPU pipeline-parallel TRAINING of a byte-level transformer language model, one stage per GPU / node.
#   sync  : GPipe (M micro-batches per update, pipeline flush before every update)
#   async : 1F1B without flushes (PipeDream-style) with weight stashing; stage r applies gradients that are S-1-r updates old
# Per-stage optimizers (--opt): adamw | wpred (weight prediction) | fhyb (FoMo-H) | pipemare (step size / delay^p)
# Launch with srun, one task per node; rank from SLURM_PROCID.
import os, sys, time, json, math, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delayed_dl import TBlock

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="async"); ap.add_argument("--opt", default="adamw")
ap.add_argument("--d", type=int, default=768); ap.add_argument("--layers", type=int, default=12); ap.add_argument("--heads", type=int, default=12)
ap.add_argument("--mb", type=int, default=32); ap.add_argument("--M", type=int, default=1); ap.add_argument("--ctx", type=int, default=512)
ap.add_argument("--updates", type=int, default=20000); ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--eval_batches", type=int, default=40)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--clip", type=float, default=0.5)
ap.add_argument("--sec_scale", type=float, default=1.0); ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--vocab", type=int, default=256); ap.add_argument("--data", default="data/enwik8"); ap.add_argument("--out", default="results_pipe"); ap.add_argument("--tag", default="run")
a = ap.parse_args()
rank = int(os.environ.get("SLURM_PROCID", os.environ.get("PMI_RANK", 0))); S = int(os.environ.get("SLURM_NTASKS", os.environ.get("PMI_SIZE", 1)))
os.makedirs(a.out, exist_ok=True); fn = os.path.join(a.out, a.tag + ".json")
if os.path.exists(fn): sys.exit(0)
dist.init_process_group("nccl", rank=rank, world_size=S); torch.cuda.set_device(0); dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
per = a.layers // S + (1 if rank < a.layers % S else 0); tau = S - 1 - rank if a.mode == "async" else 0; prev = rank - 1 if rank > 0 else None; nxt = rank + 1 if rank < S - 1 else None

class Stage(nn.Module):
    def __init__(s, first, last):
        super().__init__(); s.first, s.last = first, last
        if first: s.emb = nn.Embedding(a.vocab, a.d); s.pos = nn.Embedding(a.ctx, a.d)
        s.blocks = nn.ModuleList([TBlock(a.d, a.heads) for _ in range(per)])
        if last: s.ln = nn.LayerNorm(a.d); s.head = nn.Linear(a.d, a.vocab)
        s.register_buffer("mask", torch.triu(torch.ones(a.ctx, a.ctx, dtype=torch.bool), 1))
    def forward(s, x):
        if s.first: x = s.emb(x) + s.pos.weight[: x.shape[1]].unsqueeze(0)
        for b in s.blocks: x = b(x, s.mask)
        return s.head(s.ln(x)) if s.last else x

torch.manual_seed(1000 * a.seed + rank)
stage = Stage(rank == 0, rank == S - 1).to(dev)
names = [n for n, _ in stage.named_parameters()]; shapes = [p.shape for p in stage.parameters()]; sizes = [p.numel() for p in stage.parameters()]
P = torch.cat([p.detach().reshape(-1) for p in stage.parameters()]).clone(); n = P.numel()
for p in stage.parameters(): p.requires_grad_(False)
def as_dict(vec):
    out = {}; o = 0
    for nm, sh, sz in zip(names, shapes, sizes): out[nm] = vec[o:o + sz].view(sh); o += sz
    return out

# ---------------- data: rank 0 draws inputs, the last rank draws the matching targets from the same index stream ----------------
if rank in (0, S - 1):
    if os.path.exists(a.data + ".train.bin"):   # pre-tokenized corpus (uint16 token ids)
        tr = torch.from_numpy(np.fromfile(a.data + ".train.bin", dtype=np.uint16).astype(np.int64)).to(dev)
        va = torch.from_numpy(np.fromfile(a.data + ".val.bin", dtype=np.uint16).astype(np.int64)).to(dev)
    else:
        raw = np.fromfile(a.data, dtype=np.uint8); N = raw.size
        tr = torch.from_numpy(raw[:int(0.9 * N)].astype(np.int64)).to(dev); va = torch.from_numpy(raw[int(0.9 * N):int(0.95 * N)].astype(np.int64)).to(dev)
gtr = torch.Generator(); gtr.manual_seed(a.seed)
def draw(src, g):
    ix = torch.randint(0, src.numel() - a.ctx - 1, (a.mb,), generator=g).tolist()
    off = 0 if rank == 0 else 1
    return torch.stack([src[i + off:i + off + a.ctx] for i in ix])

# ---------------- per-stage optimizer on the flat weight vector ----------------
T = a.updates; warm = int(0.03 * T); st = dict(t=0, m=torch.zeros(n, device=dev), v=torch.zeros(n, device=dev), Pprev=P.clone(),
                                               num=torch.zeros(n, device=dev), den=torch.zeros(n, device=dev), g=None, x=None)
def eval_point():
    # weights used for the forward (and the stashed backward) pass of the next micro-batch
    if a.mode == "async" and a.opt in ("wpred", "fhyb") and tau > 0: return P + (a.gamma * tau) * (P - st["Pprev"])
    return P.clone()
def update(g, xe):
    global P
    t = st["t"]; lr = a.lr * (t + 1) / warm if t < warm else a.lr * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(T - warm, 1)))
    if a.opt == "fhyb" and a.mode == "async":
        if st["g"] is not None:
            dx = xe - st["x"]; dg = g - st["g"]
            st["num"].mul_(0.99).add_(dg * dx, alpha=0.01); st["den"].mul_(0.99).add_(dx * dx, alpha=0.01)
        st["g"], st["x"] = g.clone(), xe.clone()
        h = (st["num"] / (st["den"] + 1e-20)).clamp_(min=0.0); corr = a.sec_scale * h * (P - xe)
        cn, gn = corr.norm(), g.norm()
        if cn > gn: corr = corr * (gn / (cn + 1e-12))
        g = g + corr
    if a.clip > 0:
        gn = g.norm(); g = g * torch.clamp(a.clip / (gn + 1e-6), max=1.0)
    if a.opt == "pipemare" and a.mode == "async":
        lr = lr / float(max(tau, 1)) ** (1.0 - min(t / max(5 * warm, 1), 1.0))
    st["t"] += 1; k = st["t"]; b1, b2 = 0.9, 0.999
    st["m"].mul_(b1).add_(g, alpha=1 - b1); st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
    st["Pprev"] = P.clone()
    P = P * (1 - lr * a.wd) - lr * (st["m"] / (1 - b1 ** k)) / ((st["v"] / (1 - b2 ** k)).sqrt() + 1e-8)

# ---------------- communication ----------------
shape = (a.mb, a.ctx, a.d)
def p2p(send_t=None, send_to=None, recv_from=None):
    ops = []; r = None
    if send_t is not None and send_to is not None: ops.append(dist.P2POp(dist.isend, send_t, send_to))
    if recv_from is not None:
        r = torch.empty(shape, device=dev, dtype=torch.bfloat16); ops.append(dist.P2POp(dist.irecv, r, recv_from))
    if ops:
        for q in dist.batch_isend_irecv(ops): q.wait()
    return r

def compute_fwd(xin, xe):
    x = draw(tr, gtr) if rank == 0 else xin.requires_grad_(True)
    y = draw(tr, gtr) if (rank == S - 1 and rank != 0) else None
    with torch.autocast("cuda", dtype=torch.bfloat16): out = torch.func.functional_call(stage, as_dict(xe), (x,))
    return x, out, y, xe
def act(rec): return None if rank == S - 1 else rec[1].detach().to(torch.bfloat16).contiguous()
def compute_bwd(rec, g, scale=1.0):
    x, out, y, xe = rec
    if rank == S - 1: (F.cross_entropy(out.float().reshape(-1, a.vocab), y.reshape(-1)) * scale).backward()
    else: out.backward(g.to(out.dtype))
    return None if rank == 0 else x.grad.to(torch.bfloat16).contiguous()
def leaf(vec): return vec.detach().clone().requires_grad_(True)

def sync_updates(k):   # GPipe: M forwards, M backwards, one update
    for _ in range(k):
        xe = leaf(P); q = []
        for _ in range(a.M):
            rec = compute_fwd(p2p(recv_from=prev), xe); q.append(rec); p2p(send_t=act(rec), send_to=nxt)
        for _ in range(a.M):
            g = p2p(recv_from=nxt); p2p(send_t=compute_bwd(q.pop(0), g, 1.0 / a.M), send_to=prev)
        update(xe.grad.float(), xe.detach())

def async_updates(k):   # 1F1B without flush inside the chunk; the pipeline is drained at the end of the chunk
    w = min(S - 1 - rank, k); rem = k - w; q = []
    def bstep(g):
        rec = q.pop(0); gin = compute_bwd(rec, g); update(rec[3].grad.float(), rec[3].detach()); return gin
    for _ in range(w):
        rec = compute_fwd(p2p(recv_from=prev), leaf(eval_point())); q.append(rec); p2p(send_t=act(rec), send_to=nxt)
    xin = p2p(recv_from=prev) if rem > 0 else None
    for i in range(rem):
        rec = compute_fwd(xin, leaf(eval_point())); q.append(rec)
        g = p2p(send_t=act(rec), send_to=nxt, recv_from=nxt)
        gin = bstep(g)
        if i == rem - 1: p2p(send_t=gin, send_to=prev); xin = None
        else: xin = p2p(send_t=gin, send_to=prev, recv_from=prev)
    for _ in range(w):
        g = p2p(recv_from=nxt); gin = bstep(g); p2p(send_t=gin, send_to=prev)

@torch.no_grad()
def evaluate():
    g = torch.Generator(); g.manual_seed(12345); tot = 0.0; d = as_dict(P)
    for _ in range(a.eval_batches):
        x = draw(va, g) if rank == 0 else p2p(recv_from=prev)
        y = draw(va, g) if (rank == S - 1 and rank != 0) else None
        with torch.autocast("cuda", dtype=torch.bfloat16): out = torch.func.functional_call(stage, d, (x,))
        if rank < S - 1: p2p(send_t=out.to(torch.bfloat16).contiguous(), send_to=nxt)
        else: tot += F.cross_entropy(out.float().reshape(-1, a.vocab), y.reshape(-1)).item()
    return tot / a.eval_batches / math.log(2)

log = []; done = 0; train_secs = 0.0; dist.barrier()
while done < T:
    k = min(a.eval_every, T - done)
    torch.cuda.synchronize(); dist.barrier(); t0 = time.time()
    (sync_updates if a.mode == "sync" else async_updates)(k)
    torch.cuda.synchronize(); dist.barrier(); train_secs += time.time() - t0; done += k
    bpc = evaluate(); ok = bool(torch.isfinite(P).all())
    if rank == S - 1:
        log.append(dict(updates=done, samples=done * a.mb * (a.M if a.mode == "sync" else 1), train_secs=train_secs, val_bpc=bpc)); print(json.dumps(log[-1]), flush=True)
if rank == S - 1: json.dump(dict(args=vars(a), stages=S, log=log), open(fn, "w"))
dist.barrier(); dist.destroy_process_group()
