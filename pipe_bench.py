# Real multi-GPU pipeline-parallel throughput: synchronous GPipe (flush every step) vs asynchronous 1F1B
# (PipeDream-style, no flush, each stage updates right after its own backward pass -> per-stage staleness S-1-s).
# One process per GPU / node.  Launch with srun (or ibrun); rank from SLURM_PROCID or PMI_RANK.
import os, sys, time, json, argparse, torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delayed_dl import TBlock

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="async"); ap.add_argument("--d", type=int, default=768); ap.add_argument("--layers", type=int, default=12)
ap.add_argument("--heads", type=int, default=12); ap.add_argument("--mb", type=int, default=8); ap.add_argument("--M", type=int, default=8)
ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--steps", type=int, default=60); ap.add_argument("--out", default="pipe_bench.jsonl")
a = ap.parse_args()
rank = int(os.environ.get("SLURM_PROCID", os.environ.get("PMI_RANK", 0))); world = int(os.environ.get("SLURM_NTASKS", os.environ.get("PMI_SIZE", 1)))
dist.init_process_group("nccl", rank=rank, world_size=world); torch.cuda.set_device(0); dev = "cuda"
S = world; per = a.layers // S

class Stage(nn.Module):
    def __init__(s, first, last):
        super().__init__(); s.first, s.last = first, last
        if first: s.emb = nn.Embedding(256, a.d); s.pos = nn.Embedding(a.ctx, a.d)
        s.blocks = nn.ModuleList([TBlock(a.d, a.heads) for _ in range(per)])
        if last: s.ln = nn.LayerNorm(a.d); s.head = nn.Linear(a.d, 256)
        s.register_buffer("mask", torch.triu(torch.ones(a.ctx, a.ctx, dtype=torch.bool), 1))
    def forward(s, x):
        if s.first: x = s.emb(x) + s.pos.weight[: x.shape[1]].unsqueeze(0)
        for b in s.blocks: x = b(x, s.mask)
        return s.head(s.ln(x)) if s.last else x

torch.manual_seed(0)
stage = Stage(rank == 0, rank == S - 1).to(dev)
opt = torch.optim.AdamW(stage.parameters(), lr=1e-4)
shape = (a.mb, a.ctx, a.d)
def data(): return torch.randint(0, 256, (a.mb, a.ctx + 1), device=dev)

prev = rank - 1 if rank > 0 else None; nxt = rank + 1 if rank < S - 1 else None

def p2p(send_t=None, send_to=None, recv_from=None):
    # batched point-to-point (Megatron-style): paired send/recv cannot deadlock between neighbouring stages
    ops = []; r = None
    if send_t is not None and send_to is not None: ops.append(dist.P2POp(dist.isend, send_t, send_to))
    if recv_from is not None:
        r = torch.empty(shape, device=dev, dtype=torch.bfloat16); ops.append(dist.P2POp(dist.irecv, r, recv_from))
    if ops:
        for q in dist.batch_isend_irecv(ops): q.wait()
    return r

def compute_fwd(xin):
    if rank == 0:
        b = data(); x, y = b[:, :-1], b[:, 1:]
    else:
        x = xin.requires_grad_(True); y = torch.randint(0, 256, (a.mb, a.ctx), device=dev) if rank == S - 1 else None
    with torch.autocast("cuda", dtype=torch.bfloat16): out = stage(x)
    return x, out, y

def act(rec): return None if rank == S - 1 else rec[1].detach().to(torch.bfloat16).contiguous()

def compute_bwd(rec, g):
    x, out, y = rec
    if rank == S - 1: F.cross_entropy(out.float().reshape(-1, 256), y.reshape(-1)).backward()
    else: out.backward(g.to(out.dtype))
    return None if rank == 0 else x.grad.to(torch.bfloat16).contiguous()

def sync_step():   # GPipe: M forwards, M backwards, one update (pipeline flush)
    q = []
    for _ in range(a.M):
        rec = compute_fwd(p2p(recv_from=prev)); q.append(rec); p2p(send_t=act(rec), send_to=nxt)
    for _ in range(a.M):
        g = p2p(recv_from=nxt); p2p(send_t=compute_bwd(q.pop(0), g), send_to=prev)
    opt.step(); opt.zero_grad(set_to_none=True)

def step(): opt.step(); opt.zero_grad(set_to_none=True)

def async_run(n):   # 1F1B without flush (PipeDream); each stage updates after every micro-batch backward
    warm = min(S - 1 - rank, n); rem = n - warm; q = []
    for _ in range(warm):
        rec = compute_fwd(p2p(recv_from=prev)); q.append(rec); p2p(send_t=act(rec), send_to=nxt)
    xin = p2p(recv_from=prev) if rem > 0 else None
    for i in range(rem):
        rec = compute_fwd(xin); q.append(rec)
        g = p2p(send_t=act(rec), send_to=nxt, recv_from=nxt)          # send forward, receive backward
        gin = compute_bwd(q.pop(0), g); step()
        if i == rem - 1: p2p(send_t=gin, send_to=prev); xin = None
        else: xin = p2p(send_t=gin, send_to=prev, recv_from=prev)    # send backward, receive forward
    for _ in range(warm):
        g = p2p(recv_from=nxt); gin = compute_bwd(q.pop(0), g); step(); p2p(send_t=gin, send_to=prev)

dist.barrier()
for rep in range(2):   # rep 0 = warm-up, rep 1 = timed
    torch.cuda.synchronize(); dist.barrier(); t0 = time.time()
    if a.mode == "sync":
        for _ in range(a.steps): sync_step()
    else:
        async_run(a.steps * a.M)
    torch.cuda.synchronize(); dist.barrier(); el = time.time() - t0
samples = a.steps * a.M * a.mb
if rank == 0:
    rec = dict(mode=a.mode, stages=S, M=a.M, mb=a.mb, d=a.d, layers=a.layers, ctx=a.ctx, seconds=el, samples_per_s=samples / el,
               tokens_per_s=samples * a.ctx / el, updates_per_s=(a.steps if a.mode == "sync" else a.steps * a.M) / el)
    print(json.dumps(rec), flush=True); open(a.out, "a").write(json.dumps(rec) + "\n")
dist.destroy_process_group()
