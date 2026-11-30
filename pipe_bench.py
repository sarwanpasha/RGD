# Real multi-GPU pipeline-parallel throughput: synchronous GPipe (flush every step) vs asynchronous 1F1B
# (PipeDream-style, no flush, each stage updates right after its own backward pass -> per-stage staleness S-1-s).
# One process per GPU / node. Launch with srun; rank from SLURM_PROCID or PMI_RANK.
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

def fwd(buf):
    if rank == 0:
        b = data(); x, y = b[:, :-1], b[:, 1:]
    else:
        x = torch.empty(shape, device=dev, dtype=torch.bfloat16); dist.recv(x, rank - 1); x.requires_grad_(True); y = None
        if rank == S - 1: y = torch.randint(0, 256, (a.mb, a.ctx), device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16): out = stage(x)
    if rank < S - 1: dist.send(out.detach().to(torch.bfloat16).contiguous(), rank + 1)
    buf.append((x, out, y))

def bwd(buf):
    x, out, y = buf.pop(0)
    if rank == S - 1:
        loss = F.cross_entropy(out.float().reshape(-1, 256), y.reshape(-1)); loss.backward()
    else:
        gr = torch.empty(shape, device=dev, dtype=torch.bfloat16); dist.recv(gr, rank + 1); out.backward(gr.to(out.dtype))
    if rank > 0: dist.send(x.grad.to(torch.bfloat16).contiguous(), rank - 1)

def sync_step():   # GPipe: M forwards, M backwards, one update (pipeline flush)
    buf = []
    for _ in range(a.M): fwd(buf)
    for _ in range(a.M): bwd(buf)
    opt.step(); opt.zero_grad(set_to_none=True)

def async_run(n_mb):   # 1F1B without flush; each stage steps after every micro-batch backward
    buf = []; warm = S - 1 - rank
    for _ in range(warm): fwd(buf)
    for _ in range(n_mb - warm):
        fwd(buf); bwd(buf); opt.step(); opt.zero_grad(set_to_none=True)
    for _ in range(warm): bwd(buf); opt.step(); opt.zero_grad(set_to_none=True)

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
