# LossFunc: delayed-gradient deep learning sims (pipeline staleness / async random delays)
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, sys, time, math, argparse, collections
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p

# ---------------- models ----------------
class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = nn.BatchNorm2d(o)
        s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
        s.sh = nn.Sequential() if st == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))
    def forward(s, x):
        y = F.relu(s.b1(s.c1(x))); y = s.b2(s.c2(y)); return F.relu(y + s.sh(x))

class ResNet18(nn.Module):
    def __init__(s, nc=10, w=64):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        cfg = [(w, w, 1), (w, w, 1), (w, 2*w, 2), (2*w, 2*w, 1), (2*w, 4*w, 2), (4*w, 4*w, 1), (4*w, 8*w, 2), (8*w, 8*w, 1)]
        s.blocks = nn.ModuleList([Block(*c) for c in cfg]); s.fc = nn.Linear(8 * w, nc)
    def forward(s, x):
        x = s.stem(x)
        for b in s.blocks: x = b(x)
        return s.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))
    def stage_modules(s):  # in forward order
        return [s.stem] + list(s.blocks) + [s.fc]

class TBlock(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.ln1 = nn.LayerNorm(d); s.att = nn.MultiheadAttention(d, h, batch_first=True)
        s.ln2 = nn.LayerNorm(d); s.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(s, x, mask):
        y = s.ln1(x); x = x + s.att(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + s.mlp(s.ln2(x))

class CharLM(nn.Module):
    def __init__(s, V=256, d=384, L=6, h=6, ctx=256):
        super().__init__(); s.emb = nn.Embedding(V, d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.ModuleList([TBlock(d, h) for _ in range(L)]); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, V)
        s.register_buffer("mask", torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), 1))
    def forward(s, x):
        T = x.shape[1]; z = s.emb(x) + s.pos.weight[:T].unsqueeze(0)
        for b in s.blocks: z = b(z, s.mask[:T, :T])
        return s.head(s.ln(z))
    def stage_modules(s):
        return [nn.ModuleList([s.emb, s.pos]), *s.blocks, nn.ModuleList([s.ln, s.head])]

class CharCls(nn.Module):
    """byte-level transformer encoder for sequence classification (masked mean pooling, pad byte = 0)"""
    def __init__(s, ncls, V=256, d=256, L=4, h=4, ctx=512):
        super().__init__(); s.emb = nn.Embedding(V, d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.ModuleList([TBlock(d, h) for _ in range(L)]); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, ncls)
    def forward(s, x):
        T = x.shape[1]; z = s.emb(x) + s.pos.weight[:T].unsqueeze(0)
        for b in s.blocks: z = b(z, None)
        m = (x != 0).unsqueeze(-1).to(z.dtype)
        return s.head(s.ln((z * m).sum(1) / m.sum(1).clamp(min=1.0)))
    def stage_modules(s):
        return [nn.ModuleList([s.emb, s.pos]), *s.blocks, nn.ModuleList([s.ln, s.head])]

# ---------------- data ----------------
DATA = os.environ.get("LF_DATA", "data")
def cifar(dev):
    import torchvision
    tr = torchvision.datasets.CIFAR10(DATA, train=True, download=False); te = torchvision.datasets.CIFAR10(DATA, train=False, download=False)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1); std = torch.tensor([0.247, 0.243, 0.261]).view(1, 3, 1, 1)
    f = lambda d: ((torch.tensor(d.data).permute(0, 3, 1, 2).float() / 255 - mean) / std).to(dev)
    return f(tr), torch.tensor(tr.targets).to(dev), f(te), torch.tensor(te.targets).to(dev)

def holdout(args, Xtr, Ytr, Xte, Yte):
    # --val_holdout N: evaluate on N held-out training images (fixed split) instead of the test set
    if args.val_holdout <= 0: return Xtr, Ytr, Xte, Yte
    pm = torch.randperm(Xtr.shape[0], generator=torch.Generator().manual_seed(1234)).to(Xtr.device)
    hv, ht = pm[:args.val_holdout], pm[args.val_holdout:]
    return Xtr[ht], Ytr[ht], Xtr[hv], Ytr[hv]

def augment(x):
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5; x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect"); i, j = np.random.randint(0, 9, 2)
    return xp[:, :, i:i+32, j:j+32]   # batch-level random crop (fast)

def load_bytes(dev, name):
    # byte-level corpus: enwik8, protein (UniProtKB/Swiss-Prot sequences), dna (human chr21)
    if os.path.exists(f"{DATA}/{name}.train.bin"):   # pre-tokenized corpus (uint16 token ids)
        tr = np.fromfile(f"{DATA}/{name}.train.bin", dtype=np.uint16); va = np.fromfile(f"{DATA}/{name}.val.bin", dtype=np.uint16)
        return torch.from_numpy(tr.astype(np.int64)).to(dev), torch.from_numpy(va.astype(np.int64)).to(dev)
    raw = np.fromfile(f"{DATA}/{name}", dtype=np.uint8); n = raw.size
    tr, va = raw[:int(0.9 * n)], raw[int(0.9 * n):int(0.95 * n)]
    return torch.from_numpy(tr.astype(np.int64)).to(dev), torch.from_numpy(va.astype(np.int64)).to(dev)

class INetBatches(torch.utils.data.Dataset):
    """ImageNet memmap (N,R,R,3) uint8 -> random mini-batches (sampled with replacement, like the other tasks)"""
    def __init__(s, root, R, bs, T, seed): s.root, s.R, s.bs, s.T, s.seed = root, R, bs, T, seed; s.X = None
    def __len__(s): return s.T
    def __getitem__(s, k):
        if s.X is None: s.X = np.load(f"{s.root}/train_x_r{s.R}.npy", mmap_mode="r"); s.Y = np.load(f"{s.root}/train_y.npy")
        idx = np.sort(np.random.default_rng((s.seed, k)).integers(0, s.X.shape[0], s.bs))
        return torch.from_numpy(np.ascontiguousarray(s.X[idx])), torch.from_numpy(s.Y[idx].astype(np.int64))

INET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255; INET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
def inet_augment(xb, out=128):
    """per-sample RandomResizedCrop(scale 0.25-1, ratio 3/4-4/3) + horizontal flip, on the GPU"""
    from torchvision.ops import roi_align
    x = xb.cuda(non_blocking=True).permute(0, 3, 1, 2).float(); n, _, H, W = x.shape; d = x.device
    area = torch.empty(n, device=d).uniform_(0.25, 1.0) * H * W
    logr = torch.empty(n, device=d).uniform_(math.log(3 / 4), math.log(4 / 3)); r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(8, W); h = torch.sqrt(area / r).clamp(8, H)
    x0 = torch.rand(n, device=d) * (W - w); y0 = torch.rand(n, device=d) * (H - h)
    boxes = torch.stack([torch.arange(n, device=d, dtype=torch.float), x0, y0, x0 + w, y0 + h], 1)
    x = roi_align(x, boxes, (out, out), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = torch.rand(n, device=d) < 0.5; x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    return ((x - INET_MEAN.to(d)) / INET_STD.to(d)).contiguous()

def inet_model():
    import torchvision
    m = torchvision.models.resnet50(weights=None, zero_init_residual=True)
    blocks = [b for l in (m.layer1, m.layer2, m.layer3, m.layer4) for b in l]
    m.stage_modules = lambda: [nn.ModuleList([m.conv1, m.bn1]), *blocks, m.fc]
    return m

# ---------------- optimizers on flat vectors ----------------
class FlatOpt:
    """name in: sgdm nag dcasgd wpred fhb fhb_sb adamw fadamw fadamw_sb wpred_adamw adan
    (*_sb: same-batch gradient forecast is formed in the training loop; the optimizer then acts as sgdm / adamw)"""
    def __init__(s, name, n, dev, lr, wd, beta=0.9, alpha_vec=None, dbeta=0.9, dc_lam=0.04, betas=(0.9, 0.999)):
        s.name, s.lr, s.wd, s.beta, s.alpha, s.dbeta, s.dc_lam, s.betas = name, lr, wd, beta, alpha_vec, dbeta, dc_lam, betas
        z = lambda: torch.zeros(n, device=dev)
        s.m = z(); s.t = 0
        if "adam" in name or name == "adan": s.v = z()
        if name in ("fhb", "fadamw", "adan"): s.d = z(); s.gprev = None
        if name == "adan": s.mn = z()
    def step(s, p, g, p_stale=None, lr=None, tau_scale=None):
        lr = s.lr if lr is None else lr; s.t += 1; n = s.name
        if n in ("fhb", "fadamw"):
            if s.gprev is not None:
                s.d.mul_(s.dbeta).add_(g - s.gprev, alpha=1 - s.dbeta)
            s.gprev = g.clone()
            a = s.alpha if tau_scale is None else s.alpha * tau_scale
            g = g + a * s.d / (1 - s.dbeta ** max(s.t - 1, 1))
        if n == "dcasgd" and p_stale is not None:
            g = g + s.dc_lam * g * g * (p - p_stale)
        if n == "nagpp":   # Ajanthan et al. 2025, Eq. 10: w+ = w + b(w - w_prev) - lr(1-b) g(delayed look-ahead)
            g = g + s.wd * p
            if not hasattr(s, "pprev"): s.pprev = p.clone()
            d = s.beta * (p - s.pprev); s.pprev = p.clone()
            p.add_(d).sub_((1 - s.beta) * lr * g)
        elif n in ("sgdm", "nag", "dcasgd", "wpred", "fhb", "fhb_sb", "fsec", "fhyb", "pipemare"):
            g = g + s.wd * p
            s.m.mul_(s.beta).add_(g)
            upd = g + s.beta * s.m if n == "nag" else s.m
            p.sub_(upd * lr)
        elif n in ("adamw", "fadamw", "wpred_adamw", "fadamw_sb", "fsec_adamw", "fhyb_adamw", "pipemare_adamw", "nagpp_adamw"):
            b1, b2 = s.betas
            s.m.mul_(b1).add_(g, alpha=1 - b1); s.v.mul_(b2).addcmul_(g, g, value=1 - b2)
            mh = s.m / (1 - b1 ** s.t); vh = s.v / (1 - b2 ** s.t)
            p.mul_(1 - lr * s.wd).sub_(lr * mh / vh.sqrt().add_(1e-8))
        elif n == "adan":   # Xie et al. 2024, beta1=0.02, beta2=0.08, beta3=0.01 (their convention)
            b1, b2, b3 = 0.02, 0.08, 0.01
            dg = torch.zeros_like(g) if s.gprev is None else g - s.gprev; s.gprev = g.clone()
            s.m.mul_(1 - b1).add_(g, alpha=b1); s.d.mul_(1 - b2).add_(dg, alpha=b2)
            s.v.mul_(1 - b3).add_((g + (1 - b2) * dg) ** 2, alpha=b3)
            c1, c2, c3 = 1 - (1 - b1) ** s.t, 1 - (1 - b2) ** s.t, 1 - (1 - b3) ** s.t
            upd = (s.m / c1 + (1 - b2) * s.d / c2) / ((s.v / c3).sqrt() + 1e-8)
            p.add_(upd, alpha=-lr).div_(1 + lr * s.wd)

# ---------------- training with simulated staleness ----------------
def stage_slices(model, S):
    """split forward-ordered modules into S contiguous stages with ~equal module (layer) counts"""
    mods = model.stage_modules(); sizes = [sum(p.numel() for p in m.parameters()) for m in mods]
    groups = np.array_split(np.arange(len(mods)), S); out = []; off = 0
    for gidx in groups:
        n = int(sum(sizes[i] for i in gidx)); out.append((off, off + n)); off += n
    return out

def train(args):
    dev = "cuda"; torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    if args.task == "cifar":
        Xtr, Ytr, Xte, Yte = cifar(dev); Xtr, Ytr, Xte, Yte = holdout(args, Xtr, Ytr, Xte, Yte); model = ResNet18().to(dev)
        steps_per_ep = Xtr.shape[0] // args.bs; T = args.epochs * steps_per_ep
    elif args.task == "imagenet":
        root = f"{DATA}/imagenet"; model = inet_model().to(dev)
        Xte = np.load(f"{root}/val_x_r{args.res}.npy", mmap_mode="r"); Yte = torch.from_numpy(np.load(f"{root}/val_y.npy").astype(np.int64)).to(dev)
        steps_per_ep = 1281167 // args.bs; T = args.epochs * steps_per_ep
        loader = iter(torch.utils.data.DataLoader(INetBatches(root, args.res, args.bs, T, args.seed), batch_size=None, shuffle=False,
                                                  num_workers=args.workers, pin_memory=True, prefetch_factor=4, persistent_workers=True))
    elif args.task == "cls":
        Z = np.load(f"{DATA}/{args.data}.npz")
        Xtr, Ytr = torch.from_numpy(Z["Xtr"].astype(np.int64)).to(dev), torch.from_numpy(Z["ytr"].astype(np.int64)).to(dev)
        Xte, Yte = torch.from_numpy(Z["Xte"].astype(np.int64)).to(dev), torch.from_numpy(Z["yte"].astype(np.int64)).to(dev)
        model = CharCls(int(Z["ytr"].max()) + 1, d=args.d_model, L=args.n_layers, h=args.n_heads, ctx=Xtr.shape[1]).to(dev); T = args.steps
    else:
        tr, va = load_bytes(dev, args.data); model = CharLM(V=args.vocab, d=args.d_model, L=args.n_layers, h=args.n_heads, ctx=args.ctx).to(dev); T = args.steps
    params = [p for p in model.parameters()]
    # check parameter registration order matches forward-order stage modules
    so = [p for m in model.stage_modules() for p in m.parameters()]
    assert len(so) == len(params) and all(a is b for a, b in zip(so, params)), "param order mismatch"
    P = p2v(params).detach().clone(); n = P.numel()
    S = args.stages
    sl = stage_slices(model, S)
    if args.delay_mode == "pipeline":     # PipeDream-style async: stage s (0=first) is (S-1-s) * k steps stale
        taus = [args.delay_unit * (S - 1 - s) for s in range(S)]
    else:
        taus = [0] * S
    maxtau = max(max(taus), 2 * args.mean_delay if args.delay_mode == "random" else 0) + 2
    tau_vec = torch.zeros(n, device=dev)
    for (a, b), t in zip(sl, taus): tau_vec[a:b] = t
    alpha_vec = args.gamma * tau_vec if args.delay_mode == "pipeline" else torch.full((n,), args.gamma, device=dev)
    opt = FlatOpt(args.opt, n, dev, args.lr, args.wd, beta=args.beta, alpha_vec=alpha_vec, dbeta=args.dbeta)
    hist = collections.deque([P.clone() for _ in range(maxtau + 1)], maxlen=maxtau + 1)  # hist[-1] = current
    la = 0.99 if args.opt == "nagpp_adamw" else args.beta          # delayed Nesterov look-ahead coefficient
    if args.opt == "nagpp_adamw": opt.betas = (0.99, 0.999)
    stage_scale = torch.ones(n, device=dev)                          # PipeMare T1: lr_s = lr / tau_s^{p_k}
    for (a, b), t_ in zip(sl, taus): stage_scale[a:b] = float(max(t_, 1))
    sec = dict(num=torch.zeros(n, device=dev), den=torch.zeros(n, device=dev), g=None, x=None)   # secant curvature state
    log = []; diag = []; t0 = time.time(); warm = int(0.03 * T)
    rng = np.random.default_rng(args.seed)
    for t in range(T):
        lr = args.lr * (t + 1) / warm if t < warm else args.lr * 0.5 * (1 + math.cos(math.pi * (t - warm) / (T - warm)))
        # ---- assemble stale (possibly predicted) weights ----
        tau_scale = None
        sb = args.opt.endswith("_sb")
        if args.delay_mode == "pipeline":
            Pst = torch.empty_like(P); Pst1 = torch.empty_like(P) if sb else None
            for (a, b), tau in zip(sl, taus):
                x0, x1 = hist[-1 - tau][a:b], hist[-2 - tau][a:b]
                if args.opt.startswith("wpred") or args.opt.startswith("fhyb"): Pst[a:b] = x0 + (args.gamma * tau) * (x0 - x1)
                elif args.opt.startswith("nagpp"): Pst[a:b] = x0 + la * (x0 - x1)
                else: Pst[a:b] = x0
                if sb: Pst1[a:b] = x1
            alpha_now = alpha_vec
        elif args.delay_mode == "random":
            tau = int(rng.integers(0, 2 * args.mean_delay + 1)); tau_scale = float(tau)
            x0, x1 = hist[-1 - tau], hist[-2 - tau]
            # weight prediction must commit to a delay before it is known -> uses the mean delay
            if args.opt.startswith("wpred") or args.opt.startswith("fhyb"): Pst = x0 + (args.gamma * args.mean_delay) * (x0 - x1)
            elif args.opt.startswith("nagpp"): Pst = x0 + la * (x0 - x1)
            else: Pst = x0
            Pst1 = x1 if sb else None
            alpha_now = args.gamma * tau      # same-batch forecast uses the delay observed on arrival
        else:
            Pst = P; Pst1 = P if sb else None; alpha_now = 0.0
        # ---- gradient on current batch at stale weights ----
        if args.task == "cifar":
            idx = torch.randint(0, Xtr.shape[0], (args.bs,), device=dev)
            batch = (augment(Xtr[idx]).contiguous(), Ytr[idx])
        elif args.task == "cls":
            idx = torch.randint(0, Xtr.shape[0], (args.bs,), device=dev); batch = (Xtr[idx], Ytr[idx])
        elif args.task == "imagenet":
            xb, yb = next(loader); batch = (inet_augment(xb, args.crop), yb.to(dev, non_blocking=True))
        else:
            ix = torch.randint(0, tr.numel() - args.ctx - 1, (args.bs,), device=dev)
            batch = (torch.stack([tr[i:i+args.ctx] for i in ix]), torch.stack([tr[i+1:i+1+args.ctx] for i in ix]))
        def grad_at(vec):
            v2p(vec, params)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if args.task in ("cifar", "cls"): l = F.cross_entropy(model(batch[0]).float(), batch[1])
                elif args.task == "imagenet": l = F.cross_entropy(model(batch[0]).float(), batch[1], label_smoothing=0.1)
                else: l = F.cross_entropy(model(batch[0]).float().view(-1, args.vocab), batch[1].view(-1))
            model.zero_grad(set_to_none=True); l.backward()
            return l, torch.cat([p.grad.reshape(-1) for p in params]).float()
        loss, g = grad_at(Pst)
        if sb:   # same-batch finite difference: g(x_{t-tau}) + alpha * (g(x_{t-tau}) - g(x_{t-tau-1})) on one mini-batch
            _, g1 = grad_at(Pst1)
            g = g + alpha_now * (g - g1)
        if args.opt.startswith("fsec") or args.opt.startswith("fhyb"):
            # FoMo-secant: diagonal secant curvature h ~ E[dg*dx]/E[dx*dx] from consecutive (evaluation point, gradient) pairs,
            # then forecast the gradient to the CURRENT weights using the exactly known displacement P - Pst (any delay).
            if sec["g"] is not None:
                dx = Pst - sec["x"]; dg = g - sec["g"]
                sec["num"].mul_(0.99).add_(dg * dx, alpha=0.01); sec["den"].mul_(0.99).add_(dx * dx, alpha=0.01)
            sec["g"], sec["x"] = g.clone(), Pst.clone()
            hcur = (sec["num"] / (sec["den"] + 1e-20)).clamp_(min=0.0)
            corr = (args.gamma if args.opt.startswith("fsec") else 1.0) * args.sec_scale * hcur * (P - Pst)
            cn, gn_ = corr.norm(), g.norm()
            if cn > gn_: corr = corr * (gn_ / (cn + 1e-12))
            g = g + corr
        if args.diag_every and t % args.diag_every == 0 and args.delay_mode != "none":
            # interpretability probe: fidelity of the applied gradient vs. the true current gradient, per pipeline stage
            _, gt = grad_at(P.clone())
            segs = sl if args.delay_mode == "pipeline" else [(0, n)]
            diag.append(dict(step=t, cos=[float(F.cosine_similarity(g[a:b], gt[a:b], dim=0)) for a, b in segs],
                             relerr=[float((g[a:b] - gt[a:b]).norm() / (gt[a:b].norm() + 1e-12)) for a, b in segs],
                             tau=(taus if args.delay_mode == "pipeline" else [tau_scale])))
        if args.clip > 0:
            gn = g.norm(); g = g * torch.clamp(args.clip / (gn + 1e-6), max=1.0)
        p_stale = hist[-1 - (taus[0] if args.delay_mode == "pipeline" else 0)]
        if args.opt == "dcasgd" and args.delay_mode != "none": p_stale = Pst
        if args.opt.startswith("pipemare"):
            pk = 1.0 - min(t / max(5 * warm, 1), 1.0); lr = lr / (stage_scale if args.delay_mode == "pipeline" else float(max(tau_scale, 1.0))) ** pk   # random delays: scale by the realized delay
        opt.step(P, g, p_stale=p_stale, lr=lr, tau_scale=tau_scale)
        if not torch.isfinite(P).all():
            log.append(dict(step=t, diverged=True)); break
        hist.append(P.clone())
        if (t + 1) % args.eval_every == 0 or t == T - 1:
            log.append(dict(step=t + 1, loss=float(loss), **evaluate(args, model, params, P, locals()), secs=time.time() - t0))
            print(json.dumps(log[-1]), flush=True)
    return log, diag

@torch.no_grad()
def evaluate(args, model, params, P, L):
    v2p(P, params); model.eval(); out = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if args.task == "cifar":
            Xte, Yte = L["Xte"], L["Yte"]; correct = 0
            for i in range(0, Xte.shape[0], 1000):
                correct += (model(Xte[i:i+1000]).argmax(1) == Yte[i:i+1000]).sum().item()
            out["test_acc"] = correct / Xte.shape[0]
        elif args.task == "imagenet":
            Xte, Yte = L["Xte"], L["Yte"]; c1 = c5 = 0; o = (args.res - args.crop) // 2
            for i in range(0, Xte.shape[0], 500):
                xb = torch.from_numpy(np.ascontiguousarray(Xte[i:i+500, o:o+args.crop, o:o+args.crop])).cuda().permute(0, 3, 1, 2).float()
                lo = model(((xb - INET_MEAN.cuda()) / INET_STD.cuda()).contiguous()).float(); top = lo.topk(5, 1).indices; y = Yte[i:i+500]
                c1 += (top[:, 0] == y).sum().item(); c5 += (top == y[:, None]).any(1).sum().item()
            out["test_acc"] = c1 / Xte.shape[0]; out["top5"] = c5 / Xte.shape[0]
        elif args.task == "cls":
            Xte, Yte = L["Xte"], L["Yte"]; correct = 0
            for i in range(0, Xte.shape[0], 256):
                correct += (model(Xte[i:i+256]).argmax(1) == Yte[i:i+256]).sum().item()
            out["test_acc"] = correct / Xte.shape[0]
        else:
            va = L["va"]; tot = 0.0; g = torch.Generator(device="cuda"); g.manual_seed(0)
            for _ in range(20):
                ix = torch.randint(0, va.numel() - args.ctx - 1, (64,), device="cuda", generator=g)
                xb = torch.stack([va[i:i+args.ctx] for i in ix]); yb = torch.stack([va[i+1:i+1+args.ctx] for i in ix])
                tot += F.cross_entropy(model(xb).float().view(-1, args.vocab), yb.view(-1)).item()
            out["val_bpc"] = tot / 20 / math.log(2)
    model.train(); return out

def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="cifar"); ap.add_argument("--opt", default="sgdm")
    ap.add_argument("--lr", type=float, default=0.1); ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--beta", type=float, default=0.9); ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--dbeta", type=float, default=0.9); ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--delay_mode", default="pipeline"); ap.add_argument("--stages", type=int, default=1)
    ap.add_argument("--delay_unit", type=int, default=1); ap.add_argument("--mean_delay", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d_model", type=int, default=384); ap.add_argument("--n_layers", type=int, default=6); ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--res", type=int, default=144); ap.add_argument("--crop", type=int, default=128); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--val_holdout", type=int, default=0)
    ap.add_argument("--sec_scale", type=float, default=1.0)   # curvature inflation factor for the secant correction
    ap.add_argument("--data", default="enwik8"); ap.add_argument("--diag_every", type=int, default=0)
    ap.add_argument("--tag", default="run"); ap.add_argument("--out", default=os.environ.get("LF_OUT", "results"))
    return ap.parse_args(argv)

def run_one(argv):
    args = get_args(argv); os.makedirs(args.out, exist_ok=True)
    fn = f"{args.out}/{args.tag}.json"
    if os.path.exists(fn): return fn
    try:
        log, diag = train(args); err = None
    except Exception as e:
        import traceback; log = []; diag = []; err = traceback.format_exc()
    json.dump(dict(args=vars(args), log=log, diag=diag, err=err), open(fn if err is None else fn[:-5] + ".err", "w")); return fn

if __name__ == "__main__":
    # usage: python delayed_dl.py JOBFILE WORKER_ID NWORKERS  -> runs every NWORKERS-th line (each line = argv)
    jf, wid, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    lines = [l.split() for l in open(jf) if l.strip()]
    for i, argv in enumerate(lines):
        if i % nw == wid:
            print("RUN", i, " ".join(argv), flush=True); print(run_one(argv), flush=True)
