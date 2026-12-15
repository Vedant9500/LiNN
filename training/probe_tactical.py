#!/usr/bin/env python3
"""Linear probes: do frozen Flash tokens already encode tactical facts?
Targets per square: 4 stored aux masks + opp/own attack + passed-own-pawn.
Layers probed: input embeddings (L0in), after block1, final normed tokens."""
import sys, torch, numpy as np
sys.path.insert(0, "/mnt/data/LiNN/training")
from model import PawnV3Config, PawnV3Transformer

DEV = "cuda"
CKPT = "/mnt/games/lily_v4flash/runs/full1-tail/ema_final.pt"
SHARD = "/mnt/games/lily_v4flash/shards-hf-mpv3-110m/train_00000.bin"
REC = np.dtype([("boards","u1",(64,)),("masks","<u8",(4,)),("q_idx","<u2",(12,)),("q_cp","<i2",(12,)),
                ("v_cp","<i2"),("q_mask","<u2"),("reply_idx","<u2"),("aux","u1",(4,)),("wdl_game","u1"),
                ("flags","u1"),("num_pvs","u1"),("num_scored","u1"),("source_id","u1"),("plies_left","u1")])

N = 16384
a = np.memmap(SHARD, dtype=REC, mode="r")[:N]
boards_np = np.array(a["boards"])                      # (N,64) uint8 canonical
masks_np = np.array(a["masks"])                        # (N,4) u64
aux_np = np.array(a["aux"])                            # (N,4)
print("castle!=0 frac", float((aux_np[:,0]!=0).mean()), "ep!=0", float((aux_np[:,1]!=0).mean()), "hm mean", float(aux_np[:,2].mean()))

boards = torch.tensor(boards_np.astype(np.int64), device=DEV)
masks = torch.tensor(masks_np, device=DEV)             # int64 view bits below via uint64 shifts in torch? use numpy bits
bits = np.unpackbits(np.array(masks_np, dtype="<u8").view(np.uint8), axis=-1)  # not square-ordered; do loop below instead
sq = np.arange(64)
mask_bits = (((masks_np.astype(np.uint64)[:, :, None] >> sq.astype(np.uint64)[None, None, :]) & 1).astype(np.float32))  # (N,4,64)
targets = {"gives_check": mask_bits[:,0], "pinned": mask_bits[:,1], "escape": mask_bits[:,2], "unsafe_check": mask_bits[:,3]}

# --- attack matrix + passed pawn, computed on GPU from board tokens (TinyPawn-style rays) ---
def build_rays():
    rays = torch.full((64,8,7), 64, dtype=torch.long)
    for s in range(64):
        r,c = divmod(s,8)
        for d,(dr,dc) in enumerate([(0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]):
            for k in range(7):
                rr,cc = r+dr*(k+1), c+dc*(k+1)
                if 0<=rr<8 and 0<=cc<8: rays[s,d,k]=rr*8+cc
    return rays.to(DEV)
def leaper(sqs):
    m = torch.zeros(64,64,device=DEV)
    for s in range(64):
        r,c = divmod(s,8)
        for dr,dc in sqs:
            if 0<=r+dr<8 and 0<=c+dc<8: m[s,(r+dr)*8+c+dc]=1.0
    return m
rays = build_rays()
knight_m = leaper([(1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1)])
king_m = leaper([(dr,dc) for dr in (-1,0,1) for dc in (-1,0,1) if dr or dc])
owncap_m = leaper([(1,-1),(1,1)]); oppcap_m = leaper([(-1,-1),(-1,1)])

def los_channels(b):
    B = b.shape[0]
    occ = torch.cat([b!=0, torch.ones(B,1,dtype=torch.bool,device=DEV)],1)
    o = occ[:, rays].to(torch.int8)
    before = torch.cumsum(o,-1,dtype=torch.int8)-o
    valid = rays<64
    flat = (torch.arange(64,device=DEV)[:,None,None]*65+rays)
    vis = ((before==0)&valid).float()
    out = torch.zeros(B,2,64*65,device=DEV)
    for g,sl in enumerate((slice(0,4),slice(4,8))):
        out[:,g,flat[:,sl].reshape(-1)] = vis[:,:,sl].reshape(B,-1)
    return out.view(B,2,64,65)[...,:64]

def attack_matrix(b, los):
    typ = (b-1)%6; has = b>0
    def sel(*ts):
        o = torch.zeros_like(has)
        for t in ts: o |= typ==t
        return (o&has).float()[:,:,None]
    return (los[:,0]*sel(3,4) + los[:,1]*sel(2,4) + knight_m*sel(1) + king_m*sel(5)
            + owncap_m*(b==1).float()[:,:,None] + oppcap_m*(b==7).float()[:,:,None])

with torch.no_grad():
    los = los_channels(boards)
    att = attack_matrix(boards, los)          # (N,64,64) att[i,j]: piece i attacks j (both colors mixed!)
    own = ((boards>=1)&(boards<=6)).float(); opp = (boards>=7).float()
    own_att_on = torch.einsum("bi,bij->bj", own, att)   # own pieces attack j
    opp_att_on = torch.einsum("bi,bij->bj", opp, att)
    targets["opp_attacks_sq"] = (opp_att_on>0).float().cpu().numpy()
    targets["own_attacks_sq"] = (own_att_on>0).float().cpu().numpy()
    # passed own pawn: own pawn (code1) with no opp pawn (code7) ahead (higher rank) on files f-1..f+1
    pg = boards.reshape(-1,8,8)
    own_p = (pg==1); opp_p = (pg==7)
    # opp pawn ahead: cumulative from top
    opp_ahead = torch.flip(torch.cumsum(torch.flip(opp_p.int(),[1]),1) - opp_p.int(), [1])  # ranks strictly above
    opp_ahead_pad = torch.nn.functional.pad(opp_ahead, (1,1))
    blocked = (opp_ahead_pad[:, :, :-2] + opp_ahead_pad[:,:,1:-1] + opp_ahead_pad[:,:,2:]) > 0
    targets["passed_own_pawn"] = (own_p & ~blocked).float().reshape(N,64).cpu().numpy()
    print("passed own pawn prevalence per-square:", float(targets["passed_own_pawn"].mean()))

# --- load Flash, capture tokens at 3 stages ---
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model = PawnV3Transformer(PawnV3Config(**ck["cfg"])).to(DEV).eval()
model.load_state_dict(ck["sd"])
acts = {}
def hook1(m, i, o):
    acts["block1"] = o[0].detach()
h = model.blocks[1].register_forward_hook(hook1)
aux_t = torch.tensor(aux_np[:,:2].astype(np.int64), device=DEV)
feat = {"L0in": [], "block1": [], "final": []}
with torch.no_grad():
    for s in range(0, N, 1024):
        b = boards[s:s+1024]; ax = aux_t[s:s+1024]
        x0 = model.piece(b) + model.square + (model.castle(ax[:,0]) + model.ep(ax[:,1]))[:,None,:]
        feat["L0in"].append(x0.float().cpu())
        x = model.forward_backbone(b, ax)
        feat["block1"].append(acts["block1"][:, :64].float().cpu())
        xn = model.norm(x.float())
        feat["final"].append(xn[:, :64].cpu())
h.remove()
for k in feat: feat[k] = torch.cat(feat[k])
torch.save({"feat": feat, "targets": targets, "boards_np": boards_np}, "/tmp/opencode/probe_cache.pt")
print("cache saved")

try:
    from sklearn.metrics import roc_auc_score
    HAVE_SK = True
except Exception:
    HAVE_SK = False

def auc_np(y, s):
    # rank AUC without sklearn
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(len(s))
    # handle ties roughly (binary features fine)
    pos = y>0.5; npos = pos.sum(); nneg = len(y)-npos
    if npos==0 or nneg==0: return float("nan")
    return float((ranks[pos].sum() - npos*(npos-1)/2) / (npos*nneg))

n_tr = int(N*0.75)
tr = torch.arange(n_tr); te = torch.arange(n_tr, N)
print(f"{'target':<18} {'prev':>6} " + " ".join(f"{k:>8}" for k in feat))
for name, t in targets.items():
    t_t = torch.tensor(t)
    row = []
    for lname, F in feat.items():
        Xtr = F[tr].reshape(-1, F.shape[-1]).to(DEV); ytr = t_t[tr].reshape(-1).to(DEV)
        Xte = F[te].reshape(-1, F.shape[-1]).to(DEV); yte = t_t[te].reshape(-1).numpy()
        lin = torch.nn.Linear(F.shape[-1],1).to(DEV)
        opt = torch.optim.Adam(lin.parameters(), lr=3e-3, weight_decay=1e-4)
        for it in range(300):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xtr).squeeze(-1), ytr)
            loss.backward(); opt.step()
        with torch.no_grad(): s_ = lin(Xte).squeeze(-1).cpu().numpy()
        row.append(auc_np(yte, s_))
    print(f"{name:<18} {float(t.mean()):6.3f} " + " ".join(f"{v:8.3f}" for v in row))
print("columns: L0in(input emb) block1 final")
