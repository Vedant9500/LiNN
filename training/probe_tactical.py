"""Probe frozen square representations. Fit on all squares, score on eligible squares."""

import argparse

import numpy as np
import torch
from loss import REC_DT_V2
from model import PawnV3Config, PawnV3Transformer


def passed_own_pawns(boards):
    """Only higher ranks count, on the same or an adjacent file."""
    grid = boards.reshape(-1, 8, 8)
    opp = (grid == 7).int()
    ahead = opp.flip(1).cumsum(1).flip(1) - opp
    padded = torch.nn.functional.pad(ahead, (1, 1))
    blocked = padded[:, :, :-2] + padded[:, :, 1:-1] + padded[:, :, 2:]
    return ((grid == 1) & (blocked == 0)).reshape(-1, 64)


def auc_ap(labels, scores):
    """Rank AUC and average precision, treating tied predictions as a group."""
    _, group, count = np.unique(scores, return_inverse=True, return_counts=True)
    pos = np.bincount(group, weights=labels, minlength=len(count))
    neg = count - pos
    if not pos.sum() or not neg.sum():
        return float("nan"), float("nan")
    auc = (pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum())
    precision = np.cumsum(pos[::-1]) / np.cumsum(count[::-1])
    return auc, (pos[::-1] * precision).sum() / pos.sum()


@torch.no_grad()
def probe_features(model, boards, aux):
    """Hook both boundaries of the first block, including the true embedded input."""
    feat = {"L0in": [], "block1": [], "final": []}

    def capture_first(module, inputs, output):
        feat["L0in"].append(inputs[0][:, :64].float().cpu())
        feat["block1"].append(output[0][:, :64].float().cpu())

    handle = model.blocks[0].register_forward_hook(capture_first)
    try:
        for b, ax in zip(boards.split(1024), aux.split(1024)):
            x = model.forward_backbone(b, ax)
            feat["final"].append(model.norm(x.float())[:, :64].cpu())
    finally:
        handle.remove()
    return {k: torch.cat(v) for k, v in feat.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="/mnt/games/lily_v4flash/runs/full1-tail/ema_final.pt"
    )
    parser.add_argument(
        "--shard", default="/mnt/games/lily_v4flash/shards-hf-mpv3-110m/train_00000.bin"
    )
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--cache", help="Optional path for the large activation dump")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = args.device
    a = np.memmap(args.shard, dtype=REC_DT_V2, mode="r")[: args.rows]
    n = len(a)
    boards_np = np.array(a["boards"])
    boards = torch.tensor(boards_np, dtype=torch.long, device=device)
    aux = torch.tensor(np.array(a["aux"][:, :2]), dtype=torch.long, device=device)
    mask_bits = ((a["masks"][:, :, None] >> np.arange(64, dtype=np.uint64)) & 1).astype(
        np.float32
    )
    targets = {
        "passed_own_pawn": passed_own_pawns(boards).float().cpu().numpy(),
        "pinned": mask_bits[:, 1],
        "gives_check": mask_bits[:, 0],
        "unsafe_check": mask_bits[:, 3],
        "escape": mask_bits[:, 2],
    }

    # --- attack matrix, computed on GPU from board tokens (TinyPawn-style rays) ---
    def build_rays():
        rays = torch.full((64, 8, 7), 64, dtype=torch.long)
        for s in range(64):
            r, c = divmod(s, 8)
            for d, (dr, dc) in enumerate(
                [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
            ):
                for k in range(7):
                    rr, cc = r + dr * (k + 1), c + dc * (k + 1)
                    if 0 <= rr < 8 and 0 <= cc < 8:
                        rays[s, d, k] = rr * 8 + cc
        return rays.to(device)

    def leaper(sqs):
        m = torch.zeros(64, 64, device=device)
        for s in range(64):
            r, c = divmod(s, 8)
            for dr, dc in sqs:
                if 0 <= r + dr < 8 and 0 <= c + dc < 8:
                    m[s, (r + dr) * 8 + c + dc] = 1.0
        return m

    rays = build_rays()
    knight_m = leaper(
        [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
    )
    king_m = leaper([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc])
    owncap_m = leaper([(1, -1), (1, 1)])
    oppcap_m = leaper([(-1, -1), (-1, 1)])

    def los_channels(b):
        B = b.shape[0]
        occ = torch.cat([b != 0, torch.ones(B, 1, dtype=torch.bool, device=device)], 1)
        o = occ[:, rays].to(torch.int8)
        before = torch.cumsum(o, -1, dtype=torch.int8) - o
        valid = rays < 64
        flat = torch.arange(64, device=device)[:, None, None] * 65 + rays
        vis = ((before == 0) & valid).float()
        out = torch.zeros(B, 2, 64 * 65, device=device)
        for g, sl in enumerate((slice(0, 4), slice(4, 8))):
            out[:, g, flat[:, sl].reshape(-1)] = vis[:, :, sl].reshape(B, -1)
        return out.view(B, 2, 64, 65)[..., :64]

    def attack_matrix(b, los):
        typ = (b - 1) % 6
        has = b > 0

        def sel(*ts):
            o = torch.zeros_like(has)
            for t in ts:
                o |= typ == t
            return (o & has).float()[:, :, None]

        return (
            los[:, 0] * sel(3, 4)
            + los[:, 1] * sel(2, 4)
            + knight_m * sel(1)
            + king_m * sel(5)
            + owncap_m * (b == 1).float()[:, :, None]
            + oppcap_m * (b == 7).float()[:, :, None]
        )

    with torch.no_grad():
        los = los_channels(boards)
        att = attack_matrix(
            boards, los
        )  # (N,64,64) att[i,j]: piece i attacks j (both colors mixed!)
        own = ((boards >= 1) & (boards <= 6)).float()
        opp = (boards >= 7).float()
        own_att_on = torch.einsum("bi,bij->bj", own, att)  # own pieces attack j
        opp_att_on = torch.einsum("bi,bij->bj", opp, att)
        targets["opp_attacks_sq"] = (opp_att_on > 0).float().cpu().numpy()
        targets["own_attacks_sq"] = (own_att_on > 0).float().cpu().numpy()

    own_piece = (boards_np >= 1) & (boards_np <= 6)
    near_king = torch.nn.functional.max_pool2d(
        ((boards == 6) | (boards == 12)).float().view(-1, 1, 8, 8), 3, 1, 1
    )
    eligible = {
        "passed_own_pawn": boards_np == 1,
        "pinned": boards_np != 0,
        "gives_check": own_piece,
        "unsafe_check": own_piece,
        "escape": (boards_np == 0) & near_king.reshape(n, 64).bool().cpu().numpy(),
    }
    del att, los
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = PawnV3Transformer(PawnV3Config(**ck["cfg"])).to(device).eval()
    model.load_state_dict(ck["sd"])
    feat = probe_features(model, boards, aux)
    if args.cache:
        torch.save(
            {"feat": feat, "targets": targets, "boards_np": boards_np}, args.cache
        )
    cut = n * 3 // 4
    print(
        "target             eligible    prev    input AUC/AP   block1 AUC/AP   final AUC/AP"
    )
    for name, y in targets.items():
        ok = eligible.get(name, np.ones_like(boards_np, dtype=bool))[cut:]
        yte = y[cut:][ok]
        ytr = torch.tensor(y[:cut].reshape(-1), device=device)
        row = []
        for X in feat.values():
            Xtr = X[:cut].reshape(-1, X.shape[-1]).to(device)
            Xte = X[cut:][torch.tensor(ok)].to(device)
            lin = torch.nn.Linear(X.shape[-1], 1).to(device)
            opt = torch.optim.Adam(lin.parameters(), lr=3e-3, weight_decay=1e-4)
            for _ in range(300):
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    lin(Xtr).squeeze(-1), ytr
                )
                loss.backward()
                opt.step()
            with torch.no_grad():
                auc, ap = auc_ap(yte, lin(Xte).squeeze(-1).cpu().numpy())
            row.append(f"{auc:.4f}/{ap:.4f}")
        print(
            f"{name:<18} {len(yte):8}  {yte.mean():.4f}   " + "   ".join(row),
            flush=True,
        )


if __name__ == "__main__":
    main()
