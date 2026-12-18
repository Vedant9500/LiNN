"""Paired v5 policy-head pilot on a holdout-checked MultiPV training source."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from loss import (
    IDX_PAD,
    UNSCORED_NON_PV,
    LossHelperTables,
    LossV3Config,
    close_policy_rows,
    compute_losses_v3,
    material_from_boards,
    unpack_raw_records_v2_gpu,
)
from model import PawnV3Config, PawnV3Transformer, save_v3_checkpoint
from train import ThermalGuard, load_holdout_index, load_raw_u8_v2


def close_mask(raw, tables):
    boards, _, idx, cp, _, neg, _, _, _, _, n, scored, *_ = unpack_raw_records_v2_gpu(
        raw
    )
    mask = (
        (tables.slot_range < scored[:, None])
        & (idx != IDX_PAD)
        & (cp > UNSCORED_NON_PV)
    )
    return close_policy_rows(
        cp,
        material_from_boards(boards, tables.mat_weights),
        n,
        tables.slot_range < n[:, None],
        mask,
        neg,
    )


def sample_rows(parent, positions, seed, *, replay_only=False):
    """Draw disjoint blocks, targeting close decisions on half the rows unless replay_only."""
    src = parent["train_args"]
    dirs = [Path(spec.split("*")[0]) for spec in src["data"].split(",")]
    files = [sorted(map(str, d.glob("train_*.bin"))) for d in dirs]
    all_files = [path for group in files for path in group]
    excluded, digest = load_holdout_index(
        src["holdout_index"], all_files, src["puzzles"]
    )
    if not digest or parent["holdout_sha256"] != digest:
        raise ValueError("parent checkpoint and holdout index differ")
    # The first source is v5's large MultiPV dataset. Replay includes tactical rows.
    rng = np.random.default_rng(seed)
    shards = {p: load_raw_u8_v2(p) for p in files[0]}
    block = 16384
    blocks = [
        (p, start) for p, raw in shards.items() for start in range(0, len(raw), block)
    ]
    rng.shuffle(blocks)
    tables = LossHelperTables("cpu")
    data = np.empty((positions, 160), dtype=np.uint8)
    mid = 0 if replay_only else positions // 2
    targeted, replay = 0, mid
    for p, start in blocks:
        chunk = shards[p][start : start + block]
        banned = np.asarray(excluded[p], dtype=np.int64) - start
        chunk = np.delete(chunk, banned[(banned >= 0) & (banned < len(chunk))], axis=0)
        chunk = chunk[rng.permutation(len(chunk))]
        # Reserve half of each block for replay before filtering the targeted half.
        half = len(chunk) if replay_only else len(chunk) // 2
        take = min(positions - replay, half)
        data[replay : replay + take] = chunk[:take]
        replay += take
        if targeted < mid:
            candidates = chunk[half:]
            close = candidates[close_mask(torch.from_numpy(candidates), tables).numpy()]
            take = min(mid - targeted, len(close))
            data[targeted : targeted + take] = close[:take]
            targeted += take
        if replay == positions and targeted == mid:
            rng.shuffle(data)
            return torch.from_numpy(data)
    raise ValueError("insufficient clean MultiPV positions for this pilot")


def policy_parameters(model):
    model.requires_grad_(False)
    for head in (model.pq, model.pk):
        head.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def apply_policy_delta(model, parent, control):
    """Subtract the matched control update from the tuned pq/pk weights."""
    for key, param in model.named_parameters():
        if key.startswith(("pq.", "pk.")):
            param.copy_(parent[key].to(param) + (param - control[key].to(param)))


def run(args):
    torch.set_num_threads(4)
    parent = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    src = parent["train_args"]
    cfg = LossV3Config(
        **{
            key: src[key]
            for key in (
                "tau_pol",
                "sharp_alpha",
                "pol_include_negs",
                "w_neg_pol",
                "neg_pol_min_gap",
                "neg_pol_max_margin",
            )
        },
        mirror_aug=not src["no_mirror"],
    )
    candidate = replace(cfg, policy_cp_mix=args.mix)
    dev = torch.device(args.device)
    guard = ThermalGuard() if dev.type == "cuda" else None
    tables = LossHelperTables(dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = sample_rows(parent, args.positions, args.seed)
    steps = len(rows) // args.batch

    def save(model, name, mix):
        save_v3_checkpoint(
            model,
            str(out / f"{name}.pt"),
            {
                "step": steps,
                "holdout_sha256": parent["holdout_sha256"],
                "train_args": {**src, "policy_cp_mix": mix},
                "policy_tune": {**vars(args), "mix": mix, "arm": name},
            },
        )

    for name, loss_cfg in (("control", cfg), ("ranked", candidate)):
        torch.manual_seed(args.seed)  # repeat initialization and augmentation draws
        model = PawnV3Transformer(PawnV3Config(**parent["cfg"])).to(dev).eval()
        model.load_state_dict(parent["sd"], strict=True)
        params = policy_parameters(model)
        opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0)
        print(
            f"{name} trainable={sum(p.numel() for p in params)} mix={loss_cfg.policy_cp_mix}"
        )
        for step, batch in enumerate(rows.split(args.batch)):
            if guard:
                guard.check(step)
            opt.param_groups[0]["lr"] = args.lr * min(
                1.0, (step + 1) / 20, 4 * (steps - step) / steps
            )
            opt.zero_grad(set_to_none=True)
            loss, metrics = compute_losses_v3(
                model,
                batch.to(dev),
                loss_cfg,
                tables,
                0.0,
                want_aux=False,
                compute_acc=False,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if step % 100 == 0 or step == steps - 1:
                print(
                    f"{name} {step + 1}/{steps} pol={metrics['pol'].item():.5f}",
                    flush=True,
                )
        save(model, name, loss_cfg.policy_cp_mix)
        if name == "control":
            control = model.state_dict()

    apply_policy_delta(model, parent["sd"], control)
    save(model, "delta", args.mix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument(
        "out", help="New output directory for control.pt, ranked.pt and delta.pt"
    )
    parser.add_argument("--positions", type=int, default=512000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--mix", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if (
        args.positions <= 0
        or args.batch <= 0
        or args.positions % args.batch
        or not args.lr > 0
    ):
        parser.error(
            "use a positive learning rate and a positive whole number of batches"
        )
    run(args)
