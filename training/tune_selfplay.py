"""Fine-tune the final v5 block and pq/pk on Stockfish-labeled self-play and replay."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from loss import LossHelperTables, LossV3Config, compute_losses_v3
from model import PawnV3Config, PawnV3Transformer, save_v3_checkpoint
from train import ThermalGuard, load_holdout_index, load_raw_u8_v2
from tune_policy import policy_parameters, sample_rows


def board_keys(rows):
    squares = rows[:, :64].reshape(-1, 8, 8)
    aux = rows[:, 150:152]
    keys = {a.tobytes() + b.tobytes() for a, b in zip(squares, aux)}
    keys.update(a[:, ::-1].tobytes() + b"\0\0" for a in squares[~aux.any(1)])
    return keys


def separate(rows, mistakes):
    """Remove the oversampled subset from the ordinary draw."""
    mask = np.isin(rows.view("V160").ravel(), mistakes.view("V160").ravel())
    if mask.sum() != len(mistakes) or not mask.any() or mask.all():
        raise ValueError(
            "mistakes must be a nonempty proper subset of the self-play rows"
        )
    return rows[~mask]


def prepare(parent, data, steps, seed):
    src = parent["train_args"]
    path = str(data / "shards/train_00000.bin")
    excluded, digest = load_holdout_index(data / "holdout.json", [path], src["puzzles"])
    train = np.delete(load_raw_u8_v2(path), excluded[path], axis=0)
    bad = load_raw_u8_v2(data / "mistakes/train_00000.bin")
    ordinary = separate(train, bad)
    replay = sample_rows(parent, steps * 128, seed, replay_only=True).numpy()
    val = load_raw_u8_v2(data / "shards/val.bin")
    mistakes = load_raw_u8_v2(data / "mistakes/val.bin")
    separate(val, mistakes)
    held = board_keys(val)
    if held.intersection(board_keys(train)) or held.intersection(board_keys(replay)):
        raise ValueError("self-play validation overlap")
    rng = np.random.default_rng(seed)

    def draw(rows, n):
        # Shuffle without replacement for each pass over a source.
        size = steps * n
        indices = np.concatenate(
            [
                rng.permutation(len(rows))
                for _ in range((size + len(rows) - 1) // len(rows))
            ]
        )
        return rows[indices[:size]].reshape(steps, n, 160)

    batches = np.concatenate(
        [draw(bad, 24), draw(ordinary, 104), replay.reshape(steps, 128, 160)], axis=1
    )
    original = load_raw_u8_v2(Path(src["data"].split(",")[0]) / "val.bin")
    check = original[rng.choice(len(original), 4096, replace=False)]
    validation = {
        k: torch.tensor(v)
        for k, v in (("selfplay", val), ("mistakes", mistakes), ("original", check))
    }
    return torch.from_numpy(batches), validation, digest


def run(args):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    guard = ThermalGuard() if dev.type == "cuda" else None
    parent = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    src = parent["train_args"]
    batches, val, digest = prepare(
        parent, Path(args.data).resolve(), args.steps, args.seed
    )
    model = PawnV3Transformer(PawnV3Config(**parent["cfg"])).to(dev)
    model.load_state_dict(parent["sd"], strict=True)
    heads = policy_parameters(model)
    block = list(model.blocks[-1].requires_grad_(True).parameters())
    opt = torch.optim.AdamW(
        [{"params": block}, {"params": heads}], betas=(0.9, 0.95), weight_decay=0
    )
    tables = LossHelperTables(dev)
    # Do not propagate the outcome of the blunder into the pre-move value target.
    cfg = LossV3Config(
        lambda_sf_blend=1.0,
        **{
            k: src[k]
            for k in (
                "tau_pol",
                "sharp_alpha",
                "pol_include_negs",
                "w_neg_pol",
                "neg_pol_min_gap",
                "neg_pol_max_margin",
            )
        },
    )
    eval_cfg = replace(cfg, mirror_aug=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    meta = {
        **vars(args),
        "selfplay_sha256": digest,
        "parent_holdout_sha256": parent["holdout_sha256"],
        "batch": {"mistakes": 24, "ordinary": 104, "replay": 128},
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(
        f"trainable={sum(p.numel() for p in heads + block)} positions={args.steps * 256} device={dev}",
        flush=True,
    )

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        stats = {"step": step}
        for tag, rows in val.items():
            values = []
            for batch in rows.split(256):
                _, m = compute_losses_v3(
                    model, batch.to(dev), eval_cfg, tables, 0.0, want_aux=False
                )
                values.append(torch.stack([m["pol"], m["acc"]]) * len(batch))
            stats[tag + "_pol"], stats[tag + "_acc"] = (
                torch.stack(values).sum(0) / len(rows)
            ).tolist()
        stats["seconds"] = round(time.monotonic() - start, 1)
        line = json.dumps(stats, allow_nan=False)
        print(line, flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            print(line, file=f)
        model.train()

    evaluate(0)
    for step, batch in enumerate(batches, 1):
        if guard:
            guard.check(step - 1)
        scale = min(1.0, step / 20, 4 * (args.steps - step + 1) / args.steps)
        for group, lr in zip(opt.param_groups, (args.block_lr, args.head_lr)):
            group["lr"] = scale * lr
        opt.zero_grad(set_to_none=True)
        loss, m = compute_losses_v3(
            model, batch.to(dev), cfg, tables, 0.0, want_aux=False, compute_acc=False
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads + block, 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 50 == 0:
            print(
                f"step={step}/{args.steps} train_pol={m['pol'].item():.4f} junction={guard.last_mem if guard else None}",
                flush=True,
            )
        if step in (args.steps // 2, args.steps):
            evaluate(step)
            name = "final" if step == args.steps else "half"
            save_v3_checkpoint(
                model, str(out / f"{name}.pt"), {"step": step, "selfplay_tune": meta}
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--seed", type=int, default=86110)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--block-lr", type=float, default=5e-5)
    parser.add_argument("--head-lr", type=float, default=3e-5)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.steps <= 0 or not args.block_lr > 0 or not args.head_lr > 0:
        parser.error("positive steps and learning rates required")
    run(args)
