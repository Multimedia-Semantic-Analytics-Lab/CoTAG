"""Train a Code RM (BSQTokenRewardModel) from a teacher-labelled manifest with ListNet.

Launch with torchrun (one process per GPU, DDP):
    torchrun --nproc_per_node=8 -m token_reward.train \
        --manifest data/teacher_data/manifest.jsonl \
        --tokenizer-path /path/to/UniAR-SFT \
        --output-dir outputs/code_rm

One Code RM is trained per teacher reward. Each optimizer step takes
``batch_size // 8`` prompt groups per GPU (a group is one prompt with all of
its rollouts) and matches the teacher's ranking within each group. An epoch
is ``ceil(len(manifest) / world_size / batch_size)`` steps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from functools import partial

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .dataset import (
    ListwiseTokenRewardDataset,
    TokenRewardDataset,
    collate_listwise_batch,
    collate_reward_batch,
    infer_reward_names,
)
from .losses import evaluate, listnet_loss, save_checkpoint, to_device
from .model import BSQTokenRewardConfig, create_reward_model, infer_code_dim


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Token reward manifest JSONL")
    parser.add_argument("--tokenizer-path", required=True, help="Tokenizer path, usually the UniAR checkpoint dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reward-names-json", default=None,
                        help="Optional JSON list with the single teacher reward head to train")
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-text-length", type=int, default=256)
    parser.add_argument("--max-visual-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Per-GPU size; steps take batch_size // 8 prompt groups")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--listnet-temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--save-every-epochs", type=int, default=0,
                        help="Save checkpoint every N epochs to output_dir/epoch_X/. 0 = only save final.")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to checkpoint dir to resume from (loads model + optimizer + scheduler + epoch)")
    return parser.parse_args()


def main():
    args = parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed + rank)

    reward_names = json.loads(args.reward_names_json) if args.reward_names_json else infer_reward_names(args.manifest)
    if len(reward_names) != 1:
        raise SystemExit(
            f"Train one Code RM per teacher reward; the manifest has {reward_names}. "
            "Pass --reward-names-json '[\"<name>\"]'."
        )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Datasets
    dataset = TokenRewardDataset(args.manifest, tokenizer=tokenizer, reward_names=reward_names)
    if len(dataset) == 0:
        raise ValueError("No trainable examples found in manifest")

    first_codes = dataset[0]["visual_codes"]
    config = BSQTokenRewardConfig(
        vocab_size=len(tokenizer),
        code_dim=infer_code_dim(first_codes),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_text_length=args.max_text_length,
        max_visual_tokens=args.max_visual_tokens,
        pad_token_id=tokenizer.pad_token_id,
        reward_names=reward_names,
        reward_head_weights={name: 1.0 for name in reward_names},
    )

    # Split train/val
    val_size = max(1, int(len(dataset) * args.val_ratio)) if len(dataset) > 1 else 0
    train_size = len(dataset) - val_size
    if val_size > 0:
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed),
        )
    else:
        train_dataset, val_dataset = dataset, None

    val_loader = (
        DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                   num_workers=args.num_workers,
                   collate_fn=partial(collate_reward_batch, tokenizer=tokenizer, max_text_length=args.max_text_length))
        if val_dataset is not None else None
    )

    # Listwise loader: one optimizer step consumes batch_size // 8 prompt groups
    listwise_dataset = ListwiseTokenRewardDataset(
        manifest_path=args.manifest, tokenizer=tokenizer, reward_names=reward_names,
    )
    listnet_batch_size = max(1, args.batch_size // 8)
    listwise_sampler = DistributedSampler(listwise_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    listwise_loader = DataLoader(
        listwise_dataset, batch_size=listnet_batch_size, sampler=listwise_sampler,
        num_workers=args.num_workers,
        collate_fn=partial(collate_listwise_batch, tokenizer=tokenizer, max_text_length=args.max_text_length),
    )
    steps_per_epoch = math.ceil(math.ceil(len(train_dataset) / world_size) / args.batch_size)

    # Model + DDP
    model = create_reward_model(config).to(device)
    model = DDP(model, device_ids=[local_rank])

    # Tensorboard (rank 0 only)
    tb_writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "tensorboard"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * args.warmup_ratio), num_training_steps=total_steps,
    )

    # Resume from checkpoint
    if args.resume_from:
        resume_state = os.path.join(args.resume_from, "training_state.pt")
        if os.path.exists(resume_state):
            state = torch.load(resume_state, map_location=device, weights_only=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            epoch = state["epoch"]
            if rank == 0:
                print(f"Resumed optimizer/scheduler from epoch {epoch}", flush=True)
        model_pt = os.path.join(args.resume_from, "model.pt")
        if os.path.exists(model_pt):
            state_dict = torch.load(model_pt, map_location=device, weights_only=True)
            model.module.load_state_dict(state_dict, strict=False)
            if rank == 0:
                print(f"Resumed model from {args.resume_from}", flush=True)

    if rank == 0:
        print(f"Training: {len(train_dataset)} train / {val_size} val samples, {world_size} GPUs, "
              f"groups per step={listnet_batch_size}, steps per epoch={steps_per_epoch}, "
              f"epochs={args.epochs}", flush=True)
        print(f"Model: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params", flush=True)

    scaler_dtype = torch.bfloat16 if args.bf16 else None
    global_step = 0

    for epoch in range(args.epochs):
        listwise_sampler.set_epoch(epoch)
        model.train()
        epoch_loss_sum = 0.0
        listwise_iter = iter(listwise_loader)
        pbar = tqdm(total=steps_per_epoch, desc=f"epoch {epoch+1}/{args.epochs}", disable=(rank != 0))
        for _ in range(steps_per_epoch):
            try:
                batch = next(listwise_iter)
            except StopIteration:
                listwise_iter = iter(listwise_loader)
                batch = next(listwise_iter)
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=scaler_dtype, enabled=scaler_dtype is not None):
                output = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    visual_codes=batch["visual_codes"],
                    visual_mask=batch["visual_mask"],
                )
                loss = listnet_loss(
                    output["reward"],
                    batch["teacher_rewards"][:, 0],
                    batch["group_sizes"],
                    temperature=args.listnet_temperature,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_loss_sum += loss.item()

            if rank == 0:
                pbar.update(1)
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                tb_writer.add_scalar("train/loss", loss.item(), global_step)
                tb_writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

        if rank == 0:
            tb_writer.add_scalar("epoch/loss", epoch_loss_sum / steps_per_epoch, epoch + 1)

            # Evaluate
            metrics = evaluate(model.module, val_loader, device) if val_loader is not None else {}
            for metric_name, metric_value in metrics.items():
                tb_writer.add_scalar(f"val/{metric_name}", metric_value, epoch + 1)

            # Save checkpoint
            epoch_num = epoch + 1
            training_state = {
                "epoch": epoch_num,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            if args.save_every_epochs > 0 and epoch_num % args.save_every_epochs == 0:
                epoch_dir = os.path.join(args.output_dir, f"epoch_{epoch_num}")
                save_checkpoint(model.module, epoch_dir, metrics)
                torch.save(training_state, os.path.join(epoch_dir, "training_state.pt"))
            save_checkpoint(model.module, args.output_dir, metrics)
            torch.save(training_state, os.path.join(args.output_dir, "training_state.pt"))

    if rank == 0:
        tb_writer.close()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
