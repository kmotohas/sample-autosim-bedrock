"""Train a single model; the best checkpoint minimizes late validation rollout vRMSE."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, RandomSampler

from data import Split, Windows, statistics, subset
from engine import Dynamics, configure, validate
from models import WIDTH


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', choices=WIDTH, required=True)
    cli.add_argument('--train-size', type=int, required=True)
    cli.add_argument('--seed', type=int, default=0)
    cli.add_argument('--lr', type=float, default=1e-4)
    cli.add_argument('--width', type=int)
    cli.add_argument('--data-dir', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    cli.add_argument('--threads', type=int, default=8)
    cli.add_argument('--epochs', type=int)
    cli.add_argument('--updates-per-epoch', type=int, default=200)
    cli.add_argument('--batch-size', type=int)
    return cli


def fit(args):
    configure(args.seed, args.threads)
    start = perf_counter()
    width = args.width if args.width is not None else WIDTH[args.model]
    epochs = args.epochs if args.epochs is not None else (40 if args.model == 'fno' else 50)
    batch = args.batch_size if args.batch_size is not None else (32 if args.model == 'fno' else 12)
    budget = epochs * args.updates_per_epoch
    if min(epochs, batch, args.updates_per_epoch, args.lr) <= 0:
        raise ValueError('training settings must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'best.pt').exists():
        raise FileExistsError(f'checkpoint already exists: {args.out}')
    with Split(args.data_dir / 'train_pool.npz') as train, Split(args.data_dir / 'val.npz') as val:
        rows, order = subset(train, args.train_size)
        (args.out / 'condition_order.json').write_text(json.dumps(order))
        stats = statistics(train, rows)
        model = Dynamics(args.model, width, stats).to(args.device)
        horizon = 4 if args.model == 'unet_multistep' else 1
        windows = Windows(train, rows, horizon)
        sampler = RandomSampler(windows, replacement=True, num_samples=batch * args.updates_per_epoch,
                                generator=torch.Generator().manual_seed(args.seed))
        loader = DataLoader(windows, batch_size=batch, sampler=sampler)
        optimizer = (torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
                     if args.model == 'convnext' else torch.optim.Adam(model.parameters(), lr=args.lr))
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=budget)
        history, best, best_epoch = [], math.inf, 0
        config = dict(model=args.model, width=width, lr=args.lr, seed=args.seed, batch_size=batch,
                      max_updates=budget, max_epochs=epochs, updates_per_epoch=args.updates_per_epoch,
                      train_size=len(rows), train_stride=4, horizon=horizon, patience=5,
                      device=args.device, threads=args.threads, torch=str(torch.__version__))
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for frames, mask, scalars in loader:
                frames, mask, scalars = (value.to(args.device) for value in (frames, mask, scalars))
                target = (frames[:, 4:] - model.mean) / model.scale
                outputs = torch.stack(list(model(frames[:, :4], mask, scalars, horizon)), 1)
                loss = (outputs - target).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
                losses.append(loss.detach())
            score = validate(model, val, args.device)
            mean_loss = torch.stack(losses).mean().item()
            history.append(dict(epoch=epoch, train_loss=mean_loss if math.isfinite(mean_loss) else None,
                                val_vrmse=score if math.isfinite(score) else None))
            if score < best or epoch == 1:
                best, best_epoch = score, epoch
                torch.save(dict(config=config, stats=stats, state=model.state_dict()), args.out / 'best.pt')
            report = dict(config=config, history=history, best_epoch=best_epoch,
                          best_score=best if math.isfinite(best) else None, updates=epoch * args.updates_per_epoch,
                          validation_queries=epoch, elapsed_seconds=perf_counter() - start)
            (args.out / 'training.json').write_text(json.dumps(report, indent=2, allow_nan=False))
            if epoch - best_epoch >= 5:
                break
    return report


if __name__ == '__main__':
    fit(parser().parse_args())
