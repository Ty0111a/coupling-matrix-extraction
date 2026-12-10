"""Обучение обратной модели M,Q <- S. Запуск: python -m pipeline.train --config ..."""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from . import data, models

ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_split(cfg: dict, split: dict, n: int):
    """Загрузить разбиение и (по флагу data.deembed) снять известный d^2."""
    f_hz, S, M, Q, meta = data.load_split(ROOT / split['dir'], limit=n)
    if cfg['data'].get('deembed', True):
        X = data.deembed(S, f_hz)
        del S  # сырые каналы больше не нужны — освобождаем ~половину пика
    else:
        X = S
    return f_hz, X, M, Q, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--resume', default=None,
                    help='last.pt или best.pt: продолжить обучение (нужны только веса — тоже работает)')
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    run_dir = ROOT / (args.out or cfg['out'])
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, run_dir / 'config.yaml')
    log = (run_dir / 'train.log').open('a', buffering=1)

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + '\n')

    set_seed(cfg.get('seed', 42))
    device = torch.device(cfg.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        say('CUDA недоступна, переключаюсь на CPU')
        device = torch.device('cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dcfg = cfg['data']
    t0 = time.time()
    f_hz, Xtr, Mtr, Qtr, meta = prepare_split(cfg, dcfg['train'], dcfg['n_train'])
    if Mtr is None:
        raise SystemExit('В train нет эталонных M и Q — нужен синтетический кэш')
    mean, std = data.input_stats(Xtr)
    Xtr = data.to_model_input(data.normalize_inplace(Xtr, mean, std))
    Ttr = data.targets(Mtr, Qtr)
    lo, hi = data.target_stats(Ttr)
    Ztr = data.norm_targets(Ttr, lo, hi)
    say(f'данные: train {len(Xtr)} за {time.time()-t0:.1f} с, форма входа {Xtr.shape[1:]}')

    if dcfg.get('n_val'):
        _, Xv, Mv, Qv, _ = prepare_split(cfg, dcfg['val'], dcfg['n_val'])
        assert Mv is not None
        Xv = data.to_model_input(data.normalize_inplace(Xv, mean, std))
        Zv = data.norm_targets(data.targets(Mv, Qv), lo, hi)
        say(f'данные: val {len(Xv)}')
    else:
        Xv, Zv = None, None

    np.savez(run_dir / 'stats.npz', f_hz=f_hz, input_mean=mean, input_std=std,
             target_lo=lo, target_hi=hi)

    tcfg = cfg['train']
    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ztr))
    loader = DataLoader(train_ds, batch_size=tcfg['batch_size'], shuffle=True,
                        num_workers=tcfg.get('num_workers', 4),
                        pin_memory=(device.type == 'cuda'), drop_last=True,
                        persistent_workers=tcfg.get('num_workers', 4) > 0)
    model = models.build(cfg['model'], n_out=Ztr.shape[1], n_freq=len(f_hz)).to(device)
    if hasattr(model, 'set_input_stats'):
        model.set_input_stats(mean, std)   # PIDNN: модули |S| в физических единицах
    n_params = sum(p.numel() for p in model.parameters())
    say(f'модель: {cfg["model"]["name"]}, {n_params/1e6:.2f}M параметров, device={device}')

    opt = torch.optim.Adam(model.parameters(), lr=tcfg['lr'],
                           weight_decay=tcfg.get('weight_decay', 0.0))
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=tcfg['lr_step'],
                                            gamma=tcfg['lr_gamma'])
    start_epoch, best, history, resumed = 0, float('inf'), [], False
    if args.resume:
        rpath = Path(args.resume)
        rpath = rpath if rpath.is_absolute() else ROOT / rpath
        rck = torch.load(rpath, map_location=device, weights_only=False)
        model.load_state_dict(rck['model'])
        if 'opt' in rck:
            opt.load_state_dict(rck['opt'])
            resumed = True
        if 'sched' in rck:
            sched.load_state_dict(rck['sched'])
        start_epoch = int(rck.get('epoch', 0))
        best = float(rck.get('best', float('inf')))
        history = list(rck.get('history', []))
        rng = rck.get('rng')
        if rng:
            try:
                torch.set_rng_state(torch.as_tensor(rng['torch'], dtype=torch.uint8))
                if device.type == 'cuda' and rng.get('cuda'):
                    torch.cuda.set_rng_state_all(
                        [torch.as_tensor(t, dtype=torch.uint8) for t in rng['cuda']])
                np.random.set_state(rng['numpy'])
                random.setstate(rng['python'])
            except Exception as exc:  # разные версии torch трактуют ByteTensor по-разному
                say(f'RNG не восстановлен ({type(exc).__name__}); порядок батчей будет новым')
        say(f'продолжение с {rpath}: эпоха {start_epoch}, {"оптимизатор восстановлен" if resumed else "оптимизатор новый"}')

    loss_name = tcfg.get('loss', 'huber')
    if loss_name == 'mse':
        lossf = torch.nn.MSELoss()
    elif loss_name == 'huber':
        lossf = torch.nn.HuberLoss(delta=tcfg['huber_delta'])
    else:
        raise SystemExit(f'Неизвестная функция потерь: {loss_name!r} (huber | mse)')
    say(f'loss: {loss_name}')

    # Полная потеря = label_weight·L(метки) + physics_weight·‖S(M,Q) − S_вход‖.
    # Вторая часть — физика PIDNN: метки не нужны, отклик считается напрямую.
    label_w = float(tcfg.get('label_weight', 1.0))
    phys_w = float(tcfg.get('physics_weight', 0.0))
    if label_w <= 0 and phys_w <= 0:
        raise SystemExit('label_weight и physics_weight не могут быть нулевыми одновременно')
    phys = None
    if phys_w > 0:
        from .physics import PhysicsLoss
        phys_kind = tcfg.get('physics_kind', 'complex')
        phys = PhysicsLoss(f_hz, mean, std, lo, hi,
                           deembed=cfg['data'].get('deembed', True),
                           kind=phys_kind,
                           chunk=int(tcfg.get('physics_chunk', 32))).to(device)
        say(f'физическая потеря: {phys_kind}, вес {phys_w}')

    def compute_loss(pred: torch.Tensor, xb: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        loss = pred.new_zeros(())
        if label_w > 0:
            loss = loss + label_w * lossf(pred.float(), zb.float())
        if phys is not None:
            loss = loss + phys_w * phys(pred, xb)
        return loss

    amp = tcfg.get('amp', 'bf16')
    use_amp = amp == 'bf16' and device.type == 'cuda'
    budget = tcfg['max_minutes'] * 60
    min_epochs = tcfg.get('min_epochs', 1)
    started = time.time()

    for epoch in range(start_epoch + 1, tcfg['epochs'] + 1):
        model.train()
        t_epoch, total, seen = time.time(), 0.0, 0
        for xb, zb in loader:
            xb = xb.to(device, non_blocking=True)
            zb = zb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                pred = model(xb)
            loss = compute_loss(pred, xb, zb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            seen += len(xb)
        sched.step()
        tr_loss = total / max(seen, 1)
        vl = None
        if Xv is not None:
            model.eval()
            acc, cnt = 0.0, 0
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                for i in range(0, len(Xv), 2048):
                    xb = torch.from_numpy(Xv[i:i+2048]).to(device)
                    zb = torch.from_numpy(Zv[i:i+2048]).to(device)
                    acc += compute_loss(model(xb), xb, zb).item() * len(xb)
                    cnt += len(xb)
            vl = acc / max(cnt, 1)
            if vl < best:
                best = vl
                torch.save({'model': model.state_dict(), 'cfg': cfg}, run_dir / 'best.pt')
        dt = time.time() - t_epoch
        history.append({'epoch': epoch, 'train_loss': tr_loss, 'val_loss': vl,
                        'lr': sched.get_last_lr()[0], 'sec': round(dt, 2)})
        say(f'эпоха {epoch:3d}: train {tr_loss:.5f}  val {vl if vl is None else round(vl,5)}  '
            f'lr {sched.get_last_lr()[0]:.2e}  {dt:.1f} с  (всего {(time.time()-started)/60:.1f} мин)')
        (run_dir / 'history.json').write_text(json.dumps(history, indent=1))
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'epoch': epoch, 'best': best,
                    'history': history, 'cfg': cfg,
                    'rng': {'torch': torch.get_rng_state(),
                            'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                            'numpy': np.random.get_state(), 'python': random.getstate()}},
                   run_dir / 'last.pt')
        if time.time() - started > budget and epoch >= min_epochs and vl is not None:
            say(f'бюджет {tcfg["max_minutes"]} мин исчерпан на эпохе {epoch}')
            break

    say(f'лучший val loss: {best:.6f}; чекпойнт {run_dir/"best.pt"}')
    print(json.dumps({'run': str(run_dir), 'best_val': best, 'epochs': len(history),
                      'minutes': round((time.time()-started)/60, 2)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
