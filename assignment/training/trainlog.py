"""Human-readable training logs, TensorBoard curves and a curves.png fallback.

    log = TrainLogger(out_dir, total_steps)
    log.info('train frames 841,147 | val frames 82,711')
    log.train(step, loss=0.123, lr=3e-4, grad=0.8)            # every log interval
    log.val(step, loss=0.130, type_acc=0.979, goal_err=0.003)  # every eval
    log.close()

Writes, in out_dir:
  train.log    the same plain-text lines that are printed, e.g.
               step   2000/20000 | train loss 0.1234 | lr 3.0e-04 | grad 0.85 | 41.2 it/s | ETA 12m
               val    2000/20000 | loss 0.1300 | type_acc 97.9% | goal_err 0.0031
  tb/train, tb/val
               TensorBoard runs with the same tags, so train and val curves overlay:
               tensorboard --logdir out_dir/tb
  curves.png   train vs val loss plus every other val metric, rewritten at each val call
               (works without TensorBoard installed)
"""
from collections import defaultdict
import math
from pathlib import Path
import time

PERCENT_KEYS = ('acc', 'frac', 'retrieval', 'flicker')


def _fmt(key, value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return f'{key} n/a'
    if isinstance(value, int):
        return f'{key} {value:,}'
    if any(key.endswith(k) or f'{k}_' in key for k in PERCENT_KEYS) and 0 <= value <= 1:
        return f'{key} {100*value:.1f}%'
    if key == 'lr' or (value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e4)):
        return f'{key} {value:.2e}'
    return f'{key} {value:.4f}'


def _duration(seconds):
    seconds = int(seconds)
    if seconds >= 3600:
        return f'{seconds//3600}h{seconds % 3600//60:02d}m'
    return f'{seconds//60}m' if seconds >= 60 else f'{seconds}s'


class TrainLogger:
    def __init__(self, out_dir, total_steps, tensorboard=True):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.total = total_steps
        self.file = open(self.out/'train.log', 'a')
        self.history = defaultdict(list)      # 'train/loss' -> [(step, value)]
        self.width = len(str(total_steps))
        self.t_start = self.t_last = time.time()
        self.step_last = 0
        self.writers = {}
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writers = {k: SummaryWriter(str(self.out/'tb'/k)) for k in ('train', 'val')}
            except ImportError:
                self.info('TensorBoard is not installed (pip install tensorboard); writing curves.png only')

    def info(self, text):
        print(text, flush=True)
        self.file.write(text+'\n')
        self.file.flush()

    def _record(self, split, step, values):
        for k, v in values.items():
            if v is None or not isinstance(v, (int, float)) or (isinstance(v, float) and math.isnan(v)):
                continue
            self.history[f'{split}/{k}'].append((step, float(v)))
            if split in self.writers:
                self.writers[split].add_scalar(k, float(v), step)

    def train(self, step, **values):
        """values: loss first, then anything else (lr, grad, loss terms). Adds speed and ETA."""
        now = time.time()
        speed = (step-self.step_last)/max(now-self.t_last, 1e-9)
        self.t_last, self.step_last = now, step
        eta = (self.total-step)/max(speed, 1e-9)
        self._record('train', step, values)
        parts = [f'step {step:>{self.width}d}/{self.total}'] + \
                [_fmt(('train ' if k == 'loss' else '')+k, v) for k, v in values.items()] + \
                [f'{speed:.1f} it/s', f'ETA {_duration(eta)}']
        self.info(' | '.join(parts))

    def val(self, step, **values):
        self._record('val', step, values)
        self.info(' | '.join([f'val  {step:>{self.width}d}/{self.total}'] +
                             [_fmt(k, v) for k, v in values.items()]))
        for w in self.writers.values():
            w.flush()
        self.plot()

    def plot(self):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            return
        val_keys = [k.split('/', 1)[1] for k in self.history if k.startswith('val/')]
        panels = ['loss'] + [k for k in val_keys if k != 'loss']
        cols = min(3, len(panels))
        rows = math.ceil(len(panels)/cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 3.4*rows), squeeze=False)
        for ax, key in zip(axes.flat, panels):
            for split, style in (('train', dict(lw=1, alpha=.8)), ('val', dict(lw=2, marker='o', ms=3))):
                pts = self.history.get(f'{split}/{key}')
                if pts:
                    ax.plot(*zip(*pts), label=split, **style)
            ax.set_title(key)
            ax.set_xlabel('step')
            ax.grid(alpha=.3)
            if key == 'loss' or 'loss' in key:
                ax.set_yscale('log')
            ax.legend(fontsize=8)
        for ax in list(axes.flat)[len(panels):]:
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(self.out/'curves.png', dpi=90)
        plt.close(fig)

    def close(self):
        self.info(f'done in {_duration(time.time()-self.t_start)}')
        for w in self.writers.values():
            w.close()
        self.file.close()
