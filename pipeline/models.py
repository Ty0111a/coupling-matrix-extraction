"""Модели пайплайна. Новая модель = класс + @register('имя').

Вход: (B, 6, F) — Re/Im S11, S21, S22 (уже очищенные от d^2 и стандартизованные).
Выход: (B, 30) в нормированном виде z in [-1, 1]: 29 элементов M + Q.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

REGISTRY: dict[str, type[nn.Module]] = {}


def register(name: str):
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco


@register('cnn')
class CNN(nn.Module):
    """CNN из статьи: 5 свёрточных блоков по 64 канала + голова 512x2."""

    def __init__(self, n_out: int = 30, n_freq: int = 256, kernel: int = 5,
                 width: int = 64, head: int = 512, blocks: int = 5):
        super().__init__()
        layers, c = [], 6
        for _ in range(blocks):
            layers += [nn.Conv1d(c, width, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(width), nn.ReLU(inplace=True)]
            c = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * n_freq, head), nn.ReLU(inplace=True),
            nn.Linear(head, head), nn.ReLU(inplace=True),
            nn.Linear(head, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class _AttnPoolHead(nn.Module):
    """Голова с attention-pooling: слоты-запросы читают признаки ствола.

    Вход (B, width, F) — карта признаков свёрточного ствола. n_queries обучаемых
    векторов (n_queries, 1, width) расширяются до батча и работают как запросы
    cross-attention к токенам (B, F, width): каждый слот выучивает свой способ
    «прочитать» ось частот, вместо того чтобы тянуть в MLP весь flatten.
    Позиционного кодирования нет: слоты сами задают точки чтения.
    При n_queries=0 attention выключен и голова сводится к обычному flatten —
    это абляция, эквивалентная голове CNN.
    """

    def __init__(self, width: int = 64, n_freq: int = 256, n_out: int = 30,
                 head: int = 512, n_queries: int = 16, n_heads: int = 4):
        super().__init__()
        self.n_queries = n_queries
        if n_queries > 0:
            # (n_queries, 1, width): слоты чтения, расширяются по батчу в forward
            self.queries = nn.Parameter(torch.randn(n_queries, 1, width) * 0.02)
            self.attn = nn.MultiheadAttention(width, n_heads, batch_first=True)
            feat = n_queries * width
        else:
            feat = width * n_freq
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat, head), nn.ReLU(inplace=True),
            nn.Linear(head, head), nn.ReLU(inplace=True),
            nn.Linear(head, n_out))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        if self.n_queries > 0:
            tokens = f.transpose(1, 2)                       # (B, F, width)
            q = self.queries.expand(-1, f.shape[0], -1)      # (B, n_queries, width)
            q = q.transpose(0, 1)
            f, _ = self.attn(q, tokens, tokens)
        return self.mlp(f)


@register('cnn_pool')
class CNNPool(nn.Module):
    """CNN из статьи, но вместо flatten — attention-pooling голова (вариант A).

    Ствол в точности как у CNN: blocks x [Conv1d(6->width), BatchNorm1d, ReLU].
    Голова: n_queries обучаемых слотов читают карту (B, width, F) через
    MultiheadAttention, затем Flatten -> Linear(n_queries*width, head) -> ReLU ->
    Linear(head, head) -> ReLU -> Linear(head, n_out). Параметров ~0.9M против
    8.75M у CNN: исчезает первая линейная голова (64*256 -> 512), которая у CNN
    давала 96 % весов. n_queries=0 включает обычный flatten (абляция).
    """

    def __init__(self, n_out: int = 30, n_freq: int = 256, kernel: int = 5,
                 width: int = 64, head: int = 512, blocks: int = 5,
                 n_queries: int = 16, n_heads: int = 4):
        super().__init__()
        layers, c = [], 6
        for _ in range(blocks):
            layers += [nn.Conv1d(c, width, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(width), nn.ReLU(inplace=True)]
            c = width
        self.features = nn.Sequential(*layers)
        self.head = _AttnPoolHead(width, n_freq, n_out, head, n_queries, n_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def _sinusoidal_pe(max_len: int, width: int) -> torch.Tensor:
    """Синусоидальное позиционное кодирование: (max_len, width).

    Классическая формула Vaswani et al.:
    pe[pos, 2i] = sin(pos / 10000^(2i/width)),
    pe[pos, 2i+1] = cos(pos / 10000^(2i/width)).
    Вычисляется один раз в __init__ и лежит в register_buffer.
    """
    pe = torch.zeros(max_len, width)
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, width, 2, dtype=torch.float32)
                    * (-math.log(10000.0) / width))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
    return pe


@register('cnn_attn')
class CNNAttn(nn.Module):
    """Вариант B: свёрточный ствол -> self-attention по частоте -> attention-pooling.

    Ствол как у CNN (5 x [Conv1d, BatchNorm1d, ReLU]), но последний блок идёт
    с шагом ``attn_stride``: при F=256, k=5, padding=2, stride=2 остаётся
    F'=128 токенов. Дальше к токенам добавляется синусоидальное позиционное
    кодирование (PE) и идут ``attn_layers`` pre-LN Transformer-блоков
    (self-attention по частотной оси, все частоты видят друг друга с
    разделяемыми весами). Наконец — голова ``_AttnPoolHead`` из варианта A:
    n_queries обучаемых слотов читают токены через cross-attention.

    PE обязателен: без него self-attention перестановочно-инвариантен, а
    положение резонансных пиков — основной признак задачи. При
    ``attn_layers=0`` блоки выключены, и модель вырождается в «ствол со
    stride + attention-pooling» — это sanity-check и абляция, эквивалентная
    варианту A при ``attn_stride=1``.

    Вход (B, 6, 256), выход (B, 30) в z in [-1, 1].
    """

    def __init__(self, n_out: int = 30, n_freq: int = 256, kernel: int = 5,
                 width: int = 64, head: int = 512, blocks: int = 5,
                 n_queries: int = 16, n_heads: int = 4, attn_layers: int = 2,
                 attn_stride: int = 2, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        layers, c = [], 6
        for i in range(blocks):
            # шаг только у последнего блока: остальные сохраняют ось частот
            stride = attn_stride if i == blocks - 1 else 1
            layers += [nn.Conv1d(c, width, kernel, stride=stride,
                                 padding=kernel // 2),
                       nn.BatchNorm1d(width), nn.ReLU(inplace=True)]
            c = width
        self.features = nn.Sequential(*layers)

        # длина токенов после ствола (для проверок и flatten-абляции головы)
        n_tok = n_freq
        for i in range(blocks):
            stride = attn_stride if i == blocks - 1 else 1
            n_tok = (n_tok + 2 * (kernel // 2) - kernel) // stride + 1
        self.n_tokens = n_tok

        # PE на всю сетку n_freq; в forward берётся срез под фактическое F'
        self.register_buffer('pe', _sinusoidal_pe(n_freq, width).unsqueeze(0))

        if attn_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=width, nhead=n_heads, dim_feedforward=ff_mult * width,
                dropout=dropout, activation='gelu', batch_first=True,
                norm_first=True)
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=attn_layers, enable_nested_tensor=False)
        else:
            self.encoder = None

        # голова варианта A; n_freq здесь — длина входа головы (F'), т.к. при
        # n_queries=0 она вырождается в flatten ширины F'*width
        self.head = _AttnPoolHead(width=width, n_freq=n_tok, n_out=n_out,
                                  head=head, n_queries=n_queries, n_heads=n_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)                                  # (B, width, F')
        if z.shape[-1] > self.pe.shape[1]:
            raise ValueError(f'токенов {z.shape[-1]} больше max_len PE '
                             f'{self.pe.shape[1]}')
        tokens = z.transpose(1, 2) + self.pe[:, :z.shape[-1]]
        if self.encoder is not None:
            tokens = self.encoder(tokens)
        # голова варианта A ждёт карту (B, width, F'), поэтому возвращаем оси
        return self.head(tokens.transpose(1, 2))


class _BasicBlock(nn.Module):
    """Остаточный блок для 1-D сигнала: два Conv-BN и обход (1x1 при смене каналов)."""

    def __init__(self, cin: int, cout: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, kernel, stride, kernel // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(cout, cout, kernel, 1, kernel // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idt = x if self.short is None else self.short(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + idt)


@register('resnet')
class ResNet1D(nn.Module):
    """ResNet для спектральных входов: stem + 3 стадии остаточных блоков + голова.

    Вход (B, 6, F), выход (B, n_out). Две стадии с шагом 2 уменьшают длину в 4 раза,
    поэтому голова получает 256·(F/4) признаков при width=64.
    """

    def __init__(self, n_out: int = 30, n_freq: int = 256, width: int = 64,
                 head: int = 512, blocks: tuple = (2, 2, 2), kernel: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(6, width, 7, 1, 3, bias=False),
            nn.BatchNorm1d(width), nn.ReLU(inplace=True))
        stages, cin = [], width
        for si, nb in enumerate(blocks):
            cout = width * (2 ** si)
            for bi in range(nb):
                stages.append(_BasicBlock(cin, cout, kernel,
                                          stride=2 if (bi == 0 and si > 0) else 1))
                cin = cout
        self.stages = nn.Sequential(*stages)
        feat = cin * max(n_freq // 4, 1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat, head), nn.ReLU(inplace=True),
            nn.Linear(head, head), nn.ReLU(inplace=True),
            nn.Linear(head, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stages(self.stem(x)))


@register('pidnn')
class PIDNN(nn.Module):
    """Physics-informed DNN для извлечения матрицы связи (Sci. Rep. 16:17192, 2026).

    Архитектура из статьи: вход — модули отклика (|S11| и |S21|; можно взять и
    |S22| или полные Re/Im), затем пять скрытых слоёв по 50 нейронов с tanh,
    выход — 30 значений z ∈ [-1, 1] (29 элементов M + Q). Физика в этой схеме
    живёт не в слоях, а в функции потерь: прямой расчёт S(M, Q) сравнивается с
    откликом из входа (pipeline/physics.py, ключи train.physics_weight и
    train.physics_kind), поэтому модель можно обучать без меток.

    Модули считаются в физических единицах: статистики стандартизации входа
    лежат буферами input_mean/input_std и попадают в state_dict, поэтому
    инференс (evaluate.py) восстанавливает их вместе с весами.
    """

    INPUTS = {'mag': (0, 1), 'mag3': (0, 1, 2), 'complex': ()}

    def __init__(self, n_out: int = 30, n_freq: int = 256,
                 hidden: tuple = (50, 50, 50, 50, 50), input: str = 'mag',
                 out_act: str = 'tanh', dropout: float = 0.0):
        super().__init__()
        if input not in self.INPUTS:
            raise KeyError(f'Неизвестный вход PIDNN {input!r}; есть: {sorted(self.INPUTS)}')
        self.input = input
        n_in = 6 * n_freq if input == 'complex' else len(self.INPUTS[input]) * n_freq
        self.register_buffer('input_mean', torch.zeros(6))
        self.register_buffer('input_std', torch.ones(6))
        layers, c = [], n_in
        for h in hidden:
            layers += [nn.Linear(c, h), nn.Tanh()]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            c = h
        layers += [nn.Linear(c, n_out)]
        if out_act == 'tanh':
            layers += [nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def set_input_stats(self, mean, std) -> 'PIDNN':
        """Записать среднее/СКО входа (6 каналов) в буферы модели."""
        with torch.no_grad():
            self.input_mean.copy_(torch.as_tensor(
                mean, dtype=self.input_mean.dtype, device=self.input_mean.device))
            self.input_std.copy_(torch.as_tensor(
                std, dtype=self.input_std.dtype, device=self.input_std.device))
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input == 'complex':
            feats = x.flatten(1)
        else:
            xp = x.permute(0, 2, 1)                      # (B, F, 6)
            s = xp * self.input_std + self.input_mean    # физические единицы
            feats = torch.cat(
                [torch.sqrt(s[..., 2 * c] ** 2 + s[..., 2 * c + 1] ** 2)
                 for c in self.INPUTS[self.input]], dim=1)
        return self.net(feats)


@register('mlp')
class MLP(nn.Module):
    """Базовая линия: полносвязная сеть без свёрток."""

    def __init__(self, n_out: int = 30, n_freq: int = 256, width: int = 1024,
                 blocks: int = 3, kernel: int = 3, head: int = 512):
        super().__init__()
        layers, c = [], 6 * n_freq
        for _ in range(blocks):
            layers += [nn.Linear(c, width), nn.ReLU(inplace=True)]
            c = width
        layers += [nn.Linear(c, n_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.flatten(x, 1))


def build(cfg: dict, n_out: int, n_freq: int) -> nn.Module:
    cfg = dict(cfg)
    name = cfg.pop('name')
    if name not in REGISTRY:
        raise KeyError(f'Неизвестная модель {name!r}; есть: {sorted(REGISTRY)}')
    return REGISTRY[name](n_out=n_out, n_freq=n_freq, **cfg)


def encode(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Признаки до регрессионной головы — контракт inference-time refinement.

    Refinement замораживает ствол и дообучает только `head`, поэтому ему нужен
    доступ к карте признаков. У `cnn`/`cnn_pool`/`cnn_attn` это `features`,
    у `resnet` ствол разложен на `stem` + `stages`. Общий вход позволяет
    прогонять refine на любой модели с такой парой «ствол + голова».
    """
    if hasattr(model, 'features'):
        return model.features(x)
    if hasattr(model, 'stem') and hasattr(model, 'stages'):
        return model.stages(model.stem(x))
    raise AttributeError(
        f'{type(model).__name__}: нет ни .features, ни .stem+.stages — '
        'refinement требует отдельный ствол и отдельную голову')
