"""Вспомогательные расчёты к итоговому приложению к кейсу 2 (05.12.2026).

Это реализация прямой модели и метрик, а не алгоритм извлечения параметров.
Порядок узлов M: резонаторы 1..12, порт 1 (13), порт 2 (14).
В Python индексы начинаются с нуля. POSITIONS задаёт порядок 29 независимых
элементов: 12 диагональных, 11 соседних связей, 4 перекрёстных, 2 с портами.
Соглашение: A = R + U/(Q*FBW) + 1j*(Omega*U - M).
Здесь q соответствует ненагруженной добротности Q_u из приложения.

Зависимости: Python 3, NumPy; для чтения S2P также требуется scikit-rf.
    python -m pip install numpy scikit-rf

Запуск:
    python case02_reference.py --self-check
    python case02_reference.py --check-s2p test/te_000000.s2p

--check-s2p проверяет прямой расчёт по эталонным M и Q одного синтетического
примера. Это не проверка метода извлечения. Для одного примера R² не определён
и выводится как null. Для оценки выборки используйте response_metrics с
массивами формы (N, F, 2, 2); N определяется по переданным данным.
Синтетические и электродинамические данные оценивают раздельно.

read_labels читает эталонные параметры синтетического набора. При обучении
их используют только для train; val и test имеют назначение, указанное
в приложении. Алгоритм извлечения получает только f_hz и s, без меток.
Для электродинамических файлов эталонные M и Q неизвестны: read_labels,
parameter_metrics и --check-s2p к ним неприменимы. read_s2p, forward_s
и response_metrics подходят для обоих наборов.
"""
from pathlib import Path
import argparse
import itertools
import json
import re
import numpy as np

F0_HZ = 12.73e9
BW_HZ = 41e6
# Раздел 4.2: одинаковые постоянные для входного и выходного участков
# в обоих наборах данных. Фазовый сдвиг — в радианах, затухание — в неперах;
# каждое значение относится к одному прохождению участка.
PHASE_A = 0.0165
PHASE_B = 0.545
ETA_A = -0.00015
ETA_B = 0.0026
GROUPS = {
    'diagonal': [(i, i) for i in range(12)],
    'near': [(i, i+1) for i in range(11)],
    'cross': [(1, 10), (2, 9), (3, 8), (4, 7)],
    'ports': [(0, 12), (11, 13)],
}
POSITIONS = [p for group in GROUPS.values() for p in group]
MASK = np.zeros((14, 14), dtype=bool)
for _i, _j in POSITIONS:
    MASK[_i, _j] = MASK[_j, _i] = True
SIGNS = np.array([list(x)+[1, 1] for x in itertools.product([-1, 1], repeat=12)])
SIGN_PRODUCTS = np.array([SIGNS[:, i]*SIGNS[:, j] for i, j in POSITIONS]).T


def read_s2p(path):
    """Частоты в Гц и комплексный массив (F, 2, 2).

    scikit-rf учитывает Hz/GHz из заголовка; дополнительный перевод единиц
    после чтения не нужен. s[:, 0, 0] = S11, s[:, 1, 0] = S21,
    s[:, 0, 1] = S12, s[:, 1, 1] = S22.
    """
    import skrf as rf
    ntw = rf.Network(str(path))
    if ntw.nports != 2:
        raise ValueError('Ожидается файл с S-параметрами двухпортового устройства')
    return ntw.f.copy(), ntw.s.copy()


def read_labels(path):
    """Прочитать 29 элементов M и Q из синтетического файла с метками.

    Поля выбираются по именам, независимо от порядка в заголовке.
    Возвращаются матрица (14, 14) и число q; служебные поля не используются.
    """
    text = Path(path).read_text(encoding='utf-8-sig')
    match = re.search(r'^!\s*Parameters\s*=\s*\{([^}]*)\}', text, re.M)
    if match is None:
        raise ValueError('Не найдена строка Parameters с эталонными M и Q; '
                         'нужен синтетический файл с метками')
    fields = dict(item.strip().split('=', 1) for item in match.group(1).split(';') if item.strip())
    required = [f'M{i+1}_{j+1}' for i, j in POSITIONS] + ['Q']
    missing = [name for name in required if name not in fields]
    if missing:
        raise ValueError('Нет эталонных параметров: ' + ', '.join(missing)
                         + '. Для электродинамического набора M и Q неизвестны.')
    m = np.zeros((14, 14), dtype=float)
    for i, j in POSITIONS:
        value = float(fields[f'M{i+1}_{j+1}'])
        m[i, j] = m[j, i] = value
    q = float(fields['Q'])
    validate_parameters(m, q)
    return m, q


def validate_parameters(m, q):
    m = np.asarray(m)
    if m.shape != (14, 14) or m.dtype.kind not in 'fiu' or not np.isfinite(m).all():
        raise ValueError('M должна быть конечной вещественной матрицей 14 x 14')
    if not np.allclose(m, m.T, atol=1e-10, rtol=0):
        raise ValueError('M должна быть симметричной')
    if np.any(np.abs(m[~MASK]) > 1e-10):
        raise ValueError('Обнаружены элементы вне заданной топологии')
    q = np.asarray(q)
    if q.ndim != 0 or q.dtype.kind not in 'fiu' or not np.isfinite(q) or q <= 0:
        raise ValueError('Q должна быть положительным конечным вещественным числом')


def forward_s(f_hz, m, q):
    """Прямой расчёт на произвольной положительной частотной сетке в Гц.

    Все расчёты выполняются в float64/complex128. Параметры входного и
    выходного участков фиксированы и одинаковы для обоих наборов.
    Их влияние уже включено в возвращаемые S-параметры; повторно применять
    множитель d² не нужно. Модель предназначена для диапазона из приложения.
    """
    validate_parameters(m, q)
    f_hz = np.asarray(f_hz)
    if f_hz.dtype.kind not in 'fiu':
        raise ValueError('Частоты должны быть вещественными числами в герцах')
    f_hz = np.asarray(f_hz, dtype=np.float64)
    m = np.asarray(m, dtype=float)
    q = float(q)
    if f_hz.ndim != 1 or len(f_hz) == 0 or not np.isfinite(f_hz).all() or np.any(f_hz <= 0):
        raise ValueError('Нужен непустой вектор положительных конечных частот')
    fbw = BW_HZ/F0_HZ
    omega = (f_hz/F0_HZ - F0_HZ/f_hz)/fbw
    u = np.diag([1.0]*12 + [0.0, 0.0])
    r = np.diag([0.0]*12 + [1.0, 1.0])
    a = r + u/(q*fbw) + 1j*(omega[:, None, None]*u - m)
    rhs = np.broadcast_to(np.eye(14)[:, 12:], (len(f_hz), 14, 2))
    b = np.linalg.solve(a, rhs)[:, 12:, :]
    s = 2*b
    s[:, 0, 0] = 1 - 2*b[:, 0, 0]
    s[:, 1, 1] = 1 - 2*b[:, 1, 1]
    phi = PHASE_A*omega + PHASE_B
    eta = ETA_A*omega + ETA_B
    d = np.exp(-eta - 1j*phi)
    return s*d[:, None, None]**2


def response_metrics(s_true, s_pred):
    """R² и magnitude MAE для одного набора: массивы (N, F, 2, 2).

    Используются только S11, S21, S22; среднее для R² берётся по N,
    отдельно для каждой частоты и коэффициента. R² вычисляется по комплексным
    значениям; magnitude MAE — по модулям в линейном масштабе, не в децибелах.
    Нормировка S отменяется до вызова. При нулевом знаменателе R² (в том числе
    при N = 1) возвращается None; magnitude MAE при этом вычисляется.
    Передавайте только успешно обработанные примеры на исходной частотной
    сетке и отдельно указывайте их число и число сбоев. Функция не пропускает
    некорректные примеры автоматически.
    """
    t = np.asarray(s_true, dtype=np.complex128)
    p = np.asarray(s_pred, dtype=np.complex128)
    if t.shape != p.shape or t.ndim != 4 or t.shape[-2:] != (2, 2) or 0 in t.shape:
        raise ValueError('Ожидаются одинаковые непустые массивы (N, F, 2, 2)')
    if not np.isfinite(t).all() or not np.isfinite(p).all():
        raise ValueError('В S-параметрах присутствуют NaN/Inf')
    t, p = t[..., [0, 1, 1], [0, 0, 1]], p[..., [0, 1, 1], [0, 0, 1]]
    numerator = np.sum(np.abs(p-t)**2)
    denominator = np.sum(np.abs(t-t.mean(axis=0))**2)
    # При одинаковых примерах среднее может получить погрешность округления.
    # Это не должно превращать математически нулевую дисперсию в ненулевую.
    constant = np.all(t == t[:1])
    r2 = None if constant or denominator == 0 else float(1-numerator/denominator)
    return {'r2': r2, 'magnitude_mae': float(np.mean(np.abs(np.abs(p)-np.abs(t))))}


def matrix_group_errors(m_true, m_pred):
    """MAE четырёх групп после одного общего согласования знаков.

    Выбирается J, минимизирующая сумму абсолютных ошибок 29 независимых
    элементов. При равенстве выбирается первая в лексикографическом порядке
    последовательность (-1, +1). Порты не меняют знак.
    """
    validate_parameters(m_true, 1.)
    validate_parameters(m_pred, 1.)
    m_true, m_pred = np.asarray(m_true, dtype=float), np.asarray(m_pred, dtype=float)
    t = np.array([m_true[i, j] for i, j in POSITIONS])
    p = np.array([m_pred[i, j] for i, j in POSITIONS])
    all_errors = np.abs(SIGN_PRODUCTS*t[None, :] - p[None, :])
    best = int(np.argmin(all_errors.sum(axis=1)))
    errors, start = {}, 0
    for name, positions in GROUPS.items():
        errors[name] = float(all_errors[best, start:start+len(positions)].mean())
        start += len(positions)
    return errors


def parameter_metrics(m_true, m_pred, q_true, q_pred):
    """Метрики параметров для синтетической выборки (раздел 5).

    Матрицы имеют форму (N, 14, 14), добротности — (N,).
    diagonal, near, cross, ports — безразмерные групповые MAE;
    q_mape_percent — средняя абсолютная относительная ошибка Q в процентах.
    """
    t, p = np.asarray(m_true), np.asarray(m_pred)
    if np.asarray(q_true).dtype.kind not in 'fiu' or np.asarray(q_pred).dtype.kind not in 'fiu':
        raise ValueError('Добротности должны быть вещественными числами')
    qt, qp = np.asarray(q_true, dtype=float), np.asarray(q_pred, dtype=float)
    if t.shape != p.shape or t.ndim != 3 or t.shape[1:] != (14, 14) or len(t) == 0:
        raise ValueError('Ожидаются одинаковые массивы матриц (N, 14, 14)')
    if qt.shape != (len(t),) or qp.shape != qt.shape:
        raise ValueError('Ожидаются векторы добротностей формы (N,)')
    if not np.isfinite(qt).all() or not np.isfinite(qp).all() or np.any(qt <= 0) or np.any(qp <= 0):
        raise ValueError('Все добротности должны быть конечными и положительными')
    per_sample = [matrix_group_errors(a, b) for a, b in zip(t, p)]
    result = {name: float(np.mean([x[name] for x in per_sample])) for name in GROUPS}
    result['q_mape_percent'] = float(100*np.mean(np.abs(qp-qt)/qt))
    return result


def nominal_matrix():
    """Иллюстративная матрица из статьи 2024 г.; порты — узлы 13 и 14.

    Здесь сохранены дополнительные знаки, а в таблице приложения значения
    округлены до четырёх знаков после запятой. Это не эталонная матрица для
    всех примеров набора. Q = 6000 в self_check — только тестовое значение.
    """
    m = np.zeros((14, 14))
    near = [1.05461, .668934, .594437, .507167, .422829, .671303,
            .423016, .507249, .594529, .669319, 1.054203]
    values = dict(zip(GROUPS['near'], near))
    values.update(dict(zip(GROUPS['cross'], [.011188, -.01492, -.05221, .044755])))
    values.update({(0, 12): 1.251899, (11, 13): 1.251899})
    for (i, j), value in values.items():
        m[i, j] = m[j, i] = value
    return m


def self_check():
    m = nominal_matrix()
    f = np.linspace(12.627912e9, 12.832914e9, 256)
    s = forward_s(f, m, 6000.)
    assert s.shape == (256, 2, 2) and np.isfinite(s).all()
    assert np.max(abs(s[:, 0, 1]-s[:, 1, 0])) < 1e-12
    assert np.linalg.svd(s, compute_uv=False).max() <= 1 + 1e-12
    signs = np.ones(14); signs[[0, 3, 7, 11]] = -1
    flipped = signs[:, None]*m*signs[None, :]
    assert np.max(abs(forward_s(f, flipped, 6000.)-s)) < 1e-12
    assert all(x == 0 for x in matrix_group_errors(m, flipped).values())
    s2 = forward_s(f, m+np.diag([.1]+[0.]*13), 6200.)
    truth = np.stack([s, s2])
    assert response_metrics(truth, truth) == {'r2': 1.0, 'magnitude_mae': 0.0}
    baseline = np.broadcast_to(truth.mean(axis=0), truth.shape)
    assert abs(response_metrics(truth, baseline)['r2']) < 1e-12
    phase_changed = truth*np.exp(.2j)
    result = response_metrics(truth, phase_changed)
    assert result['r2'] < 1 and result['magnitude_mae'] < 1e-12
    assert response_metrics(truth[:1], truth[:1])['r2'] is None
    constant = np.full((3, 2, 2, 2), .1+.2j)
    assert response_metrics(constant, constant)['r2'] is None
    only_s12_changed = truth.copy()
    only_s12_changed[:, :, 0, 1] += .1j
    assert response_metrics(truth, only_s12_changed) == {'r2': 1.0, 'magnitude_mae': 0.0}
    assert all(x == 0 for x in matrix_group_errors(m.tolist(), flipped.tolist()).values())
    params = parameter_metrics([m, m], [flipped, m], [6000., 4000.], [6600., 3200.])
    assert all(params[name] == 0 for name in GROUPS)
    assert abs(params['q_mape_percent']-15.) < 1e-12
    assert forward_s(np.linspace(f[0], f[-1], 2001), m, 6000.).shape == (2001, 2, 2)
    print('Проверены взаимность, пассивность, знаковая эквивалентность, обе сетки и метрики.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-check', action='store_true', help='проверить прямую модель и метрики')
    parser.add_argument('--check-s2p', type=Path, metavar='FILE',
                        help='проверить прямой расчёт одного синтетического S2P с эталонными M и Q')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    if args.check_s2p:
        try:
            m, q = read_labels(args.check_s2p)
            f, s = read_s2p(args.check_s2p)
            rec = forward_s(f, m, q)
            report = response_metrics(s[None, ...], rec[None, ...])
        except (OSError, ValueError, np.linalg.LinAlgError) as exc:
            parser.exit(2, f'Ошибка: {exc}\n')
        report['note'] = ('R² не определён для одного примера (null). '
                          'Эта команда проверяет прямой расчёт по эталонным параметрам, '
                          'а не качество метода извлечения.')
        report['max_complex_absolute_error'] = float(np.max(np.abs(rec-s)))
        print(json.dumps(report, ensure_ascii=False, indent=2))
    if not args.self_check and args.check_s2p is None:
        parser.print_help()
