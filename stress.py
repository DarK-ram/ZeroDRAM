"""Looks for results that depend on time: random work with a model that has everything and one with little memory. stress.py SECONDS SEED"""
import os, sys, time
os.environ.setdefault('ZERODRAM_STORAGE', '1')
sys.path.insert(0, 'tests')
import numpy as np
import synthetic, tempfile
import zerodram as zd
from pathlib import Path
from test_engine import VOCAB, tokens

seconds, seed0 = float(sys.argv[1]), int(sys.argv[2])
folder = Path(tempfile.mkdtemp())
SHAPES = (dict(kv=2, heads=4), synthetic.SHAPES[3], synthetic.SHAPES[4], synthetic.SHAPES[5])
paths = []
for seed, shape in enumerate(SHAPES):
    p = folder / f'{seed}.zdram'
    synthetic.large(p, seed=30 + seed, layers=2 + seed, **shape)
    paths.append(p)


def differ(x, y, what, log):
    x, y = np.asarray(x), np.asarray(y)
    if x.tobytes() == y.tobytes():
        return False
    bad = np.argwhere(x != y)
    print('DIFFERENT', what, x.shape, 'numbers', len(bad), 'first', bad[0].tolist(), 'rows', sorted({int(b[0]) for b in bad})[:40], 'largest', float(np.abs(x - y).max()), flush=True)
    for line in log[-14:]:
        print('   ', line, flush=True)
    return True


def history(rng, a, b, room=400, steps=120):
    pairs, log, bad = [(a.session(room), b.session(room))], [], 0
    draw = lambda n: rng.integers(0, VOCAB, int(n))
    for step in range(steps):
        at = int(rng.integers(len(pairs)))
        x, y = pairs[at]
        n, action = len(x), rng.random()
        if action < .35 and n < room:
            ids = draw(min(room - n, rng.choice([1, 1, 2, 3, 31, 32, 33, 64, 90])))
            log.append(f'{step}: append {len(ids)} to {at} of length {n}, filed {y.filed()} of {y.size()}, held {b.stats()["weights_held"]}')
            if differ(x.append(ids), y.append(ids), 'append', log):
                bad += 1
                differ(x.kv(), y.kv(), 'its cache', [])
                x.rewind(n); y.rewind(n)
                differ(x.append(ids), y.append(ids), 'append again', [])
                return bad
        elif action < .6:
            some = [i for i in rng.permutation(len(pairs))[:3] if len(pairs[i][0]) < room - 40]
            jobs = [draw(rng.integers(1, 40)) for _ in some]
            log.append(f'{step}: run {[(int(i), len(pairs[i][0]), len(j)) for i, j in zip(some, jobs)]}')
            got = [zd.run([(pairs[i][j], ids) for i, ids in zip(some, jobs)]) for j in (0, 1) if some]
            for k, (p, q) in enumerate(zip(*got)):
                if differ(p, q, f'run, session {some[k]}', log):
                    return bad + 1
        elif action < .8:
            keep = int(rng.integers(max(0, n - 50) if rng.random() < .7 else 0, n + 1))
            log.append(f'{step}: rewind {at} from {n} to {keep}')
            x.rewind(keep); y.rewind(keep)
        elif action < .88 and len(pairs) < 6:
            log.append(f'{step}: fork {at} of length {n}')
            pairs.append((x.fork(), y.fork()))
        elif action < .92 and len(pairs) > 1:
            log.append(f'{step}: close {at}')
            x.close(); y.close(); pairs.pop(at)
        elif action < .96 and n < room - 40:
            ids, stop = draw(40), zd.Cancel()
            stop.set()
            log.append(f'{step}: cancelled append of 40 to {at} of length {n}')
            for s in (x, y):
                try:
                    s.append(ids, stop)
                except zd.Cancelled:
                    pass
        elif n:
            if differ(x.kv(), y.kv(), f'cache of {at}', log):
                return bad + 1
    for x, y in pairs:
        x.close(); y.close()
    return bad


limits, found, runs, start = {}, 0, 0, time.time()
while time.time() - start < seconds:
    k = runs % len(paths)
    path = paths[k]
    if k not in limits:
        def filed(limit):
            with zd.Model(path, 2, zd.DISK, limit) as m, m.session(400) as s:
                s.append(tokens(k, 300))
                return s.filed() / s.size()
        with zd.Model(path, 2, zd.DISK, 1) as m:
            low = m.stats()['least']
        high, some = low + 3 * os.path.getsize(path), []
        first = low
        while len(some) < 3 and high - low > 1000:
            middle = (low + high) // 2
            part = filed(middle)
            some += [middle] if .1 < part < .8 else []
            low, high = (middle, high) if part > .4 else (low, middle)
        limits[k] = [*some, first, low + 3 * os.path.getsize(path)]
        print('model', k, 'limits', limits[k], flush=True)
    rng = np.random.default_rng([seed0, runs])
    limit, threads = limits[k][int(rng.integers(len(limits[k])))], int(rng.integers(1, 5))
    with zd.Model(path, 3) as a, zd.Model(path, threads, zd.DISK, limit) as b:
        n = history(rng, a, b)
        if n:
            print(f'^^^ run {runs}, model {k}, limit {limit}, {threads} threads\n', flush=True)
    found += n
    runs += 1
print(f'{runs} runs, {found} different, {time.time() - start:.0f} s')
sys.exit(found > 0)
