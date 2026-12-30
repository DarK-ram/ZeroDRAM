"""train.py MODEL.zdram TEXTS.npz TEACHER.npz OUT [name=value ..]: brings our file nearer to the published model, without a change of its integers. Two cards, each with half of the layers: while the second one
works on some texts, the first one is ahead with the next ones and goes back through those before. OUT-0.npz and OUT-1.npz: what was learned"""
import ctypes, json, os, queue, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import net, paper, texts
from stage import Adam, RATES, Stage
o = dict(minutes=60., room=8192, thin=32, split=20, speed=1., warm=40, look=20., tests=24, asked=.1, steps=10**9, seed=0); o |= {k: type(o[k])(float(v)) for k, v in (a.split('=') for a in sys.argv[5:])}
start = time.time(); log = lambda *a: print(f'{time.time() - start:6.0f} s ', *a, flush=True)


class Work:
    def __init__(self, model, source, teacher):
        cards = [torch.device('cuda', i % torch.cuda.device_count()) for i in range(2)] if torch.cuda.is_available() else ['cpu', 'cpu']; lib = os.environ.get('ENGINE'); tight = ctypes.CDLL(lib) if lib else None
        if tight: tight.zd_tight.restype = ctypes.c_int64
        else: net.half = net.real
        p = self.p = paper.Paper(model, ctypes.CDLL(HERE + '/decode.so'), tight); p.speed = torch.tensor(p.theta ** (-np.arange(0, 64, 2) / 64)); self.t = texts.Texts(source); d = np.load(teacher); self.best, self.share, self.at = d['best'], d['share'], d['at']
        cut = min(o['split'], p.L - 1); got = [None, None]
        def make(i): got[i] = Stage(p, range(cut) if i == 0 else range(cut, p.L), cards[i], o['thin'], i == 0, i == 1)
        for i in (0, 1): make(i); log(f'card {i}: {sum(x.numel() for x in got[i].knobs.values()) / 1e6:.1f} million numbers can change, {memory(cards[i])}')
        self.stages, self.cards = got, cards; self.names = sorted(set(self.t.kind.tolist())); self.learn = [Adam(s.knobs, RATES) for s in got]

    def wants(self, x, which):
        """For a part of the texts: what the teacher says, how much every token counts, of which kind it is"""
        w = self.t.weights(x, which, o['asked']); n = len(self.best[0]); a, b, kind = np.zeros((*x.shape, n), 'i4'), np.zeros((*x.shape, n), 'f4'), np.zeros(x.shape, 'i8')
        for j, k in enumerate(which): m = self.t.long[k]; s = slice(self.at[k], self.at[k + 1]); a[j, :m], b[j, :m] = self.best[s], np.exp(self.share[s].astype('f4')); kind[j] = self.names.index(self.t.kind[k])
        own = w == 1; mark = np.where(a == texts.END, b, 0).sum(-1); return a.reshape(-1, n).astype('i8'), b.reshape(-1, n), w.ravel(), kind.ravel(), own.ravel(), mark.ravel()

    def run(self, parts, learn=False, speed=lambda n: 1., most=lambda: False, every=10):
        """All these parts. Returns by kind: tokens of the model, their loss, the shares of the end of the thoughts of the teacher and of ours"""
        first, last = self.stages; there, back, fresh, wrong = queue.Queue(2), queue.Queue(), queue.Queue(4), []; total = np.zeros((len(self.names), 4)); recent = total.copy(); clock = [0., 0., time.time(), 0]
        def guard(f):
            def g():
                try: f()
                except BaseException as e: import traceback; traceback.print_exc(); wrong.append(e); [q.put(None) for q in (there, back, fresh)]
            return g
        def load():
            for x, which in parts:
                if most() or wrong: break
                fresh.put((x, *self.wants(x, which)))
            fresh.put(None)
        def one():
            waits, n = [], 0
            def home():
                G = back.get()
                if G is None: return False
                t = time.time(); T, kept, g = waits.pop(0); first.backward(G, T, kept, g); self.learn[0].step(speed(self.learn[0].n)); clock[0] += time.time() - t; return True
            while (b := fresh.get()) is not None and not wrong:
                t = time.time(); x, *rest = b; H, g = first.begin(x); H, kept = first.forward(H, x.shape[1], g, keep=learn); there.put((x, rest, H.to(self.cards[1]))); clock[0] += time.time() - t
                if learn:
                    waits.append((x.shape[1], kept, g))
                    if len(waits) > 1 and not home(): break
            there.put(None)
            while learn and waits and home(): pass
        def two():
            while (b := there.get()) is not None and not wrong:
                t = time.time(); x, (a, s, w, kind, own, mark), H = b; to = lambda v: torch.from_numpy(v).to(self.cards[1]); H, kept = last.forward(H, x.shape[1], keep=learn); W = to(w).to(net.real); l, G = last.finish(H, to(a), to(s), W / W.sum(), learn, texts.END)
                if learn: back.put(last.backward(G, x.shape[1], kept).to(self.cards[0])); self.learn[1].step(speed(self.learn[1].n))
                l, seen = l.cpu().numpy(), last.seen.cpu().numpy(); r = np.stack([np.bincount(kind[own], v[own], len(self.names)) for v in (np.ones(len(l)), l, mark, seen)], 1); total[:] += r; recent[:] += r; clock[1] += time.time() - t; clock[3] += x.size
                if learn and self.learn[1].n % every == 0: d = time.time() - clock[2]; log(f'{self.learn[1].n:5d}: loss {recent[:, 1].sum() / recent[:, 0].sum():.4f}, ends {recent[:, 3].sum() / max(recent[:, 2].sum(), 1e-9):.3f}, {clock[3] / d:.0f} tokens a second, busy {clock[0] / d:.2f} {clock[1] / d:.2f}, {memory(self.cards[0])}, {memory(self.cards[1])}'); recent[:] = 0; clock[:] = [0., 0., time.time(), 0]
        crew = [threading.Thread(target=guard(f)) for f in (load, one, two)]; [c.start() for c in crew]; [c.join() for c in crew]
        if wrong: raise wrong[0]
        return total

    def look(self, parts, name):
        r = self.run(parts); log(name, f'loss {r[:, 1].sum() / r[:, 0].sum():.4f};', ', '.join(f'{k} {v[1] / v[0]:.4f} (ends {v[3] / max(v[2], 1e-9):.2f})' for k, v in zip(self.names, r) if v[0])); return r

    def save(self, out):
        for i, s in enumerate(self.stages):
            x = {k: v.detach().half().cpu().numpy() for k, v in s.knobs.items()}; x |= {f'usual.{k}': np.array(v) for k, v in s.usual.items()} | {f'usual.{L.i}.m{k}': np.array(m.usual) for L in s.layers for k, m in enumerate(L.m) if m} | ({'usual.end.down': np.array(s.end.down.usual), 'usual.end.up': np.array(s.end.up.usual)} if i else {})
            np.savez(f'{out}-{i}.tmp.npz', **x); os.replace(f'{out}-{i}.tmp.npz', f'{out}-{i}.npz')


def memory(c): return f'{torch.cuda.max_memory_allocated(c) / 1e9:.1f} GB' if torch.cuda.is_available() else ''


def main(model, source, teacher, out):
    w = Work(model, source, teacher); rng = np.random.default_rng(o['seed']); test = np.flatnonzero(w.t.test); tests = w.t.batches(o['room'], test); tests = [tests[i] for i in np.unique(np.linspace(0, len(tests) - 1, o['tests']).astype(int))]; which = np.flatnonzero(~w.t.test); w.look(tests, 'before:')
    end = time.time() + 60 * o['minutes']; begun = time.time(); laps = 0
    def speed(n): d = min((time.time() - begun) / (end - begun), 1); return o['speed'] * min(1, (n + 1) / o['warm']) * (.05 + .95 * (1 + np.cos(np.pi * d)) / 2)
    parts = []
    while time.time() < end and w.learn[1].n < o['steps']:
        until = min(end, time.time() + 60 * o['look']); some = []; n = w.learn[1].n
        def more():
            nonlocal parts, laps
            while w.learn[1].n < o['steps']:
                if not parts: parts = w.t.batches(o['room'], which, rng); laps += 1; log(f'lap {laps}: {len(parts)} parts')
                yield parts.pop()
        w.run(more(), True, speed, lambda: time.time() > until or w.learn[1].n >= o['steps']); w.save(out); w.look(tests, f'after {w.learn[1].n} steps:')


if __name__ == '__main__': main(*sys.argv[1:5])
