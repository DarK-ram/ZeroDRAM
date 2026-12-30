"""test_net.py: the network and its gradients on a small random file (small.zdram and small.npz: what the engine says)"""
import ctypes, os, sys, numpy as np, torch
import net, paper
HERE = os.path.dirname(os.path.abspath(__file__)); net.real = net.half = torch.float64; torch.set_num_threads(2)
from stage import Adam, RATES, Stage
p = paper.Paper(HERE + '/small.zdram', ctypes.CDLL(HERE + '/decode.so')); d = np.load(HERE + '/small.npz'); p.speed = torch.tensor(d['speed']); ids = d['ids']; T = ids.shape[1]; print({k: getattr(p, k) for k in 'L D hidden kv H HD vocab E top rank KH VH grams skip'.split()}); rng = np.random.default_rng(0)
def loss_of(stages, ids, at, t, w, grad=False):
    H, g = stages[0].begin(ids); G0, kept = g, []
    for s in stages: H, k = s.forward(H, T, G0 if s is stages[0] else None, keep=grad); kept.append(k)
    l, G = stages[-1].finish(H, at, t, w, grad)
    if grad:
        for s, k in zip(reversed(stages), reversed(kept)): G = s.backward(G, T, k, G0 if s is stages[0] else None)
    return float((l * w).sum()), H
one = [Stage(p, range(p.L), 'cpu', 8, True, True, room=T)]; two = [Stage(p, range(2), 'cpu', 8, True, False), Stage(p, range(2, p.L), 'cpu', 8, False, True)]
N = ids.size; at = torch.as_tensor(np.stack([rng.permutation(p.vocab)[:5] for _ in range(N)])); t = torch.as_tensor(rng.dirichlet(np.ones(6), N)[:, :5]); w = torch.as_tensor(rng.random(N)); w /= w.sum()
# against the engine
_, H = loss_of(one, ids, at, t, w); x = one[0].end(H).detach().numpy(); y = d['states'].reshape(-1, p.D); far = ((x - y)**2).sum() / (y**2).sum(); print(f'states against the engine: {far:.2e}'); assert far < 3e-3
a, b = one[0].words.score(torch.as_tensor(x)).softmax(-1).numpy(), one[0].words.score(torch.as_tensor(y.astype('d'))).softmax(-1).numpy(); print('shares of the words', np.abs(a - b).sum(1).mean())
# knobs that are not zero
for s in one + two:
    with torch.no_grad():
        for k, v in s.knobs.items():
            if not k.endswith('.down'): v += .05 * torch.as_tensor(np.random.default_rng(sum(map(ord, k))).normal(size=v.shape))
two[0].usual, two[1].usual = ({i: u for i, u in one[0].usual.items() if (i < 2) == first} for first in (True, False))
for s in two:
    for L in s.layers:
        for m, n in zip(L.m, one[0].layers[L.i].m):
            if m: m.usual = n.usual
two[1].end.down.usual, two[1].end.up.usual = one[0].end.down.usual, one[0].end.up.usual
l, _ = loss_of(one, ids, at, t, w, True); l2, _ = loss_of(two, ids, at, t, w, True); grads = {k: v.grad for s in two for k, v in s.knobs.items()}; print('loss', l, l2); assert abs(l - l2) < 1e-10
bad = max(float((v.grad - grads[k]).abs().max() / (v.grad.abs().max() + 1e-30)) for k, v in one[0].knobs.items()); print('gradients of one part against two', bad); assert bad < 1e-8
# against differences, in a random direction for every kind of knob
worst = 0
for k, v in one[0].knobs.items():
    r = torch.as_tensor(np.random.default_rng(1 + sum(map(ord, k))).normal(size=v.shape)) * (v.grad != 0); g = float((v.grad * r).sum()); e = 1e-6; got = []
    for sign in (1, -1):
        with torch.no_grad(): v += sign * e * r
        got.append(loss_of(one, ids, at, t, w)[0])
        with torch.no_grad(): v -= sign * e * r
    n = (got[0] - got[1]) / (2 * e); off = abs(n - g) / (abs(g) + abs(n) + 1e-9); worst = max(worst, off); print(f'{k:14s} {g: .5e} {n: .5e} {"" if off < 1e-3 else "   <<<<"}')
print('worst', worst); assert worst < 1e-3
# a few steps go down
o = Adam(one[0].knobs, RATES)
for v in one[0].knobs.values(): v.grad = None
for i in range(8): print(f'{loss_of(one, ids, at, t, w, True)[0]:.4f}', end=' '); o.step(5)
print()
