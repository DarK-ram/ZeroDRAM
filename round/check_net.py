"""check_net.py MODEL.zdram [TEXTS]: net.py against the engine, on a processor. answers.npz: texts that the original has written itself (shisuiki/Qwen4-35B-A3B-Traces, Apache-2.0), and what the engine says about them"""
import ctypes, os, sys, time, numpy as np, torch, torch.nn.functional as F
import net, paper
here = os.path.dirname(os.path.abspath(__file__)); p = paper.Paper(sys.argv[1], ctypes.CDLL(here + '/decode.so')); d = np.load(here + '/answers.npz'); K = int(sys.argv[2]) if len(sys.argv) > 2 else 12; END = 248069
p.speed = torch.tensor(1e7 ** (-np.arange(0, 64, 2) / 64), dtype=torch.float32); torch.set_grad_enabled(False); t0 = time.time(); say = lambda *x: print(f'{time.time() - t0:5.0f} s', *x, flush=True)
size = d['sizes'][:K]; end = size[:, :2].sum(1).cumsum(); start = end - size[:, :2].sum(1); ids = d['ids'][:end[-1]].astype('i8'); N = len(ids)
q, scale, token = p.words(True); place = np.empty(p.vocab, 'i8'); place[token] = np.arange(p.vocab); at = place[ids]
H = torch.as_tensor(q[:, at].T.astype('f4') * scale[at, None] * p.read(p.input, p.D, '<f4')); H = H[:, None].repeat(1, net.B, 1); del q; say('states', tuple(H.shape), f'{H.square().mean().sqrt():.4f}')
grams = torch.as_tensor(np.concatenate([p.rows(ids[a:b][None])[0] for a, b in zip(start, end)])); say('n-grams', tuple(grams.shape), f'{grams.square().mean().sqrt():.4f}')
for i in range(p.L):
    L = net.Layer(p, i, 'cpu', False); parts = [L.before(H[a:b], b - a, grams[a:b] if L.m[0] is not None else None) for a, b in zip(start, end)]; H, z, s, w = (torch.cat(x) for x in zip(*parts)); idx, share = net.route(p, s); out = torch.zeros_like(z)
    for e in range(p.E + 1):
        row, slot = ((idx == e) & (share > 0)).nonzero(as_tuple=True)
        if not len(row): continue
        (qm, sm, bm), (qd, sd, bd), mean = p.one(i, e); y = (z[row] @ torch.as_tensor(qm).float() * torch.as_tensor(sm) + torch.as_tensor(bm)).unflatten(-1, (-1, 2, 16)); y = (F.silu(y[:, :, 0]) * y[:, :, 1]).flatten(1) - torch.as_tensor(mean)
        out.index_add_(0, row, (y @ torch.as_tensor(qd).float() * torch.as_tensor(sd) + torch.as_tensor(bd)) * share[row, slot, None])
    H = H + out[:, None] * w[..., None]
    if i % 4 == 0 or i + 1 == p.L: say(f'layer {i}: {H.square().mean().sqrt():.4f}, experts a token {(share > 0).sum(1).float().mean():.2f}')
x = net.End(p, 'cpu', False)(H); q, scale, token = p.words(); q = torch.as_tensor(q).float(); place[token] = np.arange(p.vocab); loss, chance, far = [], [], []
at = 0
for k, (a, b) in enumerate(zip(start, end)):
    n, l, e = size[k]; h = x[a + n - 1:b - 1]; y = h @ q * torch.as_tensor(scale); want = torch.as_tensor(place[ids[a + n:b]]); v, j = y.topk(40); v = v.log_softmax(-1); hit = j == want[:, None]
    loss.append(torch.where(hit.any(1), -(v * hit).sum(1), 9.21).numpy()); chance.append((v.exp() * (j == int(place[END]))).sum(1).numpy())
    s = torch.as_tensor(d['states'][k].astype('f4')) * 64; m = min(len(s), l); far.append(float((h[:m] - s[:m]).square().sum() / s[:m].square().sum()))
    mine, theirs = loss[-1], d['loss'][at:at + l]; at += l
    say(f'text {k}: loss of the thoughts {mine[:e].mean():.4f} (engine {theirs[:e].mean():.4f}), of the answer {mine[e + 1:].mean():.4f} ({theirs[e + 1:].mean():.4f}); a token {np.abs(mine - theirs).mean():.4f} apart; states {far[-1]:.2e}')
a, b = np.concatenate(loss), d['loss'][:at]; say(f'all: {a.mean():.4f} against {b.mean():.4f}, {np.abs(a - b).mean():.4f} apart, chances of the end {np.abs(np.concatenate(chance) - d["p"][:at]).mean():.5f} apart')
