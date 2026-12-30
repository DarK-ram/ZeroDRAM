"""Some layers of the network on one card: forwards, where only the states between the layers are kept, and backwards, where every layer is computed once more"""
import numpy as np
import torch
import net
from pack import Pack


class Shelf:
    """States that wait in the memory of the computer. Cards copy into and out of memory that the system does not move"""
    def __init__(self, dev): self.dev, self.free = torch.device(dev), {}
    def put(self, x):
        if self.dev.type != 'cuda': return x
        key = tuple(x.shape), x.dtype; free = self.free.setdefault(key, []); y = free.pop() if free else torch.empty(x.shape, dtype=x.dtype, pin_memory=True); y.copy_(x, non_blocking=True); return y
    def take(self, y):
        if self.dev.type != 'cuda': return y
        x = y.to(self.dev, non_blocking=True); self.free[tuple(y.shape), y.dtype].append(y); return x  # all copies of a card come one after the other, so the memory can be used again


class Stage:
    def __init__(self, p, layers, dev, thin=32, first=False, last=False, room=4096):
        """room: tokens whose attention is computed at a time. first: this part begins with the words, last: it ends with them"""
        self.p, self.dev, self.room, self.shelf = p, torch.device(dev), room, Shelf(dev); self.layers = [net.Layer(p, i, [p.dense(i, k) for k in range(8)], p.vectors(i), dev) for i in layers]; self.knobs, self.usual, self.words = {}, {}, None
        for L in self.layers: self.knobs |= {f'{L.i}.{k}': x for k, x in L.train(thin).items()}
        self.pack = Pack(p, layers, dev)
        for i in layers: self.knobs |= {f'{i}.e.{k}': torch.zeros_like(x) for k, x in self.pack.sides(i).items() if k != 'mean'}
        if last: self.end = net.End(*p.end(), dev); self.knobs |= self.end.train(); q, s, token = p.words(); self.words = net.Words(q, s, token, dev)
        if first: q, s, token = p.words(True); self.place = np.empty(p.vocab, 'i8'); self.place[token] = np.arange(p.vocab); self.table = q.T.copy(), s, p.read(p.input, p.D, '<f4').copy()
        for x in self.knobs.values(): x.requires_grad_()

    def begin(self, ids):
        """The first states of texts [texts, T], and what the n-grams say"""
        q, s, x = self.table; at = self.place[np.asarray(ids).ravel()]; h = torch.from_numpy(q[at].astype('f4') * s[at, None] * x).to(self.dev).to(net.real); g = torch.from_numpy(self.p.rows(ids).reshape(len(at), -1)).to(self.dev).to(net.real) if self.p.grams else None
        return h[:, None].repeat(1, net.B, 1), g

    def sides(self, i):
        """Scales and biases of all experts of a layer as they are now"""
        s, k = self.pack.sides(i), {n: self.knobs[f'{i}.e.{n}'] for n in ('s1', 'b1', 's2', 'b2')}; long = self.pack.length[self.pack.layers.index(i)].to(net.real); a = 2 * self.p.hidden; u, v = self.usual[i]
        return s['s1'] * (1 + k['s1']), s['b1'] + k['b1'] * (s['s1'].abs() * long[:, :a] * u), s['s2'] * (1 + k['s2']), s['b2'] + k['b2'] * (s['s2'].abs() * long[:, a:] * v), s['mean']

    def experts(self, i, z, share, plan):
        self.pack.open(i)
        if i not in self.usual: self.usual[i] = float(z.detach().square().mean().sqrt()), 1.; self.usual[i] = self.usual[i][0], self.inner(i, z, plan)
        return net.Mixture.apply(z, share, *self.sides(i), self.pack.M, self.pack.W, plan)

    def inner(self, i, z, plan):
        """The usual size of a hidden unit"""
        s1, b1, _, _, mean = self.sides(i); first, last, a, b = plan.parts[0]; b = min(b, a + 4096); x, c = net.sized(z[plan.row[a:b]], 256); e = plan.e[a:b]; sizes = torch.bincount(e, minlength=plan.E).tolist()
        g, u = (net.every(x, self.pack.M, sizes, 0).to(net.real) * c * s1[e] + b1[e]).unflatten(1, (-1, 2, 16)).unbind(2); return float(((torch.nn.functional.silu(g) * u).flatten(1) - mean[e]).square().mean().sqrt())

    def chunks(self, N, T): n = max(1, self.room // T) * T; return [slice(a, min(a + n, N)) for a in range(0, N, n)]

    @torch.no_grad()
    def forward(self, H, T, grams=None, keep=True):
        kept = []
        for L in self.layers:
            H2, z, s, w = (torch.cat(x) for x in zip(*(L.before(H[c], T, grams[c] if L.m[0] is not None else None) for c in self.chunks(len(H), T)))); idx = net.route(self.p, s); share = net.shares(self.p, s, idx); plan = net.Plan(idx, share, self.p.E + 1); out = self.experts(L.i, z, share, plan)
            if keep: small = lambda x: x if net.half == net.real else (x * 64).to(net.half); kept.append((self.shelf.put(small(H)), self.shelf.put(z), idx, share, plan, w))
            H = H2 + out[:, None] * w[..., None]
        return H, kept

    def backward(self, G, T, kept, grams=None):
        for L in reversed(self.layers):
            H, z, idx, share, plan, w = kept.pop(); H, z = self.shelf.take(H), self.shelf.take(z).requires_grad_(); share.requires_grad_()
            with torch.enable_grad(): out = self.experts(L.i, z, share, plan)
            with torch.no_grad(): dw, dout = (G * out[:, None]).sum(-1), (G * w[..., None]).sum(1)
            out.backward(dout); del out, dout; back = []
            for c in self.chunks(len(H), T):
                h = (H[c].to(net.real) / (1 if net.half == net.real else 64)).requires_grad_()
                with torch.enable_grad(): H2, y, s, v = L.before(h, T, grams[c] if L.m[0] is not None else None); share2 = net.shares(self.p, s, idx[c])
                torch.autograd.backward([H2, y, share2, v], [G[c], z.grad[c], share.grad[c], dw[c]]); back.append(h.grad); del H2, y, s, v, share2, h
            G = torch.cat(back)
        return G

    def finish(self, H, ids, p, weight, grad=True, mark=None):
        """The loss of every token (see net.Words.loss) and the gradient for the states. weight: of every token; it should add up to 1"""
        loss, back, seen = [], [], []
        for c in torch.arange(len(H), device=self.dev).split(2048):
            c = slice(int(c[0]), int(c[-1]) + 1); h = H[c].detach().requires_grad_()
            with torch.enable_grad(): x = self.end(h)
            l, g = self.words.loss(x.detach(), ids[c], p[c], weight[c], grad=grad, mark=mark); loss.append(l); seen.append(self.words.seen)
            if grad: x.backward(g); back.append(h.grad)
        self.seen = torch.cat(seen) if mark is not None else None; return torch.cat(loss), torch.cat(back) if grad else None


class Adam:
    """rates: how far a number goes in a step at most, by the end of the names of the knobs. Numbers whose gradients are small against those of the others of their kind, such as those of experts that
    are hardly ever asked, move less"""
    def __init__(self, knobs, rates, soft=.3, betas=(.9, .99)):
        self.knobs, self.soft, self.betas, self.n = knobs, soft, betas, 0; self.m, self.v = ({k: torch.zeros_like(x) for k, x in knobs.items()} for _ in range(2)); self.rate = {k: next(r for end, r in rates if k.endswith(end)) for k in knobs}

    @torch.no_grad()
    def step(self, speed=1.):
        self.n += 1; a, b = self.betas
        for k, x in self.knobs.items():
            if x.grad is None: continue
            m, v, g = self.m[k], self.v[k], x.grad; m.lerp_(g, 1 - a); v.lerp_(g.square(), 1 - b); r = (v / (1 - b**self.n)).sqrt(); x -= speed * self.rate[k] / (1 - a**self.n) * m / (r + self.soft * r.square().mean().sqrt() + 1e-20); x.grad = None


RATES = [('.down', 1e-3), ('.up', 1e-3), ('.scale', 1e-3), ('.bias', 1e-3), ('e.s1', 1e-3), ('e.s2', 1e-3), ('e.b1', 1e-3), ('e.b2', 1e-3), ('', 5e-4)]
