"""The network of a file of Qwen4 in PyTorch, forwards and backwards, with what can be trained in it: scales and biases of all columns, also those of the 10,280 experts, the vectors, and thin
matrices beside those of the attention. The integers of the weights stay as they are. The published model fits into the same classes (teacher.py), so both are computed by the same code.

A product is x @ q * s + b. q has half precision on a card. Its columns are divided by powers of two so that none is longer than 128, and rows are made as long as 256 before they are multiplied
(4 for gradients): so nothing can overflow. What is trained is zero at first, in units of what is there (scales, vectors) or of the usual size of an output (biases)."""
import numpy as np
import torch
import torch.nn.functional as F
B, UNIT, BLOCK = 4, 128, 64
real, half = torch.float32, torch.float16  # `half` is `real` for a processor, and both are float64 for the tests of the gradients


def unit(x): return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def pad(n): return -(-n // 32) * 32


def tamed(q):
    """Numbers whose columns are not longer than 128, and what gives them their size back. q [.., inputs, outputs]"""
    f = torch.exp2(torch.ceil(torch.log2(q.square().sum(-2).clamp(min=1.) .sqrt() / 128)).clamp(min=0)); return q / f.unsqueeze(-2), f


def sized(x, size):
    """The rows of x with this length, as `half`, and what gives them their own length back"""
    if half == real: return x, 1.
    c = x.norm(dim=-1, keepdim=True).clamp(min=1e-30) / size; return (x / c).to(half), c


class Times(torch.autograd.Function):
    """x @ q for a q that is not trained"""
    @staticmethod
    def forward(ctx, x, q): ctx.q = q; h, c = sized(x, 256); return (h @ q).to(real) * c
    @staticmethod
    def backward(ctx, g): h, c = sized(g, 4); return (h @ ctx.q.T).to(real) * c, None


class Dense:
    """A matrix of a layer. knobs: what is trained of it, see Layer.train"""
    def __init__(self, m, dev):
        q, s, b = (torch.as_tensor(np.array(x)).to(dev) for x in m); q, f = tamed(q.to(torch.float32 if q.is_floating_point() or real == torch.float32 else real)); self.q, self.s, self.b = q.to(half), s.to(real) * f.to(real), b.to(real); self.length = q.square().sum(0).sqrt().to(real)
        self.knobs, self.usual = {}, None

    def size(self):
        """How large an output is for inputs of the usual size"""
        return self.s.abs() * self.length * self.usual

    def __call__(self, x):
        if self.usual is None: self.usual = float(x.detach().square().mean().sqrt())
        y, k, s, b = Times.apply(x, self.q), self.knobs, self.s, self.b
        if 'scale' in k: s, b = s * (1 + k['scale']), b + k['bias'] * self.size()
        y = y * s + b
        return y + ((x / self.usual) @ k['down']) @ k['up'] * self.size() if 'down' in k else y


class Layer:
    """Everything of a layer but its experts. m: its eight matrices, v: its vectors, see paper.py"""
    def __init__(self, p, i, m, v, dev):
        self.p, self.i, self.dev, self.looks = p, i, dev, bool(p.looks[i]); self.m = [x and Dense(x, dev) for x in m]; self.v = {k: torch.as_tensor(np.array(x)).to(dev).to(real) for k, x in v.items()}; self.knobs = {}

    def train(self, thin):
        """Everything that can be trained here: {name: numbers}, all zero but one of every pair of thin matrices"""
        new = lambda *s: torch.zeros(s, device=self.dev, dtype=real); out = {}
        for k, m in enumerate(self.m):
            if m is None: continue
            m.knobs = dict(scale=new(len(m.s)), bias=new(len(m.s)))
            if k in (3, 4) and thin: g = torch.Generator().manual_seed(100 * self.i + k); m.knobs |= dict(down=torch.randn(m.q.shape[0], thin, generator=g).to(self.dev).to(real) / m.q.shape[0]**.5, up=new(thin, len(m.s)))
            out |= {f'm{k}.{n}': x for n, x in m.knobs.items()}
        self.knobs = {k: new(len(v)) for k, v in self.v.items() if k not in ('iq', 'ik')}; return out | self.knobs

    def at(self, k):
        v = self.v[k]
        if k not in self.knobs: return v
        return v * (1 + self.knobs[k]) if k[0] not in 'zs' else v + self.knobs[k] * self.v['n' + k[1] if k[0] == 'z' and k != 'zo' else 'w' + k[1] if k[0] == 's' else 'ao'].abs().mean()

    def gate(self, H, g):
        """What the next part gets, and what every branch gets of its result"""
        p, k = self.p, 1 if g == '1' else 5; u = unit(H).flatten(1); y = self.m[k](u * self.at('n' + g) - self.at('z' + g)); t = self.m[k + 1](F.silu(y[:, :p.rank])).sigmoid()
        return (u * t * self.at('w' + g)).unflatten(1, (B, -1)).sum(1) - self.at('s' + g), 2 * y[:, p.rank:p.rank + B].sigmoid()

    def before(self, H, T, grams=None):
        """The states after the attention, what the experts get, the scores of the experts, and the shares of the branches in their result"""
        if self.m[0] is not None: H = self.lexical(H, self.m[0](grams), T)
        x, w = self.gate(H, '1'); y = self.m[3](x); o = (self.attention if self.looks else self.recurrence)(y, T) * self.at('ao') - self.at('zo')
        H = H + self.m[4](o)[:, None] * w[..., None]; z, w = self.gate(H, '2'); return H, z, self.m[7](z), w

    def lexical(self, H, y, T):
        D = self.p.D; key, value = y[:, :B * D].reshape(H.shape), y[:, None, B * D:]; g = (unit(key) * unit(H) * self.at('pg').view(B, D)).sum(-1, keepdim=True)
        z = (g.abs().clamp(min=1e-6).sqrt() * g.sign()).sigmoid() * value; far = 3; c = self.at('pc').view(4, B * D).T[:, None]
        u = F.pad(unit(z).reshape(-1, T, B * D).transpose(1, 2), (3 * far, 0)); u = F.silu(F.conv1d(u, c, groups=B * D, dilation=far)); return H + z + u.transpose(1, 2).reshape(z.shape)

    def turn(self, x):
        """x [texts, T, heads, dimensions]: the first 64 of these turn with the place"""
        T = x.shape[1]; a = torch.arange(T, device=x.device, dtype=torch.float64)[:, None] * self.p.speed.to(x.device); cos, sin = (f.to(x.dtype).view(T, 1, 2, 16) for f in (a.cos(), a.sin()))
        u, v = x[..., :64].unflatten(-1, (-1, 2, 16)).unbind(-2); return torch.cat([torch.stack([u * cos - v * sin, v * cos + u * sin], -2).flatten(-3), x[..., 64:]], -1)

    def attention(self, y, T):
        p = self.p; H, G, HD = p.H, p.kv, p.HD; q, k, v, g = y[:, :(2 * H + 2 * G) * HD].reshape(-1, T, 2 * H + 2 * G, HD).split([H, G, G, H], 2)
        q = self.turn(unit(q) * self.at('nq').view(G, HD).repeat_interleave(H // G, 0)).transpose(1, 2); k = self.turn(unit(k) * self.at('nk').view(G, HD)).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(H // G, 1), v.transpose(1, 2).repeat_interleave(H // G, 1), is_causal=True); return (o.transpose(1, 2) * g.sigmoid()).flatten(2).flatten(0, 1)

    def recurrence(self, y, T):
        p = self.p; KH, VH = p.KH, p.VH; y = y.reshape(-1, T, y.shape[1]); C, s, n = (2 * KH + VH) * UNIT, VH // KH, len(y); conv = self.at('conv').view(4, C).T[:, None]
        u = F.silu(F.conv1d(F.pad(y[..., :C].transpose(1, 2), (3, 0)), conv, groups=C)).transpose(1, 2); q, k, val = u.split([KH * UNIT, KH * UNIT, VH * UNIT], -1)
        z, step, decay = y[..., C:].split([VH * UNIT, pad(VH), pad(VH)], -1); step, decay = step[..., :VH], decay[..., :VH]; one = lambda a: a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1e-6)
        q = (one(q.reshape(n, T, KH, UNIT)) / UNIT**.5).transpose(1, 2); k = one(k.reshape(n, T, KH, UNIT)).transpose(1, 2)
        val, beta, g = val.reshape(n, T, VH, UNIT).transpose(1, 2), step.sigmoid().transpose(1, 2), (self.at('rate') * F.softplus(decay)).transpose(1, 2)
        S, out, eye = y.new_zeros(n, VH, UNIT, UNIT), [], torch.eye(BLOCK, device=y.device, dtype=y.dtype); many = lambda m: m.repeat_interleave(s, 1)
        for a in range(0, T, BLOCK):
            t = slice(a, a + BLOCK); K, Q = k[:, :, t], q[:, :, t]; cum = g[:, :, t].cumsum(-1); fade = (cum[..., :, None] - cum[..., None, :]).tril().exp().tril()
            e, b = cum.exp()[..., None], beta[:, :, t, None]; lower = b * (many(K @ K.mT) * fade).tril(-1); K, qk, Q = many(K), many(Q @ K.mT), many(Q); m = K.shape[2]
            d = torch.linalg.solve_triangular(eye[:m, :m] + lower, b * (val[:, :, t] - e * (K @ S)), upper=False, unitriangular=True)
            out.append(e * (Q @ S) + (qk * fade) @ d); last = cum[..., -1:, None]; S = last.exp() * S + (K * (last - cum[..., None]).exp()).mT @ d
        return (unit(torch.cat(out, 2).transpose(1, 2)) * z.reshape(n, T, VH, UNIT).sigmoid()).flatten(2).flatten(0, 1)


def route(p, s):
    """The experts of every token [N, top + 1], the last one is that of all tokens"""
    return torch.cat([s[:, :p.E].topk(p.top, -1)[1], torch.full_like(s[:, :1], p.E, dtype=torch.long)], 1)


def shares(p, s, idx):
    """What they have in the result. Those with less than `skip` are not asked, and the others do not get it"""
    v = s.gather(1, idx[:, :p.top]).softmax(-1); return torch.cat([torch.where(v < p.skip, 0., v), s[:, p.E:p.E + 1].sigmoid()], 1)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------- experts
class Plan:
    """Which tokens ask which expert. The pairs are sorted by expert and come in parts of about `room` pairs, each with whole experts"""
    def __init__(self, idx, share, E, room=16384):
        row, slot = (share > 0).nonzero(as_tuple=True); e = idx[row, slot]; order = e.argsort(stable=True); self.row, self.slot, self.e, self.N, self.E = row[order], slot[order], e[order], len(idx), E
        self.sizes = torch.bincount(e, minlength=E).tolist(); self.parts, a, first, n = [], 0, 0, 0
        for e, k in enumerate(self.sizes):
            if n and n + k > room: self.parts.append((first, e, a, a + n)); first, a, n = e, a + n, 0
            n += k
        self.parts.append((first, E, a, a + n))

    def sums(self, first, last, a, b, dev):
        """Matrices that add up rows of pairs: for every expert, and for every token"""
        with torch.no_grad():
            one = torch.ones(b - a, dtype=real, device=dev); each = torch.tensor([0] + self.sizes[first:last]).cumsum(0).to(dev); row = self.row[a:b]; order = row.argsort(stable=True)
            ends = torch.cat([row.new_zeros(1), torch.bincount(row, minlength=self.N).cumsum(0)]); return (torch.sparse_csr_tensor(each, torch.arange(b - a, device=dev), one, (last - first, b - a)), torch.sparse_csr_tensor(ends, order, one, (self.N, b - a)))


def every(x, Q, sizes, first, back=False):
    """Rows of pairs, sorted by expert, times the matrix of their expert"""
    out = torch.empty(len(x), Q.shape[1 if back else 2], dtype=x.dtype, device=x.device); a = 0
    for e, n in enumerate(sizes, first):
        if n: torch.mm(x[a:a + n], Q[e].T if back else Q[e], out=out[a:a + n]); a += n
    return out


class Mixture(torch.autograd.Function):
    """What the experts say to every token [N, D]. z [N, D], share [N, top + 1], scales and biases of both matrices of all experts, mean [experts, h]; M [experts, D, 2h], W [experts, h, D]"""
    @staticmethod
    def forward(ctx, z, share, s1, b1, s2, b2, mean, M, W, plan):
        out, kept, w = torch.zeros_like(z), [], share[plan.row, plan.slot]
        for first, last, a, b in plan.parts:
            if a == b: kept.append(None); continue
            r, e = plan.row[a:b], plan.e[a:b]; x, c = sized(z[r], 256); y = every(x, M, plan.sizes[first:last], first); del x
            g, u = (y.to(real) * c * s1[e] + b1[e]).unflatten(1, (-1, 2, 16)).unbind(2); v, d = sized((F.silu(g) * u).flatten(1) - mean[e], 256); del g, u
            o = every(v, W, plan.sizes[first:last], first); del v; add = plan.sums(first, last, a, b, z.device); out += add[1] @ ((o.to(real) * d * s2[e] + b2[e]) * w[a:b, None]); kept.append((y, c, o, d, add))
        ctx.kept, ctx.all = kept, (w, s1, b1, s2, b2, mean, M, W, plan, share.shape); return out

    @staticmethod
    def backward(ctx, G):
        w, s1, b1, s2, b2, mean, M, W, plan, shape = ctx.all; dz = torch.zeros_like(G); dw = torch.zeros_like(w); ds1, db1, ds2, db2 = (torch.zeros_like(x) for x in (s1, b1, s2, b2))
        for k, (first, last, a, b) in enumerate(plan.parts):
            if a == b: continue
            y, c, o, d, (each, back) = ctx.kept[k]; ctx.kept[k] = None; r, e = plan.row[a:b], plan.e[a:b]; o = o.to(real) * d; S = s2[e]; g = G[r]; dw[a:b] = (g * (o * S + b2[e])).sum(1); g = g * w[a:b, None]
            db2[first:last] = each @ g; ds2[first:last] = each @ (g * o); del o; x, q = sized(g * S, 4); del g, S; v = every(x, W, plan.sizes[first:last], first, True).to(real) * q; del x
            y = y.to(real) * c; S = s1[e]; p, u = (y * S + b1[e]).unflatten(1, (-1, 2, 16)).unbind(2); v = v.unflatten(1, (-1, 16)); t = p.sigmoid(); g = torch.stack([v * u * t * (1 + p * (1 - t)), v * p * t], 2).flatten(1); del p, u, v, t
            db1[first:last] = each @ g; ds1[first:last] = each @ (g * y); del y; x, q = sized(g * S, 4); del g, S; dz += back @ (every(x, M, plan.sizes[first:last], first, True).to(real) * q); del x
        full = torch.zeros(shape, dtype=dw.dtype, device=dw.device); full[plan.row, plan.slot] = dw; return dz, full, ds1, db1, ds2, db2, None, None, None, None


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- end
class End:
    """The gate after the last layer"""
    def __init__(self, d, u, n, z, w, dev):
        self.rank, self.down, self.up = len(u[0]), Dense(d, dev), Dense(u, dev); self.v = {k: torch.as_tensor(np.array(x)).to(dev).to(real) for k, x in dict(n=n, z=z, w=w).items()}; self.knobs, self.dev = {}, dev

    def train(self):
        new = lambda n: torch.zeros(n, device=self.dev, dtype=real); self.down.knobs, self.up.knobs = (dict(scale=new(len(m.s)), bias=new(len(m.s))) for m in (self.down, self.up)); self.knobs = {k: new(len(x)) for k, x in self.v.items()}
        return {f'end.{a}.{n}': x for a, m in (('down', self.down), ('up', self.up)) for n, x in m.knobs.items()} | {f'end.{k}': x for k, x in self.knobs.items()}

    def __call__(self, H):
        v, k = self.v, self.knobs; n, z, w = (v['n'] * (1 + k['n']), v['z'] + k['z'] * v['n'].abs().mean(), v['w'] * (1 + k['w'])) if k else (v['n'], v['z'], v['w'])
        u = unit(H).flatten(1); t = self.up(F.silu(self.down(u * n - z)[:, :self.rank])).sigmoid(); return (u * t * w).unflatten(1, (B, -1)).sum(1)


class Words:
    """The table of the words. column: where a token is in it"""
    def __init__(self, q, s, token, dev):
        self.q, self.s = Dense((q, s, np.zeros(len(s), 'f4')), dev), None; self.q, self.s = self.q.q, self.q.s; self.column = torch.empty(len(token), dtype=torch.long, device=dev); self.column[torch.as_tensor(np.array(token)).to(dev)] = torch.arange(len(token), device=dev)

    def score(self, h): x, c = sized(h, 256); return (x @ self.q).to(real) * c * self.s

    def loss(self, h, ids, p, weight, some=512, grad=True, mark=None):
        """How far the shares of the next words are from those of a teacher, who gives p [n, k] to the words ids [n, k], and the rest to all others. A single word with p = 1: the usual loss. Returns the
        loss of every token and, times weight, the gradient for h. seen: the share of the word `mark` after every token"""
        out, back, seen = [], [], []
        for a in range(0, len(h), some):
            x, at, t = h[a:a + some], self.column[ids[a:a + some]], p[a:a + some].to(real); y = self.score(x); y -= y.logsumexp(-1, keepdim=True); top = y.gather(1, at); q = y.exp_(); seen += [q[:, self.column[mark]].clone()] if mark is not None else []; q.scatter_(1, at, 0.); rest = (1 - t.sum(1)).clamp(min=0); other = q.sum(1).clamp(min=1e-20)
            out.append((torch.xlogy(t, t) - t * top).sum(1) + torch.xlogy(rest, rest) - rest * other.log())
            if grad: q *= (1 - rest / other)[:, None]; q.scatter_(1, at, top.exp() - t); g, c = sized(q * (weight[a:a + some, None] * self.s), 4); back.append((g @ self.q.T).to(real) * c)
        self.seen = torch.cat(seen) if seen else None; return torch.cat(out), torch.cat(back) if grad else None
