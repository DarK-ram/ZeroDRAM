"""The network of our file of Qwen4 in PyTorch, with the numbers that can be trained: thin matrices beside those of the attention, scales and biases of all columns, and the vectors.
All inputs of the products have the units of the file. What is trained is zero at first, in units of what is there (scale, vectors) or of the usual size of an output (bias)."""
import numpy as np
import torch
import torch.nn.functional as F
B, UNIT, BLOCK = 4, 128, 64


def unit(x): return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def fast(x, q):
    """x @ q, in half precision if q has it. Whatever the size of x is, nothing overflows"""
    if q.dtype == torch.float32: return x.float() @ q
    c = 2. ** torch.floor(torch.log2(8 / x.detach().abs().amax().clamp(min=1e-30)))
    return ((x * c).half() @ q).float() / c


class Times(torch.autograd.Function):
    """The same for rows [N, inputs], also backwards"""
    @staticmethod
    def forward(ctx, x, q): ctx.q = q; return fast(x, q)
    @staticmethod
    def backward(ctx, g): return fast(g, ctx.q.T), None


class Dense:
    """A matrix of a layer. scale, bias: what is trained; size: the usual size of its outputs"""
    def __init__(self, m, dev, half):
        q, s, b = m; self.q = torch.as_tensor(q).to(dev).to(torch.float16 if half else torch.float32); self.s, self.b = (torch.as_tensor(np.array(x)).to(dev) for x in (s, b))
        self.scale = self.bias = self.size = self.down = self.up = self.usual = None

    def __call__(self, x):
        y = Times.apply(x, self.q); s, b = self.s, self.b
        if self.scale is not None: s, b = s * (1 + self.scale), b + self.bias * self.size
        y = y * s + b
        return y if self.down is None else y + ((x / self.usual) @ self.down) @ self.up * self.size


class Gate: pass


class Layer:
    """Everything of a layer but its experts"""
    def __init__(self, p, i, dev, half):
        self.p, self.i, self.dev, self.looks = p, i, dev, bool(p.looks[i]); m = [p.dense(i, k) for k in range(8)]; self.m = [x and Dense(x, dev, half) for x in m]
        self.v = {k: torch.as_tensor(x.copy()).to(dev) for k, x in p.vectors(i).items()}; self.delta = {}

    def at(self, k):
        v = self.v[k]; return v * (1 + self.delta[k]) if k in self.delta else v

    def gate(self, H, g):
        """What the next part gets, and what every branch gets of its result"""
        p, k = self.p, 1 if g == '1' else 5; u = unit(H).flatten(1); y = self.m[k](u * self.at('n' + g) - self.v['z' + g])
        t = self.m[k + 1](F.silu(y[:, :p.rank])).sigmoid()
        return (u * t * self.at('w' + g)).unflatten(1, (B, -1)).sum(1) - self.v['s' + g], 2 * y[:, p.rank:p.rank + B].sigmoid()

    def before(self, H, T, grams=None):
        """The states after the attention, what the experts get, their scores, and the shares of the branches in their result"""
        if self.m[0] is not None: H = self.lexical(H, self.m[0](grams), T)
        x, w = self.gate(H, '1'); y = self.m[3](x); o = (self.attention if self.looks else self.recurrence)(y, T) * self.at('ao') - self.v['zo']
        H = H + self.m[4](o)[:, None] * w[..., None]; z, w = self.gate(H, '2')
        return H, z, self.m[7](z), w

    def lexical(self, H, y, T):
        D = self.p.D; key, value = y[:, :B * D].view_as(H), y[:, None, B * D:]; g = (unit(key) * unit(H) * self.at('pg').view(B, D)).sum(-1, keepdim=True)
        z = (g.abs().clamp(min=1e-6).sqrt() * g.sign()).sigmoid() * value; far = 3; c = self.at('pc').view(4, B * D).T[:, None]
        u = F.pad(unit(z).reshape(-1, T, B * D).transpose(1, 2), (3 * far, 0)); u = F.silu(F.conv1d(u, c, groups=B * D, dilation=far))
        return H + z + u.transpose(1, 2).reshape(z.shape)

    def turn(self, x):
        """x [texts, T, heads, dimensions]: the first 64 of these turn with the place"""
        T, some = x.shape[1], 64
        if getattr(self.p, 'turned', None) is None or self.p.turned[0].shape[0] < T or self.p.turned[0].device != x.device:
            cos, sin = rotary(self.p, T, x.device); self.p.turned = cos, sin
        cos, sin = (c[:T, None] for c in self.p.turned); u, v = x[..., :some].unflatten(-1, (-1, 2, 16)).unbind(-2)
        y = torch.stack([u * cos - v * sin, v * cos + u * sin], -2).flatten(-3); return torch.cat([y, x[..., some:]], -1)

    def attention(self, y, T):
        p = self.p; H, G, HD = p.H, p.kv, p.HD; a = y[:, :(2 * H + 2 * G) * HD].view(-1, T, 2 * H + 2 * G, HD); q, k, v, g = a.split([H, G, G, H], 2)
        q = self.turn(unit(q) * self.at('nq').view(G, HD).repeat_interleave(H // G, 0)).transpose(1, 2); k = self.turn(unit(k) * self.at('nk').view(G, HD)).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(H // G, 1), v.transpose(1, 2).repeat_interleave(H // G, 1), is_causal=True)
        return (o.transpose(1, 2) * g.sigmoid()).flatten(2).flatten(0, 1)

    def recurrence(self, y, T):
        p = self.p; KH, VH = p.KH, p.VH; y = y.view(-1, T, y.shape[1]); C, s, n = (2 * KH + VH) * UNIT, VH // KH, len(y); conv = self.at('conv').view(4, C).T[:, None]
        u = F.silu(F.conv1d(F.pad(y[..., :C].transpose(1, 2), (3, 0)), conv, groups=C)).transpose(1, 2); q, k, val = u.split([KH * UNIT, KH * UNIT, VH * UNIT], -1)
        z, step, decay = y[..., C:C + VH * UNIT + 2 * VH].split([VH * UNIT, VH, VH], -1); one = lambda a: a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1e-6)
        q = (one(q.view(n, T, KH, UNIT)) / UNIT**.5).transpose(1, 2); k = one(k.view(n, T, KH, UNIT)).transpose(1, 2)
        val, beta, g = val.view(n, T, VH, UNIT).transpose(1, 2), step.sigmoid().transpose(1, 2), (self.at('rate') * F.softplus(decay)).transpose(1, 2)
        S, out, eye = torch.zeros(n, VH, UNIT, UNIT, device=y.device), [], torch.eye(BLOCK, device=y.device); many = lambda m: m.repeat_interleave(s, 1)
        for a in range(0, T, BLOCK):
            t = slice(a, a + BLOCK); K, Q = k[:, :, t], q[:, :, t]; cum = g[:, :, t].cumsum(-1); fade = (cum[..., :, None] - cum[..., None, :]).tril().exp().tril()
            e, b = cum.exp()[..., None], beta[:, :, t, None]; lower = b * (many(K @ K.mT) * fade).tril(-1); K, qk, Q = many(K), many(Q @ K.mT), many(Q); m = K.shape[2]
            d = torch.linalg.solve_triangular(eye[:m, :m] + lower, b * (val[:, :, t] - e * (K @ S)), upper=False, unitriangular=True)
            out.append(e * (Q @ S) + (qk * fade) @ d); last = cum[..., -1:, None]; S = last.exp() * S + (K * (last - cum[..., None]).exp()).mT @ d
        return (unit(torch.cat(out, 2).transpose(1, 2)) * z.reshape(n, T, VH, UNIT).sigmoid()).flatten(2).flatten(0, 1)


def rotary(p, T, dev):
    """The turns of the places 0 .. T-1 [T, 2, 16], from the tables of the file"""
    f = p.speed.to(dev); t = torch.arange(T, device=dev)[:, None] * f; return t.cos().view(T, 2, 16), t.sin().view(T, 2, 16)


def route(p, s, skip=True):
    """Experts [N, top + 1] and their shares. Those with a small share are not asked, and the others do not get it"""
    v, i = s[:, :p.E].topk(p.top, -1); v = v.softmax(-1); v = torch.where(v < p.skip, 0., v) if skip else v
    return torch.cat([i, torch.full_like(i[:, :1], p.E)], 1), torch.cat([v, s[:, p.E:p.E + 1].sigmoid()], 1)


def shares(p, s, idx):
    v = s.gather(1, idx[:, :p.top]).softmax(-1); return torch.cat([torch.where(v < p.skip, 0., v), s[:, p.E:p.E + 1].sigmoid()], 1)


class End:
    def __init__(self, p, dev, half):
        d, u, n, z, w = p.end(); self.p, self.down, self.up = p, Dense(d, dev, half), Dense(u, dev, half); self.n, self.z, self.w = (torch.as_tensor(np.array(x)).to(dev) for x in (n, z, w))

    def __call__(self, H):
        u = unit(H).flatten(1); t = self.up(F.silu(self.down(u * self.n - self.z)[:, :self.p.rank])).sigmoid(); return (u * t * self.w).unflatten(1, (B, -1)).sum(1)
