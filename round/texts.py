"""Texts for the training, and what the published model says to them. A file of texts: ids (all tokens, one text after the other), sizes [texts, 3]: tokens that others wrote, tokens of the model, the
place of the end of the thoughts among them (-1: there is none), kind [texts], test [texts]"""
import os
import numpy as np
END, PAD = int(os.environ.get('END', 248069)), int(os.environ.get('PAD', 248044))  # other ones for tests


class Texts:
    def __init__(self, path, longest=8192):
        d = np.load(path, allow_pickle=False); self.ids, self.sizes, self.kind, self.test = d['ids'], d['sizes'].astype('i8'), d['kind'], d['test']; self.start = np.concatenate([[0], self.sizes[:, :2].sum(1).cumsum()]); self.longest = longest
        self.long = np.minimum(self.sizes[:, :2].sum(1), longest)
    def __len__(self): return len(self.sizes)

    def batches(self, room, which=None, rng=None, step=64):
        """Texts of about the same length together, `room` tokens in a part: [(ids [texts, T], numbers of the texts)]. What is missing at the end is filled up"""
        which = np.arange(len(self)) if which is None else np.asarray(which); size = self.long[which].astype('f8'); order = which[np.argsort(size * (1 if rng is None else np.exp(.1 * rng.normal(size=len(size)))), kind='stable')]; out, now, T = [], [], 0
        def close():
            x = np.full((len(now), T), PAD, 'i4')
            for r, k in zip(x, now): r[:self.long[k]] = self.ids[self.start[k]:self.start[k] + self.long[k]]
            out.append((x, np.array(now)))
        for k in order:
            t = max(T, -(-self.long[k] // step) * step)
            if now and t * (len(now) + 1) > room: close(); now, t = [], -(-self.long[k] // step) * step
            now.append(k); T = t
        if now: close()
        if rng is not None: rng.shuffle(out)
        return out

    def weights(self, x, which, asked=.1):
        """How much every token counts: 1 for those after which the model writes, less for what others wrote, nothing for what was filled up or has nothing after it"""
        w = np.zeros(x.shape, 'f4')
        for r, k in zip(w, which): n = self.long[k]; r[:n - 1] = asked; r[max(self.sizes[k, 0] - 1, 0):n - 1] = 1
        return w

    def store(self, out, parts, best, share, loss):
        """What the teacher said, in the order of the texts"""
        at = np.concatenate([[0], self.long.cumsum()]); K = best[0].shape[-1]; a, b, c = np.zeros((at[-1], K), 'i4'), np.zeros((at[-1], K), 'f2'), np.zeros(at[-1], 'f4')
        for (x, which), p, q, l in zip(parts, best, share, loss):
            for j, k in enumerate(which): n, s = self.long[k], j * x.shape[1]; a[at[k]:at[k + 1]], b[at[k]:at[k + 1]], c[at[k]:at[k + 1]] = p[s:s + n], q[s:s + n], l[s:s + n]
        np.savez(out, best=a, share=b, loss=c, at=at)
        for k in np.unique(self.kind):
            l, m, e = [], [], []
            for i in np.flatnonzero(self.kind == k):
                n, r, w = self.sizes[i]; y = c[at[i] + n - 1:at[i + 1] - 1]; l.append(-y); w = w if 0 <= w < len(y) else len(y); m.append(-y[:w]); s = np.where(a[at[i] + n - 1:at[i + 1] - 1] == END, np.exp(b[at[i] + n - 1:at[i + 1] - 1].astype('f4')), 0).sum(1); e.append(s[:w + 1].sum())
            print(f'  {k:10s} {len(l):5d} texts, {sum(map(len, l)):8d} tokens of the model: loss {np.concatenate(l).mean():.4f}, thoughts {np.concatenate(m).mean() if sum(map(len, m)) else 0:.4f}, chances of their end {np.mean(e):.3f}')
