"""gather.py OUT.npz [name=value ..]: texts for the training: answers that the published model has written itself (shisuiki/Qwen4-35B-A3B-Traces, Apache-2.0), and pages of the web in several languages
(FineWeb-2 and FineWeb, ODC-By). Numbers of tokens in thousands"""
import io, json, os, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, HERE + '/../../v390/swift']
import numpy as np
from delta import get
o = dict(think=300, low=40, plain=170, raw=40, web=100, longest=4096, seed=0, file=3, test=12); o |= {k: int(v) for k, v in (a.split('=') for a in sys.argv[2:])}; start = time.time(); log = lambda *a: print(f'{time.time() - start:6.0f} s ', *a, flush=True)
DATA, END = 'https://huggingface.co/datasets/shisuiki/Qwen4-35B-A3B-Traces/resolve/main/', 248069
def names(): return sorted(x['path'] for x in json.loads(get('https://huggingface.co/api/datasets/shisuiki/Qwen4-35B-A3B-Traces/tree/main/data?recursive=true')) if x['path'].endswith('.parquet'))
def rows(path):
    import pyarrow.parquet as pq
    b = get(DATA + path); log(path, f'{len(b) / 1e6:.0f} MB'); return pq.read_table(io.BytesIO(b)).to_pandas()
def main(out):
    rng = np.random.default_rng(o['seed']); files = names(); log(len(files), 'files'); d = rows(files[o['file']]); log(len(d), 'answers,', ', '.join(d.columns)); texts, sizes, kind, test = [], [], [], []
    def add(k, asked, own):
        x = (list(asked) + list(own))[:o['longest']]; n = min(len(asked), len(x)); y = np.array(x[n:]); w = np.flatnonzero(y == END); texts.append(np.array(x, 'i4')); sizes.append((n, len(x) - n, w[0] if len(w) else -1)); kind.append(k); test.append(False)
    order = rng.permutation(len(d)); think, low = d['mode'] == 'chat_think', d['reasoning_effort'].astype(str) == 'low'; warm = d['temperature'] > 0
    for k, some in (('think', think & ~low & warm), ('low', think & low), ('plain', (d['mode'] == 'chat_nothink') & warm), ('raw', d['mode'] == 'raw_completion')):
        n = 0; first = len(texts)
        for r in (d.iloc[i] for i in order[some.to_numpy()[order]]):
            if n >= 1000 * o[k]: break
            if len(r['prompt_token_ids']) < o['longest'] // 2 and len(r['response_token_ids']) > 8: add(k, r['prompt_token_ids'], r['response_token_ids']); n += len(texts[-1])
        for i in range(first, min(first + o['test'], len(texts))): test[i] = True
        log(k, len(texts) - first, 'texts', n, 'tokens')
    from tokenizers import Tokenizer
    t = Tokenizer.from_str(get('https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/tokenizer.json').decode()); places = [('HuggingFaceFW%2Ffineweb-2', c) for c in ('ita_Latn', 'fra_Latn', 'deu_Latn', 'spa_Latn', 'por_Latn')] + [('HuggingFaceFW%2Ffineweb', 'CC-MAIN-2024-51')]; first = len(texts)
    for (data, c), share in zip(places, (.4, .1, .1, .1, .1, .2)):
        n, at = 0, 1000
        while n < 1000 * o['web'] * share and at < 40000:
            try: r = json.loads(get(f'https://datasets-server.huggingface.co/rows?dataset={data}&config={c}&split=train&offset={at}&length=60'))['rows']
            except Exception as e: log(c, repr(e)[:100]); break
            at += 2011; time.sleep(1); joined = []
            for x in r: joined += t.encode(x['row']['text'], add_special_tokens=False).ids[:1500] + [248044]
            for a in range(0, len(joined) - 1024, 1024):
                if n < 1000 * o['web'] * share: add('italian' if c == 'ita_Latn' else 'web', [], joined[a:a + 1024]); n += 1024; test[-1] = a == 0 and at < 7100
        log(c, n)
    np.savez_compressed(out, ids=np.concatenate(texts), sizes=np.array(sizes), kind=np.array(kind), test=np.array(test)); log(out, len(texts), 'texts', sum(map(len, texts)), 'tokens;', {k: (kind.count(k), sum(b for a, b in zip(kind, test) if a == k)) for k in dict.fromkeys(kind)})
if __name__ == '__main__': main(sys.argv[1])
