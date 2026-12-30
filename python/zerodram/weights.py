"""The check of original weights that a person brings: only the weights themselves, in safetensors files, and the few
text files that say how to read them are accepted, and the structure of every file is checked before any program reads
it. Nothing that can hold program code gets through: pickle files (.bin, .pt, .pth, .ckpt, .pkl), programs, libraries,
and models that need code of their own (auto_map, trust_remote_code). Only the standard library is used, so the check
can run before anything else is installed.

    python -m zerodram check FOLDER    prints what the folder holds, or why it is refused"""
import json
import math
import re
import struct
from pathlib import Path

# Bytes of one number in the types of the safetensors format.
SIZES = {'BOOL': 1, 'U8': 1, 'I8': 1, 'F8_E5M2': 1, 'F8_E4M3': 1, 'F8_E8M0': 1, 'I16': 2, 'U16': 2, 'F16': 2,
         'BF16': 2, 'I32': 4, 'U32': 4, 'F32': 4, 'I64': 8, 'U64': 8, 'F64': 8}
# Text files that programs read, and their largest sizes.
TEXTS = {'config.json': 1 << 20, 'generation_config.json': 1 << 20, 'tokenizer.json': 64 << 20,
         'tokenizer_config.json': 8 << 20, 'special_tokens_map.json': 1 << 20, 'chat_template.jinja': 1 << 20,
         'chat_template.json': 1 << 20}
# Documents that no program reads; they may stay in the folder.
DOCUMENTS = {'README.md', 'LICENSE', 'LICENSE.md', 'LICENSE.txt', 'NOTICE', 'NOTICE.md', 'NOTICE.txt',
             'USAGE_POLICY.md', '.gitattributes'}
HEADER = 100_000_000  # the longest header, as in the safetensors library
WEIGHTS = re.compile(r'[\w.\-]{1,200}\.safetensors', re.ASCII)
INDEX = re.compile(r'[\w.\-]{1,200}\.safetensors\.index\.json', re.ASCII)
NAME = re.compile(r'[\w.\-/:]{1,300}', re.ASCII)  # of a tensor
PICKLE = re.compile(r'.*\.(bin|pt|pth|ckpt|pkl|pickle|npy|npz|joblib)', re.IGNORECASE)
# The families that a compressor of this project reads, by `model_type`: their class in `architectures`.
FAMILIES = {'qwen3': 'Qwen3ForCausalLM', 'qwen3_moe': 'Qwen3MoeForCausalLM'}


class Refused(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise Refused(message)


def strict(raw, what):
    """JSON in UTF-8, without repeated keys and without NaN or Infinity."""
    def pairs(items):
        d = dict(items)
        need(len(d) == len(items), f'{what}: a key is repeated')
        return d

    def constant(name):
        raise Refused(f'{what}: {name} is not a JSON number')

    def whole(digits):
        need(len(digits) <= 40, f'{what}: a number of {len(digits)} digits')
        return int(digits)

    def real(digits):
        x = float(digits)
        need(len(digits) <= 60 and math.isfinite(x), f'{what}: a number that is too long or too large')
        return x
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant, parse_int=whole,
                          parse_float=real)
    except Refused:
        raise
    except (ValueError, RecursionError) as e:  # also bad UTF-8, numbers of thousands of digits and deep nesting
        raise Refused(f'{what}: not valid JSON ({type(e).__name__})') from None


def plain(path):
    """A regular file, not a link to somewhere else."""
    return path.is_file() and not path.is_symlink()


def text(path, limit):
    need(plain(path), f'{path.name}: not a plain file')
    need(path.stat().st_size <= limit, f'{path.name}: longer than {limit} bytes')
    return path.read_bytes()


def tensors(path):
    """The tensors of a safetensors file, {name: (type, shape)}. Its header must describe every byte, once."""
    path = Path(path)
    need(plain(path), f'{path.name}: not a plain file')
    size = path.stat().st_size
    with open(path, 'rb') as f:
        head = f.read(8)
        need(len(head) == 8, f'{path.name}: too short')
        n, = struct.unpack('<Q', head)
        need(2 <= n <= min(HEADER, size - 8), f'{path.name}: the length of its header is wrong')
        raw = f.read(n)
    need(len(raw) == n and raw[:1] == b'{', f'{path.name}: the header is not a JSON object')
    header = strict(raw.rstrip(b' '), path.name)  # the header may end with spaces
    need(isinstance(header, dict), f'{path.name}: the header is not a JSON object')
    meta = header.pop('__metadata__', {})
    need(isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()), f'{path.name}: wrong metadata')
    need(0 < len(header) <= 200_000, f'{path.name}: {len(header)} tensors')
    spans, out = [], {}
    for name, t in header.items():
        what = f'{path.name}: tensor {name[:60]!r}'
        need(NAME.fullmatch(name), f'{what}: a name of other characters')
        need(isinstance(t, dict) and set(t) == {'dtype', 'shape', 'data_offsets'}, f'{what}: wrong description')
        kind, shape, at = t['dtype'], t['shape'], t['data_offsets']
        need(isinstance(kind, str) and kind in SIZES, f'{what}: type {str(kind)[:20]} is not accepted')
        need(isinstance(shape, list) and len(shape) <= 8 and all(type(d) is int and 0 <= d < 1 << 40 for d in shape),
             f'{what}: wrong shape')
        need(isinstance(at, list) and len(at) == 2 and all(type(x) is int for x in at), f'{what}: wrong place')
        begin, end = at
        need(0 <= begin <= end and end - begin == math.prod(shape) * SIZES[kind], f'{what}: its size does not fit')
        spans.append((begin, end))
        out[name] = kind, tuple(shape)
    reached = 0
    for begin, end in sorted(spans):
        need(begin == reached, f'{path.name}: tensors overlap, or bytes between them are not described')
        reached = end
    need(8 + n + reached <= size, f'{path.name}: the file is shorter than its header says')
    need(8 + n + reached == size, f'{path.name}: there are bytes after the last tensor')
    return out


def number(c, key, top):
    need(type(c.get(key)) is int and 0 < c[key] <= top, f'config.json: {key} is missing or out of range')
    return c[key]


def configuration(raw, families):
    c = strict(raw, 'config.json')
    need(isinstance(c, dict), 'config.json: not a JSON object')
    need('auto_map' not in c, 'config.json: this model needs program code of its own (auto_map); it is not accepted')
    need('quantization_config' not in c, 'config.json: these weights were already rounded; bring the original ones')
    family = c.get('model_type')
    need(isinstance(family, str) and family in families,
         f'config.json: the family {str(family)[:40]!r} cannot be compressed yet; accepted: {", ".join(sorted(families))}')
    need(c.get('architectures') == [families[family]], f'config.json: architectures must be ["{families[family]}"]')
    for key, top in ('num_hidden_layers', 256), ('hidden_size', 65536), ('vocab_size', 1 << 20), \
                    ('num_attention_heads', 1024), ('num_key_value_heads', 1024), ('intermediate_size', 1 << 20):
        number(c, key, top)
    return c


def folder(path, families=FAMILIES, most=None):
    """Checks a folder of original weights. Returns {'config', 'weights', 'tensors', 'bytes'}; refuses with the reason."""
    path = Path(path)
    need(path.is_dir() and not path.is_symlink(), 'not a folder')
    weights, texts, other, index = [], {}, [], None
    for p in sorted(path.iterdir()):
        if not plain(p):
            other.append(p.name + ('/' if p.is_dir() else ''))
        elif WEIGHTS.fullmatch(p.name):
            weights.append(p)
        elif p.name in TEXTS:
            texts[p.name] = text(p, TEXTS[p.name])
        elif INDEX.fullmatch(p.name):
            need(index is None, 'more than one index of the weights')
            index = strict(text(p, 64 << 20), p.name)
        elif p.name in DOCUMENTS:
            text(p, 1 << 20)
        else:
            other.append(p.name)
    pickled = [n for n in other if PICKLE.fullmatch(n)]
    need(not pickled, f'files that can hold program code are not accepted: {", ".join(pickled[:5])}; bring .safetensors')
    need(not other, f'only weights (.safetensors) and their text files are accepted, not: {", ".join(other[:8])}')
    need(weights, 'there are no weights (.safetensors)')
    need('config.json' in texts and 'tokenizer.json' in texts, 'config.json and tokenizer.json are needed')
    c = configuration(texts['config.json'], families)
    t = strict(texts['tokenizer.json'], 'tokenizer.json')
    need(isinstance(t, dict) and isinstance(t.get('model'), dict), 'tokenizer.json: there is no model of the tokenizer')
    for name in set(texts) - {'config.json', 'tokenizer.json', 'chat_template.jinja'}:
        need(isinstance(strict(texts[name], name), dict), f'{name}: not a JSON object')
    if 'chat_template.jinja' in texts:
        try:
            texts['chat_template.jinja'].decode('utf-8')
        except UnicodeDecodeError:
            raise Refused('chat_template.jinja: not UTF-8 text') from None
    found, where = {}, {}
    for p in weights:
        for name, t in tensors(p).items():
            need(name not in found, f'tensor {name[:60]!r} is in two files')
            found[name], where[name] = t, p.name
    if len(weights) > 1 or index is not None:
        need(isinstance(index, dict) and isinstance(index.get('weight_map'), dict), 'the index of the weights is missing')
        need(index['weight_map'] == where, 'the index of the weights does not say where every tensor is')
    layers, dim, vocab = c['num_hidden_layers'], c['hidden_size'], c['vocab_size']
    need(found.get('model.embed_tokens.weight', ('', ()))[1] == (vocab, dim),
         'model.embed_tokens.weight does not have the shape that config.json says')
    seen = {int(m.group(1)) for m in map(re.compile(r'model\.layers\.(\d{1,4})\.').match, found) if m}
    need(seen == set(range(layers)), f'the files have other layers than the {layers} of config.json')
    size = sum(p.stat().st_size for p in weights)
    if most is not None:
        need(size <= most, f'{size / 1e9:.1f} GB of weights, more than {most / 1e9:.0f} GB')
    return dict(config=c, weights=[p.name for p in weights], tensors=len(found), bytes=size)


def chosen(names):
    """Of the files of a repository, those to download: the weights and their text files, nothing else. Refuses
    repositories whose weights are only in files that can hold program code."""
    names = [n for n in names if isinstance(n, str)]
    pick = [n for n in names if WEIGHTS.fullmatch(n) or n in TEXTS or INDEX.fullmatch(n)]
    if not any(WEIGHTS.fullmatch(n) for n in pick):
        pickled = [n for n in names if PICKLE.fullmatch(n.rsplit('/', 1)[-1])]
        need(not pickled, 'its weights are only in files that can hold program code (pickle); they are not accepted')
        need(False, 'there are no weights (.safetensors)')
    need('config.json' in pick and 'tokenizer.json' in pick, 'config.json and tokenizer.json are needed')
    return sorted(pick)
