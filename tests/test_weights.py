"""Original weights that a person brings: only safetensors files and their text files get through, and a file whose
structure lies is refused before any program reads it."""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from zerodram import weights as w

CONFIG = dict(architectures=['Qwen3ForCausalLM'], model_type='qwen3', num_hidden_layers=2, hidden_size=8,
              vocab_size=16, num_attention_heads=2, num_key_value_heads=1, intermediate_size=12)


def layer(i):
    p = f'model.layers.{i}.'
    return {p + 'self_attn.q_proj.weight': ('BF16', [8, 8]), p + 'mlp.down_proj.weight': ('BF16', [8, 12]),
            p + 'input_layernorm.weight': ('F32', [8])}


def table(n=2):
    t = {'model.embed_tokens.weight': ('BF16', [16, 8]), 'model.norm.weight': ('F32', [8])}
    for i in range(n):
        t.update(layer(i))
    return t


def safetensors(tensors, meta=None, end=b''):
    """The bytes of a safetensors file in which every tensor is zero."""
    header, at = {}, 0
    for name, (kind, shape) in tensors.items():
        size = w.SIZES[kind]
        for d in shape:
            size *= d
        header[name] = dict(dtype=kind, shape=shape, data_offsets=[at, at + size])
        at += size
    if meta is not None:
        header['__metadata__'] = meta
    raw = json.dumps(header).encode()
    raw += b' ' * (-len(raw) % 8)
    return struct.pack('<Q', len(raw)) + raw + bytes(at) + end


def link(target, name):
    """A symbolic link, where the system allows one."""
    try:
        os.symlink(target, name)
        return True
    except OSError:
        return False


def raw(header, data=b''):
    text = header if isinstance(header, bytes) else json.dumps(header).encode()
    return struct.pack('<Q', len(text)) + text + data


class Weights(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.n = 0

    def model(self, files=None, config=None, tokenizer=None, **more):
        """A folder of a small model of the Qwen3 family; `files` replace or add files, None removes one."""
        self.n += 1
        f = self.dir / f'm{self.n}'
        f.mkdir()
        items = {'config.json': json.dumps(config or CONFIG).encode(),
                 'tokenizer.json': json.dumps(tokenizer or dict(model=dict(type='BPE'))).encode(),
                 'tokenizer_config.json': b'{"chat_template": "{{ messages }}"}',
                 'model.safetensors': safetensors(table(), meta={'format': 'pt'}), 'README.md': b'# A model\n'}
        items.update(files or {})
        for name, content in items.items():
            if content is not None:
                (f / name).write_bytes(content)
        return f

    def refused(self, folder, words):
        with self.assertRaises(w.Refused) as e:
            w.folder(folder)
        self.assertIn(words, str(e.exception))

    def test_good(self):
        got = w.folder(self.model())
        self.assertEqual((got['weights'], got['tensors']), (['model.safetensors'], 2 + 3 * 2))
        self.assertEqual(got['config']['model_type'], 'qwen3')
        t = table()
        one, two = dict(list(t.items())[:4]), dict(list(t.items())[4:])
        names = 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'
        where = {k: names[k in two] for k in t}
        index = json.dumps(dict(metadata=dict(total_size=1), weight_map=where)).encode()
        split = {'model.safetensors': None, names[0]: safetensors(one), names[1]: safetensors(two)}
        self.assertEqual(w.folder(self.model({**split, 'model.safetensors.index.json': index}))['tensors'], 8)
        self.refused(self.model(split), 'index')
        where[next(iter(t))] = names[1]
        wrong = json.dumps(dict(weight_map=where)).encode()
        self.refused(self.model({**split, 'model.safetensors.index.json': wrong}), 'index')
        self.refused(self.model({names[0]: safetensors(one)}), 'two files')

    def test_files_that_can_hold_code(self):
        for name in 'pytorch_model.bin', 'model.pt', 'weights.pth', 'x.ckpt', 'a.pkl', 'b.npy', 'MODEL.BIN':
            self.refused(self.model({name: b'\x80\x04K\x01.'}), 'program code')
        for name in 'modeling_qwen3.py', 'run.sh', 'lib.so', 'model.gguf', 'model.onnx', 'picture.png':
            self.refused(self.model({name: b'x'}), 'only weights')
        folder = self.model()
        (folder / 'original').mkdir()
        self.refused(folder, 'original/')
        folder = self.model()
        if link(folder / 'README.md', folder / 'LICENSE'):
            self.refused(folder, 'LICENSE')
        folder = self.model({'model.safetensors': None})
        if link(self.model() / 'model.safetensors', folder / 'model.safetensors'):
            self.refused(folder, 'only weights')
        self.refused(self.model({'model.safetensors': None}), 'no weights')

    def test_configuration(self):
        for change, words in ((dict(auto_map={'AutoModel': 'x.Y'}), 'program code'),
                              (dict(quantization_config={'quant_method': 'gptq'}), 'rounded'),
                              (dict(model_type='llama', architectures=['LlamaForCausalLM']), 'cannot be compressed'),
                              (dict(architectures=['Qwen3MoeForCausalLM']), 'architectures'),
                              (dict(architectures='Qwen3ForCausalLM'), 'architectures'),
                              (dict(num_hidden_layers=3), 'other layers'), (dict(num_hidden_layers=1), 'other layers'),
                              (dict(num_hidden_layers=True), 'num_hidden_layers'),
                              (dict(num_hidden_layers=1000), 'num_hidden_layers'),
                              (dict(hidden_size=16), 'embed_tokens'), (dict(vocab_size=None), 'vocab_size')):
            self.refused(self.model(config={**CONFIG, **change}), words)
        good = json.dumps(CONFIG).encode()
        for text, words in ((good[:-1] + b', "model_type": "qwen3"}', 'repeated'),
                            (good[:-1] + b', "x": NaN}', 'NaN'), (good[:-1] + b', "x": Infinity}', 'Infinity'),
                            (good[:-1] + b', "x": ' + b'1' * 5000 + b'}', 'digits'),
                            (good[:-1] + b', "x": 1e999}', 'too large'),
                            (b'[' * 100000 + b']' * 100000, 'JSON'), (b'\xff\xfe{}', 'JSON'), (b'[1, 2]', 'object')):
            self.refused(self.model({'config.json': text}), words)
        self.refused(self.model({'tokenizer.json': None}), 'tokenizer.json')
        self.refused(self.model(tokenizer=dict(added_tokens=[])), 'tokenizer')
        self.refused(self.model({'tokenizer_config.json': b'"text"'}), 'tokenizer_config.json')
        self.refused(self.model({'chat_template.jinja': b'\xff'}), 'UTF-8')
        self.refused(self.model({'tokenizer.json': b'{"model": {}}' + b' ' * (64 << 20)}), 'longer')

    def test_structure(self):
        good = {'a': dict(dtype='F32', shape=[2], data_offsets=[0, 8])}
        for content, words in (
                (b'', 'too short'), (struct.pack('<Q', 1) + b'{', 'length'), (struct.pack('<Q', 99) + b'{}', 'length'),
                (struct.pack('<Q', 2**64 - 1) + b'{}', 'length'), (raw(b'  {}'), 'JSON object'),
                (raw(b'{"a": 1, "a": 2}'), 'repeated'), (raw(b'{\xff}'), 'JSON'), (raw(b'{}'), '0 tensors'),
                (raw([1]), 'JSON object'), (raw(good, bytes(7)), 'shorter'), (raw(good, bytes(9)), 'after'),
                (raw({'a': {**good['a'], 'dtype': 'F4'}}, bytes(8)), 'type F4'),
                (raw({'a': {**good['a'], 'dtype': 3}}, bytes(8)), 'type 3'),
                (raw({'a': {**good['a'], 'shape': [True, 2]}}, bytes(8)), 'shape'),
                (raw({'a': {**good['a'], 'shape': [-2]}}, bytes(8)), 'shape'),
                (raw({'a': {**good['a'], 'shape': [2.0]}}, bytes(8)), 'shape'),
                (raw({'a': {**good['a'], 'shape': [1] * 9}}, bytes(8)), 'shape'),
                (raw({'a': {**good['a'], 'shape': [3]}}, bytes(8)), 'size'),
                (raw({'a': {**good['a'], 'data_offsets': [8, 0]}}, bytes(8)), 'size'),
                (raw({'a': {**good['a'], 'data_offsets': [0, 8, 9]}}, bytes(8)), 'place'),
                (raw({'a': {**good['a'], 'data_offsets': [0, '8']}}, bytes(8)), 'place'),
                (raw({'a': {**good['a'], 'more': 1}}, bytes(8)), 'description'),
                (raw({'a b': good['a']}, bytes(8)), 'characters'), (raw({'a\n': good['a']}, bytes(8)), 'characters'),
                (raw({**good, 'b': good['a']}, bytes(8)), 'overlap'),
                (raw({**good, 'b': {**good['a'], 'data_offsets': [16, 24]}}, bytes(24)), 'not described'),
                (raw({**good, '__metadata__': {'x': 1}}, bytes(8)), 'metadata')):
            path = self.dir / 'one.safetensors'
            path.write_bytes(content)
            with self.assertRaises(w.Refused) as e:
                w.tensors(path)
            self.assertIn(words, str(e.exception), content[:60])
        path.write_bytes(raw({**good, 'z': dict(dtype='U8', shape=[0, 4], data_offsets=[8, 8])}, bytes(8)))
        self.assertEqual(w.tensors(path), {'a': ('F32', (2,)), 'z': ('U8', (0, 4))})

    def test_random_changes(self):
        """Whatever bytes change, the answer is a refusal or a description that fits the file, never another error."""
        rng, path = random.Random(0), self.dir / 'x.safetensors'
        good = safetensors(table(), meta={'format': 'pt'})
        n = 8 + struct.unpack_from('<Q', good)[0]
        passed = 0
        for i in range(1500):
            bad = bytearray(good)
            for _ in range(rng.randint(1, 4)):
                at = rng.randrange(n + 16)
                bad[at] = rng.choice((rng.randrange(256), *b'{}[]",:0123456789- '))
            cut = rng.choice((len(bad), len(bad), rng.randrange(len(bad) + 1), len(bad) + 1))
            path.write_bytes(bytes(bad[:cut]) + bytes(max(0, cut - len(bad))))
            try:
                found = w.tensors(path)
            except w.Refused:
                continue
            passed += 1
            self.assertTrue(all(kind in w.SIZES for kind, _ in found.values()))
        self.assertGreater(passed, 20)  # some changes only touch spaces or names

    def test_repository(self):
        names = ['.gitattributes', 'README.md', 'config.json', 'generation_config.json', 'merges.txt',
                 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
                 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json',
                 'pytorch_model.bin', 'original/consolidated.00.pth', 'original/model.safetensors', 'modeling.py']
        self.assertEqual(w.chosen(names), ['config.json', 'generation_config.json', 'model-00001-of-00002.safetensors',
                                           'model-00002-of-00002.safetensors', 'model.safetensors.index.json',
                                           'tokenizer.json', 'tokenizer_config.json'])
        with self.assertRaisesRegex(w.Refused, 'pickle'):
            w.chosen(['config.json', 'tokenizer.json', 'pytorch_model.bin', 'original/model.safetensors'])
        with self.assertRaisesRegex(w.Refused, 'no weights'):
            w.chosen(['config.json', 'tokenizer.json'])
        with self.assertRaisesRegex(w.Refused, 'tokenizer.json'):
            w.chosen(['config.json', 'model.safetensors'])

    def test_command(self):
        env = dict(os.environ, PYTHONPATH=str(Path(w.__file__).parents[1]))
        run = lambda f: subprocess.run([sys.executable, '-m', 'zerodram', 'check', str(f)], env=env,
                                       capture_output=True, text=True, timeout=60)
        r = run(self.model())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)['family'], 'qwen3')
        r = run(self.model({'pytorch_model.bin': b'x'}))
        self.assertEqual(r.returncode, 1)
        self.assertTrue(r.stderr.startswith('refused: files that can hold program code'), r.stderr)


if __name__ == '__main__':
    unittest.main()
