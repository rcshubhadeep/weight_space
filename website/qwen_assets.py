"""Export tokenizer, file checks and FP16 SMS answer rows, never the full checkpoint."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

root = Path('artifacts/qwen2.5-1.5b-instruct')
out = Path('website/public/qwen')
out.mkdir(exist_ok=True, parents=True)
source = Path('results/library_milestone/sms')
audit = json.loads((source/'report.json').read_text())['audit']
token_path = root/'tokenizer.json'
tok = json.loads(token_path.read_text(encoding='utf8'))
tokenizer = Tokenizer.from_file(str(token_path))
with (root/'model.safetensors').open('rb') as f:
    header = json.loads(f.read(int.from_bytes(f.read(8),'little')))
    start = f.tell()
    rows = []
    for index in audit['token_ids']:
        f.seek(start + index*3072)
        rows.append((np.frombuffer(f.read(3072),dtype='<u2').astype('<u4')<<16).view('<f4'))
    f.seek(0)
    hashes = []
    full = hashlib.sha256()
    while chunk := f.read(32*1024**2):
        hashes.append(hashlib.sha256(chunk).hexdigest())
        full.update(chunk)
    assert full.hexdigest() == 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
delta = load_file(source/'edit.safetensors')['delta']
np.stack([rows, np.array(rows)+audit['strength']*delta]).astype('<f2').astype('<f4').tofile(out/'heads.bin')
payload = dict(vocab=tok['model']['vocab'],merges=tok['model']['merges'],hashes=hashes)
(out/'tokens.gz').write_bytes(gzip.compress(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
tests = [e['text'] for e in json.loads(Path('website/src/probe.json').read_text())['examples']]
tests += ['Hi! Meet at 9:30?','Straße 世界 ☀', "I'm here.\nAre you?"]
def template(text):
    return ('<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n'
            '<|im_start|>user\nClassify the text. A = ham, B = spam. Answer with one letter.\nText: '
            +text+'<|im_end|>\n<|im_start|>assistant\nAnswer:')
Path('website/qwen/fixtures.json').write_text(json.dumps({m:tokenizer.encode(template(m)).ids for m in tests}))
