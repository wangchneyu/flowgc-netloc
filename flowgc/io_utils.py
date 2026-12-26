import hashlib, json, os, tempfile
from pathlib import Path
import torch
import numpy as np

def _atomic(path,writer):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=f".{path.name}.{os.getpid()}.", suffix=".tmp", delete=False) as stream:
        temp=Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)

def atomic_save_json(obj,path):
    _atomic(path,lambda f:f.write(json.dumps(obj,allow_nan=False,indent=1).encode()))

def atomic_save_torch(obj,path):
    _atomic(path,lambda f:torch.save(obj,f))

def save(path,obj):
    (atomic_save_torch if Path(path).suffix=='.pt' else atomic_save_json)(obj,path)

def sha256_file(path,sidecar=None):
    path=Path(path)
    stat=path.stat()
    key=[str(path.resolve()),stat.st_size,stat.st_mtime_ns]
    if sidecar and Path(sidecar).exists():
        old=json.loads(Path(sidecar).read_bytes())
        if old['key']==key:
            return old['digest']
    with path.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if sidecar:
        atomic_save_json(dict(key=key,digest=digest),sidecar)
    return digest

def signature(*parts):
    return hashlib.sha256(json.dumps(parts,sort_keys=True,default=str).encode()).hexdigest()

def code_hash():
    root=Path(__file__).parent
    return signature([(p.relative_to(root).as_posix(),sha256_file(p)) for p in sorted(root.rglob('*.py'))])

class ReadOnlyMemmap:
    def __init__(self,path,shape=None,pin=False):
        self.arr=np.load(path,mmap_mode='r')
        self.pin=pin
        if shape is not None and (self.arr.shape!=shape or self.arr.dtype!=np.float32):
            raise ValueError(path)

    def __len__(self):
        return len(self.arr)

    def __getitem__(self,i):
        x=torch.from_numpy(self.arr[i].copy())
        return x.pin_memory() if self.pin else x
