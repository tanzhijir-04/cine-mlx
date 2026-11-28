#!/usr/bin/env python3
"""Download official ICLR 2025 GMNet weights from GitHub and convert to MLX BF16 safetensors (no PyTorch required)."""
import io
import os
import pickle
import urllib.request
import zipfile
from collections import OrderedDict
import numpy as np
import mlx.core as mx

DTYPE_MAP = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}

MODELS = [
    ("gmnet-realworld", "https://raw.githubusercontent.com/qtlark/GMNet/main/checkpoints/G_realworld.pth"),
    ("gmnet-cinema", "https://raw.githubusercontent.com/qtlark/GMNet/main/checkpoints/G_synthetic.pth"),
]


class _StorageRef:
    def __init__(self, dtype_name, key, numel):
        self.dtype_name = dtype_name
        self.key = key
        self.numel = numel


def load_pth_bytes(data: bytes) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        storage_cache: dict[str, np.ndarray] = {}

        def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, *args):
            if storage.key not in storage_cache:
                raw = zf.read(f"{prefix}data/{storage.key}")
                storage_cache[storage.key] = np.frombuffer(raw, dtype=DTYPE_MAP[storage.dtype_name])
            arr = storage_cache[storage.key]
            numel = int(np.prod(size)) if len(size) > 0 else 1
            return np.array(arr[storage_offset : storage_offset + numel].reshape(size), copy=True)

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in DTYPE_MAP:
                    return name
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                raise pickle.UnpicklingError(f"Unsupported: {module}.{name}")

            def persistent_load(self, pid):
                _, dtype_name, key, _loc, numel = pid
                return _StorageRef(dtype_name, str(key), int(numel))

        obj = _Unpickler(io.BytesIO(zf.read(pkl_name))).load()
        if isinstance(obj, dict) and "state_dict" in obj:
            obj = obj["state_dict"]
        return dict(obj)


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_roots = [
        os.path.join(repo_root, "native", "models"),
        os.path.expanduser("~/.cache/cine-upscale/models"),
    ]
    for model_id, url in MODELS:
        print(f"Downloading {model_id} from {url} ...")
        raw_bytes = urllib.request.urlopen(url, timeout=30).read()
        sd = load_pth_bytes(raw_bytes)
        mlx_bf16 = {}
        for k, v in sd.items():
            clean_k = k[7:] if k.startswith("module.") else k
            if v.ndim == 4:
                v = np.ascontiguousarray(np.transpose(v, (0, 2, 3, 1)))
            mlx_bf16[clean_k] = mx.array(v.astype(np.float32)).astype(mx.bfloat16)
        for root in out_roots:
            d = os.path.join(root, model_id)
            os.makedirs(d, exist_ok=True)
            out_path = os.path.join(d, "model.safetensors")
            mx.save_safetensors(out_path, mlx_bf16)
            print(f"  Saved {out_path} ({os.path.getsize(out_path) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
