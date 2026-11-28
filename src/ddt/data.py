"""Veri hazırlama — F0.4.

TinyStories train'in ilk ~100MB'ı (son yarım hikaye atılır) + valid.
Karakter seviyesi vocab (90 = en sık 89 karakter + <unk>), uint8 kodlama.
Veri sadece ana düğümde gerekir (K-008).

Kullanım:
    uv run ddt-data                                  # HuggingFace'ten indir (Range ile)
    uv run ddt-data --src-dir ~/okkes/school/dagitik # yerel dosyalardan

Çıktı (data/ git'e girmez):
    data/raw/train.txt, data/raw/valid.txt
    data/cache/vocab.json, data/cache/train.npy, data/cache/valid.npy
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HF_BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"
VALID_FILE = "TinyStoriesV2-GPT4-valid.txt"

EOT = b"<|endoftext|>"
EOT_CHAR = "\0"  # EOT tek karaktere çevrilir ve vocab'a girer
UNK = "<unk>"
N_CP = 0x110000  # unicode kod noktası sayısı
CHUNK = 64 << 20


# ---------------------------------------------------------------- ham veri
def _cut_last_story(b: bytes) -> bytes:
    """Son tam hikayeden (son EOT'tan) sonrasını at."""
    i = b.rfind(EOT)
    if i < 0:
        raise ValueError("veride hiç <|endoftext|> yok")
    return b[: i + len(EOT)] + b"\n"


def _download(url: str, max_bytes: int = 0) -> bytes:
    import httpx

    headers = {"Range": f"bytes=0-{max_bytes - 1}"} if max_bytes > 0 else {}
    buf = bytearray()
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        for chunk in r.iter_bytes(1 << 20):
            buf += chunk
            print(f"\r  {url.rsplit('/', 1)[-1]}: {len(buf) / 2**20:.0f} MB", end="", flush=True)
            if max_bytes > 0 and len(buf) >= max_bytes:  # sunucu Range'i yok sayarsa
                break
    print()
    return bytes(buf[:max_bytes] if max_bytes > 0 else buf)


def _read_local(path: Path, max_bytes: int = 0) -> bytes:
    with open(path, "rb") as f:
        return f.read(max_bytes) if max_bytes > 0 else f.read()


def fetch_raw(out_dir: Path, max_bytes: int, src_dir: Path | None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_p, valid_p = out_dir / "train.txt", out_dir / "valid.txt"
    for name, dst, limit in ((TRAIN_FILE, train_p, max_bytes), (VALID_FILE, valid_p, 0)):
        if dst.exists():
            print(f"  {dst} mevcut, atlandı")
            continue
        b = _read_local(src_dir / name, limit) if src_dir else _download(f"{HF_BASE}/{name}", limit)
        dst.write_bytes(_cut_last_story(b) if limit > 0 else b)
        print(f"  {dst}: {dst.stat().st_size / 2**20:.1f} MB")
    return train_p, valid_p


# ---------------------------------------------------------------- vocab + kodlama
def iter_codepoints(path: Path):
    """Dosyayı satır sınırında parçalar halinde okur, her parça için uint32 kod noktaları verir."""
    rest = b""
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                b, rest = rest, b""
                if not b:
                    return
            else:
                b = rest + b
                cut = b.rfind(b"\n") + 1 or len(b)
                b, rest = b[:cut], b[cut:]
            b = b.replace(b"\0", b"").replace(EOT, EOT_CHAR.encode())
            text = b.decode("utf-8", errors="replace")
            yield np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)


def build_vocab(path: Path, vocab_size: int) -> tuple[list[str], float]:
    counts = np.zeros(N_CP, dtype=np.int64)
    for cp in iter_codepoints(path):
        counts += np.bincount(cp, minlength=N_CP)
    nz = np.nonzero(counts)[0]
    top = nz[np.argsort(-counts[nz], kind="stable")][: vocab_size - 1]
    itos = [chr(c) for c in sorted(top)] + [UNK]
    return itos, float(counts[top].sum() / counts.sum())


def encode_file(path: Path, itos: list[str]) -> np.ndarray:
    unk_id = len(itos) - 1
    table = np.full(N_CP, unk_id, dtype=np.uint8)
    for i, ch in enumerate(itos[:-1]):
        table[ord(ch)] = i
    return np.concatenate([table[cp] for cp in iter_codepoints(path)])


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()[:16]


def prepare(data_dir: Path, max_bytes: int, vocab_size: int, src_dir: Path | None) -> None:
    print("ham veri:")
    train_p, valid_p = fetch_raw(data_dir / "raw", max_bytes, src_dir)
    cache = data_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    print("vocab + kodlama:")
    itos, coverage = build_vocab(train_p, vocab_size)
    train, valid = encode_file(train_p, itos), encode_file(valid_p, itos)
    np.save(cache / "train.npy", train)
    np.save(cache / "valid.npy", valid)
    meta = {
        "itos": itos,
        "coverage": coverage,
        "vocab_size": len(itos),
        "train_chars": int(train.size),
        "valid_chars": int(valid.size),
        "train_sha": _sha(train_p),
        "valid_sha": _sha(valid_p),
    }
    (cache / "vocab.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"  vocab={len(itos)} (kapsama %{100 * coverage:.4f})  "
          f"train={train.size:,}  valid={valid.size:,} karakter")
    print(f"  train_sha={meta['train_sha']}  valid_sha={meta['valid_sha']}")


# ---------------------------------------------------------------- eğitimde kullanım
def load(data_dir: Path | str = "data") -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """(itos, train, valid). train/valid: uint8 tensör."""
    cache = Path(data_dir) / "cache"
    meta = json.loads((cache / "vocab.json").read_text(encoding="utf-8"))
    train = torch.from_numpy(np.load(cache / "train.npy"))
    valid = torch.from_numpy(np.load(cache / "valid.npy"))
    return meta["itos"], train, valid


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, generator=None):
    """Rastgele pencereler: x = data[i:i+T], y = data[i+T]."""
    ix = torch.randint(0, data.numel() - block_size, (batch_size,), generator=generator)
    offs = torch.arange(block_size)
    x = data[ix[:, None] + offs].long()
    y = data[ix + block_size].long()
    return x, y


def main() -> None:
    p = argparse.ArgumentParser(prog="ddt-data", description="TinyStories verisini hazırla")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--max-bytes", type=int, default=100_000_000, help="train'den alınacak byte")
    p.add_argument("--vocab-size", type=int, default=90)
    p.add_argument("--src-dir", type=Path, default=None,
                   help="yerel TinyStories dosyalarının klasörü (yoksa HuggingFace'ten indirilir)")
    a = p.parse_args()
    prepare(a.data_dir, a.max_bytes, a.vocab_size, a.src_dir.expanduser() if a.src_dir else None)


if __name__ == "__main__":
    main()
