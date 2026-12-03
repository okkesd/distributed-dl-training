"""Sıkıştırma — F8.1 (Ökkeş). blosc2 + zstd + byte shuffle (K-019).

Kayıpsız: doğruluk testi (K-012) bozulmaz. Kayıplı filtreler (TRUNC_PREC, ZFP) kullanılmaz.
serialize.encode(t, compression=...) çağırır; karşı taraf `X-Compression` header'ına göre açar.
Ayarlar F8.2 ölçümüne göre, karar F8.3 (S-014).
"""
import blosc2

# İsim → (codec, clevel, filtre). Header'daki değer isimdir.
METHODS = {
    "blosc2-zstd": (blosc2.Codec.ZSTD, 1, blosc2.Filter.SHUFFLE),  # 08'deki varsayılan
    "blosc2-zstd3": (blosc2.Codec.ZSTD, 3, blosc2.Filter.SHUFFLE),
    "blosc2-zstd-bit": (blosc2.Codec.ZSTD, 1, blosc2.Filter.BITSHUFFLE),
    "blosc2-lz4": (blosc2.Codec.LZ4, 1, blosc2.Filter.SHUFFLE),
}

# Sıkıştırma thread'i. Hesap thread'leriyle (K-031: 4) yarışır; F8.2'de 1 ve 4 ölçülür.
NTHREADS = 1


def compress(data, method: str = "blosc2-zstd", typesize: int = 4,
             nthreads: int | None = None) -> bytes:
    codec, clevel, filt = METHODS[method]
    cp = blosc2.CParams(codec=codec, clevel=clevel, typesize=typesize,
                        filters=[filt], nthreads=nthreads or NTHREADS)
    return blosc2.compress2(data, cparams=cp)


def decompress(data, nthreads: int | None = None) -> bytes:
    """blosc2 çerçevesi kendini tanımlar: codec/filtre bilgisi gerekmez."""
    return blosc2.decompress2(data, dparams=blosc2.DParams(nthreads=nthreads or NTHREADS))
