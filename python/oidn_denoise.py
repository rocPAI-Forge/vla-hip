"""Denoise RGB images with Intel Open Image Denoise through its C API (ctypes), on the AMD GPU.

OIDN 2.5.1's Linux release has a HIP device (gfx1151 works) next to the CPU one:

    curl -L -O https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x86_64.linux.tar.gz
    tar xzf oidn-2.5.1.x86_64.linux.tar.gz        # OIDN_DIR points at the unpacked directory

sapien 3.0.0b1's own denoiser cannot run here: its svulkan2 calls oidnNewCUDADevice and
shares Vulkan memory through a statically linked CUDA runtime, so a newer OIDN cannot be
swapped in. This module denoises the frames after the render instead, on the colour image
alone (the renderer's own call also gives OIDN albedo and normal buffers).

Run with LD_LIBRARY_PATH=$OIDN_DIR/lib:/opt/rocm/lib so the HIP plugin finds ROCm's runtime.

    d = Denoiser("hip")            # or "cpu"
    out = d(rgb_uint8_or_float)    # HxWx3; uint8 in gives uint8 out, float in [0, 1] gives float
"""
import ctypes as C
import os
from pathlib import Path

import numpy as np

OIDN_DIR = Path(os.environ.get("OIDN_DIR", Path.home() / ".cache" / "oidn-2.5.1.x86_64.linux"))
OIDN_DEVICE_TYPE_CPU, OIDN_DEVICE_TYPE_HIP = 1, 4
OIDN_FORMAT_FLOAT3 = 3
OIDN_QUALITY_HIGH = 6


def _load():
    lib_dir = str(OIDN_DIR / "lib")
    # the HIP plugin needs ROCm's runtime; the plugin dlopens relative to the core library
    os.environ["LD_LIBRARY_PATH"] = f"{lib_dir}:/opt/rocm/lib:{os.environ.get('LD_LIBRARY_PATH', '')}"
    for dep in ("libtbb.so.12",):
        try:
            C.CDLL(str(OIDN_DIR / "lib" / dep), mode=C.RTLD_GLOBAL)
        except OSError:
            pass
    return C.CDLL(str(OIDN_DIR / "lib" / "libOpenImageDenoise.so.2.5.1"))


class Denoiser:
    def __init__(self, device="hip", quality=OIDN_QUALITY_HIGH):
        L = self.L = _load()
        L.oidnGetPhysicalDeviceString.restype = C.c_char_p
        L.oidnNewDevice.restype = C.c_void_p
        L.oidnNewFilter.restype = C.c_void_p
        L.oidnNewFilter.argtypes = [C.c_void_p, C.c_char_p]
        L.oidnGetDeviceError.argtypes = [C.c_void_p, C.POINTER(C.c_char_p)]
        want = OIDN_DEVICE_TYPE_HIP if device == "hip" else OIDN_DEVICE_TYPE_CPU
        self.dev = L.oidnNewDevice(want)
        L.oidnCommitDevice.argtypes = [C.c_void_p]
        L.oidnCommitDevice(self.dev)
        self._check()
        self.device, self.quality = device, quality

    def _check(self):
        msg = C.c_char_p()
        code = self.L.oidnGetDeviceError(self.dev, C.byref(msg))
        if code != 0:
            raise RuntimeError(f"OIDN error {code}: {msg.value.decode() if msg.value else ''}")

    def __call__(self, img):
        L = self.L
        is8 = img.dtype == np.uint8
        x = np.ascontiguousarray(img, np.float32) / (255.0 if is8 else 1.0)
        h, w, _ = x.shape
        out = np.empty_like(x)
        f = L.oidnNewFilter(self.dev, b"RT")
        # device buffers (a GPU device cannot read host pointers)
        L.oidnNewBuffer.restype = C.c_void_p
        L.oidnNewBuffer.argtypes = [C.c_void_p, C.c_size_t]
        L.oidnWriteBuffer.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t, C.c_void_p]
        L.oidnReadBuffer.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t, C.c_void_p]
        L.oidnReleaseBuffer.argtypes = [C.c_void_p]
        L.oidnSetFilterImage.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p, C.c_int,
                                        C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t]
        nbytes = x.nbytes
        bin_ = L.oidnNewBuffer(self.dev, nbytes)
        bout = L.oidnNewBuffer(self.dev, nbytes)
        L.oidnWriteBuffer(bin_, 0, nbytes, x.ctypes.data)
        L.oidnSetFilterImage(f, b"color", bin_, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
        L.oidnSetFilterImage(f, b"output", bout, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
        L.oidnSetFilterBool.argtypes = [C.c_void_p, C.c_char_p, C.c_bool]
        L.oidnSetFilterInt.argtypes = [C.c_void_p, C.c_char_p, C.c_int]
        L.oidnSetFilterBool(f, b"hdr", False)
        L.oidnSetFilterInt(f, b"quality", self.quality)
        L.oidnCommitFilter.argtypes = [C.c_void_p]
        L.oidnCommitFilter(f)
        self._check()
        L.oidnExecuteFilter.argtypes = [C.c_void_p]
        L.oidnExecuteFilter(f)
        self._check()
        L.oidnReadBuffer(bout, 0, nbytes, out.ctypes.data)
        self._check()
        L.oidnReleaseFilter.argtypes = [C.c_void_p]
        L.oidnReleaseFilter(f)
        L.oidnReleaseBuffer(bin_)
        L.oidnReleaseBuffer(bout)
        return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8) if is8 else out


if __name__ == "__main__":
    # self-test: a smooth gradient plus gaussian noise, compare error before / after on each device
    import time
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:240, 0:320]
    clean = np.stack([xx / 320, yy / 240, 0.5 + 0 * xx], -1).astype(np.float32)
    clean[80:160, 100:220] = 0.9
    noisy = np.clip(clean + rng.normal(0, 0.15, clean.shape), 0, 1).astype(np.float32)
    print("noisy  rmse", float(np.sqrt(((noisy - clean) ** 2).mean())))
    for dev in ("cpu", "hip"):
        try:
            d = Denoiser(dev)
            d(noisy)  # warm up
            t = time.time()
            out = d(noisy)
            ms = (time.time() - t) * 1e3
            print(f"{dev}: rmse {float(np.sqrt(((out - clean) ** 2).mean())):.4f}  {ms:.1f} ms")
        except Exception as e:  # noqa: BLE001
            print(dev, "FAILED:", e)
