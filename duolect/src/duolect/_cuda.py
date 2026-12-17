"""Make CUDA libraries from the nvidia-cublas-cu12 / nvidia-cudnn-cu12 pip wheels visible to CTranslate2.

Best effort: does nothing if the wheels are not installed (system CUDA is then used, if any).
"""
import ctypes
import glob
import os
import site
import sys

_done = False


def _nvidia_dirs():
    roots = list(site.getsitepackages()) if hasattr(site, "getsitepackages") else []
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    roots += [p for p in sys.path if p.endswith("site-packages")]
    seen = set()
    for r in roots:
        for lib in ("cublas", "cudnn"):
            for sub in ("bin", "lib"):
                d = os.path.join(r, "nvidia", lib, sub)
                if os.path.isdir(d) and d not in seen:
                    seen.add(d)
                    yield d


def setup():
    global _done
    if _done:
        return
    _done = True
    for d in _nvidia_dirs():
        if sys.platform == "win32":
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
        else:  # Linux: preload so CTranslate2 finds them without LD_LIBRARY_PATH
            for so in sorted(glob.glob(os.path.join(d, "lib*.so*"))):
                try:
                    ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def cuda_available():
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False
