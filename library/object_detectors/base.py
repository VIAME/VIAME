# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""
Utility functions and base classes for VIAME PyTorch plugins.

This module provides:
- Device resolution utilities
- Base classes for detectors and trainers
- Detection format conversion utilities (kwimage <-> kwiver)
- Configuration management helpers
- Image processing utilities
- File utilities
"""

import contextlib
import functools
import os
import shutil
import sys
import warnings

# Suppress common third-party warnings
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")
warnings.filterwarnings("ignore", module="scriptconfig.smartcast")
warnings.filterwarnings(
    "ignore", message="Importing from timm.models.layers is deprecated"
)
warnings.filterwarnings("ignore", message="Distutils was imported before Setuptools")
warnings.filterwarnings("ignore", message="Setuptools is replacing distutils")
warnings.filterwarnings("ignore", message="TripleDES has been moved")

import numpy as np

# Re-exported so existing plugin imports keep working. It is defined in
# viame.utilities, which sits below this library, so plugins that do not depend
# on object_detectors can share it.
from viame.utilities.utils import vital_config_update  # noqa: F401

# Lazy imports to avoid circular dependencies
# kwiver imports are done inside functions


# =============================================================================
# Image Processing Utilities
# =============================================================================


def pad_img_to_fit_bbox(img, x1, y1, x2, y2):
    """
    Pad an image with zeros so that a bounding box fits within it.

    Args:
        img: Input image (numpy array with shape [H, W, C])
        x1: Left coordinate of bounding box
        y1: Top coordinate of bounding box
        x2: Right coordinate of bounding box
        y2: Bottom coordinate of bounding box

    Returns:
        tuple: (padded_img, new_x1, new_x2, new_y1, new_y2)
    """
    from viame import image_kernels

    img = image_kernels.make_border(
        np.ascontiguousarray(img),
        -min(0, y1),
        max(y2 - img.shape[0], 0),
        -min(0, x1),
        max(x2 - img.shape[1], 0),
    )

    y2 += -min(0, y1)
    y1 += -min(0, y1)
    x2 += -min(0, x1)
    x1 += -min(0, x1)

    return img, x1, x2, y1, y2


def safe_crop(img, x1, y1, x2, y2):
    """
    Safely crop an image, padding if the bounding box extends outside the image.

    Args:
        img: Input image (numpy array with shape [H, W, C])
        x1: Left coordinate of crop region
        y1: Top coordinate of crop region
        x2: Right coordinate of crop region
        y2: Bottom coordinate of crop region

    Returns:
        numpy.ndarray: Cropped image region
    """
    if x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0]:
        img, x1, x2, y1, y2 = pad_img_to_fit_bbox(img, x1, y1, x2, y2)
    return img[y1:y2, x1:x2, :]


def image_to_rgb_numpy(image_container):
    """
    Convert a KWIVER image container to RGB numpy array.

    Args:
        image_container: viame.types.ImageContainer

    Returns:
        numpy array in RGB format, uint8
    """
    img_np = image_container.image().asarray().astype("uint8")

    # Handle grayscale
    if len(img_np.shape) == 2:
        img_np = np.stack((img_np,) * 3, axis=-1)
    elif img_np.shape[2] == 1:
        img_np = np.stack((img_np[:, :, 0],) * 3, axis=-1)
    elif img_np.shape[2] == 4:
        img_np = img_np[:, :, :3]

    # Convert BGR to RGB
    if img_np.shape[2] == 3:
        img_np = img_np[:, :, ::-1].copy()

    return img_np


def get_autocast_context(device):
    """
    Get the appropriate autocast context for the given device.

    For CUDA devices, returns a torch.autocast context with float16 or
    bfloat16 depending on GPU capability.  Ampere+ (compute cap 8.0+)
    uses bfloat16; older GPUs (Turing, etc.) use float16.
    For other devices (CPU, etc.), returns a null context.

    Args:
        device: torch device or device string (e.g., 'cuda', 'cpu', torch.device('cuda:0'))

    Returns:
        Context manager for use with `with` statement

    Example:
        >>> with get_autocast_context(model.device):
        ...     output = model(input)
    """
    import torch

    # Handle both string and torch.device inputs
    if hasattr(device, "type"):
        device_type = device.type
    else:
        device_type = str(device).split(":")[0]

    if device_type == "cuda":
        # Use bfloat16 on Ampere+ GPUs, float16 on older GPUs (Turing etc.)
        try:
            cap = torch.cuda.get_device_capability(0)
            dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
        except Exception:
            dtype = torch.float16
        return torch.autocast(device_type, dtype=dtype)
    else:
        return contextlib.nullcontext()


# =============================================================================
# Mask Utilities
# =============================================================================


def mask_to_polygon(mask, simplification=0.01):
    """
    Convert a binary mask to a flattened polygon list.

    Args:
        mask: Binary mask as numpy array
        simplification: Douglas-Peucker simplification epsilon (relative to perimeter)

    Returns:
        List of floats [x1, y1, x2, y2, ...] or None if conversion fails.
        Use with DetectedObject.set_flattened_polygon().
    """
    from viame import image_kernels

    # `find_contours` traces outer borders only, which is `RETR_EXTERNAL`.
    contours = image_kernels.find_contours(
        np.ascontiguousarray(mask.astype(np.uint8))
    )

    if len(contours) == 0:
        return None

    contour = max(contours, key=image_kernels.contour_area)

    if simplification > 0:
        perimeter = image_kernels.arc_length(contour, True)
        epsilon = simplification * perimeter
        contour = image_kernels.approx_poly(contour, epsilon)

    if len(contour) < 3:
        return None

    points = np.asarray(contour)
    if points.ndim == 1:
        return None

    # Return flattened list [x1, y1, x2, y2, ...]
    flat = []
    for point in points:
        flat.append(float(point[0]))
        flat.append(float(point[1]))

    return flat


def box_from_mask(mask):
    """
    Get bounding box from mask.

    Args:
        mask: Binary mask as numpy array

    Returns:
        viame.types.BoundingBoxD or None if mask is empty
    """
    from viame.types import BoundingBoxD

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not np.any(rows) or not np.any(cols):
        return None

    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]

    return BoundingBoxD(float(x1), float(y1), float(x2), float(y2))


# =============================================================================
# File Utilities
# =============================================================================


def recurse_copy(src, dst, max_depth=10, ignore=".json"):
    """
    Recursively copy files from source to destination.

    Args:
        src: Source path (file or directory)
        dst: Destination directory
        max_depth: Maximum recursion depth (default 10)
        ignore: File extension to ignore (default ".json")

    Returns:
        str: The source path
    """
    if max_depth < 0:
        return src
    if os.path.isdir(src):
        for entry in os.listdir(src):
            recurse_copy(os.path.join(src, entry), dst, max_depth - 1, ignore)
    elif not src.endswith(ignore):
        shutil.copy2(src, dst)


# =============================================================================
# Device Utilities
# =============================================================================


def init_cudnn(device=None):
    """
    Initialize cuDNN by running a dummy convolution operation.

    This forces cuDNN to load all its sublibraries early, preventing
    CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED errors when running in
    multi-threaded/multi-process pipelines with other CUDA code (e.g., darknet).

    Should be called early, ideally at module import time or before any other
    CUDA operations in the pipeline.

    Args:
        device: Optional torch device. If None, uses 'cuda:0' if available.

    Returns:
        bool: True if initialization succeeded, False otherwise.
    """
    import torch

    if not torch.cuda.is_available():
        return False

    try:
        if device is None:
            device = torch.device("cuda:0")
        elif isinstance(device, str):
            device = torch.device(device)

        with torch.no_grad():
            dummy_conv = torch.nn.Conv2d(3, 3, 3, padding=1).to(device)
            dummy_input = torch.randn(1, 3, 8, 8, device=device)
            _ = dummy_conv(dummy_input)
            del dummy_conv, dummy_input
            torch.cuda.synchronize()
        return True
    except Exception:
        return False


def resolve_device(device_spec):
    """
    Resolve a device specification to an actual device.

    Handles 'auto' to automatically select CUDA if available, otherwise CPU.

    Args:
        device_spec: Device specification string. Can be:
            - 'auto': Automatically select CUDA if available, else CPU
            - 'cpu': Use CPU
            - 'cuda': Use default CUDA device
            - 'cuda:N': Use specific CUDA device N
            - int: Use CUDA device with that index
            - torch.device: Return as-is

    Returns:
        torch.device or str: Resolved device specification
    """
    import torch

    if device_spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")

    if isinstance(device_spec, int):
        if torch.cuda.is_available():
            return torch.device(f"cuda:{device_spec}")
        return torch.device("cpu")

    if isinstance(device_spec, str):
        if device_spec in ("cpu", "cuda"):
            return torch.device(device_spec)
        if device_spec.startswith("cuda:"):
            return torch.device(device_spec)
        # Try to parse as integer
        try:
            idx = int(device_spec)
            if torch.cuda.is_available():
                return torch.device(f"cuda:{idx}")
            return torch.device("cpu")
        except ValueError:
            pass

    # Return as-is if already a torch.device or unrecognized
    return device_spec


def resolve_device_str(device_spec):
    """
    Resolve a device specification to a string.

    Similar to resolve_device but returns a string instead of torch.device.
    Useful for libraries that expect string device specs.

    Args:
        device_spec: Device specification (see resolve_device)

    Returns:
        str: Device string like 'cpu', 'cuda', or 'cuda:0'
    """
    import torch

    if device_spec == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    if isinstance(device_spec, int):
        if torch.cuda.is_available():
            return f"cuda:{device_spec}"
        return "cpu"

    if isinstance(device_spec, torch.device):
        return str(device_spec)

    if isinstance(device_spec, str):
        if device_spec in ("cpu", "cuda"):
            return device_spec
        if device_spec.startswith("cuda:"):
            return device_spec
        try:
            idx = int(device_spec)
            if torch.cuda.is_available():
                return f"cuda:{idx}"
            return "cpu"
        except ValueError:
            pass

    return str(device_spec)


def get_cuda_device_count():
    """Get the number of available CUDA devices."""
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def is_cuda_available():
    """Check if CUDA is available."""
    import torch

    return torch.cuda.is_available()


def ddp_available():
    """Whether this PyTorch build can run distributed (DDP) training on GPUs.

    Multi-GPU goes through PyTorch-Lightning's DDP strategy, which is built on
    ``torch.distributed``. Callers use this to fall back to a single-process
    run instead of launching ranks that cannot talk.

    ``dist.is_available()`` alone is not enough, and the Windows build is why.
    It used to be compiled ``USE_DISTRIBUTED=0``, where ``torch.distributed``
    is a stub that answers ``is_available()`` and raises on every collective.
    It is now built with libuv, so distributed is real -- but the only backend
    is gloo, and Lightning chooses the backend from the device type rather
    than from what exists, so a CUDA run asks for NCCL and each rank dies with
    "Distributed package doesn't have NCCL built in". Available but unusable
    is the same answer as unavailable, and a worse failure: it happens after
    the dataset is chipped and the ranks are spawned.

    So a CUDA run needs NCCL specifically. Gloo can carry GPU collectives, but
    it stages them through host memory and nothing here asks Lightning for it;
    wiring that up is a separate change, and on two consumer cards it is not
    obviously faster than the single-GPU path it would replace.
    """
    try:
        import torch
        import torch.distributed as dist
    except Exception:
        return False

    try:
        if not dist.is_available():
            return False
    except Exception:
        return False

    try:
        if not torch.cuda.is_available():
            # CPU DDP is gloo's own ground, and it is always present.
            return True
        return bool(dist.is_nccl_available())
    except Exception:
        return False


def _is_usable_interpreter(path):
    r"""Reject the Microsoft Store app-execution aliases.

    ``%LOCALAPPDATA%\Microsoft\WindowsApps`` holds zero-length reparse points
    named python.exe / python3.exe that are on PATH by default on Windows.
    ``shutil.which`` happily returns one, but executing it opens the Store
    instead of running Python, so a subprocess launched through it never starts.
    """
    if not path:
        return False
    if sys.platform == "win32":
        norm = os.path.normcase(os.path.abspath(path))
        if os.path.join("microsoft", "windowsapps") in norm:
            return False
        try:
            if os.path.getsize(path) == 0:
                return False
        except OSError:
            return False
    return True


def ensure_spawn_executable():
    """Point multiprocessing's spawn at a real interpreter. Returns whether
    worker subprocesses can be started at all.

    Windows has no fork, so every DataLoader worker is a spawn: Python
    re-executes ``sys.executable`` and replays a pickled copy of the work. Under
    the embedded VIAME interpreter that is ``viame.exe``, which does not take
    Python's command line, so the worker never starts and both trainers used to
    hard-force ``num_workers=0``. Redirecting spawn at the interpreter the
    install ships fixes the re-exec.

    Safe to call repeatedly, and a no-op where ``sys.executable`` is already a
    Python binary (a plain subprocess, or any Linux run).
    """
    import multiprocessing

    if os.path.basename(sys.executable or "").lower().startswith("python"):
        return True

    python = find_python_interpreter()
    if not python:
        return False

    try:
        multiprocessing.set_executable(python)
    except Exception:
        return False

    return True


# Opt-in for DataLoader workers on Windows. See spawn_safe_worker_count.
WINDOWS_WORKERS_ENV = "VIAME_WINDOWS_DATALOADER_WORKERS"


def spawn_safe_worker_count(requested, num_channels=3, reason_prefix=""):
    """Worker count that will actually start, given this platform and data.

    Off Windows the request stands.

    On Windows it is 0 unless explicitly opted into, because worker processes
    there do not merely fail to start -- they hang. Every Windows worker is a
    spawn, which re-executes the interpreter and replays a pickled copy of the
    work. ensure_spawn_executable() fixes the re-exec under viame.exe, and
    workers then do start, but training deadlocks inside
    PyTorch-Lightning's sanity check with the parent blocked in
    multiprocessing.reduction.dump -- writing a worker's payload to a pipe
    nobody drains -- while the GPU sits idle. At small scale, where it does
    complete, spawn startup costs more than the loading it saves (measured:
    115 s with four workers against 93 s with none, over 361 images).

    Set VIAME_WINDOWS_DATALOADER_WORKERS=1 to try anyway.

    Multi-channel runs stay at 0 even then. rfdetr builds its multi-channel
    augmentation around ChannelSubset, a class defined inside
    ``rfdetr.datasets.transforms._channel_subset_cls``, so it is a local class
    that pickle cannot reference by name. It reaches the workers embedded in
    the dataset's albumentations Compose, so a >3-channel spawn dies with

        PicklingError: Can't pickle local object
          <class '..._channel_subset_cls.<locals>.ChannelSubset'>
    """
    requested = max(0, int(requested))

    if requested == 0 or sys.platform != "win32":
        return requested

    if os.environ.get(WINDOWS_WORKERS_ENV, "").strip() not in ("1", "true",
                                                               "True"):
        print(f"{reason_prefix}num_workers forced to 0: Windows DataLoader "
              "workers deadlock under the embedded interpreter. Set "
              f"{WINDOWS_WORKERS_ENV}=1 to override.", flush=True)
        return 0

    if int(num_channels) > 3:
        print(f"{reason_prefix}num_workers forced to 0: Windows spawn has to "
              f"pickle the dataset, and rfdetr's {int(num_channels)}-channel "
              "augmentation carries a locally-defined ChannelSubset transform "
              "that pickle cannot name.", flush=True)
        return 0

    if not ensure_spawn_executable():
        print(f"{reason_prefix}num_workers forced to 0: no standalone Python "
              "interpreter was found for Windows spawn to re-execute.",
              flush=True)
        return 0

    print(f"{reason_prefix}num_workers = {requested} on Windows via "
          f"{WINDOWS_WORKERS_ENV}; this is known to hang.", flush=True)
    return requested


def find_python_interpreter():
    """Path to a standalone interpreter matching the one running this code.

    Trainers that cannot launch a subprocess from the embedded VIAME
    interpreter (DDP, mmdet) re-invoke Python as a plain child process, which
    needs a real executable. ``sys.executable`` is ``viame.exe`` under the
    embedded interpreter and ``kwiver.exe`` under a pipeline, so it is only
    usable when it actually names a python binary.

    The install's own interpreter is checked before PATH: VIAME ships one
    beside its libraries (``bin/python.exe`` on Windows, ``bin/python3.X`` on
    Linux), and only that one resolves VIAME's version-specific extension
    modules. A bare "python" from PATH can be an unrelated interpreter -- a
    base conda env, or a Store alias that is not an interpreter at all.

    Returns None when nothing usable is found.
    """
    py_ver = "python{}.{}".format(*sys.version_info[:2])
    candidates = []

    # The interpreter shipped with this install, found from where this process
    # loaded its standard library rather than from PATH.
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix):
        if not prefix:
            continue
        for rel in (("python.exe",), ("bin", "python.exe"),
                    ("bin", py_ver), ("bin", "python3"), ("bin", "python")):
            candidates.append(os.path.join(prefix, *rel))

    if os.path.basename(sys.executable or "").lower().startswith("python"):
        candidates.append(sys.executable)

    for name in (py_ver, "python3", "python"):
        candidates.append(shutil.which(name))

    for candidate in candidates:
        if not candidate or not os.path.isfile(candidate):
            continue
        if _is_usable_interpreter(candidate):
            return candidate

    return None


# =============================================================================
# Configuration Utilities
# =============================================================================


def parse_bool(value):
    """
    Parse a value as boolean.

    Handles strings like 'true', 'false', '1', '0', 'yes', 'no'.

    Args:
        value: Value to parse (str, bool, int)

    Returns:
        bool: Parsed boolean value
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes", "on")
    return bool(value)


def parse_resolution(value):
    """
    Parse a network input resolution, square or non-square.

    Accepts a square side length ("1280", 1280) or an explicit height x width
    ("960x1728", also accepting "960,1728" or a (960, 1728) sequence). The
    non-square form lets an aspect-preserving input be fed to the network
    instead of squashing wide imagery into a square.

    Args:
        value: Resolution as an int, an "HxW" / "H,W" string, or a 2-sequence.

    Returns:
        int: The side length, for a square resolution (including 0 = "use the
            model default"), so square configs and checkpoints round-trip
            byte-identically.
        tuple: ``(height, width)`` for a non-square resolution.

    Raises:
        ValueError: If the value cannot be parsed, or any component is negative.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(
                f"resolution sequence must have 2 entries (height, width), got {value!r}")
        height, width = int(value[0]), int(value[1])
    elif isinstance(value, str):
        text = value.strip().lower().replace(',', 'x')
        if 'x' in text:
            parts = [p for p in text.split('x') if p != '']
            if len(parts) != 2:
                raise ValueError(
                    f"resolution {value!r} must be 'HEIGHTxWIDTH' (e.g. '960x1728') "
                    f"or a single number")
            height, width = int(parts[0]), int(parts[1])
        else:
            height = width = int(text or 0)
    else:
        height = width = int(value)

    if height < 0 or width < 0:
        raise ValueError(f"resolution must be non-negative, got {value!r}")

    return height if height == width else (height, width)


def format_resolution(value):
    """
    Serialize a resolution back to the string form understood by parse_resolution.

    Args:
        value: An int side length or a ``(height, width)`` pair.

    Returns:
        str: "1280" for square, "960x1728" for non-square.
    """
    if isinstance(value, (list, tuple)):
        height, width = int(value[0]), int(value[1])
        if height != width:
            return f"{height}x{width}"
        return str(height)
    return str(int(value))


def resolution_is_set(value):
    """
    Whether a parsed resolution requests an explicit size (rather than 0 = model default).

    Args:
        value: Output of :func:`parse_resolution`.

    Returns:
        bool: True when a concrete resolution was requested.
    """
    if isinstance(value, (list, tuple)):
        return min(int(value[0]), int(value[1])) > 0
    return int(value) > 0


# =============================================================================
# Error Reporting (DIVE integration)
# =============================================================================


def emit_dive_error(message):
    """Print a single-line ``ERROR:`` message.

    DIVE surfaces log lines beginning with ``ERROR:`` to the user when a
    pipeline job exits non-zero. Newlines are collapsed so the message stays a
    single greppable line.
    """
    flat = " ".join(str(message).split())
    # Use sys.stderr.write (not print(file=sys.stderr)) so the line is reliably
    # captured when running under KWIVER's embedded Python interpreter.
    try:
        sys.stderr.write("ERROR: " + flat + "\n")
        sys.stderr.flush()
    except Exception:
        print("ERROR: " + flat, flush=True)


def is_cuda_oom(exc):
    """Return True if ``exc`` is (or reads as) a CUDA out-of-memory error."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return "out of memory" in str(exc).lower()


def report_cuda_errors(context):
    """Decorator that reports failures of the wrapped method to DIVE.

    On any exception it prints a DIVE ``ERROR:`` line -- with a clear,
    actionable message when the cause is a CUDA out-of-memory error -- and then
    re-raises so the job still fails. ``context`` is a short human label such as
    ``"SAM3 track refinement"``. The exception is tagged after reporting so a
    wrapped method that calls another wrapped method does not emit twice.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                if not getattr(exc, "_dive_reported", False):
                    if is_cuda_oom(exc):
                        emit_dive_error(
                            context + " ran out of GPU memory. Free GPU memory "
                            "(e.g. close an interactive session or other GPU "
                            "jobs) and retry, or use a smaller model or "
                            "lower-resolution input."
                        )
                    else:
                        emit_dive_error(context + " failed: " + str(exc))
                    try:
                        exc._dive_reported = True
                    except Exception:
                        pass
                raise

        return wrapper

    return decorator


# =============================================================================
# Compatibility Shims
# =============================================================================


def rfdetr_default_pretrain_file(model_cls):
    """The bare filename rfdetr fetches for ``model_cls`` when no seed is given
    (for example rf-detr-large-2026.pth), or None when the variant has none.

    Variants either pin ``_model_config_class`` or, like RFDETRLarge, build
    their config in ``get_model_config``; the config class carrying the
    default is then the one named after the variant in ``rfdetr.config``.
    """
    candidates = [getattr(model_cls, '_model_config_class', None)]
    try:
        import viame.rfdetr.config as rfdetr_config
        candidates.append(getattr(rfdetr_config, model_cls.__name__ + 'Config', None))
    except ImportError:
        pass
    for config_cls in candidates:
        field = getattr(config_cls, 'model_fields', {}).get('pretrain_weights')
        default = getattr(field, 'default', None)
        if isinstance(default, str) and default:
            return default
    return None


def find_rfdetr_seed_weights(model_cls, search_dirs=()):
    """Locate an installed copy of ``model_cls``'s default pretrained weights.

    The RF-DETR add-on ships the COCO seed weights in the install's
    configs/pipelines/models folder so that training does not download them
    at run time. Returns the path of the file found in ``search_dirs`` or in
    that folder (through VIAME_INSTALL), or None, in which case rfdetr fetches
    the weights itself.
    """
    filename = rfdetr_default_pretrain_file(model_cls)
    if not filename:
        return None
    directories = [directory for directory in search_dirs if directory]
    install = os.environ.get('VIAME_INSTALL', '')
    if install:
        directories.append(os.path.join(install, 'configs', 'pipelines', 'models'))
    for directory in directories:
        candidate = os.path.join(directory, filename)
        if os.path.isfile(candidate):
            return candidate
    return None


def download_rfdetr_seed(url, seed_path, cache_dir=None, tag='RFDETRTrainer'):
    """Fetch ``url`` for a missing ``seed_path``. The file lands beside where
    the config expected it when that folder is writable, otherwise in
    ``cache_dir`` (by default rfdetr's own cache, RF_HOME or
    ~/.roboflow/models). Returns the path."""
    import shutil
    import tempfile
    import urllib.request
    target_dir = os.path.dirname(os.path.abspath(seed_path))
    if not os.access(target_dir, os.W_OK):
        target_dir = cache_dir or os.environ.get('RF_HOME') or os.path.join(
            os.path.expanduser('~'), '.roboflow', 'models')
        os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, os.path.basename(seed_path))
    if os.path.exists(target):
        return target
    print(f"[{tag}] Downloading seed weights from {url} to {target}", flush=True)
    handle, partial = tempfile.mkstemp(prefix=os.path.basename(seed_path) + '.', dir=target_dir)
    os.close(handle)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(partial, 'wb') as out:
            shutil.copyfileobj(response, out, 1 << 22)
        os.replace(partial, target)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return target


def resolve_rfdetr_seed(seed_model, seed_model_url_fallback, model_cls, search_dirs=()):
    """The weights an RF-DETR run starts from: ``seed_model`` when it exists,
    else an installed copy of the variant's default weights (see
    ``find_rfdetr_seed_weights``), else '' so that rfdetr downloads them.

    A ``seed_model`` that is set but missing is an error unless
    ``seed_model_url_fallback`` allows a fallback: a URL fetches the file from
    there, and true falls through to the default weights. That is how the
    training configs point at the RF-DETR add-on's copy of the COCO weights
    while still working on an install that does not have the add-on.
    """
    seed = str(seed_model or '').strip()
    fallback = str(seed_model_url_fallback or '').strip()
    if seed and not os.path.exists(seed):
        if fallback.lower().startswith(('http://', 'https://')):
            return download_rfdetr_seed(fallback, seed)
        if not parse_bool(fallback):
            raise ValueError(
                f"seed_model does not exist: {seed}. Install the pack that provides it, "
                "or set seed_model_url_fallback to true or to a URL to fetch it from.")
        print(f"[RFDETRTrainer] seed_model {seed} is not present; using the default "
              "COCO weights instead", flush=True)
        seed = ''
    if seed:
        return seed
    return find_rfdetr_seed_weights(model_cls, search_dirs) or ''


def ensure_rfdetr_compatibility():
    """
    Patch transformers for RF-DETR's non-windowed DINOv2 backbone.

    RF-DETR 1.13 imports transformers only for that backbone, which no model
    size VIAME offers uses, so this is a no-op when transformers is absent or
    fails to import. When it is present, the shims RF-DETR's use of it needs
    are applied: ``find_pruneable_heads_and_indices`` (removed in transformers
    5.0) and the backbone mixins.

    Safe to call multiple times; the patch is only applied once.
    """
    import torch
    try:
        import transformers
        import transformers.pytorch_utils as _pt_utils
    except Exception:
        return

    # RF-DETR (built for transformers 5.x) imports BackboneConfigMixin /
    # BackboneMixin from the top-level ``transformers`` namespace. Under
    # transformers 4.x these live in ``transformers.utils.backbone_utils``;
    # re-export them so ``import rfdetr`` succeeds. Idempotent.
    if not hasattr(transformers, "BackboneConfigMixin") or not hasattr(
        transformers, "BackboneMixin"
    ):
        try:
            from transformers.utils.backbone_utils import (
                BackboneConfigMixin,
                BackboneMixin,
            )

            transformers.BackboneConfigMixin = BackboneConfigMixin
            transformers.BackboneMixin = BackboneMixin
        except Exception:
            pass

    # transformers 5.x calls BackboneMixin._init_transformers_backbone(self)
    # and reads self.config; the 4.x version requires config as an argument,
    # while RF-DETR calls it with none. Wrap it to default to self.config.
    try:
        from transformers.utils.backbone_utils import BackboneMixin as _BBMixin

        _init_bb = _BBMixin._init_transformers_backbone
        if not getattr(_init_bb, "_viame_optional_config", False):

            def _init_transformers_backbone(self, config=None, _orig=_init_bb):
                if config is None:
                    config = self.config
                return _orig(self, config)

            _init_transformers_backbone._viame_optional_config = True
            _BBMixin._init_transformers_backbone = _init_transformers_backbone
    except Exception:
        pass

    if hasattr(_pt_utils, "find_pruneable_heads_and_indices"):
        return

    def _find_pruneable_heads_and_indices(
        heads, n_heads, head_size, already_pruned_heads
    ):
        mask = torch.ones(n_heads, head_size)
        heads = set(heads) - already_pruned_heads
        for head in heads:
            head -= sum(1 if h < head else 0 for h in already_pruned_heads)
            mask[head] = 0
        index = torch.arange(len(mask.view(-1)))[
            mask.view(-1).contiguous().eq(1)
        ].long()
        return heads, index

    _pt_utils.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices


def apply_rfdetr_stem_lr(lr_stem, lr_encoder, lr_component_decay,
                         lr_vit_layer_decay):
    """
    Give the patch-embed stem its own learning rate, off the ViT ladder.

    rfdetr assigns every backbone parameter an LR of

        lr_encoder * lr_vit_layer_decay ** (num_layers + 1 - layer_id)
                   * lr_component_decay ** 2

    and buckets the stem at ``layer_id = 0``, the bottom of the ladder. With
    ``out_feature_indexes = [3, 6, 9, 12]`` that is an exponent of 14, so at the
    0.8/0.7 defaults the stem trains at 0.0216x lr_encoder -- 3.2e-6 for a
    1.5e-4 encoder, and the slowest group in the network by a factor of ~31.

    That is the wrong end of the ladder for motion infusion, where the stem is
    the one component that has to learn something genuinely new (a channel that
    is not RGB) while the trunk above it is already converged. The two decay
    scalars are global, so flattening them to lift the stem also hands every ViT
    block a 2-25x increase -- enough to knock a fine-tuned checkpoint out of its
    optimum. There is no combination of the two that raises the stem alone:
    reaching 1e-4 at the 0.8 ladder needs lr_encoder = 4.6e-3, which puts the
    last block at 1.5e-3.

    So override the decay factor for the stem only, leaving every other group on
    whatever ladder the decays describe. Patches the module-level function
    rfdetr looks up from ``get_named_param_lr_pairs``.

    ``lr_stem <= 0`` disables the override. Safe to call multiple times; the
    patch unwraps any previous one rather than compounding.
    """
    lr_stem = float(lr_stem)
    if lr_stem <= 0:
        return

    import viame.rfdetr.models.backbone.backbone as _bb

    orig = getattr(_bb.get_dinov2_lr_decay_rate, '_viame_orig',
                   _bb.get_dinov2_lr_decay_rate)

    # get_named_param_lr_pairs multiplies our return value by these two, so
    # invert them here to land on lr_stem exactly.
    scale = float(lr_encoder) * float(lr_component_decay) ** 2
    if scale <= 0:
        return
    factor = lr_stem / scale

    def _stem_lr_decay_rate(name, lr_decay_rate=1.0, num_layers=12):
        # Only the patch-embed projection, not cls_token/mask_token or the
        # positional embeddings -- those share layer_id 0 but have nothing to do
        # with the input channels, so they stay on the ladder.
        if 'patch_embeddings' in name:
            return factor
        return orig(name, lr_decay_rate=lr_decay_rate, num_layers=num_layers)

    _stem_lr_decay_rate._viame_orig = orig
    _bb.get_dinov2_lr_decay_rate = _stem_lr_decay_rate

    # The stem sits at layer_id 0, so its ladder exponent is num_layers + 1,
    # and num_layers is out_feature_indexes[-1] + 1 = 13 for both the large box
    # and large seg variants. Informational only.
    ladder = float(lr_vit_layer_decay)
    print(f"[rf_detr] patch-embed stem LR pinned to {lr_stem:g}; the "
          f"{ladder:g}/{float(lr_component_decay):g} ladder would give "
          f"{scale * ladder ** 14:.3g}", flush=True)


def rfdetr_resume_lr_callback():
    """
    Return a callback that re-imposes the config's LR schedule after a resume.

    ``trainer.fit(ckpt_path=...)`` restores the optimizer and the scheduler,
    and both carry learning rates: ``optimizer.load_state_dict`` brings back
    ``param_groups[i]['lr']`` and ``['initial_lr']``, and the scheduler's own
    state dict brings back ``base_lrs`` and the step counter. So a plain resume
    silently ignores every ``learning_rate*`` and ``lr_scheduler`` value in the
    config and carries on down the schedule the previous run was following.

    That is right for restarting a job that died, and wrong for continuing a
    finished run at a chosen LR -- a cosine that has annealed to ~0 has no
    training left in it, so the resumed run does nothing. This restores the part
    worth keeping (weights, Adam moments, EMA) and discards the part that is
    stale (the LR and where it sat on the schedule).

    ``configure_optimizers`` is re-run to recover the intended rates rather than
    recomputing them here: it is what applies the layer-decay ladder, the
    component decay and the lr_stem override, and duplicating that arithmetic
    would drift from it. The optimizer it builds is discarded -- AdamW allocates
    its state lazily on the first step, so nothing is paid for it.
    """
    import pytorch_lightning as pl
    import torch

    class _ResumeLRCallback(pl.Callback):
        # on_train_start runs inside the fit loop, after
        # _checkpoint_connector.restore_training_state() has replayed the
        # optimizer and scheduler state, so this is the first hook that can
        # overwrite what the restore put back.
        def on_train_start(self, trainer, pl_module):
            if not getattr(trainer, "ckpt_path", None):
                return

            fresh = pl_module.configure_optimizers()
            fresh_sched = None
            if isinstance(fresh, dict):
                fresh_opt = fresh["optimizer"]
                fresh_sched = fresh.get("lr_scheduler")
                if isinstance(fresh_sched, dict):
                    fresh_sched = fresh_sched.get("scheduler")
            else:
                fresh_opt = fresh

            # Read the base rates, NOT param_groups[i]['lr']: constructing a
            # scheduler primes it with lr_lambda(0), and under warmup that is
            # 0, so the live lr is zero the moment configure_optimizers
            # returns. base_lrs (equivalently 'initial_lr') is the unscaled
            # value the schedule multiplies.
            if getattr(fresh_sched, "base_lrs", None):
                desired = [float(x) for x in fresh_sched.base_lrs]
            else:
                desired = [float(g.get("initial_lr", g["lr"]))
                           for g in fresh_opt.param_groups]

            for opt in trainer.optimizers:
                if len(opt.param_groups) != len(desired):
                    # Silently leaving the restored LRs in place is the one
                    # outcome worth avoiding: the run would look healthy for
                    # hours while ignoring every rate in the config.
                    raise RuntimeError(
                        "resume: optimizer has "
                        f"{len(opt.param_groups)} param groups but "
                        f"configure_optimizers built {len(desired)}; refusing "
                        "to guess which config LR belongs to which group.")
                for group, lr in zip(opt.param_groups, desired):
                    group["lr"] = lr
                    group["initial_lr"] = lr

            for config in trainer.lr_scheduler_configs:
                sched = config.scheduler
                if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self._restart_plateau(sched, fresh_sched, desired)
                    continue
                sched.base_lrs = list(desired)
                # Mimic a scheduler that has just been constructed: __init__
                # leaves last_epoch at 0 and _step_count at 1 after its own
                # priming step, so the first training step advances to 1 and
                # warmup starts from the bottom rather than from wherever the
                # previous run stopped.
                sched.last_epoch = 0
                sched._step_count = 1
                lambdas = getattr(sched, "lr_lambdas", None)
                # The lambdas span estimated_stepping_batches, i.e. all of
                # max_epochs from step 0, but only the remaining epochs will
                # run against the restarted counter -- unscaled, a continued
                # round stops mid-schedule (a cosine at half its anneal).
                # Compress the schedule into the steps that will actually run.
                max_ep = trainer.max_epochs or 0
                done_ep = trainer.current_epoch
                if lambdas is not None and max_ep > done_ep > 0:
                    total = int(trainer.estimated_stepping_batches)
                    scale = max_ep / (max_ep - done_ep)
                    lambdas = [
                        (lambda step, fn=fn: fn(min(int(step * scale), total)))
                        for fn in lambdas
                    ]
                    sched.lr_lambdas = lambdas
                if lambdas is not None:
                    start = [base * fn(0) for base, fn in zip(desired, lambdas)]
                    for opt in trainer.optimizers:
                        for group, lr in zip(opt.param_groups, start):
                            group["lr"] = lr
                    sched._last_lr = start

            self._restart_best_tracking(trainer)
            print(f"[rf_detr] resume: schedule restarted at the config LRs "
                  f"(max {max(desired):.3g}, min {min(desired):.3g}) from "
                  f"epoch {trainer.current_epoch}", flush=True)

        @staticmethod
        def _restart_plateau(sched, fresh_sched, desired):
            """Start a plateau schedule over at the config's settings.

            The checkpoint brings back the previous run's factor, patience
            and floor along with its count of evaluations without a gain, so
            a resumed run would otherwise drop its rate on the old run's
            terms, and possibly at once.
            """
            if isinstance(fresh_sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                for key in ("factor", "patience", "cooldown", "min_lrs", "eps"):
                    setattr(sched, key, getattr(fresh_sched, key))
                sched._init_is_better(mode=fresh_sched.mode,
                                      threshold=fresh_sched.threshold,
                                      threshold_mode=fresh_sched.threshold_mode)
            sched._reset()
            sched.last_epoch = 0
            sched._last_lr = list(desired)

        @staticmethod
        def _restart_best_tracking(trainer):
            """Clear the previous run's best-mAP high-water marks.

            They are persisted in the callback state and come back with the
            checkpoint, so without this the new phase has to beat the old one
            outright before it will save anything -- and rf-detr's end-of-run
            copy to checkpoint_best_total.pth would keep exporting the older
            model. skip_best_epochs is rebased for the same reason: it is
            compared against trainer.current_epoch, which keeps counting up
            across a resume, so as configured it would never fire again.
            """
            import torch

            for callback in trainer.callbacks:
                if not hasattr(callback, "_best_ema"):
                    continue
                callback._best_ema = 0.0
                callback.best_model_score = None
                callback.best_model_path = ""
                # ModelCheckpoint compares with torch.gt against this, and
                # seeds it from a tensor, so keep it one.
                callback.kth_value = torch.tensor(-float("inf"))
                callback.best_k_models = {}
                skip = getattr(callback, "_skip_best_epochs", 0)
                callback._skip_best_epochs = trainer.current_epoch + skip

    return _ResumeLRCallback()


def rfdetr_plateau_callback(warmup_epochs=0.0):
    """
    Return a callback that runs a ReduceLROnPlateau schedule's warmup, steps
    the schedule only after a validation, and reports each reduction.

    Lightning steps a plateau schedule at the end of every epoch, on the last
    value of its metric. With eval_interval above 1 that is a stale value on
    the epochs between validations -- and before the first validation there
    is none, which Lightning treats as an error. Setting the schedule's
    frequency to the validation interval lines the two up: both fire when
    (epoch + 1) is a multiple of it.

    rfdetr cannot put a warmup in front of a plateau schedule, so the ramp is
    applied here: the learning rates rise linearly from zero over the first
    warmup_epochs of training, counted from the start of this run so that a
    resume warms up again, as the other schedules do. It ends by the first
    validation at the latest, before the schedule can first reduce a rate.
    """
    import math
    import pytorch_lightning as pl

    def _top_lr(trainer):
        return max(group["lr"] for opt in trainer.optimizers
                   for group in opt.param_groups)

    class _PlateauCallback(pl.Callback):
        def __init__(self):
            self._lr = None
            self._targets = None
            self._warmup_batches = 0
            self._batches = 0

        # After the restore, so it also holds for a resumed run.
        def on_train_start(self, trainer, pl_module):
            every = max(1, int(trainer.check_val_every_n_epoch or 1))
            for config in trainer.lr_scheduler_configs:
                if config.reduce_on_plateau:
                    config.frequency = every
            per_epoch = trainer.num_training_batches
            if warmup_epochs > 0 and per_epoch and math.isfinite(per_epoch):
                epochs = min(float(warmup_epochs), float(every))
                self._warmup_batches = max(1, int(round(epochs * per_epoch)))
                self._targets = [[group["lr"] for group in opt.param_groups]
                                 for opt in trainer.optimizers]
            self._batches = 0
            self._lr = _top_lr(trainer)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if self._targets is None or self._batches >= self._warmup_batches:
                return
            scale = min(1.0, (self._batches + 1) / self._warmup_batches)
            for opt, targets in zip(trainer.optimizers, self._targets):
                for group, lr in zip(opt.param_groups, targets):
                    group["lr"] = lr * scale
            self._batches += 1

        # The schedule steps after on_train_epoch_end, so a reduction shows
        # at the start of the next epoch.
        def on_train_epoch_start(self, trainer, pl_module):
            lr = _top_lr(trainer)
            if self._lr is not None and lr < self._lr * 0.999 and trainer.is_global_zero:
                print(f"[rf_detr] validation metric stopped improving: learning "
                      f"rate reduced from {self._lr:.3g} to {lr:.3g} "
                      f"(epoch {trainer.current_epoch})", flush=True)
            self._lr = lr

    return _PlateauCallback()


def ensure_fork_start_method():
    """
    Force the ``fork`` multiprocessing start method on Linux.

    Python 3.14 changed the default Linux start method from ``fork`` to
    ``forkserver``, which pickles the worker process object. rfdetr builds its
    augmentation pipeline around ChannelSubset, a class defined inside
    ``rfdetr.datasets.transforms._channel_subset_cls``, so it is a local class
    that pickle cannot reference by name. It reaches the workers embedded in the
    dataset's albumentations Compose, so any DataLoader with num_workers > 0
    dies at worker launch under 3.14 with:

        _pickle.PicklingError: Can't pickle local object
          <class '..._channel_subset_cls.<locals>.ChannelSubset'>

    ``fork`` never pickles, which is why this worked on 3.13 and earlier. The
    DataLoader workers do not touch CUDA, so the thread-safety concerns behind
    the 3.14 default change do not apply here.

    No-op off Linux (macOS defaults to spawn, where forcing fork is unsafe;
    Windows has no fork and already runs num_workers=0) and a no-op on Python
    <= 3.13, where fork is already the default. Call before any DataLoader is
    constructed; under DDP that means before PTL re-execs each rank.
    """
    import multiprocessing

    if not sys.platform.startswith('linux'):
        return
    if 'fork' not in multiprocessing.get_all_start_methods():
        return
    if multiprocessing.get_start_method(allow_none=True) == 'fork':
        return
    try:
        multiprocessing.set_start_method('fork', force=True)
    except (RuntimeError, ValueError):
        pass


# =============================================================================
# Detection Conversion Utilities
# =============================================================================


def _kwimage_seg_to_relative_mask(seg, tlbr):
    """
    Bounding-box-relative mask array for a kwimage segmentation, or None.

    Segmentation wrappers never carry to_relative_mask, so unwrap first. A
    Polygon payload converts directly; a Mask is cropped to the box, which is
    lossless and cheaper than a polygon round trip.
    """
    # Try the object itself before unwrapping: Segmentation.data is the payload,
    # but Polygon.data is an internal dict carrying neither method.
    payloads = [seg]
    inner = getattr(seg, "data", None)
    if inner is not None and inner is not seg:
        payloads.append(inner)

    to_c_mask = None
    for payload in payloads:
        to_rel = getattr(payload, "to_relative_mask", None)
        if callable(to_rel):
            return to_rel().numpy().data
        candidate = getattr(payload, "to_c_mask", None)
        if to_c_mask is None and callable(candidate):
            to_c_mask = candidate

    if to_c_mask is None:
        return None

    mask = np.asarray(to_c_mask().data)
    height, width = mask.shape[:2]

    # Clamp to the image and keep the crop non-empty.
    x1 = min(max(int(np.floor(tlbr[0])), 0), max(width - 1, 0))
    y1 = min(max(int(np.floor(tlbr[1])), 0), max(height - 1, 0))
    x2 = min(max(int(np.ceil(tlbr[2])) + 1, x1 + 1), width)
    y2 = min(max(int(np.ceil(tlbr[3])) + 1, y1 + 1), height)
    return np.ascontiguousarray(mask[y1:y2, x1:x2])


def _add_kwimage_keypoints(detected_object, points, vis_thresh):
    """
    Attach a kwimage.Points to a kwiver DetectedObject as named keypoints.

    kwimage keeps xy/visible/class_idxs in Points.data and the name list in
    Points.meta['classes'], so no keypoint_names config is needed here.
    Slots below vis_thresh are skipped, matching supervision_to_kwiver_detections.
    """
    from viame.types import Point2d

    data = getattr(points, "data", None) or {}

    # data['xy'] is a kwimage.Coords wrapper; the .xy property is the raw array
    xy = data.get("xy")
    if xy is None:
        xy = getattr(points, "xy", None)
    xy = getattr(xy, "data", xy)
    if xy is None:
        return

    visible = data.get("visible")
    class_idxs = data.get("class_idxs")
    names = (getattr(points, "meta", None) or {}).get("classes")

    for k in range(len(xy)):
        if visible is not None and float(visible[k]) < vis_thresh:
            continue

        name = None
        if names is not None:
            idx = int(class_idxs[k]) if class_idxs is not None else k
            if 0 <= idx < len(names):
                name = names[idx]

        pt = Point2d()
        pt.value = [float(xy[k][0]), float(xy[k][1])]
        detected_object.add_keypoint(str(name) if name is not None else "kp{}".format(k), pt)


def make_track_state(ts, det):
    from kwiver.vital.types import ObjectTrackState
    return ObjectTrackState(ts.get_frame(), ts.get_time_usec(), det)


def make_track(tid, states):
    from kwiver.vital.types import Track
    trk = Track(id=tid)
    for state in states:
        trk.append(state)
    return trk


def kwimage_to_kwiver_detections(detections, keypoint_vis_thresh=0.5):
    """
    Convert kwimage.Detections to kwiver DetectedObjectSet.

    Handles bounding boxes, scores, class indices, optional segmentation masks
    and optional keypoints (detections.data['keypoints'], a kwimage.PointsList).

    Args:
        detections (kwimage.Detections): Detections from kwimage

    Returns:
        viame.types.DetectedObjectSet: Converted detection set
    """
    try:
        from viame.types import BoundingBoxD
    except ImportError:
        from viame.types import BoundingBox as BoundingBoxD

    from viame.types import DetectedObjectSet
    from viame.types import DetectedObject
    from viame.types import DetectedObjectType
    from viame.types.types import ImageContainer, Image

    segmentations = None
    if "segmentations" in detections.data:
        segmentations = detections.data["segmentations"]

    keypoints = None
    if "keypoints" in detections.data:
        keypoints = detections.data["keypoints"]

    try:
        boxes = detections.boxes.to_ltrb()
    except Exception:
        boxes = detections.boxes.to_tlbr()

    scores = detections.scores
    class_idxs = detections.class_idxs

    if not segmentations:
        segmentations = (None,) * len(boxes)

    if keypoints is None:
        keypoints = (None,) * len(boxes)

    detected_objects = DetectedObjectSet()

    for tlbr, score, cidx, seg, kps in zip(boxes.data, scores, class_idxs,
                                           segmentations, keypoints):
        class_name = detections.classes[cidx]

        bbox_int = np.round(tlbr).astype(np.int32)
        bounding_box = BoundingBoxD(bbox_int[0], bbox_int[1], bbox_int[2], bbox_int[3])

        detected_object_type = DetectedObjectType(class_name, score)
        detected_object = DetectedObject(bounding_box, score, detected_object_type)

        if seg is not None:
            mask = _kwimage_seg_to_relative_mask(seg, tlbr)
            if mask is not None:
                detected_object.mask = ImageContainer(Image(mask))

        if kps is not None:
            _add_kwimage_keypoints(detected_object, kps, keypoint_vis_thresh)

        detected_objects.add(detected_object)

    return detected_objects


def kwiver_to_kwimage_detections(detected_objects):
    """
    Convert kwiver DetectedObjectSet to kwimage.Detections.

    Args:
        detected_objects (viame.types.DetectedObjectSet): KWIVER detections

    Returns:
        kwimage.Detections: Converted detections
    """
    import kwimage
    import ubelt as ub

    boxes = []
    scores = []
    class_idxs = []
    classes = []

    if len(detected_objects) > 0:
        obj = ub.peek(detected_objects)
        classes = obj.type.all_class_names()

    for obj in detected_objects:
        box = obj.bounding_box
        tlbr = [box.min_x(), box.min_y(), box.max_x(), box.max_y()]
        score = obj.confidence
        cname = obj.type.get_most_likely_class()
        cidx = classes.index(cname)
        boxes.append(tlbr)
        scores.append(score)
        class_idxs.append(cidx)

    dets = kwimage.Detections(
        boxes=kwimage.Boxes(np.array(boxes), "ltrb"),
        scores=np.array(scores),
        class_idxs=np.array(class_idxs),
        classes=classes,
    )
    return dets


def parse_temporal_offsets(value):
    """Parse temporal offsets such as "-1,-2" (frames) or "-1s,-2s" (seconds).

    Returns a list of ints (frame offsets) and strings ending in "s" (second
    offsets, normalised, e.g. "-1.5s"). A list, as stored in checkpoints, is
    accepted as well as text.
    """
    if isinstance(value, (list, tuple)):
        tokens = [str(tok) for tok in value]
    else:
        text = str(value).strip().strip('[]()')
        if text.lower() in ('', 'none', 'false', '0'):
            return []
        tokens = text.replace(';', ',').split(',')
    offsets = []
    for tok in tokens:
        tok = tok.strip().strip('\'"').lower()
        if not tok:
            continue
        if tok.endswith('s'):
            seconds = float(tok[:-1])
            offsets.append(None if seconds == 0 else f"{seconds:g}s")
        else:
            offsets.append(int(tok) or None)
    if None in offsets or len(set(offsets)) != len(offsets):
        raise ValueError(
            f"temporal_offsets = {value!r}: offsets must be distinct and non-zero "
            "(the reference frame is always included)")
    return offsets


def temporal_offsets_to_frames(offsets, frame_rate):
    """Frame offsets for parse_temporal_offsets output at frame_rate frames/s.

    A second offset rounds to the nearest frame but never to 0, so it always
    reaches at least one frame away. Distinct second offsets can coincide at
    low frame rates.
    """
    frames = []
    for off in offsets:
        if isinstance(off, str):
            seconds = float(off[:-1])
            frame = int(round(seconds * float(frame_rate)))
            frames.append(frame if frame != 0 else (1 if seconds > 0 else -1))
        else:
            frames.append(int(off))
    return frames


def keypoints_to_detections(prediction):
    """
    Turn a supervision.KeyPoints prediction into supervision.Detections.

    RF-DETR pose models without a mask head return KeyPoints; their boxes ride
    in ``data['xyxy']``. The result carries the keypoints as an (N, K, 3)
    [x, y, confidence] array in ``data['keypoints']``, the form
    supervision_to_kwiver_detections reads. Anything else passes through.
    """
    import numpy as np
    import supervision as sv

    if not isinstance(prediction, getattr(sv, 'KeyPoints', ())):
        return prediction

    count = len(prediction.xy)
    boxes = prediction.data.get('xyxy')
    if boxes is None:
        raise RuntimeError("RF-DETR returned keypoints without boxes")
    confidence = prediction.keypoint_confidence
    if confidence is None:
        confidence = np.ones(prediction.xy.shape[:2], dtype=np.float32)
    keypoints = np.concatenate(
        [prediction.xy, confidence[..., None]], axis=-1).astype(np.float32)
    return sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32).reshape(count, 4),
        confidence=np.asarray(prediction.detection_confidence, dtype=np.float32),
        class_id=np.asarray(prediction.class_id, dtype=int),
        data={'keypoints': keypoints})


def supervision_to_kwiver_detections(detections, class_names,
                                     keypoint_names=None,
                                     keypoint_vis_thresh=0.5):
    """
    Convert supervision.Detections to kwiver DetectedObjectSet.

    Instance masks, when the model is a segmentation variant and supervision
    populates detections.mask, are attached to each detection cropped to its
    bounding box, which is the convention kwiver expects.

    Keypoints, when the model carries a keypoint head and the predictor stashes
    an (N, K, 3) [x, y, visibility] array in detections.data['keypoints'], are
    attached as named kwiver keypoints (keypoint_names, index-aligned) for every
    slot whose visibility clears keypoint_vis_thresh; viame_csv writers emit
    them as (kp) entries.

    Args:
        detections: supervision.Detections object with xyxy, confidence, class_id
            and, for segmentation models, an (N, H, W) boolean mask array
        class_names: List of class names indexed by class_id

    Returns:
        viame.types.DetectedObjectSet: Converted detection set
    """
    import numpy as np

    try:
        from viame.types import BoundingBoxD
    except ImportError:
        from viame.types import BoundingBox as BoundingBoxD

    from viame.types import DetectedObjectSet
    from viame.types import DetectedObject
    from viame.types import DetectedObjectType
    from viame.types import Image
    from viame.types import ImageContainer

    output = DetectedObjectSet()

    masks = getattr(detections, 'mask', None)

    kps_all = None
    if keypoint_names:
        data = getattr(detections, 'data', None)
        if data is not None:
            try:
                kps_all = data.get('keypoints')
            except AttributeError:
                kps_all = None
        if kps_all is not None:
            from viame.types import Point2d

    for i in range(len(detections.xyxy)):
        box = detections.xyxy[i]
        score = detections.confidence[i]
        class_id = detections.class_id[i]

        if class_id < len(class_names):
            class_name = class_names[class_id]
        else:
            class_name = str(class_id)

        bbox = BoundingBoxD(float(box[0]), float(box[1]), float(box[2]), float(box[3]))

        detected_object_type = DetectedObjectType(class_name, float(score))
        detected_object = DetectedObject(bbox, float(score), detected_object_type)

        if kps_all is not None and i < len(kps_all):
            for k, kp_name in enumerate(keypoint_names):
                if k >= len(kps_all[i]):
                    break
                x, y, v = (float(kps_all[i][k][0]), float(kps_all[i][k][1]),
                           float(kps_all[i][k][2]))
                if v >= keypoint_vis_thresh:
                    pt = Point2d()
                    pt.value = [x, y]
                    detected_object.add_keypoint(kp_name, pt)

        if masks is not None and i < len(masks):
            mask = np.asarray(masks[i])

            # Clamp the box to the mask so the crop is in-bounds, and keep it
            # non-empty: a degenerate crop would leave the detection maskless.
            height, width = mask.shape[:2]
            x1 = min(max(int(np.floor(box[0])), 0), max(width - 1, 0))
            y1 = min(max(int(np.floor(box[1])), 0), max(height - 1, 0))
            x2 = min(max(int(np.ceil(box[2])) + 1, x1 + 1), width)
            y2 = min(max(int(np.ceil(box[3])) + 1, y1 + 1), height)

            mask_crop = np.ascontiguousarray(
                mask[y1:y2, x1:x2].astype(np.uint8))

            if mask_crop.size:
                detected_object.mask = ImageContainer(Image(mask_crop))

        output.add(detected_object)

    return output


def vital_to_kwimage_box(vital_bbox):
    """
    Convert a vital BoundingBox to a kwimage Box.

    Args:
        vital_bbox (viame.types.BoundingBox): Vital bounding box

    Returns:
        kwimage.Box: Converted bounding box
    """
    import kwimage

    xyxy = [
        vital_bbox.min_x(),
        vital_bbox.min_y(),
        vital_bbox.max_x(),
        vital_bbox.max_y(),
    ]
    return kwimage.Box.coerce(xyxy, format="ltrb")


# =============================================================================
# Base Classes for Detectors
# =============================================================================


class BaseImageObjectDetector:
    """
    Mixin class providing common configuration management for ImageObjectDetector.

    Subclasses should:
    1. Call super().__init__() and set self._config to a scriptconfig.DataConfig instance
    2. Override _post_config_set() for post-configuration setup (e.g., model loading)
    3. Override detect() with the actual detection logic

    Example:
        class MyDetector(BaseImageObjectDetector, ImageObjectDetector):
            def __init__(self):
                ImageObjectDetector.__init__(self)
                BaseImageObjectDetector.__init__(self, MyConfig())

            def _post_config_set(self):
                self._build_model()

            def detect(self, image_data):
                # detection logic
                pass
    """

    def __init__(self, config):
        """
        Initialize with a configuration object.

        Args:
            config: A scriptconfig.DataConfig instance
        """
        self._config = config

    def get_configuration(self):
        """
        Get the algorithm configuration.

        Returns:
            viame.config.config.Config: Configuration object
        """
        from viame.algo import ImageObjectDetector

        cfg = super(ImageObjectDetector, self).get_configuration()
        for key, value in self._config.items():
            cfg.set_value(key, str(value))
        return cfg

    def set_configuration(self, cfg_in):
        """
        Set the algorithm configuration.

        Args:
            cfg_in: Configuration dictionary or Config object

        Returns:
            bool: True on success
        """
        cfg = self.get_configuration()
        vital_config_update(cfg, cfg_in)

        for key in self._config.keys():
            self._config[key] = str(cfg.get_value(key))

        self._config.__post_init__()

        # Set underscore-prefixed attributes for convenient access
        for key, value in self._config.items():
            setattr(self, "_" + key, value)

        self._post_config_set()
        return True

    def _post_config_set(self):
        """
        Called after configuration is set.

        Override this method to perform post-configuration setup,
        such as loading models or initializing resources.
        """
        pass

    def check_configuration(self, cfg):
        """
        Check if the configuration is valid.

        Override for custom validation.

        Args:
            cfg: Configuration object

        Returns:
            bool: True if configuration is valid
        """
        return True


class BaseTrainDetector:
    """
    Mixin class providing common configuration management for TrainDetector.

    Subclasses should:
    1. Call super().__init__() and set self._config to a scriptconfig.DataConfig instance
    2. Override _post_config_set() for post-configuration setup
    3. Override add_data_from_disk() and update_model() with training logic

    Example:
        class MyTrainer(BaseTrainDetector, TrainDetector):
            def __init__(self):
                TrainDetector.__init__(self)
                BaseTrainDetector.__init__(self, MyTrainerConfig())

            def _post_config_set(self):
                self._setup_directories()

            def add_data_from_disk(self, ...):
                # data handling logic
                pass

            def update_model(self):
                # training logic
                pass
    """

    def __init__(self, config):
        """
        Initialize with a configuration object.

        Args:
            config: A scriptconfig.DataConfig instance
        """
        self._config = config

    def get_configuration(self):
        """
        Get the algorithm configuration.

        Returns:
            viame.config.config.Config: Configuration object
        """
        from viame.algo import TrainDetector

        cfg = super(TrainDetector, self).get_configuration()
        for key, value in self._config.items():
            cfg.set_value(key, str(value))
        return cfg

    def set_configuration(self, cfg_in):
        """
        Set the algorithm configuration.

        Args:
            cfg_in: Configuration dictionary or Config object

        Returns:
            bool: True on success
        """
        cfg = self.get_configuration()
        vital_config_update(cfg, cfg_in)

        for key in self._config.keys():
            self._config[key] = str(cfg.get_value(key))

        self._config.__post_init__()

        # Set underscore-prefixed attributes for convenient access
        for key, value in self._config.items():
            setattr(self, "_" + key, value)

        self._post_config_set()
        return True

    def _post_config_set(self):
        """
        Called after configuration is set.

        Override this method to perform post-configuration setup,
        such as creating directories or initializing writers.
        """
        pass

    def check_configuration(self, cfg):
        """
        Check if the configuration is valid.

        Override for custom validation.

        Args:
            cfg: Configuration object

        Returns:
            bool: True if configuration is valid
        """
        return True


# =============================================================================
# Training Signal Handler
# =============================================================================


_cleared_stop_files = set()


def training_stop_file(train_directory):
    """
    Path of the file that asks a running trainer to stop and keep its model.

    Creating it (its content is ignored) is equivalent to one Ctrl+C. A file
    left by an earlier run is removed, so call this before training starts.
    A "stop_training_supported" file beside it tells front ends that the
    running trainer honours the request.
    """
    path = os.path.join(str(train_directory), "stop_training")
    # Cleared once per process, so chained trainers do not drop a real request
    if path not in _cleared_stop_files:
        _cleared_stop_files.add(path)
        try:
            os.remove(path)
        except OSError:
            pass
    try:
        os.makedirs(str(train_directory), exist_ok=True)
        with open(path + "_supported", "w"):
            pass
    except OSError:
        pass
    return path


def parse_timeout_seconds(value):
    """Seconds of a trainer timeout setting, or None for no limit."""
    text = str(value).strip().lower()
    if text in ("", "default", "none"):
        return None
    seconds = float(text)
    return seconds if seconds > 0 else None


def rfdetr_stop_callback(timeout_seconds=None, stop_file=None):
    """The Lightning stop callback, labelled for the RF-DETR trainer."""
    return lightning_stop_callback(timeout_seconds, stop_file, "RFDETRTrainer")


def lightning_stop_callback(timeout_seconds=None, stop_file=None,
                            label="Trainer", package="pytorch_lightning"):
    """
    Return a callback that ends Lightning training early and cleanly.

    package is the Lightning flavour the trainer uses: "pytorch_lightning" or
    "lightning.pytorch".

    Training stops after the current batch once request_stop() is called, the
    stop file exists or the timeout has passed, leaving the checkpoints written
    so far in place. The decision is agreed across DDP ranks first: a rank that
    stopped a batch before the others would leave them waiting on it.
    """
    import importlib
    import time

    pl = importlib.import_module(package)

    class _StopControlCallback(pl.Callback):
        def __init__(self):
            self._start_time = None
            self._stop_requested = False
            self._reported = False

        def request_stop(self):
            self._stop_requested = True

        def on_train_start(self, trainer, *args, **kwargs):
            self._start_time = time.monotonic()

        def _wanted(self):
            if self._stop_requested:
                return "stop requested"
            if stop_file and os.path.exists(stop_file):
                return "stop requested"
            if (timeout_seconds is not None and self._start_time is not None
                    and time.monotonic() - self._start_time >= timeout_seconds):
                return f"timeout reached ({timeout_seconds:.0f}s)"
            return None

        def _maybe_stop(self, trainer):
            reason = self._wanted()
            if getattr(trainer, "world_size", 1) > 1:
                stop = trainer.strategy.reduce_boolean_decision(
                    reason is not None, all=False)
            else:
                stop = reason is not None
            if not stop:
                return
            if not self._reported and trainer.is_global_zero:
                print(f"[{label}] Stopping: {reason or 'requested on another rank'}",
                      flush=True)
            self._reported = True
            trainer.should_stop = True

        def on_train_batch_end(self, trainer, *args, **kwargs):
            self._maybe_stop(trainer)

        def on_train_epoch_end(self, trainer, *args, **kwargs):
            self._maybe_stop(trainer)

    return _StopControlCallback()


class TrainingInterruptHandler:
    """
    Context manager for handling training interruption signals gracefully.

    Captures SIGINT and SIGTERM to allow graceful shutdown of training. With
    stop_file set, a file appearing at that path asks for the same shutdown,
    which is how a front end without signals (Windows, a web worker) stops a
    run and keeps its model; see training_stop_file().

    Example:
        with TrainingInterruptHandler("MyTrainer") as handler:
            for epoch in range(epochs):
                train_one_epoch()
                if handler.interrupted:
                    break
            save_model()
    """

    def __init__(self, trainer_name="Trainer", on_interrupt=None, stop_file=None):
        """
        Initialize the interrupt handler.

        Args:
            trainer_name: Name to display in interrupt messages
            on_interrupt: Optional callback to invoke when interrupted
            stop_file: Optional path; the run is interrupted once it exists
        """
        import signal
        import threading

        self.trainer_name = trainer_name
        self.interrupted = False
        self._on_interrupt = on_interrupt
        self._stop_file = str(stop_file) if stop_file else None
        self._watcher_done = threading.Event()
        self._watcher = None
        self._original_sigint = None
        self._original_sigterm = None
        self._signal = signal
        self._threading = threading

    def __enter__(self):
        def signal_handler(signum, frame):
            if self.interrupted:
                # Second interrupt: restore default handler and re-raise
                print(f"\n[{self.trainer_name}] Forcing exit...")
                if self._original_sigint is not None:
                    self._signal.signal(self._signal.SIGINT, self._original_sigint)
                if self._original_sigterm is not None:
                    self._signal.signal(self._signal.SIGTERM, self._original_sigterm)
                raise KeyboardInterrupt
            print(f"\n[{self.trainer_name}] Training interrupted, saving model...")
            print(f"[{self.trainer_name}] Press Ctrl+C again to force exit.")
            self.interrupted = True
            if self._on_interrupt is not None:
                self._on_interrupt()

        if self._threading.current_thread().__class__.__name__ == "_MainThread":
            self._original_sigint = self._signal.signal(
                self._signal.SIGINT, signal_handler
            )
            self._original_sigterm = self._signal.signal(
                self._signal.SIGTERM, signal_handler
            )

        if self._stop_file:
            self._watcher_done.clear()
            self._watcher = self._threading.Thread(
                target=self._watch_stop_file, daemon=True)
            self._watcher.start()

        return self

    def _watch_stop_file(self):
        # Polled rather than signalled so it works the same on every platform.
        while not self._watcher_done.wait(2.0):
            if self.interrupted or not os.path.exists(self._stop_file):
                continue
            print(f"\n[{self.trainer_name}] Stop requested, saving model...",
                  flush=True)
            self.interrupted = True
            if self._on_interrupt is not None:
                self._on_interrupt()
            return

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._watcher_done.set()
        if self._threading.current_thread().__class__.__name__ == "_MainThread":
            if self._original_sigint is not None:
                self._signal.signal(self._signal.SIGINT, self._original_sigint)
            if self._original_sigterm is not None:
                self._signal.signal(self._signal.SIGTERM, self._original_sigterm)
        return False


# =============================================================================
# Algorithm Registration Helper
# =============================================================================


def register_vital_algorithm(algorithm_class, implementation_name, description):
    """
    Register a KWIVER vital algorithm.

    Thin re-export of viame.utilities.vital_registration.register_vital_algorithm,
    kept here because most pytorch plugins already import it from this module.
    """
    from viame.utilities.vital_registration import (
        register_vital_algorithm as _register,
    )

    return _register(algorithm_class, implementation_name, description)


# =============================================================================
# GPU List Utilities
# =============================================================================


def gpu_list_desc(use_for=None):
    """
    Generate a description for a GPU list config trait.

    The optional use_for argument, if passed, causes text to be included
    that says what task the GPU list will be used for.

    Args:
        use_for: Optional description of what the GPU list is used for

    Returns:
        str: Description string for the GPU list config trait
    """
    return 'define which GPUs to use{}: "all", "None", or a comma-separated list, e.g. "1,2"'.format(
        "" if use_for is None else " for " + use_for
    )


def parse_gpu_list(gpu_list_str):
    """
    Parse a string representing a list of GPU indices.

    The indices should be separated by commas. Two special values are understood:
    - "None": produces an empty list
    - "all": produces the value None (which has special meaning when picking a device)

    Note that "None" is the only way to produce an empty list; an empty string won't work.

    Args:
        gpu_list_str: String like "all", "None", or "0,1,2" (also accepts int)

    Returns:
        list or None: List of GPU indices, empty list for CPU, or None for all GPUs
    """
    gpu_list_str = str(gpu_list_str)
    return (
        []
        if gpu_list_str == "None"
        else None if gpu_list_str == "all" else list(map(int, gpu_list_str.split(",")))
    )


def get_gpu_device(gpu_list=None):
    """
    Get a PyTorch device corresponding to one of the GPU indices listed.

    If gpu_list is empty, get the device corresponding to the CPU instead.
    If gpu_list is None (the default), enumerate the available GPU indices
    and pick one as though the list had been passed directly. If CUDA is
    unavailable, use the CPU even when GPU indices were configured.

    Args:
        gpu_list: List of GPU indices, empty for CPU, or None for all available GPUs

    Returns:
        tuple: (torch.device, bool) - The device and whether it's a GPU device

    Note:
        Currently returns the first listed device.
    """
    import torch

    if gpu_list == []:
        return torch.device("cpu"), False
    if not torch.cuda.is_available():
        warnings.warn("CUDA is unavailable; using CPU for feature extraction.")
        return torch.device("cpu"), False
    if gpu_list is None:
        gpu_list = list(range(torch.cuda.device_count()))
    if not gpu_list:
        return torch.device("cpu"), False
    return torch.device("cuda:{}".format(gpu_list[0])), True


# =============================================================================
# Grid Feature Utilities
# =============================================================================


class Grid(object):
    """
    Compute grid-based spatial features for bounding boxes.

    A grid feature records which cells in the configured neighborhood
    have at least one bounding box in them. This is useful for spatial
    reasoning in tracking and detection tasks.
    """

    def __init__(self, grid_row=15, grid_cols=15, target_neighborhood_w=7):
        """
        Initialize the Grid.

        Args:
            grid_row: Number of rows in the grid
            grid_cols: Number of columns in the grid
            target_neighborhood_w: Width of the neighborhood window (should be odd)
        """
        self._grid_rows = grid_row
        self._grid_cols = grid_cols
        self._target_neighborhood_w = target_neighborhood_w
        self._half_cell_w = int(self._target_neighborhood_w // 2)

    def __call__(self, im_size, bbox_list, extra_bbox_list=None):
        """
        Compute grid features for all bounding boxes.

        Args:
            im_size: Tuple of (width, height) of the image
            bbox_list: List of bounding boxes to compute features for
            extra_bbox_list: Optional list of additional bboxes that fill grid
                             cells but don't get features returned

        Returns:
            list: Grid feature tensors for each bbox in bbox_list
        """
        return self.obtain_grid_feature_list(im_size, bbox_list, extra_bbox_list)

    def obtain_grid_feature_list(self, im_size, bbox_list, extra_bbox_list=None):
        """
        Compute grid features for all bounding boxes.

        The output is a grid feature list for each corresponding bbox.
        A grid feature records which cells in the configured neighborhood
        have at least one bounding box in them.

        extra_bbox_list, if provided, fills in grid cells but doesn't have
        features returned for it in the output.

        Args:
            im_size: Tuple of (width, height) of the image
            bbox_list: List of bounding boxes to compute features for
            extra_bbox_list: Optional list of additional bboxes

        Returns:
            list: Grid feature tensors for each bbox in bbox_list
        """
        import itertools
        import torch

        img_w, img_h = im_size

        # calculate grid cell height and width
        cell_h = img_h / self._grid_rows
        cell_w = img_w / self._grid_cols

        # initial all gridcell to 0
        grid = torch.FloatTensor(self._grid_rows, self._grid_cols).zero_()

        bbox_id_centerIDX = []
        all_bboxes = itertools.chain(bbox_list, extra_bbox_list or ())
        # build the grid for current image
        for i, bb in enumerate(all_bboxes):
            x = int(bb.min_x())
            y = int(bb.min_y())
            w = int(bb.width())
            h = int(bb.height())

            # bbox center
            c_w = min(x + w / 2, img_w - 1)
            c_h = min(y + h / 2, img_h - 1)

            # cell idxs
            row_idx = int(c_h // cell_h)
            col_idx = int(c_w // cell_w)

            if i < len(bbox_list):
                bbox_id_centerIDX.append((row_idx, col_idx))

            # Assertion for corner cases
            assert row_idx < grid.shape[0]
            assert col_idx < grid.shape[1]
            grid[row_idx, col_idx] = 1

        grid_feature_list = []
        # obtain grid feature for each bbox
        for row_idx, col_idx in bbox_id_centerIDX:
            # top left corner's the neighborhood grid
            neighborhood_grid_top = row_idx - self._half_cell_w
            neighborhood_grid_left = col_idx - self._half_cell_w

            neighborhood_grid = torch.FloatTensor(
                self._target_neighborhood_w, self._target_neighborhood_w
            ).zero_()

            for r in range(self._target_neighborhood_w):
                for c in range(self._target_neighborhood_w):
                    if 0 <= neighborhood_grid_top + r < grid.size(
                        0
                    ) and 0 <= neighborhood_grid_left + c < grid.size(1):
                        neighborhood_grid[r, c] = grid[
                            neighborhood_grid_top + r, neighborhood_grid_left + c
                        ]

            grid_feature_list.append(neighborhood_grid.view(neighborhood_grid.numel()))

        return grid_feature_list


def load_reid_model(model_path, device):
    """Load a Re-ID appearance model saved by the DeepSORT/BoT-SORT trainers.

    Those trainers save `model.state_dict()` of a ReIDModel -- a torchvision
    resnet backbone, a linear embedding, and a BatchNorm1d -- whereas the
    inference side used to assume `torch.load` handed back a ready module and
    called `.to(device)` on the result. Against any actually-trained checkpoint
    that raised

        AttributeError: 'collections.OrderedDict' object has no attribute 'to'

    so every trained Re-ID model failed at the first frame and both trackers
    produced an empty output file. Rebuild the architecture from the shapes in
    the state dict and load the weights into it instead.

    The backbone is constructed with `weights=None`: the checkpoint supplies
    every parameter, and asking torchvision for pretrained weights here would
    download them only to overwrite them, which also fails on an offline node.

    Returns a module in eval mode on `device`. An object that is already a
    module is passed straight through, so hand-pickled models keep working.
    """
    import collections.abc

    import torch
    from torch import nn

    obj = torch.load(model_path, map_location=device, weights_only=False)

    if not isinstance(obj, collections.abc.Mapping):
        return obj.to(device).eval()

    state = obj
    for key in ('model_state_dict', 'state_dict', 'net_dict'):
        nested = state.get(key)
        if isinstance(nested, collections.abc.Mapping):
            state = nested
            break

    # Checkpoints written from a DataParallel wrapper carry a module. prefix
    # that will not match the bare architecture rebuilt below.
    if any(k.startswith('module.') for k in state):
        state = collections.OrderedDict(
            (k[len('module.'):] if k.startswith('module.') else k, v)
            for k, v in state.items())

    weight = state.get('embedding.weight')
    if weight is None:
        raise RuntimeError(
            '{} is a state dict with no embedding.weight, so it did not come '
            'from the DeepSORT/BoT-SORT Re-ID trainer and its architecture '
            'cannot be inferred'.format(model_path))

    embedding_dim, backbone_dim = int(weight.shape[0]), int(weight.shape[1])

    from torchvision.models import resnet18, resnet50
    base = resnet50(weights=None) if backbone_dim == 2048 else resnet18(weights=None)

    class ReIDModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(*list(base.children())[:-1])
            self.embedding = nn.Linear(backbone_dim, embedding_dim)
            self.bn = nn.BatchNorm1d(embedding_dim)

        def forward(self, x):
            x = self.backbone(x)
            x = x.view(x.size(0), -1)
            x = self.embedding(x)
            x = self.bn(x)
            return nn.functional.normalize(x, dim=1)

    model = ReIDModel()
    model.load_state_dict(state)
    return model.to(device).eval()
