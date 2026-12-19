# Building a VIAME wheel

    make install
    make wheel

The `.whl` lands in `<build>/wheel`. The target is not part of `all`: a wheel
is packed from an install prefix, and a `make wheel` that reinstalled first
would write over a prefix somebody may be running from.

## What decides the contents

Two files, and the split between them is the point:

| | |
|---|---|
| `cmake/wheel/build_wheel.py` | shared between branches; knows nothing about any particular layout |
| `cmake/wheel/contents.txt` | this branch's layout, as data |

`main` installs a `kwiver` package beside `viame` and 65 shared libraries;
the `lite` branch installs one `viame` package and a single `libviame.so`.
Both are described by their own `contents.txt`, so merging one branch into
the other is a conflict in a list of paths, if anywhere, rather than in a
builder that has grown two modes.

The contents syntax:

    include <glob relative to the install prefix> -> <destination in the wheel>
    exclude <glob relative to the install prefix>

`**` crosses directory separators and `*` does not, both ends are anchored,
and whatever the last `**` matched becomes the path under a destination that
ends in `/`. Excludes run after includes, so a package can be taken whole and
then thinned. `{data}` expands to `<name>-<version>.data/data`.

## Why nothing is patched

VIAME's extension modules are built with a `$ORIGIN`-relative RUNPATH:

    $ORIGIN/../../../../../lib

From `site-packages/<pkg>/<sub>/x.so` that resolves to the environment's
`lib/`, and a wheel can place a file exactly there through the `.data/data/`
scheme, which pip unpacks into the environment prefix. So the shared
libraries go to `{data}/lib/` and the RUNPATH that worked in the install
prefix keeps working once installed. There is no `patchelf` or `auditwheel`
step, and neither tool needs to be present to build a wheel.

**Where this does not hold.** The RUNPATH assumes site-packages is exactly
five levels below the prefix, which is `<prefix>/lib/python3.X/site-packages`.
A `lib64` layout, a `local/lib` layout, a `--target` install or a zipped egg
puts the modules somewhere else and the libraries will not be found. Such a
layout needs the RPATH rewritten, which is what `auditwheel repair` is for,
and it is the thing to reach for when the wheel has to be a `manylinux` one
for an index rather than an artifact built and installed on a known machine.

The wheel is tagged for the interpreter the extensions were built against —
`cp310-cp310-linux_x86_64`, not `manylinux`, and deliberately so. It is not
portable to another python minor version, and it does not claim to be.

## Windows

Everything above is about ELF. Windows has no RUNPATH, so the wheel does the
same job differently and `build_wheel.py` branches on `sys.platform`.

`cmake/wheel/contents-windows.txt` describes the layout and `wheel.cmake`
picks it by `WIN32`. A file for the wrong platform matches nothing, and the
builder says so per line rather than shipping an empty wheel.

**The native library and tools go to `{data}/Library/bin`**, which pip
unpacks to `<env>/Library/bin`. Nothing is patched: the package's `__init__`
calls `os.add_dll_directory` on it at import time, and the tools sit in that
same directory so the loader finds the DLL beside the `.exe`.

**The tools on PATH are python console scripts**, not the executables. Each
sets `PATH`, `VIAME_INSTALL`, `KWIVER_PLUGIN_PATH` and `PYTHONPATH`, then runs
the real `.exe`.

`PYTHONPATH` is the one worth knowing about, and it applies to the POSIX
launcher too. The tools embed CPython, and an embedded interpreter builds
`sys.path` from the interpreter it links rather than from the environment the
tool was installed into. Without it `import viame` fails inside the tool and
every python-registered plugin is missing -- measured on a wheel built from
the lite branch, 7 algorithms, 22 processes, one scheduler and one python
module absent from `registry-dump --introspect`, **with the tool still
exiting 0**. Both launchers set it now, and `test_build_wheel.py` fails
without it.

**The tag is `win_amd64`**, from `sysconfig.get_platform()`. There is no glibc
to bound and no allowlist to audit, so `audit_platform` returns no floor --
and the line that prints the tag has to cope with that, which it did not:
`build_wheel.py` raised `TypeError: 'NoneType' object is not subscriptable`
on every Windows run, so no Windows wheel could be packed at all. Neither
`patchelf` nor `auditwheel` is used or needed there.


### This branch's layout

The install differs even though the wheel does not:

| | linux | windows |
|---|---|---|
| the package | `lib/python3.X/site-packages/viame` | `Lib/site-packages/viame` |
| the library | `lib/libviame.so.1` | `bin/viame.dll` |
| the tools | `bin/viame` | `bin/viame.exe` |

The builder reporting an unmatched line per glob is how the first real
Windows run found that the install was putting the package in
`Lib/python3.12/site-packages` -- `lib/python3.X` folded into the `Lib/` that
`python_site_packages` had already made -- with its own `viame.egg-info` one
directory away in `Lib/site-packages`, which is where a Windows interpreter
actually looks. Fixed in `viame_project.cmake`; finding 2.89.

**`.lib`, `.pdb` and `.exp` never ship.** Import libraries are for linking
against VIAME, not running it, and the debug symbols are larger than the
binaries.


## Verifying one

`cmake/wheel/test_build_wheel.py` covers the glob and packing logic and needs
no build:

    python3 cmake/wheel/test_build_wheel.py

That the wheel *imports* is a separate check, and worth doing on a real one:
install it into a virtual environment with no VIAME environment sourced, and
import something that loads native code.

    python3 -c "from viame.types import BoundingBoxD; print(BoundingBoxD(1,2,3,4).min_x())"

If the native libraries were not found this fails with a missing shared
object; if a dependency such as `numpy` is absent it fails with
`initialization failed` wrapping a `ModuleNotFoundError`, which is a
different problem and means the packing worked.

**Then run pipelines, on each platform, before an upload.** Importing and
`viame pipe-check` prove only that processes register: every wrapper imports
its framework inside a function, so a wheel whose SAM3 cannot load passes
both. Install with every extra and run one pipeline per family that has
weights to hand, against an install's `configs/` -- the 0.23.8 set:

    pip install "viame-0.23.8-<tag>.whl[all]"
    viame run <install>/configs/pipelines/detector_sam3_fish.pipe <images> -o sam3
    viame run <install>/configs/pipelines/detector_community_fish_yolo12x.pipe <images> -o yolo
    viame run <install>/configs/pipelines/detector_sea_lion_deim_six_class.pipe <images> -o deim
    viame run <install>/configs/pipelines/models/gfit_groups_enetv2s_small.zip <images> -o netharn

Each should exit 0 and write detections. This is what found torch 2.16's
missing `torch.jit.script` and two `kwiver` imports the wheel cannot
satisfy, neither of which a registration check sees. The Windows wheels
declare `torch<2.11` (CUDA 12), so they resolve a different torch from the
Linux ones and need the run of their own.

## What the wheel needs at runtime

Established by installing it into an empty virtual environment with `pip` and
running the GFIT pipelines until they produced detections, rather than by
reading imports. The dependency list below is what that took, in the order it
was discovered.

**To import `viame` at all:** `numpy`, which the wheel declares.

**To run the GFIT detector and classifier:** `torch`, `torchvision`,
`scriptconfig`, `ubelt`, `pillow`, then the Kitware stack `kwimage`, `kwcoco`,
`kwarray`, `ndsampler`, and then `astunparse`,
`pygtrie`, `networkx_algo_common_subtree`, `torch_liberator` and `liberator`,
which the vendored netharn reaches through several layers of lazy import.

None of these are in the wheel, and none need to be: they are all on PyPI.

`kwimage` is declared as `kwimage[headless]`. The wheel names no imaging
library of its own -- nothing under `viame`, including the vendored `rfdetr`
and `sam2`, imports cv2 -- but kwimage's warp, resize and mask paths are
cv2-backed with no fallback, and kwimage declares that only in its extra.

**`rfdetr` is the exception, and it is the interesting one.** `pip install
rfdetr` gets 1.10.1 from PyPI, and the pipeline fails on it:

    1 validation error for RFDETRLargeConfig
    resolution: Input should be a valid integer
                [input_value=(960, 1728), input_type=tuple]

VIAME does not use that package. It builds a fork, `rfdetr 1.8.0.dev0`, from
`packages/pytorch-libs/rf-detr`, and that fork takes a `(height, width)`
tuple. This is what open decision 9 and P9-T01 are about: seventeen forks with
no wheel on any public index. Until that index exists a wheel cannot declare
`rfdetr` as a requirement, because the name resolves to something else.

**CUDA does not come from the wheel, and does not currently come from torch
either.** The extension modules link `libcudart`, `libcudnn`, `libcublas`,
`libcublasLt` and `libcurand`, and in a fresh environment they resolve
against `/usr/local/cuda` -- a system installation the wheel neither declares
nor ships. On a machine without one, `import viame.types` fails. Making them
come from the `nvidia-*` wheels that torch already pulls in is the fix, and it
is not done: it needs those directories on the modules' RUNPATH, or a
preload, since the `nvidia-*` wheels put their libraries under
`site-packages/nvidia/*/lib` rather than anywhere the loader looks by default.

## What a code-only wheel cannot do on its own

`configs/` is not in the wheel, so pipelines and models come from elsewhere.
Point `VIAME_INSTALL` at an install that has them:

    VIAME_INSTALL=/path/to/install \
      kwiver runner /path/to/configs/pipelines/detector_gfit_groups_v3.pipe \
        -s input:video_filename=input_list.txt

That is the arrangement the code-only decision implies, and it works: the GFIT
groups pipeline run this way, with the code from a pip-installed wheel and the
configs and models from an install, produced **detections identical to the
same pipeline run entirely from that install**.

## CUDA comes from the pip wheels

The extension modules, `libviame` and the `viame`/`kwiver` tools all link
`libcudart`, `libcudnn`, `libcublas`, `libcublasLt` and `libcurand`. Built
against a system CUDA they carry no path for them, so a fresh environment
found whatever `/usr/local/cuda` happened to hold -- and on a machine with no
system CUDA, `import viame.types` failed outright.

torch already installs those libraries as wheels, under
`site-packages/nvidia/<component>/lib`, and that is the copy to use: the same
one torch itself loaded, rather than a second system copy of a possibly
different version in one process.

Nothing on those paths is discoverable by the loader by default, so
`build_wheel.py` appends `$ORIGIN`-relative RUNPATH entries pointing at them.
The relative path differs per file, which is why this is done when packing
rather than at link time -- only here is the destination known:

| lands at | entry |
|---|---|
| `site-packages/viame/types/_types.so` | `$ORIGIN/../../nvidia/<c>/lib` |
| `site-packages/viame/pipeline/util/load.so` | `$ORIGIN/../../../nvidia/<c>/lib` |
| `<env>/lib/libviame.so.1` | `$ORIGIN/python3.X/site-packages/nvidia/<c>/lib` |
| `<env>/bin/viame` | `$ORIGIN/../lib/python3.X/site-packages/nvidia/<c>/lib` |

The `python3.X` is taken from the wheel's own python tag, so it agrees with
the interpreter the modules were built against by construction.

The existing entries are kept rather than replaced -- `$ORIGIN/../../../../..`
`/lib` is what finds `libviame` itself -- and the new ones are appended, so a
component whose wheel is *not* installed falls through to the system copy
instead of failing. Measured on an environment with only
`nvidia-cuda-runtime-cu12` and `nvidia-curand-cu12` present: `libcudart` and
`libcurand` resolve inside the environment, `libcublas` and `libcudnn` fall
back to `/usr/local/cuda`.

Needs `patchelf`, which is on PyPI (`pip install patchelf`). Without it the
wheel still builds and says which binaries were left alone, because a wheel
that cannot be produced is worse than one that needs a system CUDA.

**Not declared as a requirement.** The wheel does not list `torch` or the
`nvidia-*` wheels in `Requires-Dist`. Declaring `torch` would impose a
multi-gigabyte dependency on someone who only wants `import viame.types`, and
declaring the `nvidia-*` wheels directly would pin a CUDA major version
against torch's own choice of one. The RUNPATH is the mechanism; which CUDA
arrives is torch's decision, which is the point.

The one `nvidia-*` the cu13 wheel does declare is `nvidia-curand>=10.4,<11`.
torch 2.16 (CUDA 13.2) stopped pulling curand in, and `libviame` still links
`libcurand.so.10`: with torch 2.16 and no system CUDA, `libviame` did not
load. 10.4 onwards is CUDA 13's curand, so this follows torch's CUDA 13
choice rather than pinning a different one.

## Default configs, and what is deliberately absent

The wheel ships the pipelines that need no model -- 99 files, 266 KB, chosen
by `select_default_configs.py` rather than listed by hand. A pipeline whose
`relativepath weight = models/x.pth` pointed at nothing would be worse than
absent: it looks installed and fails at configure time.

**Nothing from `configs/add-ons/` is ever shipped.** Add-on packs are model
distributions -- `DEFAULT-FISH`, `GFIT`, `SAM3` and sixteen others, 8.6 GB of
weights on this install -- and they are fetched at runtime. The selector
refuses add-on paths explicitly rather than merely not looking at them.

So a pipeline that *does* need a model still runs, with its models supplied
the way add-ons always supply them:

    VIAME_INSTALL=/path/with/models \
      kwiver runner /path/to/detector_gfit_groups_v3.pipe ...

## Declared dependencies

`cmake/wheel/requirements.txt`, which the `wheel` target passes as
`--requires-from`. Kept as a file so the reasoning for each entry lives
beside it.

The list was established by **running** the GFIT and DEFAULT-FISH pipelines
in an empty environment, not by scanning imports. Five entries --
`astunparse`, `pygtrie`, `networkx_algo_common_subtree`, `torch_liberator`,
`liberator` -- appear nowhere in VIAME's sources and were found only by a
pipeline failing on them, reached through vendored netharn's lazy imports.

Vendoring moves a fork's requirements onto us: `viame.rfdetr` and
`viame.sam2` are inside this package, so `transformers`, `pydantic`,
`hydra-core`, `iopath` and the rest are ours now. Where floors overlap the
highest wins -- torch is `>=2.3.1`, sam2's, above rfdetr's `>=2.2.0`.

### Optional dependencies

`cmake/wheel/extras.txt`, passed as `--extras-from`: one `[section]` per
family of pipelines, each listing what that family imports beyond the base.
`viame[all]` is generated as their union.

    pip install viame[sam3]        # SAM3 segmentation, text query, tracking
    pip install viame[all]

| Extra | Pipelines |
|---|---|
| `ultralytics` | community-fish |
| `huggingface` | the zero-shot detectors |
| `sam3` | SAM3 detection, segmentation, text query, tracking, training |
| `deimv2` | `train_detector_deimv2_*` |
| `dino3` | DINOv3 epipolar matching (`epipolar_descriptor_type dino`) |
| `litdet` | LitDet detection and training |
| `mit-yolo` | `train_detector_mit_yolo_*`, MIT YOLO detection |
| `sleap` | SLEAP keypoints; Python 3.10 to 3.13, as sleap-nn declares |
| `stereo` | FoundationStereo (fdn-stereo) |
| `colmap` | the sea-lion COLMAP registration |
| `siammask` | the SiamMask short-term tracker and trainer |
| `netharn` | netharn classifiers and their training |
| `train` | tracker evaluation and parameter search |

The research forks behind several of these -- DEIMv2, DINOv3, LitDet,
MIT-YOLO, SAM3, SLEAP-NN, FoundationStereo, imgaug -- have no wheel on any
index, or carry a VIAME patch a published wheel lacks. They are vendored the
way `viame.rfdetr` and `viame.sam2` are: `viame_vendor_fork` in
`library/object_detectors/CMakeLists.txt` runs
`cmake/viame/vendor_python_fork.py`, which copies the fork with its patches
applied and rewrites its imports to `viame.<name>`. FoundationStereo's two
packages, `core` and `depth_anything`, go under `viame.foundation_stereo`
rather than claim a name as general as `core`. A checkpoint pickled by a
fork's own package names its classes by the old module path;
`viame.utilities.module_aliases.aliased()` maps those to the vendored copy
while it loads.

### The CUDA major is ours to declare, and the default variant has nothing to declare

Which CUDA a binary needs is a property of how it was compiled, not of what
torch later chooses. So the question is only ever whether the build agrees
with torch.

**The default wheel (cu13) declares no CUDA at all.** A plain
`pip install torch` brings the whole runtime -- `nvidia-cuda-runtime`,
`nvidia-cublas`, `nvidia-curand` and `nvidia-cudnn-cu13`, via
`cuda-toolkit` -- and those are the copies this wheel's RUNPATH points at.
Verified on a clean install: every CUDA library `bin/viame` loads comes from
`site-packages/nvidia/`, none from `/usr/local/cuda`. `torch>=2.11` is the
floor that makes it true, since torch moved to cu13 at 2.11.

**The `+cu12` variant declares all of them**, plus `torch<2.11`. It has to:
current torch is cu13, so this build's `libcudart.so.12` would find nothing
of torch's and fall back to a system CUDA 12 -- which is the dependency the
RUNPATH work existed to remove. An earlier clean install did exactly that,
silently. The bound and the declarations are what make the mismatch safe.

Nothing CUDA is ever *bundled* in either variant. The wheel ships RUNPATHs
and, for cu12, dependency names.

## The platform tag

PyPI refuses `linux_x86_64`; a wheel has to say which glibc it needs, as a
manylinux tag (PEP 600). `build_wheel.py` **computes** the tag from the
binaries' glibc symbol versions rather than taking it on trust, because a
declared tag that is wrong installs cleanly and then fails at import on the
machine it was wrong about. This build comes out
`manylinux_2_35_x86_64`, which is what `auditwheel show` independently says.

`auditwheel repair` is deliberately not used. It assumes the native
libraries live inside the importable package, and this wheel's do not:
`libviame.so.1` is in `.data/data/lib/` and the tools are in
`.data/scripts/`. Pointed at that layout it relocates the library into the
package and rewrites the RUNPATHs, undoing the `$ORIGIN` paths that make
CUDA resolve from the nvidia wheels. The two things it does that we want --
compute the glibc floor, and check nothing outside the policy is relied on
-- are done directly instead.

`--bundle` packs a system library the manylinux allowlist does not cover,
and only if something in the wheel actually needs it. `libgomp.so.1` is the
one: it goes beside `libviame.so.1` in `{data}/lib/`, whose RUNPATH already
has `$ORIGIN`, so nothing is patched. A build without OpenMP does not carry
it.

### Uploading

The default wheel's name and tag are both PyPI-legal:
`viame-<version>-cp310-cp310-manylinux_2_35_x86_64.whl`. A wheel with a PEP
440 local version (`+cu12`) is not -- **PyPI refuses it** -- and needs an
index of its own. The Windows wheels are CUDA 12 but carry no local version:
the `win_amd64` tag already keeps them apart from the manylinux cu13 wheels,
and `release-windows.cmake` sets `VIAME_WHEEL_LOCAL_VERSION` empty.

The version comes from the first line of `RELEASE_NOTES.md`. A release
number can never be reused on PyPI, so uploading is a deliberate,
irreversible act and is not part of `make wheel` or `build_matrix`:

    python -m twine check <build>/wheelhouse/*.whl
    python -m twine upload <build>/wheelhouse/*.whl

## Reproducing the published wheels

**Every flag a published wheel was configured with is in the tree**, as an
initial cache per platform that the matrix script loads by default. A value
passed on a command line and not written down there is how a release stops
being reproducible: a build tree keeps its cache, so the next fresh tree
silently builds something else.

| platform | script | initial cache | toolchain |
|---|---|---|---|
| `win_amd64` | `build_matrix.ps1` | `cmake/wheel/release-windows.cmake` | CUDA 12.8, MSVC 14.50 (VS 2026), Ninja |
| `manylinux_2_35_x86_64` | `build_matrix.sh` | `cmake/wheel/release-linux.cmake` | CUDA 13.0, cuDNN 9 for CUDA 13 |

Both include `cmake/wheel/release-flags.cmake`, which says what a wheel can
run; the platform files add only the toolchain, CUDA architectures and wheel
variant. See [What the wheel can run](#what-the-wheel-can-run).

On Windows, from any shell -- the script sets up the toolset through
vcvarsall and puts the named CUDA toolkit first, and fails rather than
guessing if either is missing:

    .\cmake\wheel\build_matrix.ps1 -Build C:\wheels

The checkout needs the research forks' submodules (`git submodule update
--init --recursive`) and `git` on PATH: the configure vendors SAM3, SLEAP-NN,
DEIMv2, MIT-YOLO, LitDet, DINOv3, FoundationStereo and imgaug into the
package, applying SAM3's and SLEAP-NN's VIAME patches with `git apply`, and
skips a fork whose submodule is empty with only a warning. The script checks
both before it configures anything.

`-CudaRoot` overrides the toolkit (default `CUDA_PATH_V12_8`) and
`-VcvarsVer` the toolset; `-InitialCache '' -CudaRoot '' -VcvarsVer ''` is a
plain configure with whatever the shell has. The python interpreters are the
python-build-standalone pins in `cmake/viame_python_standalone.cmake`, so they
come with the commit.

The Windows cache adds to the shared flags: CUDA 12 with
`CMAKE_CUDA_ARCHITECTURES` 60;70;75;80;86;90 and the CUDA image kernels on,
and `VIAME_WHEEL_CUDA_MAJOR` 12 with no local version. `VIAME_PYTORCH_VERSION` is 2.9.1 only to get
past the torch/CUDA check, which does not accept the default torch on CUDA
12.8; nothing in a wheel build installs or links torch. Each value is
commented in the file.

On Linux the script names the toolkit the same way, and fails rather than
let CMake pick another one:

    pip install --target ~/cu13-deps nvidia-cudnn-cu13
    cmake/wheel/build_matrix.sh --build ~/wheels --cudnn-root ~/cu13-deps/nvidia/cudnn

`--cuda-root` overrides the toolkit (default `/usr/local/cuda-13.0`);
`--initial-cache ''` is a plain configure. The Linux cache is CUDA 13 with
`CMAKE_CUDA_ARCHITECTURES` 75;80;86;89;90 -- what 0.23.5's `libviame` holds,
SASS and PTX for each, read with `cuobjdump` -- and the CUDA image kernels,
which 0.23.5 for Linux did not have.

### What the wheel can run

`release-flags.cmake` turns on whatever some pipeline needs, so that every
pipeline under `configs/pipelines` and `configs/add-ons` finds its processes
and algorithms in the wheel, and an add-on pack fetched with `viame add-ons`
runs on what pip installed: the desktop installers' capabilities without
their user interfaces. Each option is commented with the pipelines that need
it. They were found by staging `configs/pipelines` with each add-on laid over
it, as an install does, running `viame pipe-check` over every `.pipe` and
`.conf`, and tracing each process and implementation back to the CMake
condition that installs it.

Nearly all of the cost is in the C++ -- Darknet, SVM, the CUDA kernels. With
`VIAME_INSTALL_PYTHON_DEPS` off no third-party fork is *built*, so a PyTorch
option adds VIAME's wrapper subpackage and, for the research forks below, the
fork's own python, vendored: 4.4 MB of the compressed wheel for all of
them together.

Registering a process is not the same as running it. What each family
imports beyond the base requirements is an extra -- see *Optional
dependencies* below -- and three families need more than any extra can give:

| Pipelines | Why the wheel cannot run them |
|---|---|
| MMDetection (`learn`, `habcam`, netharn's cfrnn) | `mmcv` publishes source only; its CUDA ops must be compiled against the torch in the environment |
| Detectron2 | not on any index; compiled CUDA ops |
| `learn` (ReMax, MaskCut, CutLER) | Detectron2, and the `MultiScaleDeformableAttention` kernel |

Each would need a wheel of its own, built per torch and CUDA version.

Off: MDNet and Vertex AI, which no pipeline names; PostgreSQL, whose plugin
the wheel's contents do not take and which only
`database_apply_svm_models.pipe` uses; and SeaGIS, a proprietary
Windows-only library, so its five `*_seagis` pipelines stay with the desktop
installer.

### 0.23.5

| | |
|---|---|
| Windows source | the tree committed as `f95228fa4` ("Let the Windows wheels go to PyPI") -- built from the working copy minutes before that commit |
| Windows toolchain | MSVC 19.50 (toolset 14.50.35717), CUDA 12.8, CMake 4.2.1, Ninja; python 3.10-3.14 from the standalone pins |
| Windows flags | `release-windows.cmake` as of `1aff06668`, read back from the release trees' caches: COLMAP on, every other `VIAME_ENABLE_*` at its default |
| Linux | uploaded first, at 13:08 UTC on 2026-09-29; source commit and flags not recorded |

The win_amd64 wheels on PyPI have the same SHA256 as the ones those trees
wrote, so the caches they were read from are the release's. A rebuild will not
be byte-identical -- the zip records timestamps -- so compare the file list,
not the hash. From a later commit the metadata will also differ where the
requirements have moved since.

## Which interpreter, and the version matrix

The extension modules use the full CPython API and link a particular
`python3X`, so there is no `abi3` wheel: one wheel per interpreter, per
platform. `cmake/wheel/build_matrix.sh` produces the Linux column and
`cmake/wheel/build_matrix.ps1` the Windows one, 3.10 through 3.14 by default.

    cmake/wheel/build_matrix.sh --build ~/wheels
    .\cmake\wheel\build_matrix.ps1 -Build C:\wheels

**The interpreters are downloaded, not installed.** Each version is a pinned
[python-build-standalone](https://github.com/astral-sh/python-build-standalone)
CPython that the configure fetches and unpacks into that tree's install prefix
(`VIAME_PYTHON_STANDALONE`, with `VIAME_PYTHON_STANDALONE_VERSION` naming the
series). So the matrix needs no python on the machine but the one running
CMake, and every machine builds the same five -- five side-by-side pythons is
a setup step that mostly has not happened, and on Windows there is no
distribution to have done it.

`--system-python` / `-SystemPython` builds against `python3.X` on PATH
instead. That path has two hazards the scripts handle and a manual configure
does not: `find_package( Python )` defaults to taking the *highest*
interpreter it can see rather than the one asked for, and a fresh interpreter
has no `setuptools`, which `install_egg_info` needs. CPython stopped bundling
setuptools at 3.12 and python-build-standalone ships what CPython ships, so
`viame_python_standalone.cmake` installs a pinned one itself.

### Moving the pins

`cmake/viame_python_standalone.cmake` holds a patch version per series and a
SHA256 per platform -- 25 hashes, between the `BEGIN generated pins` and
`END generated pins` markers. They are generated, not typed:

    python3 cmake/wheel/update_python_pins.py --release 20260901
    python3 cmake/wheel/update_python_pins.py --check   # for CI

`--check` re-reads the release the module already names and exits non-zero if
what is committed differs from the published `SHA256SUMS`. A release that does
not publish every series, or every platform within one, is an error rather
than a silently short table.
