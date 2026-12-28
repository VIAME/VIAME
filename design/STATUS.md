# Lite branch status ledger

Update after every task (see AGENT_GUIDE.md). Status values: `todo`,
`in-progress`, `done`, `blocked (reason)`, `skipped (reason)`. Put the commit
hash in the Commit column and anything that deviated from the task text in
Notes.

## Fork branches instead of patches (December 11)

mmcv, mmdetection and imgaug no longer carry `packages/patches/<fork>.patch`.
Each diff is now one commit on the fork's `viame/main-lite` branch (mmcv
`a8c9d72` on `viame/next`, mmdetection `cf78556d` on `master`, imgaug
`f4cf77ed` on `viame/master`), which `.gitmodules` names. The installed files
match the branches byte for byte. DEIMv2 is forked as `VIAME/DEIMv2`:
`viame/main` carries the packaging `setup.py` and the early stopping in
`DetSolver.fit` that were overlays in `packages/patches/deimv2`, and
`viame/main-lite` is the same commit until lite needs to differ. A fork VIAME
can push to takes a branch; `.patch` and overlay directories stay for the
upstream repositories (mmdeploy, sam3, sleap-nn, torchvideo, detectron2, sam2,
dino3) until each is forked at its next bump. Each main merge now merges the
fork's `viame/main` into `viame/main-lite` for every fork that has both.
`baseline:fork_cv2` still fails on the 52 known imports in other forks.

## Forks off cv2, and the guard checks what ships (December 15)

`baseline:fork_cv2` passes: 0 imports in 18 forks. It had flagged 56. 27 were
in files no wheel installs (`tools/`, `scripts/`, DensePose, notebooks, and
`fast-foundation-stereo`, which nothing builds), so `check_fork_cv2.py` now
reads `INSTALLED_ROOTS`, each fork's package directories as its packaging
declares them. A listed directory that goes missing fails the check. The other
29 were real and are ported to VIAME's kernels:
- **sam3, sleap-nn:** hunks appended to their `.patch` files.
- **detectron2:** a new `detectron2.patch`.
- **darknet2onnx, foundation-stereo's `depth_anything`:** overlays.
- **rf-detr:** `50b7e7da` on `viame/main-lite`, which also ports
  `sources.py`; that file reached cv2 through `streams.py`.
- **mit-yolo:** `ac91923` on a new `viame/main-lite` branch, now named in
  `.gitmodules`.

Each replacement was compared against OpenCV 5.1. Known differences:
- sleap-nn's flow-shift tracker follows colour video on grey, because
  `lucas_kanade` takes one plane.
- detectron2's `warp_affine` is off by one level on about 0.1% of uint8
  pixels at half-pixel sample points.
- Visualization text uses the 5x7 bitmap font.
- rf-detr and mit-yolo streams can no longer open a webcam by index, and
  network streams lose OpenCV's 5 s timeouts.
- `cv2.imread`'s EXIF rotation is gone where `read_image` replaced it.

OpenCV itself is still in the locks as a dependency of albumentations,
kwimage, ultralytics, mmengine and others.

## December 15 merge from main

`origin/main` at `491fcddcd` (24 commits since `ea6872845`) merged in
`a85bc4703`. `registration_refine` (main's optional joint refinement of survey
registration) lands in `library/measurement` and is ported off cv2: VIAME's
SIFT, 2-NN `matching.nearest`, `geometry.estimate_affine_2d`, CLAHE, area
resize, and the box and median kernels; at half scale a JPEG is still decoded
at half size, through PIL's draft mode. `registration_utils` keeps its
cv2-free matching and gains main's per-image feature cache. `register.py`
takes main's move onto `_register_site`. The DEIMv2 enable default now follows
RF-DETR in `cmake/viame_options.cmake`, and its seed weights come from the
`DEIMV2` row of `download_viame_addons.csv`. `darknet_detector` takes main's
0.1 score cutoff. Two main-only APIs the auto-merge carried in were replaced:
`VIAME_CORE_EXPORT` (now `VIAME_UTILITIES_EXPORT`) and `kwiversys` (now
`std::filesystem`). `query_service` loads plugins through `viame.modules`.

Afterwards, shipped pipelines went back to main's implementation names
(`vxl_convert_image`, `vxl_average`, `vxl_color_commonality`,
`vxl_homography_guided`, image IO `vxl`), which lite still registers as
aliases: 101 files are main's text again, and `interactive_segmenter_watershed.conf`
keeps only its lite module path. The same pipeline now runs on both branches and
a merge from main needs no rewrite. `pipes.json` moved in 177 entries, every
change a name (504 lines, no status changed). `rename_impls.py` no longer
defaults to the shipped directories. The cu13 locks take main's onnxruntime
choice (`onnxruntime-gpu` 1.28.0 on 3.12, the CPU package on 3.10), and every
lock is on torch 2.12.1 / torchvision 0.27.1, as the `.in` files already said.

Baselines moved for main's changes only: `install.txt` loses the two fish SVM
templates (now in the default-fish add-on) and gains the RF-DETR motion-flow
pipelines and `registration_refine.py`; `pipes.json` records
`embedded_fish_svm`'s detector as the add-on's `onnx` model and adds the three
new pipelines. `baseline:fork_cv2` fails as it did before the merge (56
vendored imports in sam3, sleap-nn, detectron2 and other forks); the merge
moves no fork. Six shipped pipelines from earlier main merges still use the
pre-rename implementation names (`rename_impls.py --check`); left for a
separate change, since moving them moves `pipes.json` too.

## December 10 merge from main

`origin/main` at `f22d96013` (72 commits since `200072d26`) merged in
`fc4794387`. DEIMv2 training is `library/object_detectors/deimv2` behind
`VIAME_ENABLE_PYTORCH-DEIMV2` (off), built as a fork; its `engine` package
imports no cv2. `timed_image_filter` lives in `image_processing` and drives
lite's `average_frames` in the RF-DETR motion pipes. The SVM trainer's new
compute-from-training-data path spawns `viame run` through
`viame::run_command`, moved from the script applet into `viame_util`.
Its detector-mode default, `index_generic.svm.pipe`, ships with the generic
add-on; the SVM training examples pass in all three modes. The onnxruntime C++ libraries for mmdeploy come from NuGet
(checksum checked, `SONAME` file recreated); `viame_fetch_archive` gained
`LAYOUT`.

Not taken from main: the superbuild files, the fletch and kwiver bumps
(kwiver's two commits are the loop-closer fix already ported and Windows
`pipeline_util` bindings), `tools/database.py`, the per-module python
`__sprokit_register__` hooks, and `stabilize_many_images`' inlier
recomputation -- lite's `estimate_matches` returns the inliers, so the
stabilizer now calls that. Over a synthetic pan the 2-camera registration
pipe recovered the (-30, -20) camera offset and 4.00 px per frame. The SVM
example and project scripts stay on the file-backed index with main's
model and index arguments and the `ingest_list` stream name.
`siammask_tracker.py` had lost its imports in an earlier move; restored.

Baselines: `align_cameras` lost `max_frames` and `min_texture_score` with
main's prefilter; `timed_image_filter` and the SVM trainer's four new keys
are added to `registry.json`. 29 `pipes.json` entries follow main's
TreeLink default tracker, `svm_refiner` and `timed_image_filter`.
`baseline:fork_cv2` was failing before the merge; RF-DETR 1.13 added five
lazy cv2 imports in `rfdetr/_multiview`. They are ported on the fork's
`viame/main-lite` branch (`8ea35dd4`), which main-lite's submodule now
tracks: `viame.utilities.calibration` (new `rodrigues`, `rotation_vector`
and a Newton `undistort_points`), `viame.utilities.geometry` and
`viame.video_io.frames`, with the multiview tests moved off cv2. A branch
rather than a patch because VIAME develops this fork; each main merge now
also merges the fork's `viame/main` into `viame/main-lite` and takes that
commit for the submodule pointer. Against OpenCV 5.0: projection within
6e-13 px, undistortion 1e-15, PnP and the essential pose
more accurate under noise and outliers. `_prediction/streams.py` still
imports cv2 for live streams.

Followed on December 11 by main's next six commits (to `4df39d90b`): DIVE
at `fe137c7c`, the v0.23.7 download links, the interactive service keeping
library prints off its JSON stream, `align_cameras` warning on the removed
prefilter keys and reporting unreadable frames (lite's read raises main's
`UnreadableImageError`), and CPU builds that neither copy nor ship CUDA --
`verify_no_cuda_in_install` gates lite's cpack `create_install_package`.
Main's `fix_libsvm_symlink` call is not taken; lite has no such function.

## November 19 merge verification

The local CUDA 12.6 build at `87bd9cbd98fb` uses the existing Python 3.10
install. The main comparison build is `4047b9e25f21`. RF-DETR produced
identical CSV data rows on the same fish image in both builds. The lite
polygon kernel matched the main build on all 1,500 sampled integer polygons.
SAM3.1 detected three fish and completed a detector optimizer step. TreeLink
trained a scorer, reloaded it and followed a track across three frames.

The current sea-lion model pack omits its five background SVMs. Model-enabled
builds recover the five from a checksum-verified 2.2 MB range of the official
v2.11 pack. The five files match the comparison install byte for byte. Registering `svm`
as an alias for `svm_refiner` makes that classifier usable. SLEAP inference
runs on Python 3.10 with the branch's pinned dependencies and a wheel that
includes the model architecture and inference subpackages. Its CPU training,
export, inference and fine-tuning test also passes with telemetry disabled.

On the eight stereo checkerboard pairs both builds identified 432 corners per
camera. The lite detector verifies missing lattice links against the image,
and the subpixel kernel rejects a fit that leaves its original search window.
The fast calibration produced a stereo reprojection RMS of 0.460 pixels in
lite and 0.584 pixels in main.

The install manifest follows the upstream move from `size_measurement` to
`stereo_measurement`, the new examples and configs, and four compatibility
names for GFIT pipelines. The eight optional CUDA kernel files and seven
optional SLEAP files each have a separate expected list.

With all fork submodules populated, `baseline:fork_cv2` found 55 imports
across nine forks before the TorchVideo port and SAM3 training changes.
TorchVideo decoding and resizing now use Pillow and the lite kernels. SAM3
CPU mask dilation and positive point sampling matched the main OpenCV
reference on 102 masks. The native library's direct dependencies remain Python,
CUDA, OpenMP and system runtimes. The audit still finds 49 OpenCV imports
in eight third-party forks.

The installed query augmentation pipeline accepts the legacy
`pytorch_augmentation` process name. A boxed image produced two finite
2,048-value ResNet descriptors, and an empty detection set produced zero.
The file index also required the native CSV track descriptor reader and
writer under their original names. With those restored, `viame index add`
encoded two fish images, wrote two 1,280-value vectors and trained and
applied an ITQ hash. Both UIDs retrieved the correct stream, track and frame
history. The SVM pipeline completed with inline CSV vectors and with a
compacted NumPy index. Its regression test uses reversed UID order to check
the join and verifies the positive and negative probabilities.

The shared image stabilizer now accepts its optional matcher settings and
runs the two loop-closure methods chosen by the shipped pipeline. Across a
controlled five-frame pan it recovered translations of 0, 4.002, 8.000,
12.003 and 16.001 pixels. The main build refused that pipeline at configuration.
The fish and GFIT add-ons now install the shared ONNX model and YAML from
the checksum-verified Fast Foundation Stereo pack while retaining their own
default pipelines. The full stereo add-on was disabled in the comparison build.

All 105 discovered pipeline integration cases passed across runs of the Linux
CUDA install. The four sea-lion survey cases used a controlled three-frame pan
over a labeled photograph and a matching synthetic flight log. The two
Ollama text-query cases used a temporary loopback service with the configured
`qwen3-vl:8b` model. The per-case result and source log are in
`../build/lite-pipeline-results.tsv`. The cases check workflow outputs.
RF-DETR and the polygon samples above also have direct main comparisons.

PostgreSQL is optional and off by default. This install enables the read-only
module. It uses CppDB and its PostgreSQL driver, leaving the direct dependencies
of libviame unchanged. Main's original SVM pipeline filename, process names
and database settings work against an existing index. With main's older build explicitly selecting its registered
`svm_refiner` name, the SVM CSV data rows from PostgreSQL matched lite exactly.
The project examples use the file-backed SVM pipeline. The live database regression creates a
disposable cluster with main's schema, classifies tracks, checks descriptor
UIDs and both kinds of frame history, and trains the SVM and AdaBoost query
rankers. The CLI lists streams, reports counts and hashes either SQL arrays
or main's earlier NumPy descriptor records. DIVE's search service opened
the original SQL layout, returned both tracks, placed their descriptors in
the result layout and trained a refinement model. It left an adopted
server running and stopped a server it started. With the optional module
unloaded, the file reader and both file SVM cases passed without loading
CppDB or libpq.

On the two-frame file index, DIVE used the actual one-bit ITQ model, accepted
an image exemplar, and returned both fish with scores 0.9999985 and 0.4735399.
The layout used 1,280-dimensional descriptors and refinement trained a model.
The desktop protocol completed a clean shutdown.

The broad CTest run covered 571 unit, baseline, startup and tool cases. After
rerunning the install contract with the shared model files recorded, 569
passed, the logger file-sink test skipped, and the third-party OpenCV import
audit remained red. All 11 golden and critical cases passed. The build logs
are `lite-release-ctest.log`, `lite-assets-final-contract.log` and
`lite-final-critical-golden.log`.

The updated main branch removed KWA archive export in `de7d0779f`.
The older `4047b9e25` install still carried `filter_to_kwa.pipe`. Lite follows
updated main for that workflow.

## September 28 position

As of 2026-09-28, `main-lite` at `3f4b20863`. The measured assessment is
`lite-completion.md`; this is its summary.

- **Phases 0 to 8 and 11 are done. The dependency work is complete.** No
  VIAME library links OpenCV, VXL, Eigen, FFmpeg, zlib or kwiver:
  `libviame.so` needs libpython, CUDA, libgomp and the C and C++ runtimes,
  and nothing else. There is one configure and one `libviame`
- **Python is off `cv2` as well, which the plan did not ask for.** Nothing
  VIAME owns imports it, five vendored forks were taken off it by patch, and
  no requirements file names an imaging library. It still arrives, because
  `ultralytics`, `albumentations`, `albucore`, `mmengine` and `kwimage`
  require it
- **Phase 9 was overtaken** and is restated in its task file. Forks are
  built from submodules against `forks.lock` and patched at build time;
  VIAME's own code ships as a wheel. What is left of the phase is the 19
  submodules
- **Phase 10 is done but for the platforms**: Windows has never been built
  from this branch, macOS is not started, and the release notes are drafted
  and waiting on review
- **Phase 12 is new**: eight tasks the assessment found, none of which
  removes a dependency. The first, configuring every shipped pipeline, is
  the largest gap in the verification -- two defects of that shape were
  found on one day and no baseline could see either
- Next task: **P12-T01**, then P12-T02
- Verification: 520 unit, 14 baseline, 11 core, 10 golden and critical, 27
  tools, no failures, at `-j2`. At `-j3` on a shared machine seven unit
  tests fail under load and pass on a rerun
- The command is `ctest -L "BASELINE|UNIT|CORE" -j2`, then
  `ctest -L "GOLDEN|CRITICAL" -j1`, then `ctest -R '^tools:' -j2`
- Reference machine: local workstation, CUDA 12.6, cuDNN 9.12, Ubuntu
  (kernel 6.8), python 3.10.12, gcc default, 16 cores

### Position as recorded through 2026-09-13

Kept as written. It describes the tree part way through phases 1 and 7 and
is superseded by the section above wherever the two disagree.

- Phase: **P7 and P8 are done.** VXL, FFmpeg and Eigen are gone from kwiver,
  fletch and VIAME (P3, P4, P6), video is python on PyAV, the kwiver
  submodule is gone, OpenCV's codecs are replaced (P7-T02) and `image_kernels`
  covers the rest of what it was used for (P7-T03). Phase 8 replaced
  kwiver's infrastructure: the registry is static and `plugin_loader` is
  `registry`, python packages declare their plugins instead of importing
  them, and `viame runner --help` costs 0.39 s against 2.72 s. The one piece
  of P8 still open is the fold of the `viame_<name>` targets into a single
  `libviame`, which is entangled with phases 1 and 2
- Next task: **phase 1 is nearly done: the superbuild is deleted.** One
  configure builds VIAME. T01 to T06 are done, T07 is done but for flipping
  `VIAME_INSTALL_PYTHON_DEPS` on, and T02's remaining option removals went
  with the superbuild. What is left of the phase is T08's tail (the
  `plugins/matlab` question, open decision 4), T09 (docker and CI, which
  still reference options and projects that no longer exist) and T10 (the
  DIVE smoke test). Previously: T01, T04, T05 are done, T02 is
  nine tenths done and T07 is most of the way; the top-level CMakeLists is
  1354 lines down to 200, with `viame_options.cmake`,
  `viame_dependencies.cmake`, `viame_python_deps.cmake` and
  `viame_project.cmake` beside it, and `packages/fletch` is deleted along
  with the four options that only ever told it what to build. What proved it
  safe was building a complete VIAME into a prefix fletch had never touched
  and running it -- 151 algorithms, 101 processes, all 31 applets, and the
  only things missing were python packages. **What is left of the phase** is
  the other half of P1-T07: the `viame_python_forks` target that builds
  `packages/pytorch-libs/*`, the `python/patches/apply.py` step, and turning
  `VIAME_INSTALL_PYTHON_DEPS` on -- which upgrades 56 packages on an install
  built the old way and wants its own verification pass. When those land,
  P1-T06 deletes the superbuild and the rest of T02's option list goes with
  it
- `library/` has three OpenCV includes left, all of them waiting on a
  decision rather than on work; see "Where phase 7's OpenCV removal stands".
  `plugins/` has three: `plot_metrics`, which is a rewrite rather than a
  port, and open decision 6's two model classifiers -- plus
  `plugins/darknet`, which is P7-T08's. **`plugins/core` is clear**
- Last clean-configure build verified: 2026-09-13, after phase 1's
  restructure, in an empty `build/clean-build` with no `fletch_DIR`, no
  `OpenCV_DIR` and none of the removed options in the cache. It compiles to
  100 per cent and **no target's flags, link line or rpath names the
  reference superbuild at all**. It also found one latent bug a warm tree
  cannot: `install_egg_info` ran `setup.py egg_info --egg-base` on a
  directory nothing had created, and only worked because an earlier run had
  left it there. Before that, 2026-09-11 after P7-T06. A fresh
  `build/clean-build` configured and compiled the whole tree with **no
  errors**, which is the check a warm tree cannot give: a header that is only
  found because an old copy sits in the install prefix, or a target whose
  dependency is satisfied by a stale object, shows up here and nowhere else.
  The incremental tree is at **305 of 305** -- the jump from 29 is
  `kwiver_discover_gtests` finally labelling what it discovers, see finding
  1.20. The command is `ctest -L "BASELINE|GOLDEN|UNIT|CRITICAL|CORE"`
- **The compatibility baseline checks python algorithms' config for the
  first time.** Three separate defects, in three layers, each enough on its
  own to make a python implementation's configuration invisible to
  `registry-dump`: the pybind11 binding passed a non-copyable `config_block`
  by reference, P8-T10's lazy declarations refused to import, and
  `register_vital_algorithm` supplied a `get_default_config` that set
  nothing. `compare_registry.py` skips an entry it cannot introspect, so the
  effect was that an algorithm stopped having its keys checked **at the
  moment it was ported from C++ to python** -- 143 keys across the 24
  implementations phases 3 to 7 moved. All three are fixed, the baseline test
  runs `registry-dump --introspect`, and all 143 keys and defaults match the
  C++ originals exactly. See finding 1.35
- Reference machine: local workstation, CUDA 12.6, cuDNN 9.12, Ubuntu
  (kernel 6.8), python 3.10.12, gcc default, 16 cores

### Build arrangement until phase 1 finishes (historical)

P1-T05 landed early, so this is one configure now. What is still missing from
phase 1 is the superbuild's replacement: the `lite` checkout builds only the
VIAME project itself and takes fletch, darknet and the python environment
from an existing `main` superbuild of the same commit.

| What | Where |
|---|---|
| Source | `~/Dev/viame-lite/src` (this checkout, branch `lite`) |
| Build | `~/Dev/viame-lite/build/merged-build`, and `build/clean-build` for the from-scratch check |
| kwiver build | none: P1-T05 made kwiver a subdirectory and P5-T05 removed it entirely. `build/kwiver-build`, `build/viame-build` and `build/kwiver-cache.cmake` are dead |
| Install | `~/Dev/viame-lite/build/install` (seeded by copying the reference install) |
| Initial cache | `~/Dev/viame-lite/build/lite-cache.cmake`, mirroring every `VIAME_*` setting of the reference build |
| fletch, darknet | **fletch is deleted.** `packages/fletch` and `add_project_fletch.cmake` are gone; darknet is `third_party/darknet`. `build/clean-install` is a complete install built into a prefix fletch never touched |
| kwiver | gone since P5-T05; `library/`, `python/` and `tools/` are what it was |

```
cmake -S src -B build/merged-build -C build/lite-cache.cmake  # PATH must have nvcc
cmake --build build/merged-build -j16 && cmake --install build/merged-build
ctest --test-dir build/merged-build -L BASELINE
```

Before P1-T05 this was two configures, kwiver's first, with the flag phase 3
drove (`KWIVER_ENABLE_VXL`) in `build/kwiver-cache.cmake`. VIAME's top-level
sets every `KWIVER_ENABLE_*` itself now.

`packages/downloads` holds symlinks to the reference checkout's downloads so
that model packs are not fetched twice. The `fletch` submodule is checked out
for `CMake/FindCUDNN.cmake`, and `kwiver` is checked out and built.

## Tasks

| ID | Task | Depends | Status | Commit | Notes |
|---|---|---|---|---|---|
| **Phase 0: baseline and compatibility contract** | `phase-00-baseline.md` | | | | |
| P0-T01 | Create the `lite` branch | - | done | 2547f6cb8 | `design/` committed on the new branch |
| P0-T02 | `registry-dump` applet | P0-T01 | done | 46669f626 | `plugin_map()` is protected, so the applet goes through `plugin_manager_internal`. 58 python-registered algorithms cannot report their config (the pybind trampoline returns the non-copyable `config_block` by copy) and are recorded with an `error` field instead, so their names are covered but not their defaults. Algorithm descriptions end in a registration-ordered option list, which python import order perturbs; the writer sorts it so two runs are byte identical |
| P0-T03 | `pipe-check` applet | P0-T01 | done | bb08e75a0 | Walks the install tree (`configs/pipelines`, `configs/add-ons`, `examples`) instead of extracting the add-on zips: the build already unpacks add-on pipelines into the install, so this covers them with no zip handling. A pipe names an implementation without its interface, so resolution means "registered under some interface"; that also matches nested non-algorithm keys such as `vxl_average:type = window`, which read as unresolved. Stable, so changes are still caught |
| P0-T04 | Baseline files and compare scripts | P0-T02, P0-T03 | done | 6711a97bc | Baseline is the CUDA build only, not a GPU/CPU union: see the new P0-T06. 293 files checked, 34 failing today, which is more than the two stale names the task text expected; the failures are recorded as the baseline so a fix is noticed too |
| P0-T05 | Wire baseline checks into ctest | P0-T04 | done | a6c4a6429 | `ctest -L BASELINE` passes, 17 s for both |
| P0-T06 | Merge a CPU-build registry dump into the baseline | P0-T05 | done | this commit | **The premise does not hold, and that is the result.** The task assumed a CPU build provides a different set of names, so the baseline should become a union with each entry tagged `[gpu]`, `[cpu]` or both and `compare_registry.py` given a `--config` switch. Nothing in VIAME registers conditionally on CUDA: there is not one `#if` in any `register_algorithms.cxx` or `register_processes.cxx`, and the only CUDA macros in the tree are compile definitions inside `plugins/darknet` and the vendored `remax` extension, neither of which gates a factory. The two pipelines `configs/pipelines/CMakeLists.txt` swaps between configurations -- `common_default_descriptor` and `query_augment_image` -- differ by a single config **value**, `gpu_list` 0 against None, and name the same processes and implementations. So there is no union to record and no switch to add; a per-entry `configs` field would be machinery for a distinction that does not exist. Checked as well as read: the registry dumped with `CUDA_VISIBLE_DEVICES=` empty is **identical**, 642 registrations either way, nothing lost and nothing gained. That is now `baseline:registry:no_gpu` and `baseline:pipes:no_gpu`, two more BASELINE tests that run on every build and cost nine seconds between them. What they guard is the thing that could actually break CPU support and is invisible to the CUDA-build baseline: a registration put behind a CUDA guard, or a **python implementation whose module probes the device while importing**, which no build flag controls and which would make a CPU install quietly provide less than the baseline promises. A second build was configured and abandoned rather than forced, and why is worth recording: `VIAME_INSTALL_PREFIX` is forced equal to the install directory, and `plugins/svm` and others resolve their dependencies out of it, so a second configuration cannot be built without first replicating the whole populated prefix. That coupling is what P1's single build removes |
| **Phase 1: single build with code in place** | `phase-01-single-build.md` | | | | |
| P1-T01 | Inventory the normal-build branch | P0-T05 | done | this commit | The `else()` branch is `cmake/viame_project.cmake`, 353 lines, lifted out unchanged -- `include()` not `add_subdirectory()`, so the variable scope is what it was inside the branch, and the only edit is the indent. The top-level file is 1354 lines down to 1022, and the branch is now three lines. **The inventory, and it is mostly a list of things nobody reads.** The superbuild handed the inner configure its arguments through `FormatPassdowns`, which forwards **every cache variable whose name starts with a prefix** -- `CUDA`, `CUDNN`, `VIAME_ENABLE`, `VIAME_BUILD`, and five more. On this machine that is 399 variables, and **306 of them are read by nothing in the project build**; the great majority are `FindCUDA`'s own cache entries (`CUDA_BUILD_CUBIN`, `CUDA_HOST_COMPILATION_CPP`, each with its `-ADVANCED` twin), swept up because they begin with the right four letters. **What actually crosses the boundary, by group.** *Dependency locations:* `fletch_DIR` has two readers left -- an `if( IS_DIRECTORY )` guard at the top of the extracted branch and a line in `viame-config-install.cmake.in` -- and `OpenCV_DIR`, `kwiver_DIR` and `Darknet_DIR` have **none**: P7 took OpenCV out of the C++, P5-T05 dissolved the kwiver submodule and darknet is `third_party/` now, so three of the four handles the task text names are already dead. `VIAME_ARGS_darknet` is expanded in `add_project_viame.cmake` and set nowhere. *Superbuild-computed paths:* `VIAME_BUILD_PREFIX`, `VIAME_BUILD_INSTALL_PREFIX`, `VIAME_INSTALL_PREFIX`, `VIAME_BUILD_PLUGINS_DIR`, `VIAME_BUILD_FLETCH_DIR`, `VIAME_BUILD_KWIVER_DIR`, `VIAME_PACKAGES_DIR` -- all seven are computed in the top-level file above the branch, not passed in, so a single build keeps them by keeping those lines. *CUDA and cuDNN:* `CUDA_TOOLKIT_ROOT_DIR`, `CUDA_NVCC_EXECUTABLE`, `CUDA_VERSION`, `CUDA_ARCHITECTURES`, `CUDA_cublas_LIBRARY`, `CUDA_cublas_device_LIBRARY`, `CUDNN_ROOT_DIR`, `CUDNN_LIBRARY`, `CUDNN_LIBRARIES`, `CUDNN_INCLUDE_DIR`, `CUDNN_INCLUDE_FILE` -- eleven, every one of them read by the detection block in the top-level file that P1-T02 keeps; `CUDNN_VERSION` is passed and read by nothing. *Python:* `Python_EXECUTABLE` and `VIAME_PYTHON_VERSION` are read; `PYTHON_EXECUTABLE`, `KWIVER_PYTHON_MAJOR_VERSION` and `KWIVER_PYTHON_USE_SYS_PATH` are passed and read by nothing -- the last two were kwiver's, and kwiver is not a separate configure any more. *Other:* `BUILD_SHARED_LIBS`, `LIB_SUFFIX`, `VIAME_OPENCV_VERSION`, `VIAME_CREATE_INSTALLER`, `VIAME_FIXUP_BUNDLE`, `Matlab_ROOT_DIR` are read; `VIAME_IN_SUPERBUILD` and `SEAGIS_DIR` are not. **So the passdown list P1-T02 has to reproduce is eleven CUDA/cuDNN names, two python names, `fletch_DIR`, and the VIAME options themselves** -- and the options stop being a passdown at all in a single build, because they are declared by the one configure that reads them. |
| P1-T02 | New top-level CMakeLists and options file | P1-T01 | done | this commit | **Half done, and the half that is left is blocked on P1-T06, not on judgement.** The options are `cmake/viame_options.cmake` and the top-level file is 1354 lines down to 771. Nine of the ten `VIAME_ENABLE_*` names `lite-build-system.md` section 2 removes in P1 are gone with the code they guarded: `VIVIA`, `SEAL` and `KEYPOINT` were three separate repositories the superbuild cloned (VIVIA had been a fatal error since P3 took VXL), `TENSORFLOW` and `TENSORRT` two inference backends no shipped pipeline selects, `GDAL` and `WIN32GUI` only ever told fletch what to build, and `KWIVER` and `VIAME_PLUGINS` were "build one superbuild package without VIAME" in a tree that has no other packages -- one was already a fatal error without the other. `plugins/tensorflow`, five `add_project_*.cmake` files and the example and pipeline gating went with them. Nothing installed changed: all nine were OFF in the reference configuration, which is also why this could not have regressed the baseline and did not. **`VIAME_ENABLE_MATLAB` stays**, and that is deliberate: it is on the same list but it is also open decision 4, which `lite-plan.md` *proposes* rather than takes, and `plugins/matlab` is two working bridges rather than a build-system artefact. Every open decision so far has been the user's; this one is left for them. **What is left of T02** is the `VIAME_BUILD_*` half of the list -- `FLETCH_DIR`, `KWIVER_DIR`, `PLUGINS_DIR`, `FORCE_REBUILD`, `CORE_IMAGE_LIBS`, `PYTHON_FROM_SOURCE`, `PYTORCH_FROM_SOURCE`, `TORCHVISION_FROM_SOURCE`, `LIMIT_NINJA`, `PACKAGING_CONT` -- plus `VIAME_FIXUP_BUNDLE`, `VIAME_OPENCV_VERSION` and `VIAME_FORCE_CUDA_CSTD98`. Every one of them is read only by `add_project_fletch.cmake`, `add_project_viame.cmake` or the packaging step, so they go when the superbuild does, which is P1-T06; deleting them first would mean editing files that are about to be deleted. One divergence to record: `VIAME_PYTHON_SYMLINK` is on the removal list but P8-T08 kept it, and `cmake/viame/viame-python.cmake` reads it -- it is a live developer convenience, not superbuild machinery. **Finished.** The superbuild it was waiting on is gone, and so is nearly all of the rest of the list, most of it with the code that read it -- each option leaves a "stood here" note where it was declared. `VIAME_ENABLE_MATLAB` went with the user's decision to drop the bridges. What this last pass removed was what had outlived its readers. `VIAME_BUILD_CHECKS` gated two checks: GCC 14 is a warning now rather than a fatal error with a switch to get past it, and the python 3.6.2 check with pytorch always runs. The pytorch block in `viame_dependencies.cmake` lost its from-source branches and the `PYTORCH_MIN_GCC`, `_PYTHON_BLD`, `_CUDA_BLD` and `_CUDNN_BLD` internals only they read; the wheel python minimum and the CUDA pairings stay. The `build_cmake_*` presets, both GPU Dockerfiles and `build_server_mac.sh` still set a dozen removed names -- harmless, since CMake ignores an unread cache entry, but they told a reader the build had knobs it has not -- and those lines are gone, as are the README and building-from-source rows and the Windows tip to set `VIAME_BUILD_KWIVER_DIR`. **Kept, and why:** `VIAME_BUILD_PYTHON_FROM_SOURCE` is the working CPython recipe in `library/tpl/cpython` that the desktop preset and the Dockerfiles use, and its replacement, python-build-standalone, is P10's; `VIAME_FIXUP_BUNDLE` is the packaging step `viame_project.cmake` runs for installers and releases, also P10's. `VIAME_PYTHON_SYMLINK` is the P8-T08 divergence recorded above. The Windows build-server scripts (`build_server_windows*.cmake`, the `.bat` files, `-seagis.diff`, and `build_server_windows_seal.cmake`, a server config for a GUI that no longer exists) still name `FLETCH_DIR`, `KWIVER_DIR` and friends, and the `.bat` files derive build directories from them with `FINDSTR`; nothing on Linux can run them, so they are rewritten together in P10-T03 rather than edited blind here. Done-when met: configures, builds and installs, BASELINE, UNIT, CORE, GOLDEN and CRITICAL pass. |
| P1-T03 | `third_party/` for the small libraries | P1-T02 | done | this commit | Pulled forward out of order, because it does not need P1-T02's new top-level CMakeLists and every package that moves is one fletch stops having to build. Three done: **libsvm** (2 files), **TinyXML** (4 files) and **pybind11** (28 of 36 headers). Minimal by instruction -- only what VIAME compiles or includes, never a distribution -- and `third_party/README.md` records what was left behind in each case, because "why is this file not here" is the question a later reader has. The pybind11 set is the transitive closure of the eleven headers VIAME includes, plus every `detail/` header since two are reached only conditionally; what that drops is the whole `eigen/` subtree, for a library phase 6 removed, and four feature headers nothing includes. Proved sufficient by deleting fletch's copy from the install prefix and rebuilding clean. `find_package( pybind11 )` is gone from four CMakeLists; the `pybind11::pybind11`, `::module` and `::embed` targets are defined in `third_party/pybind11/CMakeLists.txt` instead, which is all the tree ever used -- nothing calls `pybind11_add_module`. libsvm and TinyXML are now **static and linked in**, so two shared libraries left the runtime set. libsvm had been found in the install prefix with `NO_DEFAULT_PATH`, one of the couplings that made a second build configuration impossible to configure (P0-T06). **All of it is done now.** **miniz** replaces ZLib -- measured, since the instruction was whichever is smaller: +61 KB in `libviame_core` against -121 KB of `libz.so`, and the archive APIs stripped out take miniz from 105 KB of object code to 48 KB. **darknet** is vendored **inference only**, 18 MB to 2 MB, which also removed its trainer: the trainer shelled out to the `darknet` executable and that executable is built from the 17 command line drivers nobody wanted. **GoogleTest** is fetched and built when tests are on, rather than found -- `find_package( GTest REQUIRED )` resolved through fletch's prefix and was the last thing in VIAME's own build that needed fletch. **Checked rather than claimed: VIAME now configures and generates with `fletch_DIR` pointed at a directory that does not exist.** Getting there needed the vendored statics in the export set, because `export()` names every dependency of an exported target before a generator expression can hide one, and `plugins/svm` stopped taking `<svm.h>` from the install prefix -- where fletch's copy also sits, so the vendored header with VIAME's own kernels was being shadowed by the one it replaced. **Closed in P1-T02's commit**: the note already said all of it was done, and the row had only been left open behind the out-of-order work around it. |
| P1-T04 | `viame_dependencies.cmake` | P1-T03 | done | this commit | `cmake/viame_dependencies.cmake`, and the striking thing is what is **not** in it. The task text asks for `find_package` of OpenCV, FFMPEG, Python3, ZLIB, Threads, OpenMP and optional CUDAToolkit; by the time phase 1 arrived, six of the seven were gone with the phases that removed the dependency, and fletch with them. What the file holds is the compiler check, CUDA and cuDNN detection, python detection and its version checks, the pytorch version matrix, and two optional vendor libraries. **Measured rather than asserted**: every VIAME library in a finished Linux install has exactly these `NEEDED` entries outside the tree -- `libc`, `libstdc++`, `libgcc_s`, `libm`, `libpthread`, `librt`, `libdl`, `libgomp`, `libpython3.10`, and CUDA's own when it is enabled. `libz` and `libexpat` show up under `ldd` but neither is direct: both arrive through libpython. Nothing links zlib, expat, OpenCV, FFmpeg, Eigen, Boost or Qt. The apt, dnf and brew lists in `examples/building_from_source/README.rst` were rewritten from that measurement -- they had been fletch's build-dependency list (libgtk2, libxml2, lapack, mesa, openssl, curl-devel) and are now a compiler, CMake, git, and python with headers. The one thing the task asks for that is **not** done is the docs path: the text says `docs/manual/building.md`, and the tree has `docs/manual/sections/building_from_source.rst`, which is one line including the example's README, so the README is where the lists went |
| P1-T05 | Kwiver as a subdirectory | P1-T04 | done | this commit | Pulled forward out of order: P5-T05 cannot finish without it. Only the `add_subdirectory` half of the task is done -- the superbuild path in `cmake/add_project_kwiver.cmake` is untouched, and P1-T02 to P1-T04 (new top-level CMakeLists, `third_party/` targets, `viame_dependencies.cmake`) are still todo -- so this row stays open until phase 1 proper. One `cmake` and one `make` now build kwiver, `library/`, `python/kwiver`, `plugins/` and `tools/` together; `build/merged-build` is the build tree and `build/kwiver-build` plus `build/viame-build` are no longer needed. Six changes in kwiver and four in VIAME, each of them about the difference between being the project and being a subdirectory of one. Three were not obvious. Kwiver's warning flags reach VIAME through the global `kwiver_warnings` property, so VIAME compiled with `-Werror=non-virtual-dtor` and `-Werror=zero-as-null-pointer-constant` for the first time and its own code and TinyXML's header both failed; VIAME clears the property before reading it. The python package the bindings install into came from `CMAKE_PROJECT_NAME`, so the whole `kwiver.vital` tree installed a second time as `viame.vital` and the duplicate pybind11 modules aborted the registry dump. And `version.h`, which `kwiver_configure_file` writes at build time, was being copied at configure time by P5-T02's republishing macro -- it had only ever worked because the file was left over from the previous build. 25 of 25 tests pass. **Closed in P1-T02's commit**: the half this row was waiting on went with the superbuild -- `cmake/add_project_kwiver.cmake` no longer exists, and P1-T02 to P1-T04 are done, so the one build tree is the only way kwiver is built. |
| P1-T06 | Plugins, tools, tests inside the same build | P1-T05 | done | this commit | **Done. The superbuild is deleted.** DIVE was the last thing in it, and stays exactly what it was: its own repository, carried as the `packages/dive` submodule, built from there or downloaded as a release. `cmake/viame_dive.cmake` is `add_project_dive.cmake` with one thing changed -- everything that decided *what* to do ran at configure time and is untouched; what was an `ExternalProject_Add`, which needs a superbuild to live in, is a custom command, which does not. Both paths exercised: the binary path fetched, extracted and installed DIVE, and the source path's node hunt rejected the system's node 18 as below DIVE's minimum of 22, found nvm's 24.16.0 and the npm beside it. The Electron build itself was not run -- this checkout has never populated that submodule. Deleted with the superbuild: `add_project_{viame,pytorch,python_deps,onnx}`, `common_args`, `build_package`, `installation_blacklist`, `setup_ctest`, `custom_install_viame`, and ten options that only ever steered subprojects, plus a Windows path-length check about nested build directories that are no longer nested. **The top-level `CMakeLists.txt` is 1354 lines down to 143.** The `add_subdirectory` half was done by P1-T05. The delete half is **down to one item**. Gone so far: `add_project_fletch`, `custom_install_fletch`, `add_project_{vivia,seal_tk,keypointgui,tensorflow,tensorrt}`, `linux-remove-duplicate-cvs`, `old_version_checks`, and `add_project_onnx`, whose entire body was a URL and a copy -- it is `cmake/viame_fetch_archive.cmake` now, tested against the real URL, because the onnxruntime C++ libraries are a build dependency of the mmdeploy *fork* and belong with the forks. `add_project_{python_deps,pytorch}` are superseded by `viame_python_deps.cmake` and `viame_python_forks.cmake`. **The one thing left is DIVE, and it stays where it is.** The user's call: DIVE remains its own repository, referenced as a git submodule, and is not integrated into VIAME. A submodule is exactly the non-integrated way to reference another project, so `packages/dive` and `add_project_dive.cmake` are untouched. What is left is not *whether* VIAME builds DIVE but *where from*: `add_project_dive.cmake` is an `ExternalProject_Add` and so needs a superbuild to live in. Moving it to an `add_custom_command` in the project build, keeping both its paths -- the prebuilt fetch and the node/npm Electron build from the submodule -- is the last thing between here and deleting the superbuild. It is 312 lines, 230 of them the node hunt and the Electron build, and it cannot be verified on a machine with no node toolchain, so it wants its own pass. When it moves, the superbuild branch, `common_args`, `add_project_viame`, `build_package`, `setup_ctest`, `installation_blacklist` and `custom_install_viame` go with it, and the `VIAME_BUILD_*` half of T02's option list with them |
| P1-T07 | Python dependency step | P1-T06 | done | this commit |  **The rest of it landed.** `cmake/viame_python_forks.cmake` builds each enabled package in `packages/pytorch-libs` with `pip wheel --no-build-isolation --no-deps` and installs it `--no-deps` -- reusing `custom_build_python_dep.cmake` rather than reimplementing its source-hash guard, which for mmcv is twenty minutes against nothing. Two forks stop being built and neither is a loss: `packages/python-utils/pyav`'s patched `setup.py` exists to build PyAV against a specific FFmpeg directory, which was fletch's, and P4 already moved VIAME to the `av` wheel that carries its own; `torchvision` carries no VIAME patch and the torch index publishes a matching `+cuXXX` build. `python/patches/apply.py` carries the three post-install edits `custom_install_viame.cmake` made -- `torch.load`'s `weights_only` default and ubelt's removal of `ensure_unicode` -- and unlike `ReplaceStringInFile`, which substituted in silence, it reports what it did and **fails when a patch matches nothing and its result is not already there**. Checked both ways: seven already in place on the working install, and a synthetic tree where the packages have moved on fails with the file named. **Not verified end to end**: this checkout has never populated the `packages/pytorch-libs` submodules -- it uses the reference build's installed forks -- so the fork target is checked by its generated command rather than by a run; it says so clearly when a submodule is empty and the option is on. **What is left**: flipping `VIAME_INSTALL_PYTHON_DEPS` on, which upgrades 56 packages on an install built the old way.`python/requirements/{base,cuda12,cuda13,cpu,forks,learn,colmap,test}.in` and their locks, plus `cmake/viame_python_deps.cmake`. The design's `sam.in` and `stereo.in` are not there: what those options add is `huggingface_hub`, `safetensors` and `timm`, three small packages that three of the five options needing them turn on by default, so they are in `base.in` instead of two files that would each have held the same three lines. **What the lock is worth, measured**: of 185 locked packages, **56 are pinned to a different version** than the one pip happened to choose when the working install was built -- two builds of the same commit a month apart did not agree, and there was no file to diff. **`forks.in` is the part the task text points at and the part that was actually wrong.** `packages/pytorch-libs/*` are source builds and the superbuild installed each one's wheel *without* `--no-deps`, so pip resolved its requirements freely; the list is taken from each fork's own metadata (`pip show`) rather than from reading a setup.py. **Three of the five exclusions are one bug**: `ultralytics` requires `opencv-python`, `albumentations` and `mmengine` require `opencv-python-headless`, `pylabel` requires `opencv-python`, and each installs a `cv2` into the same directory as VIAME's contrib wheel -- which is what `linux-remove-duplicate-cvs.cmake` existed to paper over. `lite-install-size.md` section 4's two checks were done before excluding `triton` and `decord`: nothing in VIAME or in any submodule this build compiles imports `decord`, and sam3's only `triton` use is an EDT kernel already guarded with an OpenCV CPU fallback. **A side effect worth having**: the locks drop 28 packages that are in the install by accident -- `peft`, `accelerate`, `open-clip-torch`, `fairscale`, `polygraphy`, `xmltodict`, and `pylabel`, which drags a twenty-package Jupyter notebook widget stack behind it. Not one is imported or required by anything; `motmetrics` was the only one of the set VIAME actually uses and it is declared now. **Not done**: `VIAME_INSTALL_PYTHON_DEPS` defaults OFF rather than ON, because the first run upgrades those 56 packages and that wants its own verification pass rather than arriving as a side effect of the next `make` -- the command it generates is verified with `pip --dry-run`. The `viame_python_forks` target and the `python/patches/apply.py` step are still the superbuild's, so P1-T06 cannot delete it yet **Done.** What was left -- the fork build had never been run end to end, because this checkout's `packages/pytorch-libs` submodules were never populated -- the Docker image did: it checks out every fork and builds all thirteen from source, installs each one `--no-deps` with what it needs from `forks.lock`, and the install that comes out has mmcv with its compiled ops, sam2 with its CUDA extension, and none of the packages the exclusions keep out. Three bugs in the step surfaced there and are fixed: conditions of more than one word were always false, the wheels were installed with dependency resolution, and the forks got no build environment (P10-T05, lite-findings 2.14). |
| P1-T08 | Remove dead trees and submodules | P1-T07 | done | this commit | **cv2 is a wheel, and fletch has no users left.** `add_project_python_deps.cmake` had deliberately omitted `opencv-python-headless` because fletch's OpenCV build installs a `cv2` module *and* two fake `opencv_python*.dist-info` directories so pip believes the wheel is already there -- with `linux-remove-duplicate-cvs.cmake` deleting the real wheel if anyone installed one. Both are gone and the wheel is in the basic dependency list, unpinned. **contrib, and latest, both on evidence.** Measured against every `cv2.` symbol VIAME's python names, 218 of them: the contrib wheel is missing exactly the same five as the 4.9.0 build it replaces, all OpenCV 2 spellings in code that cannot reach them; the plain wheel is missing those five plus `ximgproc` (WLS disparity) and `xfeatures2d`. And 5.0.0.93's golden failures are a strict **subset** of 4.14.0.94's -- 4.14 additionally breaks `ocv_enhancer:saturation_1_20` and three filter pipelines -- so the most recent is also the better one. **What it cost, measured.** Every numeric difference from OpenCV 4.9 to 5.0 is in the last bits: fundamental matrices 1.0e-15, homographies 1.7e-7, SIFT keypoints 3.1e-5 (one float32 ULP), calibration intrinsics about 1e-6 relative, and one SIFT feature in 124 moving far enough to fall out of an exact set match. Eleven golden cases carry a tolerance now, each at the measured magnitude with the reason beside it, and the calibrations still pass `check_calibration_truth` untouched -- they are compared against the rig the views were *rendered* through, so the calibration is as correct as it was and only written to different digits. **What is genuinely lost is SURF.** No `opencv-python*` wheel is built with `OPENCV_ENABLE_NONFREE`, so `xfeatures2d.SURF_create` raises "this algorithm is patented and is excluded". `ocv_SURF` stays registered and says so, pointing at `ocv_SIFT`; its two unit tests and seven golden cases skip when cv2 has no SURF rather than being deleted, so a site that builds its own OpenCV still runs them. |  **Started out of order, for the eight submodules the P1-T02 option removals left with no reader.** `packages/{vivia,seal-tk,tensorrt,tensorflow-libs/models,itk-modules/*}` and `packages/pytorch-libs/{torch2rt,mmdet-to-tensorrt}` are gone from `.gitmodules` and the tree, with the last two branches of `add_project_pytorch.cmake` that named them and the two keypoint-GUI launcher scripts in `examples/registration_and_mosaicing`. `git grep` finds no reference to any of them outside `RELEASE_NOTES.md`, the Windows MSI staging scripts that P1-T08 also deletes, and one false positive -- `plugins/onnx/fast_foundation_stereo.py` names "tensorrt" as an *onnxruntime backend*, which is a runtime choice rather than the deleted submodule. **The rest of T08 waits on T07**: `packages/fletch` cannot go while cv2 comes from it, and `plugins/matlab` waits on open decision 4, which this task's own text says to take as removal -- worth noting that `lite-plan.md` still calls it a proposal, so the two documents disagree and the user should settle it  **The install blacklist turned out not to be needed.** `lite-install-size.md` section 3 rows 1 and 7 -- 434 MB of static `.a` archives in `lib/`, plus `bin/postgres`, the sqlite CLI and the GeographicLib and libtiff tools -- were to be suppressed by a blacklist in `cmake/viame_install.cmake`. Measured on the finished install instead: of the 70 `.a` files in `lib/`, **66 are not installed by VIAME at all**. They are fletch's, left in a prefix VIAME shares with it, and `make install` only ever adds -- finding 1.30 again. VIAME installs four, 12 MB between them, all `third_party/`, and installs none of the named binaries. The 449 MB is already gone because fletch is, and a blacklist now would only delete our own vendored archives; whether those are worth installing is a P10 packaging question, not a size one. `git submodule status` lists 19 -- dive, pyav and seventeen under `pytorch-libs` -- which is shorter than the done-when asks for, since kwiver and darknet are not submodules any more. |
| P1-T09 | Docker and CI for the single build | P1-T08 | done | this commit | **Done.** Both workflows were broken by the superbuild's removal: each keyed a cache on `sha256sum cmake/add_project_fletch.cmake`, a hard failure once the file went, while the `find packages/fletch` beside it had `2>/dev/null` and quietly yielded an empty hash instead. `build-ci.yml` is 450 lines down to 163 -- three staged caches and five sequential `--target` builds become configure, build, install, test, with ccache for what is worth caching, a Windows job of the same shape, and a job that resolves every lock and checks the exclusions hold. `build-release.yml` is 953 down to 579: its three Linux jobs -- Stage 1 (fletch), budgeted eight hours, Stage 2 (pytorch), Stage 3 (kwiver + viame) -- existed because fletch alone did not fit in a runner's time limit, and `build_server_rocky.sh` already did the whole build in one go, so the three stage scripts are deleted. **Verified as far as a machine without GitHub Actions can**: the Linux job's exact sequence was run locally into a throwaway prefix, and 409 of 409 UNIT and CORE tests pass on a build whose python came only from the committed locks. That run also corrected the job -- `-L BASELINE` cannot pass on a reduced-option build, because the baseline is the contract for the **full** option set and lists what pytorch and onnx register, so it fails `baseline:registry` and `baseline:pipes` by construction. The release build runs the full set, which is where that contract belongs |
| P1-T10 | DIVE smoke test | P1-T08 | done | this commit | Smoke run headlessly, as P5-T07 ran it and as the user approved on 2026-09-17: each of P1-T10's four actions driven the way DIVE drives it, against the installed prefix with `setup_viame.sh` sourced, over the nine-frame fish sequence in `tests/pipelines/pipelines_test_data`. **Detect** -- `detector_default_fish_no_motion.pipe`, 30 detections of class `fish` across 9 frames (P5-T07 recorded 31). **Track** -- `tracker_generic_proposals.pipe`, 11 track rows in 2 tracks, exactly what P5-T07 recorded. **Score** -- `viame score --iou 0.5` against `labels/fish/fish_1_seq_detections.csv`: TP 11, FP 19, FN 0, precision 0.3667, recall 1.0000, AP@50 1.0000, against P5-T07's 0.35 / 1.00 / 1.00 -- recall and AP@50 identical, and the precision difference is the arithmetic of one fewer detection (11/30 against 11/31). **Train** -- `viame train -c train_detector_netharn_cfrnn.conf --timeout 420`: 16 epochs, loss falling 2.037 to 0.082, a model deployed. It then died in the *evaluation* after training, on `cv2.error: OpenCV(5.0.0) putText (-215) img.depth() == CV_8U` through kwimage's `draw_text_on_image` -- an incompatibility between `opencv-contrib-python-headless==5.0.0.93` and `kwimage==0.11.6`, entirely inside site-packages, which the renames do not touch and which the CRITICAL suite cannot see because its training test asserts only that training starts (`TRAINING_TIMEOUT = 120`, `timeout_is_success=True`). Recorded as lite-findings 2.25; it gates nothing here because training itself succeeded and P5-T07's own standard was 'starts, loss falls, stops'. The applet list reconciles too: 32 against the baseline's 35, the difference being three applets recorded in `removed.json` (`database`, `pipe-config`, `pipe-to-dot`) with the 18 upstream renames accounting for the changed names. **No DIVE code was touched and `packages/dive` was not initialised.** |
| **Phase 2: functional library layout** | `phase-02-library-layout.md` | | | | |
| P2-T01 | CMake helpers (kwiver-backed) | P1-T10 | done | | The helper family is `cmake/viame/viame-*.cmake`, written in P8-T08 rather than as `cmake/viame_macros.cmake`; `viame_add_python_package` added here, and static registration is `viame_register_statically` rather than a dynamic module |
| P2-T02 | Generate the file map | P2-T01 | done | | `apply_file_map.py` (git mv, include rewriting, export-macro retargeting) and `check_file_map.py`, which compares the map against lite-library-layout.md §3 -- it found 50 files the generated map had put somewhere the plan does not; the document won |
| P2-T03 | Skeleton `library/` with empty targets | P2-T02 | done | | `library/utilities` created first; `segmentation`, `training` and `evaluation` were created by the moves that filled them -- P2-T05, P2-T07 and P2-T07 -- rather than as empty targets ahead of them, and `library/CMakeLists.txt` adds every functional directory. Superseded in form, met in substance: the tree has no empty library left to add |
| P2-T04 | Move `utilities`, `video_io`, `file_io` | P2-T03 | done | | `utilities`, `video_io` and `file_io` moved, one at a time with a build and a test between. Three of `plugins/core`'s helpers went further down than lite-library-layout.md §3 first put them: `convert_polygons_to_mask` and `utilities_segmentation` are the polygon-and-mask geometry the CSV readers run and are `image_kernels` now (which is why that target stopped being INTERFACE), and `utilities_target_clfr` is shared by four siblings and is `utilities`. The document's own DAG rule -- a library needing a sibling's helper moves the helper down -- decided all three; §3 was updated to match |
| P2-T05 | Move `image_processing`, `object_detectors`, `classifiers`, `segmentation` | P2-T04 | done | c0f58eaa6 | `plugins/core`, `plugins/opencv` and `plugins/onnx` done for all four destinations -- onnx as gated subpackages (`object_detectors/onnx`, `classifiers/onnx`) so a build without ONNX neither installs nor declares them. `plugins/pytorch`'s detectors, classifiers and segmenters went the same way, one subpackage per `VIAME_ENABLE_PYTORCH-*` option (`object_detectors/mmdet`, `segmentation/sam3`, ...) through a new `CONDITION` on `viame_add_python_package`, each declaring what it installs -- which also declares maskcut, remax, litdet, detectron2 and sleap for the first time, since `viame.pytorch` only listed what the build that generated it had enabled. `utilities.py` is `object_detectors/base.py`; `detectron2/` and the remax example files were deleted as the document says. Done-when met: build clean, BASELINE and CRITICAL pass; the windowed merge's golden evidence is the eleven byte-identical recordings. Left for P2-T07: the windowed trainer, still two implementations, which moves with `library/training`. The two windowed chippers are one implementation registered as `windowed` with `ocv_windowed` an alias -- eleven golden recordings of both were byte-identical before the merge and the survivor replays them -- and the registry learned real aliases to carry it (`PLUGIN_ALIAS_OF`, `register_alias`, `registry-dump`'s `aliases`). `windowed_utils` went down to `image_kernels`. The windowed trainer waits for `library/training`. `package_declares` now counts an empty declaration as declaring; testing it for truth sent emptied packages to the legacy scanner, which imported pre-move modules still in the install prefix |
| P2-T06 | Move `object_trackers`, `descriptors`, `measurement` | P2-T05 | done | | `plugins/core`'s trackers moved: the five track processes and the python ByteTrack, OC-SORT, homography IOU and tube-IoU trackers. `plugins/pytorch`'s trackers too, as gated subpackages -- `object_trackers/pytorch` (BoT-SORT, DeepSORT, MOTR, SRNN with `srnn/`), `siammask` and `mdnet` each with their vendored tree nested as a subpackage so P9's wheels are one import change, and `sam3`; MDNet is declared for the first time. `descriptors` moved (core's algorithms, processes, IQR session and model; pytorch's torchvision as a gated subpackage). `measurement` moved for `plugins/core` and `plugins/opencv`: the stereo measurement utilities, both pairings and both measurement processes under their own names (opencv's files `ocv_`-prefixed), refinement, calibration from tracks, the `_measurement` bindings as `viame.measurement._measurement`, and the interactive stereo, curved measurement, survey metadata and opencv stereo python. `apply_file_map.py` now resolves a header name two sources share by where the includer was written, and names include guards from the destination file. The pytorch stereo modules moved too, as `measurement/{stereo,dino,torchvision}` and `measurement/minima_loftr`; onnx, colmap and seagis measurement are P2-T08's. `test_pair_stereo_detections.cxx` and `test_measurement_utilities.cxx` are `tests/library/measurement`. The shared tracker code the task names: `object_trackers/common/kalman.py` replaces four copies of the Kalman filter (ByteTrack, OC-SORT, DeepSORT, BoT-SORT), recorded before the change and byte-identical across all four, held to that recording by `tests/library/object_trackers/test_kalman.py`; `common/track_state.py` replaces the three identical ByteTrack-family `TrackState`s, and DeepSORT's, a different lifecycle, stays its own. `reid_data.py` for the trainers is P2-T07's, with them. Done-when met: build clean, BASELINE and CRITICAL pass, the new tracker unit test passes, and `test_pair_stereo_detections.cxx` is relocated and passing. `viame_core` no longer links libpython: the stereo pairing that needed it left with this task. Superseded: `measurement`, and the three merges the task names -- stereo pairing core+opencv (the core copies are now the larger, so which is the superset has to be established by golden evidence rather than assumed), `measure_objects` with `measure_using_stereo`, and the DB and CSV descriptor processes. None of the three survives contact with the tree as it is now. (1) `pair_stereo_detections` (core) and `ocv_pair_stereo_detections` share no config key but `calibration_file`: core has 22 (feature matching, homography filtering, head/tail points) and image/track-set ports, opencv has 4 and detection-set outputs. (2) `compute_measurements` (core, 7 shipped pipelines) and `measure_using_stereo` (opencv, 4) share only `calibration_file` and the two track-set ports; each has seven to ten keys and ports the other lacks. (3) core's `pair_stereo_tracks` is not a process at all but the `stereo_track_pairer` helper that opencv's `pair_stereo_tracks` process, both measurement processes and seagis already call. So both implementations of (1) and (2) move as themselves, under their own registered names, and (3) moves once; merging any of them would break a registered contract that shipped pipelines use. That last one is moot: the cppdb `*_db` processes were removed before phase 2 and are in `removed.json`, so there is no second backend to share a class with. The svm descriptor pieces -- `process_query_process`, `iqr_session_svm.h` -- move with the rest of `plugins/svm` in P2-T08, which is the task that names svm and whose files split across three libraries |
| P2-T07 | Move `training`, `evaluation`, `examples`, `tools` links | P2-T06 | done | | `library/training` is `viame_training`: the adaptive detector and tracker trainers, `utilities_training` and `train_supervisor` -- `plugins/claude` had nothing else, so it is gone -- with the python ByteTrack, OC-SORT and frame-difference trainers, `tracker_param_search` and `training_data` as the `viame.training` package, and every `viame.core.*` reference to them rewritten. `training` links `sprokit_pipeline` and `kwiver_adapter` publicly: `utilities_training.h` hands out an `embedded_pipeline`, and the DAG has `training` above `pipeline_framework`. `library/evaluation` is `viame_evaluation` (`evaluate_models`). `filter_frame`, `filter_frame_index` and `image_to_image_set` were not training at all but generic frame plumbing, so they went to `pipeline_framework/processes`, which empties `viame_processes_core`. `tools/` links `viame_training` and `viame_evaluation` instead of `viame_claude`. The matlab template went with the `VIAME_ENABLE_MATLAB` flags, as decided. Install manifest re-recorded: the headers under `viame/training` and `viame/evaluation`, the three process headers under `pipeline_framework/processes`, and the python under `viame/training` are new; `libviame_claude`, `libviame_processes_core` and the `viame/core` copies are gone. The windowed trainers are one: `library/training/windowed_trainer`, registered as `windowed` with `ocv_windowed` an alias. The new `training` golden group recorded both copies first -- chip pixels by digest, and the manifests of boxes and categories -- over twelve variants covering every mode, black padding, background chip sampling and the overlap threshold, and they were identical in eleven. The twelfth, `adaptive` on each copy's own defaults, showed the one difference: `original_to_chip_size` defaulted to true in core and false in opencv. The survivor is the opencv copy, moved onto the `image_kernels` helpers, because its thirty-one parameters are what the registry baseline and the three shipped `adaptive` training configs that leave the flag unset depend on, and no config selects `windowed`; so `windowed:adaptive` is a declared divergence and `adaptive_chip_size` records the old default spelled out. It keeps opencv's empty-chip guard, and `update_model` still writes `ocv_windowed` keys into the generated pipeline. `plugins/core` is gone, and `plugins/opencv` has no library left, only the stereo demo scripts P2-T08 deletes. `sam2_refiner` still imported `viame.core.segmentation_utils`, and `test_sam3` ran `viame.core.interactive_segmentation`; both name `viame.segmentation` now. DIVE's desktop client starts `python -m viame.core.interactive_service`, at the commit `packages/dive` pins and on its main branch, and that module has been `viame.segmentation.interactive_service` since P2-T05: `viame.core` is kept as a package holding only a forwarder to it, tested by `unit:segmentation:dive_service_path`, until DIVE names the new path. `viame train --help` and `viame score --help` print their full usage from the moved libraries; `train` exits 1 after it, as upstream has since 2020 (`df0800e431`) and nothing tests, so that is left alone. `plugins/pytorch` is gone, and a trainer now lives beside the inference routine it trains rather than in `training`. The trainers first went to `library/training` as section 3 said, one gated subpackage per option; the user asked whether training belonged beside inference instead, and it does: a backend's trainer, launcher and onnx exporter share its option, dependencies and release with its detector, classifier or tracker, and the split had put the same gate on two subpackages, spread SAM3 over three libraries and left the vendored netharn and learn trees above the detectors that import them. So the detector trainers, launchers and exporters are in `object_detectors/<backend>` (netharn's vendored tree nested as `netharn/netharn`, as P2-T06 nested SiamMask's and MDNet's; learn's packages beside the remax tree, only `cutler`, `tokencut` and `mmdet` installed as before), the tracker trainers in `object_trackers` and `object_trackers/{pytorch,siammask}`, SAM3's in `segmentation/sam3`, SLEAP's and netharn's classifier exporter in `classifiers`. The helpers they share went to the library all of their users are in: `training_data` and `tracker_param_search` to `object_trackers`, `kwcoco_train_detector` to `object_detectors`; `frame_diff_trainer` sits with the three-frame motion detector. `training` keeps the backend-independent framework -- adaptive and windowed trainers, `utilities_training`, `train_supervisor` -- and `export`, the `convert_to_onnx` process plus the darknet exporter until darknet moves in P2-T08. The layout document says this now, with the reason, and section 3 sends the svm and vertex-ai trainers beside their classifier and detector too. Each subpackage declares what its option installs; litdet, detectron2, sleap and the learn trainers were never declared and still are not. `reid_data.py` replaces the byte-identical `_frame_bounds`, `ReIDDataset` and `PKSampler` the BoT-SORT and DeepSORT trainers each carried. The exporters' package `__init__.py` imported all four exporters and was never installed; it is not reproduced. `test_sleap_keypoints` had failed since P2-T05 moved `sleap_refiner` -- registered only with `VIAME_ENABLE_PYTORCH-SLEAP`, so nothing ran it -- and passes again, 24 and 1 skipped as before. `check_file_map.py` now resolves a name given with a directory -- `onnx_exporters/yolomit_to_onnx` -- against that path under the plugin; it took the basename and looked only directly in the plugin directory, so such names were counted as having no file and their destinations went unchecked. `netharn_peer_probe`, `rfdetr_multipolygon` and `netharn_rfdetr_training` read trainer and vendored-tree sources by path and are repointed at `library/`. The install manifest was re-recorded: 187 python paths moved, plus `reid_data.py` and `rf_detr_to_onnx.py`, which was never installed before and now installs with the RF-DETR subpackage it belongs to. `plugins/examples` and `plugins/templates` are `library/examples`, beside the sprokit process template and example processes P5 put there: the hello world detector and filter as `viame_examples`, registered through `register_algorithm` now, their python processes as `viame.examples`, and the algorithm templates whole in `templates/{cxx,python}` -- the task text's place, not the map's flattened one, which would have dropped the template CMakeLists, READMEs and registration a user copies. The templates are rewritten for the current helpers: the C++ detector declares itself with `PLUGGABLE_IMPL` and registers with `register_algorithm`, which it could not before for want of `plugin_name()`; the python detector imports `kwiver.vital` rather than the stale `vital.algo`, uses `BoundingBoxD`, and is declared in a template `__init__.py`. Both were checked instantiated -- the C++ compiles against the install, the python imports, declares, configures and detects -- and neither is built. `plugins/examples/README.txt` is `README_algorithms.txt`, corrected where it described `algorithm_factory_manager`, pimpl, OpenCV and `../core/`. The README, the example pipeline document and `viame-python.cmake` point at the new paths. `examples/object_detector_training` still told users to run `python -m viame.pytorch.sleap_launcher`; it names `viame.classifiers.sleap` now. The install prefix only gains files, and it held eight that named modules P2 moved and that no build installs any more -- `database.py`, `detect_prior_coverage.py`, `convert_cam.py`, `convert_cam_format.py`, `reconstruct_3d.py` and the sea-lion registration pipes -- so they were deleted. Done-when met: build and BASELINE pass, CRITICAL and GOLDEN pass, `viame train --help` and `viame score --help` print their usage. |
| P2-T08 | Move remaining plugins and delete `plugins/` | P2-T07 | done | | `plugins/` does not exist. `onnx`'s stereo tools are `measurement/onnx` and `colmap` is `image_processing/colmap` (the registration process) and `measurement/colmap` (structure from motion), gated subpackages as the pytorch backends are, each declaring what its option installs; in a subpackage `fast_foundation_stereo` needs no `onnx_` prefix. `svm` follows darknet's pattern -- `viame_classifiers_svm` for the refiner and detector trainer, and `viame_processes_classifiers_svm` and `viame_processes_descriptors_svm` for the training and query processes, split because they are two libraries' and one plugin cannot live in both -- with the registered names unchanged. `seagis` is measurement's, linking `viame_measurement`: it linked `viame_core` and included `../core`, both gone, so it could not have configured with the option on since P2-T06. `vertex-ai`'s REST client is a gated `viame_vertex_ai` in `utilities`, its two processes are `object_detectors`', its Flask container application is `tools/vertex_ai` -- its modules import each other by bare name, and they had installed as `viame/vertex-ai`, which no import can name -- and `VIAME_ENABLE_VERTEX_AI` is declared, which it never was. Neither seagis (a licensed header is required even for the mock) nor vertex-ai (no OpenSSL or cpp-httplib here, and `VIAME_HTTPLIB_INCLUDE_DIR` is set nowhere) can be configured on this machine, so their moves are unbuilt; they keep their target names so that nothing but locations changed. The opencv stereo demos went, as section 4 says, with the two size-measurement README sections and `gmm_standalone_tool.sh` that ran them, and the unregistered `MeasureProcess`. `removed.json` records `pytorch_augmentation` and `mdnet_tracker`, the process names shipped pipes name and nothing registers. The compatibility packages are one mechanism rather than hand-written re-exports: `viame.core`, `viame.pytorch`, `viame.opencv`, `viame.onnx` and `viame.colmap` each install an alias table generated from the file map by `design/scripts/build_compat_aliases.py` -- 139 aliases, the vendored netharn and learn trees one each -- into a meta-path finder, `utilities/module_aliases.py`, that returns the moved module itself (one class, not two), gives `python -m` the moved code, and resolves an aliased package's submodules ahead of the path finder. Every module the five packages installed before P2-T04 is covered but the deleted demos; `viame.core._measurement` is an explicit entry, being compiled. DIVE's `viame.core.interactive_service` is one alias now, replacing the forwarder, and `unit:utilities:module_aliases` checks every alias against the tree. The first alias specs carried no location, and `python -m` through an old name left `sys.argv[0]` empty -- argparse builds its program name from it -- which `unit:segmentation:dive_service_path` caught; an alias spec carries the moved module's origin now. Registration stays with the libraries: the compatibility packages declare nothing and are not in the discovery list. The `setup_viame.sh` `SPROKIT_PYTHON_MODULES` bullet was already done differently: P8 replaced the variable with discovery's built-in package list and `VIAME_PYTHON_PLUGINS`, and the list names the new packages. `git grep -l "plugins/" -- CMakeLists.txt cmake library tools` is empty: 98 provenance comments were reworded, and two were not comments -- the roi-align fork built from `plugins/pytorch/mdnet`, gone since P2-T06, and `tools/` still added `plugins/core` as an include directory. `plugins/CMakeLists.txt` also generated empty `viame.arrows` and `viame.processes` packages that nothing imports; they are gone with it. The install manifest was re-recorded: 24 paths gone and 29 new, all of them the moves above, the renamed svm libraries and headers, and the compatibility tables. The viame_csv, dive and other libraries' namespaces are still `viame::core` in places; the task does not name that, and phase 8 owns namespaces. The from-scratch check first stopped at configure: `build/lite-cache.cmake`, which is meant to mirror merged-build, left `VIAME_INSTALL_PYTHON_DEPS` at its default ON -- so the mmcv fork, whose submodule this checkout never checked out, was fatal -- and still set `VIAME_BUILD_DIVE_FROM_SOURCE` ON from the reference build. Both are OFF there now, as they are in merged-build, and no other VIAME setting differs. Done-when met: `plugins/` gone; a fresh `build/clean-build` configured through `lite-cache.cmake` compiled and installed into `build/clean-install` with no errors; BASELINE, CRITICAL, GOLDEN and unit tests pass on the incremental tree; the grep is empty. |
| P2-T09 | Relocate tests | P2-T08 | done | | Unit tests live beside the code they test, in `library/<dir>/tests`, and each library adds its own `tests/` behind `VIAME_ENABLE_TESTS` -- which is why `enable_testing()` and the pytest helper are set up before `library/` is added now. That is `tests/plugins/*`, as the task says, and `tests/library/*` too: lite-build-system.md section 9 puts unit tests in `library/<dir>/tests`, and moving only the plugin tests would have left a dozen libraries under the other convention. `tests/` keeps baseline, startup, golden, tools, examples and pipelines; golden and startup were not in the task's list, but the golden recordings are read across libraries, so they stay together, and `golden_json.h`, the one header C++ tests use to read them, is `tests/golden`'s. The pytest helper is `viame_add_test`, as section 9 names it; the kwiver instance helper that held that name, called only by the never-configured kwiver python test trees, is `viame_add_test_instance`. The core plugin's tests went to their libraries -- file_io, image_kernels, utilities, object_trackers, measurement, evaluation, training, descriptors -- linked exactly as before, and its gtests are named `test-viame-<name>` like the rest rather than `viame_core`, after checking no suite and case collide; the pytorch plugin's went to object_detectors, object_trackers, segmentation and classifiers, named `unit:<lib>:<name>` or `integration:<lib>:<name>` with their labels kept. Nothing outside the test directories named a test, CI included. Three python tests located things by depth or by the old layout and are repointed: `test_sam3` found `tests/common` two levels up, `test_model_wrap` put `../../../library/utilities` on its path, and `test_alignment_core` fell back to `plugins/core`; and six that came from `tests/library` -- the two video readers, python types, the Hough detector, the OpenCV features and YAML tests -- joined `"..", "..", "golden"` and `"baseline"`, which from `tests/library/<dir>` reached `tests/` and from `library/<dir>/tests` reached `library/`; the first run after the move caught four of them. The header installs of `algorithm_framework`, `core_types` and `pipeline_framework` copy their directories with `FILES_MATCHING`, which still creates every subdirectory, so the new `tests/` appeared in the install manifest as empty directories; they exclude `tests` now and the manifest is unchanged. Done-when met: `ctest -N` is 633, as it was before the move, and BASELINE, UNIT, CORE, GOLDEN and CRITICAL pass. |
| P2-T10 | Docs and DIVE smoke | P2-T09 | done | this commit | The smoke half is done -- see P1-T10 for the evidence, run headlessly against this install. Smoke run headlessly, as P5-T07 ran it and as the user approved on 2026-09-17: each of P1-T10's four actions driven the way DIVE drives it, against the installed prefix with `setup_viame.sh` sourced, over the nine-frame fish sequence in `tests/pipelines/pipelines_test_data`. **Detect** -- `detector_default_fish_no_motion.pipe`, 30 detections of class `fish` across 9 frames (P5-T07 recorded 31). **Track** -- `tracker_generic_proposals.pipe`, 11 track rows in 2 tracks, exactly what P5-T07 recorded. **Score** -- `viame score --iou 0.5` against `labels/fish/fish_1_seq_detections.csv`: TP 11, FP 19, FN 0, precision 0.3667, recall 1.0000, AP@50 1.0000, against P5-T07's 0.35 / 1.00 / 1.00 -- recall and AP@50 identical, and the precision difference is the arithmetic of one fewer detection (11/30 against 11/31). **Train** -- `viame train -c train_detector_netharn_cfrnn.conf --timeout 420`: 16 epochs, loss falling 2.037 to 0.082, a model deployed. It then died in the *evaluation* after training, on `cv2.error: OpenCV(5.0.0) putText (-215) img.depth() == CV_8U` through kwimage's `draw_text_on_image` -- an incompatibility between `opencv-contrib-python-headless==5.0.0.93` and `kwimage==0.11.6`, entirely inside site-packages, which the renames do not touch and which the CRITICAL suite cannot see because its training test asserts only that training starts (`TRAINING_TIMEOUT = 120`, `timeout_is_success=True`). Recorded as lite-findings 2.25; it gates nothing here because training itself succeeded and P5-T07's own standard was 'starts, loss falls, stops'. The applet list reconciles too: 32 against the baseline's 35, the difference being three applets recorded in `removed.json` (`database`, `pipe-config`, `pipe-to-dot`) with the 18 upstream renames accounting for the changed names. **No DIVE code was touched and `packages/dive` was not initialised.** |
| **Phase 3: drop VXL** | `phase-03-drop-vxl.md` | | | | |
| P3-T01 | Record VXL golden outputs | P0-T05 | done | 4b46563ba | Dependency changed from P2-T10 by the ordering decision. Recorded through the kwiver python bindings rather than through pipelines, which gives the exact array for every dtype instead of a re-encoded image; whole-pipeline recordings run the shipped `train_aug_*` pipelines, the only shipped pipelines that both use a vxl filter and write images |
| P3-T02 | `image_kernels` v1 kernels | P0-T05 | done | 1205fc963 | Lands in `plugins/image_kernels` for now; phase 2 moves it to `library/image_kernels`. This commit carries the kernels the conversion, threshold and averaging filters need; the morphology, colour histogram, blur and white balance kernels land with P3-T04 and P3-T05, so each kernel arrives with the golden that checks it. Reproducing VXL exactly turned up two behaviours worth knowing: `vil_math_mean_over_planes` accumulates in the pixel type, so two uint8 planes of 100 and 200 average to 22, and the windowed averager subtracts the *newest* buffered frame rather than the oldest, so a full window is not a sliding mean. Both are pinned by unit tests |
| P3-T03 | `convert_image` (alias `vxl_convert_image`) | P3-T01, P3-T02 | done | 22eec3036 | Registered as `convert_image` only: the alias waits for P3-T10 to build kwiver with `KWIVER_ENABLE_VXL=OFF`, since `arrows/vxl` holds the name until then. Equivalence is checked instead by replaying every recorded `vxl_convert_image` case against `convert_image`, driven by the new `REPLACEMENTS` map in `tests/golden/cases.py`; all 14 variants match bit for bit on all three input types. `pending.json` does not exist yet, so nothing was removed from it |
| P3-T04 | `average_frames`, `threshold`, `morphology`, `color_commonality` | P3-T03 | done | a4069a51a | New names only, aliases still wait for VXL to be off. Two kernels added to `image_kernels`: binary morphology and the colour commonality histogram. The structuring element and the morphology border rule were measured from the running implementation rather than read out of VXL sources, which is how the disk radius rule (strict `i*i + j*j < r*r`, so radius 1 is one pixel and 2 is a 3x3 square) and the border rule (the element is clipped, so eroding an all-true image leaves it all true) were pinned. `vil_threshold_above` turned out to be `>=`, not `>`: caught by the golden replay on the one input that has pixels exactly at the threshold, after a unit test had asserted the wrong rule. Two recorded paths are deliberate divergences, both uninitialised in VXL and unused by pipelines: `color_commonality` grid mode (tile regions built with corners in the wrong order) and `threshold` percentile on a multi-plane image |
| P3-T05 | `white_balance`, `vxl_enhancer`, `format_images_srm` | P3-T04 | done | 4ce488d49, 3e6c2bb0e | VIAME's own code is now VXL free and `plugins/vxl` is deleted. Deviations, all following the "used, nothing extra" rule: `vxl_white_balancing` was 682 lines of VXL-specific code with zero pipeline uses, so it went to `removed.json` rather than being ported. `vxl_enhancer` became an alias of `ocv_enhancer` after finding the two were already the same code at runtime: `plugins/vxl` and `plugins/opencv` each defined `viame::enhance_images` with identical mangled symbols, so the loader bound one definition for both factories and which one won depended on plugin load order. They matched on all 15 recorded cases. Two extra VXL users the plan does not mention were found and ported: `format_images_srm` (needed a bilinear resample kernel) and `convert_polys_to_mask`, which the VIAME CSV readers use for `poly_to_mask` and which used vgl polygon scan conversion; its `VIAME_ENABLE_VXL` guards are gone so the feature keeps working |
| P3-T06 | `core` image_io and unreferenced vxl names | P3-T05 | done | dfe480070 | Task text corrected first: aliasing `vxl` to `ocv` would have dropped all five config keys and changed `force_byte` and `auto_stretch`, which 56 pipelines depend on. `core` keeps the keys and reproduces all 18 recorded cases. Fifteen unreferenced registrations went to `removed.json` |
| P3-T07 | Switch VXL off and delete its sources | P3-T06 | done | 99ec1955b, 244755658 | VXL is off in kwiver, fletch and VIAME, and the `vxl_*` names are aliases of the in-house implementations. All 84 golden cases pass with VXL absent, including all 9 whole-pipeline recordings bit for bit. `kw_archive_writer` is removed on the user's decision on open decision 3; `filter_to_kwa.pipe` existed only to write one and is deleted, and five indexing and query pipelines dropped the side output, which is the whole of the deliberate `pipes.json` regeneration (the other 34 files differ only in exception message text, which embeds absolute source paths and which `compare_pipes.py` does not compare). `vidl_ffmpeg` is a second registration of kwiver's `ffmpeg` reader, as `lite-removals.md` section 3 says it should be; the six config keys the two do not share are in the new `pending.json`, the mechanism `phase-01` defines for a contract knowingly relaxed between phases, and section 3.1 folds them into the phase 4 PyAV reader. The flip exposed two defects, both fixed: the new algorithms had `PLUGGABLE_VARIABLES` and friends spelled out separately, copied from the `plugins/vxl` header that had the ODR clash, and that spelling omits `get_configuration`, so a partial config from a pipe file threw on the first unset key; and the pipeline golden runner inherited an environment that importing the kwiver python package had rewritten, adding the reference install to `LD_LIBRARY_PATH`, so it now sources the install itself |
| P3-T12 | `vidl_ffmpeg` video_input bridge | P3-T02 | dropped | | Added by P3-T07, then dropped: writing a C++ wrapper was inventing an implementation the plan does not have and phase 4 would delete. `lite-removals.md` section 3 already treats `vidl_ffmpeg` as an older name for the `ffmpeg` reader and section 3.1 folds its keys into the phase 4 PyAV reader, so P3 registers the alias and `pending.json` carries the gap. The recording of what the VXL reader did with each key, taken while it still existed, is committed as `tests/golden/video/manifest.json` for P4-T01 |
| P3-T08 | Migrate pipeline files to new names | P3-T07 | done | 8642ff6bc | `design/scripts/rename_impls.py`, 407 substitutions over 79 files in `configs/` and `examples/`; add-ons are left alone and keep resolving through the aliases, which is what the aliases are for. Every pipeline keeps its status; the only baseline changes are the renamed implementations and the config key paths that embed an implementation name. `pending.json` is not deleted as the task text says: it holds the `vidl_ffmpeg` keys phase 4 restores rather than the VXL names phase 1 would have put there |
| P3-T09 | (conditional) `kw_archive_writer` without VXL | P3-T07; only if open decision 3 = keep | skipped (decision 3 = drop) | | The user settled open decision 3: the KWA format is no longer needed |
| P3-T10 | Build kwiver locally so `VIAME_ENABLE_VXL` reaches it | P3-T02 | done | 0e97eb1a0 | Added by P3-T03; blocks P3-T06 and P3-T07. Only needed because phases 1 and 2 are deferred and this tree had been reusing the reference superbuild's kwiver; the flag itself was already wired. Built from the submodule pin, 64d8306. Building instead from the neighbouring checkout's working tree, which is 4 commits ahead, moved 13 `perform_query` and `handle_descriptor_request` entries and failed `baseline:registry` -- the check doing its job. The lite tree builds what its own submodule pins, and BASELINE and GOLDEN pass unchanged against the locally built kwiver |
| P3-T11 | `close_loops_homography_guided` and its polygon overlap | P3-T02 | done | 3f5201a2a | Added by P3-T10's usage scan: `lite-removals.md` §1 misses this name, which `common_image_stabilizer.pipe` really does select. Registered as `homography_guided`. Its only VXL use was `compute_homography_overlap`, reimplemented as convex polygon clipping and A/B'd against the VXL routine over 52 homographies to within 1e-9 |
| **Phase 4: drop FFmpeg** | `phase-04-drop-ffmpeg.md` | | | | |
| P4-T01 | Record video golden data and benchmark baseline | P3-T08 | done | 8122fea83 | `pipelines_test_data` ships no video at all, so three clips were generated from the committed image fixtures and committed: 8 bit h264, 10 bit h264 and variable frame rate. The 10 bit one decodes to `uint16`, which is the behaviour `lite-removals.md` section 3.1 asks the PyAV reader to keep, and the VFR one has genuinely uneven frame gaps, so a reader that derives timestamps from the frame number fails it. Recorded from the C++ `ffmpeg` reader, which is what phase 4 replaces. The 1080p throughput clip is built at record time rather than committed |
| P4-T02 | PyAV `video_input` | P4-T01 | done | df125cce8, 5281cfcfa | Functionally exact: frame counts, numbering, dtypes and pixel digests match the recording on all three clips, and timestamps match on the constant rate ones. Two things had to be matched rather than assumed. The conversion goes through a libavfilter graph carrying the swscale flags from `arrows/ffmpeg/ffmpeg_convert_image.cxx` (`full_chroma_int+full_chroma_inp+accurate_rnd+bitexact+neighbor`, `out_range=full`); PyAV's `to_ndarray` defaults differ from the C++ reader by up to 3 counts on nearly every pixel. Timestamps are relative to the first frame and rounded to whole microseconds, taken from the frame's own time base because filters rescale it. Two residual differences: variable frame rate timestamps can differ by one container tick, because the C++ reader used libavcodec's `best_effort_timestamp` and PyAV does not expose it, and throughput, which was 46 per cent of the C++ reader until the cause was found: vital stores images planar, so handing `Image` an interleaved numpy array drops out of `copy_from`'s memcpy path onto a per pixel walk, 14 ms a frame at 1080p against 0.5 for a memcpy. The filter chain now emits planar RGB and the planes are assembled in vital's own layout, giving 82.4 fps against 99.1, or 83 per cent, past the task's 60 per cent gate |
| P4-T03 | PyAV `video_output` | P4-T02 | done | 1b28b1118 | Encoder output is identical: writing the same 30 frames through the C++ arrow and through this one gives 29 of 30 byte identical packets and decoded pixels that match exactly, the odd packet being the parameter sets, which the arrow wrote in band and PyAV puts in the container's global header. Three things had to be matched rather than assumed. `lite-removals.md` section 3.2 names the config keys `codec`, `bit_rate` and `frame_rate`; the registered ones are `codec_name`, `bitrate` and `frame_rate_num`/`_den`, and those are what `registry.json` holds a replacement to, so the registered spellings are kept and section 3.2 is the summary that drifted. The same section gives the default codec as h264, where the arrow's priority order picks H.265 first for every container VIAME writes, so this writer does too. And PyAV gives a new stream a default bit rate, which puts x264 and x265 into average bit rate mode where the arrow got their constant quality default, so the field is set from the config unconditionally, zero included. Along the way: the arrow loses the last frame of every video it writes. It muxed packets with no duration, so the mp4 muxer derived each sample's duration from the next sample's decode time and gave the final one zero; the track then ends before its last sample and every decoder trims it. `filter_to_video.pipe` over six frames writes five. Recorded as the golden with the fix spelled out per field in `tests/golden/test_video.py`, since the recording is of the defect. The writer is registered as `pyav`; it takes the `ffmpeg` name in P4-T05, which also has to fix `video_output_process` (see the note added to that task). P4-T02 was to add `av` to the requirements and did not: the wheel was reaching the install only as a transitive requirement of `pytorchvideo`, so a CPU build would have had no video at all. Declared in `add_project_python_deps.cmake` until phase 1 makes the lock files |
| P4-T04 | `ffmpeg_cli` fallback reader | P4-T02 | done | e45c5485a | Exact, and on the one clip the PyAV reader could not match exactly it is closer: the CLI reader reproduces all three recorded clips' frame counts, pixel digests and timestamps to the microsecond, `clip_vfr.mp4` included, because `showinfo` reports the presentation time after the same heuristic the C++ reader used, which PyAV does not expose. Seeking is exact too, so the precision the task allowed to be documented as reduced is not: `-ss` before `-i` with `-copyts` decodes to the frame asked for and keeps the original timestamps. Three things had to be got right. The raw output path defaults to a constant frame rate and duplicates frames to fill a variable rate source, turning the 30 frames of `clip_vfr.mp4` into 34, so `-fps_mode passthrough` (FFmpeg 5.0 or newer) is set. Pixels come out as `gbrp` rather than the `rgb24` section 3.3 asks for, because vital stores images planar and the interleaved layout costs a per pixel walk. And presentation times arrive on stderr while frames arrive on stdout, so stderr is read on its own thread; leaving it unread fills its buffer and stalls the decode. `use_cli` on the PyAV reader forces this path, and it is taken automatically when `import av` fails, which is checked in a child process with `av` blocked from the import machinery rather than by uninstalling it. Also fixed in both readers while writing the tests: seeking before any frame had been read took the timestamp origin from the frame seeked to, so every time afterwards was measured from there rather than from the start of the video. `imageio-ffmpeg` is declared alongside `av` |
| P4-T05 | Switch FFmpeg off | P4-T03, P4-T04 | done | 77c87fe2d | FFmpeg is off in kwiver and fletch, the `VIAME_ENABLE_FFMPEG*` options are gone, and nothing kwiver or VIAME installs links `libav*`; the only libraries that still do are FFmpeg's own and VXL's `libvidl`, both left in the install by the reference build this one is seeded from. `ffmpeg` and `vidl_ffmpeg` are the PyAV reader and `ffmpeg` the PyAV writer, each as a trivial subclass, because a python implementation is discovered by class and so an alias cannot be a second registration of one class the way the C++ ones are. The keys took the most care. The PyAV reader now carries all twelve of the C++ reader's and all six of vidl's with their recorded defaults, which empties `pending.json`; `approximate` and `time_source` are honoured rather than merely accepted, the latter for `start_at_0`, `current` and `none`, which is every value any shipped config uses. Worth knowing for later phases: `registry-dump` cannot introspect a python implementation's config, so `compare_registry.py` silently stops checking the keys of any name that becomes python. The contract for these names is held by a unit test against `registry.json` instead, and every later phase that moves a C++ implementation to python needs the same. `video_input/ffmpeg_clip` and `image_io/ffmpeg` had no users and go to `removed.json`. `video_output_process` was passing a null `video_settings` whenever `WITH_FFMPEG` was undefined, which would have left the writer with no geometry or frame rate; it uses `vital::simple_video_settings` now and that directory no longer links FFmpeg at all. `tools/add_segmentations.py` was shelling out to the ffmpeg binary fletch installed, and now finds the `imageio-ffmpeg` one. The DIVE smoke test the task asks for needs the GUI and was not run; the transcode pipelines, which are what DIVE's video export drives, pass, as do `filter_to_video` and the CRITICAL examples |
| **Phase 5: import the kwiver subset** | `phase-05-import-kwiver.md` | | | | |
| P5-T01 | Reachability list | P4-T05 | done | 886ba83e2 | 902 files, 157857 lines, in `design/lite-kwiver-files.txt`; the task expected roughly 120k to 150k. The script scans `plugins/` as well as `library/` and `tools/`, because phases 1 and 2 are deferred and most of VIAME is still there. Every directory the sanity list says must be absent was reached, and none of them by an include: each was reached only through its own registration file, because `registry.json` records names those arrows register. `apply_child_klv` and `update_klv` (arrows/klv), `derive_corner_points` (arrows/geocalc), `cuda` (arrows/cuda), `template` (sprokit's worked example) and `file_transport_send` (sprokit/processes/transport) have no user anywhere in the shipped pipelines, configs or VIAME's own code, and each was the single reason its directory was reached, so they go to `removed.json` the way the unused vxl registrations did. `arrows/serialize` was reached by a false match: the applet named `json` matched `arrows/serialize/json/algo/register_algorithms.cxx`, so names are now looked up only in the registration file for their own kind. Two things the closure cannot see. Processes are registered by type rather than by a quoted name, so `sprokit/processes/core` was missed until the script also matched `<name>_process`; without that fix the list had no processes in it at all, which is most of what VIAME runs. And kwiversys is absent because its headers are `.h.in` templates configured into the build directory, so nothing in the source tree resolves an include of them; it is used, and the whole directory moves to `third_party/` as the layout says. `arrows/klv`, `arrows/geocalc`, `arrows/cuda` and `sprokit/processes/transport` are still built here; turning them off belongs with the copy in P5-T02 and after |
| P5-T02 | Copy `vital` into `core_types` and `algorithm_framework` | P5-T01 | done | 080b61004, fbbb40937 | Landed on the second attempt, with kwiver's vital deleted rather than duplicated. The first attempt followed the task text -- copy vital, point VIAME at the copy, leave kwiver building its own -- and every `kwiver runner` process then aborted in `__run_exit_handlers` with a double free, eight times out of eight; taking the copied library out of the install stopped it, three times out of three. Identical code and identical guards are why it built and ran at all, but the static state is not shared and two sets of it do not survive teardown. So the whole of kwiver moved onto the copy in one step: 957 sources had their includes rewritten from `vital/` to `viame/`, 442 files were deleted from `packages/kwiver/vital`, and the ten vital library targets keep their names and their split but are built from `library/core_types` and `library/algorithm_framework`. Each of their CMakeLists rebases kwiver's own file list onto the imported tree and reports at configure time which files did not come across, so the difference from upstream is visible rather than silent. Five things the closure could not see, each found by a compile or a link error. cereal is vendored whole rather than file by file, with the rapidjson it ships left inside it; splitting it as the plan had it would mean patching a vendored library. Twenty-three more files came across, among them the two algorithm interfaces only VIAME's python implements -- nothing includes their headers, so no closure over includes can reach them, and the script now carries them explicitly. The `vital.algo` bindings are generated by castxml from those headers, so the generator's input directory moves with them while the include paths it writes do not, which used to be the same string. And the tree this build takes fletch from also holds an older kwiver's headers, which now shadow the imported ones, so that prefix is off the include path and the two plugins that needed a header from it name it themselves. `arrows/klv`, `arrows/geocalc` and `arrows/cuda` are off, P5-T01 having removed the only registrations they had; the klv applet goes with them. The python bindings stay in kwiver until P5-T05, because two `kwiver.vital.types` extension modules in one interpreter is a pybind11 duplicate-registration error. `library/core_types` is 27684 lines and `library/algorithm_framework` 30480, before P5-T06 prunes |
| P5-T03 | Copy sprokit into `pipeline_framework` | P5-T02 | done | 488f2eeac | 119 files: the pipeline engine, the `.pipe` parser and bakery, the schedulers, the runner, `pipe-config` and `pipe-to-dot` applets, the input and output adapters, the type traits, and `downsample_process`. Kwiver's copies deleted in the same change, as vital's were, and 336 sources had their includes rewritten. Whole directories this time rather than the reachability subset: these are complete libraries that kwiver builds as units, and registration by type is invisible to a closure over includes, so taking the subset would have lost most of it. `sprokit/processes/core` is the one place a subset is taken, and only `downsample_process`; the rest goes to the functional libraries in P5-T04. `pipeline` and `pipeline_util` flatten into one directory, sharing no file name, and `kwiver_type_traits.h` is `type_traits.h` there. Two things vital's move did not need: the adapters and the generic processes include `kwiver_type_traits.h` by bare name, reached through a directory on kwiver's include path rather than a path of its own, so the rewriter now carries the bare names that moved; and four more generated export headers needed republishing under the viame prefix. `sprokit/processes/transport` is not built, P5-T01 having removed the only one of its processes this build registered. 28159 lines |
| P5-T04 | Copy used arrows and processes into functional dirs | P5-T03 | done | ac0aa151b, and this commit | Landed as six commits, one per destination, each built and tested before the next. `arrows/core`, `arrows/ocv`, `arrows/mvg` and `sprokit/processes/core` are all gone, along with the two arrow applet directories and `sprokit/processes/examples/process_template`. Four things the task text did not anticipate. The arrows/core estimate of "5 used registrations" was low: `common_image_stabilizer.pipe` is shipped, two other pipelines include it, and it pulls in the whole feature tracking chain -- `track_features:core`, `homography_guided` matching, `filtered` detection, `nonmax` filtering and two loop closers -- so twelve came across rather than five, and all of them to `image_processing` alongside the ocv SIFT and SURF the same pipe selects. `arrows/ocv`'s cv::Mat bridge had no row in the layout table because the finished tree has no such code; sixty-four files include it, it could not stay in kwiver and it must not go in `image_kernels`, so it is `library/opencv_bridge`, marked transitional and deleted by P7 (finding 1.12). Anything left in kwiver that then needed a VIAME library had to move with it, which is why the process template is in `library/examples` now (finding 1.11). And VIAME's own build never set `KWIVER_OPENCV_VERSION_MAJOR`, which the imported bridge branches on, so the top-level CMakeLists sets it the way kwiver did. Nine removals recorded beyond the arrow registrations: the two mesh algorithms and the five kwiver applets, each dead for a reason the entry gives. 25 of 25 tests pass |
| P5-T05 | Remove the kwiver submodule | P5-T04 | done | this commit | `packages/kwiver` is gone. It took nine commits, each built and tested. The python package to `python/kwiver`, the arrows and the unbuilt process directories deleted, kwiversys to `third_party/` (where an unused byte-identical copy had sat since P5-T02, which is what open question 2.3's "two copies" was), vital's plugin and test-interface directories to `library/algorithm_framework`, sprokit's example processes and `thread_pool` scheduler to `library/`, kwiver's macro library to `cmake/kwiver_compat`, the tool runner to `tools/`, and finally the CMake itself: `library/pipeline_framework` builds sprokit, `library/algorithm_framework` and `library/core_types` build vital, `python/` builds the bindings and `cmake/kwiver_compat/kwiver_settings.cmake` holds what kwiver's top-level did for them. `viame-config.cmake` in `lib/cmake/viame` replaces kwiver's config package, keeping the `kwiver::` namespace so an out-of-tree plugin that linked `kwiver::vital` still does; `examples/plugin_creation` builds against it, which meant porting it to the current algorithm API -- it had been written against `algorithm_impl<>` and `algorithm_factory.h`, which kwiver 2 replaced, so it had not compiled in a long time. Four things only the move revealed: `viame_lite_rebase` had been dropping forty-eight files silently, which the literal lists now do not; python extension modules cannot be linked with `-Wl,--no-undefined`, which VIAME sets and kwiver did not; `viame_image_kernels` had to join the export set once VIAME had one of its own; and `kwiver-install-utils` reads its destination out of a variable named for kwiver. The superbuild's kwiver ExternalProject is deleted and VIVIA and SEAL depend on `viame` instead -- that path is not exercised here and phase 1 rewrites it. 25 of 25 tests pass |
| P5-T06 | Prune unused `vital` code by compile | P5-T05 | done | this commit | `library/core_types` is 26477 lines in 136 files (was 27684 in 147) and `library/algorithm_framework` 25665 in 221 (was 31172 in 285); `library/pipeline_framework` is untouched at 28461. Three passes. Twenty-one `algo` interfaces with no implementation left anywhere -- their implementations went with the vxl, ffmpeg, mvg and ocv removals of phases 3 to 5 -- and their python bindings, which drop themselves when the header is gone. Then the headers a closure over `#include` from everything outside the two directories never reaches: six core types (ground control points, mesh and tiled-image containers, the metadata streams) and eleven framework files (the thread pool and its three backends, hex_dump, simple_stats, applet_config, config_validation, the camera-map, landmark-map and track-set IO, config_camera_helpers, pluggable_macro_testing and test_interface.h). And the CMake for dependencies that are gone: the twenty-three `kwiver-depends-*` files, kwiver's setup scripts and dashboard scripts, its config package templates, and the FFmpeg, log4cxx and PROJ finders, which came off the list `viame-config.cmake` puts on a consumer's module path. One thing the closure gets wrong in both directions and has to be checked by hand: a header used only by a compiled sibling `.cxx` looks unreached (`class_map.txx`, `math_constants.h`), and a bare `#include "x.h"` resolved through `-I` is invisible unless the resolver guesses by basename (`camera_io.h`, which three VIAME plugins include that way). Of finding 2.5's eleven over-kept `ocv` and `core` implementations only one turned out to be safely removable, `filter_tracks:core`; the rest are nested algorithms of something kept, or the only implementation their interface has. 25 of 25 tests pass |
| P5-T07 | DIVE smoke and docs | P5-T06 | done | this commit | Smoke run headlessly rather than through DIVE's GUI, which cannot be driven from here: each of P1-T10's four actions was run the way DIVE runs it, against the installed prefix with `setup_viame.sh` sourced. Open an image folder and detect -- `kwiver runner detector_default_fish_no_motion.pipe` over the nine-frame fish sequence, 31 detections written. Track -- `tracker_generic_proposals.pipe`, 11 track rows. Train -- `viame train -c train_detector_netharn_cfrnn.conf`, 16 epochs in seven minutes with the loss falling, stopped at the timeout the way the CRITICAL test does. Score -- `viame score` against the ground truth CSV, precision 0.35 recall 1.00 AP@50 1.00 over 9 frames. The applet list `viame help` prints matches the baseline. Two things the smoke found rather than the test suite: `lib/kwiver/plugins` still held five plugin `.so` files from before P5-T05, one of which made the loader warn about a duplicate `config_explorer` factory on every invocation (finding 1.9 again); and `docs/manual` had an orphaned `core_types.rst` including a path inside the deleted submodule. The manual's toctree loses its link to KWIVER's arrows, which no longer exist, and says why the other two stay |
| **Phase 6: drop Eigen** | `phase-06-drop-eigen.md` | | | | |
| P6-T01 | Inventory Eigen usage | P5-T07 | done | this commit | `design/lite-eigen-uses.txt`. 243 lines under `library/` and `tools/` name Eigen, in 41 files: 229 are a type alias or a declaration, nine are a decomposition, four are a map, block or cast idiom, one is arithmetic. That undercounts the port, because vital's math typedefs are Eigen types under other names -- `vector_3d`, `matrix_3x3d`, `rotation_d`, `covariance_2d` -- and a line using one depends on Eigen's operators without saying so. Counting those, 96 files across `library/`, `plugins/` and `tools/` are in scope and 847 lines name a typedef; `plugins/pytorch/learn` is excluded, since the python packages vendored there carry their own Eigen and become wheels in phase 9. The member functions those files call on a math type are the specification for `core_types/math`, and there are fourteen of them: dot, transpose, inverse, setZero, setIdentity, normalized, normalize, norm, squaredNorm, determinant, cross, head, block, hnormalized -- plus the operators and the four decompositions. Nothing reaches for a sparse type, a solver, a geometry module beyond Quaternion, AngleAxis and AlignedBox, or an expression template that is not a block or a cast |
| P6-T02 | `core_types/math` library | P6-T01 | done | this commit | `library/core_types/math`: `vector.h`, `matrix.h` with `matrix_detail.h` for the closed-form determinant and inverse at two, three and four, `dynamic_matrix.h`, `decomp.h` and `quaternion.h`. Header-only, column-major like Eigen so that `data()` hands the same bytes to numpy and OpenCV, and no expression templates: the largest vector VIAME has is four elements, so the copies are four doubles and the aliasing questions an expression template exists to answer do not arise. `decomp.h` is one-sided Jacobi for the SVD, cyclic Jacobi for symmetric eigenvectors, plus Cholesky and a least-squares solve through the SVD -- nine lines of VIAME wanted a decomposition and those four answer all of them. `tests/golden/math/eigen.json` holds 380 cases recorded from Eigen by `record_from_eigen.cxx`, which is deliberately not built: Eigen is the thing being removed, so a target needing it would have to be deleted in the same change that makes the recording worth having. `ctest -R viame:math` is seven tests and passes; the recording says the two agree and the identities checked alongside it -- `A*inverse(A) == I`, `U diag(s) V^T == A`, `A v == lambda v`, `L L^T == A`, orthogonality and unit determinant of a rotation -- say the answer is right. Worst absolute disagreement with Eigen across the whole set, measured before the recording was frozen: 2.3e-13 for the matrix work, 2.6e-14 for the quaternions |
| P6-T03 | Port `core_types` off Eigen | P6-T02 | done | this commit | `git grep Eigen:: -- library` is empty. Two headers had to be written that P6-T02 did not anticipate: `math/aligned_box.h`, because `bounding_box` is an `Eigen::AlignedBox` under another name, and `math/dynamic_vector.h`, because `camera_intrinsics::dist_coeffs` is a `VectorXd`. `core_types/casters.h` replaces `pybind11/eigen.h` in 36 binding sources -- a `vector_< N, T >` casts to a 1-D numpy array of N and a `matrix_< R, C, T >` to a 2-D one, and a load accepts (N,), (N,1) or (1,N) the way pybind11's Eigen caster did. What did not survive mechanically was the expression idioms: `.array()` became `cwisePlus`/`cwiseMin`/`cwiseMax`, an assignable block (`v.head( 2 ) = ...`, `m.row( i ) = ...`) became a named element or a `set_row`, `computeInverseWithCheck` became a determinant test and an `inverse()`, and `ldlt().solve()` and `colPivHouseholderQr().solve()` both became `solve()`, since every one of them is square and the factorisation was never the point. `library/core_types/{vector,matrix}.h` stay as two-line shims so that the 847 lines naming a typedef did not have to move |
| P6-T04 | Port `algorithm_framework`, `pipeline_framework`, `utilities`, `file_io` | P6-T03 | done | this commit | Fell out of P6-T03 rather than being a task of its own: these directories reach Eigen only through headers `core_types` publishes, so porting `core_types` ported them. The one file with work of its own was `algorithm_framework/io/eigen_io.h`, which keeps its name and moved from `namespace Eigen` to `namespace kwiver::vital` -- it holds the throwing `operator>>` and the cereal `serialize` for the math types, and the plain `operator>>` came out of `math/vector.h` and `math/matrix.h` so that there is one of each. `config_block`'s Eigen conversions the task text expects do not exist in this tree |
| P6-T05 | Port `measurement` and `object_trackers` | P6-T04 | done | this commit | `library/measurement/triangulate.cxx` is the only real work: two `Eigen::JacobiSVD` over dynamic matrices became `jacobi_svd`, the `Array3d` arithmetic became plain vector arithmetic with `cwiseMin`/`cwiseMax`, and `M.colPivHouseholderQr().solve( v )` became `M.solve( v )` (M is 3x3 and full rank whenever there are two non-parallel rays). **The task text's python move was not needed.** It asks for `calibrate_cameras_from_tracks_process` and `optimize_stereo_cameras` to move their numeric optimisation into python on scipy `least_squares`; nothing in this tree uses Ceres, and both of those reach Eigen only for type spellings -- the numerics are OpenCV's `stereoCalibrate` and `calibrateCamera`. Moving them would have been a rewrite phase 6 has no reason to ask for. If they should move it is for a different reason, and belongs in phase 7 or later. **This row shipped a defect, and it is the largest of the project so far.** `Triangulate_DLT` assigns its four rows with `design_matrix.row( n ) = ...` and `camera_perspective` builds its 3x4 matrices with `P.block< 3, 3 >( 0, 0 ) = R`. Eigen returns writable proxies from `row()` and `block()`; `core_types/math` returns **values**, and assigning to a value compiles -- it copy-assigns to a temporary which is then destroyed. So `pose_matrix()` returned a zero matrix and the DLT design matrix was zero, and **every stereo measurement VIAME computed on this branch came out zero**, against 361.14 mm on the reference build. `similarity_::matrix()` was a third, setting its corner to 1 and leaving the rotation and translation blank. Fixed under P7-T06, where the measurement golden that would have caught it finally exists. The lasting change is the guard rather than the ten call sites: `matrix_` and `vector_` now ref-qualify their assignment operators, so assigning to a temporary is a compile error -- which found `similarity.cxx` by itself on the first rebuild. Finding 1.20 |
| P6-T06 | Port the rest and delete Eigen | P6-T05 | done | this commit | Eigen is gone from VIAME's build: no `find_package( Eigen3 )`, no `Eigen3::Eigen`, none in the installed config package, and `fletch_ENABLE_Eigen` is OFF -- the only other thing in the enabled fletch set that wanted it was OpenCV's optional `WITH_EIGEN` interop. There is no `third_party/eigen` to delete; Eigen came from fletch. Two things the task text did not foresee. First, the remaining users are in `plugins/`, not in the `library/` names the text uses: those are phase 2's layout and phase 2 is deferred, so P6-T04 to P6-T06 read against a tree that does not exist yet -- nine files under `plugins/core` and `plugins/opencv` were the actual work. Second, **`opencv2/core/eigen.hpp` had to go in the same change.** It is guarded on `EIGEN_WORLD_VERSION` and `#error`s when Eigen's headers have not been included first, so it cannot outlive Eigen even by one commit. `library/opencv_bridge/matrix.h` replaces its `cv2eigen` and `eigen2cv` with `mat_to_matrix`, `matrix_to_mat`, `mat_to_vector` and `vector_to_mat`, which throw on a shape mismatch where OpenCV's asserted. That is P7-T04's territory brought forward |
| **Phase 7: drop OpenCV from the C++ build** | `phase-07-drop-opencv.md` | | | | |
| P7-T01 | Inventory and golden recording | P5-T07 | done | this commit | `design/lite-opencv-uses.txt`: 96 files include `opencv2/`, 52 of them under `plugins/opencv` alone -- `plugins/` is in scope because phase 2 has not moved those directories yet, so most of what phase 7's task text describes still lives there. Per file, the section 2 areas and the `cv::` names; then two tables the per-file list cannot give you, the 36 registered algorithm names OpenCV backs and the 23 processes, each resolved back to the class that defines it. Resolved by preprocessing every `register_algorithms.cxx` with its own target's include paths, because most of them register through a macro and reading the source unexpanded gets it wrong; cross-checked against `viame registry-dump`. Three recordings, 63 cases in all. `codecs` is 18 containers through the `ocv` image_io -- PNG 8 and 16 bit gray, RGB and RGBA, JPEG at 4:2:0 and 4:4:4, BMP, TIFF stripped at 8 and 16 bit uncompressed, LZW and PackBits, and one tiled TIFF -- plus a write-then-read round trip per extension, which is what records BMP losing 16 bit gray on the way out. `calib` is `viame::read_stereo_rig` on five committed calibration sources and `cv::FileStorage` on five documents, as JSON, compared exactly. `opencv` is 16 image_filter cases, four split_image, two detect_motion, four detector cases recorded as detections rather than pixels, and seven whole pipelines; its own three fixtures (circles, a heat map, a BG Bayer mosaic) exist because the VXL fixtures are gradients and bars, which say nothing about a detector. `design/scripts/{expand_registry.sh,ocv_backed.py,ocv_procs.py,opencv_inventory.py}` regenerate the inventory, so it can be re-derived rather than trusted. Two things had to be fixed to record any of it. `test_golden.py` skipped by implementation name alone, so a `vxl` bundle_adjust removed in P5-T04 had silently turned off the twelve `vxl` image_io cases since phase 3 -- see finding 1.16. And `pipeline_runner` treated an unchanged input as the only kind of input, so the six shipped filter pipelines that connect `input.file_name` to the writer and overwrite their input in place looked like pipelines that wrote nothing. The recordings also pin what each implementation **refuses**, which no output comparison could catch. One refusal turned out not to be one: `ocv_random_hue_shift` throws on a single channel image only when its trigger draw fires, about half the time -- finding 1.10 |
| P7-T02 | Codecs | P7-T01 | done | this commit | `third_party/stb` (stb_image v2.30, stb_image_write v1.16, pinned to one commit with digests) plus `library/video_io/codecs`: `image_codec.{h,cxx}` as the front door and `tiff.{h,cxx}`, which is in house because stb has never done TIFF and VIAME's data is full of it. The TIFF reader covers the baseline subset -- strips, contiguous samples, 8 and 16 bit, 1, 3 and 4 samples, uncompressed, LZW and PackBits, with the horizontal differencing predictor -- and writes uncompressed strips. `core_image_io` decodes through it and is registered as `core` with `vxl` and now `ocv` aliased to it; `arrows/ocv`'s `image_io` is deleted. Anything the codecs decline goes to `pil`, a new python image_io on Pillow: a tiled TIFF, a 32 bit one, a WebP. The recording is what made this checkable and what caught three things a self-consistent implementation would have got wrong. OpenCV **saturates** when narrowing 16 bit to 8 for a container that cannot hold it -- not a shift, not a rescale. A gray BMP is palettised 8 bit, and stb writes 24 bit BGR, so a gray image round tripped through stb comes back three planes; `encode_gray_bmp` writes the palettised one. And stb expands any palette to RGB on read, so a gray BMP decodes to three planes unless the palette is inspected first. All twenty containers now decode identically to OpenCV -- exactly for every lossless one, max 3 counts for JPEG against a tolerance of 8 -- and the write-then-read round trips agree for PNG, BMP and TIFF. 13 unit tests beside them, checking the formats rather than the agreement. Two fixture kinds were added while doing it: a predictor-2 LZW TIFF at 8 and 16 bit, since Pillow always writes predictor 1 and the predictor is the one TIFF feature a reader can get subtly wrong; and 4:4:4 JPEG, since 4:2:0 chroma on a synthetic image moves a pixel by over a hundred counts and would hide a decoder difference underneath it. **A defect found on the way:** every VIAME python module was being installed one directory above site-packages, where nothing imports it, and worked only because an older install had left a copy in the right place -- finding 1.17 |
| P7-T03 | `image_kernels` v2 | P7-T01 | done | this commit | `library/image_kernels/color.h` first, because `cvtColor` is the most-asked-for OpenCV call in the tree -- twelve files. RGB to and from gray, HSV and L*a*b*, the RB swap, and a bilinear Bayer demosaic for all four patterns. The arithmetic is OpenCV's rather than a textbook's, because the outputs are held to a recording of what OpenCV produced: BT.601 at 14 fixed-point bits for luminance, hue in halved degrees, L scaled to 0..255 and a and b offset by 128. `pixel.h` gains `saturate_pixel`, since a colour round trip leaves the gamut and wrapping there is a black pixel where a white one belongs. `tests/golden/image_kernels/opencv.json` is the counterpart of the Eigen recording: run `record_from_opencv.py` once while OpenCV is still there, commit the result, and the C++ test outlives it. Eight cases over a 32 by 24 window, 122 KB. Measured against it: demosaic **exact** away from the window's edge, HSV, L*a*b* and both round trips within 1 count, luminance within 1 on ten pixels of 768 where the value lands on a half. The plan asks for demosaic within 3; the tolerances in the recording are 1 and 2, one above what was observed. `tests/library/golden_json.h` is the thirty-line JSON reader, shared now rather than copied from the math test. Then `filter.h`: `filter2D`, Gaussian and box blur, Sobel at orders 1 and 2, `addWeighted`, and the four `BORDER_` rules. Sixteen more recorded cases, and **every one is exact** but two that differ by a single count -- an explicitly-given sigma, where OpenCV works in float and this in double, and the compounded `addWeighted`. Two things that would have been silently wrong without the recording. `cv::getGaussianKernel` does **not** derive a sigma from the size for a small kernel: at seven or less it returns a fixed table, and (0.25, 0.5, 0.25) is a binomial rather than a sampled Gaussian, so deriving instead gives a visibly different blur at size three -- the size the pipelines use most. And `getDerivKernels` is not "a binomial, differenced": it is a binomial of length `size - order` convolved with `order` copies of (-1, 1), each of which *lengthens* the row. Differencing the length-`size` binomial gives (2, 0, -2) where OpenCV gives (-1, 0, 1) -- wrong sign convention and wrong scale. Then `warp.h`: resize in three modes, perspective and affine warps, `getRotationMatrix2D` and `remap`. Fifteen more cases; every resize mode exact or within 1. Two more OpenCV conventions that a sensible implementation gets wrong. `cv::resize` with `INTER_NEAREST` **floors** an uncentred grid while `cv::warpPerspective` with the same flag **rounds** -- one word, two conventions, and using the centred grid for a nearest resize disagrees on a third of the pixels of an enlargement. And `INTER_AREA` when enlarging is the area rule, not, as OpenCV's own documentation says, "similar to INTER_NEAREST": treating it as nearest is eighty counts out. The bilinear warps agree to four counts rather than one, and the difference is OpenCV's: it interpolates a warp in fixed point at INTER_BITS 5, quantising the position to a thirty-second of a pixel. Rather than reproduce a quantisation that loses accuracy, the tolerance says 5 and a test measures both against the exact bilinear answer -- `image_kernels` 0.254 mean error, OpenCV 0.366 -- so "we differ because we are more accurate" is checked rather than asserted. Then `histogram.h`: `calcHist`, `minMaxLoc`, `normalize`, `equalizeHist` and CLAHE, which is what thirteen shipped pipelines select `ocv_enhancer` for. Nine more cases. `equalizeHist` is **exact**, including on a large flat background where OpenCV's mapping and the textbook one differ across the whole range -- it divides by `total - count_of_the_first_occupied_bin` so the darkest occupied value maps to zero. CLAHE is exact on a flat image at any size and within 1 count on a real one. Two more things pinned by recording rather than reasoning. `cv::saturate_cast` rounds **half to even**, and a cumulative histogram scaled to a byte lands on an exact half constantly, so `pixel.h` gains `saturate_pixel_even` beside the away-from-zero one. And CLAHE's tile padding: OpenCV pads when *either* dimension fails to divide by the tile grid and then pads *both* by `tiles - (extent % tiles)`, so a dimension that already divides gains a whole extra tile -- a 16 by 12 image on an 8 by 8 grid becomes 24 by 16 and the tiles are 3 by 2. Rounding up instead, which is the obvious thing, is wrong on any size that does not divide evenly, which real frames rarely do. Then `contours.h`: connected components at four and eight connectivity, outer contour tracing, contour area, bounding rect, convex hull and minimum-area rect. Recorded against a mask with an L, a ring, a diagonal bar of paired pixels, a single pixel and two squares touching only at a corner -- shapes whose box, area, hull and rotated rect all differ, and one that eight-connectivity joins and four does not (ten components against five). Component labelling is compared as a partition rather than by label value, and every contour measurement matches OpenCV exactly. The trace goes through the components rather than starting wherever a foreground pixel has background to its west. That textual Suzuki and Abe condition for an outer border also fires on the *inside* of a ring, so a ring came out as two contours; distinguishing them needs the nesting level Suzuki and Abe carry, and one outer boundary per component is what `RETR_EXTERNAL` means anyway. Then `match.h`, `layout.h`, `draw.h` and `font_5x7.h`: template matching, concatenation, and rectangles, lines, circles, filled polygons and text. Ten more cases and **every drawing primitive is byte-identical to OpenCV**. Three more conventions caught by recording. `cv::matchTemplate` subtracts a **per-channel** mean, not one over the whole patch -- on a colour image the two differ by up to a whole unit of correlation, and on a grey one they coincide, so only the colour case says so. `cv::circle`'s outline is its own rasterisation, not the midpoint circle: forty of the two hundred pixels of a radius nine ring differ. And `cv::fillPoly` draws the **outline as well as** the interior, which "fill" does not suggest -- twenty nine pixels of a difference on a four-sided polygon. Text is the one thing that cannot be compared: `font_5x7.h` is a bitmap font and OpenCV's is Hershey's, so the glyphs differ by construction. The tests check what a font has to be true of instead -- draws inside the cell it reports, advances by the width it reports, every printable character has a glyph, a space has none. **This task is complete apart from** `image_kernels` having no caller yet: P7-T04 onward is what replaces the OpenCV implementations with these. `library/image_kernels` has no OpenCV include and never has |
| P7-T04 | Port `image_processing` and `object_detectors` C++ | P7-T02, P7-T03 | done | this commit | Five ported so far, all against the recording: `split_image` and `ocv_channels` (exact), `merge_images`, `ocv_write` and `draw_detected_object_set`. The first four are mechanical -- a crop, a plane copy, a plane concatenation, a crop and an encode -- and read shorter than the OpenCV they replace, because the bridge was interleaving planes on the way in and de-interleaving them on the way out for operations that never needed either. `draw_detected_object_set` is the one with a decision in it. Its text is `font_5x7.h`'s rather than Hershey's, so the glyphs are different by construction and the `text_scale` config, which was a fraction, is rounded to a whole multiple. And it turned up a defect: the colour triple is documented "(RGB)" and defaulted to `"0 0 255"`, but went into a `cv::Scalar` over a BGR image -- so the default drew a **red** box while saying blue. The port reproduces the behaviour rather than the documentation, behaviour first, and finding 1.10 records it. Then `ocv_3frame_differencing`, which reproduces its recording exactly on both variants. It needed greyscale erosion and dilation, which `morphology.h` did not have -- it had the binary pair the VXL recordings are held to -- so `grey_erode`, `grey_dilate` and `rect_element` went in beside them. Two things in it had to be preserved rather than tidied: the unjittered path is **byte** arithmetic that saturates at 255 on the addition and clamps at 0 on the subtraction, which is part of the answer wherever the difference is bright, and `rms_over_channels` divides each squared plane by nine rather than by the plane count, which the original comment explains as keeping the scale of a mono image. Then `detect_heat_map`, the largest of them at 832 lines: a threshold, a connected-component strategy and a fixed-size strategy that box-filters the heat map and takes the maximum response. `mask_bounding_box` and `threshold_binary` are templates over the pixel type now rather than a `cv::Mat` per depth, and `get_bbox_fixed_size_dense` was deleted rather than ported -- it was unreachable, no config value selects it. Recording it first is what made it checkable: the four cases P7-T01 recorded only exercised the component strategy, so three fixed-size variants were recorded with `record.py --append` (added in this change, so a recorder can never be run against already-ported code) while OpenCV was still the implementation. Two of them then caught a real ordering bug: **`cv::findContours` returns contours in reverse raster order**, so the detections came out backwards, which no component-strategy case could show because those never had more than one. `find_contours` reverses to match and a unit test pins it. What is left is the seventh digit of the confidence, which is the box filter's mean: `cv::boxFilter` to `CV_32F` accumulates in float where `io::filter_2d` accumulates in double, so `check_detections` compares a score to 1e-6 relative and the box exactly. Then `hough_circle`, and with it `library/object_detectors` has no OpenCV left at all. The rest went to python together, per plan 2.4 and 2.6: `ocv_SIFT` and `ocv_SURF` (detection and description), `ocv_flann_based`, `estimate_homography:ocv` and `estimate_fundamental_matrix:ocv`. None of them is an `image_kernels` primitive -- a scale-space pyramid, a randomised KD-tree, a RANSAC loop with a Levenberg-Marquardt refinement -- so the algorithm stays OpenCV's and only the language changes. **P7-T01 had recorded none of them**, so the first commit of this task is the recording: sixteen cases over two real frames, `detect_features` and `extract_descriptors` of the same name in one case because that is how `track_features:core` uses them and because a SIFT descriptor depends on the octave the detector found the keypoint in, which `vital::feature` cannot carry. **Three things had to be built before the port could be faithful, and all three are phase 8 work brought forward.** The generated pybind11 trampolines pass every argument to python by value, so a python implementation of `extract_descriptors` or either estimator could not fill its output parameter and would silently reduce `match_features_homography` to keeping no matches: three hand-written trampolines and an extras file for the calling side, with a convention -- return a tuple of the value then each output -- stated in `trampolines/README.md` (finding 1.18). The two estimators declare `estimate` twice and python has one name for the two, so the second overload looks for `estimate_matches` and falls back to the C++ body. And a python override cannot call its C++ base from a helper function (finding 1.19). **Four defects found, each by the recording.** `cv::Ptr::constCast` returns by value, so `detector.constCast<...>() = create( ... )` in all four SIFT and SURF wrappers assigned to a temporary: every one of their ten config keys has been ignored, and two shipped pipelines have been asking for `hessian_threshold = 5000` and getting 100. The port applies the configuration and the four affected cases are recorded as deliberate divergences. `cv::FlannBasedMatcher` is **randomised** -- KD-trees seeded from the clock, 45 or 46 matches from the same 81 descriptors twice in one process -- so its cases are contracts on agreement rather than on bytes, and the estimators are recorded on deterministic synthetic correspondences instead of on matched features. The bridge built a **BGR** mat and let cv2 take BGR2GRAY on it, which is the right luminance; handing cv2 the RGB array instead cost ten of eighty-one SIFT keypoints. And `register_using_homographies.pipe` has never configured: it names `estimate_homography:core`, which has never existed. `git grep opencv2/ -- library/{image_processing,object_detectors}` is empty, and neither directory links OpenCV or the bridge any more. **The row is marked done against that gate, and the gate is narrower than the task's own list.** The task text names `debayer`, `enhancer`, `color_correction`, `hue_shift`, `convert_color`, `split_image_habcam`, `warp_image_ocv`, `windowed_*`, `diff_of_gauss`, `canny_edge` and `detect_in_subregions_process` as well, and all of those are in `plugins/opencv`, which phase 2 has not moved into `library/` yet. They are recorded -- `tests/golden/opencv` has every one of the filters -- and unported. P7-T04b is where they go |
| P7-T04b | Port the image filters still in `plugins/opencv` | P7-T04 | done | this commit | The half of P7-T04's list that lives outside `library/`, deferred with phase 2's layout: `ocv_color_correction`, `ocv_convert_color`, `ocv_enhancer`, `ocv_debayer`, `ocv_random_hue_shift`, `ocv_optical_flow`, `split_image:habcam` and `ocv_horizontally`, `warp_image_ocv`, and the windowed chipping. Every one is already recorded, and `library/image_kernels` was built for exactly these, so this is the best-covered work left in phase 7. **Three done so far**, all exact: `split_image:habcam` and `ocv_horizontally`, which were a `cv::Mat` region of interest and a clone and are `io::crop` now, and `ocv_debayer`. The debayer found a fourth defect and cost a fix to `image_kernels` itself. **`ocv_debayer` swaps red and blue**: OpenCV's Bayer constants name the pattern the other way round and the filter passes its config letter straight through, so `pattern: BG` on a BG mosaic decodes as though red were at (0, 0). Measured against the source the fixture was sampled from, not argued. The port reverses the letters so it reproduces it exactly. And `image_kernels::demosaic` had the wrong border rule -- it reflected where `cv::cvtColor` replicates the outermost ring from the pixel beside it -- which P7-T03's recording could not have caught, because that case was taken over a window with a two pixel margin. Then `ocv_convert_color`, which needed `rgb_to_hls` added to `image_kernels` and seven more recorded pairs to be held to -- the existing case covered only the shipped rgb to hls. **Three of its colour spaces are dropped**: XYZ, YCrCb and Luv, none of which any config selects, on the same "used, nothing extra" rule that dropped `vxl_white_balancing`; asking for one is a configuration error naming the space, which an unavailable pair already was. And a fifth defect: **`cv::cvtColor`'s HSV and HLS disagree about where to wrap a negative hue** -- HSV halves then wraps and gives 0, HLS wraps then halves and gives 180, for the same pixel. One pixel of 6144 in the fixture lands there. `ocv_convert_color` is the first entry in the golden's tolerance table since phase 3: OpenCV converts an 8 bit image through fixed-point tables and `image_kernels` works in double, so the two round apart on the last count -- never more than 1, 0.33 mean at worst, and two of the eight pairs exact. Then `ocv_random_hue_shift`, which is exact in the only sense it can be -- it draws from `rand()`, so the recording pins its shape and its refusal and nothing else -- and where four things had to be reproduced rather than tidied: the order and count of the draws, truncation rather than rounding on every assignment into a byte, a hue wrap at `> 180` rather than `>= 180`, and three colour shifts drawn r, g, b and applied to a **BGR** mat's channels so that the first lands on blue. Then the three refiners that had no recording at all -- recorded first, with a `refine` kind that carries each detection's **mask**, since for the two segmenters that is the entire output -- and `ocv_grabcut` and `ocv_watershed` moved to python per plan 2.6, reproducing all seven cases first run. Then `ocv_enhancer`, which thirteen pipelines select and which is the most-used OpenCV filter in the tree. **It went to python rather than to `image_kernels`, and the reason is one step of it**: `cv::fastNlMeansDenoisingColored`. Non-local means is not an imgproc primitive, every shipped config disables it, and it is a DIVE toggle a user can flip -- so dropping it is a visible regression and reproducing it is a few hundred lines. In python it is one line and nothing is lost. All seventeen of its cases reproduce exactly, `vxl_enhancer` included, and that second name is now a subclass rather than a second factory: a python implementation is found by walking the interface's subclasses, and `__subclasses__` holds weak references, so an alias defined inside the registration function is collected before discovery reaches it. Then `ocv_color_correction`, which needed twelve more recorded cases first: its defaults turn all three stages off, so the one case it had said the filter leaves an image alone and nothing about the four hundred lines behind the switches. Two more defects out of that. **`water_type` does nothing** -- `set_water_type_presets()` exists and nothing calls it, so `coastal` and `turbid` are byte-identical to the default while the README documents all three presets with their numbers. And the fusion path's `c_gamma = 0.7` is ignored whenever `gamma_auto` is set, because `apply_gamma_correction` overwrites gamma from the histogram; only the combined case shows it, since gamma and fusion each agree on their own. Then six files deleted rather than ported: `adaboost_classifier`, `canny_edge_detector`, `diff_of_gauss_detector`, `gabor_features`, `hog_features` and `ellipse_proposal`, 3179 lines between them. They are **not registered anywhere** -- no factory, no process, no name in the P0 registry -- and they form a closed island: `ellipse_proposal.h` is included only by the other five and each of those only by its own source. Compiled into `viame_opencv` and reachable by nothing, which is the category P5 put `close_loops_multi_method` in. They are not `removed.json` entries, since no registered name is lost. Three of them are named in `lite-removals.md` 2.6 under open decision 6 -- `gabor_features`, `hog_features` and the adaboost family -- and the answer to that decision for these files is that there was nothing to decide. Then `add_keypoints_from_mask` -- **to C++ on `image_kernels` rather than to python**, unlike everything else in this row, because `measure_objects_process` calls its `compute_keypoints` and `is_valid_keypoint_method` directly and one implementation reached from both beats two that have to agree. `measure_objects_process` came off OpenCV in the same change: it used `cv::Point2d` and a `cv::Mat` cost matrix and nothing else, so sixteen lines of row-major matrix replaced a dependency on all of OpenCV's core. It needed the PCA (a two by two symmetric eigenvector, analytic), a `cross_element` for the skeleton and a `corners()` on `rotated_rect`, and it found a **one-character defect in `image_kernels`**: a minimum-area rectangle over a symmetric shape is achieved at several orientations, `cv::rotatingCalipers` keeps the last edge that achieves the minimum and `min_area_rect` kept the first. On an elliptical mask both give 462 exactly and they differ by ninety degrees, which moved the head and tail six pixels -- and those keypoints are what the stereo measurement triangulates. P7-T03's own test could not have caught it: it compared the area alone, noting the orientation was ambiguous. Then the **windowed chipping**, which is the last of this row's list and the most-used code in it: `ocv_windowed` is the detector six shipped pipelines wrap a GPU detector in, the refiner three more use, and the trainer that `train_detector_netharn_cfrnn.conf` selects. It had no recording, so seven cases were recorded first over `example_detector` -- the four modes plus uneven chips, black padding and a scale -- and the port reproduces all seven exactly. The conversion is smaller than it looks, because the chip geometry was never OpenCV's: the rectangles were already `image_rect` and the arithmetic already integers, so only three calls were `cv::` at all -- a resize, a region of interest and a zero-filled destination -- and they are `io::resize`, `io::crop` and a `padded` helper now. Two details had to be kept rather than tidied. `cv::resize` with a scale factor and no explicit size computes its destination with `saturate_cast< int >`, which **rounds**; flooring gives a chip one pixel narrower on about half of the scales, and that pixel moves every detection the chip produces. And the trainer's chip writer cloned any non-contiguous `cv::Mat` before saving, because `ocv_to_vital` only wraps refcounted memory and a region of interest would have reached the writer with a null pointer; `io::crop` allocates, so the clone is gone rather than translated. `windowed_detector`, `windowed_refiner` and `windowed_trainer` all passed their images to the bridge as `RGB_COLOR` and took them back as `RGB_COLOR`, so the round trip never swapped anything -- unlike the calibration target detector, which asked for one and took `BGR2GRAY` on it. The nested detector now gets a `simple_image_container` directly. `refine_detections_util` went in the same change, dead since grabcut and watershed moved to python. Then `detect_in_subregions_process`, the last file in this row and the last one with no recording. The four pipelines that select it are arctic-seal add-ons needing a downloaded YOLO model and two or three cameras, so the golden gained a **`process_pipeline` kind** instead: a process whose output is a detected object set rather than an image, driven through a pipeline kept in `tests/golden/pipelines/` and read back from the viame CSV it writes, in the same per-detection shape `describe_detections` produces so that `check_detections` compares both. The `pair_stereo_*` and `measure_*` processes P7-T06 still owes are in exactly that position, which is what made it worth building rather than special-casing. Six variants -- the two methods, a fixed size large enough that later centres fall inside an earlier region, the input-set passthrough, a subregion cap, and regions running off the right and bottom edges -- and the port reproduces all six. Its OpenCV was a crop and a `cv::Rect::contains`, which is what the file's own TODO said it was. Re-recording the whole opencv group with `--append` to add those cases reproduced all 103 existing ones **byte for byte**, which is a check on every port in this phase at once. **This row is done.** `ocv_color_correction` is recorded and unported. `ocv_optical_flow` turns out to be `plugins/core/optical_flow.py` already -- python, and nothing to do. `warp_image:ocv` is done: it had no recording and no python binding either, so `warp_image` joined the generated interface list first. Six of its eight cases reproduce the recording within the four counts `cv::warpPerspective`'s fixed-point interpolation costs, and four of those six are exact. The other two are declared divergences, because **the recorded alpha blend is wrong**: `1.0 - weights` in OpenCV is `Scalar( 1, 0, 0, 0 ) - weights`, so only the first channel blends and the other two compute `warped * w - dest * w` -- 80 counts of mean error against a correct blend. Latent, since the only caller never passes a mask, so the port is correct rather than bug compatible, as phase 3 decided for `vxl_threshold` |
| P7-T05 | Calibration file IO | P7-T01 | done | this commit | `library/file_io/opencv_yaml.{h,cxx}`: the FileStorage subset VIAME writes and reads -- YAML both ways, XML read only -- as a node tree, which is the shape `cv::FileStorage` has and the shape the P7-T01 recording is in. **The reader agreed with OpenCV on all five committed documents on the first run**, and the writer reproduces OpenCV's output **byte for byte** on all four YAML ones. That second half is the part worth the effort, because it is what makes a regenerated calibration file diff cleanly against the one beside it, and it took reverse-engineering two rules from what FileStorage produces rather than from its source: `icvDoubleToString` writes a value equal to its own rounding as the integer and a full stop and everything else as `%.16e`, which is why a calibration file is full of bare `0.`; and the emitter wraps a data array before a token that would end past **column 72**, continuing with seven spaces, which four sequences of differently sized numbers pin exactly -- a token ending at 72 stays and one ending at 73 moves. Three writers were converted (`calibrate_single_camera`, `calibrate_stereo_cameras`, `optimize_stereo_cameras`) and one reader: `camera_rig_io`'s hand-rolled line scanner, which read matrices and nothing else and dropped silently any whose `rows * cols` did not match its data. That boundary keeps both behaviours, since every caller below it is written around "the matrices, by name". A small pybind module, `viame.file_io._opencv_yaml`, is what lets the golden replay its `nodes` recording through the C++ reader -- this is the one case in the framework where the recorder and the replay deliberately call different code, since a file format has no registry to change implementation underneath. 24 unit tests beside it, including the byte-for-byte check and the corners no fixture has. **Not converted:** `adaboost_classifier` and `classify_fish_hierarchical_svm` also use FileStorage, for their own model indices rather than for calibration; `lite-removals.md` 2.6 leaves both to open decision 6, so they go with P7-T07 rather than being ported into code that may be deleted |
| P7-T06 | Port `measurement` to python where calib3d is needed | P7-T05 | done | this commit | Recording first, as every phase 7 task does. `tests/golden/measurement` covers the two OpenCV-backed pieces of the stereo chain that can be driven on their own -- `ocv_stereo_disparity` over eight variants and `ocv_detect_calibration_targets` over six -- on fixtures built for them: a stereo pair at two known disparities, an 8 by 6 chessboard and a 7 by 5 dot grid. The stereo pair is textured at three scales on purpose, because a matcher given a smooth gradient returns its invalid value everywhere and a recording of that says nothing; SGBM recovers both plateaus exactly, 8 and 40 pixels. **`library/measurement` is already OpenCV free** -- the task's own "done when" was satisfied before it started -- so the work is in `plugins/opencv`, which is phase 2's territory by layout and phase 7's by dependency. Two defects found while recording: `target_type` is compared against `checkerboard` and any other value, `chessboard` included, silently turns both detectors off; and the dot path ignores `target_width` and `target_height` entirely, so a board configured at the wrong grid returns the same dots. **What is still unrecorded, and blocks the port:** `calibrate_stereo_cameras`, `ocv_optimize_stereo_cameras` and the `pair_stereo_*` processes need a sequence of calibration images or a feature track set rather than one image, and the `measurement_*` pipelines need a GPU detector or input track files that are not in the tree -- `measure_via_default_fish`, the one that runs, writes zero in its length column, so there is nothing in its output to hold a port to. **The first gap is now closed:** `tests/golden/measurement` carries a synthetic stereo calibration set -- twelve views of a chessboard rendered through a rig whose parameters are known exactly, which a planar target makes exact because a plane through a pinhole is a homography -- and runs `measurement_calibrate_cameras_default.pipe` over it end to end: the target detector, the track accumulation, the calibration and the YAML writer. It is the one case in the framework with a **right answer** rather than only a previous answer, and the recorded implementation hits it to 0.3% on every focal length and on the baseline, with exactly zero distortion on a distortion-free rig. Four more defects found getting there, all in `design/lite-findings.md`: `optimize_stereo_cameras` refuses any board with an **odd** number of corners, which is its own default 7 by 5 target, and logs a warning and returns rather than failing; `-s global:key=value` never reaches `$CONFIG{global:key}`, so `-s global:square_size=30` silently calibrates at the shipped 80 and returns a baseline scaled by 80/30; OpenCV's chessboard auto-detection matches a sub-grid, so the two cameras of a stereo pair can latch onto different grids and the calibration then refuses the pair; and the calibrators fit progressively, pinning the principal point at the image centre whenever doing so does not worsen the error, which costs 2% of focal length on a decentred rig. **Two ported so far**, both exactly: `ocv_stereo_disparity` -- eight variants, reproduced on the first run -- and `ocv_detect_calibration_targets` with the four detection helpers it used from `calibrate_stereo_cameras`. Both are in `library/measurement` now rather than `plugins/opencv`, which is where the finished layout puts them. The target detector is the better test of the two: the end-to-end calibration case runs the python detector inside the C++ pipeline and still recovers the rig to 0.3%, so the port is held to the recording and to the truth at once. A third defect found porting it: it converts to grey with **red and blue swapped**, being the only caller in the tree that asks the bridge for an `RGB_COLOR` mat and then takes `BGR2GRAY` on it. **The calibration core went too**, and it is the result worth reporting: `ocv_optimize_stereo_cameras` in python, with `filter_stereo_feature_tracks` and `kmedians` beside it as `stereo_frame_selection.py`, reproduces the C++ **bit for bit** -- all eleven matrices of the rig, zero difference. That is the whole chain in python now: the target detector, the frame selection, the progressive per-camera fit, the stereo calibration, the rectification and the file writing. Two things had to be got right beyond the arithmetic. The `optimize_cameras` interface takes its cameras as an in/out parameter and returns void, so a python implementation needed the fourth hand-written trampoline; and python's `CameraMap` is bound as `simple_camera_map` with no base declared, so the trampoline casts to the concrete class and lets C++ do the upcast. The one case that is not bit exact is `frames_6`, and not because of the port: `kmedians` seeds from `cv::theRNG()`, whose state is not an input to the algorithm, and the two implementations pick six frames that differ by one. Held to a relative tolerance and to ground truth instead. **The single camera calibration went the same way.** `ocv_calibrate_single_camera` is what DIVE's "calibrate camera" button runs, and it had no recording either; a `mono_calibration` case now drives `utility_calibrate_single_camera.pipe` over the left twelve views of the same synthetic rig, so it gets both checks -- against the recorded matrices and against the truth. The python process reproduces the recording **exactly** and lands 602.20 against a true 600. It is the first **python sprokit process** phase 7 has produced rather than a python algorithm, which cost one line in the shipped pipeline: the default scheduler refuses to run a python process, so `utility_calibrate_single_camera.pipe` asks for `pythread_per_process` the way the other python-process pipelines in `configs/pipelines` do. `calibrate_single_camera.{h,cxx}` and `calibrate_single_camera_process.{h,cxx}` are deleted. Its own progressive fit differs from the stereo one in a detail worth keeping straight: the principal point test divides the horizontal offset by the width and the vertical by the **height**, where the stereo version divides both by the width. Two more defects out of it. `ocv_calibrate_single_camera` **never sees the image and guesses its size** from how far the corners reach -- 700 by 400 for a 640 by 480 frame -- and that guess is what the calibration file carries as `image_width` and `image_height`, so anything building a rectification map from the file builds it at the wrong size. And `pair_stereo_tracks_pytorch` reads `state.detection` where the binding makes it a method, so every path through it raises `AttributeError`; it cannot ever have been run. **And the measurement pipelines have a recording now**, which is what this row said it could not have. What closes the gap is a **synthetic measurement scene**, the same trick as the calibration fixture and two images long: a textured plane at a known depth, viewed through the same rig, with five segments of known length drawn on it. A plane through a pinhole is a homography, so both views are exact inverse warps of one texture and there is no rendering error to argue about; the track file the pipeline reads is generated from the exact left projections, so what is measured is the matching and the triangulation rather than an annotator's aim. Five variants, one per deterministic matching method -- `input_pairs_only`, `epipolar_template_matching`, `template_matching`, `compute_disparity`, `depth_projection` -- and between them they reach `stereoRectify`, `initUndistortRectifyMap`, `remap`, `undistortPoints`, `projectPoints` and `matchTemplate`, which is the whole OpenCV surface `measurement_utilities` has left. `feature_descriptor` is out: it goes through the randomised FLANN matcher. **The first thing it found is the largest defect of the phase**, and it is not an OpenCV one -- see the P6 row. **Three more beside it.** `compute_disparity` saturates its own disparity map, because the shipped config turns the WLS filter on and `raw` writes the filtered result back as sixteenths in an int16 where the fill values reach 32767 -- 2047 pixels of disparity on a rig whose real disparity is 45 -- and the consumer rejects only values at or below zero. It reproduces on the reference build of `main`, and the python `ocv_stereo_disparity` is bit identical to the C++ on all three WLS configurations, which is checked by a script kept in the tree rather than asserted. A right-camera track file has to be **named after the left image**, because both readers are handed camera one's file name and `read_object_track` filters on it. And `input_pairs_only` does nothing on its own: the process refuses to pair by track id, so without a `detection_pairing_method` every track is left-only and the method has nothing to take. **And `compute_measurements` is ported**, which is the largest single file of the phase: `plugins/core/measurement_utilities.cxx`, 4346 lines, is off OpenCV entirely. What it needed first was the calib3d -- `library/measurement/projection`, which is `cv::projectPoints`, `cv::undistortPoints`, `cv::stereoRectify` and `cv::initUndistortRectifyMap` checked against OpenCV on four rigs -- and after that the file is `image_kernels`: `match_template_ncc` for the NCC, `remap` for the rectification, `rgb_to_gray` for the conversions, `draw_*` and `horizontal_concat` for the debug overlay, `crop` for every region of interest. The census transform and the search loops were already plain arithmetic on a `cv::Mat` and are the same arithmetic on a `vital::image`. **Three of the five recorded variants reproduce the recording exactly** -- `input_pairs_only`, `epipolar_template_matching` and `depth_projection`, none of which rectifies. `template_matching` moves by 1.4e-6, which is the float-versus-double difference `stereo_rectify` documents, and has a tolerance saying so. `compute_disparity` is declared **unstable** rather than given a tolerance: it reads its depth out of the saturated map of finding 1.21, where neighbouring pixels hold wildly different numbers, so a seventh-digit change in the rectification moves a right keypoint by ten pixels. What it is still held to is that the same tracks get a measurement and their lengths are still an order of magnitude short -- the defect, pinned, and a method that started working would fail it, as it should. **And the `pair_stereo_*` processes are ported, which finishes the row.** `pair_stereo_detections` was `projectPoints`, `undistortPoints`, `reprojectImageTo3D`, `Rodrigues`, `stereoRectify` and a `cv::Rect` intersection, so `library/measurement/projection` covers all but the last of it; `reproject_to_3d` joined that header, with the note `cv::reprojectImageTo3D` carries and every VIAME caller has ignored. Its calibration reading now goes through `plugins/core/camera_rig_io` -- the same four formats without the OpenCV types in the middle -- which let **`calibrate_stereo_cameras.{h,cxx}` and `opencv_yaml_matrix.h` be deleted**, 1131 lines and the last use of `viame::opencv::mat_to_node`. All three recorded variants reproduce within a part in ten million, which is the float-versus-double difference the rectification documents. **P7-T06 is done.** `plugins/opencv` has OpenCV in three files now: the two model classifiers of open decision 6, and `plot_metrics`, all of them P7-T07's |
| P7-T07 | Port `classifiers`, `segmentation`, `descriptors`, `training`, `evaluation` | P7-T04 | done | this commit | Most of this row's list was done under other rows as it came up: `add_keypoints_from_mask` on `image_kernels`, `refine_detections_grabcut` and `refine_detections_watershed` in python, the windowed refiner and trainer, and `kmedians` with the frame selection. What is left is **five files**, and three of them are decisions rather than work. `plugins/core`'s two CSV writers turned a detection's mask into `(poly)` and `(hole)` cells with `cv::findContours` under `RETR_CCOMP` and either `cv::approxPolyDP` or `simplify_polygon`; both are **ported and byte identical** to the recording made first -- `tests/plugins/core/test_mask_polygon_csv.cxx`, six masks by five configurations, regenerated with `VIAME_RECORD_MASK_POLYGON_CSV=1`. It cost three additions to `image_kernels/contours.h`: `find_borders`, which is Suzuki and Abe's border following proper rather than the `RETR_EXTERNAL` shortcut `find_contours` takes; `simplify_chain`, which is `CHAIN_APPROX_SIMPLE`; and `approx_poly`, which is Douglas-Peucker over a closed contour. **Three details had to be right and none of them is in the textbook.** The trace runs **clockwise** where `find_contours` runs the other way, and `find_contours` keeps its direction because its callers are held to what it gives. Jacob's stopping criterion fires one step late, so the start is pushed twice and has to be dropped -- not cosmetic, because it decides whether the start is the middle of a straight run that `CHAIN_APPROX_SIMPLE` removes or a corner it keeps. And OpenCV's output order is a **tree**, not the scan: siblings are prepended and the tree is walked depth first, so a top-level border comes out after the ones found later and each border's holes follow it immediately. Writing the recording also turned up that the bridge **refuses a `bool` image**, so a mask of that type reaches the writer and throws; nothing in the tree makes one. **`plugins/core` has no OpenCV left**, and neither its `find_package` nor its `VIAME_ENABLE_OPENCV` definition survives. `plot_metrics` is 1115 lines of OpenCV drawing whose replacement the plan names as python matplotlib called from `viame score` -- a rewrite with a different picture at the end, not a port, and a decision about what the picture should be. **`plot_metrics` is gone**, and it turned out to be a deletion rather than a rewrite. Upstream already ships the replacement: `tools/plot.py` is a matplotlib plotter with a `viame plot eval` subcommand that reads a directory of evaluation CSVs, and `viame score --output-plots` was already writing that directory beside its images. So scoring renders by running `viame plot eval` over the directory it just wrote, which has a property the old arrangement did not: **a user can rerun that command by hand and get the same pictures**, because the pictures come from the files rather than from a struct that existed only inside the scoring process. There is a test for exactly that. The recording made first is `tests/plugins/core/test_plot_data_export.cxx` -- not pixels, which are a different picture on purpose, but the CSV files the plots are drawn from, which is the contract between the two implementations. It found the two gaps the port had to close before it could start, both in `design/lite-findings.md`: the **track purity and continuity histograms were never exported at all**, so two of the eight pictures had nothing on disk to draw from, and the PR curve CSV **carried no average precision**, so a replotter recomputed it with eleven-point interpolation where the evaluator interpolates at every point, and the plot disagreed with the score printed beside it. Both are in the files now, and the reader falls back to recomputation only for a curve written before this. `tests/tools/test_score.py` holds the applet to the eight file names the OpenCV renderer produced, and to redrawing all eight from the directory alone. Nothing in `tools/` links OpenCV any more. Open decision 6 is answered both ways: `classify_fish_hierarchical_svm` is **removed** -- no live pipeline names it and its 1860 lines would need `cv::ml::SVM`, `cv::PCA`, `cv::HOGDescriptor`, `cv::dft` and six more between them -- and `iqr_session_adaboost` is **ported to scikit-learn**, which is the P7-T09 row |
| P7-T08 | Darknet without OpenCV | P7-T07 | done | this commit | Recorded first, on a fixture built for it: `darknet` takes its chip size from the **network**, 704 by 704, so on any of the 96 by 64 fixtures the chipping loop never runs and a `chip` recording would be a recording of nothing. `detect_scene` is 1000 by 800 with twenty-one blobs, some across a chip boundary on purpose. 24 cases over the `generic_detector` model from the yolo-generic add-on, which is installed here; an install without it, or a machine without CUDA, skips the group. **Five defects out of the recording alone**, all in `design/lite-findings.md`: a `chip_step` at or above the image's height throws an OpenCV assertion out of the region of interest; an image smaller than the network detects **nothing** in chip mode, silently, where the same frame undisabled gives six; `nms_threshold` is declared, documented and never read; `gs_to_rgb` changes nothing, because darknet's own `mat_to_image` takes `GRAY2BGR` whatever VIAME did first; and `adaptive` **latches on the first frame** -- `detect` is const and writes its choice back anyway, so the same 900 by 750 frame gives 31 detections on a fresh detector and 135 after one larger one. The port itself is smaller than the file count suggests. `darknet_custom_resize.{h,cxx}` is **deleted rather than ported**: it was a second copy of `plugins/core/windowed_utils`'s aspect-preserving fit and scale. `darknet_detector` builds the `image_t` that `Detector::detect( cv::Mat )` would have built -- resize to the network input, convert to BGR, transpose into planes over [0, 1] -- and calls the `image_t` overload, which exists whether or not the fork is built with OpenCV, then scales the boxes back the way `detect_resized` does. The trainer's bridge round trip was **two swaps that cancelled**, since it asked for a BGR matrix and handed one back, and every step between is channel order agnostic; both are gone. **All 24 cases reproduce exactly** -- every box and every confidence, through a neural network, which is a stronger statement than a pixel comparison. Getting there took two things `image_kernels` did not have and neither was guessable: OpenCV's **fixed point** for an 8-bit bilinear resize, since the floating point version differs by a count on an eighth of the pixels and that is 37 detections against 35; and `resize_by_scale`, because `cv::resize` given a scale keeps sampling on the grid **that scale** defines rather than the grid its rounded output size implies -- twenty-eight counts different on the 0.704 fit, and the reason seven of the twenty-four cases failed on the first run. Both defects were in `plugins/core/windowed_utils` too, so the shipped `windowed` detector chips correctly now as well; its own recording could not have caught either, being made over `example_detector`, which returns a fixed box per image. `plugins/darknet` has no OpenCV, no bridge and no `-DOPENCV`, so the fork can be built with `ENABLE_OPENCV=OFF` without this side changing. **And `plugins/darknet` is gone**: the detector is `library/object_detectors/darknet_detector` and the trainer is `library/training/darknet_trainer`, which is where `lite-library-layout.md` line 171 always put them. `windowed_utils` moved with them, to `library/object_detectors`, because they need the chipping and `library/` must not reach up into `plugins/` -- which also starts the phase 2 merge that row 142 describes. The detector is **its own library**, `viame_object_detectors_darknet`, rather than part of `viame_object_detectors`: `libdarknet.so` drags OpenCV behind it and `viame_object_detectors` is what `plugins/core` links for the chipping, so folding it in put libdarknet and OpenCV on the load path of everything linking `viame_core` -- a gtest touching none of it failed to start for want of `libopencv_highgui`. All 24 darknet goldens and the 7 `ocv_windowed` ones still reproduce |
| P7-T09 | Switch OpenCV off | P7-T06, P7-T08 | done | this commit | **No VIAME C++ includes an OpenCV header and no VIAME library links one.** `library/opencv_bridge` is deleted -- eight files, transitional since P5-T04 (finding 1.12) -- along with the top-level `find_package( OpenCV REQUIRED )`, its version check, and the `KWIVER_OPENCV_VERSION_MAJOR` macro the imported `arrows/ocv` code branched on, which had no readers left. `VIAME_ENABLE_OPENCV` stays and now means what it had quietly come to mean: **cv2 in python**. It gates the seven `viame` applets that import it, the pipelines and examples that use them, and the wheel in the python requirements. A wheel is not a build dependency, which was the user's call. The last caller was `iqr_session_adaboost`, and it went to `sklearn.ensemble.AdaBoostClassifier` -- the user's answer to open decision 6. The session is its own library, `viame_iqr`, because it is the only thing in VIAME that calls the interpreter from C++ and `viame_core` stays free of libpython; without python it reports no model and the base class falls back to similarity, so the query still runs. **One thing is left and it is not VIAME's code**: `libdarknet.so` in the reference superbuild was built with `ENABLE_OPENCV=ON`, so `libviame_darknet.so` still pulls `libopencv_highgui`, `videoio` and `imgcodecs` transitively. VIAME's side no longer calls `detect( cv::Mat )`, so `cmake/add_project_darknet.cmake` can pass `ENABLE_OPENCV=OFF`; the flag is **not** flipped here because verifying it needs a fresh superbuild and the risk is darknet's own training binary, which loads images through OpenCV when it has it and stb otherwise |
| **Phase 8: replace the kwiver-derived infrastructure** | `phase-08-replace-kwiver-infra.md` | | | | |
| P8-T01 | Hand-written python bindings for `core_types` | P6-T06, P7-T09 | done | this commit | 66 files out of `python/kwiver/vital/types` and into `library/core_types`, each keeping its name with a `_python` suffix -- the convention `library/file_io/opencv_yaml_python.cxx` set -- because **47 of the 63 would otherwise collide** with the C++ source of the type they bind. The module path is untouched, since `kwiver_add_python_library` takes it as an argument rather than deriving it from the source location, which matters because four files outside `python/` import a submodule by name. Recorded first: `tests/golden/python_types.json` is 106 classes and 965 members, and `tests/library/core_types/test_python_types.py` checks nothing was lost and carries the behaviour a member list cannot see. Two directory-scoped settings did not travel with the files and neither failure says what it is -- see findings |
| P8-T02 | Hand-written algorithm trampolines (castxml gone) | P8-T01 | done | this commit | **The generator is deleted and its output is source.** castxml and pygccxml parsed every interface header at configure time to write these bindings; what they wrote was good -- idiomatic pybind11 with the interface docstrings carried across -- so it is committed as written rather than rewritten, which makes the change zero-risk where a rewrite would not be. Gone with it: `cpp_to_pybind11.py`, `config.ini.in`, and **130 lines of CMake** spent persuading castxml's bundled clang 13 to parse a standard library it was never going to like, plus the `KWIVER_PYBIND11_CASTXML_COMPILER` option that made a Windows build need a second Visual Studio toolset installed purely to generate python bindings. `pygccxml` and `castxml` are out of the python dependencies and out of `kwiver-setup-python`'s required list. 21 bindings were dropped as well: the generator wrote one per class in its list and the build compiled only those whose interface had been imported, so they bound nothing that exists. All 44 exported classes and their members are held to the recording |
| P8-T03 | Own plugin registry | P8-T02 | done | this commit | **Measured before starting, and the measurement reorders the task.** Loading every plugin costs 3.8 s; `viame help` already costs 0.03 s, so applet dispatch is not the problem and the fifteen-second regression the plan was written against is long gone. **2.0 s of the 3.8 is python**, and not the registration design: kwiver's `loaders.py::_findPluginModules` imports **every module in the plugin packages**, 134 of them, and four cost 1.9 s by pulling in torch. The worst is `viame.onnx.epipolar_dino_matcher` at 1.22 s -- a real algorithm whose `_DinoFeatures` derives from `nn.Module`, so torch is needed to *define* the class. Tidying imports cannot fix that; only registering by name and importing on first `create()` can, which is the manifest the task already describes. So the three parts are worth the reverse of the order they are written in: **lazy python registration is the whole runtime win**, static C++ registration is worth about a second, and folding the `viame_<name>` targets into one `libviame` is structure rather than speed. Recommend doing them in that order, and note that the fold is entangled with phases 1 and 2, both deferred. Done so far: the measurement, and one thing it found that was simply wrong -- `viame.onnx.export_stereo_mapping` is a **command line tool that registers nothing**, and its module-level `import torch` was costing 1.5 s on every plugin load in the whole of VIAME because it lives in a package the scanner walks. Deferred to `main()`; the number barely moves, because the real plugin still pulls torch, which is itself the argument for the manifest. Also found: `SPROKIT_PYTHON_MODULES` names two packages that do not exist. **Static C++ registration is done.** Each of the 38 registration files is compiled into the library it registers, with its entry point renamed by the preprocessor (`-Dregister_factories=viame_register_<lib>`) so that all of them link together -- not one of the files was edited. CMake collects the list and generates `register_builtins`, which the plugin manager calls where it used to build a directory list. `algorithms_create_plugin` builds nothing any more and `kwiver_add_plugin` builds an ordinary shared library in `lib/`, so `lib/viame/*` and `lib/kwiver/plugins` are gone. Two things the doing taught, both worth keeping: **(1)** nothing references the registry by name -- it hands itself to the manager as it loads -- and `--as-needed` is the toolchain default here, so the library was dropped from every link line and every factory with it; executables link `viame::registry`, which is the library wrapped in `-Wl,--no-as-needed`. **(2)** eager registration cost the applet fast path everything: `viame help` went 0.04 s to 2.57 s, because dispatch had suddenly started importing every python plugin. Each library now carries the `plugin_type` its module's directory used to mean, and `register_builtins` honours the same mask `load_all_plugins` takes -- `viame help` is 0.09 s and `registry-dump` 3.81 s against 3.86 s. Then the loader itself: `plugin_loader` is 530 lines down to 230 and loads nothing, the five dead filter classes are deleted, `KWIVER_PLUGIN_PATH`, `SPROKIT_MODULE_PATH` and every plugin search path are gone from the code and the setup scripts, and `PLUGIN_FILE_NAME` is now `PLUGIN_ORIGIN_LIBRARY`, which the generated registry sets -- the plan's "origin library" attribute, for free. **What is left of the task**: `SPROKIT_PYTHON_MODULES` is the last name in the done-when grep, and it only goes when the python manifest replaces it, which is P8-T10; the `libviame` fold is deferred with phases 1 and 2. **The out-of-tree hook is done** (decision 10 = keep): `external_plugins.cxx`, 150 lines and the only `dlopen` left in the tree, opens each file named in `VIAME_PLUGIN_PATH` and calls `viame_register_plugin` in it. Files, not directories -- which is the point of the decision: the scan it replaces opened everything beside a plugin and let read order decide which of two libraries defining the same factory won. Ten tests cover it against a plugin built like an out-of-tree one, including that a factory from it *runs*, that it records the path it came from, and that a missing file or a real library with no entry point costs the caller that entry and not the list. `examples/plugin_creation/cxx` and its README are the documented form. **Closed after P8-T10.** The done-when grep is empty: `SPROKIT_PYTHON_MODULES` went with the python manifest, and `plugin_loader` is now `kwiver::vital::registry` in `algorithm_framework/plugin/registry.{h,cxx}` -- 62 files, 181 occurrences, plus `get_loader()` to `get_registry()` and the dozen comments that still described a loader. A class called a loader that loads nothing sends every reader looking for the load. `lib/viame/plugins` does not exist and `algorithm_framework/registry` is 333 lines against a 1200 budget. **One divergence from `lite-build-system.md` §4, recorded in the class comment rather than left silent:** the design draws the registry in `algorithm_framework/registry/` next to the generated `register_builtins`, and the two cannot share a library -- `registry/` links every library that registers, and every library that registers calls `add_factory` on the registry, so one has to sit underneath the other. The store stays in `plugin/`. **Still deferred:** the fold of the `viame_<name>` targets into one `libviame`, which is entangled with phases 1 and 2. |
| P8-T04 | Own logger and exceptions cleanup | P8-T03 | done | this commit | **Recorded first, which here was the whole of the difficulty.** Nothing in this tree reads the log format -- DIVE does, from outside -- so there was no test to run and no way to know a rewrite had kept it except to write down what it currently is. Thirteen tests say it: a local timestamp to the millisecond, the level, the source file and line, the message; the logger's *name* nowhere in it, which is the first thing someone rewriting this assumes is there; a message with newlines becoming several lines, each with the full prefix, so a consumer reading line by line never meets a line it cannot parse. Then the rewrite. `kwiver_logger` was an abstract base with a factory behind it, and the factory was `dlopen`ed at static-initialisation time from `vital_logger_plugin` or whatever `VITAL_LOGGER_FACTORY` named, so a project could substitute log4cxx or log4cplus -- both behind build options that have never been on here. The manager, the factory and the default back end are deleted and the class is concrete: 1725 lines to 953, of which 236 are `logger.h` unchanged, because the `LOG_*` macros are the interface and they do not move. `logger_plugins` was already gone, dropped rather than moved by P5-T05. **Added**: `VIAME_LOG_LEVEL`, ahead of `KWIVER_DEFAULT_LOG_LEVEL`, which keeps working because everything written before the lite branch sets it, and a `VIAME_LOG_LEVEL` naming no level falls through rather than swallowing it; and `VIAME_LOG_FILE`, which **adds** a sink rather than replacing stderr -- diverting stderr would be a silent change for DIVE, the one consumer the task names. **Two defects fixed on the way**: the logger table was an unlocked `std::map` any thread could be first to insert into, and `location_info` was asking kwiversys for a basename `std::filesystem` gives directly, which is one fewer thing for P8-T05. Also deleted the three plugin filter classes -- commented out of the build, called by nothing, and described by the code that used to call them as never having worked |
| P8-T05 | kwiversys -> std | P8-T04 | done | this commit | **30,670 lines of vendored code gone, and the work was none of it.** `third_party/kwiversys` deletes in one commit; what took the time was the 210 call sites that had been asking it for paths, and the fact that **`std::filesystem` is not a drop-in for `kwiversys::SystemTools`**. So the replacement is a seam and not a substitution: `util/file_system.{h,cxx}` (715 lines, 26 operations) keeps kwiversys's answers, not the standard library's, and each place the two differ is marked in the source with what the difference is. Four differences, each marked in the source and recorded in the tests: `filename_path( "/a/b/c.txt/" )` is `"/a/b"` because the trailing separator is dropped before the split, where `parent_path()` reads the empty final component and answers `"/a/b/c.txt"`; `filename_last_extension( ".bashrc" )` is the whole name, where `path::extension()` is empty; `environment_path` **appends** to the caller's list and keeps the empty entries a `PATH` with a stray `:` produces; and `directory_entries` lists `.` and `..` first. `make_directory` is a fifth of the same kind -- it answers whether the directory *exists afterwards*, not whether this call created it, and a caller that reads it as "I made this" is wrong in a way no compiler catches. `util/regex.{h,cxx}` (175 lines) is the same shape over `std::regex`, keeping `find`/`match(n)` and gaining `start(n)`/`end(n)` because the token expander wants offsets; it holds its own copy of the subject string, because `std::smatch` stores iterators into the string it searched and the callers pass temporaries. **Recorded before porting**, as everywhere else in this phase: 16 file_system tests and 10 regex tests, written against kwiversys, committed green, and the swap left the test files' diffs empty. Two of the API's arguments turned out to be noise -- `find_file`'s third (`no_system_path`, `true` at all 8 sites) and `file_exists`'s second (`true` at 3 sites, meaning "and not a directory", now `file_is_regular`) -- and dropping them is most of why the call sites changed at all. Three consumers sat outside the seams: `python_script_applet` swapped `kwiversysProcess` for `posix_spawnp`+`waitpid`; `register.cxx` swapped `Encoding::ToWide` for `PyConfig_SetBytesString`, which removes a file-scope `static std::wstring` the old code needed because `config.home` wants static storage, and **fixed a real bug on the way** -- `GetModuleFileNameW( ..., sizeof( pathBuf ) )` where the argument is a count of `wchar_t`, so Windows was told the buffer was twice its size; and `token_type_sysenv` lost its `SystemInformation` member, its 18 `$SYSENV{}` tokens now reading `/proc/meminfo`, `uname`, `sysconf` and `getifaddrs` directly. Those 18 were checked one at a time against kwiversys's answers side by side before the swap, which is the only reason the odd ones stayed odd: **"virtual memory" means swap**, "available physical" is MemFree+Buffers+Cached, `osversion` is `uname -v`, and the domain name comes from reverse-resolving a non-loopback interface address rather than from the host name -- `kana.kitware.com` where the host name alone gives `kana`. The only file in the tree that writes `$SYSENV{}` is an orphaned test data file no test loads (open question 2.10). **Done-when, honestly**: `git grep kwiversys -- library tools cmake` is *not* empty -- it matches 11 lines, every one of them a comment saying which semantics were deliberately preserved and why, which is information that would be destroyed by renaming it. The checks that are empty are the ones that mean the dependency is gone: zero `#include`s, zero link-line or CMake references, nothing named `ksys` in the install tree. 375/375 tests pass. **Windows CI is not available here, so the Windows half of the done-when is untested**; the platform-specific code is `python_script_applet`'s `CreateProcessA` branch and `register.cxx`'s `GetModuleFileNameW` branch, neither compiled. |
| P8-T06 | cereal -> rapidjson helper | P8-T05 | done | this commit | **cereal's most important export was three macros.** The task reads as a swap -- replace one JSON library with another -- and two of the four call sites were already rapidjson: they included `<cereal/archives/json.hpp>` above it and called no archive at all, with a comment in each saying the include was "for the vendored rapidjson headers". That is half of it. The other half is that the header defines `RAPIDJSON_ASSERT` to throw, `RAPIDJSON_WRITE_DEFAULT_FLAGS` to `kWriteNanAndInfFlag` and `RAPIDJSON_PARSE_DEFAULT_FLAGS` to `kParseFullPrecisionFlag | kParseNanAndInfFlag` -- so those two threw on an internal assertion instead of calling `assert` (nothing, under `NDEBUG`), wrote NaN instead of refusing it, and parsed correctly-rounded. Deleting an include that looked decorative would have changed all three silently (finding 1.26). `library/file_io/json.h`, 78 lines, is where they are stated now. **It also found the split**: three more files in `plugins/core` include rapidjson directly and get the defaults, so `viame json` and the DIVE reader parse the same DIVE file to doubles that can differ by a unit in the last place. Not unified here -- that is a behaviour change, not a dependency removal -- but written down as open question 2.11 and marked at each include. **The real work was the format cereal wrote, not the one it parsed.** `feature_descriptor_io` serialises with `PortableBinaryArchive`, which the task text does not mention; nothing in this tree reads a KWFD file it did not write, and nothing outside it documents the layout, so a rewrite that changed it would have passed every test there was and made every file anyone already had unreadable. Sixteen tests say what it is, as bytes, taken before the swap: `"KWFD"`, then cereal's endianness flag **between** the magic and the version, a 16-bit version, 64-bit counts, a type byte that is computed (`is_integer << 5 | is_signed << 4 | log2( size )`) rather than assigned, and a 2x2 covariance as three numbers. `library/file_io/portable_binary.h`, 196 lines, replaces it -- as an **archive** rather than a pair of functions, so that `feature_`, `covariance_`, `rgb_color` and `vector_` keep saying what their own bytes are through the `serialize` templates they already had and the layout stays defined where it was. The `--as-needed`-shaped mistake here would have been to write the layout out by hand in one place and let it drift from the five declarations that define it. **The rig JSON**: `read_stereo_rig_json` and `write_stereo_rig_json` were real cereal archives and are rapidjson now. The reader is unchanged in behaviour down to the exception type (`std::runtime_error`, cereal's base, not vital's) and the one optional field (`k3`, and only `k3`). The writer is byte-identical, including a **negative zero** in the translation that the recording found and nothing else could have (finding 1.27). Both are covered by eight tests plus the golden calibration case -- **which is new**: JSON had been the only one of the five formats `read_stereo_rig` dispatches on with no golden fixture at all, and it is the one whose parser this task rewrites. It is also the only source with fields the reader skips, so it is the one that would catch a reader that went positional. `record.py` could not express "an existing case gains an input", and can now. **Numbers**: 13,811 lines of cereal deleted; rapidjson, 15,134 lines and 35 headers, promoted out of `cereal/external` to `third_party/rapidjson` with its `CEREAL_RAPIDJSON_*` macros renamed back to stock. `git grep cereal` matches nothing outside comments that explain what the settings used to come from. 24 new tests, all green against cereal before the swap and against rapidjson after, with the test files' diffs empty across it. |
| P8-T07 | Trim `pipeline_framework` | P8-T03 | done (target restated) | this commit | **28,458 lines to 22,063.** The target was under 15,000; see the end of this entry for why that is the wrong number and what would be needed to reach it. What is done is the part the task text describes as conditional, and the condition held: `viame pipe-check --all` across all 292 shipped pipelines finds **zero** `cluster` blocks, and the tree contains no `.cluster` file at all, so `process_cluster` and everything behind it is gone -- the cluster bakery, creator, info and splitter, `loaded_cluster`, `provided_by_cluster`, the parser's four cluster productions, the seven cluster exception classes, the cluster factory, the port-mapping pass in `pipeline.cxx` (101 references, including a two-phase resolution loop for cluster ports mapped to other cluster ports), and the python bindings for all of it. `processes_clusters` went with them: a plugin whose whole job was to scan `DEFAULT_CLUSTER_PATHS` for `.cluster` files, and **the last directory-scanning loader left after P8-T03**. Also gone: the `pipe-config` and `pipe-to-dot` applets and the 900-line `export_dot` and 400-line `export_pipe` that existed only for them -- VIAME's own `pipeline` applet already does info, get, set, flatten and check, and on the include graph rather than the flattened result -- plus `bakery_display`, which nothing had called since it was imported, and the `sync` and `thread_pool` schedulers. Eight `removed.json` entries, each with the measurement behind it. **Recorded first, and it paid twice.** The task text asks for parser and scheduler unit tests "kept and passing"; kwiver shipped about thirty of them and **not one has ever run on this branch** -- they are gated behind `KWIVER_ENABLE_PYTHON_TESTS`, which also gates three trees whose fixtures earlier phases pruned, so turning it on does not configure (open question 2.12). So ten parser tests and three scheduler tests were written instead, against the code about to be trimmed. The parser ones took three of their cases from **doc comments rather than from what the shipped pipelines exercise**, and one of the three failed: `parse_attrs` claims `attr-list ::= attr | attr ',' attr_list` three lines above itself and could not parse the second production, because it accepted the comma and then looped without fetching the token after it. `[ro,local]` had never worked, which is precisely why no pipeline uses two flags -- and "no pipeline uses it" is this task's removal criterion (finding 1.28). Fixed in one line. The scheduler tests recorded that `sync` produced byte-identical output to `thread_per_process` before `sync` was removed, which is what makes it redundant rather than merely unused. 412/412 at each step. **Port frequency is gone.** A port could declare that it produced or consumed several data per step; the pipeline solved the whole graph for a consistent set of rates and each process turned its share into the stamp increment its edges advanced by. The only two processes that ever set one were `duplicate` and `skip`, examples of the feature, and no shipped `.pipe` named either -- so every port is 1:1 now and every increment is one. With it go `rational.h`, `check_port_frequencies`, `set_core_frequency`, two exception classes and the python `PortFrequency` bindings. **Two things came out of doing it.** Writing the recording first found that `skip_process` **deadlocks** -- it declares `1 + skip` and grabs `skip`, so a pipeline containing it never returns, with no error and no output; nothing has ever run it (open question 2.13). And the removal broke every pipeline in the build, because `set_core_frequency` was also what called `make_output_stamps()`: processes then failed their own `step()` precondition. **`ctest -L BASELINE` passed anyway** -- all five tests, `registry.json` clean and all 292 pipelines resolving -- because the baseline bakes pipelines and never steps one. The three-test scheduler recording written an hour earlier caught it in seconds (finding 1.29). **Process type aliases are added**, the one item in this task that builds rather than removes: `add_process_alias` plus resolution in `create_process` -- not in the bakery as the task text says, because `create_process` covers the embedded pipeline too -- so a renamed process is a rename in the baseline rather than a removal and an addition. Five tests. **The under-15,000 target is not reachable by removing unused paths, and the measurement says so.** 22,063 lines now, and every item the task text lists is done. What remains is live: 4,331 lines of exceptions across eight files, of which only 13 of 90 classes are unreferenced anywhere; `process.cxx` at 2,224 and `process.h` at 1,427, which are the port model, the config model and the stepping protocol every process in VIAME is written against; `pipeline.cxx` at 1,824, which is the engine; 2,742 lines of adapters, which are the embedded-pipeline API DIVE uses. The three remaining unused flags -- `flag_output_const`, `flag_input_mutable`, `flag_input_static` -- are each named by exactly one *example process demonstrating that flag* and by nothing else, but each is also working machinery in the port model (`flag_input_static` is what makes `grab_from_port` fall back to a config value), so they are kept on the same reasoning as `write_stereo_rig` and `$SYSENV{}`: removing public API that works is a phase 9/10 pruning decision, not a dependency-removal one. Reaching 15,000 means **rewriting** the process base and the exception hierarchy, which is P8-T09's subject, not this one's. Recommend P8-T07 close at 22,063 with the target restated against P8-T09, rather than either being missed quietly or met by deleting working API. |
| P8-T08 | Own CMake helper implementation | P8-T07 | done | this commit | **`cmake/kwiver_compat/` is gone: 56 files, 4,492 lines, replaced by nine in `cmake/viame/`.** `git grep -i kwiver_add -- cmake library tools` matches three lines, each a comment saying what the file it is in replaced. `examples/plugin_creation` builds against the install. **Recorded first, and the recording was wrong.** The helpers decide where every file goes, and nothing checked them, so the task opens with a manifest of what VIAME installs -- and the obvious way to take one, walking the install prefix, is wrong twice. The prefix is shared with fletch, so **4,439 of the 5,584 paths it recorded were not VIAME's** (`include/cppdb`, GDAL's headers); and `make install` only ever adds, so the tree also held `lib/cmake/kwiver`, dead since P5-T05, recorded as though something produced it. That second one made the check blind in the direction the task most needed: when the eighteen kwiver CMake files stopped being installed, it reported "0 gone, 6 new". It reads `cmake --install`'s own output now -- two seconds when up to date, exact about ownership, symmetric about removals -- and the manifest is 1,786 paths that include `configs/` and `examples/`, which the directory walk had missed entirely (finding 1.30). **Four groups.** *Targets*: the branches VIAME never takes are gone (`SKBUILD`; `LIB_SUFFIX` and `library_dir` are constant, so sixty lines of relative-path arithmetic is `..`), and so are the knobs no caller turns -- `no_export`, `no_install`, `no_version`, `no_export_header`, `component` were read out of the *caller's directory scope* and nothing sets them; they are keyword arguments now. `viame_add_plugin` takes `KIND`, so 26 call sites say `PROCESSES` rather than a path whose tail P8-T03 had to pattern-match. *Tests*: one function of kwiver's five survives; the rest drove an `IMPLEMENT_TEST`-scanned-by-regex convention no VIAME test uses. The setup nearly moved every test binary -- it computes its path from `KWIVER_BINARY_DIR`, and the obvious rename to `VIAME_BINARY_DIR` would have been wrong, that being `${CMAKE_BINARY_DIR}/build`. *Python*: 417 call sites. The configure step is a copy -- **no python module VIAME installs has a `@VAR@` in it** -- and still build-time, because editing a `.py` and running `make` is expected to work. An extension module no longer goes through the general library helper; its RPATH is computed from the module path's depth rather than by subtracting two absolute paths that only happen to agree, and is byte-identical to the old one for one-level and two-level modules. One mistake worth keeping: the copies first hung off the `python` target, which is not in `ALL`, so **none of them ran** -- 4 `.py` in a build tree that needed 428, with no word from the configure or the build, because a custom command nobody asks for is not a failure. *The rest*: `kwiver-configcheck`'s eleven probes are one, and it is the only one anything reads (`ABI_DEMANGLE`); the other ten test C++11 features in a C++17 build, so a compiler failing them could not have reached the check. The sprokit macro layer -- 944 lines across ten files -- had no caller outside itself. The `VITAL_MODULE_PATH` machinery went with it: P8-T03 removed module scanning and P8-T07 removed clusters, leaving `kwiver-include-paths.h` with two of its five macros still read. **What the config package installs changed on purpose**: kwiver's thirteen files and five directories of build-internal utilities are replaced by the six helpers a plugin could actually call. `examples/plugin_creation`, the documented way to write one, uses none of either -- it calls `add_library` and `target_link_libraries( kwiver::vital )`. 409 + 9 tests pass. |
| P8-T09 | Config and algorithm base simplification | P8-T08 | done | this commit | **Final line counts, which is this task's done-when**: `core_types` 35,908, `algorithm_framework` 31,827, `pipeline_framework` 22,063 -- 89,798 in all, of which 13,922 are python bindings and trampolines (28,944 / 25,269 / 22,063 without them). **Recorded first, because "keep `config_block` semantics" needs the semantics written down.** Every pipeline, algorithm and applet reads its parameters through that class and nothing in the tree said what it does; fifteen tests do now. **Three of my first guesses were wrong**, which is the whole argument for writing them before touching anything: `set_value( key, true )` stores `"1"` and not `"true"`, so a config written by C++ and one written by hand in a `.pipe` do not look alike; `bool` accepts `true`/`yes`/`1` and `false`/`no`/`0` case-insensitively and **not** `on`/`off`, which read as an obvious pair with the rest and are the first thing anyone tidying the list would add; and the cast failure is `bad_config_block_cast_exception`, the conversion's own `bad_config_block_cast` upgraded so the message can name the key. The two worth knowing are the ones nobody would check: **`subblock` copies and `subblock_view` does not**, so writing through one reaches the parent and the other does not; and `get_value` with a default is `noexcept` and swallows a present-but-unconvertible value as readily as a missing one, so a typo in a pipeline silently gives you the default. **What came out**: `config_block_formatter` had four entry points and one caller -- `set_prefix` and `generate_source_loc` were never called from C++ or from the python bindings that exposed them, so the prefix was always empty and the source location always printed, and `print` branched on constants; `format_block` was declared private and never defined, so a caller would have got a link error rather than an answer. Its output is byte-identical, which two recordings taken first say. Three macros in `pluggable_macro_magic.h` were referenced by nothing including itself -- `KWIVER_STRINGIFY`, `MAYBE_COMMENT`, and a `TEST_OPT_ARG` self-test of the variadic machinery that also put a file-scope `static int _test_opt_arg` in a header, one per translation unit, four hundred of them. **What stayed, and why**: `algorithm_capabilities` is used by `video_input_image_list` and `video_input_process`, so the task's "if unused" does not apply; `format_config_block` is an extension point whose own comment says it is for downstream tools, which is the call already made for `write_stereo_rig` and `$SYSENV{}`; `config_block`'s `get_enum_value`, `get_value_as_vector` and `get_name` have no in-tree caller and stay for the same reason, the task's instruction being to keep the semantics. `algorithm.txx` is untouched: all six of its entry points are used, 44 to 47 times each for the three `*_nested_algo_configuration` helpers. **A defect found and not fixed**: `close_loops:appearance_indexed` is registered, is in the baseline, and requires a nested `match_descriptor_sets` -- **the only one of the 45 interfaces in `algo/` with no registered implementation** -- so a pipeline selecting it could not configure. No shipped pipeline names it, so nothing has tried. That is the second instance of open question 2.13's shape in two tasks, and 2.13 now says what the check that would close it looks like. **One thing I broke and fixed**: `baseline:install` re-runs the install, which rewrites the prefix every other test reads through `setup_viame.sh`, and `baseline:pipes` failed once under `-j3` because of it; it is `RUN_SERIAL` now. 424 + 9 tests pass. |
| P8-T10 | Lazy python registration and startup budget | P8-T03 | done | this commit | **`viame runner --help` 2.72 s to 0.39 s, `registry-dump` 4.01 s to 0.69 s, both under budget.** Every python package now names what it provides instead of importing it: `__vital_algorithm_declarations__` is `( interface, name, description, "module:Class" )` and `__sprokit_process_declarations__` is the same without the interface, and `discovery.py` turns each into a stand-in -- a type for an algorithm, a closure for a process ctor -- that imports its module the first time something asks for an instance. Eleven packages converted, 74 algorithms and 21 processes. `module_loader` no longer scans a package that declares. **Two things the doing taught, both recorded as findings.** (1.31) The import being replaced did more than what it was for: `register_vital_algorithm`, which attaches `from_config`, `get_default_config` and `plugin_name` to an implementation class, ran as a side effect of the scan importing the module, so the first lazy version handed the factory a class missing all three -- registered fine, dumped fine, `AttributeError` at first `create()`. Caught by a golden recording that builds `srnn_tracker`, not by the baseline, which listed the name and moved on. (1.32) The package list lived in `setup_viame.sh`, and **four of its sixteen names were packages this tree does not install under any option**; a missing package is skipped at debug level, so the list failed open and had been wrong for years, with `registry-dump` reporting the variable's contents as fact. The list is now `BUILTIN_PLUGIN_PACKAGES` in `discovery.py` next to the code that reads it, `VIAME_PYTHON_PLUGINS` carries add-ons and nothing else, `SPROKIT_PYTHON_MODULES` is gone from the tree (which closes P8-T02's done-when grep), and the dump reports what actually loaded. Also removed: `get_python_plugins_from_entrypoint` read the same entry points through `pkg_resources`, 110 ms of import on every command -- a fifth of the budget -- to look for a hook nothing uses; it reads them through `importlib.metadata` now, which `discovery.py` was already using for the other group. **Two tests, because the claim can fail two ways.** `startup:budget` is the clock the task asks for (best of three runs, alone, since the budget is a claim about work and a loaded machine only adds noise upward). `startup:imports` reads `PYTHONPROFILEIMPORTTIME` and asserts what was imported, which fails identically on every machine: nothing heavy in `viame runner --help`, and no `torch` or `mmdet` in `registry-dump`. `cv2` is expected in the dump and allowed there -- a process's ports and config keys do not exist until it is constructed, and `gmm_motion_detector` declares its keys from an OpenCV algorithm's `default_params()`, so listing it means importing it. The task names `viame --version`, which is not a flag this tree has and never was; `viame help`, the same fast path, is measured in its place. |
| **Phase 9: python packaging** | `phase-09-python-packaging.md` | | | | |
| P9-T01 | Wheel CI | P5-T07 (can run in parallel with P6-P8) | superseded |  | A decision memo for open decision 9 is at `design/drafts/decision-09-wheel-index.md`: what the index is for, the 17 forks it would serve, what already exists (`VIAME_PYTHON_INDEX_URL` is wired to `--extra-index-url`, locks install `--no-deps`) and what does not (the forks are pinned nowhere in `forks.lock`, and no CI builds them -- the python-deps job turns PyTorch off because mmcv alone would exhaust its budget). It recommends proving the path on one pure-python fork before committing to P9-T02 or P9-T03, and warns against starting P9-T03 first: it deletes 160 MB across 19 submodules that three CMake files still reference. **Superseded 2026-09-28.** VIAME's own code ships as a `viame` wheel (`cmake/wheel`, `docs/wheels.md`) and the forks are built from their submodules against `forks.lock`, so nothing here needs an index of fork wheels to install. Whether the forks should still become wheels is restated as P9-T05. |
| P9-T02 | Vendored python -> wheels | P9-T01 | superseded |  | **Superseded 2026-09-28**, and it leaves a gap: `pydensecrf` and `panopticapi` are vendored under `library/object_detectors/learn`, excluded from the install and absent from `learn.lock`, and `cutler` imports `pydensecrf` unconditionally -- so `VIAME_ENABLE_PYTORCH-LEARN` cannot import it. `pydensecrf` also wants an `EIGEN_INCLUDE_DIR` that nothing has set since P6. Restated as P9-T06. |
| P9-T03 | Remove submodules and install-time patches | P9-T02 | half done |  | **The patching half is done and the submodule half is not.** `168a97c30` took the post-install patch step out of `viame_python_deps.cmake` on the rule that a package from an index is not modified; `cmake/packaging/patches/apply.py` is left in the tree, called by nothing. **That removal and the lock disagree about `kwimage`**: the fix the patch carried is upstream in 0.12.0 and the lock selects 0.11.6, which was checked by unpacking both wheels (P12-T03). 19 submodules remain. |
| P9-T04 | Lock file hygiene | P9-T03 | half done |  | **The locks are done and the CI job is not.** Sixteen locks, py3.10 and py3.12 by cuda12, cuda13 and cpu, plus forks, learn, sleap, colmap and test; `cmake/packaging/requirements/README.md` says how to regenerate them. Regenerated 2026-09-28 with no imaging library named. **Never installed from**: see P12-T02. No `pip check` test exists. |
| **Phase 10: install layout, platforms, packaging** | `phase-10-install-platforms.md` | | | | |
| P10-T01 | Install layout and setup script | P8-T09 | done | this commit | **The setup script half is done, and so is the single `libviame`.** `setup_viame.{sh,bat}` set what lite-build-system.md section 6 lists and nothing else. Gone: `QT_PLUGIN_PATH`, `VG_PLUGIN_PATH` and `VIDTK_MODULE_PATH`, for the Qt/VTK GUIs P1 removed; `KWIVER_PLUGIN_PATH_NO_DEFAULTS`, which nothing has read since P8-T03 took the scan out; `PYTHON_LIBRARY`, because `viame` and every library that embeds python link libpython directly, and the module loader falls back to the library the running interpreter reports -- **which was wrong as written, and is corrected in a later commit:** the fallback, `kwiver/vital/util/find_python_library.py`, returned an empty path on Debian and Ubuntu pythons, whose `LIBDIR` already contains the multiarch directory it then appended again, so every `viame` run logged `Cannot load python library from interpretor or env` at ERROR. Nothing failed -- the symbols were already there through the direct link, which is why no test noticed -- and it was found running a pipeline by hand for the release notes. The finder now tries a shared python's `INSTSONAME` and `LDLIBRARY` in `LIBDIR` as reported, then with the multiarch subdirectory, then `LIBPL`; `unit:algorithm_framework:find_python_library` fakes the Debian layout and a CPython built into the install, and fails on the old finder; and `$VIAME_INSTALL/python` on `PYTHONPATH`, a directory the install does not have. The dev and release templates stay separate -- which one is used is the packaging switch, P10-T05's. `KWIVER_DEFAULT_LOG_LEVEL` became `VIAME_LOG_LEVEL`, with the old name still read when the new one is unset, in the script and in `vital_logging.py` as in the C++ logger. That rename had to reach the 61 example and training scripts that set the old name after sourcing: the logger reads `VIAME_LOG_LEVEL` first, so an exported default would otherwise have overridden the level each script asks for. **`KWIVER_PLUGIN_PATH`, if set, is ignored with a one-time warning** from `register_external_plugins`, held to it by a new `external_plugins` gtest (nothing loads from the directory it names, the first call warns and the second does not). **DIVE**: its bundle reads `setup_viame.sh`/`.bat`, `viame_train_detector`, `configs/pipelines` and the `kwiver` executable, and no `KWIVER_*` or `SPROKIT_*` variable -- read out of `install/dive/resources/app.asar`, since the submodule is not checked out -- so none of this changes what DIVE sees. The smoke itself is done, run headlessly and approved as such (P1-T10). The done-when grep is a test now, `startup:environment`: it sources the script with both variable families cleared and fails on anything left behind, and was shown to fail on a copy of the script that exports `KWIVER_PLUGIN_PATH_NO_DEFAULTS`. Its first version passed without checking anything -- `add_test` splits a quoted argument at `;`, and `if ...; then` had several -- so it has none. `KWIVER_PYTHON_PLUGIN_PATH` still works: it is not set by the script, and removing it belongs with the `kwiver` shim in P11. Done-when for this half: `env | grep -c "SPROKIT\|KWIVER_PLUGIN"` is 0 after sourcing, and BASELINE, UNIT, CORE, GOLDEN and CRITICAL pass. **The single `libviame` is done** -- the fold P8-T03 deferred "with phases 1 and 2", both now finished. `viame_add_library` builds an OBJECT library wherever it would have built a shared one, when `VIAME_FOLD_LIBRARIES` is on; only VIAME's own configure sets it, so an out-of-tree plugin using the installed helper still gets the shared library it asks for. `viame_library` (output name `viame`) is built in `library/algorithm_framework/registry`, which is added last, from the generated registry and all 55 folded libraries. Every call site that builds a library is unchanged. What had to change is everything that is *not* folded -- executables, tests, python extensions, the test plugin module -- because CMake copies a directly linked OBJECT library's code into the target, and a process holding that copy beside libviame's has two plugin managers and two loggers. Those link through `viame_target_link_libraries`, which records the call and makes it at the end of the configure with each folded name replaced by libviame; deferred, because a test in `library/<dir>/tests` is defined before the libraries added after its directory. `viame_discover_gtests` and `viame_add_python_library` do this themselves, so what needed editing was 22 raw link calls: 17 python bindings, the `viame` and `kwiver` executables, two example detectors and the test plugin module. The config package is written rather than exported: `install( EXPORT )` would have had to describe the folded OBJECT libraries, which are not installed, so `viame-config-targets.cmake` defines an imported `kwiver::viame` and every name a plugin could link before -- `kwiver::vital` and the rest -- as an interface target meaning it. With nothing exported, the export bookkeeping went too: the export set and its name, `viame_export_targets` and the function that read it, `viame_libraries`, `NO_EXPORT`, and the install blocks that put the vendored static libraries and pybind11 in the export set. Those blocks did install something: `libdarknet.a`, `libminiz.a`, `libsvm.a` and `libtinyxml.a`, archives whose code is in libviame and which nothing outside the build links, so the manifest was re-recorded for their removal too -- and the first check of that cleanup, which looked for them under their target names rather than their output names, had said they were not installed. **Measured, not assumed:** the install's VIAME libraries went from 105 files to `libviame.so` and its two links, about 87 MB to 52.5 MB (38.5 MB stripped); `viame`, `kwiver`, the python extensions and the plugin example all link it, and none of them defines `plugin_manager::instance` or `register_builtins` itself; the registry dump is identical, 684 entries before and after with no entry changed; and `examples/plugin_creation`'s C++ plugin builds against the install and registers through `VIAME_PLUGIN_PATH`. **One real collision**, which separate libraries had hidden: the vendored darknet compiles its own stb in `image.c`, and `video_io`'s image codec compiled another; in one library the 40 `stbi_*` symbols clashed. The codec's copy is static now -- nothing outside that file calls it -- and in a single process the two copies had only ever been kept apart by symbol visibility. The external plugin test's "real library that is not a plugin" was `vital_config` and is libviame. **Not checked here:** Windows, where each folded library's export macro now relies on `<name>_EXPORTS` being defined by hand, and macOS, whose `-undefined dynamic_lookup` moved from `sprokit_pipeline` to libviame -- P10-T03 and P10-T04. **Left of the task:** `viame._core`. The 90 pybind11 extension modules are still 90; merging them changes every `kwiver.vital.types.*` import path, which is the python rename P11 and P11-T02b already own, so it moves there rather than being half done here. The DIVE smoke it waited on is done (P1-T10), run headlessly and approved as such; no DIVE code was touched and `packages/dive` was not initialised. Two things the build showed that are not this task's: every configure re-extracts all seven addon archives with an unconditional `tar xzf`, about 4 GB for SAM3 alone, and on a shared machine that extraction was killed twice for memory; and the fold's rebuild of 173 objects, 132 of them pybind11, needed `-j2` beside a running pipeline. Done-when for this half: one VIAME library installed, the install manifest re-recorded for it, and BASELINE, UNIT, CORE, GOLDEN and CRITICAL pass. |
| P10-T02 | CMakePresets | P10-T01 | done | | **`CMakePresets.json` replaces the seven `build_cmake_*.cmake` cache fragments, which are deleted.** Hidden presets carry what each fragment carried -- `base`, `gpu`, `cpu`, `desktop`, `linux`, `container` (the Docker fragment) and `web` -- and the visible ones compose them: `linux-gpu`, `linux-cpu`, `windows-gpu`, `windows-cpu`, `macos`, `docker` and `docker-web`, each with a build preset that installs, and a `linux-gpu` test preset that runs CRITICAL. lite-build-system.md section 2 named a flat list; it now names these. **What the presets encode is what the fragments meant, which is not what they did.** `cmake -C a -C b` keeps the first value a variable is given -- a plain `set( ... CACHE ... )` does not overwrite an existing entry -- so `build_cmake_cpu.cmake`, always given after `build_cmake_base.cmake`, changed nothing: checked by configuring a throwaway project with `build_server_rocky_cpu.sh`'s four fragments, which left `VIAME_ENABLE_CUDA`, `CUDNN`, `PYTORCH-LEARN` and `PYTORCH-ULTRALYTICS` all ON. Every CPU build, Linux and Windows, was configured with CUDA, and the Windows helper that turned fragments into ctest options reproduced it deliberately. In a preset a later block overrides an earlier one, so `linux-cpu` and `windows-cpu` are CPU builds now -- a behaviour change on purpose, and the only one. Held to that by a comparison run through `cmake -P`: each old fragment combination, expanded as it was meant, against its preset -- nine of them, every CI and Docker combination and macOS, all identical, with the CPU difference printed rather than hidden. Four names were dropped because nothing in the build declares them: `VIAME_DOWNLOAD_MODELS-PYSOT`, `-MOUSS` and `-PYTORCH` (not in the add-on CSV or `configs/add-ons`) and `VIAME_ENABLE_TENSORFLOW`, which went in P1 but `build_server_docker_everything.sh` still passed. **The scripts configure from presets** -- `cmake -S .. -B . --preset <name>`, keeping the build in `build/` where their install and tarball steps look -- and `build_server_mac.sh`'s fifteen hand-written flags are the `macos` preset, reproduced exactly rather than folded into `base`, which would have turned on ONNX, COLMAP and SAM3 for a platform P10-T04 owns. The Windows dashboard scripts cannot use `--preset`, since `ctest -S` configures from an options list, so `build_common_functions.cmake` now reads `CMakePresets.json` with `string( JSON )`, follows `inherits`, and turns a named preset into that list; the scripts name `windows-gpu`, `windows-cpu` or `base` and `gpu`, and the release workflow's Windows step inserts `ci` where it inserted the GitHub fragment. **Not deleted: the `build_server_*` scripts themselves**, which the task also names. They are the release pipeline -- the workflow runs `build_server_rocky.sh` and `build_server_windows.bat`, five Dockerfiles run the Docker and Rocky ones, and `build_common_functions.sh` installs dependencies, gates on CRITICAL and packages -- and what replaces them is P10-T03's Windows work and P10-T05's single Dockerfile and cpack. Deleting them here would leave releases with nothing to run. **Documentation**: there is no `docs/manual/building.md`; the manual's building page is an include of `examples/building_from_source/README.rst`, rewritten from its CMake section on for presets -- configure, build, test, the preset table, overriding, `CMakeUserPresets.json` (now in `.gitignore`), what the release presets need from the machine -- and without the super-build, fletch, VXL, Matlab, Boost, `VIAME_DISABLE_GPU_SUPPORT` and VS2015 material it still carried. Its grid tables were checked for alignment by script, as docutils is not installed here. **Done-when, as far as this machine goes:** `cmake --preset linux-gpu` configured and generated on this machine, with the preset's values in the cache and the install prefix at `build/linux-gpu/install`, and `cmake --build --preset linux-gpu --target vital_util` built -- with four settings overridden that need Node.js 22, the network or a from-source CPython (`VIAME_INSTALL_PYTHON_DEPS`, `VIAME_ENABLE_DIVE`/`VIAME_BUILD_DIVE_FROM_SOURCE`, `VIAME_BUILD_PYTHON_FROM_SOURCE`, `VIAME_DOWNLOAD_MODELS`), and the CUDA toolkit and cuDNN paths passed as the Rocky build servers pass theirs: without them `find_package( CUDA )` finds nvcc but not the headers. The done-when as written -- `cmake --preset linux-gpu && cmake --build --preset linux-gpu` with nothing overridden -- was not run: `linux-gpu` builds DIVE from source, which needs Node.js 22 (this machine has 18), builds CPython and installs every python lock from the network, and a fresh full build beside the long pipeline job on this machine is the memory problem the fold already hit twice. The release builds run exactly that configuration, and the first of them is the check. |
| P10-T03 | Windows | P10-T02 | in-progress |  | **`VIAME_PYTHON_STANDALONE`, the part of this task that can be built and checked on Linux, is done; the MSVC build, `install(RUNTIME_DEPENDENCY_SET)`, the MSI and the DIVE Windows smoke need Windows.** `cmake/viame_python_standalone.cmake` downloads a pinned python-build-standalone CPython -- release 20260901, 3.12.14, with each platform's SHA256 from that release's SHA256SUMS: Linux x86_64 and aarch64, macOS arm64 and x86_64, Windows x86_64 -- verifies it, and unpacks it into `<install>/python` once, behind a stamp as the add-on packs are; FindPython is then pointed at that interpreter and nothing else, exact version. It and `VIAME_BUILD_PYTHON_FROM_SOURCE` refuse to be on together. The setup scripts put `$this_dir/python/bin` ahead on `PATH` -- the script applets run `python` by name -- and `python/lib` on `LD_LIBRARY_PATH`, since libviame and the extension modules link libpython, only when it is on: a system-python build's script gains nothing. `windows-gpu`, `windows-cpu` and the MSI script use it, where `VIAME_BUILD_PYTHON_FROM_SOURCE` was set and the from-source recipe refuses to run on Windows at all. `linux-gpu` and `linux-cpu` keep building CPython from source until a full release build has been made with the standalone one. **Checked on this machine**, in a separate tree: the first configure unpacked the archive and the second did not (45 s, 16 s); FindPython found `<install>/python/bin/python3`, exact version 3.12.14, with its headers and `libpython3.12.so`; a target compiled with `-isystem <install>/python/include/python3.12`; after sourcing the generated setup script `python` was that interpreter, with ssl, sqlite3, ctypes and lzma, `pip` was its pip, and `python/lib` was on `LD_LIBRARY_PATH`; and a copy moved elsewhere still ran, reporting its new prefix. Against it, libviame and the `kwiver.vital.types` extension were built (483 compiles), both linking `libpython3.12.so.1.0` from `<install>/python/lib`, and the standalone 3.12.14 interpreter loaded the extension, built an `Image` from a numpy array and read it back as one. `merged-build`, on the system python, regenerated a setup script that differs only in where `PYTHON_INSTALL_DIR` is set, with the install manifest unchanged, `startup:environment` and BASELINE, UNIT and CORE passing. **Found 2026-09-28**: `build_server_windows_msi.cmake` has stages 6 and 7 for VIVIA and SEAL, both removed in P1, and sets eight options nothing reads -- `VIAME_BUILD_{FLETCH,KWIVER,PLUGINS}_DIR`, `VIAME_BUILD_{PYTORCH,TORCHVISION}_FROM_SOURCE`, `VIAME_ENABLE_{GDAL,SEAL,VIVIA}`. Left as they are on the user's instruction; decisions 11 and 12 in `lite-completion.md`. **Built on Windows 2026-09-28**, MSVC 19.50 (VS 2026 Community 18.2.1), Ninja, CPU configuration, `VIAME_PYTHON_STANDALONE` 3.12.14, `VIAME_INSTALL_PYTHON_DEPS=OFF` as the locks are Linux locks. Configure, build (853 targets), install, `wheel` and a pip install of the result all pass; `viame-0.23.4-cp312-cp312-win_amd64.whl`, 391 files, 8.4 MB, imports native code and runs its applets in a clean venv. `dumpbin /dependents` on `viame.dll`: python312, VCOMP140, MSVCP140, VCRUNTIME140, the CRT api-ms-win-* set, WS2_32, KERNEL32 and SHELL32 -- no OpenCV, VXL, FFmpeg or zlib, so the dependency work holds on this platform too. No CUDA in that list because this was a CPU build; the GPU one is not done. **Twelve defects, each with its finding (2.85 to 2.92).** Compile and link: `unistd.h` and `access` in `file_system.cxx`; `M_PI` without `_USE_MATH_DEFINES`; a constexpr captured implicitly in `statistics.h`; four generated bindings spelling `int64_t` and `size_t` as their LP64 underlying types; four self-referential `namespace algo = viame::algo` aliases left by P11; `gethostname` needing `ws2_32`; `ocv_measure_objects_process.h` using the wrong library's export macro, the only such file in the tree. Build system: `MSVC` is true for Ninja, so `CMAKE_CONFIGURATION_TYPES` put the libraries in `bin/Release` and the executables in `bin/`; `file( CREATE_LINK SYMBOLIC )` needs a privilege an ordinary account does not have, and now falls back to a junction; the install put the python package in `lib/python3.X/site-packages`, which folds into `Lib/` by case and is not where a Windows interpreter looks, leaving the package in a different site-packages from its own egg-info; `download_viame_addons.csv` was only installed on POSIX. Wheel: `build_wheel.py` crashed printing the platform tag, because `audit_platform` returns no glibc floor on Windows; the tool launchers set no `PYTHONPATH`, and an embedded interpreter does not inherit the environment pip installed it into -- 7 algorithms, 22 processes, one scheduler and one python module silently absent from the registry, with the tool exiting 0. Runtime: `find_python_library` had no Windows branch, so every run logged an ERROR; and the preload it feeds is POSIX-only anyway, so the whole step is now scoped to where the mechanism exists. Tests: `gtest_discover_tests` runs each binary at build time, where no `python3X.dll` is on PATH -- all 39 exited 0xC0000135 and failed the build, so `DISCOVERY_MODE PRE_TEST` on Windows; and `viame_add_test` ran `call setup_viame.bat` under `bash`. **ctest: 502 of 614 pass.** Of the 112 that do not, about 80 are `ModuleNotFoundError` for PIL, scipy, sklearn, av, torch, kwimage, kwarray, ubelt, shapely and yaml -- the python dependencies this configuration deliberately did not install -- and the rest are POSIX assumptions in test harnesses rather than in VIAME: `.sh` examples, `baseline:*` still invoking bash, a plugin path joined with `:`, and `file_is_full_path( "/a/b" )`, which is false on Windows because a rooted path with no drive is not absolute there. No failure was traced to the ported algorithms. **Not done:** the GPU build, `install( RUNTIME_DEPENDENCY_SET )`, the MSI, the DIVE Windows smoke, and `tests/baseline/install.txt`, which lists `.so` paths and so cannot pass here by construction -- it needs the per-platform manifest that is still a decision. **Also done here:** `VIAME_PYTHON_STANDALONE_VERSION` now selects 3.10 to 3.14 from a generated pin table (`cmake/wheel/update_python_pins.py`, with a `--check` mode), and both `build_matrix` scripts default to those downloaded interpreters rather than requiring five installed pythons. 3.11.16 was configured and resolved exactly; only 3.12 has been built through to a wheel. **Finding 1.25's two files were read, as it asked.** `register_python.cxx`'s `GetModuleFileNameW` buffer count was already corrected; `python_script_applet.cxx` was not -- its `CreateProcessA` command line escaped every backslash, which is not the rule, so any argument containing a space arrived with its separators doubled. Fixed and checked against `CommandLineToArgvW` (finding 2.93). Both branches now compile for the first time. **Run against a release, 2026-09-28.** Four pipelines through the wheel and through the v0.23.3 Windows desktop build, each side using its own copy of the pipeline: `detector_simple_hough` identical byte for byte, `detector_gmm_motion` one polygon vertex of 21 out by a pixel, `detector_calibration_target` 240 corners with a median displacement of 0.001 px and two outliers at 1.07 and 3.27 px, and `detector_motion_three_frame_diff` refusing to configure because `detect_heat_map` here has no `closing_radius` -- a dropped config key that moves the detection count from 78 to 109 on the desktop build, findings 2.95 and 2.96. Running them also found that a wheel could not resolve a pipeline's `include` from anywhere but the pipelines directory, since the tools are not one level below the prefix (2.94); fixed on `main` and merged. **The CUDA wheel was built and exercised**: `viame-0.23.4+cu12`, with `VIAME_ENABLE_CUDA_KERNELS=ON`, fat-binary sm_60 to sm_90. In a venv holding only the `nvidia-*-cu12` wheels, `viame.image_kernels.cuda.available()` is true and a Gaussian ran on a GTX 1080 Ti with `cudart64_12.dll` resolved from `site-packages/nvidia/cuda_runtime/bin`, not from the system CUDA 12.8 on the same machine -- which is the whole of what `_add_windows_dll_directories` is for, now demonstrated rather than reasoned about. **Second sweep, 25 pipelines.** It found the one that mattered: `file_system.cxx` hardcoded `/` as the separator, so `filename_path` of a native Windows path returned no parent and `image_io::save` refused to write -- `filter_enhance` and `filter_debayer` produced nothing, with an error naming no file. Fixed by normalising to forward slashes as kwiversys did (2.97); both pass now and no wheel-only failure remains. Also fixed: every executable in the build tree needed `python3X.dll` on PATH, so a plain `ctest` gave 0xC0000135 and a modal Windows dialog per test -- the DLL is copied beside them at configure time now, and `ctest` works in a fresh shell. **Still open and not fixed:** `ocv_calibration_targets.detect_chessboard` finds the board in two of six standard `checkerboard_8_5` images where OpenCV finds all six, falls back to dot detection, and so emits corners with no `stereo3d_*` world coordinates -- `utility_calibrate_single_camera` then writes no `calibration.json` or `intrinsics.yml` and exits 0 (2.98). Image outputs agree to a ±3 JPEG-decode floor, with CLAHE and 16-bit normalisation amplifying it to 40 and 84 (2.99). **33 pipelines, driven properly.** The seven that had failed on both sides were the harness, not the code: three are templates wanting a VIAME CSV in `[INSERT_ME]`, three read `detections.csv` from the working directory, and `common_image_stabilizer` is a fragment with no input or output that cannot run alone. Six now pass on both; driving them also showed `utility_link_detections_default` failing on the *desktop* and passing here, because v0.23.3 ships it including `common_seamap_tracker_v2.5.pipe`, which is not in that release (2.100). **Four wheel-only failures remain, from two causes**: `closing_radius` (2.95), and the chessboard finder (2.98), which besides silencing `utility_calibrate_single_camera` also gives `stereo_detect_calibration_target` world coordinates for 162 of 301 corners against 432 of 432, so `stereo_calibrate_cameras_default` and `_fast` die in `cameras_calibration` with `LinAlgError: SVD did not converge`. Everything else agrees exactly or within a documented tolerance (2.101). **The differences, worked through.** `closing_radius` restored to `detect_heat_map` with a disk element settled against the release, and a test that fails if the key is accepted and ignored. `MEETING_TOLERANCE` 0.3 to 0.6, which takes the standard boards from 2 of 6 to 6 of 6 and is inside the plateau on both board sets (2.102); `utility_calibrate_single_camera` writes its calibration again, and corner agreement goes from 89.6% within 0.01 px with a 3.27 px outlier to 98.8% and a 0.69 px worst case -- the outliers were the dot fallback, not sub-pixel noise. `file_is_full_path` asks kwiversys's question rather than `fs::path::is_absolute`'s, which differ on Windows, so all 20 file_system tests pass. The plugin-path test splits on the platform separator: all 11 external_plugins tests pass. UNIT is 509 tests, 26 failing, and with the optional components this configuration leaves out (ONNX, torch, sklearn) accounted for, nothing failing is a difference from the release. **Left, with reasons (2.103):** the stereo boards at 3 of 8, which is quad detection on noisy photographs and wants the synthetic generator extended before it is touched; single-camera fx differing by 3%, where this branch fixes the aspect ratio and principal point by a progression it reproduces deliberately and the release does not; and the ±3 JPEG decode floor, which is two decoders and not a defect. |
| P10-T04 | macOS | P10-T02 | todo | | |
| P10-T05 | Docker images and release packaging | P10-T02 | done | |**Done.** Both images are built from `docker/Dockerfile` on this machine and gated with `--gpus`. `viame-lite:web`, 13.6 GB: CRITICAL passes, two tests run -- image enhancement and netharn training -- and five skip for the model packs a web image does not carry. `viame-lite:default`, 14.2 GB, built as the `default` stage is, `FROM` the web image plus `download_viame_addons.sh DEFAULT-FISH GENERIC`: six run and pass, and `TestMeasureViaDefaultFish` skips because the published DEFAULT-FISH archive predates the stereo pipeline rename its script runs -- main downloads the same archive into the same image, and the fix is to publish the pack again (lite-findings 2.12), which is a release step. `build_server_docker_default.sh` requires every test to run in the default image, so it reports that skip as a failure. **Getting there took eight fixes, each its own commit**: the CUDA base had to be one the torch wheels are built for (12.6.3, not 12.9.1, which only passed on main because it built PyTorch from source) and its architecture list what nvcc 12.6 has; the build context had to leave out what a clone does not carry, since `packages/downloads` here holds links into another tree that point at nothing in the image (1.7 GB to 246 MB); darknet's link to `libcuda.so.1` had to go, or nothing linked with libviame loads without a driver -- not a test binary gtest discovery runs inside `docker build`, not `viame` on a CPU-only host; the build scripts had to install, which the superbuild did as it built; the python locks had to be per python version, since a 3.10 lock silently leaves nine packages out of a 3.12 install; the fork conditions with more than one word had to be split, or imgaug, mmdeploy and darknet-to-pytorch-onnx are never built; the fork wheels had to install `--no-deps`, or mmdeploy brings a second cv2 that needs libGL and yolo brings triton and wandb; and the forks had to be given the environment that compiles their code, after which sam2's Windows-only patch had to stop being copied on Linux. A ninth fix came out of the same runs: a process that threw hung the pipeline instead of failing it (2.13). In the image: `mmcv._ext`, `sam2._C` and `imgaug` import, cv2 is the contrib headless build alone, and triton, wandb and mmengine are not installed. The `everything` image and pushing are not done here. |
| P10-T06 | Release notes and migration guide | P10-T05 | awaiting review | this commit | **Drafted, not applied.** `RELEASE_NOTES.md` is the user's file to edit, so the text sits in `design/drafts/release-notes-p10t06.md` for them to take, change or discard. It is a `v0.24.0 (unreleased)` section in the file's own style -- five one-line bullets -- and a `Migrating from v0.23.x` guide covering the six things the task names. **It leads with the fact that most readers have nothing to do:** no `.pipe` or `.conf` in `configs/`, and no add-on, names any renamed thing, because they name algorithms and processes and those names did not change. What changed is the surface an out-of-tree plugin compiles and imports against. **C++**: include paths moved and are *not* aliased (`<vital/types/image.h>` is `<viame/core_types/image.h>`, `<sprokit/pipeline/process.h>` is `<viame/pipeline_framework/process.h>`), and the draft says plainly that an `include/vital` left in an upgraded prefix is residue -- `make install` only ever adds -- so code including it compiles today and fails on a clean install. Namespaces *are* aliased by `<viame/compat/kwiver.h>`, which fixes a spelling and never an `#include`. Either target name links. **Python**: the package is `viame`, 24 old module names import to the same module object, and two names changed spelling rather than path (`KwiverProcess` is `ViameProcess`, `viame.util.VitalPIL` is `viame.util.pil`). **Environment**: the eight pairs, new name first, old one warned about once. **Removed names**: all 159 with reasons in `removed.json`, plus the 18 applets renamed upstream rather than removed (`check-gpu` is `viame gpu`), which the removal ledger was the only record of. **Every checkable claim was checked**: the four include paths resolve in the install, the twelve shim targets are defined, the alias table has 24 entries mapping as quoted, `removed.json` has 159 and all 18 rename reasons parse, `examples/plugin_creation/cxx` configures against the install with its `kwiver::` links resolving, and every `viame` import in the python example loads. |
| **Phase 11 (optional): rename to viame** | `phase-11-rename.md` | | | | |
| P11-T01 | C++ namespace rename | P10-T06 | done | | **Done, for the namespaces.** `design/scripts/rename_namespaces.py` rewrote 1216 of 1301 C++ sources -- `kwiver::vital` to `viame`, `kwiver::vital::python` to `viame::python`, `kwiver::arrows::<a>` to `viame::<a>`, `kwiver::tools`, `kwiver::sprokit` and `sprokit` to `viame::pipeline`, and the processes declared straight in `namespace kwiver` with them -- and `design/scripts/test_rename_namespaces.py` holds the nineteen shapes it had to get right, each taken from the tree: the collapsing pair, both brace styles, joined forms, a leading `::`, `using namespace`, sibling namespaces where one collapses, two closed on one line, and braces inside strings, comments and raw strings. What it refuses -- two openings on one line -- it names. Three things in the tree were not namespace text and each broke the build once (lite-findings 2.16): a qualified name split across a macro's line continuation, two implementations of the same KRTD functions told apart only by their namespace, and an interface registered under its mangled type name. **Green:** the build and install are clean, BASELINE, UNIT and CORE pass 444 of 444, GOLDEN and CRITICAL 9 of 9, and `examples/plugin_creation/cxx` builds against the install twice -- once on the new names, and once written in `kwiver::vital` with `<viame/compat/kwiver.h>` included, which is the shim decision 8 keeps for one release. Two baselines were re-recorded, each a diff a person can read: the install manifest lost the deleted duplicate header and gained the compat one, and the registry's one typeid-derived interface key moved from `N6kwiver...` to `N5viame...` with the same algorithm under it. **The target pass landed too.** `design/scripts/rename_targets.py` renamed the seventeen kwiver-era targets after their library directories -- `vital_algo` to `viame_algo`, `sprokit_pipeline` to `viame_pipeline_framework`, and the rest -- which renames with them every export macro `generate_export_header` derives from a target name (`VITAL_TYPES_EXPORT` to `VIAME_CORE_TYPES_EXPORT`, 174 uses), every generated header (`vital_types_export.h` to `viame_core_types_export.h`), and the two hand-written files that shared a target's name. 404 files. The `kwiver::` spellings stay: the alias loop maps each old name to its new target, and the installed config defines `viame::<new>` alongside `kwiver::<old>`, which is the shim decision 8 keeps for one release. **Five things wear a target's name without being one, and each broke something before it was excluded**: a directory (`add_subdirectory( vital )`), a target name derived from a directory (`python-vital.modules-modules`), a python module's install path (which put the whole package in `site-packages/kwiver/viame_algorithm_framework/` and broke every import), a python file's own `from . import vital`, and prose in comments about kwiver's vital tree. The script now leaves all five alone and is idempotent on the renamed tree. **Green**: BASELINE, UNIT and CORE 444 of 444, GOLDEN and CRITICAL 9 of 9, the install manifest unchanged, and `examples/plugin_creation/cxx` builds against the install both on the new names and written in `kwiver::vital` with the compat header. |
| P11-T02 | Python module rename | P11-T01 | done | this commit | **Done, with P11-T02b in the same commit.** `design/scripts/rename_python_modules.py` rewrote 1,509 names in 417 files: `kwiver.vital.types` to `viame.types`, `kwiver.vital.algo` to `viame.algo`, `kwiver.sprokit.pipeline` to `viame.pipeline`, `kwiver.sprokit.pipeline_util` to `viame.pipeline.util`, `kwiver.vital.vital_logging` to `viame.log`, and the entry point groups with them. It also rewrote the 121 C++ `py::module::import( "kwiver.vital.config" )` strings, which a python-side rename would not touch, and two identifiers whose spelling carried the old name: `KwiverProcess` became `ViameProcess` and `viame.util.VitalPIL` became `viame.util.pil`. The package root moved by deleting three `set( kwiver_python_package "kwiver" )` lines rather than by editing 152 call sites (lite-findings 2.17). 19 fixtures, six of which assert that something does **not** change -- a plugin name that merely starts the same way, a URL, a source path, an env var that is P11-T03's. **Two rename bugs it had, both found by the build and both recorded**: the identifier table shared the dotted table's lookbehind and so skipped `viame.util.VitalPIL`, leaving eight files importing a module that no longer existed (2.20), and a class alias was missing, so every out-of-tree `class X( KwiverProcess )` broke until `base.py` gained `KwiverProcess = ViameProcess` for one release. **The `kwiver` package is the shim**, 24 aliases generated from the rename's own table by `design/scripts/build_kwiver_aliases.py` so the two cannot drift; `kwiver.vital.types is viame.types` is `True` -- one module object, not a second copy -- and with the shim removed entirely the tree still imports, registers and dumps, so nothing in it depends on the old names. |
| P11-T02b | Dissolve `python/` into `library/` | P11-T02 | done | this commit | **`python/` does not exist.** 266 files moved: `vital/types` was already in `library/core_types` and `vital/algo` in `library/algorithm_framework/algo`, and the rest followed -- `config`, `io`, `util`, `modules`, `plugins`, `plugin_management`, `applets`, `exceptions`, `test_interface` into `library/algorithm_framework/`, `sprokit/{pipeline,pipeline_util,adapters,schedulers,processes}` into `library/pipeline_framework/`, `tools` into `tools/`, and the two test packages into `library/*/tests/python/`. Fifteen bindings took a `_python` suffix because they collided outright with the C++ they bind (2.18). `python/kwiver/arrows` was deleted rather than moved: 45 files behind a commented-out `add_subdirectory` that nothing had built since kwiver-v2. What was packaging rather than code -- `requirements/`, `patches/`, `setup.py`, `pyproject.toml` -- moved to `packaging/`. **Three things broke and each is recorded**: four generated export headers needed `viame_lite_generated` to be republished under the `viame/` prefix; a quoted sibling include still named a renamed file; and `install( DIRECTORY )` began sweeping `__pycache__` into `include/` now that `.py` sits beside `.h` (2.21). **One regression was mine and is restored rather than recorded away**: the entry point metadata was declared only by `python/CMakeLists.txt`'s `egg_info` step, so deleting that directory silently unregistered `PythonImpl` and `PythonTheyImpl` (2.22); `packaging/CMakeLists.txt` writes it again. **Green:** BASELINE, UNIT and CORE 444 of 444, GOLDEN and CRITICAL 9 of 9. The install manifest is re-recorded -- the whole `site-packages/kwiver` tree became `site-packages/viame`, 88 extension modules moved with it, and `viame.egg-info` replaced `kwiver.egg-info`; 155 paths added, 148 gone. `registry.json` and `pipes.json` are **not** re-recorded: both compare clean, and the drift visible in `pipes.json` by hand is a dirty prefix plus three earlier commits, not this change (2.19, 2.23). |
| P11-T03 | Env var and log-level rename | P11-T02 | done | this commit | **The rename is done, and so is its done-when.** Most of this task was already standing: P8-T04 made `VIAME_LOG_LEVEL` primary with `KWIVER_DEFAULT_LOG_LEVEL` behind it, and `VIAME_PLUGIN_PATH` has read `KWIVER_PLUGIN_PATH` with a once-per-process warning since P8-T03, `test_external_plugins.cxx` asserting that it warns on the first call and not the second. What was left was six variables with no `viame` name at all, and they have one now, the old name still read and reported once: `VIAME_PIPE_INCLUDE_PATH`, `VIAME_NO_PYTHON_MODULES`, `VIAME_PIPELINE_RUNNER`, `VIAME_PYTHON_PLUGIN_PATH`, `VIAME_PYTHON_LOG_LEVEL`, `VIAME_PYTHON_COLOREDLOGS`. Two helpers hold the rule rather than six copies of it -- `viame::get_env_renamed` and `viame::environment_path_renamed` in `viame_util`, which can warn because it links `viame_logger`, and `viame.util.env.get_renamed` in python. `tools/pipeline.py` reads its pair inline instead: it is installed into `configs/` and run on its own, and imports nothing from VIAME. **One pair is deliberately silent.** The logger resolves its own level while it is being built, and `viame_logger` cannot link `viame_util` without closing a cycle; the setup scripts fold the old name into the new one before anything reads either, so a sourced environment never reaches the fallback (lite-findings 2.24). **Green:** BASELINE, UNIT and CORE 449 of 449 -- four new `file_system` cases and seven for the python helper, and `startup:environment` now clears the phase 11 names too so it stays hermetic -- and GOLDEN and CRITICAL 9 of 9. The install manifest gained one line, `viame/util/env.py`. **Its done-when is met.** The release notes are drafted (P10-T06, in `design/drafts/`), and the DIVE smoke was run headlessly and approved as such (P1-T10) -- no DIVE code was touched and `packages/dive` was not initialised. |
| **Phase 9, restated** | `phase-09-python-packaging.md` | | | | |
| P9-T05 | Decide whether the forks become wheels | - | todo | | Open decision 9, asked again with what is now known |
| P9-T06 | Make `VIAME_ENABLE_PYTORCH-LEARN` importable | - | todo | | |
| P9-T07 | Submodules that nothing builds leave the tree | P9-T05 | todo | | |
| **Phase 12: what the assessment found** | `phase-12-followups.md` | | | | |
| P12-T01 | Configure every shipped pipeline | - | todo | | The largest gap in the verification: `pipe-check` resolves names and does not construct a process |
| P12-T02 | Install the python dependencies from the regenerated locks | - | todo | | |
| P12-T03 | Move `kwimage` to a version that carries its own fix | P12-T02 | todo | | |
| P12-T04 | Check every fork | - | todo | | Six of nineteen submodules are checked out on the reference machine; `sam3` is known to need a patch |
| P12-T05 | Finish the names | - | todo | | The build flags are done (`622112918`); `opencv_yaml`, `compat/opencv` and the prose are not |
| P12-T06 | Torch and torchvision from source | P12-T02 | todo | | Wanted back by the user 2026-09-28, for a CUDA the index does not publish |
| P12-T07 | Installs that do not accumulate | - | todo | | |
| P12-T08 | A colour recording wider than a vector | - | todo | | |

## Decisions taken

| Date | Decision | Chosen by | Where recorded |
|---|---|---|---|
| 2026-09-15 | Open decision 8: **do the phase 11 rename**, and the `kwiver` shim lasts one release. `kwiver::vital` becomes `viame`, `sprokit` becomes `viame::pipeline`, `kwiver.vital.types` becomes `viame.types`; the compat header, the `kwiver` python package and the `kwiver::` CMake target names ship in the release phase 11 lands in and are removed in the next. This is what unblocks dissolving `python/` into `library/`, which the user asked for during P2-T04 | user | design/lite-plan.md 7.8, design/tasks/phase-11-rename.md |
| 2026-09-09 | Open decision 1: PyPI wheels stay acceptable, so the phase 4 PyAV reader and the phase 7 `opencv-python-headless` fallback are both in scope. The user's rule is that every dependency not on PyPI gets merged into `library/` | user | STATUS.md, lite-plan.md section 7 |
| 2026-09-09 | Open decision 3: drop `kw_archive_writer`. It was the last VXL user in kwiver's sprokit processes and keeping it meant reproducing VXL's `vsl` binary serialisation byte for byte | user | tests/baseline/removed.json, STATUS.md P3-T07 |
| 2026-09-09 | Converted code goes straight into `library/` per `lite-library-layout.md` rather than into new `plugins/` directories to be moved in phase 2 | user | library/, STATUS.md P3-T07 |
| 2026-09-09 | Follow the design documents rather than inventing implementations: the `vidl_ffmpeg` C++ wrapper was dropped in favour of the alias the plan specifies, with the gap recorded in `pending.json` | user | STATUS.md P3-T12 |
| 2026-09-09 | Phases 0 and 1 build only the VIAME project against the reference `main` superbuild's fletch/kwiver rather than rebuilding the superbuild; phase 1 replaces the arrangement | agent, build cost | STATUS.md "Build arrangement" |
| 2026-09-09 | `pipe-check --all` reads the install tree rather than extracting add-on zips | agent, P0-T03 | STATUS.md P0-T03 note |
| 2026-09-09 | Baseline is a CUDA build only; the CPU union is deferred to P0-T06 | agent, P0-T04 | STATUS.md P0-T04 note |
| 2026-09-09 | Dependency removal comes before the restructuring: phase 3 onward runs against the existing `plugins/` tree, and phases 1 and 2 move the resulting code afterwards. Neither phase 1 nor phase 2 removes a dependency, and both are large; going at the dependencies first gets the reduction sooner at the cost of the layout move carrying a little more | user | STATUS.md, this row |
| 2026-09-09 | `vidl_ffmpeg` is used, by VIAME's own tooling rather than by any shipped pipeline, and cannot be aliased to the `ffmpeg` reader: no shared config keys. P3-T12 writes a bridge | agent, P3-T07 | tasks/phase-03 P3-T12 |
| 2026-09-09 | `vxl` image_io is not aliasable to `ocv`, contrary to lite-removals.md §1: `ocv` declares no config keys at all, and 56 pipelines set `force_byte`, one of the two options whose behaviour actually differs. P3-T06 writes a `core` image_io in VIAME keeping all five keys instead | agent, P3-T06 | tasks/phase-03 P3-T06 |
| 2026-09-09 | `vxl_white_balancing` is removed rather than ported: zero pipeline uses, 682 lines of VXL | agent, P3-T05 | tests/baseline/removed.json |
| 2026-09-09 | `arrows/vxl` is what registers `vxl_convert_image` and the rest, so a replacement cannot claim the old name until kwiver is built with `KWIVER_ENABLE_VXL=OFF`. That flag is already wired to `VIAME_ENABLE_VXL` in `add_project_kwiver.cmake`, so nothing new is needed in the build; P3-T10 only exists because this tree had been reusing the reference superbuild's kwiver rather than building its own. Corrected after the first framing of P3-T10 wrongly called kwiver "prebuilt" and treated it as a blocker | user | STATUS.md P3-T03 note, tasks/phase-03 P3-T10 |
| 2026-09-09 | `av` is declared as a VIAME dependency rather than arriving as a transitive requirement of `pytorchvideo`, and the install was moved from the source build of `av` 10, which linked fletch's FFmpeg, to the wheel, which carries its own. That is what makes turning FFmpeg off in fletch and kwiver leave a working video stack | agent, P4-T05 | cmake/add_project_python_deps.cmake |
| 2026-09-09 | Python modules live beside the C++ of the library they belong to rather than in a `library/<dir>/python/` subdirectory. `library/video_io/python/` was flattened and the layout, build system, agent guide and phase 2, 4, 5, 6 and 8 task documents updated to match | user | design/lite-library-layout.md, design/AGENT_GUIDE.md |
| 2026-09-11 | Open decision 2, half of it: PostgreSQL support is removed entirely rather than kept optional. Upstream 0cdefae0f had already made the search index per-video files with PostgreSQL as one backend, so this removes a backend rather than a feature | user | plugins/cppdb deleted, tests/baseline/removed.json |
| 2026-09-11 | Open decision 1: `plot_metrics` goes to python matplotlib, as `lite-removals.md` 2.6 says. Linking against matplotlib from a `.py` is acceptable | user | STATUS.md "Decisions needed" |
| 2026-09-11 | ZLib becomes a vendored miniz, stripped to deflate, inflate and crc32; darknet is vendored inference only and its trainer removed with the executable it shelled out to; GoogleTest is fetched and built when tests are enabled, so that fletch can go entirely | user | third_party/, tests/baseline/removed.json |
| 2026-09-12 | Open decision 10: **keep** the out-of-tree C++ plugin hook, as an explicit list of files rather than a directory scan, but it is not critical and goes last in P8-T03 | user | design/lite-build-system.md 4, tasks/phase-08 P8-T03 |
| 2026-09-12 | P8-T05's done-when grep (`git grep kwiversys` empty) is read as "no code, build or link reference" rather than "no occurrence of the string": the 11 remaining matches are comments recording which semantics were deliberately preserved, and renaming the library out of them would destroy the reason they exist | claude | design/lite-findings.md 1.24, tasks/phase-08 P8-T05 |
| 2026-09-12 | `$SYSENV{}` kept and reimplemented in P8-T05 rather than deleted, despite having no live caller: deleting a documented config feature belongs in P8-T09, not in a dependency-removal task | claude | design/lite-findings.md 2.10 |
| 2026-09-12 | P8-T06 keeps the JSON split rather than unifying it: three files in `plugins/core` parse with rapidjson's defaults and two with cereal's full-precision settings, so `viame json` and the DIVE reader can disagree by a ULP. Making five readers round differently is a behaviour change, not a dependency removal; the settings are stated and the question is recorded instead | claude | design/lite-findings.md 2.11 |
| 2026-09-12 | `write_stereo_rig` ported rather than deleted, though nothing calls it: it is exported and declared in a public header, and removing public API is a phase 9/10 pruning decision. Its format is recorded first, so the pruning decision has something to point at | claude | design/lite-findings.md 1.27 |
| 2026-09-13 | Open decision 4: **drop the Matlab bridge.** `plugins/matlab` is deleted with `VIAME_ENABLE_MATLAB` and the one add-on pipeline that selected a `matlab` detector. It registered nothing and installed nothing: the `matlab` image_object_detector the task text expected to record in `removed.json` came from kwiver's `arrows/matlab`, which P5 had already dropped | user | STATUS.md P1-T08, plugins/matlab deleted |
| 2026-09-13 | DIVE stays its own repository, referenced as a git submodule, and is not integrated into VIAME. VIAME may build it or fetch its release, but `packages/dive` is a pointer to Kitware/dive and nothing of DIVE's source is carried here | user | STATUS.md P1-T06 |
| 2026-09-13 | Fletch is deleted. Nothing VIAME builds, installs or runs takes anything from it -- shown by building a complete VIAME into a prefix fletch had never touched and running it, where the only things missing were python packages | claude, on measurement | STATUS.md, the commit |
| 2026-09-13 | cv2 comes from PyPI, `opencv-contrib-python-headless`, unpinned -- 5.0.0.93 today. contrib rather than plain because `ximgproc` and `xfeatures2d` are used and the plain wheel has neither; latest rather than 4.x because 5.0's golden differences are a strict subset of 4.14's. Accepts eleven golden tolerances at the measured last-bit magnitudes, and loses SURF, which no wheel is built with | user | STATUS.md P1-T08, tests/golden/test_golden.py TOLERANCES |
| 2026-09-11 | Vendor minimally: only the files VIAME compiles or includes, never a distribution. darknet is to be vendored; pybind11 is vendored as the headers actually reached; GTest stays a found dependency, because only tests link it and tests are not in a release | user | third_party/README.md, design/lite-dependencies.md |
| 2026-09-11 | Track upstream: `viame/main` is merged into `lite` rather than the branch staying at its fork point, so that phase 7 ports the current code | user | the merge commit |
| 2026-09-09 | Golden coverage is the full set: per filter fixtures for every config variant the shipped pipelines use, plus whole pipeline recordings, committed under `tests/golden/` | user | tests/golden/README.md |

## Decisions needed to finish phase 1

**None.** The cv2 question is settled: `opencv-contrib-python-headless`,
unpinned, which is 5.0.0.93 today. See the row below and P1-T07.

## Decisions taken in phase 7

**None outstanding. Phase 7 is done.**

All four of the original questions are answered:
PostgreSQL is removed, `plot_metrics` went to matplotlib, `image_viewer` is
python, and open decision 6 is settled both ways --
`classify_fish_hierarchical_svm` removed, `iqr_session_adaboost` ported to
scikit-learn.

No VIAME C++ includes an OpenCV header and no VIAME library links one.
`VIAME_ENABLE_OPENCV` now means cv2 in python: the seven applets that import
it, the pipelines and examples that use them, and the wheel.

The one item that was outstanding -- darknet in the reference superbuild was
built with `ENABLE_OPENCV=ON`, so `libviame_darknet.so` pulled
`libopencv_highgui`, `videoio` and `imgcodecs` through `libdarknet.so` --
**is closed, and not by passing the flag.** There is no external darknet
build to pass it to: darknet is `third_party/darknet`, compiled with the
rest of the tree into a static `libdarknet.a` with `OPENCV` undefined.
Checked on the finished install: **not one VIAME library, and not one python
extension, has a `NEEDED` entry for any `libopencv`.**

## Removed names log

Mirror of `tests/baseline/removed.json` with the task that removed each entry.

| Kind | Interface | Name | Task | Reason |
|---|---|---|---|---|
| algorithm | various | 29 `arrows/core`, 24 `arrows/ocv`, 2 `arrows/mvg` registrations | P5-T04 | No shipped pipeline, config or test selects any of them, and nothing in VIAME's own code names one. The `ocv_*` twenty are OpenCV's feature detectors, descriptors and matchers other than the three VIAME uses. `example_detector` was in this set until four pytorch tests went red: they build a pipeline in their own source |
| process | | 18 `sprokit/processes/core`, 5 `sprokit/processes/flow` | P5-T04 | No shipped pipeline, config or test instantiates any of them. `frame_list_input` was in this set for the same reason as `example_detector` |
| algorithm | bundle_adjust, estimate_canonical_transform, estimate_essential_matrix, estimate_fundamental_matrix, estimate_homography, estimate_similarity_transform, match_features, nearest_neighbors, optimize_cameras, split_image, triangulate_landmarks | `vxl`, `vxl_plane`, `vxl_constrained`, `vxl_kd_tree` | P3-T06 | No shipped pipeline or config selects any of them |
| algorithm | image_filter | `vxl_aligned_edge_detection`, `vxl_high_pass_filter`, `vxl_hashed_image_classifier_filter`, `vxl_pixel_feature_extractor` | P3-T06 | No shipped pipeline or config selects any of them |
| algorithm | image_filter | `vxl_white_balancing` | P3-T05 | Zero pipeline uses, 682 lines of VXL |
| process | | `kw_archive_writer` | P3-T07 | Open decision 3: the last VXL user in sprokit's processes, and keeping it meant reproducing VXL's `vsl` binary serialisation byte for byte |
| algorithm | kwiver_applet | `compare-klv` | P5-T02 | arrows/klv's applet, which goes with the arrow |
| algorithm | kwiver_applet | `dump-klv`, `transcode`, `bundle-adjust-tool`, `init-cameras-landmarks`, `track-features` | P5-T04 | arrows/core's and arrows/mvg's applets. Each was already dead: `dump-klv` needs the KLV arrow P5-T02 turned off, `transcode` needs the FFmpeg phase 4 removed, and the three mvg applets drive algorithms P5-T01 removed for having no user |
| algorithm | metadata_filter, buffered_metadata_filter | `apply_child_klv`, `update_klv` | P5-T01 | arrows/klv, unused; the only reason the closure reached it |
| algorithm | metadata_filter | `derive_corner_points` | P5-T01 | arrows/geocalc, unused; the only reason the closure reached it |
| algorithm | integrate_depth_maps | `cuda` | P5-T01 | arrows/cuda, unused; the only reason the closure reached it |
| process | | `template` | P5-T01 | sprokit's worked example of writing a process |
| process | | `file_transport_send` | P5-T01 | sprokit/processes/transport, unused, and its zmq siblings are not even registered here |
| algorithm | video_input | `ffmpeg_clip` | P4-T05 | arrows/ffmpeg's clip reader; no pipeline, config or tool asks for it |
| algorithm | image_io | `ffmpeg` | P4-T05 | arrows/ffmpeg's still-image reader; no pipeline or config selects it, and `core`, `ocv` and `vxl` all remain |

## Usage scan: what arrows/vxl registers, and what the pipelines touch

From the 293 installed `.pipe` and `.conf` files, comments excluded (P3-T10).
Only the first group moves into VIAME; the second goes to `removed.json`.

| Registered name | Interface | Pipeline uses | Disposition |
|---|---|---|---:|
| `vxl_convert_image` | image_filter | 255 | ported, P3-T03 |
| `vxl` | image_io (reader and writer only) | 116 | alias to `ocv`, P3-T06 |
| `vxl_average` | image_filter | 66 | P3-T04 |
| `vxl_color_commonality` | image_filter | 6 | P3-T04 |
| `vxl_morphology` | image_filter | 8 | P3-T04 |
| `vxl_threshold` | image_filter | 3 | P3-T04 |
| `vxl_homography_guided` | close_loops | 2 | P3-T11 (plan gap) |
| `vxl_enhancer`, `vxl_white_balancing` | image_filter | 0 | VIAME's own, still port off VXL, P3-T05 |
| `format_images_srm` | process | 3 | VIAME's own, P3-T05 |
| `kw_archive_writer` | process | 6 | open decision 3 |
| `vxl` | bundle_adjust, estimate_essential_matrix, estimate_fundamental_matrix, estimate_homography, estimate_similarity_transform, optimize_cameras, split_image, triangulate_landmarks | 0 | `removed.json` |
| `vxl_plane` | estimate_canonical_transform | 0 | `removed.json` |
| `vxl_constrained` | match_features | 0 | `removed.json` |
| `vxl_kd_tree` | nearest_neighbors | 0 | `removed.json` |
| `vxl_aligned_edge_detection`, `vxl_high_pass_filter`, `vxl_hashed_image_classifier_filter`, `vxl_pixel_feature_extractor` | image_filter | 0 | `removed.json` |

The bare name `vxl` is registered for nine interfaces but only ever selected as
an `image_reader` or `image_writer` type, so only the image_io needs to survive.

## A finding worth carrying into later phases

Building a `vital::image` from an interleaved numpy array costs 14 ms for a
1080p RGB frame, against 0.5 ms for the same data laid out the way vital
stores it. `new_image_from_numpy` wraps the buffer and calls
`image::copy_from`, which only memcpys when the source and destination strides
agree; vital's default is planar (`w_step` 1, `h_step` width, `d_step`
width * height) while numpy's RGB is interleaved, so every such conversion
walks pixel by pixel at roughly 390 MB/s.

This is not specific to video. Every python implementation in VIAME that
returns an image built from a numpy array pays it, which includes the pytorch
detectors and the segmenters. Phase 5 imports this code, and phase 8 rewrites
the bindings; either is a chance to make the interleaved case fast rather than
asking every caller to know about the layout.

## Where phase 7's OpenCV removal stands

Every `#include <opencv2/` left in the tree as of P7-T09, and what each is
waiting for. Seventeen files, of which eight are the bridge. **`library/` is
down to the bridge itself.**

`library/examples/template_process.cxx` came off this list without needing
P7-T09's decision after all. It showed `cv::Mat` in and out because that was
what an author of a new process wanted; now that every process in the tree
takes `vital::image` and reaches for `image_kernels`, showing `cv::Mat` is
telling a new author to do what nothing else does. The template shows the
plain thing instead, and says where `dispatch_pixel_type` comes in for a
process that takes whatever pixel type arrives.

| File | Why it is still there |
|---|---|
| `tests/plugins/core/test_tracks_pairing_from_stereo.cxx` | Not built -- its `kwiver_discover_gtests` line is commented out, waiting on `tracks_pairing_from_stereo.h` |

`plugins/seagis/seagis_measurement_process.cxx` came off this list in P7-T07
without being compiled: `VIAME_ENABLE_SEAGIS` is off and needs a proprietary
library, so the change was checked by reading. It is the same two lines its
callers had.

Four files came off this list in P7-T06 for a reason worth knowing: their
OpenCV was inside `#if defined DEBUG`, which no build has ever defined. Dead
code that made `library/video_io` look like it needed OpenCV when it did not.

## Measurements

The 1080p decode figure is measured through the python bindings, decode plus
`frame_image` with no pixel conversion, best of three passes. The plan assumed
a 150 fps reference; the measured number is what the P4-T02 gate of 60 per
cent is taken against, so that gate is 58 fps.

| What | Value | Task | Date |
|---|---|---|---|
| C++ video decode throughput, 1080p h264 (baseline) | 95.9 fps | P4-T01 | 2026-09-09 |
| `ffmpeg_cli` decode throughput | 65.3 fps (1080p h264, same clip and method; 69 per cent of the C++ reader measured at 94.1 fps in the same run, with PyAV at 89.6) | P4-T04 | 2026-09-09 |
| PyAV decode throughput | 82.4 fps (1080p h264, same clip and method as the baseline; 83 per cent of the C++ reader measured at 99.1 fps in the same run) | P4-T02 | 2026-09-09 |
| kwiver files copied (lines) | 876 files reachable, 157,857 lines, listed in `design/lite-kwiver-files.txt`; the task expected 120k to 150k | P5-T01 | 2026-09-10 |
| core_types + algorithm_framework lines after prune | 67,810 (35,972 + 31,838), counting `.h`, `.cxx`, `.txx` and `.py` | P5-T06 | 2026-09-13 |
| pipeline_framework lines after trim | 22,063 in 88 files | P8-T07 | 2026-09-13 |
| `viame help` / `runner --help` / `registry-dump` startup, before and after lazy python registration | 0.12 / 2.72 / 4.01 s before; **0.11 / 0.39 / 0.69 s** after (best of three, warm, idle machine; budgets 0.5 / 0.5 / 2.0). `viame --version` does not exist, so `viame help` stands for the dispatch fast path | P8-T10 | 2026-09-13 |
| Install size, `main` baseline (see lite-install-size.md) | 14 GB | - | 2026-09-08 |
| Install size after P1 lock files + blacklist | | P1-T08 | |
| Install size at end of P10 | | P10-T05 | |
| final core_types / algorithm_framework / pipeline_framework lines | 35,972 / 31,838 / 22,063 = 89,873, against 137,764 for the whole of `library/` | P8-T09 | 2026-09-13 |

## Add-on pipeline verification

The add-on pipelines are covered statically and not dynamically. `pipes.json`
records every add-on pipe's resolution, and `ctest -L PIPELINES` discovers them
from the install tree, but the seven GFIT cases it generates are all `DISABLED`:
`tests/pipelines/cases.py` names no GFIT stem, so `discover()` returns
`Case(skip="no test case defined")`. The models are installed and byte-identical
to the reference `main` build, so nothing but a missing fixture stops them.

GFIT was run by hand on both branches to close the gap (finding 2.27). Eleven of
thirteen pipes are runnable; the two `seagis` variants lack `SC6_*.CamCAL` on
both branches. Detections match IoU-for-IoU with a median box delta of 0.32 px,
both unmatched detections sit on the 0.10 detector threshold, and the tracker and
linker outputs match exactly. The residual difference is the pinned python set --
opencv 5.0.0.93 against 4.9.0.80, timm, transformers, pillow, torchvision -- not
VIAME code: the `rf_detr` wrapper is identical bar import renames, and forcing
the same image reader on both branches leaves the difference unchanged.

What is still missing is a fixture. Until `cases.py` carries GFIT (and the other
nineteen add-on directories) with an expected-output check, add-on regressions
are invisible to `ctest`. That is a test-coverage gap, not a port defect, and it
belongs with P9/P10 packaging work rather than with any closed phase.

## `image_io` split out of `video_io`

`video_io` held both, and its own first line said so: "In-house video and
image reading". It is two capabilities. `image_io` is now its own library:
`core_image_io` (registering `core`, and the `vxl` and `ocv` names it
answers to), `add_timestamp_from_filename`, `write_disparity_maps`,
`codecs/{image_codec,tiff}` with the vendored stb headers, the
`image_writer` and `image_file_reader` processes, `pil_image_io.py` and
`image_viewer.py`. `video_io` keeps what is about a sequence: the PyAV and
ffmpeg readers and writer, `video_input`/`video_output`/`frame_list_input`,
`detect_shot_breaks` and `read_habcam_metadata`.

`video_input_image_list` is the boundary case and stays in `video_io`. It
reads every frame through an `image_io`, but what it implements is a
`video_input` registered as `image_list`, and a library is placed by what it
implements. The DAG gains an edge and no cycle:
`image_kernels <- image_io <- video_io`.

Five consumers linked `viame_video_io` and every one of them named an image
reason in its own comment -- codecs for detection chips, codecs for debug
frames, the frame time out of a file name, `core_image_io` in the examples.
All five link `viame_image_io` now, and nothing outside `video_io` includes
a `viame/video_io/` header any more.

**No registered name changed**, which is what made this safe to do: the
three image_io names, the `image_list` video reader, all seven processes and
all seven python declarations are spelled exactly as before, only in a
different library. `baseline:registry` and `baseline:pipes` both pass
untouched, and `registry.json` and `pipes.json` are not re-recorded.

`install.txt` **is** re-recorded: 8 gone, 10 new, every one an `image_io` or
`video_io` path. The six `include/viame/video_io/*.h` headers and the two
python modules moved, and the two additions are the new library's generated
`viame_image_io_export.h` and the new package's `__init__.py`.

## `image_ops` renamed to `image_kernels`

`image_ops` and `image_processing` read as synonyms, and the question "what
is the difference?" has a real answer the names never carried. `image_ops` is
26 headers and three compiled helpers that register **nothing**:
pixel-type-generic kernels over `core_types::image`. `image_processing`
registers `image_filter`, `split_image` and `warp_image` implementations and
their processes, and includes the kernels at 37 sites. One is a layer below
the other -- `image_kernels <- {image_io, video_io, file_io} <-
image_processing` -- and the directory is now named for what it holds.

Nothing registered changes. There is no algorithm, process, applet or config
key called `image_ops`, so `baseline:registry` and `baseline:pipes` pass
untouched and neither is re-recorded. What moves is the include prefix
(`<image_kernels/dispatch.h>`), the target (`viame_image_kernels`, alias
`viame::image_kernels`), the export macro and header, the include guards, and
the golden-data directory `tests/golden/image_kernels`.

**The environment variable renames**: `VIAME_GOLDEN_IMAGE_OPS_DIR` is
`VIAME_GOLDEN_IMAGE_KERNELS_DIR`. It overrides the recording directory that
`library/image_kernels/tests/golden_image.h` otherwise compiles in, and
anyone who sets it must change it.

`install.txt` is re-recorded: 26 gone, 26 new, one for one, every path an
`image_ops` header becoming an `image_kernels` header, the generated
`viame_image_kernels_export.h` included. Nothing else in the manifest moved.

Two things a content-only substitution does not catch, both hit here:

- `git mv` renames a directory, not the files inside it whose own names carry
  the old term. `test_image_ops.cxx` survived inside `library/image_kernels/`
  while the `viame_discover_gtests( viame image_kernels )` argument that
  derives the expected source name had already been rewritten, so configure
  failed on `Cannot find source file: test_image_kernels.cxx`. A rename needs
  a `find -name` pass beside the content pass.
- A substitution scoped to an extension list misses the extensions not in it.
  `design/lite-file-map.tsv` still pointed at `library/image_ops/`, which
  would have put it at odds with `lite-library-layout.md` -- rewritten by the
  same sed -- and `check_file_map.py` compares the two. Checked before and
  after against a worktree at the previous commit: 0 disagreements either way.

## Merging `viame/main` into `lite` after the restructuring

`origin/main` `9fcbf556e` is merged in: 67 commits since the merge base
`17c43764b`, touching 106 files, of which **68 sit at paths `lite` no longer
has**. This is the first upstream merge since `plugins/` was dissolved, so the
two earlier merges (`ae4ac58a5`, `408740494`) are no precedent -- both ran
while `plugins/` still existed.

A plain merge does not silently resurrect the deleted tree, but it does try:
git reports the 68 as modify/delete rather than quietly re-adding them, and
three did have to be dropped by hand (`plugins/core/CMakeLists.txt`,
`plugins/pytorch/detectron2/predict.py`, `tests/plugins/core/CMakeLists.txt`).
Seven more were the superbuild files P1 deleted -- `add_project_{pytorch,
tensorrt,python_deps}`, `build_cmake_{cpu,desktop,docker}`,
`build_server_docker_web` -- and the cu11 docker image P10 dropped. All stay
deleted.

**Rename detection carried most of the rest.** `viame_image_kernels`-era moves
aside, upstream's edits to `plugins/core/utils.py`,
`plugins/pytorch/netharn/detect_fit.py` and their siblings landed at their
`library/` paths automatically, some cleanly and some as content conflicts.
18 files conflicted, 25 hunks, and nearly every one was a rename collision
rather than a disagreement: upstream editing a file under its old identity
while `lite` had renamed the module path. The resolution was almost always
`lite`'s paths carrying upstream's substance, never a side taken whole.

What came in: the robust head-tail disparity segment work
(`fit_disparity_segment`, `refine_right_segment_with_disparity`,
`find_corresponding_segment_external_disparity`, the `disparity_segment_*`
and `disparity_keypoint_policy` settings), the netharn/kwimage mask and
keypoint fixes, the "fail when a trainer produces no model" work,
`spawn_safe_worker_count` reaching the four trainers that use it, the
`dino` -> `dino3` add-on rename, and the new `fast-fdn-stereo` add-on.

**What did not come in, and why:**

- `rectification_alpha` is parsed, stored and documented but **not honoured**.
  `lite`'s `stereo_rectify` fixes alpha at 0 and its documentation calls that
  load-bearing; threading the setting through is a change to
  `projection.{h,cxx}` and belongs in its own task, not in a merge.
- Upstream's `dense_stereo_grid` pybind binding lands **inert**. It is written
  against `cv::Mat` inside `#ifdef VIAME_ENABLE_OPENCV`, and in `lite` that is
  a CMake option only -- never a C++ compile definition -- so the block never
  compiles. `rectified_projection` had to be ported to `kv::matrix_3x4d`
  anyway, because its declaration sits outside the guard in a header that
  includes no OpenCV.
- The detectron2 Windows DataLoader fix has no target: `lite` has no
  detectron2.
- Six DIVE submodule bumps are taken as a pointer move only. `lite` had never
  moved `packages/dive`, so following upstream is tracking, not editing DIVE.
- `cmake/download_viame_onnx.csv` arrives unreferenced -- `git grep` finds no
  reader for it on `main` either, so it is inert on both branches.

`install.txt` is re-recorded: **0 gone, 4 new** -- the relocated
`include/viame/measurement/disparity_segment.h`, upstream's new SGBM pipe, the
ONNX export script and a SLEAP keypoint model. Nothing was removed from the
install. `registry.json` and `pipes.json` are **not** re-recorded and both
compare clean.

Verified: build clean, Tier 1 **458/459** with only the manifest check
failing before the re-record, `baseline:registry` and `baseline:pipes` both
passing, and UNIT rising 440 -> 450 as upstream's ten new tests run --
`viame:disparity_segment.*` (seven cases), three new
`measurement_utilities_test` cases and `unit:measurement:curved_measurement`,
none of them disabled.

## Feature compatibility with the merged stereo work

The merge brought upstream's stereo work in, but three parts of it did not
actually function in `lite`. All three now do, and `library/` contains **no
`#ifdef VIAME_ENABLE_OPENCV` at all** any more.

**`rectification_alpha` is honoured.** `stereo_rectify` takes `double alpha`
(defaulted to 0, so the two callers that do not pass it are unchanged).
`lite` already computed the bounding rectangles and discarded them -- they are
the alpha=1 term -- so this was an interpolation, not new geometry. Measured
against cv2 5.0.0 rather than recalled: the rectified focal is exactly linear
in alpha (agreeing to 1e-13 at 0.25, 0.5 and 0.75), the principal points do
not move with it, and a **negative** alpha is OpenCV's "default scaling",
meaning no rescaling at all rather than alpha 0. That last case is the one
that matters: `interactive_stereo.py` ships `rectification_alpha: -1.0` as its
dense-grid default, so clamping it to 0 would have silently rezoomed every
interactive rig. The golden set now records alpha in
`{-1.0, 0.0, 0.5, 1.0}` over four rigs, and the alpha=0 cases are kept
**byte-identical** to what shipped rather than re-recorded.

**Segment refinement runs.** `refine_right_segment_with_disparity` was wrapped
in `#ifdef VIAME_ENABLE_OPENCV` and so returned `false` unconditionally here,
disabling upstream's head-tail refinement outright. Everything it calls is
OpenCV-free -- `rectify_point`, `unrectify_point` and
`find_corresponding_segment_external_disparity` -- so the guard simply went.
Its test was guarded too, and has been ported (`cv::Size( 1280, 720 )` to
`1280, 720`, the one OpenCV-arity line in it); it asserts the function
succeeds and that the refined segment triangulates to the right length.

**`DenseStereoGrid` exists.** The pybind class upstream added for the
interactive service was inside the same guard, so `lite` never registered it,
and `DenseStereoRectifier.prepare()` calls
`_cpp_measurement.DenseStereoGrid(...)` with no fallback -- dense (non-epipolar)
interactive stereo would have raised `AttributeError` on the first frame. The
class needed three `cv::` uses ported: the `cv::Size` argument, the `cv::Mat`
view over the pybind buffer, and `rectify_image`'s return, now an
`image_of< uint8_t >` copied by index rather than `memcpy`'d, since an
`image_of` carries its own strides. It is live, with all six methods.

Also fixed in passing: `tests/golden/projection/record_from_opencv.py` could
not run under cv2 5.0.0 at all -- it passed a flat `(3,)` translation where
OpenCV 5 requires a column vector, failing with
`(-215) a_size.width == len in gemm`. The committed `opencv.json` was recorded
under OpenCV 4, and nobody had hit this because the recorder only runs by hand.

Verified: build clean, Tier 1 **460/460** -- 459 before, plus the test the
guard removal put back into service -- install manifest unchanged at 1756
paths, and `registry.json` and `pipes.json` untouched.

## `estimate_homography` resolves again

`utility_register_frames` failed here and ran on `main`. P3-T08 rewrote
`estimate_homography`'s `vxl` to `core` in seven stabilizer and registration
configs, against an implementation this branch never had: it implements that
interface once, as python, registered `ocv`. The rewrite was partial too, so
both names appeared and neither resolved.

`vxl` and `core` are now aliases for `EstimateHomographyOCV`, following
`core_image_io`'s registration under `core`, `vxl` and `ocv`. Aliased rather
than migrated deliberately: `main` resolves `vxl` to arrows/vxl and this
branch resolves it to the alias, so **the same pipeline file runs on both**.
No shipped config sets an estimator-specific key, so nothing is stranded.

`baseline:pipes` had recorded `{"impl": "core", "resolved": true}` for a name
nothing registers -- `pipe-check` validates what a config names, not what the
registry holds, for nested algorithm types. See finding 2.31; the ledger's
"registry and pipes compare clean" is weaker than it reads for those keys.

Still outstanding, and not a regression: eight pipelines ask for `ocv_SURF`,
which no opencv-python wheel provides (finding at lite-findings.md 262 and
1842). `ocv_SIFT` is registered on both branches and completes
`utility_register_frames` here with nine homographies against `main`'s nine,
but switching the configs changes `main`'s registration behaviour, so it is
the user's call rather than a compatibility fix.

Verified: BASELINE 9/9, UNIT 451, CORE 5, no failures.

## SURF ported, so the shipped configs keep working

`ocv_SURF` is patented, so every opencv-python wheel is built with
`OPENCV_ENABLE_NONFREE` off: cv2 registers the name and raises `-213` when a
pipeline runs it. Seven shipped configs select it --
`utility_register_frames{,_2-cam,_3-cam}`, `common_image_stabilizer` (reached
through `register_using_homographies` and `common_stabilized_iou_tracker`) and
the three `common_sea_lion_stabilizer_*` -- and those configs are identical to
`main`'s. `main` runs them only because fletch builds OpenCV from source with
the flag on, which phase 1 removed.

No PyPI wheel carries the non-free modules, under any of the obvious names, so
the algorithm is ported into this branch instead:
`library/image_processing/surf.{h,cxx}`, a port of OpenCV's
`xfeatures2d/src/surf.cpp` with its copyright and licence recorded at the top.
`cv::Mat` became flat buffers with an explicit step, `parallel_for_` became
plain loops, and `cvRound`, `fastAtan2`, `getGaussianKernel`, `integral` and
the `INTER_AREA` case of `resize` are reproduced because the results have to
*match* OpenCV's rather than merely be correct -- `fastAtan2` is a polynomial
with its own error, and the angle it returns is what the descriptor is
sampled along.

`surf_features.{h,cxx}` registers it as `ocv_SURF` for `detect_features` and
`extract_descriptors`, with the keys, defaults and descriptions `registry.json`
already records, including `n_octaves_layers` with the extra s. The python
declarations are removed; `ocv_SIFT` stays python. `baseline:registry` passes
unchanged.

**Verified against OpenCV, not by eye.** `tests/golden/surf/` records what a
non-free cv2 computes on two 512x512 tiles across five parameter sets, with
the exact grayscale input saved beside it so the colour conversion is not a
variable. Over ten cases the port finds the *same number* of keypoints in
every one -- 9, 117, 924, 1346, 836 -- with positions within 1e-6 px, angles
within 3e-5 degrees, responses within 1e-9 relative, and descriptor
similarity at worst 0.9964 and typically 0.99999.

`utility_register_frames` now runs on this branch with its config unmodified:
exit 0, nine homographies, in 17.2 s against `main`'s 22.4 s for the same
pipeline. The port is serial where OpenCV's is parallel, and is not the
bottleneck here.

**What still differs from `main`, and why it is not the port:** the
homographies themselves. This branch is deterministic run to run (0.0
difference), so it is not RANSAC; it is that `estimate_homography`'s `vxl` and
`core` names are aliased here to `EstimateHomographyOCV` while `main`'s config
selects arrows/vxl's estimator, which is a different algorithm. That
substitution came in with the alias, not with SURF. Porting VXL's estimator
would close it.

`install.txt` gains the two headers and nothing else.

`findChessboardCorners` is written, and with it the last of the four
estimators `lite-opencv-removal.md` phase 5 names -- `findHomography`,
`calibrateCamera`, `stereoCalibrate` and this. `library/utilities/chessboard.py`
thresholds against a local mean at five block sizes, traces the squares of
both colours, and reads the inner corners off the forty-five-degree lattice
the squares of one colour make, which gives the row-major ordering for free
rather than by sorting coordinates. The three call sites -- the calibration
target detector, `tools/calibrate.py` and netharn's `stereo.py` -- are ported,
and no `cv2.findChessboardCorners` is left outside the recorder that exists to
keep it.

**Measured against cv2**, over thirty boards of five shapes under perspective,
uneven lighting and noise: found 30 of 30, the same 30 cv2 finds, worst corner
0.215 px from truth against cv2's 0.215. End to end, ten rendered views of a
known rig calibrated from these corners recover fx to 0.14 px of a true 1100,
where the same calibration from cv2's corners recovers it to 0.13. On the ten
grids tried against the recorded fixture -- the board's own and nine near it --
the two agree on every one about whether a board is there.

**Two defects were found by asking for the second of those, not the first.**
The ordering could come back *mirrored*: a transpose is a perfectly tidy grid
and is not a board seen from anywhere, and it fits a calibration to a pose
reflected through the image plane. `_orient` now keeps only the four
relabellings that are genuine turns, choosing between them by which first
corner is nearest the image origin. And a smaller grid inside a board was
accepted as that board, which nothing downstream can detect -- the caller
pairs it against a fixed set of object points and calibrates confidently to
the wrong rig. Maximality within the lattice removes most; the one it does not
remove, and what does, is lite-findings 2.33.

**Green:** BASELINE, UNIT and CORE 474 of 474 with `unit:utilities:chessboard`
new and 19 cases in it, GOLDEN and CRITICAL 10 of 10, `golden:replay` 270 of
270. `install.txt` gains `viame/utilities/chessboard.py` and nothing else.

Two golden tolerances moved, and both are the same cause rather than a
failure. The recordings hold what `cv::findChessboardCorners` produced, and
two corner finders that are both right hand slightly different starting points
to the same sub-pixel refinement: 2.2e-2 px at worst over the recorded board's
thirty-five corners, 5.4e-3 median. `ocv_detect_calibration_targets` gains a
5e-2 px allowance on its detection boxes -- which are five pixel squares
centred on a sub-pixel corner, not rectangles of whole pixels -- and the
stereo calibration pipeline's relative tolerance goes from 1e-5 to 1e-4, being
a non-convex fit of forty corners over twelve views settling on a different
member of the same flat minimum (4.0e-5 measured, on the rectified principal
point). `check_calibration_truth` is what says this is still right rather than
merely still close to itself: it holds the same run against the rig the views
were rendered through, focal 2%, centre 0.5%, baseline 1%, and passes
untouched.

Six more files off cv2, and three kernels written to get them there.
`arc_length`, `moments` and `intersect_convex` join `contours.h` --
`cv2.arcLength`, `cv2.moments` on a contour, and `cv2.intersectConvexConvex`
by Sutherland and Hodgman's clipping. Measured against cv2: arc length to
6e-7, the six moments to 1.5e-11, and the overlap area to 8e-6 over two
hundred random pairs, every one of those being cv2's float32 against our
double.

`intersect_convex` is the one with a decision in it. It works in
`std::pair< double, double >` rather than the integer `point` the rest of
`contours.h` uses, because the vertices of an overlap are where two edges
cross and are almost never at a pixel centre; rounding them is a whole pixel
of error on each, and these decide whether two cameras saw the same fish. It
also winds both polygons counter-clockwise before clipping rather than
trusting the caller, since a clockwise argument clips everything away and
returns an empty overlap that reads as "they do not touch".

Ported: `object_detectors/base.py` (the mask-to-polygon helper every detector
inherits), `multicam_homog_det_suppressor.py`, `sam3_utilities.py`,
`tools/segment.py`, `align_cameras_process.py`, `prior_coverage_opencv.py`
and `tools/rectify.py`, plus the readable half of `registration_utils.py` --
its CLAHE, its overlap test, its three remaining `imread`s and its
`perspectiveTransform`. What is left there is SIFT, FLANN and the matchers.

Two of those are RGB normalisations rather than swaps. `tools/segment.py`
loaded frames with `cv2.imread` and then did `image[:, :, ::-1]` to undo the
BGR; it now reads RGB and the swap is gone. `registration_utils.py` read BGR
and took `COLOR_BGR2GRAY`, which is the same number `to_gray` gives an RGB
array -- the same three weights on the same three channels, in the order each
is handed them.

`align_cameras_process.py` is the one that did **not** go through
`image_kernels`. `cv2.Laplacian( gray, CV_64F )` asks for a float64 result
from a uint8 image on purpose: half a Laplacian is negative, and `filter_2d`
returns the type it is given, so taking it in uint8 would clamp that half to
zero and roughly halve the variance being measured. The three by three
stencil is written out instead, with numpy's `reflect` for OpenCV's
`BORDER_REFLECT_101`.

**Green:** BASELINE, UNIT and CORE 474 of 474 with 9 new kernel cases, GOLDEN
and CRITICAL 10 of 10, `golden:replay` 270 of 270. `install.txt` unchanged --
no new files, only new entry points in an existing module.

The `tools` label, which is neither tier and which `tools/rectify.py` and
`tools/segment.py` live in, passes 22 of 25. `tools:rectify` and
`tools:segment` are two of the 22. The three failures -- `tools:index`,
`tools:inspect_file` and `tools:run_bulk` -- are **pre-existing**: they fail
identically with this branch's changes stashed. Each is a test that stubs
`viame` out with a bare `types.ModuleType`, so anything reaching for
`viame.utilities` gets "'viame' is not a package". That is the fixture trap
recorded three times already in this port, and this is a fourth instance of
it that nothing in either tier can see.

Five more files off cv2, and the two kernel gaps that were holding them
there. Our own tree is down from 32 files importing cv2 to 27.

**The HSV conversions had a float form all along and only the 8-bit half was
bound.** `color.h` already branched on whether the pixel type is integral:
bytes get hue halved into 0..179 with saturation and value over 0..255,
because a byte cannot hold degrees, and floats keep hue in 0..360 with the
other two over 0..1 -- which is exactly how `cv::cvtColor` decides it. The
binding took `array_of< uint8_t >` only, so every float caller stayed on cv2;
the netharn augmenters carried a comment saying so, because handing their
0..360 hue to the 8-bit form silently halves it. Templating the four
conversions and registering uint8 and float32 overloads is the whole fix.
Against cv2 on a random frame: hue within 4.3e-4 of a degree, saturation
2.1e-6, value exact, and the float round trip is *better* than cv2's -- 2.4e-7
against 6.6e-7.

**`make_border` was constant-only.** It is now every mode `border_mode`
carries, reading the padding through the same `border_index` the filters and
warps pad with, so an image padded here and then filtered agrees with one
filtered with the rule applied inline. `WRAP` was added to the enum to
complete the set, three lines, with the sign of C++'s `%` handled -- -1 % 5
is -1, and the wanted answer is 4. All five modes are **bit-identical** to
`cv2.copyMakeBorder` on an 8-bit frame padded seven pixels each side.

Adding `wrap` broke a test, which is the test doing its job:
`test_an_unknown_border_is_refused` used `"wrap"` as its example of an
unknown border and `"wrap"` is now a border. It names `linear_ramp` instead
-- numpy's pad offers several rules OpenCV has no equivalent for, and asking
for one must fail rather than quietly padding some other way.

Ported: the netharn augmenters (`HSVShift`, the letterbox `Resize`, and the
demo image), `sam3_trainer.py`, and the three `learn/` visualisation files.
Two more RGB normalisations went with them -- the tokencut debug dump wrote
its channels reversed, because `cv2.imwrite` treats an array as BGR and these
come from a torch tensor and were always RGB.

The drawing swaps are the one place the output is *not* identical and the
comments say so at each call: `draw_rect`'s second corner is exclusive where
`cv2.rectangle`'s is inclusive, so a ported call passes x2 + 1; and
`draw_text` places by the top left rather than the baseline and draws a 5 by
7 bitmap font rather than Hershey. These are debug overlays, where legible is
the requirement.

**Green:** BASELINE, UNIT and CORE 474 of 474 with 12 new kernel cases (119
in `unit:image_kernels:python`), GOLDEN and CRITICAL 10 of 10.
`install.txt` unchanged.

`SimpleBlobDetector` is written, and with it `ocv_detect_calibration_targets`
is off OpenCV completely -- a shipped, registered algorithm that the
calibration pipelines name, and the first of them to go the whole way.
`library/utilities/blobs.py` thresholds at a ladder of levels, keeps the
shapes that pass four independent tests, and believes only the ones that
appear at several levels in the same place.

The four tests are worth naming because each catches what the others miss:
area is the only one with units; circularity rejects a ragged edge; inertia
rejects a streak, which can be perfectly smooth and so perfectly circular;
and convexity rejects a crescent or a pair of touching dots, which can pass
all three above. A calibration fed the centroid of two touching dots comes
out subtly wrong rather than obviously broken.

**Measured against cv2: 0.0000 px on every case tried** -- the dot grid
fixture at 35 of 35, the chessboard at 12 of 12, eight drawn discs at three
noise levels with a streak and a crescent correctly refused, and nothing on a
blank frame.

**The chessboard is the case that mattered**, and finding 2.33's lesson
repeated itself. `cv::SimpleBlobDetector` calls `findContours` with
`RETR_LIST`, not `RETR_EXTERNAL`, and the reason is not tidiness: the marked
region at each level is what is *lighter* than it, so a **dark** blob on a
light ground has no outline of its own and appears only as a **hole** in the
region around it. The first cut traced outer borders only, matched cv2 to the
last decimal on the dot grid, and found nothing at all on the chessboard
where cv2 finds twelve. The golden records those twelve, because the `dots`
variant is run over both fixtures.

The fix was already in the tree. `contours.h` has `find_borders` -- Suzuki and
Abe's border following proper, every border outer and hole, in OpenCV's own
order -- and it had never been bound because no python caller had wanted a
hole before. That is the same shape as the float HSV conversions a commit
earlier: the capability written, the binding missing. Finding 2.34 has both.

`detect_blobs` returns `(centres, diameters)` rather than centres alone,
because `tools/calibrate.py` reads the keypoint size. The diameter is twice
the **median member's** radius, which is what OpenCV puts on the keypoint --
not the mean of the group and not the radius at any one threshold.

**Green:** BASELINE, UNIT and CORE 475 of 475 with `unit:utilities:blobs` new
and 13 cases in it; GOLDEN and CRITICAL 10 of 10; `golden:replay` 270 of 270
with the `dots` recording unchanged and no tolerance touched. `install.txt`
gains `viame/utilities/blobs.py` and nothing else.

Our own tree is now at 26 files importing cv2, from 38 at the start of this
run.

Seven kernels gained their float32 overloads, and a port that did not land is
recorded rather than forced.

`erode`, `dilate`, `gaussian_blur`, `box_blur`, `normalize` and
`add_weighted` were bound for uint8 alone although the C++ behind each is a
template, so any caller holding a float image -- a depth map, a backscatter
estimate, anything mid-computation -- had to go back to cv2 for them. Against
cv2 on float32: erode, dilate and add_weighted **exact**; gaussian_blur
3.1e-5, box_blur 1.6e-5, normalize 6.0e-8, each of those being float32's own
rounding. `clahe` gained uint16 instead of float, and deliberately: it
static_asserts on an integer pixel because a histogram needs discrete levels
to bin into, which is exactly why `cv2.createCLAHE` takes 8 and 16 bit and
nothing else. That is the third time in this run the gap has been a binding
rather than an algorithm.

**`ocv_color_correction` was ported and the port was reverted.** With those
overloads it comes off cv2 cleanly and **thirty-seven of its thirty-nine
recorded images are bit identical**. The two that are not are the two variants
that run CLAHE in L*a*b*, at max 16 and mean 1.38 with 68% of pixels moved.

The cause is not the colour conversion -- `to_lab` and `from_lab` are each
within 2 of OpenCV, and the lightness differs on 40 of 256 grey levels, always
by one, which is the fixed-point-table difference `TOLERANCES` already records
for `ocv_convert_color` at (1.0, 0.5). **CLAHE is what turns one count into
sixteen**: it is a histogram remap, so a lightness landing one count the other
side of a bin boundary is redistributed by a different mapping. Measured, L
differs by at most 1 before CLAHE and by 13 after.

So the port can be made exact only by reversing P7-T03's deliberate decision
not to reproduce OpenCV's fixed-point tables, or accepted only at a tolerance
four times the loosest max in the table and three times the loosest mean --
and `TOLERANCES` is keyed per implementation, so that would blanket the eleven
variants which are currently exact, on a group with no ground truth behind it.
That is a trade to make deliberately, not in passing, so the filter stays on
cv2 and lite-findings 2.35 has the measurements.

**Green:** BASELINE, UNIT and CORE 475 of 475 with 9 new kernel cases; GOLDEN
and CRITICAL 10 of 10. `install.txt` unchanged. Our own tree stays at 26 files
importing cv2.

Two more files off cv2, and a correction to the last entry: it said the
remaining work all needed one of the open decisions, and that was wrong.
Several files need none.

**`stereo_frame_selection.py`**: `cv2.kmeans` with `KMEANS_PP_CENTERS`
replaced by `_kmeans`, Arthur and Vassilvitskii's seeding and Lloyd's
iteration, best of five attempts by compactness. This one looked like it
needed a decision and did not: the case is golden-recorded, but the cv2
k-means only *seeds* a k-medians refinement that runs to convergence, so the
recorded `frames_6` output is a fixed point both seedings reach.
`golden:replay` passes unchanged.

The generator is seeded rather than global, which is a small correction to
what it replaces. OpenCV draws from `cv::theRNG()`, so its clustering depends
on what else in the process has drawn from it -- which means a recording of
its output depends on the order the suite runs in. The same data now gives the
same clustering every time.

**`interactive_stereo.py`**: `matchTemplate`, `imread`, `contourArea`,
`convexHull` and `fillPoly` all had kernels already; the one gap was
`distanceTransform`, now `library/image_kernels/distance.h`. Against cv2 with
`DIST_L2` and a mask of 3: bit identical on a speckle, an all-foreground mask,
an all-background one and a shape running off the edge, and within 4.8e-7 --
float32's own rounding -- on a rectangle, a disc and an annulus. One BGR swap
stays, at the boundary where DINO wants BGR, and says so.

`DIST_L2` with a mask of 3 is a **chamfer approximation and not the Euclidean
distance its name promises**: Borgefors' step costs, 0.955 sideways and 1.3693
diagonally, fitted to minimise the worst error rather than to be exact along
an axis, so even a horizontal run comes out 4.5% short. The header says so and
a test asserts it, because it is the thing a reader will take for a bug.

Two mistakes of mine worth recording, both caught by measurement rather than
by review. The sentinel for "no zero anywhere to be distant from" was
`FLT_MAX / 4` where OpenCV uses `FLT_MAX`, so an all-foreground mask came back
a different infinity; and a comment claimed the image edge counts as
background, which is the opposite of what both implementations do and would
make every mask touching a border read as thin there. And the first test of
the step cost was wrong rather than the code: it used a one-row strip, where
every pixel is next to the background above and below, so the whole strip is
0.955 and the step cost never appears.

**Green:** BASELINE, UNIT and CORE 475 of 475 with 5 new kernel cases (138 in
`unit:image_kernels:python`); GOLDEN and CRITICAL 10 of 10. `install.txt`
gains `include/viame/image_kernels/distance.h` -- the headers are installed,
so a header-only kernel is still a new installed file. Our own tree is at
**24** files importing cv2, from 38 at the start of this run.

`fill_ellipse` written, and `detect_dataset.py` off cv2 -- 23 files now.

The caller is the ellipse bootstrap that stands in for a missing
segmentation mask while training: given a box and no mask, draw an ellipse a
third of its size inside it. `cv2.ellipse` at thickness -1, which is the
filled case and the only one written here. An outlined ellipse is a different
problem -- OpenCV walks a polygonal approximation whose vertex count depends
on the axes -- and no caller needs it, so `fill_ellipse` is named for what it
does rather than promising an outline it has not got.

**It is deliberately not pixel identical to `cv::ellipse`, and is the more
accurate of the two.** OpenCV fills the polygon it approximates the ellipse
with, and that runs a boundary ring fatter: over eight shapes measured,
OpenCV covers 4 to 10 per cent more pixels, every one of them on the edge. A
circle of radius 20 is 1257 pixels here against an exact area of 1256.6, and
1307 in OpenCV. The filled case needs no approximation at all -- a pixel is
inside or it is not, and the test is the ellipse equation -- so the exact one
is what is here, with the measurement in the header and a test asserting the
area.

That is a difference worth having rather than reproducing, and the path is a
rough proxy inside a detection box where a boundary ring is well below the
approximation already being made. It is also off by default:
`segmentation_bootstrap` is `['given']` unless a training config asks for
`ellipse`.

**`hough_circle_detector.py` was looked at and left.** It needs `HoughCircles`
and therefore `Canny`, neither of which exists here, and it is golden-recorded
against OpenCV's own output -- so it is the same class as SIFT and SGBM rather
than a tractable port, and the earlier note that listed it as tractable was
wrong.

**Green:** BASELINE, UNIT and CORE 475 of 475 with 5 new kernel cases (143 in
`unit:image_kernels:python`); GOLDEN and CRITICAL 10 of 10. `install.txt`
unchanged -- `fill_ellipse` went into the existing `draw.h`.

`tools/3d.py` off cv2, and a verified map of what is actually left.

The tool listed `cv2` in `REQUIRED_PACKAGES` and **never called it** -- not one
cv2 symbol appears in the file. It made `opencv-python` a hard dependency of a
tool that does not use it, and `--install-deps` offered to install it. 22 files
now.

That was found by checking rather than estimating, after two entries in a row
claimed things about the remaining work that were wrong: one said the rest all
needed an open decision, and one listed `hough_circle_detector.py` as
tractable. Neither was true. So here is the set, verified by listing every cv2
symbol each file uses and subtracting what `image_kernels`, `projection`,
`geometry`, `calibration`, `imageops`, `opencv_yaml`, `chessboard` and `blobs`
already provide:

**Needs a decision, not effort** (golden-recorded against OpenCV's own output,
so a port has to reproduce it or be given a tolerance): `ocv_color_correction`
-- every kernel it needs already exists, and lite-findings 2.35 has the
measurement -- plus `ocv_enhancer`, `hough_circle_detector`,
`ocv_stereo_disparity`, `netharn/disparity`, and the SIFT cluster
(`ocv_sift_surf`, `ocv_flann_matcher`, `ocv_feature_types`,
`registration_utils`, `multimodal_registration`, `colmap/reconstruction`,
`test_ocv_features`).

**Needs a large algorithm**: `Canny`, SGBM, SIFT, Farneback,
`calcOpticalFlowPyrLK`, MOG2, `grabCut`, `fastNlMeansDenoisingColored`.

**No offline equivalent**: `image_viewer`, `tests/examples/test_utilities`,
`tools/inspect_file` -- `imshow`, `namedWindow`, `waitKey`, `VideoCapture`.

**Portable now, with care, and not blocked on anything:**

* `netharn/stereo.py` -- 28 symbols, of which **only `findEssentialMat` is
  missing, and it sits inside `if 0:`**. Dead code, and the block itself shows
  `E = K1.T @ F @ K1` as the alternative. `convertMaps` is a no-op here since
  our rectification maps are already float, and `_coerce_interpolation` is
  kwimage's rather than cv2's. The real work is sixty mechanical sites with
  subtleties -- flag accumulation through the progressive calibration,
  `undistortPoints` with R and P, negated distortion for the inverse maps --
  across a file with no test coverage and no importers. Worth doing carefully,
  not quickly.
* `stereo_algos.py` -- everything but MOG2. Porting it would not drop the file
  count, since MOG2 keeps cv2 imported, and `minAreaRect` needs convention work
  first: OpenCV normalises its angle into [0, 90) and swaps width and height to
  suit where `min_area_rect` keeps the edge it found, and the doctest at
  `oriented_bbox` pins `angle=-90.0`, so the difference is observable.

**Green:** `tools:3d` passes; BASELINE, UNIT and CORE 475 of 475; GOLDEN and
CRITICAL 10 of 10.

`netharn/stereo.py` is off cv2 -- 21 files -- and it has a test for the first
time.

The last entry called this one "portable now, with care" and then declined it
because the file has no coverage and no importers, so nothing would catch a
mistake. That was the wrong conclusion from the right observation: no coverage
is a reason to **write the check**, not to skip the work.

Every symbol it needed already existed. The port is `calibrate_camera` for the
progressive single-camera fit, `stereo_calibrate`, `stereo_rectify`,
`rectification_maps`, `undistort_points`, `project_points`, `reproject_to_3d`,
`image_kernels.remap` and `opencv_yaml` -- about sixty sites across the class,
the demo and the notes.

Four things were not the mechanical substitution they looked like, and three
of them were caught by checking a signature rather than by the port failing:

* `stereo_calibrate`'s flag is `fix_intrinsics`, plural, and its rotation and
  translation come back at 1 and 2 where cv2 returned the intrinsics it was
  told to keep and put them at 5 and 6.
* `stereo_rectify` returns a **dict**, not the tuple whose first five entries
  `ret2[:5]` unpacked, and `CALIB_ZERO_DISPARITY` is not a flag it takes --
  it is the only mode it implements.
* `convertMaps` had nothing left to do: it existed to turn the fixed-point
  `CV_16SC2` pair back into floats, and `rectification_maps` returns the float
  form already.
* `findEssentialMat`, the one symbol with no replacement, sits inside `if 0:`
  and has never run. Its own last line is how to get E without it -- the
  essential matrix is the fundamental one carried through the intrinsics --
  so the block now uses `geometry.find_fundamental` and says so.

Two deliberate differences. `INTER_LANCZOS4` in the demo became bicubic, which
is a visible quality choice in a function that draws pictures for a person to
look at; and `rectify_image` took an `interpolation` argument it has never
used -- the call under it asked for cubic whatever the argument said -- which
is kept rather than quietly given the meaning it looks like it has.

**Measured against cv2**: the rectification maps are **bit identical**;
`rectify_points` agrees to 1.7e-13 px; rectify then unrectify round trips to
7.3e-7 px, which says both directions are right rather than that one was used
twice; and `rectify_image` is 2 counts at worst with a 0.016 mean on a
structured scene, 7 and 1.01 on pure noise -- the adversarial case for any
interpolator. Both are the fixed-point-versus-double cubic difference the
goldens already carry a (4.0, 0.25) tolerance for under `warp/ocv`.

`unit:object_detectors:netharn_stereo` is new, seven cases, and checks
properties rather than OpenCV's numbers where it can: a map read at a
rectified pixel must give back the point that rectifies to it, and unrectify
must undo rectify.

**Green:** BASELINE, UNIT and CORE 476 of 476; GOLDEN and CRITICAL 10 of 10.

`tools/convert.py` off cv2 -- and the reason it was still on it is the point
of this entry.

The file count has been produced all along by grepping for `import cv2`.
`tools/convert.py` does not contain that line. It builds a lazy module object
instead:

    cv2 = _LazyModule(lambda: __import__('cv2'))

and then calls `stereoRectify`, `FileStorage`, `projectPoints` and
`stereoCalibrate` through it. The grep saw nothing, so the file has been
counted as clean while calling four OpenCV functions, and the "verified map"
of the last entry had a hole in exactly the place it claimed to be
authoritative.

It was found by cross-checking two lists that should have matched -- files
*using* `cv2.` against files *importing* cv2 -- which is a check worth keeping:
anything in the first list and not the second is either prose naming a
function we replaced, or a dependency hiding behind an indirection. Doing that
over the tree turned up one real case and thirty-odd prose mentions.
`packages/` has two more, both `from cv2 import ...`, and both in vendored
code.

The port needed nothing new: `stereo_rectify`, `opencv_yaml`,
`project_points` and `stereo_calibrate` all existed. The same two contract
differences as `netharn/stereo.py` applied -- `stereo_rectify` returns a dict
and implements zero disparity as its only mode rather than as a flag, and
`stereo_calibrate` puts R and T at 1 and 2 -- plus a third: cv2's
`stereoRectify` returned a seven-tuple whose last two entries are the valid
regions of interest, which this file unpacked and never used.

So the count was 22, not 21, and is now genuinely 21.

**Green:** `tools:convert` passes; the `tools` label is 22 of 25 with the same
three pre-existing failures (`index`, `inspect_file`, `run_bulk`), unchanged
by this; BASELINE, UNIT and CORE 476 of 476; GOLDEN and CRITICAL 10 of 10.

Three more off cv2, and the three `tools` failures were one bug.

`tools/inspect_file.py` asked cv2 to decode a first frame when `ffmpeg` was
not on the path. PyAV is the same libavcodec that branch shells out to and is
what `library/video_io/pyav_video_input` already reads every video with, so
the fallback is now PyAV -- and its answer is **stronger**, not merely equal:
an OpenCV built without a video backend opens nothing, so a failure there
could not be told from a file that genuinely does not decode and the whole
branch had to collapse to `None`. PyAV brings its own decoders, so a failure
there means the file. Checked on `clip.mp4` and `clip_vfr.mp4` (True) and on
eighteen bytes of rubbish with a `.mp4` on the end (False, where cv2 said
None). Our own tree: 21 files to 20.

`ocv_watershed` is off cv2 too, on `image_kernels.watershed`, which has been
written and bound since P2 and which nothing called. The flooding is handed
**RGB** rather than BGR, because `cv::watershed` measures the distance
between two pixels as the largest of the three per-channel absolute
differences and the largest of three numbers does not care what order they
are in -- so the swap `_to_bgr` does for `cv::grabCut`, which fits a mixture
in the space it is handed and does care, would only have been work done to
be undone. Checked both ways: eight random marker layouts over `rgb8.png`
agree with `cv2.watershed` on every one of 6144 pixels, and the three
recorded `ocv_watershed` goldens replay exactly. `grabCut` is still OpenCV's
and still gets BGR; that file's `import cv2` stays until a min-cut is
written, so the file count does not move for it.

**The three `tools` failures that have been called pre-existing for four
entries were one bug, and it was ours.** `tools:index`, `tools:inspect_file`
and `tools:run_bulk` each load a tool by path with the `viame` package
stubbed out of `sys.modules`, and each stubbed `viame.core` -- a module name
that P2 renamed. The tool then imports `viame.utilities` or
`viame.descriptors`, the stub does not cover it, and the import falls through
to a `viame` that is a bare `ModuleType` and not a package. Renaming the
three stub keys is the whole fix. The `tools` label is 25 of 25 for the first
time in this work, and `tools:inspect_file` now actually exercises the file
the entry above changed, which is the part that matters: it was passing
nothing while reporting a failure that looked environmental.

Two headers were being built and never installed. `corners.h` and
`watershed.h` went in with their bindings and neither reached
`image_kernels_headers`, so the python module had them compiled in and a C++
consumer of the install did not. Both are listed now.

**Green:** BASELINE, UNIT and CORE 476 of 476; GOLDEN and CRITICAL 10 of 10;
`tools` 25 of 25.

Farneback optical flow, written out, and a constant that had gone stale.

`image_kernels/optical_flow.h` is `cv::calcOpticalFlowFarneback` with `flags`
at zero: the quadratic fitted to every neighbourhood by weighted least
squares, the two fits solved for the displacement between them, averaged over
a box and re-estimated, coarse to fine. It agrees with cv2 to **7e-5 of a
pixel at worst** over six frame sizes from 63x81 to 1080p and one, two and
four pyramid levels -- float32 rounding and nothing else.

It was built the right way round: a numpy prototype first, checked against
cv2 at a single pyramid level until it agreed, and only then written in C++.
That order paid for itself twice. The first check was 0.68 of a pixel out and
the reason was not the algorithm -- `levels=1` in OpenCV means *two* levels,
because the count is how many are added above the frame -- and the second was
0.15 out because OpenCV Gaussian-blurs even the level it does not resize,
with a three tap kernel it derives from a sigma of zero. Neither is visible
in the description of the method; both are visible in a difference.

Three things it needs are OpenCV's rather than ours, and each is written out
in the header with the reason:

* the pyramid resamples by **OpenCV's** bilinear convention, which puts the
  destination centre at `(i + 0.5) * scale - 0.5`; `resize_bilinear`
  reproduces VXL, which spans the source corner to corner, and the half pixel
  between them is a whole pixel of flow by the time the pyramid is back down;
* the rim is faded by a five entry weight table before the box average;
* the two by two solve carries a 1e-3 on the determinant.

The filter `ocv_optical_flow` is now on it, and `library/image_processing/
optical_flow.py` is off cv2. 20 files to 19.

**What the port turned up is bigger than the port.** The recorded golden
failed at first, and not because of the flow: `image_kernels`' `rgb_to_gray`
is BT.601 at fourteen fractional bits, which is what OpenCV used through
version 4, and the build ships **OpenCV 5.0, which uses fifteen** -- and not
by doubling, since green gains a count and blue loses one. A quarter of a
percent of colours differ by one grey level. That had been invisible because
the golden checking `rgb_to_gray` was recorded with a tolerance of 1, exactly
the size of the gap, and because nothing downstream read a grey level as a
number until this filter did: a quarter of a percent in became 5.9% of output
pixels moved by up to three counts. Finding 2.36 has the method for fitting
the constants back, and the shift is corrected.

With it corrected the golden is **one pixel in seventy thousand, by one
count**, which is the byte truncation catching a magnitude that sits within a
millionth of a grey level of the boundary. `TOLERANCES` carries (1.0, 0.001)
for `ocv_optical_flow` and the three pipelines that wrap it --
`train_aug_add_optical_flow`, its `_adaptive` twin and `train_aug_all_motion`,
the last of which the name filter missed the first time and the full replay
caught -- with the measurement in the comment. That is inside the envelope already accepted --
`ocv_convert_color` at (1.0, 0.5), warp/ocv at (4.0, 0.25) -- rather than the
four-times-the-loosest that `ocv_color_correction` would have needed.

Twelve unit tests, including the one that pins OpenCV's edge: a frame against
itself is not still on its last row, because a pixel there has no neighbour to
interpolate the second fit from, and `cv2` puts the same 0.047 in the same
corner to within 6e-8.

**Speed.** 0.83 s for a 1080p pair at four levels against cv2's 0.5, compiled
at -O3, which is what the shipped wheel is built at. The **merged build here
is not**: its `CMAKE_BUILD_TYPE` is empty, so it compiles with no `-O` flag at
all and the same call takes 4.0 s. A timing taken from this tree is a timing
of the tree. Every number in this entry and the ones after it is -O3. Getting to 1.5x took three passes:
the pyramid's Gaussian is separable rather than `filter_2d`'s square one (the
coarsest level asks for a seventeen tap blur of the *full resolution* frame,
which is 289 weighted samples a pixel the square way and 34 the other), the
polynomial fit pairs its taps by the symmetry of the weights, and the box
average keeps one row of vertical sums rather than the whole column -- which
on 1080p is eighty megabytes written and read three times per level.

**Green:** BASELINE, UNIT and CORE 476 of 476; GOLDEN and CRITICAL 10 of 10.


Sparse tracking too, and a pyramid that was one level too tall.

BoT-SORT's camera motion compensation is off cv2. It needed three things and
two of them are new kernels:

* `image_kernels.good_features_to_track` -- Shi and Tomasi's corner measure,
  which is `min_eigen_value` above it, thresholded at a fraction of the
  strongest, reduced to local maxima and thinned by a minimum distance. It
  returns the **same list** `cv2.goodFeaturesToTrack` does, position for
  position, over two images and three distance settings including zero;
* `image_kernels.lucas_kanade` -- `cv2.calcOpticalFlowPyrLK`, the window
  matched in fixed point at fourteen bits over a pyramid. Status identical
  and positions within 1.7e-4 of a pixel, often exactly equal;
* `utilities.geometry.find_homography`, which already existed.

Two details decided the answer rather than the last decimal.

The first is that **OpenCV squares the termination epsilon once, up front**,
and compares it against the squared step -- so the shipped 0.01 is a
hundredth of a pixel squared. Missing it stops several iterations early and
lands a tenth of a pixel out, which was the whole of the first
disagreement.

The second is worth more than the port. The first version agreed with cv2 to
a thousandth of a pixel on blurred noise and then, on a fixture built as a
**periodic grid of squares**, followed 61 points where cv2 followed 100 and
put the median displacement at 25 pixels where the truth was 5. The cause was
not the tracker: OpenCV stops the pyramid as soon as the next level would be
no bigger than the matching window, and this built one more. A level the
window does not fit inside is not a level a point can be matched on, and on
a scene that repeats every twenty pixels the coarse estimate locks onto the
wrong repeat and the point never comes back. On random texture the extra
level converges to the same answer and the fault is invisible; the periodic
fixture is what made it visible, and it is now a test that asks for nine
levels and requires the answer to be the one two levels gives.

`CameraMotionCompensation` also stopped asking for `COLOR_BGR2GRAY` on an
array `image.asarray()` hands over as **RGB**, which had been reading the red
channel as blue. The weights are the right way round now, which moves the
corner list on a strongly coloured frame and not at all on a grey one.

Nine tests for the class, held to the motion that is in the pair rather than
to a recording, because this tracker has never had one; twelve more for the
two kernels.

**Cost.** On a 1080p frame at -O3, 1000 corners take 0.255 s against cv2's
0.057 and following them takes 0.108 against cv2's 0.008 -- so the motion
compensation goes from about 0.065 s a frame to about 0.36. The gap is
vectorisation: both inner loops are a window swept scalar where OpenCV sweeps
it eight or sixteen pixels at a time. It is worth saying out loud because
BoT-SORT also runs a re-identification network per frame, which is the larger
number, but 0.3 s is not nothing on a long video. The merged build compiles
at -O0, so a timing taken there is about five times this and is a timing of
the build.

Our own tree: 18 files, counting the way every entry before this one has --
the six under `tests/golden/` that record *from* OpenCV are not in it and
never were.

**Green:** BASELINE, UNIT and CORE; GOLDEN and CRITICAL; tools.
Two attempts that are not commits, written down where the next one will find
them.

`hough_circle` and `ocv_stereo_disparity` are the two files left whose only
cv2 call is an algorithm rather than a primitive, and both were prototyped
against cv2 this round. Neither landed, and the notes are worth more than the
attempt: finding 2.37 has Canny reproducing bit for bit and `HoughCircles`'
radius turning out to be a ten-bin-per-`dr` histogram rather than the sorted
distance walk the old source describes, with `dp = 1` matching until a wider
sweep said otherwise; finding 2.38 has SGBM's cost, window, selection,
subpixel, consistency check and median all reproducing **exactly** on a one
row image at `P1 = 1, P2 = 2`, the drift appearing in the later rows once the
three vertical directions have something to read -- a statement this entry
has now had to make twice, because the first version of it generalised from
one row and the second from four -- and an OpenCV quirk that any port has to copy: the cost is not updated for
the last `SADWindowSize/2` rows of every image, because the guard that skips
them contradicts the clamp that was meant to replicate them.

Both entries say where the next attempt starts, which is the point of writing
them down rather than leaving a branch.

The sparse tracker, three times faster, with the same output to the last bit.

The entry above measured BoT-SORT's motion compensation at 0.255 s to find a
thousand corners in a 1080p frame and 0.108 to follow them, against cv2's
0.057 and 0.008, and put the gap down to vectorisation. **Most of it was not
vectorisation; it was three places where this code resolved an image border
with a switch, per tap, per pixel** -- the same mistake the Farneback entry
had already found and fixed in the pyramid's Gaussian and which was never
carried across. Measured rather than guessed: `min_eigen_value` was 0.219 of
the corner detector's 0.245, and building the pyramid was 0.085 of the
tracker's 0.111, which left the window loops everyone would have blamed
accounting for 0.03.

What changed, in the order it paid:

* the corner measure's Sobel is separable, and its horizontal halves live in
  a three row ring rather than two full planes of `double`. `sobel< float >`
  reaches the same numbers through `filter_2d`, which sweeps the square nine
  tap kernel and dispatches on the border rule at each tap -- eighteen calls a
  pixel for the two derivatives. **0.219 to 0.115**;
* the three box sums share one sweep, and the covariance is written once
  rather than materialised three times. Six passes over twenty-four megabytes
  became two. **0.115 to 0.066**;
* `pyr_down`, `scharr_deriv` and the padding ask `border_index` once per
  position and keep the answer, instead of once per tap per pixel -- some
  fifty million dispatched calls a pair. The padded copy also memcpy's the
  rows that reflection has already built. **Pyramid 0.085 to 0.044**;
* the Scharr derivative is written straight into the padded buffer instead of
  into a plane of its own that was then copied, and only the rim of that
  buffer is zeroed rather than all nine megabytes of it. **0.044 to 0.039**;
* the image is walked by row pointer rather than by `image_of::operator()`,
  which is three multiplications to reach a pixel whose neighbour is already
  under the pointer. **0.068 to 0.061**.

Measured on an idle machine, twice, both -O3:

    corners            0.245 -> 0.097 s
    following 1000     0.110 -> 0.072 s
    together           0.355 -> 0.169 s

**And then the comparison against cv2 had to be redone, because it was not a
fair one.** cv2's build reports `Parallel framework: pthreads`, and
`calcOpticalFlowPyrLK` parallelises over points; this machine has sixteen
cores. Restricted to one thread cv2's tracker goes from 0.0066 s to
**0.0211** -- so a factor of 3.2 of what had been written down as "OpenCV's
vectorisation" was simply OpenCV using the other fifteen cores. Corner finding
barely moves (0.0386 to 0.0337), so that part is not thread-parallel.

    same -O3, one thread each        ours      cv2     ratio
    corners                          0.097    0.034     2.9
    following 1000 points            0.072    0.021     3.4
    cornerMinEigenVal alone          0.061    0.014     4.5

The instruction set turns out **not** to be the constraint, which is worth
recording because it was the next guess. cv2 dispatches to AVX2 and AVX512 at
runtime and this tree builds for the x86-64 baseline, but giving it
`-march=native` moves the corner measure from 0.068 to 0.062 and makes the
tracker *slower*, and `-ffast-math` on top changes nothing either. GCC is not
vectorising these loops whatever it is allowed to use, so what is left is
memory traffic and scalar structure rather than missing instructions.

So the cheapest thing still on the table is **threading, not intrinsics**:
following a point is independent of every other point, so the same parallel
sweep OpenCV does would keep the answer deterministic. That is a decision
rather than a change -- VIAME pipelines may already be parallel above this,
where threading inside would oversubscribe -- so it is left alone and noted.

The rest of the Farneback filter is untouched and still 0.87 s at four levels,
within 7e-6 of a pixel.

**Every one of these was meant to be arithmetic-preserving, and was checked
to be.** Not against cv2 -- against the previous build: the committed headers
were checked back out, rebuilt, and run over the same twenty-six
configurations, and the output is byte for byte what the optimised code
produces, including one disagreement with cv2 that both share.

That disagreement is worth naming, because the wider sweep is what turned it
up and the earlier entry had claimed better. On one of twenty-six
configurations, at `levels=0` only, **one point of 159** gets a different
status from `cv2.calcOpticalFlowPyrLK`: it sits on the edge of the
`minEigThreshold` test, where the corner strength is compared against 1e-4
after an accumulation OpenCV performs in `int` and this performs in `int64`.
A saturated Scharr over a 21 by 21 window reaches 2.9e10, which is past what
`int` holds, so the one place this port declines to reproduce OpenCV exactly
is the place where what OpenCV does is wrap. Followed positions still agree to
7.6e-5 of a pixel and every status agrees at every other level and
configuration.

**Green:** BASELINE, UNIT and CORE 477 of 477; GOLDEN and CRITICAL 10 of 10.

And the same fix in the general place, which is where it should have gone.

The entry above fixed `min_eigen_value` by not using `sobel< float >`, and the
Farneback entry before it fixed the pyramid's blur by not using
`gaussian_blur`. Two kernels routing around the same shared code is a sign the
shared code is the problem, so `filter.h` now carries both fixes itself:

* `filter_2d` splits the pixels whose whole footprint is inside the image from
  the rim that is not. The taps are visited in the same order on both paths and
  the zero ones skipped the same way, so it is exact by construction; what the
  inside path drops is `sample_with_border`, which switches on the border rule
  **per tap**;
* `separable_filter` does two one dimensional passes, and `gaussian_blur` and
  `box_blur` are on it. An N by N kernel costs N^2 weighted samples a pixel
  swept square and 2N swept twice.

    gaussian_blur, 1080p    3 taps   0.063 -> 0.039 s
                            7 taps   0.306 -> 0.068 s
                           17 taps   1.671 -> 0.144 s

Both are bound to python and used well past the tracker, so this is the one
change today that anything else benefits from.

**Going separable is not exact by construction** -- the square pass multiplies
the two kernel weights together before touching the pixel and two passes do
not, and floating point multiplication does not associate. So it is measured
rather than assumed, and the measurement is now a test: three image sizes,
four kernel widths, five border rules including `CONSTANT`, a three plane byte
image and a float one, identical in all sixty. The recorded
`gaussian_blur_matches_opencv` and `box_blur_matches_opencv` goldens replay
unchanged, which is the same statement from the other direction.

`blur_plane` in the optical flow stays hand written, and its comment now says
why for the right reason: not because `gaussian_blur` is slow any more, but
because everything around it works on flat vectors and going through
`gaussian_blur` would copy a plane into an `image_of` and back for every level
of every frame -- a hundred and twenty megabytes at 1080p to save twenty
lines.

Finding 2.39 collects the whole thing: the same performance bug three times,
none of it the arithmetic, and two confounds in the comparison that had never
been controlled for.

**Green:** BASELINE, UNIT and CORE 479 of 479 -- the two new filter tests --
and GOLDEN and CRITICAL 10 of 10.

Threading the tracker, and what threading it exposed.

The entry above left threading as a decision rather than a change, and the
decision was to do it. `lucas_kanade_flow` takes a `threads` count following
`windowed_trainer`'s convention -- positive is taken as given, zero asks for
one per core up to a cap of 32, one runs inline rather than paying for a pool
-- and divides the points. Following a point reads the pyramid and writes its
own two answers, so the division cannot change the answer, and a test asserts
that at 1, 2, 3, 8 and auto it does not.

**It is parity rather than a crutch, and that is measurable.** cv2 threads the
same loop and not the other one:

                            cv2, 1 thread   cv2, 16 threads
    goodFeaturesToTrack          0.0351          0.0440
    calcOpticalFlowPyrLK         0.0375          0.0118

So the tracker is 3.2 times faster on sixteen cores and the corner detector is
**slower** -- thread overhead on work that is not divided. Which settles the
question the other entry left open: threading the tracker matches what OpenCV
does, and threading the corner detector would be covering for something else.

**And threading it was what found the something else.** The first threaded
measurement was 0.068 to 0.058 -- 1.17 times for sixteen cores -- because the
pyramid build was 0.039 of it and serial. Amdahl, in other words, pointing
straight at the part that had not been profiled. Timing inside the pyramid:

    pyr_down       0.0052 s     <- the largest single piece
    scharr_deriv   0.0031
    zero-fill      0.0015
    pad_reflect    0.0002

`pyr_down` was reaching its pixels through `image_of::operator()`, which is
three multiplications and an index the compiler cannot prove monotonic. This
is **integer** work with no associativity question in it, so once the loop is
plain pointers with a fixed stride the compiler widens it by itself:
**0.0052 to 0.0018**, with no intrinsics written. `pad_reflect` also stopped
gathering the middle of each row, which is the row -- only the two 21 pixel
pads are a gather -- and `scharr_deriv` took the same row pointers.

    pyramid build   0.085 -> 0.018 s

The corner measure went to **float**, which is not a precision concession but
the precision `cv::cornerMinEigenVal` itself uses: its Sobel is `CV_32F` and
its box filter accumulates in float. Agreement with cv2 is unchanged at 3.8e-7
relative, and the corner list is identical on all forty-eight configurations
tried -- three seeds, four sizes, two block sizes, three minimum distances.
0.064 to 0.050.

Where it now stands, all -O3, 1080p, a thousand corners:

                        started    now      cv2 1thr   cv2 16thr
    corners              0.245    0.088      0.035       0.044
    following            0.110    0.032      0.038       0.012
    together             0.355    0.120      0.073       0.056

Like for like on one thread it is **1.9 times** cv2 rather than the 5.5 this
began at, and as configured 2.2 times.

**What is left is genuinely cv2's SIMD, and IPP is not the answer either.**
The build carries Intel IPP 2026.0.0, so that was the next suspect; turning it
off with `cv2.ipp.setUseIPP(False)` makes `cornerMinEigenVal` *faster*, 0.0171
to 0.0128, so cv2's own vector path is beating IPP and there is no library
advantage being hidden. The remaining three times on the corner measure is
hand written intrinsics over a Sobel, a box filter and an eigenvalue, against
scalar float here -- and unlike `pyr_down` these are floating point reductions,
where the compiler will not widen the loop without permission to reassociate,
which would cost the agreement that has been checked at every step.

**Green:** BASELINE, UNIT and CORE 479 of 479; GOLDEN and CRITICAL 10 of 10.
The determinism test is a new case inside an existing python file, which is one
ctest entry, so the count does not move for it.

**One tier 1 run in the middle of this was not green, and the cause is not
established.** It failed seven tests -- `external_plugins.a_library_without_
the_entry_point_is_skipped` with a subprocess abort, and six `logger` cases
that count the lines they capture. Nothing here touches either. The same
binaries then passed 479 of 479 on the next run, and those twenty-seven tests
pass twelve times out of twelve at `-j8` on their own, so it needs the whole
suite's company to appear.

What was ruled out: it is not load or timing, because the logger tests capture
`std::cerr` by swapping in an `ostringstream` inside the one process; and it is
not the environment leaking between cases, because each gtest case is its own
process. What was found while looking, and is worth someone's attention
whether or not it is the cause: `external_plugins` sets its plugin path to
`$<TARGET_FILE:viame_library>` and `dlopen`s **libviame.so itself**, a library
already loaded into the test process. That is a fragile thing to do, and a
subprocess abort is what it would look like.

Recorded rather than explained, and not claimed fixed. What is verified is the
work in this entry: the golden replay is 10 of 10, the tracker agrees with cv2
over the twenty-six configuration sweep, the thread count does not change a
bit of the answer at 1, 2, 3, 8 or auto, and the 164 python kernel cases and
nine camera-motion cases pass.

Optimisation becomes opt-out, and two flags move to where they belong.

VIAME set **no default build type**. CMake leaves `CMAKE_BUILD_TYPE` empty,
empty means no `-O` flag, so `cmake ..` with nothing else said produced an
unoptimized build and said nothing about it. That is what `build/merged-build`
is, and the same code at `-O3` is about five times faster -- a 1080p Farneback
call goes from 4.0 s to 0.83. The wheels were never affected, because
`cmake/wheel/build_matrix.sh` and its PowerShell twin pass `Release`
explicitly; what was affected was every tree configured by hand, and **the
tests, which have therefore only ever exercised an unoptimized build.** That
last part is the real exposure: if `-O3` moved a numeric result, no golden
would know.

The root `CMakeLists.txt` now defaults to `Release` when nothing is asked for,
guarded on `CMAKE_CONFIGURATION_TYPES` so a multi-config generator is left
alone, and `FORCE`d because the empty value is already in the cache of every
tree configured before this.

Two flags were also in the wrong variable:

* `-std=c++11` was prepended to every compile by `viame-flags-gnu.cmake` and
  `viame-flags-clang.cmake`, and then `CMAKE_CXX_STANDARD 17` appended
  `-std=gnu++17`. The later one won, so the build was correct, but every
  translation unit carried a contradictory flag and anything reading
  `compile_commands.json` would believe the first. The `CMAKE_CXX_STANDARD`
  already does this job, so the line is gone;
* `-Wl,--no-undefined` and `-Wl,--copy-dt-needed-entries` were compile flags.
  The compiler ignores them there; they reached the linker only because CMake
  also puts `CMAKE_CXX_FLAGS` on the link line. They are linker flags now, via
  a `viame_check_linker_flag` beside the existing compiler-flag check.

**Moving them preserves behaviour exactly, and that was checked rather than
hoped.** The worry with a global linker flag is a C-linked target picking up
`--no-undefined` that did not have it before. There is no such target: of the
316 link rules in the build tree, 308 invoke `/usr/bin/c++` and the other
eight are `ar`, which does not link. So `CMAKE_CXX_FLAGS` was already on every
link line in the tree.

`viame-flags.cmake` also gained an `include_guard`, because appending to
`CMAKE_CXX_FLAGS` is not idempotent and a second include said every flag
twice. It has one include site, so nothing is guarded out that wanted to run.

**Verified without reconfiguring VIAME**, which would have cost hours: a
throwaway project including the real `viame-flags` modules and carrying a copy
of the build-type block confirms all six behaviours -- the default appears when
nothing is asked, an explicit `Debug` is respected rather than forced,
reconfiguring keeps it, the compile line loses `-std=c++11` and gains
`-O3 -DNDEBUG -std=gnu++17`, the linker flags appear on the executable, shared
and module link lines, and a double include no longer doubles anything. It
compiles and links.

**What has not happened is the rebuild.** These files are configure
dependencies, so the next build of `merged-build` will reconfigure itself,
take the `Release` default, and rebuild everything at `-O3` -- hours at `-j2`
on a shared machine, and the one change in this whole phase that could
legitimately move a golden. That is worth doing precisely because it would
close the gap named above, and it is worth doing deliberately rather than as a
side effect of the next `cmake --build`, so it is left for a run of its own.

**Green:** unchanged from the entry above -- these are configure-time files and
the installed binaries are untouched until that rebuild.

The `-O3` rebuild, and the question it was really for.

`merged-build` is reconfigured and rebuilt. The cache went from an empty
`CMAKE_BUILD_TYPE` to `Release`, the compile line lost `-std=c++11` and gained
`-O3 -DNDEBUG`, the two `-Wl,` flags moved to the link line, and the whole tree
rebuilt in **17.5 minutes at -j2** with no errors. The estimate given
beforehand was "hours", which was wrong by an order of magnitude and is worth
recording as such: this tree is much smaller than the VIAME it came from.

`-O3` is live in the installed module, not merely in a benchmark:

    Farneback 1080p, 4 levels    4.0 s  ->  0.816 s
    corners (1000, 1080p)                   0.077
    following 1000 points                   0.021
    gaussian_blur, 17 taps                  0.185

The five times on Farneback is the number predicted from the missing `-O`
flag, which also means every timing quoted in the entries above -- all taken
from separately compiled `-O3` benchmarks -- describes what this tree now
actually produces. The two measurement paths agree: 0.077 and 0.021 through
the install against 0.088 and 0.032 from the standalone benchmarks.

**The point of the rebuild was not the speed.** It was that the goldens had
only ever been replayed against an unoptimized build, so nothing had ever
checked whether `-O3` moves a recorded number -- and the default tolerance is
`(0.0, 0.0)`, exact, so there was no slack to hide in.

A prediction was written down before the run: they would pass, because the
three ways `-O3` usually moves floating point are all absent here. No `-march`
or `-mfma`, so FMA contraction cannot happen on the baseline x86-64 target; no
`-ffast-math` or `-fassociative-math`, so no reassociation; and x86-64 uses SSE
for scalar float, so no x87 excess precision. That was checked against the
generated `flags.make` rather than assumed -- none of those flags appears
anywhere in the tree.

It held. **Not one recorded value moved**:

    BASELINE, UNIT and CORE    479 of 479
    GOLDEN and CRITICAL         10 of 10
    tools                       25 of 25

So the recordings are now known to be optimisation-independent, which they
were only assumed to be before, and the tests and the shipped wheels are
finally exercising the same kind of build. That is the result worth having;
the five times faster is a side effect.

**Green:** BASELINE, UNIT and CORE 479 of 479; GOLDEN and CRITICAL 10 of 10;
tools 25 of 25 -- all at `-O3`, for the first time.

`stereo_algos` off cv2, and the background mixture written out.

`gmm_motion_detector` is a process three shipped pipelines name, and
`stereo_algos.py` behind it had **seven** different OpenCV calls and no tests
of any kind. Both halves of that are fixed. 18 files to 17.

The one real algorithm was `cv::BackgroundSubtractorMOG2`, now
`image_kernels/background.h`: Zivkovic's per-pixel Gaussian mixture, with the
complexity reduction prior that lets a mode fade out and be dropped. It
reproduced cv2 **exactly on the first run** -- six sequences and 220 frames in
the prototype, then 310 frames through the binding, grayscale and colour, a
history shorter than the run, a step change in lighting, thresholds from 9 to
30, and not one pixel of one mask differs. Shadow detection is not
implemented and says so: the one caller asks for it off, and with it on the
mask carries a third label rather than two.

The rest were replacements that already existed -- `convex_hull`,
`min_area_rect`, `label_components`, `morphology`, `dilate` and
`projection.project_points` -- plus the deletion of an OpenCV 2 fallback that
had been dead for as long as the file has required OpenCV 3.

Two things needed care rather than substitution.

**`box_points` had to keep OpenCV's corner order.** `box_points()[0]` and
`[2]` are a diagonal, and which diagonal they are decides the head and tail
proxies the measurement pipelines use. `min_area_rect` returns the edge it
found where OpenCV names the edge lying in [-90, 0) the width, so the port
derives OpenCV's naming from the corners and then applies `cv2.boxPoints`'
own formula. It reproduces the corner list the module's docstring has always
claimed, to the digit.

**`disk` is not `cv2.MORPH_ELLIPSE`.** Finding 2.41 has it: `disk` reproduces
VXL's structuring element, rounds an even size down to a symmetric odd one,
and is pinned by the VXL recordings, so it could not be changed. `ellipse` is
a new shape beside it, matching `cv2.getStructuringElement` at twelve sizes,
including the detail that its row extents are **rounded** rather than
truncated.

**How it was checked, and the check that was worthless first.** The old file
was pulled from git, imported beside the new one, and both run over the same
frames. That comparison said 30 of 30 identical while comparing **zero
detections** -- the synthetic targets were a seventh of the 800 pixels the
shipped filter demands. Finding 2.40 is about that. With targets the filter
accepts, the comparison found a real difference, which was the structuring
element; with that fixed, over 88 frames carrying 24 detections the bounding
boxes are **identical** and the oriented-box corners agree to 3.3e-5 of a
pixel, the measured diagonal to 1.1e-7 relative.

Nineteen tests where there were none: ten for `stereo_algos`, pinning what its
docstrings claimed and nobody had checked, and nine for the mixture and the
new element. The first of the ten asserts the test sequence produces
detections at all, so the rest cannot quietly empty out again.

## L*a*b* forward, exact -- and a recording that was of the wrong thing

**`rgb_to_lab` is now bit-identical to cv2 on all 16777216 8-bit triples.**
The whole input domain, not a sample. P7-T03 had declined to reproduce
OpenCV's fixed-point tables, reasoning that a port working in double is more
accurate and therefore better; that is right for a library and wrong here,
because the `ocv_enhancer` and `ocv_color_correction` goldens are recordings
of cv2 compared at zero tolerance. Better is not a pass. Finding 2.42.

**What decided it was a float.** The gamma table, the 12- and 15-bit shifts
and the matrix all came out of the structure. The cube-root table needed its
argument rounded to float first -- computed in double the conversion is wrong
on 1671 triples -- and then two of its entries still would not come out,
sitting a ten-thousandth above a rounding tie where OpenCV's cube root lands
below and arithmetic lands above. Those two are pinned as data with the
measurement beside them. One is reachable, and it alone was moving 17645
triples.

**The two cv2 versions.** The prototype agreed with cv2 and the C++ did not,
on the same inputs and the same algorithm: the prototype had run under the
install's cv2 5.0.0 and the C++ check under the system's 4.12.0, whose tables
differ. The recordings name the install they were taken in, so 5.0.0 is the
contract -- and "matches OpenCV" turns out to be a claim about a version.

**The inverse is exact as well, by reading rather than inferring.**
`cv::cvtColor`'s 8-bit Lab-to-RGB is a separate implementation from its own
float path -- cv2's float answer rounded to a byte disagrees with cv2's 8-bit
answer by a count on 2.8% of triples -- so the float path, which had already
been reproduced to 1.8e-07 as a natural cubic spline on 1024 knots, was the
wrong target. Rather than spend hours inferring the integer one, OpenCV's
source was read: it is Apache-2.0 and public, and reading a dependency's
implementation is cheaper than inferring it. Exact on all 16777216 triples
first try. `from_lab` is now bit-identical too.

**CLAHE went exact too, and it needed two changes at once.** OpenCV scales the
cumulative histogram in float and blends in float from
`x * (1/tileWidth) - 0.5f`, grouped across-then-down, and rounds half to even
where this rounded half away from zero. Either one left as it was and tens of
pixels in a frame are a count off -- the size of gap a tolerance of 1 absorbs
without anyone deciding to. 192 configurations agree exactly, over eight
shapes, clip limits 0 to 40 and grids 1x1 to 8x8.

**Which does not clear either colour file, and the reason changed.** With the
conversions and CLAHE exact, `ocv_color_correction` looked clear -- it uses no
denoising and every remaining call had a replacement. It is not: three of its
steps agree with cv2 only to a few float32 ULP, and the chain ends in a byte
compared at zero tolerance. `GaussianBlur` on a float image is the instructive
one -- writing the separable pass in float32 in tap order, with OpenCV's own
kernel, gives the *same* 4.6e-05 gap, so it is OpenCV's vectorised
accumulation order rather than a precision choice, and it is not something
OpenCV guarantees across its own dispatch paths. Finding 2.44. The question
there is a contract one -- a tolerance like the `(1.0, 0.001)` that
`ocv_optical_flow` already carries, or stay on cv2 -- and it is recorded
rather than answered. `ocv_enhancer` additionally needs
`fastNlMeansDenoisingColored`, which does not exist here.

**Six more tolerances came down** once CLAHE and the inverse landed: the five
clahe cases and `lab_to_rgb`, all to exact. Of the 60 C++ recordings, **48 are
now held to the byte where 23 were.**

**A recording of the replacement.** `ocv_convert_color`'s `rgb_to_lab` and
`lab_to_rgb` goldens are bit for bit what the real-valued formula produced, so
they record the port rather than the OpenCV it replaced -- and the
`(1.0, 0.5)` tolerance, justified in a comment describing the difference in
the opposite direction, admitted both stories so nothing had to choose. Six of
the eight pairs are now exact; these two disagree with their recordings alone,
the filter's output being identical to cv2 on the same fixture. Finding 2.43.
The re-record is left as a decision, since replacing a recording changes a
contract.

**The C++ recordings are cv2's, and they were carrying slack.** They print
their own margin, and 34 of 60 never approached their tolerance. 28 came down
to what they actually achieve, 19 of those to exact, `rgb_to_lab` and
`rgb_to_gray` among them -- the latter having been a version behind under a
tolerance of exactly 1 once already. The five left alone are the float
geometry ones, where shaving the headroom off an interpolating path buys a
brittle test rather than a contract.

## Baselines re-recorded for the main merge

`9d2d4d7c4` merged main and left three baselines failing. Both recordings moved
for reasons that are entirely main's, and each was checked rather than assumed
before re-recording.

**`install.txt`: four paths, no losses.** `train_tracker_adaptive.conf` and
`train_adaptive.sh` became `train_tracker_default.conf` and `train_default.sh`,
and `homog_iou_tracker.py` and `homog_iou_trainer.py` are new. That is the whole
diff.

**`pipes.json`: three templates, and nothing else.** The three tracker
templates moved from `ok` to `error` with "unexpected token `[`". That reads
like a broken pipeline and is not one: main moved the `[-TRACKER-IMPL-]`
placeholder off the value side of a `:key value` line onto a line of its own, so
the file is no longer a standalone pipe. `templates/tracker_default.pipe` has
been recorded as `error` with the identical message since long before this
merge, so the state is already precedented -- the other three have simply
joined it. `manipulate_pipelines.cxx` substitutes the placeholder before the
pipeline is ever run, and its four tests pass.

The audit that mattered: **exactly three entries changed status, and exactly
three had their resolved processes change -- the same three.** No other pipeline
moved, and no implementation resolved differently anywhere in the other 286.
`baseline:registry` never failed, so no registered name was lost either.

A third of the file's churn is unrelated to the merge: 38 entries carry new
error *messages* with the same `error` status, because upstream stopped
appending `, thrown from <source path>:<line>` to them. The old baseline had
been recording this source tree's absolute paths and line numbers; it no longer
does.

## The circle transform, and hough_circle off cv2

`hough_circle_detector.py` no longer imports cv2. `image_kernels.canny` and
`image_kernels.hough_circles` reproduce `cv::Canny` and `cv::HoughCircles`
under `HOUGH_GRADIENT`, over 160 and **1440** configurations respectively, and
the detector's golden -- a recording of what the cv2 version detected --
passes unchanged.

**The algorithm was never the hard part.** Three things decided it, and all
three are invisible in a description of the method: the 8-bit Gaussian's
fixed-point kernel (2.45), the fact that the output is sorted by the radius
histogram's count rather than the accumulator peak, and that the whole
transform runs in single precision (2.47).

**Two of my own claims were wrong and are corrected in 2.47.** `dp != 1` was
reported broken on the strength of a comparison against cv2's centres-only
debugging mode, which sweeps a different ray; it agrees exactly. And the
`cmpAccum` ordering rule was reported as the missing piece when it was
necessary but not sufficient.

**The applet tests caught what the golden could not.** The shipped pipeline
sets both radii to 0, where cv2 reads a non-positive maximum as the larger
image extent; read literally the detector returned nothing on every image.
Seven applet tests failed and the golden passed throughout, because the
recorded case sets 3 and 20 explicitly. A recorded contract that never
exercises the shipped defaults is not covering them.

**A tolerance-free result.** Nothing here needed one: 2.45's blur, 2.46's
Canny and 2.47's transform are each compared at exactly zero.

## The enhancer off cv2, and four exactness defects it exposed

`ocv_enhancer.py` no longer imports cv2 -- the most-selected image filter in
the tree, thirteen shipped pipelines, and the last one that was python
*because* of a missing kernel rather than for its own sake. All 15 of its
recordings replay at **zero tolerance**, ours and the `vxl_enhancer` alias's
alike, and the file now works in **RGB**: the channel order was load bearing
for exactly one step, and that step is ours now.

`image_kernels.denoise` and `denoise_colour` are
`cv::fastNlMeansDenoising` and `fastNlMeansDenoisingColored`, exact on 34
configurations. The coloured form converts through **linear** L*a*b* --
OpenCV asks `cvtColor` for `COLOR_LBGR2Lab`, not `COLOR_BGR2Lab` -- so
`to_lab` and `from_lab` now take a `linear` flag, exact on all 16777216
triples in both directions. See 2.59.

**The enhancer was not the work. Four defects it uncovered were.** Each was a
kernel that had been called exact on evidence that could not have found it:

* **`add_weighted` was wrong on a quarter of every sharpened image.** It
  rounded half away from zero; cv2 rounds half to even, accumulates an
  integer image in float rather than double, and **fuses** the two products.
  Sharpening's weights are 1.5 and -0.5, which put half of all byte pairs on
  an exact half -- and it had only ever been checked against 1 and -1 and 2
  and -1, which produce no halves at all. Now exact over 45 weight triples
  times all 65536 pairs. **Its recording carried `"margin": 2` and I had not
  read it**: a recorded margin above zero is an unexamined difference (2.57).
* **`gaussian_blur` had no fixed-point path for 16 bit**, and was a count out
  on 8 percent of a 16-bit frame. `smooth.dispatch.cpp` has a second
  `ufixedpoint32` branch below the 8-bit one. Two kernel details came with
  it: `getGaussianKernelBitExact`'s hand-written small kernels run to size
  **nine**, not seven, and the sigma derived from a size is a **fused**
  `size * 0.15 + 0.35`. Now exact on 825 configurations (2.58).
* **`hsv_to_rgb` was a count low on 74 percent of its output**, and finding
  2.56 had recorded that as unfixable. It is not: OpenCV's vector body
  **truncates** and only the `width % 32` pixels at the end of each row round,
  so truncating is right for every pixel of a frame whose width is a multiple
  of the vector block. From 8718386 wrong triples to **none at all**: the last
  1758 were a fused multiply-add, `1 - s * h` written as one `fnmadd` because
  that is what GCC makes of OpenCV's two intrinsics. The saturation recording
  that 2.56 said could never replay now replays at zero.
* **the float L*a*b* path did not clamp its input**, where OpenCV clamps each
  channel to [0, 1] before the transfer. That clamp is the whole of the answer
  for the one non-uint8 colour image the enhancer can actually produce (2.60).

**2.56 is rewritten, not amended.** Its mechanism was right and its conclusion
-- "no implementation can reproduce it" -- was wrong, because the measurement
behind it was taken on a one-pixel-wide frame, where every row is the scalar
remainder and the vector body is never exercised. That is the reverse of what
a real image does. It cost a tolerance the user had authorised and that turned
out to be unnecessary; nothing in this section needs one.

**One stated tolerance, and it is a frame width.**
`filter_split_and_debayer.pipe` is 240 pixels wide, and 240 is not a multiple
of the 32-float block OpenCV's vector body consumes, so 16 pixels of each row
take its scalar remainder and round where the body truncates. That case is
compared at max 1, mean 0.03 -- measured at 0.023, with 3160 of 64800 pixels
moved -- and the alternative is baking this host's vector width into a kernel.
Every other enhancer recording, 15 filter cases and two pipelines at 96 and
480 wide, is exact.

**What was measured before it was implemented.** After 2.56 the first question
about NLM was not how it works but whether it is a function of its input at
all: repeatable across calls, constant-preserving, interior-invariant when the
frame is widened. It is, on all three. That check costs ten minutes and is now
the first thing to do with any conversion before committing to reproducing it.

## Float `GaussianBlur` is reproducible after all, and so is `normalize`

Finding 2.44 said `cv2.GaussianBlur` on a float image could not be reproduced
-- that the 4.6e-05 gap was OpenCV's vectorised accumulation order, "a
property of its SIMD structure rather than of the filter", and that nothing
short of reproducing that structure would reproduce the number. The second
half was giving up one step early. **The structure is three associations and
about forty lines**, all of them readable in `filter.simd.hpp`, and none of
them the tap order that had been tried:

* across, above size five: the first tap a plain multiply, the rest
  accumulated in tap order with one **fused** multiply-add each;
* across, size three or five: symmetric pairs innermost first, with the
  innermost term *not* fused;
* down: the centre tap, then **each symmetric pair summed before one fused
  multiply-add** -- which is what makes tap order wrong, and is the whole of
  the 4.6e-05.

`gaussian_blur` on a float image is now **identical to cv2** over 420
configurations of six images, ten sizes and seven sigmas, for every image whose
width is a multiple of the float lane count. The remainder columns differ by
1.19e-07 instead of 4.6e-05, for the same reason as 2.56's: OpenCV's scalar
loop is a fourth association, and chasing it means baking the host's vector
width in.

`normalize` came with it, and its cause was not association. `cv::normalize`
hands `convertTo` a **scale and a shift**, with the scale a reciprocal
multiply, where this interpolated between the two ends -- and `saturate_cast`
rounds **half to even**. In OpenCV's form it is exact for uint8, uint16 and
float32 alike, closing 2.44's third row too. That is now three kernels found
rounding half away from zero where OpenCV rounds half to even.

Two more recordings came down to zero tolerance with it, `hsv_to_rgb` and
`normalize_min_max`, leaving 20 of the 60 C++ recordings with any room at all
and 18 of those a border margin rather than a tolerance.

**Why this matters beyond the two kernels.** SIFT's scale space is float
`GaussianBlur`, and 2.44 was the standing reason a SIFT port could not be held
to cv2. It no longer is.

## SIFT ported, and `ocv_SIFT` is C++

`library/image_processing/sift.{h,cxx}` is a port of OpenCV's
`features/src/sift.dispatch.cpp` and `sift.simd.hpp`, registered as `ocv_SIFT`
for `detect_features` and `extract_descriptors` by `sift_features.{h,cxx}`.
`ocv_sift_surf.py` is **deleted** -- its SURF half had been dead since the SURF
port, since nothing declared it -- and `baseline:registry` passes unchanged,
which is the check that the C++ keys, defaults and descriptions are the ones the
python wrapper registered.

**It agrees with cv2 on every keypoint of twelve configurations.** The same
count each time -- 39, 42, 6, 25, 25, 39, 1360, 1558, 991, 866, 736, 200 --
every keypoint matched, positions within 3.0e-05 px, sizes within 1.9e-06,
angles within 4.6e-05 degrees, responses within 4.7e-05 relative, and
descriptor cosine similarity 0.999998 at worst. SURF's port was accepted at
0.9964 similarity and a matched fraction of 0.98; this needed neither.

**The reason it came out that well is the order the work was done in.** SIFT's
scale space is a stack of float `GaussianBlur` calls, and until that blur was
exact this was not worth attempting -- a 4.6e-05 perturbation of a DoG value
moves any keypoint whose contrast sits near the threshold, and the counts would
have drifted. Fixing 2.44 first made the pyramid exact and everything after it
followed. See 2.61.

Three details of OpenCV's that the port turns on, and one of mine:

* `cv::solve( H, dD, DECOMP_LU )` on the 3x3 Hessian is **not** an LU solve.
  `Matx::solve` has a three-by-three fast path and it is Cramer's rule in float.
* the pyramid's blurs take their **width** from `sigma * 4`, not `sigma * 3`,
  because the images are float and not `CV_8U`.
* the descriptor is normalised, clipped at a fifth of its norm, and normalised
  **again**. One pass is a different descriptor.
* **`cv::SIFT` returns its keypoints sorted by x**, not in the order it finds
  them -- `removeDuplicatedSorted` sorts them in place in OpenCV 5.0, where an
  older one sorted an index and compacted in the original order. The port was
  written from the older behaviour and the C++ test could not see it, because
  it matches keypoints up rather than zipping them. `features:ocv_SIFT` caught
  it (9223 of 10368 descriptor values over tolerance) and so did both FLANN
  match cases, at 6.5 and 3.7 percent of their recorded pairs: a matcher pairs
  row i with keypoint i, so an ordering difference is a different answer. With
  it fixed, the FLANN and homography-guided recordings replay too.
* and the first test run reported a 177 degree angle error that was the
  harness, not the port: SIFT emits one keypoint per dominant orientation, so
  matching records by position alone picks the wrong one of a pair. See 2.61
  for that and for the recorder bug beside it.

`resize` bilinear on a float image is left within one float32 ULP of cv2, which
2.62 records along with the nine associations that did not account for it. It is
the base-image doubling in SIFT's pyramid and four orders below the contrast
threshold, so it is not what decides a keypoint.

**What this leaves.** By `git ls-files '*.py'` outside `packages/`, 21 files
import cv2, of which 6 are golden recorders that keep it on purpose, plus a
committed review probe and a highgui-availability probe. **12 files have live
cv2 calls**, and after this the SIFT cluster is down to what sits *around* SIFT
rather than SIFT itself: `BFMatcher`, `FlannBasedMatcher`, `findHomography`
with its four robust estimators, `estimateAffine2D`, and ORB. Plus grabCut,
SGBM's remaining modes, colmap, highgui and `tools/calibrate.py`.

## `ocv_flann_based` off cv2, and exact instead of approximate

The FLANN matcher is ported, and the index is gone rather than reproduced.
`cv::FlannBasedMatcher` is approximate and seeded from the clock -- 45 or 46
pairs out of 81 on the same input in one process -- and an exhaustive search
over a frame pair's descriptors is a matrix multiply. The replacement
reproduces the recordings **better than FLANN reproduces itself**: 100%, 98.8%
and 100% of the recorded pairs against a 90% threshold that exists for FLANN's
variability, and the same answer every run.

`ocv_feature_types.py` is deleted with it: this matcher was the last thing
importing it, and its keypoint conversions existed for the python SIFT and SURF
that are now C++. `feature_runner.py` now prints the achieved agreement on every
`matches` case, so the looseness is visible rather than implied.

See 2.63, including why the cross-check rule was left weaker than mutual-best
(it is the shipped behaviour) and why the squared distance is computed in
float64 (in float32 the cancellation reorders near-identical descriptors).

**`library/image_processing` has one file left with live cv2 calls**:
`ocv_segmenters.py`, for grabCut. The rest of the tree: the two registration
utilities and the IOU tracker want `BFMatcher`, `findHomography` and ORB;
`ocv_stereo_disparity.py` wants SGBM's remaining modes and StereoBM;
`image_viewer.py` wants highgui, which has no replacement; and colmap and
`tools/calibrate.py` each want one thing.

## The registration cluster off cv2, on four new primitives

`registration_utils.py`, `multimodal_registration.py` and
`colmap/reconstruction.py` no longer import cv2. What they needed was not three
ports but four primitives:

* **`viame.image_processing.features`** -- a pybind module over the SIFT and
  SURF already in C++. The algorithm framework is right for a pipeline and
  wrong for a script, and these are scripts: they kept cv2 for a detector they
  could *call*. Keypoints come back as one (n, 6) array, descriptors are **bit
  identical** to cv2's, and re-describing detected keypoints reproduces them
  exactly -- which is what checks the packed octave survives the round trip.
* **`matching.ratio_match`** -- Lowe's ratio test over the exhaustive search,
  returning the **identical pair set** to `cv2.BFMatcher.knnMatch( k=2 )`.
* **`geometry.estimate_affine_2d`** -- `cv2.estimateAffine2D`, and
  `estimateAffinePartial2D` with `full=False`. Within 5e-06 of cv2, same
  inliers.
* **`geometry.find_homography_lmeds`** -- `cv2.findHomography( ..., LMEDS )`.
  Within 4e-06, same inliers.

**Two of the calls being replaced did not exist.**
`cv2.estimateRigidTransform` was removed in OpenCV 4.x, so the `MOTION_AFFINE`
and `MOTION_EUCLIDEAN` branches of `compute_transform` raised `AttributeError`
rather than computing anything -- two of its three branches were dead. Both work
now. The `usac` homography method already fell back to plain RANSAC on any cv2
without `USAC_MAGSAC`, so mapping it to RANSAC gives what the fallback gave;
MAGSAC++ is not reproduced and is not pretended to be. See 2.64.

**What is left.** By `git ls-files '*.py'` outside `packages/`: **5 files with
live cv2 calls** -- `ocv_segmenters.py` (grabCut), `ocv_stereo_disparity.py`
(SGBM's remaining modes and StereoBM), `homog_iou_tracker.py` (which needs ORB
before it can come off, since its SIFT path is ported but ORB is a documented
option), `image_viewer.py` (highgui, no replacement) and `tools/calibrate.py`.

## All three SGBM aggregations are bit exact

`MODE_SGBM`, `MODE_HH` and `MODE_SGBM_3WAY` are each identical to cv2 over **149
configurations** -- eight images including a colour pair and a seven-row one,
block sizes 1 to 7, disparity counts 16, 32 and 48, a negative minimum, four
uniqueness ratios and the speckle filter. `stereo_sgbm` takes a `mode` in place
of `full_dp`, since those are three algorithms rather than three settings of one.

Three-way needed **four rules** that neither of the others does, and 2.65 has
them in full: the vertical box clamps at each *stripe's* first row; the argmin is
**lane-wise** over blocks of eight disparities, so a tie inside a lane goes to
the later disparity and a tie across lanes to the lower one; the uniqueness test
is a **truncating threshold** whose cast to a short wraps past a minimum of about
29490; and the four stripe buffers are assembled by an index that disagrees with
where the rows were written when the frame is short, which reads rows nothing
wrote. Eight is the lane count because `stereosgbm.cpp` is not a dispatched
file -- it compiles at the wheel's SSE2 baseline and never at AVX2's sixteen --
so unlike 2.56's `HSV2RGB` tail this is portable rather than a property of this
machine.

**How it was found is the part worth keeping.** Reading the source had already
produced two wrong theories. What settled it was modelling the whole algorithm in
python and *validating the model against our own exact C++ before varying
anything*: first that the model reproduces `MODE_HH` exactly, which proves the
cost volume; then that it reproduces our three-way output exactly, including on a
case where both are wrong, which proves the model is faithful to what is being
debugged. Only then vary one rule at a time. The lane count fell out of a
three-value sweep in a minute, where guessing at it from the source had cost two
rebuild-and-measure cycles.

**`ocv_stereo_disparity.py` still stays on cv2, and the reason has changed.**
SGBM is no longer the obstacle: three shipped configs set `use_wls_filter true`,
which is `cv::ximgproc::createDisparityWLSFilter` and `createRightMatcher` -- a
confidence map from left-right consistency plus the edge-aware "fast global
smoother", a separable recursive solve and a separate algorithm again. `StereoBM`
is also still cv2's, though no config selects it.


## The WLS disparity filter, and a smoother cv2 cannot reproduce either

`image_kernels.smooth_globally` and `filter_disparity_wls` are
`cv2.ximgproc.fastGlobalSmootherFilter` and `DisparityWLSFilter`, added because
three shipped stereo configs set `use_wls_filter true` -- the last thing keeping
the disparity computer on cv2 once all three SGBM modes were exact.

With SGBM exact, **both matchers the filter needs come out bit identical**,
including the right-view one: `createRightMatcher` is the same SGBM with
`min_disparity` at `-(min + num) + 1` and uniqueness, `disp12MaxDiff` and
speckles overridden -- and `createDisparityWLSFilter` **mutates the left
matcher** to match, which a port has to do too.

Three rules the filter turns on, all in 2.67. The one worth repeating here:
**the confidence map starts as the left discontinuity map and the left-right
check only overwrites pixels whose partner is in range**, so a pixel whose
partner falls off the edge stays trusted. OpenCV gets that by leaving an `if`
without an `else`; it reads like a bug and it is worth 1634 pixels of a 512 by
512 frame.

**And then the part that cannot be fixed.** `fastGlobalSmootherFilter` is not a
function of its input: its horizontal pass uses a four-row vector block for
groups of four rows and a scalar remainder for the rest, the two associate the
tridiagonal denominator differently, and the grouping comes from
`getNumThreads()`. Measured: cv2 gives a different answer on a 512 by 512 image
at three threads than at one, two, four or eight, by up to 4.8e-04. So the
choice is which of cv2's answers to give; ours takes the scalar association, is
exact wherever OpenCV's split agrees, and is within 1.1e-05 relative elsewhere.

**`ocv_stereo_disparity.py` still stays on cv2, for the third distinct reason it
has had.** cv2's WLS *output* is stable because the ratio washes the smoother's
difference out, and ours matches it exactly on one 512 by 512 fixture at every
setting tried -- but differs on 50 to 128 pixels of 262144 on another, at pixels
where the smoothed confidence has gone to nothing and the two saturate opposite
ways. The caller turns a saturated disparity into either 0 or 2048 pixels, so
that is a visible artifact on one pixel in two thousand of a depth map. The
kernels are committed because they are correct and measured, not because the
caller is ready.

## The disparity computer's SGBM path off cv2, and the WLS decision left open

`ocv_stereo_disparity.py`'s shipped matcher is `image_kernels.stereo_sgbm` now.
Two branches still reach for cv2, each behind an import inside itself so the
default path does not:

* **`algorithm=BM`** -- block matching is a different algorithm rather than a
  setting of this one, no shipped config selects it, and the `bm` golden variant
  holds it to cv2's output exactly.
* **`use_wls_filter`**, which three shipped configs do set.

**The WLS branch is a decision I have deliberately not taken.** The kernels for
it exist and are committed, and 2.67 says why they cannot be made exact:
`fastGlobalSmootherFilter` is not a function of its input, because cv2's own
answer moves with `getNumThreads()`. What that leaves is about **one pixel in six
thousand** where the smoothed confidence has gone to nothing, the two
implementations disagree about the sign of a quantity near zero, and -- measured,
and the opposite way round from what I first assumed -- **we emit a small
disparity where cv2 discards the pixel**. On the seal fixture that is 42 of
262144 pixels at `nd=16` and 96 at `nd=32`, mean 0.0006 px; on the fish fixture
it is zero.

Three things make that worth pausing over rather than absorbing into a
tolerance. The three `wls` golden variants were recorded from the **C++ reference
build of `main`** and verified bit identical -- `tests/golden/verify_wls_against_reference.py`
is that check, kept runnable. The disparity cases compare at
`ARRAY_TOLERANCE = 0.0`. And the product is a depth map that measurement reads
at specific points, so a spurious depth is worse than a missing one. Swapping the
branch over means loosening a zero-tolerance recording of a measurement product,
which is the user's call and not a rounding to be waved through.

Everything else here is settled: the golden passes in full, including every
disparity variant, at the tolerances it already had.

## ORB, and the two kernels it needed first

ORB is ported: `library/image_processing/orb.{h,cxx}`, reachable from python as
`viame.image_processing.features.orb` and `orb_describe`. **Keypoints and
descriptors are bit identical to cv2 5.0.0 over 147 configurations** -- seven
images including a flat field, a ramp, pure noise and a three-plane one, and
twenty-one settings spanning the feature budget, the scale factor from 1.1 to
2.0, one to twelve levels, the edge and FAST thresholds, both score types, and
a non-zero `first_level`.

It needed two new kernels, each worth having on its own:

* **`image_kernels.resize( ..., "bilinear_exact" )`** -- `INTER_LINEAR_EXACT`,
  which is a second bilinear resize rather than a rounding of the first
  (2.68). Exact over 756 configurations.
* **`image_kernels.gaussian_blur_float_taps`** -- `cv::GaussianBlur` as it
  behaves when handed a **submatrix**, which is `sepFilter2D` with the float
  kernel rather than the bit-exact fixed-point path (2.69). ORB blurs regions
  of one packed pyramid buffer, so this is the blur its descriptors are built
  on, and it differs from `gaussian_blur` on about a fifth of an 8-bit frame.

`homog_iou_tracker.py`'s ORB branch is off cv2, which was the last import in
`library/object_trackers`. Two limits are stated rather than approximated:
`wta_k` of 3 or 4 and a `patch_size` other than 31 are refused, because both
draw their sampling pattern from `cv::RNG` and a descriptor from a different
pattern is not comparable with cv2's at all. Nothing on this branch selects
either, and the two-bit descriptors would want a Hamming-2 matcher that
`matching.py` does not offer.

**What this leaves.** Three files with live cv2 calls:

| file | needs | why not yet |
|---|---|---|
| `ocv_stereo_disparity.py` | the WLS branch only | the open decision above. **BM is ported** -- `image_kernels.stereo_bm`, identical to cv2 over 294 configurations (2.70) -- so the `bm` and `min_disparity_16` golden variants now run on our matcher at zero tolerance |
| `ocv_segmenters.py` | grabCut | GMM plus Boykov-Kolmogorov max-flow; no config selects `ocv_grabcut` |
| `tools/calibrate.py` | `findEssentialMat`, `recoverPose`, `stereoCalibrate`, `VideoCapture`, highgui | its SIFT/ORB/`BFMatcher` use can come off now that ORB exists; the pose and calibration solvers cannot |

plus `image_viewer.py`, which is highgui and has no replacement.

**`ocv_ORB` is registered again**, over `orb.h`, in
`library/image_processing/orb_features.{h,cxx}` and in the shape of
`sift_features.{h,cxx}`. It was dropped on purpose in P5-T04 because nothing
selected it, but five pipeline configs name it in the comment above
`feature_detector:type` and carry an inert `block feature_detector:ocv_ORB`,
so a user who followed the comment got a name that would not resolve. Its two
`removed.json` entries are gone with it.

The nine config keys, their defaults and their descriptions are the ones the
OpenCV arrow registered and `registry.json` records, including the two places
they differ from `cv::ORB::create`'s own defaults: `n_levels` is **9** rather
than 8, and `score_type` is the integer of OpenCV's enumeration rather than a
name. `scale_factor` is declared a double so that its default prints as
`1.2`, and narrowed to float before use, because `cv::ORB::create` narrows it
and the pyramid follows from the narrowed value.

Descriptors come back as `descriptor_dynamic< uint8_t >` rather than widened
to float: ORB's descriptor is a bit string, and a matcher configured with
`binary_descriptors` needs the bytes the Hamming distance is defined over.
`wta_k` of 3 or 4, a `patch_size` other than 31 and a `score_type` outside
{0, 1} are refused by `check_configuration`, so a pipeline says so when it is
built rather than on its first frame.

## StereoBM off cv2

`image_kernels.stereo_bm` is `cv::StereoBM::compute`, identical over 294
configurations, and `ocv_stereo_disparity.py`'s `algorithm=BM` branch runs on
it. The `bm` golden variant -- recorded from cv2's output at zero tolerance --
passes unchanged, as do `min_disparity_16` and `wls_bm`.

Two findings came out of it and 2.70 has them. cv2 carries **two** block
matchers that disagree at the ends of the disparity range, and takes the
sixteen-bit one whenever `preFilterCap <= 31 && SADWindowSize <= 21`; a
setting outside that window is refused here rather than approximated. And with
a positive `min_disparity` the matcher writes past the end of every row into
the start of the next, which is visible in the output and is reproduced --
skipping it left six pixels of a small frame wrong. That spill also makes
cv2's own answer thread dependent at stripe boundaries, six pixels of a 480 by
640 frame between one thread and four, so the verification runs cv2 with one
thread and `stereo_bm` reproduces the sequential answer.

That leaves **two files** with live cv2 calls -- `ocv_stereo_disparity.py`'s
WLS branch, which is the decision above, and `ocv_segmenters.py`'s grabCut --
plus `tools/calibrate.py`'s pose and calibration solvers and
`image_viewer.py`'s highgui, neither of which has a replacement here.

## Centralized library tests (2026-09-27)

User-requested layout: all 17 library test directories now live under
`tests/library/<component>/`, including nested Python fixtures and data. The
standalone ReMax operator check mirrors its source path there as well. Root
`tests/CMakeLists.txt` owns registration; production libraries no longer add
test subdirectories. Source imports and pytest paths follow the new layout.

## Optional GFIT CUDA preprocessing (2026-09-27)

Added shared C++/Python CUDA motion preparation and uint8 letterbox resize,
with `.cu` sources beside the CPU kernels. Four explicit GFIT v3 CUDA detector
and tracker pipelines select the motion filter and Netharn CUDA preprocessing;
existing CPU pipelines expand to the same graph as before. RF-DETR/classifier
inference already supports CUDA; ByteTrack association remains on the CPU.

Full-project CUDA targets build; 129 Python tests and three C++ tests pass.
Compute Sanitizer reports zero errors. Hidden devices produce one passing lazy
import test and 129 skips. A deployed GFIT groups classifier gives identical
probabilities with CPU/CUDA preprocessing on four chips. All eight CPU/CUDA
leaf pipelines parse and bake. Tests remain under `tests/library/`.
See `library/image_kernels/GFIT_CUDA.md` for usage and stage measurements;
full tracking throughput and Windows execution have not been tested.

## GFIT automatic backend selection (2026-09-27)

Supersedes the separate CUDA pipeline variants above: existing GFIT v3 pipes
now select `auto` for fused motion preparation and classifier preprocessing.
The optional backend/device is probed before use, with CPU fallback when it
cannot initialize. Explicit `cpu` and `cuda` settings remain available. Removed
all six `_cuda.pipe` files; tests cover selection, fallback and motion reset.

## GrabCut off cv2, and `library/image_processing` clean

`image_kernels.grab_cut` is `cv::grabCut`, identical over 300 configurations
-- five scene kinds, four sizes, three generator states, one to three passes
and both initialisation modes, comparing the masks **and** the fitted mixture
models -- plus the fresh-process default on a 180 by 240 frame, where it is
also slightly faster than cv2. `ocv_segmenters.py` runs on it, and with that
**`library/image_processing` has no cv2 left at all**.

It is one header, `library/image_kernels/grabcut.h`, because it needs three
things cv2 spreads over three files: `cv::RNG`'s multiply-with-carry
generator, `cv::kmeans` with `KMEANS_PP_CENTERS`, and `GCGraph`'s
Boykov-Kolmogorov maximum flow. Finding 2.71 has the detail; two things from
it belong here.

**cv2's grabCut is not a function of its input**, and not by a count. Its
k-means seeding draws from `cv::theRNG()`, a global mutable generator, so
anything else in the process that drew from it first moves the segmentation --
28 percent of one mask, measured. `grab_cut` starts from the state a fresh
process has, which makes the result a function of the input and equal to what
cv2 gives before anything else has touched the generator. The state is an
optional parameter, because `cv2.setRNGSeed` cannot reach that value from
python and a sweep has to be able to move both sides together.

That also fixes something in the refiner. `cv::grabCut` left the generator
advanced on every call, so **each detection's mask depended on how many
detections preceded it in the same process**. Now each one depends on itself.
The four recorded `ocv_grabcut` cases compare masks by digest and pass
unchanged.

`ocv_segmenters.py` also drops the BGR swap it carried for cv2. A permutation
of the colour axes conjugates each mixture's covariance and leaves the
Mahalanobis distance and the determinant alone, and the edge costs are sums of
exactly representable integers -- so RGB gives the same mask, checked over 54
configurations.

**What is left.** Two files, and neither is an algorithm:

| file | needs | why not yet |
|---|---|---|
| `ocv_stereo_disparity.py` | the WLS branch | the open decision above: `fastGlobalSmootherFilter` cannot be made exact, and swapping over means loosening a zero-tolerance recording of a measurement product |
| `image_viewer.py` | highgui | no replacement exists, and one is not in scope |

plus `tools/calibrate.py`, which needs `findEssentialMat`, `recoverPose`,
`stereoCalibrate`, `VideoCapture` and highgui. Its detector and matcher are
ours already; porting the solvers piecemeal would not remove its import,
because the display block needs highgui either way.

## The cv2 removal made enforceable

Two guards, because the invariant the port established is easy to break by
habit and invisible when it is -- the import succeeds on a machine that has
cv2, and the suite is green.

**`baseline:lazy_cv2`** reads the source. No python file under `library/`,
`tools/` or `plugins/` may import cv2 at module scope: not at the top, not in
a `try`, not in an `if` and not in a class body, and not through
`importlib.import_module("cv2")` or `__import__` either. An import inside a
function or method is fine -- that is what the three remaining call sites do.
651 files, and the checker was verified against all six offending forms plus
the legitimate lazy one. `templates/` is skipped, since its files carry
`@template@` placeholders and are not valid python until substituted.

**`startup:imports`** reads the behaviour, and it is now stricter than it was.
It always forbade cv2 in `viame runner --help`; `viame registry-dump` was
allowed it, because that command **constructs** every process in the tree to
read its ports, and `gmm_motion_detector`'s config keys came from
`GMMForegroundObjectDetector.default_params()` -- an OpenCV algorithm at the
time. `stereo_algos` is ours now, so cv2 is forbidden there too: constructing
every process in the tree imports no OpenCV at all.

Measured alongside: importing `viame.image_kernels`,
`image_processing.{ocv_segmenters,features,matching}`,
`measurement.{ocv_stereo_disparity,projection}`, `image_io.image_viewer`,
`video_io.frames`, `object_trackers.homog_iou_tracker` and
`utilities.calibration` -- every module that touches the subject -- leaves
`cv2` absent from `sys.modules`, and so does `load_known_modules()`.

## Where cv2 still is, and why each one stays

Three call sites, each behind an import inside the function that needs it:

| where | what | why it stays |
|---|---|---|
| `ocv_stereo_disparity._apply_wls` and `_cv_matcher` | `ximgproc.createDisparityWLSFilter`, `createRightMatcher`, and a `StereoMatcher` object for them to wrap | the decision above. `_cv_matcher` exists only to give `createRightMatcher` something to derive from; both matchers themselves are ours |
| `image_viewer._display` and the annotation | `namedWindow`, `imshow`, `waitKey`, and `getTextSize`/`copyMakeBorder`/`putText` | highgui is a window toolkit rather than an algorithm and `image_kernels` should not grow one. The text **could** move to `draw_text`, and deliberately has not: it would change the on-screen glyphs from Hershey's to our 5x7 font without removing the dependency the window needs |
| `calibrate.estimate_essential_from_stereo_frames` | `findEssentialMat` only | **`recoverPose` is ported** -- `geometry.recover_pose`, exact. `findEssentialMat` was attempted and measured as not good enough for this caller: finding 2.72 has the numbers, and the short answer is that eight points plus a projection onto the essential manifold has a 58 degree ninetieth-percentile translation error where OpenCV's five-point has 13, at the baseline a stereo rig presents. Closing it means the five-point solver, around a thousand lines, and it would remove no dependency |

**Removing the `opencv-python-headless` declaration is blocked on the vendored
packages**, not on our code. `mmcv` and `mmdetection` are done -- the section
below -- and `imgaug` is what is left of the ones a default build installs.

## The essential matrix: two of three ported, and the third measured

`viame.utilities.geometry` gains `decompose_essential`, `recover_pose` and
`find_essential`. The first two are exact ports of
`cv2.decomposeEssentialMat` and `cv2.recoverPose` -- on noiseless data they
recover the pose to 1.2e-06 of a degree with every correspondence voting.

`find_essential` is **not** a port, and finding 2.72 is the measurement rather
than a claim. It samples eight points and projects onto the essential
manifold, then refines non-linearly over `[t]_x R`; OpenCV samples five and
solves Nister's problem. That makes ours **better where the baseline is a fair
fraction of the depth or the features are well localised** -- 0.03 degrees of
rotation error against OpenCV's 0.19 to 0.37 -- and **worse in the tail where
the baseline is short**: a ninetieth percentile of 58 degrees of
translation-direction error against 13, over forty scenes.

So `tools/calibrate.py` was **not** switched over. It lives in the short
baseline regime, and a calibration is the wrong place to accept a heavier
tail. Its docstring and the finding both say which regime the function is for.

Two things were tried against that tail and are recorded because the second is
the tempting one: the non-linear refinement helps everywhere and is kept;
re-collecting inliers and refitting -- LO-RANSAC -- improved the median again
and introduced 180 degree failures on two scenes of forty, the twisted-pair
ambiguity resolving the wrong way, and is reverted with a comment where
someone would otherwise add it back.


## mmcv and mmdetection off cv2 (2026-09-27)

`import mmdet` now works with no OpenCV installed. That was the whole of the
remaining blocker on the mmdet side, and it took a compatibility module, two
small diffs, and a mechanism for carrying diffs to a vendored package.

**What the packages actually use, measured rather than guessed.** Reading
every call site: `mmcv` reaches cv2 from 8 modules, `mmdetection` from 5,
`imgaug` from 14 and `mmdeploy` from 1. Two files that `grep` flags in
mmdetection -- `solo_head.py` and `solov2_head.py` -- turned out to contain
the words "different from cv2" in a comment and no import at all.

**`viame.utilities.cv2_api`** is the slice of cv2's Python API those packages
use, over `image_kernels`, `imageops`, `geometry` and `video_io.frames`. A
name OpenCV has and nothing here wants is **absent**, so a new call site fails
at the attribute rather than quietly on the result. The flag values are
OpenCV's own integers, because mmcv stores them in configuration dictionaries.
Channel order is handled in the module rather than at the call sites: each
`cvtColor` code carries the swap it needs, and `imread`/`imdecode`/`imencode`/
`imwrite` keep cv2's BGR, because mmcv's own contract with mmdet is BGR
arrays. That is the one boundary where the tree's normalise-to-RGB rule gives
way, and it says so.

**Verified against cv2, 96 calls of it, before a line of either package was
touched.** Every one of `cvtColor` (19 codes), `resize` (4 interpolations),
`flip`, `LUT`, `split`/`merge`, `add`/`subtract`/`multiply`, `addWeighted`,
`copyMakeBorder` (5 border rules), `getRotationMatrix2D`,
`getPerspectiveTransform`, `perspectiveTransform`, `warpAffine`,
`warpPerspective`, `remap`, `filter2D`, `blur`, `GaussianBlur`, `medianBlur`,
`Canny`, `equalizeHist`, `CLAHE`, `dilate`/`erode`/`morphologyEx`,
`normalize`, `connectedComponentsWithStats`, `findContours`, `minAreaRect`,
`boxPoints`, `contourArea`, `arcLength`, `boundingRect`, `imread`, `imwrite`,
`imencode` and `imdecode` agrees with cv2, at the tolerance each one's
underlying kernel is already recorded at.

**Then end to end, which is the test that matters.** 66 calls of mmcv's image
API and 54 of mmdet's, run twice in the same install -- once with the pristine
files and real cv2, once with the patched files and cv2 blocked out of
`sys.modules` -- and diffed:

| | exact | within one count | different |
|---|---|---|---|
| mmcv, 66 calls | 61 | 5 | 0 |
| mmdetection, 54 calls | 53 | 1 | 0 |

`imnormalize_`, every `imresize` interpolation, `imrescale`, `impad` in every
mode, `imcrop`, all four `adjust_*`, `adjust_hue` (which is the `_FULL` HSV
pair, finding 2.73), `clahe`, `imequalize`, `lut_transform`, `imtranslate`,
`imconvert`, `imread`/`imwrite`/`imfrombytes` on PNG and JPEG,
`bitmap_to_polygon` on nine masks, `PolygonMasks.rotate`, `YOLOXHSVRandomAug`
and the `Rotate` augmentation are **bit identical**. The six that are not are
each one count: three `imrotate` calls and one `RandomAffine` differ on one to
three pixels of nine thousand, where cv2 interpolates on a five-bit fixed
point and the kernels use doubles; `imshear` differs on 4 percent of pixels
for the same reason; and a **grayscale** `imread` differs on about half,
because `cv2.imread(..., IMREAD_GRAYSCALE)` converts inside libpng with
`png_set_rgb_to_gray` and disagrees with OpenCV's own
`cvtColor(imread(path), COLOR_BGR2GRAY)` by a count on just as many. What we
give is that second answer, exactly.

**Four bugs in our own kernels came out of doing this**, which is the usual
result of comparing rather than assuming:

* `find_borders` reset Suzuki and Abe's `LNBD` on every background pixel
  instead of at the start of a row; it gave a hole the wrong parent.
* A hole beginning on an already-numbered pixel at the left of its line had no
  parent at all, so cv2 found four holes in an 8 by 8 mask where this found
  one.
* The flattening walked one level of children, so **an island inside a ring's
  hole was traced and then never returned**. A ring with an island gave two
  borders against cv2's three.
* `geometry.rotation_matrix_2d` kept the centre in double where
  `cv2.getRotationMatrix2D` takes a `Point2f`. Every matrix differed, by up to
  8e-05 -- a tenth of a pixel at the corner of a 4K frame.

All four are fixed, with tests, and findings 2.73 and 2.74 have the
measurements. `find_borders` now agrees with cv2 on the borders, their points
and their hole flags on **every one of 2500 random masks** and every built
case; what differs on 1041 of them is the order, which is OpenCV 5's
reflattening and is recorded rather than chased.

**How the change is carried.** `packages/patches/<fork>/` copies whole files
over a fork's source, which is right when a file is replaced and wrong when
three lines of a nine hundred line module change: it puts somebody else's file
in our repository and the copy goes stale in silence. The two packages would
have cost about **ten thousand lines of copied upstream source**. So
`packages/patches/<fork>.patch` is applied with `git apply` after any overlay
-- `cmake/apply_fork_patch.cmake`, idempotent because a fork's source is a
checked-out submodule that the build may see twice, and fatal with the
submodule named when upstream has moved under it. mmcv and mmdetection are
**385 lines of diff**.

**Where the shim is and where the port is.** A file with one or two cv2 calls
is ported to the kernels directly, as the sam2 patch was: `mmdet`'s
`setup_env` calls `set_kernel_thread_count`, its visualisation counts
components with `label_components`, `structures.py` traces with
`find_borders` and rotates with `rotation_matrix_2d`, `transforms.py` warps
and converts with the kernels, and `mmcv.video.optflow` decodes with
`imageops`. The thick consumers -- `mmcv/image/{colorspace,geometric,io,
photometric}.py`, `mmcv/video/io.py` and `mmcv/visualization/image.py` --
import the shim as `cv2`, because rewriting seventeen call sites in
`geometric.py` would be a port of mmcv rather than a removal of OpenCV.

**Two kernels grew what this needed**, and both are useful on their own:
`to_hsv`/`from_hsv` take a `full` flag (`COLOR_RGB2HSV_FULL`, finding 2.73),
and `warp_affine`/`warp_perspective` take an `inverse` flag
(`WARP_INVERSE_MAP`) so that a caller holding a destination-to-source matrix
does not pay for a round trip through two inversions. `image_kernels` also
gains `set_kernel_thread_count`, which is what `cv2.setNumThreads` was for,
and `video_io.frames` gains `FrameReader` and `FrameWriter` --
`cv2.VideoCapture` and `cv2.VideoWriter` over the same PyAV decode a pipeline
uses.

**What was left for the declaration to go** was `imgaug`, and the section
below is that. `mmdeploy` is one file and only under `VIAME_ENABLE_ONNX`.

## Two red tests that had nothing to do with cv2 (2026-09-27)

Both had been failing for the whole of this session's runs and were put down
to load contention. They are not that; they fail in isolation, and each has one
cause.

**Six `viame:logger` cases.** `logger_at` in the test sets
`KWIVER_DEFAULT_LOG_LEVEL` and `level_from_environment` reads
**`VIAME_LOG_LEVEL` first** -- which `setup_viame.sh` exports,
`VIAME_LOG_LEVEL=${VIAME_LOG_LEVEL:-${KWIVER_DEFAULT_LOG_LEVEL:-debug}}`. So
any run through the install's environment had `debug` already set and every
level the helper asked for was ignored. The helper clears the newer name too
now, and the seventeen cases pass.

**`external_plugins.a_library_without_the_entry_point_is_skipped`.** The test
passed and the process then died with `malloc_consolidate(): invalid chunk
size`. `VIAME_TEST_NOT_A_PLUGIN` pointed at **libviame itself**: the test
binary links it, and under `setup_viame.sh` it links the *install* copy while
the test `dlopen`s the *build* copy by path, so the process carried two
distinct loads of the same library, two sets of its globals, and a heap that
corrupted on the way out. The loader never closes a handle, deliberately, so
nothing undid it. The case wants "a real library that is not a plugin", and
there is now a three-line one built for it.

The install baseline is re-recorded for two intended additions:
`viame/utilities/cv2_api.py`, and `share/viame/licenses/LICENSE_OpenCV_resize.txt`,
which `library/image_kernels/CMakeLists.txt` has installed since the exact
resize work and the manifest had never caught up with.


## imgaug off cv2 (2026-09-27)

`import imgaug` now works with no OpenCV installed, and so does every one of
its fourteen runtime modules. With `mmcv` and `mmdetection` already done, that
is the whole of what a default build installs.

**Verified the same way, end to end.** 62 augmenter calls run twice in the
same install -- once with the pristine files and real cv2, once with the
patched files and cv2 blocked out of `sys.modules` -- and diffed:

| | count |
|---|---|
| bit identical | 52 |
| within one count | 5 |
| genuinely different | 5 |

**Every augmenter VIAME's netharn configs instantiate is bit identical**:
`Fliplr`, `Flipud`, `Rot90`, `CropAndPad` (positive and negative), `Crop`,
`Affine` in four forms including nearest-neighbour order, `Grayscale`,
`GammaContrast`, `LinearContrast`, `Multiply`, `Add`, `AddElementwise`,
`MedianBlur`, `GaussianBlur`, `AverageBlur`, `Dropout`, `CoarseDropout`,
`AdditiveGaussianNoise`, `Sharpen`, `Emboss`, `EdgeDetect`,
`DirectedEdgeDetect`, `AddToHueAndSaturation` and a `Sequential` of three.
So are `Canny`, `BilateralBlur`, `CLAHE`, `HistogramEqualization`,
`pillike.Equalize`, `pillike.Autocontrast`, `MotionBlur`, `Posterize`,
`Invert`, `Solarize`, `PerspectiveTransform`, `PiecewiseAffine` and six of
the seven `ChangeColorspace` targets, plus the keypoint and bounding-box paths
through `Affine` and `PerspectiveTransform`.

**The five that differ, each for a reason that is written down:**

* `MeanShiftBlur` and `Cartoon` -- the `maxLevel` pin, finding 2.75. Both call
  sites are patched to ask for level 0, which the kernel reproduces exactly,
  where cv2 defaults to the pyramid it does not. On a photograph the two
  levels differ by 0.6 of a grey level on average and about 50 at worst.
* `KMeansColorQuantization` -- cv2's k-means draws from OpenCV's global RNG
  and `imgaug`'s own comment at the call site says it is not deterministic
  without `setRNGSeed` and gives no way to read the state back. Ours is
  k-means++ seeded from that same call, and on the measured data its
  compactness came out 0.2 percent **lower** than cv2's.
* `ElasticTransformation` -- `convertMaps`. OpenCV packs float maps into a
  `CV_16SC2` fixed point and quantises a source coordinate to 1/32 of a pixel
  before interpolating; `remap` here takes the float maps. 59 percent of
  values differ by one or two counts and none by more than six, and ours is
  the more accurate sampling.
* `WithPolarWarping` -- 19 pixels of 3072 after a forward and inverse polar
  warp, which is a transform that is lossy by construction. The forward map
  itself is exact and the inverse is within a count.

Separately, `WithPolarWarping` on **coordinates** is broken in imgaug 0.4.0
against any modern OpenCV, ours included: it passes a 1-D array to
`cartToPolar` and concatenates the result on axis 1. That is upstream's bug
and is left alone.

**Six things the kernels grew, all measured against cv2 before use:**

| kernel | agreement |
|---|---|
| `to_xyz` / `from_xyz` | exact, 8 bit; 1 ULP in float |
| `to_ycrcb` / `from_ycrcb`, both scalings | exact, 8 bit; 1 ULP in float |
| `to_luv` / `from_luv` | within a count on 82 percent of an 8-bit block, and the round trip is **more** faithful than cv2's own -- mean error 0.73 against 0.97 |
| `bilateral_blur` | exact for three planes; a single plane is within a count on about half its pixels, where OpenCV's one-channel body sums the same floats in a different order |
| `pyramid_down` / `pyramid_up` | exact, including at odd sizes |
| `mean_shift_blur` | exact at `maxLevel = 0`, over a real frame as well as random blocks |

`canny` also grew multi-plane support -- OpenCV takes the **strongest plane at
each pixel**, which is neither the union of three grey edge maps nor the edge
map of the luma -- exact over four shapes, both apertures and both gradient
norms. It used to refuse a colour image, and the comment saying why is now the
comment saying how.

**And in the shim**: `calcHist`, `Laplacian` at apertures 1, 3 and 5,
`cartToPolar` (OpenCV's `fastAtan2` polynomial, so that `warpPolar` and the
keypoint mapping agree with each other), `convertMaps`, `kmeans`, `warpPolar`,
`bilateralFilter`, `pyrDown`, `pyrUp` and `pyrMeanShiftFiltering`. Two
existing pieces were corrected by the exercise: `_out` now treats `dst` as
OpenCV's `OutputArray` does -- a hint, reallocated when the shape changes,
which is what `cvtColor(colour_buffer, RGB2GRAY, dst=buffer)` needs -- and
`resize` takes int32 for nearest neighbour, which is the one interpolation cv2
takes it for and what `CoarseDropout` upscales its mask with.

**imgaug declares no OpenCV dependency to remove.** Its `setup.py` lists
`opencv-python-headless` in an `ALT_INSTALL_REQUIRES` table keyed on a name
that is not in `INSTALL_REQUIRES`, so the substitution never fires and the
wheel's metadata has never asked for it.


## mmdeploy, rf-detr, and a guard against the next submodule bump (2026-09-27)

Two more forks, and the test that found one of them.

**`baseline:fork_cv2`** asks of every vendored package what `baseline:lazy_cv2`
asks of ours, but about the python a build *installs* rather than the python a
submodule holds: a file may import cv2 in the submodule and be answered by
`packages/patches/<fork>.patch` or by a whole replacement under
`packages/patches/<fork>/`, which is what the sam2 overlay has always done. A
file that imports cv2 and is replaced by nothing is the failure. That is the
shape a submodule bump breaks -- upstream adds a cv2 call to a file nothing
patches, the patch still applies, the wheel still builds, and the declaration
can never come out -- and it is silent otherwise.

It failed the moment it was written, on **`rf-detr`**, which was not in any of
the surveys because nobody had looked past the four mm packages. Two files,
`datasets/synthetic.py` and `datasets/yolo.py`, one `imwrite` and one `imread`,
both of which the shim already had exactly. 37 lines of diff.

**`mmdeploy`** is the last of the four: one file,
`codebase/mmocr/deploy/text_detection_model.py`, wanting `minAreaRect` and
`boxPoints`. 20 lines of diff. It cannot be imported in this install at all --
it is an mmocr adapter and mmocr is not installed -- so the two functions were
checked through the shim directly rather than through the module.

**Where that leaves the count.** Across the six forks this checkout has
populated, 2203 runtime python files, **none imports cv2 without a patch
replacing it**. Eleven more forks are not checked out here and are skipped with
their names printed; a full checkout checks them too.

**One thing to know about this install.** `VIAME_INSTALL_PYTHON_DEPS` is OFF in
this build tree, so its site-packages came from an older build, and the
installed sam2 still has the two cv2 imports its overlay replaces -- the
overlay itself is clean, verified file by file. A build with the option on
produces the patched files. The `mmdetection` fork was rebuilt through the new
patch step end to end to prove that path works.


## No compatibility surface: the packages call VIAME by name (2026-09-28)

The first cut of this work put a module at `viame/utilities/cv2_api.py` -- the
API shape the vendored packages expected, over VIAME's own kernels. It held no
OpenCV and no VIAME module imported it, but it put a foreign API inside
`viame/utilities/`, which is the opposite of the point. **It is deleted.** The
algorithms live under VIAME names and each patched call site calls them
directly, which is what the sam2 patch has always done.

**What moved into the tree to make that possible**, each measured against the
recordings before anything used it:

| function | home |
|---|---|
| `laplacian`, at apertures 1, 3 and 5 | `image_kernels` |
| `warp_polar`, forward and inverse | `image_kernels` |
| `histogram`, one bin per level | `image_kernels` |
| `component_stats`, beside `label_components` | `image_kernels` |
| `convert_colour( image, from, to )` | `imageops` |
| `flip`, `apply_lut`, `euclidean_distance` | `imageops` |
| `cartesian_to_polar`, `polar_to_cartesian`, `box_corners` | `geometry` |
| `kmeans` | `utilities.clustering` (new) |

**`convert_colour` is the one worth naming.** It takes the two space *names* --
`convert_colour( image, "bgr", "hsv" )` -- and that is how three of the patched
files were already asking the question: `mmcv.imconvert` has a
`(src, dst)` signature, `mmcv.colorspace` built its codes by *formatting the
two names into a string*, and `imgaug`'s `CSPACE_*` are strings. A pair of
names also cannot be ambiguous the way a single integer is, where one number
has to mean both directions of a channel swap. It replaced two tables of
thirty-odd codes with two calls.

**The same thing happened to the flag tables.** `mmcv.image.geometric` kept
`cv2_interp_codes` and `cv2_border_modes` to turn `"bilinear"` and
`"reflect_101"` into integers -- and those strings are exactly what
`image_kernels.resize` and the warps take, so both tables are **gone** and the
string travels from the caller to the kernel untouched. Where a package's own
public signature exposes an integer -- `imgaug`'s `Affine(order=..., mode=...)`
defaults, its `available_*` assertion lists -- the integers are defined in that
package, which is whose interface they are, and translated to names at the call.

**Verified identical to the version with the shim**, on the same probes:

| | calls | exact | within one | different |
|---|---|---|---|---|
| mmcv | 66 | 61 | 5 | 0 |
| mmdetection | 54 | 53 | 1 | 0 |
| imgaug | 62 | 52 | 5 | 5 |

The five imgaug differences are the five already recorded: the mean-shift
level, the seeded k-means, the full-precision remap, and the polar round trip.

**Six findings from a review of the previous three commits, all addressed:**

1. **Reversing four planes turned RGBA into ABGR** -- alpha where red belongs.
   `imageops.swap_channels` reversed every plane; the C++ kernel had always
   reversed only the colour triple, and the array version now does too. It was
   worth an alpha channel on every four-channel image that went through it.
2. **The vendored `viame.rfdetr` copy came from the unpatched submodule.**
   `viame_vendor_fork` runs at configure time and understood only a whole-file
   overlay, so a unified diff never reached it and the wheel shipped code the
   fork's own build did not have. `vendor_python_fork.py` takes `--diff` now,
   applies it to a scratch copy of the fork -- so the submodule is still never
   touched -- and skips it when it is already in. Checked from a clean
   submodule: the vendored copy comes out patched and the submodule comes out
   clean.
3. **The blurs and the resize took three pixel types where their callers pass
   five.** int16 and float64 were being *quietly widened to float32* by numpy's
   own "safe" cast rule and handed back as float32, which a caller asserting on
   its dtype would fail on. `box_blur`, `median_blur`, `gaussian_blur` and
   `resize` now bind both, **registered first and only for their own dtype** so
   a uint8 image is not widened into one of them; int16 is exact against the
   recordings for all three blurs, and `box_blur` grew a separate `height` so a
   rectangular window is exact too. int32 stays refused for everything but
   nearest neighbour, which is what it was always supported for.
4. **The dependency guard could pass on a patch that left the import in.**
   `baseline:fork_cv2` exempted a file whenever *any* hunk touched it. It now
   asks whether the patch **removes** the import and adds none back, and says
   "survives the patch" when it does not -- checked against a patch built to do
   exactly that.
5. **Backward video seeking restarted the decode**, which makes reverse
   traversal quadratic. `FrameReader` builds a table of every frame's
   presentation timestamp on the first backward seek -- one decode pass, no
   scaling -- and then seeks to the keyframe at or before the target and
   decodes forward, matching on the timestamp. Exact: forward, reverse and
   random access all recover the full decode's frames on every frame of the
   golden clip.
6. **The window functions always raised.** They are the display backend now:
   `mmcv.visualization.imshow` and `imgaug.imshow` both go to
   `image_io.display.show`, which is a real Tk window in a subprocess.

## The requirements name no imaging library, and what that turned up (2026-09-28)

Commits `c2fb51a91` to `3f4b20863`, and the working tree after them.

**The declarations are gone.** `opencv-contrib-python-headless` is out of
`base.in` and `opencv-python-headless` out of the wheel's `Requires-Dist`,
with the two `--unsafe-package=opencv-*` exclusions the lock generation
carried. `kwimage` is `kwimage[headless]`: its warp, resize and mask paths
are cv2-backed with no fallback and it declares that only in the extra, so
the dependency is named by the package that has it. All sixteen locks were
regenerated and the only content change in each is the OpenCV rows.

**What nothing named resolves to, measured**: both `opencv-python`, which
`ultralytics` requires, and `opencv-python-headless`, which `albucore`,
`albumentations` and `kwimage` do. Same version, same `cv2/` directory, last
one wins. The full build needs `libGL.so.1` and the runtime image installed
no `libgl1`; it does now.

**`tests/golden` is `tests/reference`**, on the user's reframing that a
recording of what VIAME used to produce and a live call into the library it
replaced are the same kind of test. `opencv/` holds its 124 recorded cases,
the two live comparisons and the four recorders; `eigen/` is a recording
read by `test_math.cxx`; the other seven groups sit beside them. `ctest -L
REFERENCE` takes them all and `golden:*` keep their names.

**Seven defects, none of which a test was failing on:**

| Defect | How long | Why nothing saw it |
|---|---|---|
| Segment disparity refinement threw for five shipped configs | since P2 moved the file | `#ifndef VIAME_ENABLE_OPENCV` lost its compile definition in the move; `pipe-check` does not configure a process |
| `compute_curved_measurements` was not in the registry | since the merge that brought it | A package that declares is not scanned; `baseline:pipes` had recorded the failure as the baseline |
| Four SURF unit tests and the `ocv_SURF` golden cases never ran | since they were written | Gated on whether the installed cv2 had SURF, which no wheel does, although VIAME provides it itself |
| A binding added after the fold was invisible | since the fold | The per-module extensions from before it were still installed and an extension wins over a `.py` |
| `VIAME_ENABLE_VXL` and `VIAME_ENABLE_TENSORRT` did nothing | since P3 and P1 | Documented, never declared; the second was named in runtime error messages |
| The removals list loaded as empty | on the day the directory moved | A relative path, and a missing file was treated as an empty table |
| The baseline README's instructions erase the contract | since it was written | Nobody had followed them: a fresh `registry.json` drops the 157 names `removed.json` explains |

**Five guards added**, each of which fails on the defect it is for:
`baseline:fork_cv2_guard`, `baseline:documented_flags`,
`baseline:declared_processes`, the removals loader raising on a missing
file, and the configure-time removal of pre-fold extensions.

**`VIAME_ENABLE_OPENCV` is `VIAME_ENABLE_IMAGE_PROCESSING`.** The old
spelling is honoured for one release, with a warning, so that a preset
carrying `=OFF` does not silently get the features back.

**Three things I got wrong and corrected**, recorded because each is a way
to get it wrong again:

* I moved 29 kernel tests into the OpenCV directory because their text
  mentioned cv2. They never call it. A test that cites its reference is not
  a test that needs it.
* I regenerated `registry.json` from the README's instructions and lost 229
  names before checking. It is `main`'s surface, not this build's.
* I called nine build-server options dead because nothing declared them.
  One is read and works; two name a build mode the user wants back; and
  "removed in P1" had been a deferral, not a decision.

**Not done, and in `lite-completion.md` section 4**: the dependency install
has not been run from the new locks; thirteen of nineteen forks are not
checked out here and so not checked; `kwimage` is pinned below its own fix.

## Merging main's December work (2026-12-18)

Twenty-six commits from `main`, three of them the wheel fixes made on
`main-lite` first and carried there. The rest bring ALIKED + LightGlue as an
optional registration matcher, structure-from-motion placement and a lens
distortion term for registration, cross-view score fusion, terrain height
and sighting ids for the suppressor, TreeLink as the default tracker trainer,
the Vertex AI `output_format`, score thresholds for ONNX and MIT-YOLO, and
the RF-DETR motion video configs moved from `default-fish` back to core.

**Ported rather than taken whole**: `main`'s new code reaches for cv2 in
five places. `registration_learned` now decodes with PIL (JPEG `draft`
for the reduced read, as `registration_refine._read_gray` does) and warps
with `image_kernels.warp_affine`; `sfm_surface` fits its plane homography
with `geometry.fit_homography` (all points, as cv2's method 0, without its
final Levenberg-Marquardt polish) and smooths with
`image_kernels.median_blur`. `VIAME_ENABLE_PYTORCH-LIGHTGLUE` gets
`lightglue.in` and locks for 3.10 and 3.12, compiled with `opencv-python`
excluded. `main`'s `register_algorithms.cxx` aliases exist so `main`
accepts this branch's names, and are not brought here.

**Baselines moved**, each for a change `main` made on purpose:

* `pipes.json`: `train_tracker_default.conf` trains `tree_link`,
  `bytetrack`, `botsort` (was `bytetrack`, `botsort`, `homog_iou`), from
  `b5e29470f`; `train_detector_rf_detr_l_1728_mot_all.conf` is new to core.
* `install.txt`: `measurement/registration_learned.py` and
  `measurement/colmap/sfm_surface.py`, and the two motion configs.

**Not covered by a test**: neither the learned matcher nor SfM placement
has one here, on `main` or on this branch. The ported calls were checked in
isolation (the reduced JPEG and the PNG reads give the same tensor shape;
`fit_homography` recovers a known homography to 1e-14), not end to end.

The suite otherwise has thirteen failures, none in a file the merge
touched: `run.py` no longer takes `--init` (summarize, debayer), a missing
`utility_track_selections_default_mask.pipe`, empty descriptor databases
cascading through the index and query examples, and the VLM pipelines run
with no class name.

## The wheel runs what it registers (2026-12-19)

`pip install viame` registered every process the pipelines name, and a run
then failed on whatever framework the process imported. Three changes close
most of that gap.

**The research forks are vendored.** DEIMv2, DINOv3, LitDet, MIT-YOLO,
SAM3, SLEAP-NN, FoundationStereo and imgaug have no wheel on any index, or
carry a VIAME patch a published one lacks, and PyPI refuses a git-URL
dependency. `viame_vendor_fork` copies each into `viame.<name>` as it does
`rfdetr` and `sam2`: 4.4 MB of the compressed wheel. `vendor_python_fork.py`
learned the import forms these use (`import x as y`, `import x.a.b`, Hydra's
`pkg://x`), several top-level names per fork (`--also`, for
FoundationStereo's `core` and `depth_anything`, which go under
`viame.foundation_stereo`), and a directory outside the package
(`--extra-dir`, for DEIMv2's `configs`). Its string rule now needs an
identifier after the dot: the first run rewrote SAM3's `"sam3.1"` version
string to `"viame.sam3.1"`. `baseline:vendor_fork` tests the rules. VIAME's
wrappers import the vendored copies on every build, desktop included, with
one exception: netharn still imports `imgaug` by that name, because kwimage
recognises augmenters by type against its own `import imgaug`, and handed a
`viame.imgaug` one it called it as a function
(`train_netharn_cfrnn_from_viame_csv` caught it). Where no imgaug is
installed, `viame.object_detectors.netharn` points the name at the vendored
copy for every importer. `module_aliases.aliased()` maps a checkpoint's old module paths
(`yolo.*`, FoundationStereo's `core.*`) while it unpickles.

**Extras.** `cmake/wheel/extras.txt`, one section per family, gives
`viame[sam3]`, `viame[sleap]`, ... and a generated `viame[all]`;
`build_wheel.py --extras-from` writes them as `Provides-Extra`.

**torch 2.16 removed TorchScript.** `torch.jit.script` is gone, and SAM2's
transforms call it in their constructor, so the published 0.23.7 cannot run
SAM2 under the torch it resolves today; netharn's Mish and SAM3's box ops
use it as a decorator at import. Each now scripts where the function exists
and runs eager where it does not (the sam2 and sam3 overlays, `sam3.patch`,
`netharn/layers/mish.py`). `sam3.patch` also stops finding its tokenizer
vocabulary through `pkg_resources` by distribution name, which named the
wrong package once vendored.

**Two `kwiver.vital` imports** came in with merges from `main`, inside
functions (`object_detectors/base.py`'s track helpers,
`segmentation_utils`'s keypoint algorithm), and failed only in the wheel,
which has no `kwiver` package: SAM3 detection died at its track refinement.
`baseline:no_kwiver_imports` now fails on any.

**Baselines moved**: `install.txt` and `install_sleap.txt` gain the
vendored trees, 352 and 172 files. Two tests followed the rename:
`test_multipolygon_keypoints` stubs `viame.types` rather than
`kwiver.vital.types`, and `test_sleap_keypoints` puts the installed package
behind its source-tree `viame`, where the vendored `sleap_nn` is -- its
CPU train, export, inference and fine-tune now run on that copy.

**Run from a cp312 wheel built from this tree, `viame[all]`, torch 2.16**:
`detector_sam3_fish` (32 detections on two frames), community-fish YOLO12x,
the sea-lion DEIM ONNX detector, a netharn GFIT classifier, and
`tracker_sam3_fish` (no tracks from two unrelated stills; not compared with
a desktop run). Built without weights, since none are on this machine: a
DEIMv2 `s` model from its packaged config, the LitDet task from its Hydra
configs, DINOv3 ViT-S/16, FoundationStereo, SLEAP-NN's model and trainer,
imgaug augmenters.

**Still outside the wheel**: MMDetection (`mmcv` publishes source only and
compiles CUDA ops against the torch it runs with), Detectron2, and the
`learn` pipelines that need both. Each would need a wheel of its own per
torch and CUDA version. LightGlue stays an option off: it is not a
submodule, and registration falls back to SIFT without it.

## Main merged: MaxN scoring, terrain height, GFIT groups v3 (2026-12-28)

`main` at `3fcc77342` is merged: 29 commits since `7926357ec`, of which the
SVM, DESCRIPTORS and camera-order ones were already here as ports and
merged to nothing. `fletch` stays deleted, so `main`'s bump of it has
no counterpart. What git could not place:

* `evaluate_models.cxx` reads the frame rate from a CSV's metadata line, so
  `viame_evaluation` names `viame_utilities` in its link line.
* `test_maxn_and_label_transfer.py` is `tests/library/object_trackers`',
  registered as `unit:object_trackers:maxn_and_label_transfer`.
* `tree_link_trainer.py` gained an import of `viame.core` inside a function,
  which nothing at import time would have caught.

**Baselines moved**, each for a change `main` made on purpose:

* `pipes.json`: the two GFIT groups v3 pipes are a new detector and
  tracker under the old names; the pipes and templates new in this merge.
* `install.txt`: `train_detector_rf_detr_l_1728_mot_all.conf` moved to the
  default-fish add-on; `train_aug_motion_flow_diff.pipe` and its two
  templates are new.
