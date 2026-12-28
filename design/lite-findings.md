# What the work has taught, and what is still open

`STATUS.md` records what each task did. This records what the doing of it
taught that the plan did not know, and what is still unresolved. A finding
here is one that changes how a *later* phase should be done; anything that
only mattered to the task it came from stays in that task's ledger note.

Written after phases 3 and 4 and the first half of phase 5.

## 1. Findings

### 1.1 One copy of a library per process, or it will not exit

Phase 5's P5-T02 said to copy `vital` into `library/` and leave kwiver
building its own for its arrows and its pipeline engine -- "temporary
duplication for one task". Both copies then load: kwiver's through sprokit,
the copy through VIAME's own libraries. The code is identical and so are the
namespace and the include guards, so it compiles, links, and produces correct
output. What it does not do is exit. Every `kwiver runner` process aborted in
`__run_exit_handlers` with a double free, eight times out of eight; taking the
copied library out of the install stopped it, three times out of three.

Identical code is not identical state. Each shared object carries its own
copy of every file-scope static, and tearing down two sets of them corrupts
the exit-handler chain. The symptom is at exit, after the work is done, which
makes it easy to mistake for a harmless nuisance -- the pipeline output was
correct in every case.

**For later phases:** an import replaces the original, it does not sit beside
it. P5-T03 and P5-T04 move sprokit and the arrows the same way vital moved:
delete kwiver's copy in the same change that builds VIAME's.

### 1.2 CMake allows a cycle only between static libraries

`core_types` and `algorithm_framework` name each other: the types need
configuration, logging and errors, and the algorithm interfaces are written in
terms of the types. Two shared libraries that link each other are rejected
outright by CMake, whatever the linker would make of it.

Kwiver cut the same code into eight libraries to keep the graph acyclic
(`logger` and `exceptions` at the bottom, then `util`, then `config`, then
`types`, then `algo`/`vpm`/`applets`/`io` on top). That split is preserved for
now because the imported code is built through kwiver's own CMakeLists.
Whether it is worth keeping is phase 8's question. `library/`'s own
CMakeLists, unused at present, folds both directories into one library and
aliases `viame_core_types` to it.

**For later phases:** the layout document's DAG describes directories, not
shared objects. Do not assume one library per directory.

### 1.3 The registry contract stops being enforced when an implementation
moves to python

`registry-dump` cannot introspect a python implementation's configuration:
the pybind trampoline returns the non-copyable `config_block` by copy, so the
dump records an `error` instead of the keys. `compare_registry.py` skips
config comparison for any entry with an `error`, in either direction. So the
moment a C++ implementation becomes a python one, its keys and defaults stop
being checked and nothing says so.

This bit in phase 4, where `video_input/ffmpeg` and `video_output/ffmpeg`
became python. The contract for those names is held instead by
`tests/library/video_io/test_pyav_video_input.py`, which reads the recorded
keys and defaults straight out of `tests/baseline/registry.json` and asserts
them against the live algorithm.

**For later phases:** every phase that moves a registered C++ implementation
to python needs the same test. Phase 7 moves several (`stabilize_image`,
`estimate_homography`, SIFT, `detect_calibration_targets`), and phase 6 moves
the stereo calibration processes.

### 1.4 What a closure over `#include` lines cannot see

`design/scripts/kwiver_reachable.py` computes which kwiver files VIAME
reaches. Five kinds of edge are invisible to it, and each one was found by a
build failure rather than by reading:

* **Registration by type.** Processes are registered as
  `reg.register_process< frame_list_process >()`, with the name coming off the
  class, so matching registered names against file contents finds nothing.
  Before the script also matched `<name>_process`, the list contained no
  processes at all -- which is most of what VIAME runs.
* **Interfaces only python implements.** `segment_via_points` and
  `perform_text_query` have no C++ implementation and no C++ includes;
  VIAME's python registers against them by name, and the binding has to
  exist. The script carries a list of these, regenerated from
  `from kwiver.vital.algo import ...` across the python sources.
* **Definitions in a differently-named source.** `get_logger` is declared in
  `logger/logger.h` and defined in `logger/kwiver_logger_manager.cxx`, which
  nothing includes. The script carries a short list of these, each one put
  there by a link error.
* **Generated headers.** `vital_config.h` and the export headers do not exist
  in the source tree, so they resolve to nothing and are simply absent from
  the closure.
* **Vendored libraries.** cereal is taken whole rather than file by file. A
  closure would have taken the reached subset and left the rest, and the
  arrows that use a different archive format would not build.

**For later phases:** the same script drives P5-T03 and P5-T04 for sprokit and
the arrows. Expect the same classes of miss, and expect the build to be what
finds them.

### 1.5 Generated code has two paths, and they are not the same path

The `kwiver.vital.algo` bindings are generated by castxml from the interface
headers. The generator uses one setting for both the directory it reads the
headers from and the prefix it writes into the `#include` lines of what it
generates. Those were the same string while both lived in kwiver; they are not
any more, and conflating them produced generated sources that included
themselves from a directory that does not exist.

**For later phases:** phase 8 rewrites these bindings by hand. Until then, any
move of an interface header has to touch both halves.

### 1.6 `-I` beats `-isystem`, and imported targets are `-isystem`

The tree this transitional build takes fletch from also holds an older
kwiver's installed headers. Once vital moved, those became stale, and they
won: CMake marks an imported target's interface includes as SYSTEM, GCC
searches every `-I` before any `-isystem`, and the dependency prefix arrived
as a plain `-I`. The compiler read `<vital/types/image.h>` from a tree nobody
was building.

The fix was to drop the prefix from the include path and have the two plugins
that genuinely needed a header from it name it themselves.

**For later phases:** phase 1 replaces this arrangement with a single build
and system dependencies, at which point the problem goes away. Until then, a
header that resolves to `~/Dev/viame/build/install/include` is a bug.

### 1.7 Aliases in python are subclasses

A C++ alias is a second `add_factory` call for the same class. Python
implementations are discovered by walking `Pluggable.__subclasses__`, so a
name is a class: `ffmpeg`, `vidl_ffmpeg` and `pyav` are three trivial
subclasses of one reader. This is not written down anywhere in the build
system document, and it is the shape every later python replacement will
need.

### 1.8 A usage scan has to read the tests as well as the pipelines

Phase 3's scan asked which names the 293 installed `.pipe` and `.conf` files
select, and that was enough there. It is not enough in general: VIAME's own
tests build pipelines in their source, and two of the eighty-four names
P5-T04 was about to drop -- the `frame_list_input` process and the
`example_detector` image_object_detector -- are used only from
`tests/plugins/pytorch/test_processes.py`. Dropping them turned four pytorch
tests red with "no such process in the registry".

**For later phases:** scan `tests/` alongside `configs/` and `examples/`.
Neither `registry.json` nor `pipes.json` covers a pipeline a test writes at
run time.

### 1.9 Installing does not delete

`cmake --install` leaves behind the plugin `.so` of anything that stops being
built. Those get loaded, fail on an undefined symbol from the library that
also stopped being built, and the failure looks like a build error rather than
stale state. This has now happened three times: the vxl and ffmpeg plugins in
phases 3 and 4, and klv, cuda and geocalc in phase 5.

**For later phases:** after turning an arrow off, delete its plugin and its
library from the install before running anything.

### 1.10 Defects found in the code being replaced

Recorded here because each is a real defect in VIAME or kwiver as shipped, not
an artefact of the port:

* The C++ FFmpeg writer **loses the last frame of every video it writes**. It
  muxed packets with no duration, so the mp4 muxer gave the final sample
  duration zero; the track then ends before its last sample and every decoder
  trims it. `filter_to_video.pipe` over six frames writes five.
* `video_output_process` built its `video_settings` only under `WITH_FFMPEG`
  and passed a null pointer otherwise, so the writer would have had no
  geometry or frame rate at all once FFmpeg went.
* Both video readers took the timestamp origin from the first frame they
  happened to see, so seeking before reading made the frame seeked to time
  zero and every later time wrong.
* `vxl_threshold` in percentile mode on a multi-plane image returns an
  uninitialised buffer; `vxl_color_commonality` in grid mode leaves part of
  its output unwritten. Both recorded in `tests/golden/README.md`.
* `viame::enhance_images` was defined twice, in `plugins/vxl` and
  `plugins/opencv`, with identical mangled symbols; the loader bound one for
  both factories, load-order dependent.
* Building a `vital::image` from an interleaved numpy array costs 14 ms for a
  1080p frame against 0.5 ms for the same data in vital's own planar layout,
  because `image::copy_from` falls off its memcpy path. Every python
  implementation that returns an image pays it.
* Kwiver registers `close_loops_appearance_indexed` twice, once as
  `appearance_indexed` and once as **`multi_method`**; `close_loops_multi_method`
  exists in the tree and is never registered at all. So
  `common_image_stabilizer.pipe`, which asks for `loop_closer:type =
  multi_method` and then configures `method_1` and `method_2` under it, has
  been getting the appearance-indexed closer, and those two blocks have never
  done anything. The port keeps the registration exactly as it was --
  behaviour first -- and `close_loops_multi_method` was dropped with the rest
  of the unregistered code.
* `draw_detected_object_set`'s colour configuration means the opposite of
  what it says. `default_color` is documented "(RGB)" and defaults to
  `"0 0 255"`, and `custom_class_color`'s example is `person/3/255 0 0` with
  "Color is in RGB" beside it -- but the triple went into a `cv::Scalar` over
  a **BGR** image, so the default drew a red box and the example would have
  drawn blue. P7-T04 reproduces the behaviour rather than the documentation,
  because every existing pipeline and screenshot depends on it; which of the
  two to correct is a decision for someone who knows who is relying on which.
* `ocv_random_hue_shift` **throws about half the time** on a single channel
  image, and returns it untouched the other half. It draws
  `rand() / (RAND_MAX + 1.0)` against `trigger_percent` and returns early when
  the draw misses; when it hits, it converts BGR to HSV, which needs three
  channels. Nothing about the input decides it. Measured at 15 failures in 30
  calls on `gray16` and 14 in 30 on `gray8`. Two shipped pipelines select it,
  both on colour, so it has never fired in practice -- but a pipeline is one
  `split_image_channels` away from it. `tests/golden/opencv` records the
  refusal without asserting it, since nothing can assert a coin flip.
  **Fixed on both branches**: a greyscale image comes back untouched.
* **The C++ `ocv_SIFT` and `ocv_SURF` wrappers ignored their configuration
  entirely.** All five keys of each, silently. The cause is one line,
  repeated in all four wrappers (detector and extractor, SIFT and SURF):

  ```cpp
  detector.constCast< cv::FeatureDetector >() = create( ... );
  ```

  `cv::Ptr::constCast` returns a **new `Ptr` by value**, so the assignment
  replaces a temporary and the freshly configured detector is destroyed on
  the next line. The wrapper reran it before every call, and every call used
  the detector built at construction from the defaults. The recording proves
  it: every non-default variant of `features` came out byte-identical to
  `defaults` -- 81 SIFT features whether `n_features` says 0 or 20, 64-wide
  SURF descriptors with `extended` set. Two shipped pipelines,
  `common_image_stabilizer.pipe` and `utility_register_frames_3-cam.pipe`,
  ask for `hessian_threshold = 5000` and `upright = true` and have been
  getting 100 and false -- which on a 4K frame is tens of thousands of
  features where the author wanted hundreds. The python port applies the
  configuration; `tests/golden/feature_cases.py` records the four cases that
  diverge from the recording, and why. Honouring the 5000 broke
  `tracker_fish_via_registration_only`: underwater frames gave too few
  features to align, so nothing linked. `common_image_stabilizer.pipe` now
  asks for 100 and false, what `main` really runs with, and so do the
  `utility_register_frames*` and `common_sea_lion_stabilizer_*` pipes, which
  asked for 400. No shipped config sets a SIFT key.
  `main`'s wrappers apply their settings too since kwiver 22e45d1aa, and its
  pipes ask for the same values, so the files are identical again. Fixed on
  `main` at the same time, already right here: `black_pad`, the shared CSV id
  counter, the alpha warp, the AdaBoost ranking and the PyTorch track pairing.
* `filter_features_nonmax` crashed on any image with more features than its
  target. `const double& w = bbox.sizes()[ 0 ]` is safe with Eigen, which
  returns a value, and dangles with `aligned_box`, whose `sizes()` is a
  temporary. Below the target the filter returns early, so small test images
  never reached it; full-size survey frames did, in every
  `utility_register_frames*` pipe. Lite only.
* `common_image_stabilizer.pipe` configures SURF with `n_octave_layers`,
  which is not a registered key: the wrappers registered `n_octaves_layers`,
  with the extra s. Latent while the config was being ignored; now that it is
  not, the key still does nothing, and the misspelling is in the pipeline
  rather than in the code. The registered name is kept, since
  `registry.json` records it.
* **`cv::FlannBasedMatcher` is not deterministic.** It builds randomised
  KD-trees and OpenCV seeds them from the clock, so `ocv_flann_based` gives a
  different answer on every call -- 45 or 46 matches out of the same 81
  descriptors, twice in one process. Nothing downstream of it can be recorded
  exactly either, which is why `tests/golden/opencv`'s `matches` and `tracks`
  cases are contracts on agreement rather than on bytes, and why the two
  estimators are recorded on synthetic correspondences instead of on matched
  features: one match in or out moved the estimated homography by 29% and the
  fundamental matrix by 52%.
* `register_using_homographies.pipe` **has never configured**, and neither
  has anything else that includes `common_image_stabilizer.pipe`. It asks for
  `homography_estimator:type = core`, and `estimate_homography` has only ever
  had `ocv` and `vxl` -- the P0 baseline registry, taken before any of this
  work, has no `core`. `pipe-config` prints the key, and the runner reports
  it unresolvable and refuses the process. Not caused by the port and not
  fixed by it: which implementation the author meant is a question for
  someone who knows what the pipeline was for. `baseline:pipes` passes
  because it records which config keys resolve to a name, not whether the
  name exists.
* `ocv_SURF` needs a cv2 built with the **non-free** modules
  (`cv2.xfeatures2d.SURF_create`). The build VIAME ships has them; the
  `opencv-python-headless` wheel that `lite-removals.md` section 2.7 leaves
  in the lock files does not. The python port registers the name either way,
  so it never silently disappears from the registry, and says what is missing
  when asked to run. Open question 2.9.
* Building a `vital::descriptor` in python costs about 0.7 ms per 128 float
  values, because there is no bulk assignment: `new_descriptor` then one
  `__setitem__` per element. A frame with five thousand features spends three
  seconds there. The same shape of problem as the interleaved image copy
  above, and the same remedy when it matters -- a buffer protocol on
  `descriptor`, which phase 8 is the place for.
* `ocv_detect_calibration_targets` compares `target_type` against
  **`checkerboard`**, and an unrecognised value turns both detectors off and
  returns nothing rather than complaining. `chessboard` -- the word the
  OpenCV function it wraps is named after, and the one a user would write --
  is such a value. `tests/golden/measurement` records both, side by side, so
  the difference is visible.
* The same detector's dot path ignores `target_width` and `target_height`:
  `detect_dots` takes area and circularity limits and no grid size at all,
  so a board configured 9 by 7 returns the same 35 dots a board configured 7
  by 5 does. The checkerboard path does use them, and returns nothing at the
  wrong size, so the two halves of one algorithm disagree about whether the
  configured grid is a requirement.
* **The shipped stereo calibration cannot calibrate a board with an odd
  number of corners**, which includes its own default. `optimize_stereo_cameras`
  checks

  ```cpp
  auto features_half_size = trks.size() / 2;
  auto landmarks_half_size = lms.size() / 2;
  if( features_half_size % 2 || landmarks_half_size % 2 ) { ... return; }
  ```

  and one track per corner per camera means `trks.size()` is twice the
  corner count, so this asks the **corner count** to be even. The default
  target is 7 by 5, which is thirty-five, and the optimiser logs
  "Inconsistant features or landmarks number" and returns without
  calibrating -- no error, no output files, and the pipeline exits zero. The
  check it meant to make is `trks.size() % 2`, that the tracks divide evenly
  between the two cameras. `tests/golden/measurement`'s fixture uses an 8 by
  5 board so the rest of the chain can be recorded at all. **Fixed on both
  branches**; `test_optimize_stereo_cameras.py` calibrates a 7 by 5 board.
* **`-s global:key=value` does not reach `$CONFIG{global:key}`.** The
  override is appended as a second `config global` block after the
  substitutions have been resolved against the first, so
  `measurement_calibrate_cameras_default.pipe` run with
  `-s global:square_size=30` silently calibrates with the shipped 80 and
  returns a baseline scaled by 80/30. `pipe-config` shows both blocks, the
  first still holding the original value. The key is marked `DIVE_PARAM` in
  the pipeline, so anything that sets it this way is affected. The golden
  sets the four per-detector keys instead.
* OpenCV's chessboard auto-detection will match a **sub-grid**: with
  `auto_detect_grid` on, an 8 by 5 board was detected as 6 by 5 on one
  camera's first view and correctly on the other, and the calibration then
  refused a pair whose corner counts disagreed. Not a defect so much as the
  nature of the function -- a smaller grid inside a chessboard is also a
  chessboard -- but it means `auto_detect_grid` is not safe to leave on for
  a stereo pair, since the two cameras latch independently.
* The calibrators fit **progressively**: full model first, then fixing the
  aspect ratio, then the principal point, then each distortion coefficient
  in turn, keeping every constraint that does not worsen the error past a
  threshold. On clean data every constraint holds, so the principal point
  ends up pinned at the image centre whatever it really was -- a rig
  decentred by five pixels came back with its focal length 2% out, the
  offset traded against it. Worth knowing before reading a calibration's
  numbers, and worth reproducing rather than improving: a port that fits the
  full model will disagree with every calibration file VIAME has written.
* `detect_calibration_targets` converts to grey with **red and blue
  swapped**. It asks the bridge for an `RGB_COLOR` mat -- the only caller in
  the tree that does; every other one asks for `BGR_COLOR` -- and then hands
  it to `to_grayscale`, which takes `COLOR_BGR2GRAY`. So the two swaps do
  not cancel and the luminance weights land the wrong way round. It makes no
  difference to a grey target and moves a corner by a fraction of a pixel on
  a coloured one; the port reproduces it, because changing it would change
  every calibration the tree has produced.
* `kmedians` seeds itself with `cv::kmeans`, which draws from
  `cv::theRNG()` -- a **thread-local** generator whose state depends on what
  else has used OpenCV on that thread and not on anything the algorithm was
  given. Each implementation is reproducible within itself and they disagree
  with each other: from the same twelve calibration frames the C++ selected
  {0, 1, 4, 6, 8, 11} and the python port {0, 1, 4, 6, 9, 11}. Seeding the
  generator by hand across thirty values gives exactly those two selections
  and no others, which is what says the difference is the seed rather than
  the port. So a calibration made with `frame_count_threshold` set is not
  reproducible across implementations, and `tests/golden/measurement` holds
  that case to a relative tolerance and to ground truth instead of to its
  bytes. Worth knowing before treating a calibration file as a record of
  what its inputs were.
* A minimum-area rectangle over a symmetric shape is achieved at **several
  orientations**, and which one comes back is a tie-break rather than a
  result. `cv::rotatingCalipers` keeps the **last** edge achieving the
  minimum (`area <= minarea`), and `image_kernels::min_area_rect` kept the first
  until P7-T04b. On the golden's elliptical mask both give 462 exactly and
  they differ by 90 degrees, which moved `add_keypoints_from_mask`'s head
  and tail six pixels -- and those keypoints are what the stereo measurement
  triangulates, so six pixels is a different fish length. One character, and
  only a recording of a *symmetric* shape would ever have found it: P7-T03's
  own test compared the area alone, noting that "the orientation is
  ambiguous".

* **`ocv_color_correction`'s `water_type` does nothing.** The filter has a
  `set_water_type_presets()` that would set the three attenuation
  coefficients from `oceanic`, `coastal` or `turbid`, and **nothing calls
  it** -- not the constructor, not `set_configuration`, not the filter. The
  coefficients always come from `red_attenuation`, `green_attenuation` and
  `blue_attenuation`. `examples/image_enhancement/README.rst` documents all
  three presets with their numbers, and its own worked example asks for
  `coastal`.

  The recording settles it: `underwater_coastal` and `underwater_turbid`
  are byte-identical to the default, while a manual attenuation moves the
  image by 12 counts. Reproduced rather than fixed, because a user who has
  been getting oceanic coefficients while asking for turbid ones has tuned
  around it.
* `ocv_color_correction`'s fusion path sets `c_gamma = 0.7` around its
  shadow-recovery pass and restores it after -- and `apply_gamma_correction`
  overwrites `gamma` from the histogram whenever `gamma_auto` is set, so
  with `gamma_auto` on that 0.7 is ignored and the pass uses the automatic
  gamma of an image that has already been gamma corrected once. Eight counts
  of difference from doing what the code appears to say, and only the
  combined case in the recording shows it: gamma and fusion each agree on
  their own.

* **`warp_image_ocv`'s alpha blend is wrong on every channel but the
  first.** It computes

  ```cpp
  cv::Mat blended = warped_float.mul( weights ) +
                    dest_float.mul( 1.0 - weights );
  ```

  and `1.0 - weights`, with a `double` on the left of a `Mat`, is
  `cv::Scalar( 1, 0, 0, 0 ) - weights`. Subtracting a Scalar from a three
  channel Mat is per channel, so the expression is `[ 1 - w, -w, -w ]`: only
  the first channel blends, and the other two compute
  `warped * w - dest * w`. On a colour image that is visible garbage rather
  than a rounding difference -- 80 counts of mean error against a correct
  blend, measured.

  Latent: the only caller of `warp_image` in the tree,
  `plugins/core/warp_image_process`, never passes an alpha mask. So it takes
  the same answer as `vxl_threshold`'s percentile mode did in phase 3 -- the
  replacement is correct rather than bug compatible, and the recording stays
  as evidence of what the old one did. `tests/golden/warp_cases.py` declares
  the two affected cases as divergences with the reason.

* **`cv::cvtColor`'s HSV and HLS disagree about where to wrap a negative
  hue.** A hue comes out slightly negative whenever the maximum channel is
  red and green is just below blue; the conversion then has to bring it into
  range and halve it to fit a byte. `RGB2HSV` halves first and wraps after,
  so -0.98 degrees becomes 0; `RGB2HLS` wraps first and halves after, so the
  same pixel becomes 180 -- outside the range the hue is documented to have.
  One pixel of the 6144 in `rgb8.png` lands there, which is enough to make a
  golden fail and not enough to make anyone suspect it. `image_kernels` does
  each one the way its own conversion does.

* **`ocv_debayer` swaps red and blue.** OpenCV's Bayer constants name the
  pattern the other way round from everyone else -- the constant that
  correctly decodes a blue-at-(0, 0) mosaic is `COLOR_BayerRG2*`, not
  `BayerBG2*` -- and `debayer_filter` passes its config letter straight
  through to the constant of the same name. So `pattern: BG` on a BG mosaic
  decodes as though red were at (0, 0), and every debayered image VIAME has
  produced has its red and blue channels exchanged.

  Measured rather than argued: the recorded output of `ocv_debayer` on a
  mosaic sampled from `rgb8.png` is 255 counts from that source image and
  within 138 of it once its channels are reversed, 138 being the demosaic's
  own interpolation error on a synthetic high-frequency fixture. P7-T04b's
  port reverses the letters on the way in so it reproduces this exactly; the
  decision of whether to correct it belongs to whoever knows how many models
  were trained on images that came out of it. Two shipped pipelines debayer,
  and `filter_debayer.pipe` is one of the seven recorded end to end.
* `filter_stereo_feature_tracks`'s extent matrix has sixteen columns and
  uses four. `get_world_point_corner_values` takes the bounds of the world
  points from the **first point of each frame** rather than from all of
  them, so on a board whose corner order is fixed -- which is every board a
  chessboard detector produces -- all four "corners" collapse to that one
  point and only the first extent pair is ever written. The clustering
  therefore groups frames by where one corner landed, not by the board's
  pose. It is not obviously wrong, since that corner's position does vary
  with pose, but it is not what the code reads as doing.

* `ocv_calibrate_single_camera` **never sees the image, and guesses its
  size**. The process is fed an object track set of corners and nothing
  else, so `estimate_image_size_from_tracks` takes the furthest corner,
  adds half a box, adds 100 and rounds down to the next hundred. On the
  golden's 640 by 480 views that returns **700 by 400** -- too wide by 60
  and too short by 80 -- and that pair is what goes into `calibration.json`
  and `intrinsics.yml` as `image_width` and `image_height`. Anything that
  builds a rectification map from the file builds it at the wrong size, and
  a height that is short by 80 cannot even cover the image. The fit itself
  survives, because `cv::calibrateCamera` only uses the size for its initial
  principal point guess and the recorded run still recovers 319.25, 239.51
  against a true 319.5, 239.5; it is the written file that is wrong. The
  stereo pipeline does not have this problem -- it reads the frames itself.
  Recorded as `mono_calibration` in `tests/golden/measurement`, so the port
  reproduces it and a decision to fix it is visible as a change to that
  recording.

* A right-camera track file has to be **named after the left image**.
  `common_stereo_input_with_tracks.pipe` connects `downsampler.output_2` --
  camera one's file name -- to both `track_reader1` and `track_reader2`, and
  `read_object_track` returns only the rows whose image identifier matches
  what it was handed. So a second-camera CSV that names the second camera's
  frames reads as empty, silently, and every track becomes left-only. Found
  building the measurement golden, which had to write its right track file
  under the left frame's name to get `input_pairs_only` to see anything.
* `input_pairs_only` **does nothing on its own**. `measure_objects_process`
  deliberately refuses to pair left and right by track id -- two independent
  trackers can reuse one -- so with no `detection_pairing_method` configured
  every track is left-only, and the process short-circuits the matching
  entirely when `input_pairs_only` is the only method. The shipped template
  leaves `detection_pairing_method` empty, so `matching_methods` of
  `input_pairs_only` measures nothing at all rather than using the pairs it
  was given. The golden's case sets `keypoint_projection` to get past it.
* `pair_stereo_tracks_pytorch` **cannot have been run**.
  `_get_track_descriptor_at_frame` writes `det = state.detection` where the
  binding makes `detection` a method, so `det` is a bound method, the
  `is not None` test passes and `det.descriptor` raises `AttributeError` on
  the first state it looks at. Every path through the process reaches it. No
  pipeline in the tree selects it, which is presumably why nobody noticed;
  one add-on selects the C++ `ocv_pair_stereo_tracks` instead. Fixed in
  passing while porting the single camera calibration, which hit the same
  binding.

* `compute_disparity` **saturates its own disparity map**. The shipped
  measurement config turns the WLS filter on, and `ocv_stereo_disparity`'s
  `raw` output format writes the filtered disparity back as sixteenths in an
  **int16**. The filter fills the regions the matcher left invalid, and those
  fill values overflow: the map's maximum is 32767, which is 2047 pixels of
  disparity on a rig whose real disparity is 45. The consumer,
  `find_corresponding_point_external_disparity`, rejects only values at or
  below zero, so it takes them, and the right keypoints land four hundred
  pixels off the left edge of the image. On the golden scene the method
  measures three of five targets at a tenth of their true length while every
  other method lands within two per cent. It reproduces on the reference
  build of `main` -- the python port of `ocv_stereo_disparity` is bit
  identical to the C++ on all three WLS configurations, checked -- so this is
  upstream rather than a phase 7 regression. It is latent in the shipped
  pipelines, whose `matching_methods` does not list `compute_disparity`.
  Recorded as a `measurement` case so that the port reproduces it and a fix
  shows up as a change to the recording.

* `find_corresponding_point_epipolar_strip_ncc`'s uniqueness test **zeroes
  the wrong thing**. It suppresses the neighbourhood of the best peak by
  writing `-1` into a copy and taking the maximum of what is left, which is
  right; but `cv::minMaxLoc` over the copy still sees the suppressed region,
  and `-1` is a legitimate correlation value, so on a correlation surface
  whose second peak is below -1 -- which cannot happen -- the test would
  pass. Harmless as written, and the port keeps it: it skips the suppressed
  rectangle outright instead, which is what the code reads as doing and
  gives the same answer on every surface NCC can produce.

* `ocv_pair_stereo_detections` reports every 3D position **sixteen times
  too close**. It hands the disparity map straight to
  `cv::reprojectImageTo3D`, which documents that a 16-bit signed disparity
  "is assumed to have no fractional bits"; SGBM's has four. On the golden
  scene, whose plane sits at a known 2200 mm, every `stereo3d_z` comes out
  at about 137. The `pair_stereo` cases record the ratio rather than the
  value, so the day someone divides by sixteen the recording says so loudly
  instead of drifting.
* `write_detected_object_set_viame_csv` numbered its detections from a
  **function-local `static std::atomic< unsigned >`**, so every writer in
  the process shared one counter. A stereo pipeline has two, in their own
  threads, and their ids interleaved by whatever order the scheduler
  happened to deliver frames in: three runs of the same pipeline over the
  same data gave `1 5 7 8 9` once and `1 4 7 8 9` twice, and neither file's
  ids were contiguous. Fixed here -- the counter is a member -- because a
  recording of it is a recording of the thread scheduler. A single-writer
  pipeline is unchanged, since one writer counting from zero is what it
  already got.
* `ocv_stereo_disparity`'s **`calibration_file` path could not run at all**
  after P7-T06 moved it to python. `load_stereo_calibration` hands every
  matrix back flat, because the binding takes and returns
  `std::vector< double >` to stay clear of pybind11's Eigen caster, and the
  python implementation passed the nine element vector straight to
  `cv2.stereoRectify`, which fails inside `cvConvertScale` with an assertion
  nowhere near the cause. Introduced by the port and found by this case,
  which is the first to configure a rectifying disparity. The eight recorded
  `disparity` cases all run unrectified, which is why they did not.
* `viame score --output-plots` wrote **eight pictures and the data for six of
  them**. The renderer drew the track purity and continuity histograms
  straight from the in-memory struct, and `export_plot_data` never wrote
  either one to disk, so the directory it left behind could not reproduce its
  own contents. Invisible for as long as one implementation did both jobs;
  the moment the drawing moved to a separate program reading that directory,
  two of the eight pictures had nothing to draw from.
* The same directory **lost the average precision** it was scored with. The
  PR curve CSV carries points and nothing else, so `viame plot eval` recovered
  AP by recomputing it from the sampled curve with **eleven-point
  interpolation**, where the evaluator interpolates at every point. Those are
  different definitions and give different numbers -- 0.9455 against 0.95 on
  the per-class curve of the new recording -- so a plot of a score disagreed
  with the score printed beside it. The curve's `average_precision`, `max_f1`
  and `best_threshold` are now a comment line above the header, and the
  reader falls back to recomputation only for a file that predates it.
* **`ocv_windowed` had been running somebody else's chipping since the
  merge, and it segfaulted.** Upstream added `plugins/core/windowed_utils` --
  an OpenCV-free windowed detector, refiner and trainer under the new name
  `windowed` -- and its `prepare_image_regions` matches the one P7-T04b left
  in `plugins/opencv/windowed_utils` signature for signature, in the same
  namespace. One mangled name, two definitions, two libraries: the loader
  binds one and hands it to every caller in both. `viame::enhance_images`
  again, and nothing warns at any stage.
  The implementation it silently switched to writes out of bounds when
  `black_pad` is set. Its padding loop pairs the row index with the **column**
  stride, the column index with the **plane** stride and the plane index with
  the **row** stride -- all three rotated by one. On a 40 by 25 three-plane
  chip the column stride it uses is 1000, so the third column of the first
  row is already past a 3000 byte allocation. The `black_pad` golden case
  recorded at P7-T04b went from passing to a segfault with no source change
  on either side of it; the merge reconciliation had no way to see it,
  because nothing in either file changed.
  Both are fixed here, and the collision is fixed by deletion: there is one
  `prepare_image_regions` now, core's, and it reproduces all seven
  `ocv_windowed` recordings exactly. `tests/baseline/check_symbols.py` is the
  standing guard -- no two VIAME libraries may define the same symbol -- so
  the next one is found on purpose rather than by a crash.
* **`darknet`, recorded before P7-T08 touches it, and five defects out of
  it.** All five are in shipped code and none needed the port to find them;
  the recording found them.
  * **A `chip_step` at or above the image's own height throws an OpenCV
    assertion.** The chipping loop runs while `li < cols - net_width +
    chip_step`, which with a large step lets the start walk past the image,
    and the region of interest is then negative. On the 1000 by 800 fixture
    every step from 800 up fails, out of `cv::Mat`'s ROI constructor with
    `0 <= roi.width` -- no message about the configuration that caused it.
  * **An image smaller than the network detects nothing, silently.** The same
    bound is negative when `cols` is under `net_width`, so the loop body never
    runs, no region is produced and the set comes back empty. A 96 by 64 frame
    gives six detections with resizing disabled and **zero** in `chip` mode.
    Every VIAME pipeline that wraps this detector configures chipping.
  * **`nms_threshold` does nothing.** It is declared with a default and a
    description, copied out of the config into `m_nms_threshold`, and never
    read again. 0.10 and 0.90 give byte-identical output.
  * **`gs_to_rgb` does nothing either**, though for a better reason: darknet's
    own `mat_to_image` converts a one-channel matrix with `GRAY2BGR` whatever
    VIAME did first, so the flag only decides who does the conversion. True
    and false give byte-identical output.
  * **`adaptive` latches on the first frame.** `detect` is a const method that
    writes its choice back into the private state, so the first image's pixel
    count decides the mode for every image after it. The same 900 by 750 frame
    under the same configuration gives **31** detections on a fresh detector
    and **135** after one larger frame has gone through it. Pinned by
    `adaptive_latch`, which the golden runner records the way it records
    everything -- one algorithm, then the inputs in order -- so the recording
    carries the latch rather than describing it.
* **`image_kernels::resize` had OpenCV's sample grid but not its arithmetic**,
  and for an 8-bit image those are different answers. OpenCV resizes bytes in
  fixed point -- eleven-bit coefficients, and a vertical pass whose 8-bit
  specialisation shifts twice rather than casting once -- where `image_kernels`
  interpolated in double and rounded. On natural imagery about **an eighth of
  the pixels** come out one count apart, which is why the recording carried a
  tolerance of one rather than zero.
  A count is noise to most callers and is not noise to a caller feeding a
  neural network: the same frame resized the two ways gives `darknet` **37
  detections one way and 35 the other**, with confidences moving in the
  second decimal. So the fixed point is reproduced exactly now, and the
  recorded tolerance for `resize_bilinear_*` is zero.
  Two details decide it and neither is guessable. The vertical pass is
  `((b0 * (S0 >> 4)) >> 16) + ((b1 * (S1 >> 4)) >> 16) + 2) >> 2`, not the
  generic fixed-point cast the template names -- there is a specialisation
  for `uchar` that overrides it. And OpenCV's two axes **clamp differently**:
  the horizontal setup pins a sample that falls outside the image to the edge
  and zeroes its fraction, the vertical setup leaves the coefficients alone
  and clamps only the row index when it reads. Clamping both the same way is
  wrong by a count along the first and last row, and only along those, which
  is how it was found.
  `plugins/core/windowed_utils` takes the same path now, so the shipped
  windowed detector chips the way OpenCV chipped. Its `ocv_windowed`
  recording could not have caught this: it runs `example_detector`, which
  returns a fixed box per image, so the recording is of the chip geometry and
  never of a chip's pixels.
* **`cv::resize` given a scale is not `cv::resize` given the size that scale
  works out to**, and the difference is visible rather than arithmetic.
  OpenCV sizes the output with `saturate_cast< int >( source * scale )` and
  then goes on sampling on the grid the **requested** scale defines, not the
  grid the rounded size implies. Fitting a 1000 by 800 image to 704 by 704
  scales by 0.704 and gives 704 by 563; sampling that at 800/563 rather than
  at 1/0.704 moves pixels by up to **twenty-eight counts**.
  `plugins/core/windowed_utils` rounded first and resized to the size, so the
  shipped `windowed` detector and every `maintain_ar` fit in the tree had
  been on the wrong grid. Found by the darknet recording: seventeen of its
  twenty-four cases reproduced the moment the port compiled, and the seven
  that did not were `maintain_ar` and the three options that reach it.
  `image_kernels::resize_by_scale` is the one that takes a scale now, and all
  twenty-four reproduce exactly -- every box and every confidence, through a
  neural network.
* **The IQR AdaBoost ranking has two values, so it does not rank.**
  `iqr_session_adaboost::predict_distance` asks `cv::ml::Boost::predict` for
  `cv::ml::StatModel::RAW_OUTPUT`, meaning to get the weighted sum over the
  weak classifiers. That flag on its own does not do that on a boosted
  model -- it returns the **class label**. Getting the sum needs
  `DTrees::PREDICT_SUM` alongside it, which nothing passes.
  So every descriptor scores 0 or 1, `predict_score` -- a sigmoid of that --
  returns 0.5 or 0.731059 and nothing else, and `ordered_results()`, whose
  entire job is to score the working index and sort it, produces an order
  that within each half is whatever the hash map happened to give. The
  recording made before the port is those two numbers repeated down every
  column, for all four boosting types.
  Found by recording rather than by porting, and it changes what the port
  is: sklearn's `decision_function` returns a real margin, so replacing
  `cv::ml::Boost` fixes this rather than merely substituting an algorithm.
  **Confirmed by the port**: on overlapping classes the scikit-learn session
  gives 117 distinct scores over 40 probes where the recording had two.
* A fixture can be **too easy to test a ranking**. The first IQR scenario put
  the two clusters 1.5 standard deviations apart on six of sixteen
  dimensions, which is linearly separable: every weak learner then agrees on
  every sample and the ensemble margin saturates at its extreme for all of
  them. A saturated margin and a class label look identical -- two values --
  so that fixture could not have told the defect above from correct
  behaviour, and did not. Half a standard deviation is what made the
  difference visible.
* `Py_Finalize` with numpy and scikit-learn loaded **segfaults on the way
  out**. The embedded interpreter in the IQR test passes every assertion and
  then dies in teardown, which ctest reports as the test failing. Leaking an
  interpreter that the process is about to exit out from under costs nothing
  and is what the test does.
* **The CPU and GPU builds register the same things**, which P0-T04 assumed
  they would not. Nothing in VIAME registers conditionally on CUDA -- not one
  `#if` in any `register_algorithms.cxx` or `register_processes.cxx`, and the
  only CUDA macros in the tree are compile definitions inside
  `plugins/darknet` and the vendored `remax` extension, neither of which
  gates a factory. The two pipelines the build swaps between configurations
  differ by one config **value**, `gpu_list` 0 against None. Dumping the
  registry with `CUDA_VISIBLE_DEVICES=` empty gives 642 registrations either
  way, nothing lost and nothing gained.
  So the union baseline and the `--config` switch P0-T06 specifies would be
  machinery for a distinction that does not exist. What replaces them is
  cheaper and catches the real risk: `baseline:registry:no_gpu` and
  `baseline:pipes:no_gpu` run the same comparison with the GPU hidden, which
  is what would fail the day a registration goes behind a CUDA guard or a
  python implementation probes the device while importing -- and that second
  one no build flag controls.
* **A second build configuration cannot be built at all right now**, which is
  its own finding. `VIAME_INSTALL_PREFIX` is forced equal to the install
  directory, and `plugins/svm` resolves libsvm out of it with
  `NO_DEFAULT_PATH`, as do the TinyXML and Darknet lookups; a second build
  into its own prefix fails at configure until that prefix has been populated
  by the superbuild. Removing that coupling is what P1's single build is for.
* **Correction to the `viame_iqr` rationale.** The commit that added it said
  the session was kept out of `viame_core` so that the library everything
  links stays free of libpython. `viame_core` already links libpython and has
  for a long time: `plugins/core/CMakeLists.txt` adds `${PYTHON_LIBRARIES}`
  for DINOv3 feature matching through the Python C API. The separate library
  is still the right shape -- it isolates the scikit-learn dependency, and
  `viame_processes_core` is a MODULE which CMake refuses to let a test link
  -- but the stated reason was wrong, and a later reader would have drawn the
  wrong conclusion from it.
* **An optional dependency inside a widely linked library reaches further
  than it looks.** Moving darknet's detector into `viame_object_detectors`
  compiled and installed cleanly, and then a gtest that touches none of it
  failed to start: `libdarknet.so` drags OpenCV behind it, and
  `viame_object_detectors` is what `plugins/core` links for the chipping, so
  libdarknet and `libopencv_highgui` landed on the load path of everything
  linking `viame_core`. The detector is `viame_object_detectors_darknet` now,
  its own library behind its own plugin, and `viame_core` needs neither.
* **Directory-scoped build settings do not travel with the files they
  govern**, and both failures a move causes look like something else.
  `python/CMakeLists.txt` sets two things for everything under it:
  `kwiver_python_package` to "kwiver", because it otherwise defaults to the
  project name; and `-Wl,--no-undefined` stripped from the link flags,
  because an extension module leaves the interpreter's symbols to be resolved
  at import. Moving the `vital.types` bindings to `library/core_types` in
  P8-T01 left both behind. The first put 62 modules in
  `site-packages/viame/vital/types` where nothing imports them -- a silent
  wrong answer, not an error -- and the second failed the link with undefined
  `pybind11::cast_error::set_error`, which says nothing about libpython. The
  fix for the second is to link `${PYTHON_LIBRARIES}` rather than strip the
  flag again, which is what `library/file_io` already did for `_opencv_yaml`
  and does not weaken the check for the C++ beside it.
* **A shared-library CPython cannot find its own `libpython`.** Building it
  with `--enable-shared` into a prefix outside the system paths produces an
  interpreter that records no RPATH and dies at startup with "cannot open
  shared object file", even though the library is in the very `lib` directory
  beside it. Found by running the thing rather than by reading the recipe.
  This is what fletch's CPython avoids by building the whole of CPython a
  **second** time, statically -- a full extra compile to solve what
  `LDFLAGS=-Wl,-rpath,<prefix>/lib` solves.
* **Where the two seconds of plugin loading actually go**, measured before
  starting P8-T03 because the plan's reasoning about it is a decade old.
  Loading every plugin costs **3.8 s**. Almost none of it is what the task
  text supposes.
  * The C++ side -- seventeen `dlopen`s and their registrations -- is about a
    second, and `viame help` already costs **0.03 s** because applet dispatch
    is lazy.
  * **2.0 s is python, and not the registration design.** kwiver's
    `loaders.py::_findPluginModules` walks the plugin packages and imports
    **every module it finds**, plugin or not: 134 of them. Four cost 1.9 s
    between them and all four pull in torch.
  * The worst, at 1.22 s, is `viame.onnx.epipolar_dino_matcher` -- a genuine
    algorithm whose `_DinoFeatures` derives from `nn.Module`, so torch is
    needed to define the class, not merely to run it. **No amount of tidying
    imports fixes that**: only registering by name and importing on first
    `create()` does, which is exactly the manifest P8-T03 describes.
  * `viame.onnx.export_stereo_mapping` was 1.5 s of the same and is **not a
    plugin at all** -- a command line tool that exports ONNX models and
    registers nothing, whose every use of torch is inside a function. It was
    imported on every plugin load in the whole of VIAME because it happens to
    live in a scanned package. Its import is deferred now.
  * `SPROKIT_PYTHON_MODULES` names two packages that do not exist,
    `kwiver.sprokit.processes.pytorch` and `kwiver.arrows.python`. Harmless,
    and a sign the list is maintained by hand and not checked.
  So the order the task text puts its three parts in is the reverse of their
  value. Lazy python registration is the whole of the runtime win; folding
  the `viame_<name>` libraries into one is structural tidiness worth about a
  second between them; and the startup regression the plan was written
  against -- fifteen seconds -- is long gone.
* **A third of the scanned modules could not register anything.** Following
  the measurement above: `_load_python_module` contributes a module to the
  registry only by calling `__sprokit_register__` or
  `__vital_algorithm_register__` on it, and logs "does not have registrar
  method" otherwise. So importing a module that defines neither is pure cost,
  and **52 of the 151** scanned did exactly that -- including
  `epipolar_dino_matcher`, the most expensive module in the tree, which
  registers nothing and cost 1.22 s because it defines an `nn.Module`
  subclass. Reading the source for `def __sprokit_register__` before
  importing is exact rather than a heuristic, and skips them.
  **The wall clock does not move**, and that is the finding rather than a
  disappointment: `viame.pytorch.mit_yolo_detector` is a genuine plugin, it
  imports torch at module scope to define its classes, and under the current
  design it must be imported for its name to be known. Registration has to
  become lazy before any of this shows up as time. What the filter does show
  is the shape of the remaining problem -- with the pytorch package out of
  the list, loading is **0.79 s** and torch is never touched.
* **A package directory on `sys.path` shadows the standard library.** Running
  python with `site-packages/viame` as the working directory makes
  `viame/types.py` the `types` module, and the interpreter dies inside
  `enum` before reaching any VIAME code. The same shape as the stale
  `configs/inspect.py` that broke matplotlib for `viame plot`: a plausible
  module name in a directory that ends up on the path. Nothing to fix in the
  tree -- `viame.utilities.types` is legitimate -- but worth knowing when a
  VIAME script fails in the standard library for no reason.
* **Finding 1.9 again, and it distorts a dependency count.** The install had
  `libviame_cppdb.so` and `libviame_darknet.so` in it long after both were
  deleted from the tree, because installing does not delete. Reading the
  install's link graph to answer "what does VIAME still depend on" gave
  CppDB as a live dependency of a plugin that no longer exists. The real set,
  after clearing them, is six libraries and CppDB is not one.

### 1.11 The two-build arrangement fixes which way a dependency can point

Kwiver is configured and built before VIAME, against the same install prefix,
so a kwiver target can link a kwiver target and VIAME can link either -- but
nothing left in kwiver can link a VIAME library, and it cannot even see the
export header of one, because that header is generated in the other build
tree. This is not a rule anyone wrote down; it is what falls out of P5-T02's
transitional two-build arrangement.

It decides the order of the P5-T04 moves. `sprokit/processes/examples/process_template`
had to move to `library/examples` in the same commit that deleted `arrows/ocv`,
not because the template belongs there yet but because its only remaining
dependency, the OpenCV bridge, had become a VIAME library. Anything still in
kwiver that names a moved header has to move with it or lose the dependency.

**For later phases:** when a move leaves something behind in kwiver, check
what that something links before assuming it can stay.

### 1.12 `library/opencv_bridge` is a transitional library the layout has no row for

`arrows/ocv`'s `image_container`, `mat_image_memory`, `descriptor_set`,
`feature_set`, `match_set` and `bounding_box` are the `cv::Mat` side of the
core types. Sixty-four files include one of them. `lite-library-layout.md`'s
target tree has no home for them, because in the finished tree there are none
-- P7-T04's "remove `arrows/ocv/image_container.h` uses" is exactly the task
of deleting them.

They could not stay in kwiver (P5-T05 removes the submodule), and they could
not go in `image_kernels`, which is the code that replaces OpenCV and so must not
link it. So they are their own directory, `library/opencv_bridge`, whose
CMakeLists says in its first paragraph that phase 7 deletes it. The layout
document has a row for it now, marked transitional.

**For later phases:** P7 should end with `git rm -r library/opencv_bridge`,
not with the directory quietly emptying out.

### 1.13 The bindings cannot sit beside the code they bind yet

`lite-library-layout.md` mapped `python/kwiver/vital/types` onto
`library/core_types` "alongside the C++", which is what the user asked for
and what VIAME's own python implementations already do. It does not work
here. 48 of the 67 files under `python/kwiver/vital/types` have the same
name as the vital source they bind -- `image.cxx` binds `image.cxx` -- and
`import kwiver.vital.types` needs an `__init__.py` at every level of a tree
three deep, which one flat directory cannot provide.

So P5-T05 moved the package to VIAME's `python/kwiver`, which is where the
layout document's own target tree puts it ("`python/`: `viame` package root,
`kwiver` shim (P11)"). The two rows disagreed; the `python/` row is the one
that is achievable now, and the mapping row now says "until P11, then
alongside the C++" with the reason. When P8 replaces the generated
`vital.algo` bindings and P11 drops the `kwiver` package name, the
collisions go with them.

### 1.14 What a build system move only shows you once

P5-T05 dissolved `packages/kwiver`'s CMake into VIAME's tree. Several things
were true before it and invisible until then:

* **`viame_lite_rebase` was hiding forty-eight files.** P5-T02's macro
  rebased kwiver's file lists onto the imported tree and dropped anything that
  had not come across, reporting a count at configure time. With the
  CMakeLists beside the files the lists are literal, so what it dropped had to
  be deleted from them: twelve algorithm interfaces, thirty-one utility
  headers and sources, five range headers, three types. Nobody would have
  noticed them in the report.
* **A python extension module cannot be linked with `-Wl,--no-undefined`.**
  It leaves the interpreter's symbols undefined and resolves them at import.
  VIAME sets that flag and kwiver did not, so the bindings only stopped
  linking when they moved out of kwiver's directory scope.
* **An export set is all-or-nothing.** `viame_image_kernels` is an INTERFACE
  library that half a dozen others link. That was fine while nothing exported
  them; the moment VIAME installed a config package of its own, every target
  in it had to be exportable too.
* **`examples/plugin_creation` had not compiled in years.** It is written
  against `kwiver::vital::algorithm_impl<>` and `algo/algorithm_factory.h`,
  which kwiver 2 replaced with `PLUGGABLE_IMPL`. Nothing built it, so nothing
  said so. P5-T05's "builds against the new config package" meant porting it
  first.

Two more that only a fresh build directory showed, after the incremental one
had been green:

* **`kwiver_python_package` cannot be global.** Set at VIAME's top level it
  put every VIAME python module into the `kwiver` package, which the
  incremental tree hid because the files were already where they belonged. It
  belongs in `python/`, the one directory whose modules are kwiver's.
* **The order of `kwiver-utils` and the python paths matters.**
  `kwiver-utils` pulls in `kwiver-setup-python`, which computes an output path
  from `KWIVER_BINARY_DIR`; VIAME's own assignment has to come after it, and
  `KWIVER_BINARY_DIR` itself before it.
* **`kwiver_python_install_path` is the directory above site-packages.** The
  castxml command that generates the algorithm bindings put it on PYTHONPATH
  and then could not import castxml's own module. Incrementally the generated
  files were already there and the command never ran.

**For later phases:** an example that is not built is documentation that is
not checked. `examples/plugin_creation` is configured and built by hand here;
it should be a test. And configure into a fresh tree before calling a
build-system change done -- three of the six things in this finding only
appear there.

### 1.15 The install prefix on the include path shadows the tree being built

`plugins/svm` and `plugins/darknet` take their third-party headers by prefix
rather than from a target: `VIAME_DEPENDENCY_INCLUDE_DIRS`, which is
`${VIAME_BUILD_INSTALL_PREFIX}/include`. That is the same prefix VIAME
installs its **own** headers into. As a plain `target_include_directories`
entry it becomes an `-I`, and every `-I` beats the `-isystem` an imported
target contributes (finding 1.6), so those two plugins were compiling against
whatever `viame/core_types/*.h` the previous `make install` had left in the
prefix rather than against `library/core_types` in the source tree.

Nothing said so while the two agreed. It surfaced in P6-T06, when the source
tree stopped including `<Eigen/Geometry>` and the installed copy still did:
`refine_detections_svm.cxx` failed on a header that no longer exists in the
tree it was supposedly building.

The fix is `target_include_directories( <target> SYSTEM PUBLIC ... )`, which
turns the prefix into an `-isystem` and puts it after every `-I`. That is also
the honest description of it -- it is a third-party prefix.

**For later phases:** this is open question 2.4 with the roles reversed. 2.4
worries about *another* checkout's stale kwiver headers; the same prefix
mechanism was serving *this* build its own stale headers. Any prefix on the
include path is a prefix that can win, so a prefix that is not a target should
be SYSTEM. Phase 1 vendoring darknet and libsvm into `third_party/` removes
the last two callers.

### 1.16 The golden replay was skipping cases by name alone

`test_golden.py` skipped any recording whose implementation name appeared in
`tests/baseline/removed.json`. The name was the whole key, and a name means
nothing on its own: `ocv` is registered for eleven interfaces and `vxl` for
nine, and phase 5 removed some of each while others stayed. So a `vxl`
`bundle_adjust` nobody used, removed in P5-T04, silently turned off the twelve
`vxl` **image_io** cases -- the reader that is still registered, still aliased
to `core`, and still supposed to reproduce its phase 3 recording.

Sixteen of 105 cases were being skipped for this reason when P7-T01 noticed
it: the twelve VXL reader cases and, immediately, the four new codec cases,
because `ocv` too is a removed name for four interfaces. Keying on
(name, interface), which is what `removed.json` already records, brought the
suite from 84 passing to 100. Every one of the sixteen passes, so nothing was
hiding behind the skip -- but nothing was checking either.

**For later phases:** this is open question 2.5 as a defect rather than a
question, and finding 1.3 again in a different place. Anywhere a name is used
as a key, ask what it is a name *of*. `compare_registry.py` gets this right;
the golden replay did not, and the two read the same file.

### 1.17 VIAME's python modules were installed where nothing imports them

`kwiver_python_install_path` is where kwiver's macros put a package: they
write `${it}/${project}/${modpath}/x.py`, so it has to be the site-packages
directory itself, and `kwiver_python_output_path` builds into
`${it}/${python_sitename}/...` to match. VIAME's top level set it to
`lib/python3.10` -- one directory above -- and set
`viame_python_install_path` to the same string. But those two names mean
different things: `cmake/linux-remove-duplicate-cvs.cmake` appends
`site-packages` to `viame_python_install_path` itself, so the VIAME one is
the directory above by design.

The result was that every VIAME python module installed to
`install/lib/python3.10/viame/`, which is not on `sys.path`, while
`install/lib/python3.10/site-packages/viame/` held an older copy that is. So
`import viame.video_io` worked and got whatever the last install to that path
had left -- one of the files there still has a `.bak_prepatch` suffix from
before this branch existed.

It surfaced in P7-T02, when a new module (`video_io/pil_image_io.py`) was
added and simply could not be imported: the build tree had it, the install
had it, and python could not see it. The fix is to give the two names their
two meanings.

**For later phases:** this is the third variant of the same shape -- finding
1.15, open question 2.4, and now this. Something is installed to a path that
is not the path being read, and a stale copy at the read path hides it for as
long as nothing changes. The tell each time was a change that *added*
something rather than modifying it: an addition has no stale copy to hide
behind. Phase 9 rebuilds the python packaging; a fresh install prefix, not an
incremental one, is what would have caught this on day one.

### 1.18 The generated pybind11 trampolines cannot carry an output parameter

`cpp_to_pybind11.py` writes every trampoline method as a
`PYBIND11_OVERLOAD`, which passes each argument to python **by value**. For
an input that is right. For an output it is silently total: a python
implementation can fill the parameter all it likes and the C++ caller sees
what it passed in.

Three interfaces in this tree have one, and phase 7 moves all three to
python:

| Interface | Parameter | What an empty one costs |
|---|---|---|
| `extract_descriptors` | `feature_set_sptr& features` | The extractor may reorder or drop features to line up with its descriptors; a caller left holding the old set pairs each descriptor with the wrong feature |
| `estimate_homography` | `std::vector<bool>& inliers` | `match_features_homography` keeps only the inlier matches, so it keeps none |
| `estimate_fundamental_matrix` | `std::vector<bool>& inliers` | The same, for its own matcher |

The calling side had the same hole from the other direction: a python
*caller* of either estimator could not obtain the inliers at all.

Both are fixed by hand: the generator now prefers a trampoline written by
hand when one exists in `python/kwiver/vital/algo/trampolines/`, and an
extras file re-binds the calling side, as `extract_descriptors_extras.cxx`
already did for the feature set. The convention, stated in that directory's
README: a python implementation returns a tuple of the return value followed
by each output parameter, and the trampoline writes them back; returning the
bare value still works and warns.

A second thing the same work turned up: **two C++ overloads can share one
python name**. Both estimators declare `estimate` twice, once taking point
lists (pure virtual) and once taking feature sets and a match set (with a
C++ body that reduces to the first). The generated trampoline sent both to
whatever `estimate` python defined, so an implementation that wrote the pure
one got called with the other one's arguments. The hand-written trampoline
looks for `estimate_matches` for the second and falls back to the C++ body,
which is what should happen.

This is P8-T02's territory -- "hand-written algorithm trampolines" -- brought
forward three files at a time, the way P6-T06 brought `opencv_bridge/matrix.h`
forward and P5-T05 brought P1-T05's `add_subdirectory` forward. Phase 8
should start from these three rather than from the generator.

### 1.19 A python override cannot call its C++ base from a helper

pybind11 stops an override calling itself by comparing the *calling python
frame* with the override it is about to dispatch to. So
`super( Interface, self ).get_configuration()` reaches C++ only when it is
written inside the override itself. Move it one frame down -- into a mixin's
`_get_configuration( base )`, say, to share it between four wrapper classes
-- and the guard does not fire, `get_configuration` calls itself, and the
stack runs out. The failure is a `RecursionError` with no hint of why.

What works is keeping the `super()` call in the method that is the override
and sharing only the part that fills the block in. An inherited method is
fine: the guard compares code objects, and a subclass that inherits
`_Detector.get_configuration` has the same one.

### 1.20 Assigning to `block()` compiles and does nothing

Eigen's `block()`, `row()`, `col()`, `head()` and their fellows return
**writable proxies**, so code written against Eigen is full of

```cpp
P.block< 3, 3 >( 0, 0 ) = R;
design_matrix.row( 0 ) = point[ 0 ] * pose.row( 2 ) - pose.row( 0 );
```

P6's `core_types/math` returns **values** from all of them and offers
`set_block`, `set_row`, `set_col` for writing. Assigning to a value compiles
without a warning: it copy-assigns to a temporary, which is then destroyed.
The statement does nothing, and nothing says so.

Ten of those shipped. Two of them mattered:

* `camera_perspective::pose_matrix()` and `::as_matrix()` filled nothing, so
  **every camera in VIAME had a zero projection matrix**.
* `Triangulate_DLT` filled none of its four rows, so the design matrix was
  zero, its null vector was `(0, 0, 0, 1)` and every triangulated point came
  back as the origin.

Together: **every stereo measurement VIAME computed on this branch came out
zero.** `measurement_from_annotations_default.pipe` wrote `length=0.000000`
for every track, on real data and on synthetic. The reference build of `main`
gives 361.14 mm where this gave 0. It had been that way since P6.

`similarity_::matrix()` was a third: it set its corner to 1 and left the
rotation and translation blocks zero, so every similarity transform was the
zero map.

**The fix is the guard, not the ten call sites.** `matrix_` and `vector_`
now declare their copy, move and compound assignment operators with an
lvalue ref qualifier (`operator=( matrix_ const& ) &`), which makes assigning
to a temporary a compile error. That turned the remaining silent no-ops into
build failures immediately -- `similarity.cxx` was found that way, not by
reading.

**Two reasons it survived this long, and both are fixed here.**

`tests/plugins/core/test_measurement_utilities.cxx` has a
`compute_stereo_measurement_full` case that fails on this. It was never run:
`kwiver_discover_gtests` passed no `LABELS` to `gtest_discover_tests`, so
every discovered gtest in the tree carried **no label at all** and
`ctest -L UNIT` selected none of them. The label set this work verifies
against went from 29 tests to 300 by adding one line to the helper. A second
failure surfaced the moment it did: `color.demosaic_keeps_the_measured_sample`
had been asserting the border rule P7-T04b deliberately changed, and had been
failing, unnoticed, since.

And the measurement chain had no golden. P7-T01 recorded the filters and the
detectors; `measurement_cases.py` says in its own docstring that the
`measurement_*` pipelines were left out because they need annotated input
that is not in the tree. What closed it is a synthetic scene -- a textured
plane at a known depth, viewed through the rig the calibration fixture
already defines, with segments of known length on it -- which is the same
trick the calibration fixture uses and costs two images.

**For later phases:** any time an Eigen expression type is replaced by a
value type, ref-qualify the assignment operators **first**. The compiler
will then find every site. Doing it the other way round -- porting, then
looking -- is how ten of these got through.

### 1.21 A library nothing calls by name is not linked

The static registry hands itself to the plugin manager from a file-scope
static initializer, which is the only thing connecting the two: no symbol in
`libviame_registry.so` is named anywhere else. On this toolchain
`--as-needed` is the default, so the linker dropped the library from every
executable that listed it, the initializer never ran, and every factory in
VIAME quietly went missing. The build was clean and the tests failed as if
the algorithms had never been written.

The fix is a `-Wl,--no-as-needed` around that one library, which is what
`viame::registry` is -- an INTERFACE target holding the flag pair so the rest
of the link line keeps its default. Worth knowing before designing anything
else that registers itself on load: **the pattern only works if something
references the library, or the link line is told to keep it.** A static
library has the same problem in a different shape -- an object file no symbol
reaches is never pulled out of the archive -- and `--whole-archive` is the
equivalent answer.

### 1.22 Static registration is eager, and eagerness has a price

`viame`'s applet dispatch deliberately loaded only the applet plugins, which
is why `viame help` cost 0.04 s against the 3.8 s a full plugin load costs.
Compiling every registration function into the process and calling them all
turned that into 2.57 s: the dispatch path was now importing every python
plugin before printing a list of subcommand names.

The directory layout had been carrying information -- `applets`, `processes`,
`modules` -- and deleting the directories deleted it. Putting it back is one
word per `kwiver_add_plugin` call (read off the `SUBDIR` it already passed)
and one `if` per entry in the generated registry, and `load_all_plugins`
already took the matching bitmask. `viame help` went back to 0.09 s, the
remaining 0.05 s being the dynamic loader mapping the libraries the registry
links.

The general form: when a scan is replaced by a list, the scan's *selectivity*
has to be replaced too, not just its contents.

### 1.23 The contract you cannot run is the one worth writing down

VIAME's log line is read by DIVE, which is not in this tree. Nothing here
parses it, so nothing here would have failed if P8-T04's rewrite had changed
the separators, dropped the milliseconds, or started printing the logger's
name. The rewrite deleted three classes and a `dlopen`; the chance of it
changing the output by accident was not small.

What closed that was writing the format down first, as thirteen tests, and
committing them before touching the code. They are not an opinion about what
the format should be -- several things in them are mildly wrong-looking, the
logger's name being absent from its own output most of all -- and that is the
point. A recording of a contract you cannot execute is worth more than a
recording of one you can, because it is the only thing standing in for the
consumer.

The general form, for the phases still to come: **when a component's real
consumer is outside the repository, the recording is the consumer.** Write it
before the change, commit it separately, and let the diff of the *test* file
be empty.

### 1.24 A seam is where you keep the old semantics, not where you adopt the new ones

`kwiversys::SystemTools` and `std::filesystem` answer most path questions the
same way, which is what makes the difference dangerous. Two hundred call
sites in this tree were written against the first; P8-T05 replaced it with
the second. Rewriting them directly -- `GetFilenamePath` to `parent_path`,
`GetFilenameLastExtension` to `extension` -- compiles everywhere and is
wrong in four places:

* `GetFilenamePath( "/a/b/c.txt/" )` is `"/a/b"`. `parent_path()` reads the
  trailing separator as an empty final component and answers `"/a/b/c.txt"`.
* `GetFilenameLastExtension( ".bashrc" )` is `".bashrc"`. `extension()` is
  empty, because a leading dot is not an extension in `std::filesystem`.
* `GetPath` **appends** to the list it is given and keeps the empty entries a
  `PATH` with a stray `:` produces. A fresh vector, or a skip of the empties,
  changes which directory is searched first.
* `Directory` lists `.` and `..`. Code that walks a directory and recurses
  into every entry that is one either knows this or does not terminate.

None of the four is a bug in either library, none produces a compiler
warning, and only the last would fail loudly. So the replacement is a seam --
`util/file_system.h`, twenty-six operations with kwiversys's semantics and
each difference marked at the declaration -- rather than two hundred
individual rewrites. The seam is thirty lines longer than a direct port would
have been and is the only place the question has to be asked.

`MakeDirectory` is a fifth of the same kind, kept for the same reason: it
answers whether the directory *exists afterwards*, not whether this call
created it. A caller reading it as "I made this" is wrong on the second run
and never on the first.

The general form: **when a vendored dependency goes, the thing to preserve is
what its callers observed, not what its documentation said or what the
standard library would do.** Take the recording against the old code, put the
differences behind one file, and mark each one where someone changing it will
look.

### 1.25 `sizeof` a buffer is not how many elements it holds

`GetModuleFileNameW( handle, pathBuf, sizeof( pathBuf ) )`, in
`python/kwiver/vital/plugins/register.cxx`, where `pathBuf` is
`wchar_t[ _MAX_PATH ]`. The argument is a count of `wchar_t`, so Windows was
told the buffer was twice the size it is, and a path longer than
`_MAX_PATH / 2` would have been written past the end of it.

It was found while removing `kwiversys::Encoding` from the line below it, and
that is the finding: **the value of touching old code is not only the change
you came to make.** This one had been there since the file was written, on a
platform this branch has no CI for, in a function that only runs when
something asks which library a symbol came from. Nothing was going to find it
by testing.

The Windows branches of `register.cxx` and `python_script_applet.cxx` are
still uncompiled here. They should be read, not trusted, before the branch
claims Windows support.

### 1.26 An include that looks decorative can be carrying the settings

Two files in VIAME parse JSON with rapidjson and include
`<cereal/archives/json.hpp>` above it, calling no cereal archive at all. Each
had a comment saying the include was "for the vendored rapidjson headers",
which is half of it. The other half is three macros that header sets on the
way past:

    #define CEREAL_RAPIDJSON_ASSERT( x )  ...throw...
    #define CEREAL_RAPIDJSON_WRITE_DEFAULT_FLAGS kWriteNanAndInfFlag
    #define CEREAL_RAPIDJSON_PARSE_DEFAULT_FLAGS \
      kParseFullPrecisionFlag | kParseNanAndInfFlag

So those two files threw on an internal assertion rather than calling
`assert` -- which under `NDEBUG` is nothing at all, making the alternative
undefined behaviour rather than a crash -- wrote NaN and infinity rather than
refusing them, and parsed at full precision, which is what guarantees a
`double` VIAME wrote reads back bit for bit.

None of that is visible at the point of use. Deleting an include that "only
provides headers we get another way" would have changed all three, silently,
in a build where the assertion is compiled out.

`library/file_io/json.h` is where they are stated now. The general form:
**when a dependency goes, look at what its headers configured, not only at
what its functions did.** A macro defined before an include is a
configuration decision with no call site, and nothing about the call sites
will tell you it was made.

### 1.27 A format with no test and no external reader still has a contract

`write_stereo_rig` is exported, declared in `camera_rig_io.h`, and called by
nothing: no applet, no pipeline, no test, no python binding. It would have
been reasonable to treat its output as unconstrained.

Writing the output down before porting it found a negative zero. The right
camera's translation is `t - R c` with the left camera at the origin, and the
subtraction produces `-0.0` where the input said `0.0`; cereal wrote `-0.0`
and so does the replacement. It reads back equal to zero and compares equal
to zero, so nothing in VIAME could ever have noticed -- and a rewrite that
normalised it away would have changed the bytes of every file the function
has ever written, for no reason and with nothing to catch it.

The value was not in finding a bug; there is no bug. It was in learning that
the format had a detail at all, which is only knowable by running the code
that defines it.

### 1.28 The grammar in the comment is not the grammar in the code

`parse_attrs`, in the `.pipe` parser, carries this three lines above itself:

    attr-list ::= attr
                | attr ',' attr_list

and could not parse the second production. It accepted the comma and then
went round the loop without fetching the token after it, so the comma itself
was tested for being a flag name. `[ro,local]` had never worked.

Nothing found it because nothing could: no shipped `.pipe` or `.conf` writes
two flags, which is exactly what one would expect of a feature that has never
worked -- the absence of users is the *symptom*, and it reads identically to
the absence of need. P8-T07's removal criterion is "no shipped pipeline uses
it", and this is the shape of case where that criterion quietly gets the
wrong answer.

What found it was writing the grammar down as tests before touching the
parser, and taking the productions from the **comments** rather than only
from what the shipped pipelines exercise. Three of the ten tests came
straight from doc comments; one of the three failed.

The general form: **when recording what code does before replacing it, take
at least some of the cases from what the code claims rather than from what
its callers do.** A recording built only from live traffic re-records the
same bugs, and cannot tell "nobody needs this" from "nobody can use this".

### 1.29 A contract that bakes is not a contract that runs

P8-T07 removed port frequency. The last thing `set_core_frequency` did, after
the pipeline had solved the whole graph for a consistent set of rates, was
call `make_output_stamps()` -- and with frequency gone, nothing called it.
Every process then failed its own `step()` precondition:

    The process 'sink' was stepped before initialization

**`ctest -L BASELINE` passed.** All five of its tests did: `registry.json`
compared clean, and `pipes.json` -- 292 shipped pipelines -- resolved
perfectly. It bakes each pipeline and reports what every process and
algorithm resolves to, and it never steps one. A build in which no pipeline
could run at all satisfied the compatibility baseline completely.

What caught it was the three-test scheduler recording written an hour
earlier, which does the one thing the baseline does not: bakes a pipeline
from text, runs it, and looks at the numbers that come out the other end.

The general form: **a contract that checks construction does not check
operation, and the gap between them is invisible until something falls into
it.** `registry.json` says a name exists, `pipes.json` says a pipeline
resolves; neither says a datum ever moved. That is the same gap `skip_process`
sat in for years (open question 2.13) -- and it is worth one cheap test that
actually runs a pipeline end to end, which is now
`tests/library/pipeline_framework/test_scheduler.cxx`.

### 1.30 A recording taken from a directory records what accumulated there

P8-T08 replaces every CMake helper that decides where a file is installed, so
it opens by writing down what VIAME installs. The obvious way to do that is
to walk the install prefix. It is wrong twice over.

**The prefix is shared.** VIAME installs into the same tree as fletch, which
puts thousands of headers of its own there -- `include/cppdb`, GDAL's,
OpenCV's. Of the 5,584 paths the first manifest recorded, **4,439 were not
installed by VIAME's build at all.**

**`make install` only ever adds.** Nothing removes a file that the build has
stopped producing, so the tree also holds whatever older configurations left
there. `lib/cmake/kwiver`, 22 entries, had been dead since P5-T05 dissolved
the submodule; it was still on disk and went straight into the baseline as
though something produced it. Worse, this makes the check blind in the
direction that matters most for a task about install rules: when P8-T08
stopped installing eighteen of kwiver's CMake files, the manifest reported
**"0 gone, 6 new"**, because the eighteen were still sitting in the tree.

The fix is to record what the install *says it placed*. `cmake --install`
names every file, one line each, and re-running it when everything is up to
date takes two seconds -- cheaper than walking 80,000 files, exact about
ownership, and symmetric: it notices a removal as readily as an addition. The
manifest went from 5,584 paths to 1,786, and the 1,786 include `configs/` and
`examples/`, which the directory walk had missed entirely because they were
not in the roots I thought to list.

The general form: **when recording a build's output, ask the build, not the
filesystem.** A directory is a record of history; the build is a record of
intent, and it is intent that a change is supposed to preserve.

### 1.31 What you are replacing is everything the old code did, not what it was for

P8-T10 replaces "import every module in the package so its classes exist for
the subclass walk" with "name the class and import it when somebody wants
one". The stated purpose of the import was to make the class exist. It was
not the only thing the import did.

A VIAME python algorithm defines `__init__` and its interface method and
nothing else. `from_config`, `get_default_config` and `plugin_name` are
attached to the class by `register_vital_algorithm`, which is called from the
module's own `__vital_algorithm_register__` -- a function the scanner called
**because it had imported the module anyway**. Importing on demand skipped
it, so the lazy path handed the factory a class with none of the three
methods it needs. Nothing failed at registration; `registry-dump` listed the
algorithm quite happily. The failure was an `AttributeError` at the moment
something first tried to build one, which is the last place anybody looks
when the change under suspicion is a registration change.

It was caught by a golden recording that constructs `srnn_tracker`, not by
the compatibility baseline, which had listed the name and moved on. The
general form is the one this project keeps meeting from different directions:
**a contract that checks a thing is registered does not check that it can be
built**, and a bulk operation you delete takes its side effects with it. When
replacing one, the question is not "what was this for" but "what else
happened while it ran".

### 1.32 A list that lives in the shell can name things that do not exist

The python packages VIAME loads were named in `setup_viame.sh`, sixteen
`export SPROKIT_PYTHON_MODULES=...` lines. **Four of the sixteen named
packages this tree does not install under any option** -- `kwiver.arrows.core`,
`kwiver.arrows.python`, `kwiver.sprokit.processes.pytorch` and
`kwiver.sprokit.tests.processes`, a quarter of the list. Nothing said so,
because a package that cannot be imported is logged at debug and skipped --
the list fails open, so being wrong and being right look identical from the
outside.

That is not the only thing it cost. The list is the runtime's own inventory
of itself, and keeping it in the environment meant `viame` could not find its
own plugins unless a shell script had run first; every test, every tool and
every embedding had to arrange that. `registry-dump` reported the variable's
contents as the packages it had loaded, so the baseline recorded the two
ghosts as fact, for a year.

Moving the list into `kwiver.vital.plugins.discovery`, where the code that
reads it lives, cost nothing and settled all of it: the two names were
obviously wrong the moment they sat next to the real ones, the build options
sort themselves out (a package that is not built is not importable and is
skipped, which is what the list already relied on), and `registry-dump` can
now report what actually loaded rather than what somebody asked for. The
environment variable that remains, `VIAME_PYTHON_PLUGINS`, is for packages
VIAME does not ship -- which is the only thing an environment variable was
ever needed for.

### 1.33 A build tree keeps the answer to a question you stopped asking

Phase 1's claim is that VIAME takes nothing from fletch. The obvious way to
check it is to grep the build tree for the reference install's path. Done in
the warm `merged-build`, that turns up four targets still linking OpenCV,
forty still adding `include/` to their command line, and an rpath pointing
at fletch's `lib` -- which reads as the claim being false.

Every one of them was a **leftover**. `library/opencv_bridge`,
`library/training`, `plugins/darknet`, `plugins/cppdb`, `tests/plugins/opencv`
and all of `packages/kwiver/` are directories that no longer exist in the
source tree; CMake does not remove the `CMakeFiles` it made for them, so
their `flags.make` and `link.txt` sit there forever, recording what the build
needed the last time those directories existed. `make` never reads them
again, because nothing in the current target graph points at them.

The test that means something is whether the **source** directory still
exists -- or, better, a configure in an empty tree, where there is nothing to
leave behind. In this case one live target survived that filter, and it was
the real finding (1.34).

The general form is the mirror of 1.30. There, a directory was a record of
history and the build was a record of intent. Here the *build tree* is the
history, and it accumulates the same way an install prefix does. A warm tree
answers "what did this project ever need", not "what does it need".

### 1.34 The dependency was gone; the lookup was the dependency

`find_package( fletch NO_MODULE )` stayed in the top-level CMakeLists long
after VXL, FFmpeg, Eigen, OpenCV and zlib had all left, because by then it
found nothing and so appeared to cost nothing. It was not finding nothing.
Fletch's config file defines variables, and one of them was
`pybind11_INCLUDE_DIRS`.

`python/kwiver/sprokit/util/CMakeLists.txt` asks for
`${pybind11_INCLUDE_DIRS}`. Nothing in VIAME sets it -- P1-T03 vendored
pybind11 and replaced the `find_package` with a target -- so the line should
have expanded to nothing. Instead it expanded to the whole of the reference
superbuild's `include/` prefix, ahead of every vendored header on that
target's command line. That is the `svm.h` shadowing hazard P1-T03 wrote
about, arriving by a different route: not a stale copy in the install prefix,
but a stale *variable* still being filled in by a package nobody meant to be
using.

Two things follow. **An unused `find_package` is not free** -- it is a
hundred `set()` calls into your scope, and a variable reference is not
checked against anything. And **an undefined CMake variable expands to
nothing silently**, so `${pybind11_INCLUDE_DIRS}` is indistinguishable from
correct until something defines it wrongly. Both were fixed by naming a
target instead: `pybind11::pybind11` either exists or the configure fails.

### 1.35 The contract stopped checking exactly the thing the project was doing

`compare_registry.py` skips an entry when either side records an `error`,
because an entry the dump could not introspect has no config to compare. That
is the right rule. What it hides is worse than what it saves.

**Every python algorithm carried an error.** `python_plugin_factory` passed
the caller's `config_block&` straight to pybind11, and `config_block` is
bound as `py::class_< config_block, config_block_sptr >` -- held by shared
pointer, non-copyable -- so every call threw "return_value_policy = copy, but
type config_block is non-copyable". 82 of the 177 algorithms.

Fixing that made the error a different one, because P8-T10's lazy
declarations refuse to import. Fixing *that* -- `registry-dump --introspect`,
which the baseline test now passes and an everyday caller does not -- made
the error a third one: `register_vital_algorithm` supplied
`get_default_config = lambda cls, c: None`, a stub that set nothing, so the
dump listed **no config keys at all** for any python implementation.

So three separate mechanisms, in three different layers, each of which alone
was enough to make a python algorithm's configuration invisible. With all
three fixed the dump reports 143 config keys that it had never reported, and
the comparison against the baseline runs for the first time on **24
implementations** -- `ocv_SIFT`, `ocv_SURF`, `ocv_enhancer`, `vxl_enhancer`,
`image_io:pil`, `hough_circle`, `ocv_stereo_disparity` and the rest.

Read the list again: those are the ports. Every one of the 24 is an
algorithm this project moved from C++ to python in phases 3 to 7, and the
move is what silenced the check. **The compatibility contract stopped
checking each algorithm at the moment it became the thing that needed
checking.** The golden recordings are what actually caught the defects in
those ports, which is why nothing was wrong -- all 143 keys and defaults
match the C++ originals exactly, first run. But that was luck in the sense
that matters: the contract said nothing either way for a year of work.

The lesson is narrower than "test your tests", and sharper. A check that
degrades gracefully when it cannot run will degrade *silently*, and the
cases it cannot run on are rarely random -- here they were precisely the
cases the work was creating. When a comparison has a skip path, count what
it skipped and say so. The dump could have printed "82 of 177 algorithms
could not be introspected" on every run, and somebody would have asked.

`compare_registry.py` does both those things now. It prints `58 of 285
entries not compared` on every run, passing or failing -- a number that can
move, where a list of sixty names is something a reader scrolls past -- and
an entry the **new** dump cannot introspect where the baseline could is a
failure in its own right, not a skip. Checked against the dump taken before
the fix: 19 of the 24 come back as regressions, named, with the binding
error as the reason. The remaining 58 are entries that were python on `main`
too, so the baseline recorded nothing for them and there is nothing to
compare against; the contract cannot be stronger than what was written down.

## 2. Open questions

### 2.13 `skip_process` deadlocks, and has since it was written

`library/examples/processes/examples/skip_process.cxx` declares

    set_input_port_frequency( priv::port_input, 1 + d->skip );

and its `_step` then grabs `d->skip` data -- one fewer than it said it would.
The stamp bookkeeping advances by the declared rate, so a pipeline containing
it does not error, does not warn and does not finish: the scheduler simply
never returns. Found by writing a port-frequency test for P8-T07 and watching
it hang.

It is the only implementation of `skip` there is, no shipped `.pipe` names
it, and nothing has ever run it -- which is why a process that cannot
complete a single pipeline has sat in the tree registered and advertised.

Not fixed. P8-T07 removes port frequency, and `skip` is an example of the
feature being removed, so the one-character fix would be work in the wrong
direction. The question it leaves is the general one: **`registry.json` lists
140 processes and says nothing about whether any of them runs.** The
compatibility baseline is a contract about names, ports and defaults, which
is what it was built for; `skip` passes it perfectly. Somewhere between that
and the 292-pipeline `pipes.json` there is a gap exactly the size of "a
registered process that has never been stepped", and this is one.

**A second instance, found by P8-T09.** `close_loops:appearance_indexed` is
registered, is in the baseline, and its `check_configuration` calls
`check_nested_algo_configuration< algo::match_descriptor_sets >`. **No
implementation of `match_descriptor_sets` is registered anywhere in the
tree** -- it is the only one of the 45 interfaces in
`algorithm_framework/algo` with none. So a pipeline that selected
`appearance_indexed` could not configure. No shipped `.pipe` or `.conf`
names it, so nothing has ever tried.

Two instances of the same shape in two tasks is the argument for closing the
gap rather than recording it a third time. The cheap version is not a test
per registration: it is one test that, for every registered name, creates it
with its default configuration and calls `check_configuration`. That would
have caught `appearance_indexed` immediately and `skip` not at all, since
`skip` configures and then hangs -- so the honest form is two checks, one
for "can be created and configured" and one for "a minimal pipeline
containing it terminates", and the second is only affordable for processes
with simple ports.

**Part of the first check now exists, as a side effect of finding 1.35.**
`registry-dump --introspect` constructs every python algorithm with its
defaults to read its configuration, and `baseline:registry` runs it, so an
implementation that cannot be built with no arguments now fails the
baseline. What is still missing is `check_configuration` -- which is what
`appearance_indexed` fails -- and the "it terminates" half, which is what
`skip` fails. A third instance turned up meanwhile:
`ocv_multimodal_registration`, whose module imports and whose class exists
but which raises `type trait name "homography" not registered` on
construction. It was never in the baseline, so P8-T10 left its declaration
out rather than advertise a name that cannot be built.

### 2.12 Four python test trees that have never run

`KWIVER_ENABLE_PYTHON_TESTS` gates `python/kwiver/vital/tests`,
`python/kwiver/arrows`, `python/kwiver/tools` and
`python/kwiver/sprokit/tests`. It is not in the build's cache, so none of
them is configured, and turning it on **fails to configure**: the vital tree
names `simple_bundle_adjust.py`, `simple_convert_image.py` and a dozen more
fixtures that earlier phases pruned.

The sprokit subtree is the interesting one. It holds about thirty tests --
`test-load.py`, `test-bake.py`, `test-process.py`, `test-scheduler.py`,
`test-pipeline.py` -- which are exactly the parser and scheduler tests
P8-T07's task text says to keep and pass. They have never run here.

P8-T07 wrote its own instead, in the style of the rest of this branch, rather
than repairing three unrelated trees to reach the fourth. That leaves the
question open in two parts:

* **the vital, arrows and tools trees** reference fixtures that are gone. If
  the code they test is also gone, they should be deleted rather than left
  looking like tests; if it is not, they are coverage this branch is missing
  and does not know it.
* **the sprokit tree** still compiles against an API P8-T07 changed --
  `test-process_cluster.py` and the cluster parts of `test-pipeline.py`,
  `test-process_registry.py`, `test-bake.py` and `test-load.py` test a
  feature that no longer exists.

Either the flag comes on and all four are made to pass, or the trees go. What
should not persist is the third state they are in now: present, unbuilt, and
indistinguishable at a glance from tests that run.

### 2.11 Two JSON precisions in one library

`plugins/core` parses JSON in four places. Two of them --
`read_transform_homography_json` and, in `tools`, the `json` applet --
included `<cereal/archives/json.hpp>` and so parsed with
`kParseFullPrecisionFlag | kParseNanAndInfFlag` and wrote with
`kWriteNanAndInfFlag`. The other three -- `read_detected_object_set_dive`,
`write_object_track_set_dive` and `convert_annotations` -- include rapidjson
directly and get its defaults: an approximate `strtod`, no NaN on the way in
or out, and `RAPIDJSON_ASSERT` as `assert`, which is nothing under `NDEBUG`.

So **`viame json` and the DIVE reader parse the same DIVE file to different
doubles**, by up to one unit in the last place. Neither was chosen; the split
is which files happened to include cereal.

P8-T06 did not unify them, because changing how five readers round is a
behaviour change and this was a dependency-removal task. What it did is make
the choice visible: `library/file_io/json.h` carries the settings and says
what they are, the three that do not use it say so at their includes, and
the question is now a question.

The answer is probably "full precision everywhere": it is what the
calibration goldens are already held to, the cost is a few hundred
nanoseconds per number, and a detection box that reads back differently
depending on which VIAME component opened the file is not a property anyone
chose. **P8-T09 or P2 is where to make that call**, with the DIVE goldens
re-run rather than re-recorded, so that a difference shows up as a failure
and gets looked at.

### 2.10 `$SYSENV{}` has no users

`token_type_sysenv` expands eighteen tokens in config files -- host name,
processor count, three kinds of memory, OS version, domain name, and the
rest. P8-T05 reimplemented all eighteen against `/proc`, `uname`, `sysconf`
and `getifaddrs`, and checked each one's answer against kwiversys's side by
side before the swap.

One file in the tree writes `$SYSENV{` -- nine times, in
`python/kwiver/vital/tests/data/test_config-valid_file.txt` -- and **no test
loads it**: `git grep test_config-valid_file` finds no reference outside the
data file's own name. It is an orphan, left behind by a test that went
earlier. So the reimplementation has no in-tree caller that runs, and the
effort went into preserving answers -- "virtual memory" meaning swap,
`availablephysicalmemory` meaning MemFree+Buffers+Cached, the domain name
coming from a reverse lookup of a non-loopback interface address rather than
from the host name -- that nothing here observes.

It was done that way because the alternative was to delete a documented
config feature in the middle of a dependency-removal task, which is the wrong
task to decide it in. **P8-T09 is where it belongs**: it already covers
removing `config_block` machinery nothing uses, and the question there is
whether an out-of-tree `.pipe` may reasonably use `$SYSENV{}` -- if not, the
token type and its 527 lines go, the orphaned data file with them, and the eighteen recorded answers become the
justification for the `removed.json` entry rather than for the code.

### 2.1 An intermittent segfault in `viame train`

`viame_examples:train_netharn_cfrnn_from_viame_csv` segfaulted once, in the
run before the one that recorded P5-T02, and has passed every time since,
including a clean 25 of 25. It did not reproduce in isolation, under gdb, or
on a rerun of the same ctest selection. Given that phase 5 is precisely about
duplicated state, it is worth watching rather than dismissing: if it recurs,
the first thing to check is whether anything is loading two copies of
something.

### 2.2 Phase ordering: phase 5 wants phase 1's build

The user's ordering puts dependency removal before restructuring, and phases
3 and 4 fit that well. Phase 5 does not: importing kwiver's core into VIAME
while kwiver is a separately-configured project means the imported sources are
compiled by kwiver's build rather than VIAME's, which is backwards. It works,
and it was the cheapest way to get to one vital, but the arrangement is odd
enough to be worth naming.

P1-T05 ("kwiver as a subdirectory") is what makes it right, and P5-T05
(removing the submodule) is what makes it moot. It is no longer an open call:
**P5-T05 cannot finish without P1-T05.** What is left in the submodule --
kwiversys, the CMake that builds `library/` and `python/kwiver`, the sprokit
example and cluster processes and the schedulers, the tool runner, kwiver's
config files and its macro library -- is all either linked by something else
in kwiver or the thing doing the linking. Finding 1.11 says nothing left in
kwiver can link a VIAME library, so none of it can move one piece at a time
the way the arrows did: kwiversys is linked by every kwiver target, so it
would have to move last, and it cannot move last because after it there is
nothing left to move it into.

**P1-T05 has since landed** and the rest of P5-T05 can proceed. What it took
in this transitional setting was smaller than the phase 1 task text: the build already
configures VIAME directly rather than through the superbuild, and the
`KWIVER_ENABLE_*` values are already written down in
`build/kwiver-cache.cmake`. What it needs is (a) kwiver's top-level
`KWIVER_CMAKE_DIR`, `KWIVER_SOURCE_DIR` and `KWIVER_BINARY_DIR` taken off
`CMAKE_SOURCE_DIR`/`CMAKE_BINARY_DIR` and put on the `CURRENT` pair, (b)
VIAME setting those cache values and calling `add_subdirectory( packages/kwiver )`
where it now calls `find_package( kwiver )`, (c) a `cmake/kwiver_aliases.cmake`
giving `kwiver::vital`, `kwiver::vital_algo`, `kwiver::vital_applets`,
`kwiver::vital_config`, `kwiver::vital_exceptions`, `kwiver::vital_logger`,
`kwiver::vital_util`, `kwiver::vital_vpm`, `kwiver::kwiversys`,
`kwiver::sprokit_pipeline`, `kwiver::sprokit_pipeline_util` and
`kwiver::kwiver_adapter` as `ALIAS` targets -- that is the whole list VIAME
names -- and (d) VIAME's `kwiver_export_name` and `kwiver_plugin_*_subdir`
assignments moved after the `add_subdirectory` so they stay in VIAME's
directory scope and kwiver's own stay in kwiver's. The superbuild path
(`cmake/add_project_kwiver.cmake`) is untouched until phase 1 proper deletes
it.

Three things that list did not predict, each of which only shows up once the
two projects share one configure:

* **Kwiver's warning flags are global, not scoped.** `kwiver_warnings` is a
  `define_property(GLOBAL ...)` list that both projects' `*-flags-gnu.cmake`
  append to and both read at the end. Kwiver appends first, so VIAME compiled
  with `-Werror=non-virtual-dtor` and
  `-Werror=zero-as-null-pointer-constant` for the first time; `viame.cxx` and
  `downsample_process.cxx` failed on them, and so did the `try_compile` that
  `FindTinyXML` uses to decide whether tinyxml was built with STL support --
  which silently turned `TIXML_USE_STL` off and broke a header VIAME's CVAT
  reader includes. VIAME clears the property before reading it.
* **The python package name came from the top-level project.**
  `kwiver-utils-python.cmake` derived it from `CMAKE_PROJECT_NAME`, so the
  whole `kwiver.vital` and `kwiver.sprokit` tree installed a second time as
  `viame.vital` and `viame.sprokit`, `viame/__init__.py` was overwritten with
  kwiver's, and the two copies of each extension module aborted every process
  that loaded them with "generic_type: type ConfigKeys is already
  registered". There is a `kwiver_python_package` variable now, set in
  kwiver's own scope.
* **A configure-time copy of a build-time file.** P5-T02's
  `viame_lite_generated` macro republishes a generated header with
  `configure_file(... COPYONLY)`. That cannot work for `version.h`, which
  `kwiver_configure_file` writes with the `kwiver_configure` target at build
  time; it had only ever worked because the file was left over from the
  previous build, and the first configure in a fresh tree failed on it.

**For later phases:** a fresh build directory is the only thing that catches
the third kind, and this branch had not had one since P0. Configure into a
new tree after any change to how a generated file is produced.

### 2.3 Two copies of kwiversys and cxxopts -- answered

Both were vendored to `third_party/` by the import, and both are still
present under `packages/kwiver/vital/` -- kwiversys because kwiver's build
still builds it from there, cxxopts because only `.h`, `.cxx` and `.txx` were
deleted and it is a `.hpp`. The pairs are byte-identical today, which is the
dangerous kind of duplicate: editing one is silent.

P5-T05 settled it. `third_party/kwiversys` is the copy the build compiles
and kwiver's is deleted; `vital/applets/cxxopts.hpp` is deleted too, and it
turned out the rebase had been silently dropping it all along -- everything
had been including `<cxxopts.hpp>` from `third_party/cxxopts` since P5-T02.

### 2.4 The stale headers in the dependency tree

`~/Dev/viame/build/install/include` holds an older kwiver's `vital/`,
`sprokit/` and `arrows/`. They are off VIAME's include path now, but they are
still there, and they belong to another checkout's install that this build
borrows fletch from. Deleting them would break that checkout; leaving them
means anything that puts the prefix back on the path silently reads a
different vital.

**Since P6-T06:** the same shape bit for real, from VIAME's own install
prefix rather than the borrowed one -- see finding 1.15. The rule that came
out of it applies to both: a prefix that is not a target belongs behind
`SYSTEM`.

### 2.5 Usage is attributed by name, not by name and interface -- mostly answered

The scan that decides what P5-T04 copies asks whether a name appears as a
`type` value anywhere in the shipped pipelines. Two names -- `ocv` and
`core` -- are registered for many interfaces each, and are selected for only
some of them: `ocv` for `image_io`, `draw_detected_object_set`,
`estimate_fundamental_matrix` and `merge_images`, `core` for `image_io`,
`compute_ref_homography` and `track_features`. Attributing use by name alone
therefore keeps eleven implementations nothing selects.

Attributing properly means reading the config key that precedes `:type`,
which names the nested algorithm rather than the interface, and that mapping
is a convention rather than a rule: `homography_generator:type = core` and
`homography_estimator:type = core` both appear, and neither key is an
interface name. Getting it wrong in the keeping direction costs some code
that P5-T06 prunes anyway; getting it wrong in the removing direction breaks
a pipeline silently. So `ocv` and `core` are kept for every interface, and
the eleven are for P5-T06 to prune by compile with the whole tree in hand.

**P5-T06's answer: one of the eleven.** With every `:type = ocv` and
`:type = core` in the shipped configs read with its key -- there are only
twelve distinct keys -- and each remaining implementation checked for a
nested user in the C++, `filter_tracks:core` is the only one nothing reaches:
no config names a `filter_tracks` key and no algorithm that came across nests
one. It is gone, and its interface with it, being the only implementation.

The other ten stay, each for a reason worth writing down rather than
re-deriving. `image_io` is selected as both `ocv` and `core`.
`compute_ref_homography:core` is what `ref_homography_computer`,
`ref_computer` and `homography_generator` name, and `track_features:core` and
`estimate_fundamental_matrix:ocv` are named directly.
`estimate_homography:ocv` is nested by `match_features_homography`,
`compute_ref_homography_core` and VIAME's own
`pair_stereo_detections_process`; `feature_descriptor_io:core` is nested by
`track_features_core`; `handle_descriptor_request:core` is the only
implementation the process in `query_retrieval_and_iqr.pipe` can get.
`draw_detected_object_set:ocv`, `merge_images:ocv`, `split_image:ocv` and
`warp_image:ocv` are not named by any config, but each is the sort of thing a
DIVE workflow or an add-on selects, and phase 7 rewrites all four anyway.

### 2.6 What did not come across, and whether it should have

The rebase macro reports, per directory, which of kwiver's own file-list
entries the import did not bring: 87 files in all, among them `geo_MGRS`,
`ground_control_point`, `mesh_io`, the `text_codec` family, and eight
algorithm interfaces. P5-T06 prunes by compile and should reach the same set;
if it does not, one of the two is wrong. The list is worth diffing then.

Four python bindings were dropped outright for the same reason -- `geo_MGRS`,
`geo_covariance`, `homography_f2w`, `mesh` -- and nothing imports them. They
are not in `removed.json`, because `registry.json` does not record python
types; if the contract should cover them, it needs somewhere to record them.

### 2.7 `design/lite-kwiver-files.txt` is a record, not a query

Once kwiver's vital was deleted, `kwiver_reachable.py` could no longer compute
a closure over it, and both it and the import script now refuse to run. The
file they produced is a record of what was imported. Re-running either after
P5-T03 and P5-T04 will need the same treatment: they are one-shot per group.

### 2.8 The python bindings still live in kwiver

They cannot move until kwiver's python package goes, because two
`kwiver.vital.types` extension modules in one interpreter is a pybind11
duplicate-registration error. That makes P5-T05 the task that moves them, not
P5-T02 as the plan had it. It also means P5-T05 is larger than its text
suggests.

### 2.9 Where python's cv2 comes from after phase 7

`lite-removals.md` section 2.7 says `opencv-python-headless` stays in the
python lock files once the C++ build drops OpenCV. Today it does not come
from there: cv2 is fletch's own OpenCV build, configured with the non-free
modules, and the python and C++ sides are the same library.

Two things depend on which it becomes.

`ocv_SURF` is `cv2.xfeatures2d.SURF_create`, which the headless wheel does
not carry -- it is built without the non-free modules for licensing reasons.
On the wheel the name registers and fails when run. SURF is what
`common_image_stabilizer.pipe` selects by default, so if the wheel is the
answer then either that pipeline's default changes to `ocv_SIFT` (free since
OpenCV 4.4, and in every build) or `ocv_SURF` goes to `removed.json`. Both
are decisions about what VIAME offers, not about how it is built.

And the goldens in `tests/golden/opencv` were recorded against fletch's
build. A different OpenCV is a different implementation, and the exactness
these recordings are held to -- byte-identical descriptors -- will not
survive a version change. Whoever makes the switch should re-record and diff,
rather than loosening the tolerances to make it pass.

### 2.10 CUDA versions picked for a source build of PyTorch

P1-T02 removed `VIAME_BUILD_PYTORCH_FROM_SOURCE`, and with it the gate on
the configure check that CUDA is 12.6, 13.0 or 13.2 when PyTorch is 2.12.0:
every build now installs the wheels the lock names, and those exist only for
those versions. Main's images and release scripts set the option on through
`build_cmake_base.cmake`, so their CUDA versions were never held to the
check, and several were not ones it accepts.

- The web and default images were on `nvidia/cuda:12.9.1`. The first build
  of `docker/Dockerfile` stopped at configure; it is on 12.6.3 now, which
  matches `cuda12.lock`'s cu126 index and this machine's builds.
- The CUDA 11.8 web image cannot be built: no cu118 lock, no 2.12 cu118
  wheel. The Dockerfile says so instead of documenting its arguments.
- `cmake/build_server_rocky.sh` moves `/usr/local/cuda-12.8` into place, and
  `manual_linux_install_gen_gpu.sh` and `docker/viame_gpu_installer.docker`
  run it on a 12.8.1 image, which the check rejects. `build-release.yml`
  runs the same script on a 12.6.3 image, where `cuda-12.8` does not exist,
  so the `mv` fails before configure. This was already true on main. The
  fix is to take CUDA from whichever image the script is running in, and
  bring the manual and installer images to 12.6.3; that is not done until a
  Rocky release build has been run.

### 2.11 A lock is for the python that compiled it

The locks in `python/requirements` were compiled with python 3.10, and the
build installed them into whatever python it had found. pip-compile keeps
only the requirements whose markers hold for the interpreter it runs on, and
`base.in` marks its numpy, numba, llvmlite, imageio, scikit-image,
matplotlib, kwcoco, networkx and pandas lines by python version -- so a 3.10
lock has none of them for 3.12, and installing it on 3.12 left all nine out
without an error. Pythons that were 3.12: the Docker images (Ubuntu 24.04),
`VIAME_PYTHON_STANDALONE`, and the CPU CI job, whose apt `python3` is 3.12
on `ubuntu-latest`. The image build showed it as pip's closing complaint
that `ultralytics`, `kwimage` and `ndsampler` required packages "not
installed"; the build did not fail.

The locks are now one set per version, `py3.10/` and `py3.12/`, the second
compiled with python-build-standalone's 3.12.14. Configure installs the set
for the python it found and stops when there is none. The CI locks job
resolves each set with its own python. Compiled for 3.12, the versions that
move include numpy 2.2.6 and pandas 3.0.5, against which nothing in VIAME
has been run on 3.12 until the Docker image's CRITICAL tests are.

### 2.12 The published add-on packs are older than their pipelines

`docker/Dockerfile`'s default image adds `DEFAULT-FISH` and `GENERIC` with
`download_viame_addons.sh`, which unzips the published archive into the
install. The web preset the image is built from turns those packs off, so
`configs/add-ons/<pack>/`, which CMake installs only for an enabled pack,
never reaches the image: what the pack's pipelines are is whatever was in the
archive when it was published.

That is behind the source. Compared file by file, with each archive's MD5
matching `download_viame_addons.csv`:

- `DEFAULT-FISH` lacks `stereo_detect_and_measure_default_fish.pipe`,
  `stereo_track_and_measure_default_fish.pipe` and the two
  `utility_add_*_fish_rf_detr.pipe`, still carries
  `measurement_default_fish_fully_auto.pipe`, which b05941487 renamed, and
  has older copies of `common_fish_detector_mask_and_kp.pipe`,
  `common_stereo_fish_detector.pipe` and `index_default_fish.svm.pipe`.
- `GENERIC` has older copies of `index_generic.pipe`,
  `index_generic.svm.pipe`, `index_generic.trk.pipe` and
  `query_image_exemplar.pipe`.

So the CRITICAL `TestMeasureViaDefaultFish` skips in the default image --
`measure_via_default_fish.sh` runs the renamed pipeline -- and
`build_server_docker_default.sh`, which requires every test to run in the
default image, fails it. Main has the same script, the same packs and the
same gate, so this is not the lite tree's doing; it is fixed by publishing
the packs again from `configs/add-ons`, which is a release step.

### 2.13 A process that throws does not end the pipeline

When a process raises out of its step, `thread_per_process_scheduler`
logs `Process '<name>' threw an exception: ...` and the pipeline then
neither finishes nor exits: `viame` stays up with nothing running until
something kills it. Seen twice. In the Docker web image, `filter_enhance.pipe`
hit a `cv2` that could not load `libGL.so.1` and ran until the CRITICAL
harness's timeout, so a broken package showed up as a hang rather than a
failure. And on this machine's install, the same pipeline with a stand-in
`cv2` that raises `ImportError` was still up after 90 s; with the real `cv2`
it finishes in 13.

Whether main behaves the same is not settled: its enhancer did not import
the stand-in, so the comparison run there proved nothing.

**Fixed.** The thread that throws leaves, and the threads beside it are
blocked inside a step on an edge -- waiting for data the failed process will
never send, or for space it will never make -- so they never see the error
flag, and `_wait()` joins them forever. Edges now have `interrupt()`: it wakes
every waiter, after which a push returns without waiting and a get or peek on
an empty edge throws `edge_interrupted`. `thread_per_process` collects the
pipeline's edges at start and interrupts them all on the first exception, so
every thread returns to its loop, sees the flag and exits, and `_wait()`
rethrows the original exception. `pythread_per_process` already avoided the
hang its own way, by daemonising its threads and not joining once a process
has failed.

`scheduler.thread_per_process_stops_when_a_process_throws` runs
`numbers -> failing_process -> print_number` and requires `wait()` to throw the
process's exception within 30 s: with the fix it does in 6 ms; with the two
`interrupt_edges()` calls taken out it is still blocked after 30 s. The
installed pipeline with the stand-in `cv2` now exits 255 in 4 s. Stopping a
pipeline on request (`stop()`) still only sets the flag, and could block the
same way; nothing exercises it.

### 2.14 The forks were built without the environment that compiles their code

`viame_python_forks.cmake` handed each fork build one environment variable,
`PYTHONUSERBASE`. The superbuild's `add_project_pytorch.cmake` set a dozen
for every one of them, and three forks depend on those to compile anything:

- mmcv reads `MMCV_WITH_OPS`, which defaults to 0. Unset, it builds as the
  pure-python `mmcv` wheel -- `mmcv-1.7.1-py2.py3-none-any.whl` in every
  Docker image build -- with no `mmcv._ext`, and the CRITICAL netharn
  training test fails on importing it. Its CUDA ops also need `FORCE_CUDA=1`
  where no GPU is visible, as in `docker build`.
- sam2 tries its CUDA extension by default but `SAM2_BUILD_ALLOW_ERRORS`
  also defaults to 1, so without an architecture list to build for it
  printed an error and installed without `sam2._C`. The reference install
  has it; the image did not.
- mmdeploy's ORT custom ops are a separate CMake build
  (`MMDEPLOY_TARGET_BACKENDS=ort`, `ONNXRUNTIME_DIR`) that the superbuild ran
  before the wheel. The fork step fetches onnxruntime for it and never runs
  that build, so `libmmdeploy_onnxruntime_ops.so` is not installed. Nothing
  in VIAME imports mmdeploy, so this one is recorded and not restored.

The fork builds now get `FORCE_CUDA`, `CUDA_HOME`, `TORCH_CUDA_ARCH_LIST`
from `CUDA_ARCHITECTURES`, and `-allow-unsupported-compiler` for nvcc when
CUDA is on; mmcv gets `MMCV_WITH_OPS=1`; and sam2 builds its extension with
`SAM2_BUILD_ALLOW_ERRORS=0`, so a failure stops the build instead of being
dropped.

That made a second sam2 problem visible. `packages/patches/sam2` is a Windows
fix, which the superbuild copied over sam2 only on Windows; the fork step
copied every patch directory on every platform. Its `setup.py` passes
`CUDAExtension(..., library_dirs=None)` when it found no Windows python
library directory, torch then adds a list to that, and on Linux sam2 fails
preparing its metadata -- in the image, and here with the patch laid over a
copy, while the same copy unpatched builds `sam2/_C.so`. The patch is copied
on Windows only again. It is the only fork patch the superbuild made
conditional.

### 2.15 mmcv's ops compile one file at a time

The image build spends over an hour in mmcv. torch's `BuildExtension` uses
ninja when it can find one and falls back to distutils, one translation unit
at a time, when it cannot; no ninja is installed in the image -- not by
`install_deps_apt`, which is the same list main uses, and no lock pins the
`ninja` wheel. Watched in the build container: one `cicc` at 100% of one
core, 61 objects in 38 minutes, load average 1.2 on a machine building with
eight jobs. mmcv's CUDA sources times six architectures is the whole cost.

Main's images were built the same way, so this is inherited rather than new,
and it is not correctness: the wheel that comes out has the ops. Installing
ninja -- `ninja-build` in `install_deps_apt`, or the `ninja` wheel in the
locks -- should cut it to the machine's job count, and is worth measuring
against a build where nothing else changed.

### 2.16 What the namespace rename touched that a rename should not have

P11-T01 renamed `kwiver::vital` to `viame`, `kwiver::arrows::<a>` to
`viame::<a>` and `sprokit` to `viame::pipeline`, in 1216 files. Three things
in the tree turned out not to be namespace text at all, and each broke the
build in its own way:

- **A qualified name split across a macro's line continuation.**
  `KWIVER_UNIQUE_PTR` in `pluggable_macro_magic.h` wrote `&kwiver::` on one
  line and `vital::` on the next. Rewriting a line at a time made
  `viame::viame::`, which compiles nowhere. It was the only one; the script
  now reports a file whose line ends in a namespace qualifier and a
  backslash rather than joining it silently.

- **Two implementations of the same functions, told apart only by their
  namespace.** `kwiver::vital::read_krtd_file` and VIAME's own
  `viame::read_krtd_file` were the same KRTD camera IO, imported once and
  written once, differing in whitespace. With both namespaces spelled
  `viame` they became one symbol defined twice, and the link said so. The
  imported copy, `library/algorithm_framework/io/camera_io.{h,cxx}`, had no
  in-tree consumer and is deleted; `library/file_io/camera_io.*`, which
  `camera_rig_io.cxx` and `calibrate_cameras_from_tracks_process.cxx` use,
  stays. The install manifest lost a header because of it.

- **An interface whose identity is its mangled C++ type name.**
  `embedded_pipeline_extension` registers under `typeid(T).name()` rather
  than a declared `interface_name()`, so the registry key
  `N6kwiver27embedded_pipeline_extensionE` became
  `N5viame27embedded_pipeline_extensionE` -- same algorithm, `test`, under a
  new key. `plugin_factory.h` says the accessor exists so that names do not
  depend on the mangling; this interface does not use it. Anything outside
  VIAME that looked up that key by string has to change, which is a thing
  the migration guide should say.

### 2.17 The python package root was one variable, not 152 call sites

`viame_add_python_module( path modpath module )` installs to
`${package}/${modpath}`, and `package` comes from `_viame_python_package`,
which reads `viame_python_package` if set and otherwise lowercases the
project name. Renaming `kwiver.*` to `viame.*` therefore did not touch the
152 call sites at all: three `set( kwiver_python_package "kwiver" )` lines
were deleted -- in `python/CMakeLists.txt` and the two `python.cmake` files
that had already moved beside their C++ -- and every module followed the
project name into `viame`. What the call sites did need was their `modpath`
shortened (`vital/types` to `types`), and that is an argument, not a root.

The hook is kept although nothing sets it. What it guards against is real: a
second copy of one extension module in an interpreter is a pybind11
duplicate-registration abort, not a warning.

### 2.18 A binding that moves beside its C++ collides with it by name

P11-T02b moved the bindings out of `python/kwiver/**` into the library
directories. Fifteen of them could not keep their names: `datum.cxx`,
`edge.cxx`, `pipeline.cxx`, `process.cxx`, `process_factory.cxx`,
`scheduler.cxx`, `scheduler_factory.cxx`, `stamp.cxx`, `utils.cxx` and
`version.cxx` are all names `library/pipeline_framework` already used for
the C++ they bind, as are `adapter_data_set.cxx` and
`embedded_pipeline.cxx` in `adapters/`, `camera_from_metadata.cxx` and
`metadata_io.cxx` in `io/`, and `kwiver_applet.cxx` in `applets/`. Each
took the `_python` suffix that `library/core_types` and
`library/algorithm_framework/algo` had already established for exactly this
reason.

`python_wrappers.cxx` is the opposite case and is named by no target: seven
bindings `#include` it rather than link it, so listing it would compile it a
second time as a translation unit of its own.

### 2.19 A stale install prefix makes a compatibility shim untestable

`make install` only ever adds. The prefix therefore still held the previous
generation of the python package -- 531 files under `site-packages/kwiver`,
88 of them `.so` -- after a build that installs two files there.

That is not merely untidy. The whole point of the `kwiver` shim is that
`import kwiver.vital.types` resolves to `viame.types` through an alias
finder; with the old tree present it resolves to a real leftover `.so`
instead, and the test passes while proving nothing. Worse, the leftover and
the new module are two copies of one pybind11 module in one interpreter.
The shim was only meaningful once the prefix was purged, and it is what
`kwiver.vital.types is viame.types` being `True` now actually measures.

The same residue reaches the baselines. `install.txt` is immune by
construction -- it is built from what the install step says it placed -- but
`pipes.json` walks the prefix, and the copy in the tree lists 28 pipelines
that no build installs and that three earlier commits deleted from the
source (`ebff6e158`, `42e3f2ec5`, `bab80119e`). It was recorded on a dirty
prefix.

### 2.20 A token rename has to fire inside a dotted path too

The module table and the identifier table in
`design/scripts/rename_python_modules.py` shared a lookbehind. `(?<![\w.])`
is right for the dotted table, where it stops a longer name that was already
rewritten from being rewritten again. On the identifier table it meant a
name preceded by a dot was skipped: `from viame.util import VitalPIL` was
rewritten and `from viame.util.VitalPIL import get_pil_image` was not.

Eight files were left importing a module that no longer existed. It did not
fail at build time -- nothing imports a python module during a build -- and
surfaced as 65 `ERROR` lines in the registry dump, two algorithms that could
no longer be introspected, and 48 pipeline regressions, all of them one
`ModuleNotFoundError`. The identifier table now uses `(?<!\w)`.

### 2.21 `.py` beside `.h` means `__pycache__` beside `.h`

Three libraries install their headers as a tree
(`install( DIRECTORY ... FILES_MATCHING PATTERN "*.h" )`). That was safe
while python lived in `python/`. It is not once `library/algorithm_framework/util`
holds `pil.py`, `entrypoint.py` and `find_python_library.py`: importing one
writes a `__pycache__` into the **source** tree, and `FILES_MATCHING` still
creates the directory at the destination even though it matches no file in
it. `baseline:install` caught it as a single new path,
`include/viame/algorithm_framework/util/__pycache__`. All three rules now
exclude it, next to the `tests` exclusion that is there for the same reason.

### 2.22 The python entry points were declared by a side channel

`python/CMakeLists.txt` had an `install_egg_info` target that ran
`setup.py egg_info` and installed the result. That `.egg-info` was the only
declaration of VIAME's entry point groups anywhere, so deleting the
directory with the rest of `python/` took `viame.python_plugins` with it:
`PythonImpl` and `PythonTheyImpl` stopped registering, and the only in-tree
exercise of entry point discovery went quiet. Nothing failed to build, and
`compare_registry.py` reported it as two algorithms simply gone.

The step is restored as `packaging/CMakeLists.txt`. `setup.py` needed the
layout it describes corrected first -- it still named `python/kwiver` as the
package root -- and `packages` is now empty on purpose: CMake installs the
package, setuptools does not, and naming a package setuptools cannot find
fails the whole step after writing every other piece of metadata.

### 2.23 A baseline tool run by hand is not the test

Three of the regressions chased during P11-T02 were the invocation, not the
tree. `viame registry-dump` without `--introspect` cannot read the defaults
of a lazily declared python algorithm, so 25 entries reported as "can no
longer be introspected" that `baseline:registry` reads perfectly well.
`viame pipe-check --all` walks `$VIAME_INSTALL` from its working directory,
so running it from the wrong one reported 28 pipelines as gone while the
ctest entry passed in 12 seconds.

The commands the tests actually run are in `tests/baseline/CMakeLists.txt`,
and `tests/baseline/README.md` did not match them: it documented
`install_manifest.py <install> --record`, which omits the required
`--prefix` and passes the install directory where the log belongs. It is
corrected.

### 2.24 The logger is the one variable its own helper cannot serve

P11-T03 gave each renamed environment variable the same rule: read the name
VIAME uses now, fall back to the one it used before, and say so once.
`viame::get_env_renamed` and `viame::environment_path_renamed` are that rule
in C++, and they can warn through the ordinary logger because `viame_util`
links `viame_logger`.

The pair the logger itself reads cannot use them. `kwiver_logger.cxx`
resolves `VIAME_LOG_LEVEL` and `KWIVER_DEFAULT_LOG_LEVEL` while the logger is
being built, and `viame_logger` cannot link `viame_util` -- that is the
dependency the other way round, and closing it would be a cycle. Warning from
inside level resolution would also mean logging before the sinks it is
configuring exist.

So that one pair stays silent, which costs little: the setup scripts fold the
old name into the new one (`VIAME_LOG_LEVEL=${VIAME_LOG_LEVEL:-${KWIVER_DEFAULT_LOG_LEVEL:-info}}`)
before anything reads either, so a sourced environment never reaches the
fallback at all. The python side has no such constraint and does warn.

An empty new name is a value rather than an absence, in both languages.
`VIAME_PIPE_INCLUDE_PATH=` is how a caller says "no extra directories", and
falling through to the old name there would search the directories it was
being asked not to.

### 2.25 OpenCV 5 broke the trainer's evaluation, and the suite cannot see it

The DIVE smoke's training leg trains successfully and then dies in the
evaluation that follows it. Sixteen epochs, loss falling 2.037 to 0.082, a
model deployed to
`deep_training/fit/runs/netharn/mhcsjpnz/deploy_netharn_mhcsjpnz_012_BRVPJJ.zip`
-- and then:

    cv2.error: OpenCV(5.0.0) .../imgproc/src/drawing_text.cpp:1430:
    (-215:Assertion failed) img.depth() == CV_8U in function 'putText'

through `detect_eval` -> `detect_predict` ->
`kwimage/structs/detections.py:draw_on` -> `boxes.py:draw_on` ->
`im_draw.py:draw_text_on_image`. The lock carries
`opencv-contrib-python-headless==5.0.0.93` and `kwimage==0.11.6`: OpenCV 5
tightened `putText` to require an 8-bit image and kwimage hands it a float
one. The same defect appears 53 times during training as a caught
`In draw_batch ex = error(...)` warning, which is why it is survivable there
and fatal in eval, where nothing catches it.

**The test suite cannot catch this.**
`viame_examples:train_netharn_cfrnn_from_viame_csv` is a CRITICAL test and it
passes, but `TRAINING_TIMEOUT = 120` with `timeout_is_success=True`: what it
asserts is that training *starts*. Sixteen epochs took about seven minutes
here, so the run the test makes never reaches the evaluation step at all. A
build whose trainer trains and then cannot evaluate is indistinguishable,
from the suite's point of view, from a working one.

It is not phase 11's doing. The whole failing call chain is inside
`site-packages`, VIAME's own code is not on it, and the renames touch
neither kwimage nor OpenCV. It is recorded here because the smoke is the
only thing in the tree that runs training far enough to see it.

**The OpenCV 5 half is fixed, by carrying upstream's own fix.** kwimage `ebaba74`, "Fix OpenCV 5
drawing and vector compatibility", adds `_cv2_put_text_compat`: try the
native call, and on a `cv2.error` naming `img.depth() == CV_8U` for a
non-uint8 image, rasterise a binary uint8 text mask and assign the colour
through it, preserving dtype, NaNs, masked arrays and inplace behaviour.
That commit is on `main` and unreleased -- the newest tag and the newest
release on PyPI are both 0.11.6, which the lock pins -- so it is carried in
`packaging/patches/apply.py` until 0.12.0 ships rather than submitted again
as a PR.

Two things about writing that patch are worth keeping, because both were got
wrong first and neither was caught by any test:

* **Where the helper goes.** Expressed as one substitution on the call line,
  the `def` lands *inside* `draw_text_on_image` and truncates it: the
  function returns `None` and loses its `return_info` branch. Tier 1 passed
  449 of 449 with it broken, because nothing in the suite draws text. It is
  two substitutions -- one to place the helper at module scope, one to change
  the call.
* **Anchors must not survive their own substitution.** `apply_one` reports a
  patch as already applied only when the old text is *absent*, so an insert
  anchored on `def _text_sizes(` -- which the replacement still ends with --
  re-inserts the helper on every build. The file grew 53 lines a run. The
  replacement now reflows that signature so the anchor is gone afterwards,
  and three consecutive runs leave the file byte-identical.

Training now survives drawing: across a second smoke run the
`img.depth() == CV_8U` assertion went from 54 occurrences to 0, `cv2.error`
to 0, and the 53 caught `draw_batch` warnings to 0, with the patch verified
in place sixteen minutes before the run started. It also got further -- 18
epochs finished rather than 16, loss 0.0765 rather than 0.0876, a model
deployed either way.

**It still does not finish, because a second defect was behind the first.**
Evaluation now gets past drawing and dies in kwcoco instead:

    harn.on_complete() -> evaluator.evaluate() -> coco_eval._init()
      kwcoco/coco_evaluator.py:389  pred_coco = pred_extra['coco_dset']
    KeyError: 'coco_dset'

`_coerce_dets` returns `(gid_to_dets, extra)` and the line above it does the
same for the truth set successfully, so the predictions come back without
that key. kwcoco 0.9.0, netharn's vendored `detect_eval`, and nothing of
VIAME's on the path. Run 1 never reached this code at all -- it mentions
`coco_evaluator` zero times against run 2's three -- so this is a defect the
OpenCV crash was **masking**, not one anything here introduced. It is 2.26.

VIAME's own OpenCV 5 break was separate and smaller: `siammask_tracker.py`
tested `cv2.__version__[0] == '4'`, which is False on 5.x, and took the
OpenCV 2/3 three-value `findContours` path, which throws. It is `found[-2]`
now, the idiom `utilities_coco.py` already used, on both `main` and `lite`.
The 33 other `[:, 0, :]` indexings of OpenCV returns were checked against
cv2 5.0.0 and are all still correct: `findContours`, `undistortPoints` and
`convertPointsToHomogeneous` return the same `(N, 1, 2)` shapes they did.


### 2.26 kwcoco's evaluator wants a key the prediction loader does not set

Uncovered by fixing 2.25: with OpenCV 5 no longer killing the trainer's
drawing, evaluation runs on and fails in kwcoco instead.

    kwcoco/coco_evaluator.py:389  pred_coco = pred_extra['coco_dset']
    KeyError: 'coco_dset'

`CocoEvaluator._coerce_dets` returns `(gid_to_dets, extra)`, and line 388
reads `true_extra['coco_dset']` for the truth set without complaint, so it is
the prediction side specifically that comes back without the key. Pinned:
`kwcoco==0.9.0`, against netharn's vendored `detect_eval`, which VIAME ships
in `library/object_detectors/netharn/`. Nothing of VIAME's own is on the call
path.

Not investigated further here: it is a different package and a different
defect from the OpenCV work, and the netharn trainer produces and deploys a
model before it happens -- what fails is the evaluation report afterwards.

Like 2.25, the suite cannot see it. `viame_examples:train_netharn_cfrnn_from_viame_csv`
asserts that training *starts* (`TRAINING_TIMEOUT = 120`,
`timeout_is_success=True`), and evaluation is eighteen epochs and several
minutes past that.

### 2.27 GFIT runs on lite, and what moved is the dependency set, not the port

The add-on pipelines had never been run on `lite`. They are not covered by
`GOLDEN` (fixture-based, no add-on pipeline in it) and their seven `ctest`
cases under `PIPELINES` are all `DISABLED` -- not for want of models, which are
installed and byte-identical to `main`, but because `tests/pipelines/cases.py`
names no GFIT stem, so `discover()` falls through to
`Case(skip="no test case defined")`. `pipes.json` covers them statically: every
process resolves (`rf_detr`, `ocv_windowed`, `netharn`, `nms`). Nothing ran them.

Eleven of the thirteen GFIT pipes are runnable. The two `seagis` variants are
blocked on both branches alike by `SC6_camera3_2024.CamCAL` and
`SC6_satelliteA_2024.CamCAL`, absent from the pack; they are the only two pipes
in the install that mention `CamCAL`. The `viame` stereo pair runs to
completion on both branches and resolves 0 tracks on both, and the `_sing`
variants exit 255 on both -- `viame.measurement.dino` on lite,
`viame.pytorch.dino_matcher` on main, the same missing module under lite's new
name. None of that is a lite regression.

Four mono pipelines were run on each branch, each in its own working directory
-- one directory per run, because a detector and a tracker both declare
`detector_writer` and sharing a directory silently overwrites the first
result (2.23's lesson, applied). All eight exited 0.

**The control first.** `detector_gfit_groups_v3` run twice on lite is
bit-identical, so the pipeline is deterministic and a difference against `main`
is signal rather than GPU noise. That control is what makes the rest meaningful,
and it has to be run before, not after, the numbers are quoted.

**Row-positional diffing said all 88 rows changed. It was wrong.** Two frames
hold a different count (9 vs 10, 10 vs 9), and one extra detection shifts every
later row against the wrong partner: positional diffing reported a 1336 px box
delta and 41 of 88 species mismatches, both artefacts of mis-pairing. Matched by
IoU instead:

| | |
|---|---|
| matched pairs | 87 |
| lite-only / main-only | 1 / 1 |
| median box delta | 0.32 px |
| 90th percentile | 2.47 px |
| worst box delta | 49.03 px, one detection, one frame |
| max confidence delta | 0.0389 |
| top-1 species differs | 6 of 87 (groups), 4 of 87 (species) |

The two unmatched detections sit at 0.1016 and 0.1214 against the detector's
`:threshold 0.10` -- threshold crossings, not appearances and disappearances.
Every species flip is a near-tie (0.294/0.301, 0.667/0.664, 0.202/0.205). Both
trackers' `track_output` match with **0** unmatched and **0** species
differences, and `utility_link_detections_gfit_v3` on shared groundtruth input
is byte-identical. Quoting the 49 px maximum alone would misrepresent a
distribution whose median is a third of a pixel.

**Two candidate causes were tested and refuted.** The image reader: `lite(core)`
and `lite(vxl)` are bit-identical, and forcing `vxl` on both branches leaves the
difference exactly unchanged, so the P3 reader swap contributes nothing. The
detector wrapper: the installed `rf_detr_detector.py` is 415 lines on both sides
and differs in 4 lines, all import renames, with **0** residual lines once module
paths are normalised.

What is left is the dependency set: opencv **5.0.0.93** contrib-headless against
**4.9.0.80**, timm 1.0.29 against 1.0.24, transformers 5.17.0 against 5.16.1,
pillow 12.3.0 against 12.1.0, torchvision `0.27.0+cu126` against
`0.27.0+78839c2`. torch, numpy and rfdetr are identical. Only the opencv move is
a decision on the record; the rest is resolution drift -- `base.in` leaves timm
unpinned and carries the same `transformers>=5.16.0,<5.18.0` range that
`add_project_python_deps.cmake:199` carries on `main`, so the two builds resolved
the same constraints on different days.

**Why it matters:** "the add-on pipelines produce the same output" is now a
measured claim rather than an assumption, and the measurement says the port did
not move them. It also says the remaining difference will not close by fixing
VIAME code, because the difference is not in VIAME code.

**How to apply:** run the control before quoting a delta; match detections by
IoU before calling a row difference a regression; and read a distribution, not
its maximum. The install also gained a `core` image reader that `main` cannot
provide -- forcing `image_reader:type=core` on `main` fails outright, its
registered impls being `add_timestamp_from_filename`, `write_disparity_maps`,
`ocv`, `ffmpeg`, `vxl`, `tiled_multifile` -- so `core` is not a name that can be
used to compare the two branches.

### 2.28 A rename is two passes, and the second one is the names

Renaming `image_ops` to `image_kernels` rewrote 118 files and still broke the
configure, because a substitution over file *contents* does not touch file
*names*. `git mv library/image_ops library/image_kernels` moved the directory
and kept every basename inside it, so `test_image_ops.cxx` survived -- while
the same sed had already rewritten `viame_discover_gtests( viame image_ops )`
to `image_kernels`, and that macro derives its source from its argument:
`set( _SOURCES test_${NAME}.cxx )`. The result was

    Cannot find source file: test_image_kernels.cxx

for a file nothing had ever been asked to create. One `find . -name
'*image_ops*'` would have named it in advance, and it found exactly one.

The second miss was the file types. The substitution ran over an `--include`
list -- `*.cxx *.h *.txx *.py *.cmake CMakeLists.txt *.json *.md` -- chosen
by thinking about where code lives, and `design/lite-file-map.tsv` is none of
those. It still pointed at `library/image_ops/` while
`lite-library-layout.md`, rewritten by the same sed, pointed at
`image_kernels`, and `check_file_map.py` exists to compare exactly those two.
The check that catches this is `grep -rI` with no `--include` at all, over
the whole tree minus `.git`, `packages/` and `library/tpl/`: it found the
`.tsv` and confirmed no `.sh`, `.yml`, `Dockerfile` or `.in` was involved.

Both are the same shape. A rename has a contents pass and a names pass, and
an exclusion list written from intuition is not an inventory.

A third, smaller trap cost a wrong conclusion rather than a broken build.
`pgrep -x verify_rename.sh` reported nothing while the script was running:
Linux truncates `comm` to 15 characters and the name is 16, so the match can
never succeed. `verify_split.sh` is exactly 15 and had matched fine an hour
earlier, which is what made the negative look meaningful. `pgrep -f` found
all three pids. Finding 2.23 was the same lesson pointed at a baseline tool:
the measurement was wrong, not the thing measured.

### 2.29 What a merge into a restructured tree gets wrong, and where it hides it

Merging 67 upstream commits into `lite` broke the build three times, and not
once where the conflicts were. The 18 conflicted files were the easy part:
almost all were rename collisions, upstream editing a file under its old
`plugins/` identity against `lite`'s renamed module paths, and they announce
themselves. The failures came from the parts git handled silently.

**Rename detection places new files by similarity, and similarity is not
meaning.** Upstream added `disparity_segment.{cxx,h}` to `plugins/core`. Git
decided they most resembled `library/file_io/` and put them there -- stereo
disparity-segment fitting, in the CSV and KW18 reader library. Nothing
conflicts, nothing warns; the file simply lands in the wrong library and
compiles there quite happily if its dependencies happen to be satisfied. What
named the right home was reading what the code does and who calls it:
`fit_disparity_segment` is called from `measure_objects_process.cxx` and
`interactive_stereo.py`, both `library/measurement/`.

**A file moved between libraries carries its export identity with it.**
`disparity_segment.h` included `viame_core_export.h` and used
`VIAME_CORE_EXPORT`, because upstream it belonged to the `viame_core` target.
Moved into `library/measurement/` it must use `viame_measurement_export.h` and
`VIAME_MEASUREMENT_EXPORT`, and the include guard moves too. The namespace,
though, does **not**: `measurement_utilities.cxx` is itself inside
`namespace viame { namespace core {` and calls `fit_disparity_segment`
unqualified, so renaming the namespace to match the directory would have
broken it. Export identity follows the target; namespace follows the callers.
They are different questions and the directory answers neither.

**A clean merge is not a safe merge.** Three `vital/` -> `viame/` include
blocks were fixed by hand because they conflicted. A fourth,
`#include <vital/types/image_container.h>` in upstream's new pybind block,
merged with no conflict at all -- upstream added it in a region `lite` had
not touched -- and broke the build after the first two fixes were in. Two
`from kwiver.vital.types import ...` lines came in the same way. The lesson is
to sweep for the whole class once, tree-wide, rather than discover it one
build at a time: `#include <vital/`, `<sprokit/`, `from kwiver.`, and the
renamed `viame.core.` / `viame.pytorch.` paths. Three of those five sweeps
found something; the compat shims under `library/compat/` and
`library/utilities/compat/` legitimately name the old paths and must be
excluded, not fixed.

**Upstream moving a helper can leave two of it.** `vital_config_update` moved
upstream from `plugins/pytorch/utilities.py` to `plugins/core/utils.py`. The
re-export merged cleanly into `library/object_detectors/base.py` while the
conflict resolution kept `lite`'s own definition below it -- an import
shadowed by a definition eleven lines of docstring longer, plus a third copy
arriving in `library/utilities/utils.py`. Diffing the bodies properly showed
the code identical and only the docstrings different; a first, cruder
extraction had reported them as differing, which would have argued for keeping
both. The keeper is the one lowest in the DAG.

**The verification that mattered was not the build.** A green build says the
merge compiles, not that it delivered anything. `nm -DC libviame.so` showing
`viame::core::fit_disparity_segment`, the four new config keys present as
strings, and ten new tests running by name -- seven `viame:disparity_segment.*`
cases among them, none disabled -- is what says upstream's work actually
arrived. Finding 2.27's GFIT tests existed too, and every one of them was
`(Disabled)`.

### 2.30 An out-of-range value can be a meaning, and a skipped test is not a passing one

Porting `rectification_alpha` looked like a one-line interpolation, and the
interpolation was right. What was wrong was the guard around it:

    alpha = std::min( 1.0, std::max( 0.0, alpha ) );

Clamping looks defensive. It is, for the top of the range -- cv2 gives the
same answer at 2.0 as at 1.0. At the bottom it is destructive, because a
negative alpha is not a small alpha: OpenCV reads it as "default scaling" and
skips the rescaling step entirely. Measured on cv2 5.0.0, alpha -1 and -0.5
both leave the rectified focal at the pre-scale value **exactly** -- 605.0 for
a rig whose focal pair is 600 and 610, 1099.510502 for 1101.74 and 1097.28 --
while alpha 0 gives 2322.09 for the same rig. Clamping -1 to 0 is not a
rounding error, it is the opposite end of the range.

It mattered because -1 is not exotic. `interactive_stereo.py` ships
`rectification_alpha: -1.0` in its dense-grid defaults, so the clamp would
have rezoomed the rectification of every interactive stereo session, quietly,
with no error anywhere.

**The golden test I wrote for the feature did not catch it.** I recorded alpha
in `{0.0, 0.5, 1.0}` -- the range I had reasoned about -- and all three passed.
What caught it was upstream's `test_dense_stereo_grid.py`, whose fixture
happens to use `rectification_alpha: -1.0`, and which had been **skipping**
itself in `lite` for the whole of its existence:

    if not hasattr(measurement, 'DenseStereoGrid'):
        pytest.skip('built without OpenCV', allow_module_level=True)

Unguarding the class put that test into service for the first time, and it
failed on its first run. A test that skips is not a test that passes, and the
ctest line looks identical either way.

That is three times in one session. GFIT's seven pipeline tests were
`(Disabled)` for want of a fixture (2.27). `test_dense_stereo_grid.py` skipped
on a missing class. And
`segment_refinement_uses_rectification_and_triangulation` was inside
`#ifdef VIAME_ENABLE_OPENCV`, so it never compiled -- which is why an
`ASSERT_TRUE` on a function that returned `false` unconditionally had never
once failed. Each of the three was hiding something real.

Two habits follow. Measure a foreign API's semantics instead of recalling
them: the linearity, the invariant principal point and the negative-alpha rule
were all established by running cv2 and reading the numbers, and the check
that the alpha=-1 focal equals the mean of the input focal pair -- for all
four rigs, both baseline orientations -- confirmed the port before it was
built. And when enabling an implementation, check whether its test is guarded
too: here the implementation and its test were behind the same `#ifdef`, so
removing one without the other would have produced a feature that works and a
suite that still says nothing about it.

### 2.31 `pipe-check` says "resolved" for an implementation nothing registers

`utility_register_frames` failed on this branch and ran on `main`. The cause
was not a removed algorithm: it was a **rename to a name that never existed**.
P3-T08's `rename_impls.py` rewrote `estimate_homography`'s `vxl` to `core` in
the stabilizer and frame-registration configs, but this branch implements that
interface once, as python, registered `ocv`. Nothing has ever answered to
`core`. The rewrite was also partial -- six `core` against three surviving
`vxl` across the seven configs, and neither name resolved -- so the three
`common_sea_lion_stabilizer_*` files, byte-identical to `main`'s and still
saying `vxl`, were broken here too.

`compute_ref_homography:core` sits on the line directly below
`homography_estimator:type` and *is* registered on both branches, which is
almost certainly what made `vxl -> core` look right.

**The baseline said this was fine.** `pipes.json` records

    "homography_estimator:type": { "impl": "core", "resolved": true }

for an implementation that does not exist. `pipe-check` reports what the
config *names*, not what the registry *has*, for a nested algorithm type, so
`baseline:pipes` passed throughout -- as did `baseline:registry`, which only
compares the set of registered names and cannot know a config asks for one
outside it. Every "registry and pipes compare clean" in this ledger is
therefore a weaker statement than it reads for nested algo keys: it means no
name that was there has gone, not that every name a pipeline asks for exists.
Closing that needs `pipe-check` to resolve each `:type` value against the
registry, which is a change to the applet, not to this branch's code.

**What actually caught it** was running the pipelines and comparing outputs
against `main` -- the thing 2.27 recommended and this ledger had not done at
scale until now. The static baseline cannot catch a name that is asked for and
never registered; only running it can.

Fixed by aliasing rather than migrating, so one pipeline file runs on both
branches: `vxl` and `core` now resolve here to the same
`EstimateHomographyOCV` that `ocv` does, the way `core_image_io` answers to
`core`, `vxl` and `ocv`. Safe because no shipped config sets an
estimator-specific key -- the `inlier_scale` and threshold keys beside those
lines belong to `compute_ref_homography:core`, a different algorithm.

The eight pipelines still do not *run* here, for an unrelated and recorded
reason: they ask for `ocv_SURF`, and every opencv-python wheel excludes the
non-free modules. Substituting `ocv_SIFT` -- registered on both branches, and
what the implementation's own error message recommends -- completes
`utility_register_frames` here with nine homographies against `main`'s nine.

## 2.32 A generated stub and a real file, installed to one path

`library/image_io/CMakeLists.txt` called `viame_create_python_init( image_io )`
and then `viame_add_python_module( ${CMAKE_CURRENT_SOURCE_DIR}/__init__.py
image_io __init__ )`. Both end in an `install( FILES )` aimed at the same
destination, and the stub won: the package installed as `# Generated by VIAME`,
22 bytes, declaring nothing. `pil` and `image_viewer` were therefore absent
from the registry of every install built since the `image_io` split on
2026-09-17, and four `golden:replay` cases failed with

    Could not find factory where attr "plugin-name" is "pil"
    for interface type "image_io"

The mechanism is a timestamp race, not install ordering.
`viame_create_python_init` writes its stub at **configure** time; the glob's
copy of the real `__init__.py` is an `add_custom_command` that runs at
**build** time and only when the source is newer than the output. The stub is
always newer, so the copy never runs.

This is documented in `cmake/viame/viame-python.cmake`. `_viame_package_init`
exists for exactly this reason and says so -- "that is how it went wrong the
first time" -- and `viame_add_python_package` calls it. The split reintroduced
the bug by calling the low-level pair directly instead. `video_io` had the
same pairing and survived it only because its real `__init__.py` happened to
be newer than the stub; `file_io` called `viame_create_python_init` beside
`viame_add_python_package`, which is the same latent hazard with the guard
bypassed. All three now use `viame_add_python_package` alone.

**What it says about the ledger.** This ran green in Tier 1 for four days.
`baseline:registry` compares the set of *registered* names and both these are
python lazy declarations, which it does not enumerate; only `golden:replay`
exercises them, and Tier 2 had not been run since the split. 2.31 said a
static baseline cannot catch a name asked for and never registered. This is
the same hole seen from the other side: a name that was *supposed* to be
registered and silently was not. Tier 1 passing is not evidence that the
python plugins exist.

## 2.33 A smaller chessboard inside a chessboard, and which colour tells you

`findChessboardCorners` was the last of the four estimators
`lite-opencv-removal.md` phase 5 names. Reproducing *where* it puts the
corners turned out to be the easy half; reproducing *when it refuses* was the
part with a real defect behind it.

The detector traces the squares of one colour, works out how they tile, and
reads the inner corners off that tiling. Ask a seven by five board for seven
by five and it is found. Ask the same board for six by five and there are
genuinely two ways to lay one out inside it, both complete, both made of real
squares with real squares all around them. OpenCV refuses all of them. A first
cut here accepted them, and that is not a cosmetic difference: nothing
downstream can tell. The caller pairs whatever comes back against a fixed set
of object points and calibrates, and a sub-grid produces a confident
calibration of the wrong rig with a small, plausible residual.

Requiring the block to be *maximal* within its own lattice -- no complete
further row or column against any side -- removes most of them. It does not
remove `(5, 3)`, and the reason is worth keeping:

    block   0 dark :  24 quads,  35 lattice corners   5x3=-     7x5=YES
    block   0 light:  12 quads,  15 lattice corners   5x3=YES   7x5=-

The light squares of a board touch the margin around it, so border following
traces them and the margin as one blob and the area filter drops it. The light
pass therefore sees only the **interior** light squares -- twelve of them --
and those form a complete, maximal five by three lattice of their own. Every
test local to that lattice passes, because as far as it goes it is a real
board. Only the rest of the picture disagrees.

So the rest of the picture is what has to be asked, and the naive form of the
question is also wrong. Stepping one place beyond an edge and looking for a
traced corner rejects *every* board, the true one included: one step beyond a
real board is its outer rim, and a rim is made of corners too.

What separates them is colour. Inside a board, every corner is where two dark
squares and two light ones meet, so both passes have a quadrilateral touching
it. On the rim only one colour is present, the other side being the margin. An
edge with both colours the whole way past it has more board beyond; an edge
without has ended. That test agrees with `cv::findChessboardCorners` on all
ten grids tried against the recorded fixture, where maximality alone left one
disagreement.

The general shape of this is the one worth carrying: a detector for a
*physical object* has to reject as well as locate, and a replacement validated
only on images that contain the thing will reproduce the locating and lose the
rejecting. There is no test for it in a recording of successful detections,
which is why `wrong_grid` -- a recording of finding nothing -- is in
`measurement_cases.py`, and why `unit:utilities:chessboard` asks for four
sub-grids by name and demands the whole board in the same breath. Refusing
everything passes the first of those perfectly.

## 2.34 A blob is a hole, half the time

`cv::SimpleBlobDetector` is the last OpenCV call in the calibration target
detector, and porting it turned on a detail of `findContours` that is easy to
read past: the detector calls it with **`RETR_LIST`**, not `RETR_EXTERNAL`.

The thresholding is `THRESH_BINARY`, so at each level the marked region is
what is **lighter** than the level, and the contours traced are that region's
borders. For a light blob on a dark ground that is the blob's own outline and
the distinction does not arise. For a **dark** blob on a light ground there is
no outline to trace: the light region is the whole background, its outer
border is the image, and the blob appears only as one of that region's
**holes**. With outer borders alone a dark blob is invisible.

Both are real inputs. The first cut here traced outer borders only, which is
what `image_kernels.find_contours` gives, and measured exactly right on the
dot grid -- 35 of 35, centres identical to cv2's to 0.0000 px -- and found
nothing at all on the chessboard, where cv2 finds twelve. Twelve is what the
golden records, because `ocv_detect_calibration_targets` is run over both
fixtures under the `dots` variant, and a dot detector pointed at a chessboard
finds its dark squares. Without that second input in the recording the gap
would have shipped, and it would have shipped as "dot targets of one polarity
silently find nothing".

The fix was already written. `contours.h` has `find_borders`, Suzuki and Abe's
border following proper -- every border, outer and hole, in OpenCV's own
order, which the file's own comment calls `RETR_CCOMP`. It had never been
bound to python because no python caller had wanted a hole before. Binding it
took twenty lines and the detector then matches cv2 on every case tried:
0.0000 px on the dot grid, the chessboard, eight drawn discs at three noise
levels, and nothing on a blank frame.

Two lessons, and the second is the one worth carrying. A port that measures
perfectly on the input in front of it can still be wrong about a whole class
of input -- the dot grid agreed to the last decimal while the detector was
missing half of what it is for. And "the C++ already does this" is worth
checking before writing anything: the capability was in the tree, one
`m.def` away, and the same was true of the float HSV conversions a commit
earlier. Both times the gap was in the binding, not the algorithm.

## 2.35 CLAHE turns a rounding difference into a visible one

`ocv_color_correction` was ported off cv2 and the port is **not** in the tree.
It is worth writing down why, because the reason is a property of the pipeline
rather than a mistake in the port, and the same shape will come up again.

Seven kernels the filter needs -- `erode`, `dilate`, `gaussian_blur`,
`box_blur`, `normalize`, `add_weighted`, `clahe` -- were bound for uint8 alone
although the C++ behind each is a template. That half is in the tree and is
the third instance of 2.34's pattern. Against cv2 on float32: erode, dilate
and add_weighted exact; gaussian_blur 3.1e-5, box_blur 1.6e-5, normalize
6.0e-8. `clahe` stays integer-only, and correctly: it static_asserts on an
integer pixel because a histogram needs discrete levels to bin into, which is
why `cv2.createCLAHE` takes 8 and 16 bit and nothing else.

With those bound, the filter ports cleanly and **thirty-seven of its
thirty-nine recorded images come out bit identical**. The two that do not are
`underwater_fusion` and `readme_example`, the two variants that run CLAHE in
L*a*b*, and they come out at **max 16, mean 1.38, with 68% of pixels moved**.

The cause is not the colour conversion. Measured separately: `to_lab` is
within 2 of OpenCV and `from_lab` within 2, and on a grey ramp the lightness
differs on 40 of 256 levels, always by one. OpenCV converts through a
fixed-point cube-root table where `image_kernels` works in double, and the two
round apart on the last count -- which `TOLERANCES` in `test_golden.py`
already records for `ocv_convert_color` at (1.0, 0.5), with the deliberate
note that reproducing the tables was considered in P7-T03 and not done because
a port more accurate than what it replaces is the better one to keep.

**CLAHE is what turns that one count into sixteen.** It is a histogram remap:
a pixel whose lightness lands one count on the other side of a bin boundary is
redistributed by a different mapping, and the difference then comes back
through `Lab2RGB` and through two `addWeighted` fusions. Measured at each
step: L differs by at most 1 before CLAHE and by **13** after it.

So the port cannot be made exact without reversing the P7-T03 decision and
reproducing OpenCV's fixed-point tables, and it cannot be accepted at a
tolerance without setting one four times the loosest max in the table
(warp/ocv at 4.0) and three times the loosest mean -- which `TOLERANCES` keys
per *implementation*, so it would blanket the eleven variants that are
currently exact, on a group whose only contract is the recording and which has
no ground truth behind it. Neither is a call to make in passing, so the filter
stays on cv2 and this note stays here.

The general point: a difference of one count is not always a difference of one
count downstream. Anything that bins, thresholds, sorts or indexes on a pixel
value -- a histogram, a watershed queue, a label -- can turn the last bit into
a visible amount, and "within one of OpenCV" is only a useful statement about
a step whose output is read as a number rather than used as a key.

## 2.36 OpenCV moved its greyscale by one bit, and our copy stayed

`image_kernels`' `rgb_to_gray` was written to be OpenCV's greyscale exactly,
and it was:

    gray = ( R*4899 + G*9617 + B*1868 + (1 << 13) ) >> 14

BT.601 at fourteen fractional bits, which is what `modules/imgproc` used
through OpenCV 4. The build ships OpenCV **5.0**, which uses fifteen:

    gray = ( R*9798 + G*19235 + B*3735 + (1 << 14) ) >> 15

and the two are not the same conversion. The extra bit does not simply double
the weights -- green gains a count and blue loses one -- so the answers differ
by one grey level on about **a quarter of a percent** of colours.

It had been invisible for two reasons, both of which are worth noticing.

The first is that the golden that checks it, `color.rgb_to_gray_matches_opencv`,
was recorded with a tolerance of **1**, which is exactly the size of the gap.
A tolerance wide enough to absorb a rounding difference is also wide enough to
absorb a version change, and the test kept passing while the thing it was
holding us to moved. A tolerance is a statement about precision; it is not a
statement that the implementation underneath is still the same one.

The second is that nothing downstream read a single grey level as a number.
The moment one did -- `ocv_optical_flow`, where the greyscale feeds a
polynomial fit and the result is scaled by 255/8 into a byte -- the quarter of
a percent became **5.9% of the output pixels moved, by up to three counts**,
with the flow itself reproduced to 7e-5 of a pixel. The port looked wrong and
the port was right; the conversion in front of it was a version out of date.

Finding the current weights took a fit rather than a reading: the shift and
the three coefficients were searched over a small range around BT.601, with
the constraint that they sum to `1 << shift` so that white stays white, and
scored against `cv2.cvtColor` on 22500 random colours. One candidate matched
on every pixel, at every shift that is a multiple of it -- 15, 16, 17 and 18
all describe the same conversion -- and fourteen does not. That is worth
keeping as a method: **when a constant has to agree with a library, fit it to
the library rather than to the paper**, because the library is the thing the
recordings were made with.

With the shift corrected the optical flow golden goes from 5.9% of pixels
moved to **one pixel in seventy thousand, by one count**, which is the byte
truncation catching a magnitude that sits within a millionth of a grey level
of the boundary, and is the tolerance `ocv_optical_flow` now carries.

## 2.37 Canny came back exactly; the circle transform's radius did not

`hough_circle` is the one detector left whose only cv2 call is an algorithm
rather than a primitive, and it is two algorithms: `cv::Canny` and
`cv::HoughCircles` under `HOUGH_GRADIENT`, which runs Canny itself. Both were
prototyped and measured before anything was written in C++, and the two
results are worth recording separately because they came out differently.

**Canny reproduced bit for bit, first try**, over a noise field and a disc, at
three threshold pairs, in both L1 and L2 gradient: not one pixel of 4800
differs from `cv2.Canny` in any of the twelve runs. The details that have to
be right are the 16-bit Sobel with a replicated border, the quantisation of
the gradient direction by comparing `|dy| << 15` against `|dx| * TG22` rather
than by an angle, and the two conditions on the push -- a candidate is only
seeded if the **previous column** was not seeded and the pixel above is not
already an edge, which is what keeps a thick ridge from seeding along its
whole length.

**The circle transform took four passes, and the last two came from making
cv2 show its work.** The accumulation was right from the start -- each edge
pixel votes along its own gradient, both ways, from `min_radius` to
`max_radius` in a 1/1024 fixed point -- and the centres were right at `dp = 1`
immediately. Everything after that was wrong in a way that took a way of
*observing* cv2 to fix, not more reading.

The observation is `maxRadius < 0`. Under `HOUGH_GRADIENT` that makes
`HoughCircles` **return its centres with radius zero**, before the radius
stage has filtered anything -- which is exactly the internal list an earlier
attempt gave up for want of. With it, two rules could be fitted rather than
guessed:

* the peak test is **asymmetric**: strictly greater than the left neighbour
  and the one above, greater *or equal* against the right and below. Sixteen
  combinations were scored and this one wins by a factor of eight;
* the sweep **skips the first cell of each axis and keeps the last**. OpenCV
  walks its padded accumulator from index 1 to one before the end, and since
  its padding is all at the far end, that asymmetry falls out. Getting this
  wrong the obvious way -- skipping both ends -- loses real centres.

With those two, the centre lists are **identical over 35 configurations**,
five scenes by seven `(dp, param2)` pairs, `dp` from 1.0 to 3.0, odd image
sizes included. The ranked order matches too, which means the accumulator
values agree and not merely their maxima.

The radius is a **histogram**, not the sorted-distance walk the old source
describes: ten bins per `dr`, swept from the top a window of ten bins at a
time, keeping the window whose count weighted against its own radius is best.
That is why every radius cv2 returns is a multiple of `dp/20`. The outer
loop's own decrement -- which fires *after* the inner window loop has already
walked the index back -- is worth 0.4 of a pixel on its own.

**What is left is the output order, and only the order.** On the recorded
fixture with the shipped configuration the port finds the same four circles
with the same four radii; `(47.5, 46.5, 12.7)` and `(21.5, 21.5, 8.4)` come
back the other way round. Across scenes the accepted **set** is identical
every time and the order differs in chunks -- the first few entries follow the
accumulator ranking and then it scrambles. That looked like a parallel
collection until it was tested: the order is stable across three runs at 1, 2,
4, 8 and 16 threads, so it is deterministic and simply a rule not yet found.
It matters because `min_dist` de-duplication keeps the first of a cluster, so
order decides which survives.

**And a second obstacle that has nothing to do with Hough.** The detector
blurs with `cv2.GaussianBlur(gray, (7,7), 1.5)` before the transform, and
`image_kernels.gaussian_blur` does not reproduce that. It reproduces it
*exactly* when sigma is zero -- OpenCV's small-kernel table is dyadic, 1/32
and 7/64, so both sides compute it without rounding -- but for an **explicit
sigma** it differs by one count on about **20% of pixels**, because
`cv::GaussianBlur` on an 8-bit image converts the kernel to fixed point and
filters in integers where this filters in double. Same family as the L*a*b*
tables and `ocv_convert_color`'s recorded tolerance. Fed cv2's own blurred
image the port's circle *set* is exact; fed its own, one circle moves a pixel.

So `hough_circle` needs two things, both now named: the ordering rule, and a
decision about the 8-bit fixed-point filter path. Neither is "the algorithm is
wrong", which is where this started.

## 2.38 SGBM: everything around the aggregation reproduced, the aggregation did not

The disparity cluster is the largest single prize left -- one algorithm,
`cv::StereoSGBM`, is the only cv2 call in `netharn/disparity.py` and
`tools/disparity.py` and the matcher behind `ocv_stereo_disparity` -- so it
was prototyped the same way the optical flow was. It did not come out the
same way, and the shape of the failure is worth having written down.

**What reproduced exactly, and how far that goes.** On a **one row** image
with `P1 = 1` and `P2 = 2` -- where the smoothness term is almost nothing and
the answer is essentially the cost's own minimum -- the port is identical to
`cv2.StereoSGBM` across every width tried, subpixel and all. That is a strong
statement about a lot of machinery at once:

* the Birchfield-Tomasi cost, including its two "channels" -- a Sobel-x
  clipped through a table of `min(max(k, -ftzero), ftzero) + ftzero` with
  `ftzero = max(preFilterCap, 15) | 1`, and the raw row -- and the half-sample
  extremes `min(v, (v+vleft)/2, (v+vright)/2)` on both sides, with the second
  channel's contribution shifted right by two;
* the first and last column of **both** channels being forced to the table's
  zero entry;
* the SAD window as a box sum whose borders replicate;
* the winner-take-all with its uniqueness test, the quadratic subpixel
  interpolation -- `denom2 = max(S[d-1] + S[d+1] - 2 S[d], 1)` and a **C
  truncating** division, not a floor -- the left-right consistency check
  against a second disparity map built in the same backward sweep, and the
  three by three median the whole thing finishes with.

**What did not.** Over a sweep of three heights, five widths, two block sizes
and three penalty pairs, 7.8% of pixels disagree, and where they disagree it
is usually by a sixteenth or two but sometimes by whole pixels, on the
neighbourhoods where the cost is ambiguous enough for a small difference in
the accumulated path to pick the other minimum.

Two statements about *where*, and the second one is a correction of the
first, which is why both are here:

* the first reading was that the aggregation drifts only once `P2` is much
  larger than `P1`. That came from testing one row, which exercises only the
  direction along the row -- the three that read the row above are reading a
  cleared buffer;
* measured again across heights: **row 0 is exact at `P1 = 1, P2 = 2` every
  time**, and the differences appear in the later rows. But not uniformly --
  four rows of one width is exact and three rows of the same width is not --
  so "it drifts with height" is as far as the evidence goes. With `P2` much
  larger than `P1` the first row disagrees too, by a sixteenth or so, which
  is a second and smaller thing.

Three things were ruled out along the way and are worth not re-testing: the
direction count, since removing the fifth backward direction makes it three
times worse; the disparity-edge convention, since padding the recursion's
`d-1` and `d+1` with `SHRT_MAX`, with the edge value or with `minLr + P2` all
give the same answer; and which of `min L'` or `min L' + P2` is subtracted,
since the difference is constant in `d` and cancels.

A two-column image disagrees as well and **no** rule in that family
reproduces cv2 on it at all, which says the very narrow case takes a
different path and is the wrong place to start. Start instead from two rows
of a width where one row is exact, where exactly one step of the vertical
recursion separates a right answer from a wrong one.

**A quirk was recorded here and it is not real.** The claim was that the
vertical half of the SAD box skips its update for the last `SADWindowSize/2`
rows, because the row it adds is guarded by `if (k < height)` while the row it
indexes is `min(k, height-1)` -- so that a port replicating the bottom border
would be wrong on every image. That was inferred from a partial reading. The
source says otherwise: in OpenCV 5.x's `modules/stereo/src/stereosgbm.cpp` the
`if( k < height )` block closes at line 644 and **line 645 is an `else`** which
still updates the cost, `C[x] = Cprev[x] + hsumAdd[x] - hsumSub[x]`, from the
clamped `hsumAdd`. That is replication, which is what the clamp always
suggested.

Checked a second way: the running form OpenCV uses -- with `scale = SH2 + 1`
on the first row and `hsumSub` clamped at `max(y - SH2 - 1, 0)` -- reproduces
a box sum with both borders replicated exactly, which is what the prototype's
`_box_sum` already computes. So this is not where the disagreement is, and the
next attempt should not "fix" the bottom rows into staleness. An empirical
confirmation on a synthetic pair was attempted and the fixture was wrong, so
the evidence here is the source rather than a measurement.

Still not landed. A later attempt narrowed it a long way, disproved this
entry's own anchor claim and one hypothesis of its own, and is recorded below
2.38's original text so the two readings stay visible.

### What the second attempt established

**This entry's anchor claim is false.** "On a one row image the port is
identical to `cv2.StereoSGBM` across every width tried" -- it is not. One row,
width 40, `blockSize` 1: **10 of 40** pixels differ. Width 64, `blockSize` 3:
3 of 64. Meanwhile **five identical rows at `blockSize` 1 are exact**, 0 of 200.
So the failure was never "one row right, more rows wrong"; it tracks width and
block size, and the row framing sent the first attempt at the vertical
recursion for nothing.

**The aggregation is not where it goes wrong.** A second implementation was
written as a straight transliteration of the scalar path in 5.x's
`modules/stereo/src/stereosgbm.cpp`, lines 690 to 960 -- every buffer index,
the `MAX_COST` padding, `minL` starting at `MAX_COST`, the `short` store and
the single saturation of `S`. It agrees with the first prototype **exactly**,
including the final backward sweep that the two implement differently. Two
independently written selections agreeing says the disagreement is in what they
share.

**Four suspects eliminated, with evidence rather than reasoning:**

* the 3 by 3 median is identical to `cv2.medianBlur` -- 0 of 685 values over
  three shapes, including negative disparities;
* the SAD box is not it: at `blockSize` 1, where the box sum is the identity,
  the disagreement is **worse** (32 of 240, row 0 included);
* the aliasing, the ends and the integer types all match the source line by
  line, as above;
* **SIMD dispatch is not it.** cv2 here dispatches AVX2 and AVX512_SKX, so it
  runs its vector path and a port naturally reproduces the scalar one, which
  was a good hypothesis. Run again under
  `OPENCV_CPU_DISABLE=AVX512_SKX,AVX2,FP16,AVX,SSE4_2,SSE4_1`, cv2 gives
  **byte-identical** output -- 30 of 1120 differing either way. Not the cause,
  and worth not re-testing.

**Where it actually is.** Of 30 differing pixels, 9 have a **tied** minimum in
`S` and 21 have a unique one, so `S` itself differs and argmin tie-breaking is
at most a third of it. With the median, the box sum, the aggregation and SIMD
out, what `S` is built from that remains is the **Birchfield-Tomasi cost** --
which this entry lists among the things that "reproduced exactly". That claim
rests on the same one-row test that has now been shown false.

### Found: the border value, and it was one table index

Comparing the cost against `calcPixelCostBT` rather than comparing disparity
maps found it immediately, and it is one index.

OpenCV's clip table is reached through `getClipTab()`, which returns
**`clipTab + TAB_OFS`** -- the pointer is already offset. So inside
`calcPixelCostBT`, `tab[0]` means `clipTab[TAB_OFS]`, the entry for a
difference of zero, which is **`ftzero`**. The port built the same table
unoffset and indexed it as `tab[value + TAB_OFS]`, which is right for the
Sobel, and then wrote the first and last column as `tab[0]` -- the entry for a
difference of -1024, which clamps to `-ftzero` and comes out **0**.

So every row's first and last column, in both channels, was 0 where OpenCV has
15. This entry had listed "the first and last column of **both** channels being
forced to the table's zero entry" among the things that reproduced exactly. It
was the table's *first* entry, not its zero entry, and the two are not the same
once the pointer is offset.

That single value is the whole of the 7.8%. With it corrected:

* **0 of 151200 pixels** differ over 441 configurations -- seven heights from 1
  to 20, four widths, two disparity counts, three block sizes and three penalty
  pairs;
* **0 of 1120** over the one-row sweep that first exposed it, `D` 8 to 32 by
  width 40 to 72.

It also explains why the failure looked like it tracked rows: a border column
is a larger fraction of a narrow image, and the aggregation carries the error
inward from both ends, so the pattern moved with width and block size and only
looked like it moved with height.

### Closed: the uniqueness ratio, and the source does not explain it

`uniquenessRatio` is now exact too, and the fix is one term. cv2 subtracts
**`minLr` alone** from the path cost where the port subtracted
`delta = minLr + P2`:

    L = C + min( Lr[d], Lr[d-1] + P1, Lr[d+1] + P1, minLr + P2 ) - minLr

The two differ by a uniform `P2` in every `Lr`, which is a fixed point of the
recursion -- offset the buffer and the next step reproduces the offset -- so `S`
comes out `n * P2` higher, where `n` is the direction count. That offset is
invisible to the argmin and to the subpixel fit, both of which are
offset-invariant, and visible **only** to the uniqueness ratio, whose test is a
ratio and not a difference. Which is why everything agreed until a non-zero
ratio was tried.

The tell was the floor: the port's `S` bottomed out at exactly **-1440**, which
is `5 * P2` at `P2 = 288` and five directions, and every per-pixel `minS` was
negative. On negative values `Sp[d]*(100-r) < minS*100` can never fire, in
either implementation -- so cv2's `S` had to be non-negative, and the offset had
to be exactly the floor.

Validated over **714240 pixels, 0 differing**, across 1440 configurations:
`MODE_SGBM` and `MODE_HH`, heights 1 to 20, two disparity counts, three block
sizes, uniqueness 0/5/10/20, `disp12MaxDiff` 0/1/5 and `preFilterCap` 0/31.
Both modes matter -- `tools/disparity.py` and `netharn/disparity.py` both pass
`uniquenessRatio=10`, so this was never optional.

**The source says otherwise, and that is unresolved.** In both the 5.x branch
and the **5.0.0 tag**, scalar and SIMD alike, the line is
`... std::min(..., delta0))) - delta0` with `delta0 = P2 + *getMinLr(...)`, and
`minLr` is written as `min` over `d` of that same `L`. Read as written, that is
the port's original form, which is wrong against the installed binary on every
non-zero uniqueness ratio. The likely explanation is that the wheel --
`opencv_contrib_python_headless-5.0.0.93` -- is not built from the 5.0.0 tag,
but that is a guess and it is recorded as one.

What this means for a port is unambiguous even so: the goldens are recordings of
**this** build, so this build is the contract, and the measurement beats the
listing. Worth a comment in the kernel saying so, because the code will read
as though it disagrees with OpenCV's published source.

### Previously out: the uniqueness ratio

`uniquenessRatio` is the one parameter still wrong, and it was invisible until
now because at 0 the test `Sp[d]*(100 - r) < minS*100` can never fire, so every
earlier sweep ran with it disabled. At 5 and 15, 108 of 162 configurations
differ -- though only slightly: on one frame cv2 invalidates **6** pixels the
port keeps, and the other 34 differences are those six spreading through the
3 by 3 median.

`S` here is negative, and on negative values that test cannot fire in either
implementation -- so cv2's `S` must differ from the port's by an offset which is
**constant in d**. Such an offset is invisible to argmin and to the subpixel
fit, both of which are offset-invariant, and visible only to the uniqueness
ratio. That is why everything else agrees.

The offset was measured rather than guessed, by bisecting the `uniquenessRatio`
at which each pixel first becomes invalid and solving the inequality back. It
is **not constant**: pixel (0,16) needs an offset in (2593, 2963], pixel (0,17)
one in (1092, 1098], and the ranges do not overlap. Across 320 pixels the
values cluster near 1100 to 1700 with outliers, which brackets `5 * P2` (1440
here, five directions) without settling on it. A per-pixel offset constant in d
is what the recursion's `- delta` subtraction removes, so the shape of the
answer is that cv2 keeps some accumulated path minimum the port discards, or
discards one it keeps -- on a source reading that plainly subtracts
`P2 + minLr` at line 919.

Also eliminated, each by measurement: the 3 by 3 median (identical to
`cv2.medianBlur` over 685 values), the SAD box (`blockSize` 1 was worse), and
the aggregation (an independent transliteration agrees with the prototype
exactly).

**One earlier elimination was overstated.** `OPENCV_CPU_DISABLE` was reported
above as ruling out SIMD; it rules out the *dispatched* paths only. OpenCV
answered that attempt with "Trying to disable baseline CPU feature: 'SSE3'.
This has very limited effect", so the baseline SSE2 vector path kept running
and was never tested. It remains a live candidate for the uniqueness gap -- a
reduce-min over vector lanes is exactly the kind of thing that would give a
`minS` differing from the scalar loop's -- though `Da` equals `D` at the
disparity counts tested, so there are no padding lanes to blame.

**The aggregation's aliasing is confirmed correct** against the source rather
than inferred. For each pixel the four accumulated directions read
`getLr(lrID, x - dx)` -- the **current** row's buffer, slot 0 -- and
`getLr(1 - lrID, x - 1, 1)`, `getLr(1 - lrID, x, 2)`,
`getLr(1 - lrID, x + 1, 3)` -- the **previous** row's, slots 1 to 3. The
prototype already does exactly this. So does its handling of the ends: nothing
ever writes index -1 or index `width1`, `clearLr()` runs once per pass rather
than per row, and those entries therefore stay zero for the whole pass, which
is what the prototype's fresh zeros give.

Three more details were checked against the source and are already right in the
prototype: `minL` starts at `MAX_COST` rather than at the first value; `Lr` is
stored through a C cast to `short` while `S` accumulates the unwrapped `int`
and saturates once, which is the prototype's "sum the four and then saturate";
and `L` is provably bounded to `[C - P2, C]`, so the cast can never wrap and
is not a candidate.

What remains is therefore **not** the cost, **not** the aliasing, **not** the
boundaries and **not** the integer types. The next attempt starts with the
authoritative source in hand -- `modules/stereo/src/stereosgbm.cpp` on the 5.x
branch, the scalar path at lines 690 to 800 -- and should diff a single pixel's
four `L` values against it rather than compare disparity maps.

## 2.39 The same performance bug three times, and it was never the arithmetic

Three separate kernels written in this phase turned out to be several times
slower than the OpenCV call they replaced, and all three times the first
explanation reached for was vectorisation -- OpenCV sweeps a window eight or
sixteen pixels at a time and these sweep it one. That explanation was wrong
every time, or rather it was the *last* few times' worth of the gap and not
the first. What the profile actually said:

* the Farneback pyramid's Gaussian: **1.9 s** of a 1080p frame pair;
* `min_eigen_value`, which is the whole of Shi-Tomasi corner detection:
  **0.219 s** of the 0.245 the detector took;
* building the Lucas-Kanade pyramid: **0.085 s** of the tracker's 0.111,
  which left the 21 by 21 window loops -- the part that looks expensive, and
  the part SIMD would help -- accounting for 0.03.

The common cause is `filter_2d` and the shape of code around it:

**A square pass over a separable kernel.** `separable_kernel` builds the outer
product and `filter_2d` sweeps it, so an N by N kernel costs N^2 weighted
samples a pixel where two passes cost 2N. At the seventeen taps the coarsest
pyramid level asks for, that is 289 against 34.

**A border rule resolved per tap.** `sample_with_border` switches on the
border mode on every tap of every pixel, and for all but a rim of the kernel's
own radius the answer is "inside". Eighteen dispatched calls a pixel for two
Sobel derivatives; some fifty million a frame pair for a four level pyramid.

Both are fixed now, in the general place rather than in each caller:
`filter_2d` splits the inside from the rim, and `separable_filter` does the
two passes for `gaussian_blur` and `box_blur`. A 1080p Gaussian at seventeen
taps went from **1.871 s to 0.146**, at seven taps from 0.355 to 0.069, and
the corner detector from 0.245 to 0.102.

Two things worth taking from it beyond the numbers.

The first is that **both fixes are arithmetic-preserving, and that was
checked rather than assumed.** Splitting the rim off visits the taps in the
same order, so it is exact by construction. Going separable is not: the square
pass multiplies the two weights together before touching the pixel and two
passes do not, and floating point multiplication is not associative. So it was
measured -- three image sizes, four kernel widths, five border modes including
`CONSTANT`, a three plane byte image and a float one -- and it is identical in
all sixty. The optimised tracker was checked the same way, not against cv2 but
against the **previous build of itself**, by checking the committed headers
back out and diffing the output: byte for byte the same over twenty-six
configurations.

The second is the ordering. Each of these was found by timing the parts, and
each time the part that was slow was not the part that looked slow. The window
loops in Lucas-Kanade are the obvious suspect, they are what OpenCV spends its
intrinsics on, and they were a quarter of the cost.

**And then "what is left is vectorisation" turned out to be wrong too**, which
is the last and best part of the lesson. Two things had never been controlled
for:

* cv2's build reports `Parallel framework: pthreads` and its tracker
  parallelises over points. On sixteen cores it takes 0.0066 s; held to one
  thread it takes **0.0211**. A factor of 3.2 of the remaining gap was cv2
  using the other fifteen cores, not cv2 using wider registers;
* cv2 dispatches to AVX2 and AVX512 at runtime where this tree builds for the
  x86-64 baseline -- and that makes almost no difference to *us*, because
  `-march=native` moves the corner measure by 9% and makes the tracker
  slower, and `-ffast-math` on top changes nothing. GCC is not vectorising
  these loops whatever it is permitted to use.

At equal optimisation and equal thread count the gap is about three times, and
the cheapest way to close it is the **parallel sweep, not the intrinsics** --
each point is independent of every other, so it stays deterministic.

**Threading it then found a fourth instance of the same bug**, which is why
this note keeps growing. Sixteen cores bought 1.17 times, because the pyramid
build was serial and most of the cost; timing inside it put `pyr_down` at the
top; and `pyr_down` was slow for the same reason as everything else here -- it
reached its pixels through `image_of::operator()`. That one is the most
instructive of the four, because the fix was not to write vector code but to
stop preventing it: the loop is integer, a fixed stride apart, with no
associativity question, so the compiler widened it by itself the moment the
accessor was gone. 0.0052 s to 0.0018.

Which sharpens the rule. **An accessor that costs three multiplications does
not just cost three multiplications** -- it hides the access pattern, and a
loop whose pattern the compiler cannot see is a loop it will not vectorise.
Every hand-written intrinsic considered for these kernels would have been
competing against auto-vectorisation that was being suppressed a line above. Which is
the ordering lesson twice over: the explanation that sounds most like real
engineering was, both times, the one that had not been measured. The rule that
would have saved all of it is to compare like with like first -- same `-O`,
same thread count, same instruction set -- and only then ask what the code is
doing.

## 2.40 A test that compared nothing to nothing, and passed

The `stereo_algos` port was checked the right way -- the old cv2 file was
pulled out of git, imported beside the new one, and both run over the same
synthetic frames, comparing detections. It reported **30 frames of 30
identical** and it was worthless: the shipped shape filter wants at least 800
pixels, an aspect ratio between 3.5 and 7.5, and twelve pixels of clearance
from the edge, and the synthetic blobs were about 120 pixels. Both
implementations returned nothing, and nothing equals nothing.

The tell was there to be read and nearly was not: a comparison that passes
*first time, everywhere*, on a port that swapped seven different OpenCV calls,
should not be believed. Printing the count of detections the **reference**
produced -- not just the agreement -- is one extra line, and it turned "30 of
30" into "0 detections compared".

With a target the filter actually accepts, the comparison found a real
difference on 12 of 20 frames, traced to the structuring element below. So the
bad test was not merely uninformative; it was hiding a genuine defect that the
good test found in one run.

The rule worth keeping: **an equivalence test has to show that the thing it
compares happened at all.** The test file now opens with a case whose only job
is to assert the sequence produces detections, so a future change to the
filter's defaults cannot quietly empty the other tests out.

## 2.41 `disk` is VXL's and `ellipse` is OpenCV's, and they differ on the size that matters

`image_kernels.morphology` took a shape named `disk`, and the obvious reading
of it -- that it is what `cv2.MORPH_ELLIPSE` gives -- is wrong. `disk_element`
says so in its own comment: it reproduces
`vil_structuring_element::set_to_disk`, because the pipelines it was written
for were replacing VXL. Two differences, and both bite:

* OpenCV **keeps an even size**. A request for 10 gives a 10 by 10 element
  whose anchor sits at (5, 5), one row and one column off centre. VXL's disk
  rounds down to a symmetric 9 by 9. The motion detector's default smoothing
  size is `(10, 10)`, so this is the ordinary path;
* the row extents come from `c * sqrt((r^2 - dy^2) / r^2)` passed through
  `saturate_cast<int>`, which **rounds**. Truncating instead -- again the
  obvious reading -- leaves the element one pixel narrow on most of its rows,
  which is a difference of four pixels of area at size 10 and showed up as
  tens of differing pixels on a real mask.

So `ellipse` is a new shape beside `disk` rather than a correction of it:
changing `disk` would move the VXL recordings that pin it. With `ellipse` the
element matches `cv2.getStructuringElement` at twelve sizes and an
open-then-dilate matches cv2 on twenty-four real masks, exactly.

The general point is about naming. A shape called `disk` and a shape called
`ellipse` sound like the same idea at different eccentricities; they are two
libraries' conventions, and a port that reaches for the one whose *name* fits
gets a subtly different answer. The docstring now says which is which.

## 2.42 The L*a*b* table is reproducible, and it is a float that decides it

P7-T03 declined to reproduce OpenCV's fixed-point colour tables, reasoning
that they are a precision compromise for speed and a port working in double
is the better of the two to keep. That reasoning is sound for a library and
wrong for this tree: the goldens for `ocv_enhancer` and `ocv_color_correction`
are recordings of cv2, compared at a tolerance of zero, so those two files
cannot come off cv2 until the conversion is identical rather than better.

`rgb_to_lab` is now identical, on **all 16777216 8-bit triples**. The domain
is small enough to check completely, so this is not a sample.

The shape of OpenCV's path is a gamma table on the input byte, a fixed-point
matrix, a cube-root table, and 12- and 15-bit rounding shifts. Reconstructing
it took four wrong answers, each informative:

* The **truncated constants** print in most references -- 0.008856, 7.787,
  0.137931 -- and OpenCV uses the rationals they came from, 216/24389,
  841/108 and 4/29. This changes nothing measurable, because the branch they
  guard covers 18 of 3072 entries, but it is the arithmetic OpenCV does.
* The cube-root table's **argument is a float**. Computed in double the
  conversion differs from cv2 on 1671 triples; the argument rounded to float
  first, on none in the prototype.
* The cube root itself is **not a correctly rounded one**. Two entries sit a
  ten-thousandth above a rounding tie -- 9454.500194 and 37088.500396 -- and
  OpenCV rounds them down where arithmetic rounds them up. Only index 49 is
  reachable, and that single entry moved 17645 triples. It is pinned as data,
  with the measurement in the comment, because deriving it would mean
  reproducing OpenCV's cube root.
* The prototype agreed with cv2 and the C++ did not, on the same inputs: the
  prototype had run under the install's **cv2 5.0.0** and the C++ check under
  the system's **4.12.0**, whose tables differ. The recordings name the
  install they were taken in, so 5.0.0 is the contract. A cross-version
  difference in a fixed-point table is worth knowing about: it means "matches
  OpenCV" is a statement about a version.

The inverse is exact too, and it took a different route to get there.

`cv::cvtColor`'s 8-bit Lab-to-RGB is **a separate implementation from its own
float path**, not that path rounded: cv2's float answer, rounded to a byte,
disagrees with cv2's 8-bit answer by a count on 2.8% of triples and by two on
0.001%. Reverse-engineering it the way the forward was done would have been
several hours, so OpenCV's source was read instead -- it is Apache-2.0 and
public, and reading the implementation of a dependency is cheaper than
inferring it. The prototype was then exact on all 16777216 triples first try.

The parts worth knowing, because none of them is guessable:

* One table per L holds **both y and f(y)**, built in float -- `i * 100 *
  16384` passes 2^24 before L reaches 3, so that rounding is part of the
  table, not an artifact.
* a and b are divided by 500 and 200 by **reciprocal multiplication**, and the
  b one carries a `+1` that is OpenCV's and not a transcription slip.
* f is inverted through a table spanning every value f(x) and f(z) can reach,
  biased by -8145 so a negative index works. Its integer divisions
  **truncate toward zero over a negative range**, so they are not floors.
* The sRGB transfer is a plain 4096-entry table whose entries are already
  0..255, so the gamma and the quantisation to a byte are one lookup.

The float path was reproduced first, before the source was read, and is worth
recording even though it turned out to be the wrong target: OpenCV's float
inverse gamma is a **natural cubic spline on 1024 knots**, matched to 1.8e-07,
with its last interval continuing linearly past the final knot. That is what a
float conversion needs, and it is not what the 8-bit one uses.

CLAHE went exact in the same sitting, and for a reason worth recording
separately: **two things had to change together.** OpenCV scales the
cumulative histogram in float, and computes the bilinear blend in float from
`x * (1/tileWidth) - 0.5f` grouped across-then-down; and it rounds with
`saturate_cast`, which is half to even, where this rounded half away from
zero. Either one left in double or rounded the other way and tens of pixels in
a frame come out a count off -- which is exactly the size of gap a tolerance
of 1 absorbs without anyone choosing to. 192 configurations now agree exactly,
over eight shapes including ones that do not divide by their tile grid, clip
limits from 0 to 40, and grids from 1 by 1 to 8 by 8.

That leaves the two colour files short of portable, but for a different
reason than before -- see 2.44. `ocv_enhancer` also still needs
`fastNlMeansDenoisingColored`, which does not exist here at all and is a real
algorithm rather than a table.

## 2.43 A recording of the replacement is not a recording of what it replaced

`ocv_convert_color`'s `rgb_to_lab` and `lab_to_rgb` goldens are, bit for bit,
what the real-valued formula produced -- not what OpenCV produced. They were
added by the commit that did the port, so they captured the port's own output.
With both conversions now identical to cv2 the recordings are the only thing
that disagrees, which is how it was noticed: six of the eight recorded pairs
went exact and these two went from passing to still passing at max 1. On the
recorded fixture the filter's output is identical to cv2 and the recording is
a count away from both.

The tolerance hid it. `(1.0, 0.5)` was justified in a comment describing a
difference in the opposite direction -- OpenCV's fixed point against our
double -- and a tolerance of 1 admits both stories, so nothing ever had to
choose between them. This is the same shape as `rgb_to_gray` being a version
behind under a tolerance of exactly 1.

Two things came out of it. The C++ recordings in
`tests/golden/image_kernels/opencv.json` **are** cv2's, and they print their
own margin; 34 of the 60 were never approaching their tolerance, so 28 came
down to what they actually achieve. With the inverse and CLAHE exact as well,
**48 of the 60 are now held to the byte where 23 were.** The five left are the
float geometry ones -- `remap_wave`, the two `warp_perspective`,
`warp_affine_rotate`, `match_ncc` -- where shaving the headroom off an
interpolating path buys a brittle test rather than a contract. `lab_to_rgb`
came down to exact once the integer inverse landed, making four of the colour
cases exact where none was.

The Python side needs a re-record, not a tightening, and that is left for a
decision: the value to record is already known to be right over the whole
input domain, but replacing a recording is a change to a contract.


## 2.44 Float accumulation order, which is not a table and cannot be tabulated

With both L*a*b* conversions and CLAHE exact, `ocv_color_correction` looked
clear: it uses no denoising, and every call left in it had a replacement. It is
not clear, and the reason is worth stating because it is a different *kind* of
obstacle from the tables and it applies to any port of this shape.

Three of its steps agree with cv2 only to within a few float32 ULP:

| step | agreement with cv2 |
| --- | --- |
| `GaussianBlur` on a float image, sigma given | max 4.6e-05 on values to 255 |
| `normalize` NORM_MINMAX on float32 | max 1.5e-05 |
| `exp` on float32 against `np.exp` | max 3.8e-06, on 40% of values |

The blur one is the instructive case, **and the conclusion this finding
originally drew from it was wrong.** It read: a separable pass written in
float32, in tap order, with OpenCV's own kernel differs by the same 4.6e-05,
so the gap is OpenCV's vectorised accumulation order, a property of its SIMD
structure, and "nothing short of reproducing that structure reproduces the
number."

The first half is right and the second half gave up one step too early.
Reproducing that structure is about forty lines, because the structure is
three associations rather than a vector width, and all three are readable in
`filter.simd.hpp`:

* **across, size above five** (`RowVec_32f`): the first tap is a plain
  multiply and the rest accumulate **in tap order** with one fused
  multiply-add each. Tap order was right.
* **across, size three or five** (`SymmRowSmallVec_32f`): symmetric pairs,
  innermost first, and the innermost term is *not* fused --
  `fma( s2 + s-2, k2, fma( s0, k0, ( s-1 + s1 ) * k1 ) )`.
* **down** (`SymmColumnVec_32f`): the centre tap first, then **each symmetric
  pair summed before one fused multiply-add**. This is the one that makes tap
  order wrong, and it is the whole of the 4.6e-05.

The fused multiply-add is as load bearing as the association. GCC's default is
`-ffp-contract=fast`, so `v_muladd` and even a plain
`v_add( acc, v_mul( x, k ) )` become single `fnmadd`/`fmadd` instructions in
cv2's build, and an implementation that rounds the product separately cannot
match. See 2.56, where the same thing accounted for the last 1758 triples of
`HSV2RGB`.

With all three, `gaussian_blur` on a float image is **identical to cv2** --
zero, not a few ULP -- on every image whose width is a multiple of the float
lane count, which is 8 with AVX2, over 420 configurations of six images, ten
sizes and seven sigmas. What is left is the same remainder as 2.56's: the last
`width % lanes` columns take OpenCV's scalar loop, which is a fourth
association, and differ by **1.19e-07** rather than 4.6e-05. A 7-pixel-wide
image is all remainder and differs everywhere.

So the honest form of the original claim is much narrower: *the last few
columns of a row whose width is not a multiple of the vector width cannot be
reproduced without baking that width in.* Everything else can. The two lessons
are that a float gap is worth reading the SIMD source over rather than
attributing to "accumulation order", and that "I wrote it in float32 in tap
order and got the same gap" is evidence about one association, not about all
of them.

`normalize` went the same way, and its cause was not association at all.
`cv::normalize` hands `convertTo` a **scale and a shift** -- `value * scale +
shift`, with `scale` a reciprocal multiply rather than a division -- where this
interpolated between the two ends, and `saturate_cast` rounds **half to
even**. Writing it in OpenCV's form and rounding half to even makes it exact
for uint8, uint16 **and float32**, where the recorded gap had been 1.5e-05.
That is the third kernel in this file to have been rounding half away from zero
where OpenCV rounds half to even; see 2.57.

`exp` on float32 is the one left, and it does not matter: the only caller,
`ocv_color_correction`, replays at zero tolerance without it.

### The uint16 call that is not refused

Measuring the above turned up something independent of this file. `normalize`
on a uint16 array returns **float32**, and the same is true of every
`for_both_pixel_types` binding -- `gaussian_blur`, `box_blur`, `add_weighted`,
`erode`, `dilate` and the rest.

The no-`forcecast` decision is not as strong as it reads. `array_of< T >` is
`py::array_t< T, py::array::c_style >`, so `forcecast` really is off -- but
numpy still performs the casts it considers **safe** without it. uint16 to
uint8 is unsafe and is refused, which is what the decision was for; uint16 to
float32 is safe, so the float overload takes it and the result comes back a
different dtype than it went in. float64 is refused for the same reason uint8
is, being a narrowing cast.

The exposure is latent rather than live: the golden framework asserts
`str(actual.dtype) == str(expected.dtype)` before it compares any value, and
the suite is green, so no recorded path is silently changing type. What is
missing is the refusal, not a correct answer -- a 16-bit caller gets a working
float32 result instead of an error telling it to pick a binding. `clahe`,
`filter_2d`, `remap`, `resize` and the warps already bind uint16 explicitly, so
the fix for any given kernel is to add the overload rather than to argue about
casts.

None of this matters while the chain stays in float. It matters because the
chain ends in a byte: a difference of 4.6e-05 flips a rounded byte only when
the value sits that close to a boundary, which is rare -- and the recording is
compared at a tolerance of exactly zero, so rare is still a failure.

So the decision in front of `ocv_color_correction` is not an implementation
one. Either it carries a tolerance the way `ocv_optical_flow` already does --
`(1.0, 0.001)`, for this same class of reason -- or it stays on cv2. That is a
contract question, and it is recorded rather than answered here. What should
*not* happen is the port landing with a tolerance of 1 quietly attached, which
is how 2.43 came about.
## 2.45 The 8-bit Gaussian's kernel is built from a running total

`cv::GaussianBlur` on an 8-bit image does not filter in floating point. It
converts the kernel to Q8.8 and runs two integer passes -- `ufixedpoint16`
across, `ufixedpoint32` down -- and `gaussian_blur` agreed with it only where
the kernel is dyadic, which the sigma-derived small kernels are. For any
explicit sigma it was a count out on about a fifth of the pixels. That was the
second of finding 2.37's two named obstacles, and it is now closed: identical
over **947 configurations**, seven kernel sizes by nine sigmas by five shapes,
uniform and random and three-channel.

The structure came from reading OpenCV's source, as 2.42's inverse did. The
arithmetic is: the row pass accumulates `kernel * pixel` in a **uint16**, so
both the products and the sums saturate at 0xFFFF -- 256 times 255 only just
fits; the column pass multiplies two Q8.8 values into Q16.16 in a uint32; and
the byte comes off the top with a half added.

The part no amount of reading the *algorithm* would give is how the kernel is
normalised, and it is the whole difference. Rounding each tap independently
does not sum to 256: seven taps at sigma 1.5 come to **253**, and a blur three
parts in 256 dark is three counts dark at the top of the range. Three
candidates were measured against cv2:

| how the 256 is reached | worst | pixels out, 20 by 28 frame |
| --- | ---: | ---: |
| round each tap, no correction | 5 | 768 of 768 |
| round each tap, shortfall onto the centre | 2 | 209 |
| round each tap, shortfall by rounding loss | 1 | 126 |
| **round the running total, take differences** | **0** | **0** |

The last one is OpenCV's, and it is the only one that is right for a reason
rather than by construction: rounding the cumulative sum makes the total 256 by
definition and spreads the rounding error along the kernel instead of parking
it on one tap.

One deliberate gap. The fixed-point path is not used for a **constant** border,
because OpenCV's fixed-point row filter simply omits the taps that fall
outside -- which is a constant of zero and nothing else, where this kernel
takes the constant as an argument. A constant border keeps the double path and
the count of difference that comes with it.

With this and the `cmpAccum` ordering rule -- accumulator, then larger radius,
then smaller x, then smaller y -- both of 2.37's obstacles are named and
solved. What is left for `hough_circle` is writing Canny and the circle
transform in C++; they have only ever been prototypes.


## 2.46 Canny landed, and the two things it refuses

`cv::Canny` is reproduced bit for bit and bound as `image_kernels.canny`.
Identical to cv2 5.0.0 over **160 configurations** -- eight scenes from a
single row to 240 by 320, five threshold pairs, apertures 3 and 5, both
gradient norms. 2.37 had measured this in a prototype that was never kept;
this is the same result from a kernel that ships.

Two refusals are deliberate, and each is a place where agreeing would have
meant guessing.

**Aperture 7.** cv2 accepts it and this does not. At that size the 16 bit
gradient **saturates** -- a 7-tap Sobel reaches 326400 against a ceiling of
32767 -- and the answers part company. The useful measurement is that the
fault is not in the derivative: fed cv2's *own* `Sobel` output at aperture 7,
this suppression differs from `cv2.Canny` on 113 pixels of 2240 in L1 and 154
in L2, which are the same counts as feeding it ours. So cv2's Canny does
something else at that aperture, and since a saturated gradient is degenerate
anyway and `hough_circles` uses 3, refusing beats approximating.

**A three-plane image.** This was a live defect in the first version of the
kernel, caught by testing the refusal rather than the result.
`detail::require_planes` means "at **least** N", so `require_planes( image, 1 )`
passes a three-plane image happily and the kernel then read plane 0 and said
nothing -- where `cv::Canny` takes the strongest of the three channels per
pixel. That is the silent-wrong-answer shape the no-`forcecast` decision exists
to prevent, arriving through a different door. It now refuses, and the
message says why.

Worth noting for the next header: `edges.h` compiled at first only because
`image_kernels_python.cxx` includes `color.h` ahead of it, which is where
`require_planes` lives. It includes what it uses now.


## 2.47 The circle transform, landed -- and two wrong answers on the way

`hough_circle_detector.py` is off cv2. `image_kernels.hough_circles` is
identical to `cv2.HoughCircles` under `HOUGH_GRADIENT` over **1440
configurations** -- eight scenes including odd shapes, a 41 by 43 image,
concentric circles and an empty one; `dp` 1.0, 1.5, 2.0 and 3.0; three
`param2`, three `min_dist` and five radius ranges including the shipped
`(0, 0)`.

An earlier revision of this finding said the transform was localised but not
landed, and made two claims that were both wrong. They are corrected here
rather than deleted, because each was wrong in a way worth not repeating.

**"`dp != 1` is broken."** It is not. That came from comparing cv2 in its
`maxRadius < 0` centres-only mode, where it sweeps a much longer ray, against
our full radius range -- two different questions. `dp` 1.5, 2.0 and 3.0 all
agree exactly. A diagnostic mode is not a reference implementation.

**"The `cmpAccum` ordering rule is what is missing."** Necessary, not
sufficient, and reported as the answer before it had been tested end to end.

What actually decided it, neither of which is in the algorithm as it is
usually described:

* **The output is sorted by the wrong number if you sort by the accumulator.**
  `cmpAccum` orders by `EstimatedCircle::accum`, and OpenCV fills that field
  with `maxCount` from the **radius histogram** -- not the accumulator peak at
  the centre. Sorting by the peak gives nearly the same circles in nearly the
  same order and picks a different member of every `min_dist` cluster, which
  is precisely the symptom the earlier revision described and could not place.
* **The whole transform runs in single precision.** `idp`, the gradient
  magnitude, the vote steps, the centres, the radii and the overlap test are
  all float. In double it agrees on clean scenes and parts company in the tail
  of noisy ones, which is why five scenes can pass and the sixth not.

**The radius conventions cost seven applet tests.** The shipped pipeline sets
`min_radius` and `max_radius` to **0**, and in cv2 a non-positive maximum
means the larger image extent rather than no radii at all. Read literally the
histogram had no bins and the detector returned nothing on every image. The
golden did not catch it, because that case sets 3 and 20 explicitly -- so the
recorded contract never exercised the settings the only shipped pipeline uses.
Worth remembering when a golden and a config disagree about what "default"
means.

And then the fix was half wrong too: a maximum **above** the image extent is
not clamped down. One scene suggested it was, four others disproved it -- the
vote ray's length and the histogram's bin count both depend on `max_radius`,
so 300 on a 100 by 120 image finds a circle that 120 does not. Twice today a
single-scene probe has pointed the wrong way.

A negative `max_radius` -- cv2's centres-only mode -- is refused rather than
implemented. It is a debugging affordance, and it was genuinely useful for
isolating the centre list from the radius stage while this was being fitted.

The detector's own docstring used to argue that `cv::HoughCircles` was too
large to reproduce for one shipped pipeline, "several hundred lines whose only
justification is one shipped pipeline". That was a reasonable call at the time
and is superseded: `hough.h` is about 260 lines, and the two hard parts were
not the algorithm.

## 2.48 The intermittent logger failure has a shape

`viame:external_plugins.a_library_without_the_entry_point_is_skipped` aborting
a subprocess, together with several `viame:logger` tests, has now failed
**twice** with the same signature, and both times:

* only under `ctest -j3`, never in isolation -- 28 of 28 pass when the logger
  and plugin tests are run alone;
* clearing completely on an immediate re-run of the same binaries, 485 of 485.

That is not yet a cause, but it is no longer "unexplained": it is
parallel-execution dependent rather than order dependent or code dependent, and
the aborting subprocess is a plausible neighbour for tests that read logging
output. Recorded so the next occurrence is a third data point rather than a
fresh mystery, and so nobody chases it in the code under test.

## 2.49 The colour correction port needed no tolerance after all

`ocv_color_correction.py` is off cv2, and all thirteen of its recorded cases
pass at the default `(0.0, 0.0)`. A tolerance had been authorised for it on the
strength of 2.44; it is not taken, because a tolerance that is not needed is
how 2.43 happened.

Eighteen call sites, every one through a kernel already proved exact: `to_gray`
through a reversed view, since the file is BGR on purpose and the kernels are
RGB; `to_lab`, `clahe` and `from_lab` for the fusion path; `erode` with a rect
element; `normalize`, `add_weighted`; and `read_unchanged` for the depth map,
which is `IMREAD_ANYDEPTH | IMREAD_GRAYSCALE` and so takes a plane rather than
converting, which would rescale a 16-bit map. `cv2.LUT` and `cv2.divide` were
the numpy one-liners they had always been.

**2.44 is not repealed by this.** The backscatter stage still blurs a float
image and the attenuation model still exponentiates one, and both still differ
from cv2 at ULP scale. What this shows is that on these thirteen recordings the
difference never lands close enough to a rounding boundary to move a byte. That
is a property of the fixtures, not a guarantee about the arithmetic, and a
fourteenth recording could need the tolerance after all.

## 2.50 A configure-time copy that does not re-copy

`tools:open` failed after an install, with
`open() got an unexpected keyword argument 'pipeline'`. Nothing to do with the
change in flight: the **installed** `python/viame/_io.py` was an older revision
than the source, by about a hundred lines, because `configure-python--_io`
copies the file at configure time and had not re-run since the merge brought a
newer one. `make configure-python--_io` and a reinstall fixed it.

Two things worth keeping. The same shape bit earlier in the day -- a new
binding was invisible to Python until
`make configure-python-image_kernels-__init__` ran -- so "I rebuilt and it did
not take" should send you to the configure targets before anywhere else. And
the failure was latent for several cycles: the file only began being installed
at all in a recent one, which is what put a stale copy on top of a good one.


## 2.51 SGBM landed, and what the callers needed beyond the algorithm

`image_kernels.stereo_sgbm` reproduces `cv::StereoSGBM` for `MODE_SGBM` and
`MODE_HH`: **0 of 714240 pixels** over 1440 configurations, plus the speckle
filter over 120 more and the three-plane cost over 144. `tools/disparity.py`
and `netharn/disparity.py` are off cv2.

Two things the algorithm write-ups do not mention, both of which a caller here
depends on:

* **`filterSpeckles` runs after the median, not before it.** A flood per
  unlabelled pixel, where a neighbour joins when it is within the tolerance of
  *the pixel being expanded* rather than of the seed -- so a region is a chain
  of small steps and can span a range much wider than the tolerance. The set it
  reaches does not depend on traversal order, which is why a plain stack
  reproduces OpenCV's wavefront exactly.
* **The cost has a three-plane path.** `calcPixelCostBT` branches on `cn`, and
  at 3 it builds **six** channels -- three clipped Sobels at full weight and
  three raw planes shifted right by two -- rather than converting to grey.
  Both disparity callers can be handed colour, so a single-plane-only kernel
  would have refused real input. Two planes is refused here, because OpenCV has
  no cost for it.

The disparity cluster is not finished: `ocv_stereo_disparity.py` selects
`MODE_SGBM_3WAY`, which is a **different implementation** in OpenCV
(`CalcVerticalSums` and friends, not `computeDisparitySGBM`), and also reaches
`cv::StereoBM`. Neither is covered by what landed here.

Worth noting for the channel order: the disparity cost **sums over the
planes**, so permuting them changes nothing provided both images are permuted
alike. That is why `tools/disparity.py` can read RGB where it used to read
BGR without touching the result.


## 2.52 The hue was wrong by half the circle, and a fixture hid it

`to_hsv` disagreed with `cv::cvtColor` on **398486 of the 16777216** 8-bit
triples, by up to **179** -- half the hue circle, not a grey level. Exact on
all of them now.

`cv::cvtColor` has a dedicated integer path for 8-bit RGB to HSV: two
reciprocal tables, `255 << 12 / v` and `180 << 12 / 6v`, a 12-bit rounding
shift, and a branch written as masks so all three max-channel cases cost the
same. The kernel used the real-valued formula instead, and the two **wrap
differently**. `[180, 0, 3]` is the shape of it: a red just past the wrap,
where the real hue comes to a shade under zero and rounds to 0 while the tables
give 179.

**A recorded golden contained none of the 398486.** `ocv_convert_color`'s
`rgb_to_hsv` case measured max 0 against its recording both before and after
this change, so it passed throughout. The 6144-pixel fixture simply never
visits a triple where the two disagree. That is the argument for checking an
8-bit conversion over its whole domain rather than on a frame: the domain is
only 16.7 million, it takes a couple of minutes, and a fixture cannot be
trusted to contain the interesting 2.4%.

The C++ recording *is* cv2's here, and its tolerance comes down from 1 to 0.

### The inverse, improved but not landed

`from_hsv` differs on 11229 triples, worst 1. Two of the three reasons were
found and are recorded rather than shipped, because fixing two of three buys
nothing: no tolerance can come down until it is exact, and every golden already
passes.

* OpenCV **reduces the hue modulo 6 by repeated subtraction** before flooring
  it into a sector. A hue byte of 255 is 8.5 sectors, not an out-of-range one,
  and treating it as out of range -- which is what the `(unsigned)sector >= 6`
  guard looks like it means -- is wrong on a sixth of the circle. Getting this
  wrong is worth 4.8 million triples and a worst case of 255.
* The scale back to a byte is `saturate_cast<uchar>(value * 255.f)`, a **float**
  multiply and then a round. Rounding a double product instead is worth 2599
  triples.

With both, 473 triples still differ by 1, and tracing four of them says why
the float model is the wrong model here as well.

Those cases sit on **exact halves**. For `hsv = [1, 153, 25]` the value is
`v * (1 - s * (1 - frac))`, and in rationals that is
`25 * (1 - (3/5) * (29/30)) = 25 * 0.42 = 10.5` exactly -- cv2 rounds it
half-to-even to **10**, while the float32 chain lands at 10.500001 and rounds to
11. `[3, 187, 75]` is the same the other way: exactly 25.5, cv2 gives 26, float
lands at 25.4999985 and gives 25.

So cv2 is computing these **exactly**, which no float32 chain can, and it is
rounding the resulting tie the way a correctly rounded implementation would.
That is the same shape as the forward direction, where the answer turned out to
be a dedicated integer path rather than the real-valued formula. The next
attempt should look for the integer HSV-to-RGB path rather than refine the
float one: `s` and the sector fraction are both ratios of small integers --
`153/255` is `3/5` and `frac` is `6/180` -- so an exact fixed-point form exists
and cv2 appears to be using it.

Worth recording that the earlier signature -- "every channel of every one of
them is odd" -- was a true observation and a useless one. Odd channels are
where the exact halves live; the signature was a symptom of the cause rather
than a clue to it.

## 2.53 A summary table was lost rather than superseded

The module docstring of `test_image_kernels_python.py` used to carry a table of
each kernel's measured agreement with cv2 -- `to_gray` bit identical, `resize`
max 25 and why, and the entries this phase added for `to_lab`, `from_lab` and
`clahe`. Commit `43e8eda82` replaced that docstring wholesale with two
sentences about the resize grid, and the table went with it.

Not restored, and deliberately so: the same facts now live in the individual
test docstrings, where a rewrite of one cannot take the others with it. Worth
recording because the table read like a maintained index and its loss is
invisible in the diff unless you were the one maintaining it.


## 2.54 HLS in float, and a claim I had to walk back

`to_hls` disagreed with `cv::cvtColor` on **2113124** of the 16777216 8-bit
triples, every one of them by a single count of hue. Down to **1744** now, a
factor of 1200, and the remaining ones are hue only.

`cv::cvtColor` runs the 8 bit HLS conversion in **float**, not double, and two
of the operations have to be the ones OpenCV chose rather than equivalent ones:

* the byte is scaled by `src * (1.f / 255.f)`, a **multiply by the reciprocal**,
  not a division by 255. In float those are different operations, and taking
  the division cost about 200000 triples on its own -- measured, by building it
  the wrong way first;
* the hue is built in degrees and then **halved**, rather than scaled by
  `180/360` in one step.

1744 still differ by one count of hue. Not chased further: no tolerance can come
down until it is exact, every golden passes either way, and the remaining gap is
a thousandth of a percent.

### The walk-back

An earlier reading of this said **seven of the eight** `ocv_convert_color`
recordings are the port's own output rather than cv2's. That came from comparing
cv2 directly against each recording, and for the HLS variants the comparison was
wrong: it predicted `bgr_to_hls` would move by one count on 661 pixels, and
running the filter through the harness shows it still matches its recording
**exactly**. So my model of how that filter orders channels for the `bgr`
variants was wrong, and any conclusion resting on it is worthless.

What the harness -- which is the authority, since it is what the test uses --
actually supports is **three**: `rgb_to_lab` and `lab_to_rgb`, shown in 2.43 to
be bit for bit what the real-valued formula produced, and now `rgb_to_hsv`,
which moved to max 1 against its recording the moment the hue fix landed. A
recording that does not follow the port is a recording of the port's past self.

The other five measure 0, which is consistent with either provenance and
therefore says nothing. Left as unknown rather than guessed at.


## 2.55 grabCut is deterministic, which was worth measuring before assuming

`ocv_segmenters.py` is gated on one algorithm, `cv::grabCut`, and its four
recorded cases are compared at **`ARRAY_TOLERANCE = 0.0`** -- exact masks.

The obvious reason to expect that to be unportable is the GMM initialisation:
OpenCV's `initGMMs` calls `kmeans` with `KMEANS_PP_CENTERS`, and k-means++ draws
from `theRNG()`. A port would then have to reproduce OpenCV's RNG and its
k-means++ seeding bit for bit before it got as far as the graph cut.

Measured instead of assumed, and it is better than that. On a 60 by 80 fixture,
three successive `grabCut` calls in one process give **identical** masks, and
`setRNGSeed(12345)` gives the **same** mask as the default seed. So whatever the
RNG does there, the result does not depend on it -- the clustering converges to
the same GMM. That removes the RNG from the problem and leaves the graph cut,
whose minimum is unique even when the cut achieving it need not be.

Still a large job and not started. But "grabCut needs OpenCV's RNG" would have
been the wrong reason to rule it out, and ruling it out for the wrong reason is
how a tractable port gets abandoned.


## 2.56 `cv2.cvtColor`'s HSV to RGB truncates, and where it does not

**This finding replaces an earlier version of itself that got the conclusion
wrong.** The mechanism below was right; what I concluded from it -- that no
implementation could reproduce `HSV2RGB` and that the enhancer's saturation
path could never replay bit-exactly -- was not, and it cost a tolerance that
turned out to be unnecessary. `from_hsv` now reproduces the recording exactly.

The mechanism. In `modules/imgproc/src/color_hsv.simd.hpp`, `HSV2RGB_b`'s
vectorised body finishes with **`v_trunc`** on `value * 255`, while the scalar
remainder loop finishes with `saturate_cast<uchar>`, which **rounds**. The two
disagree wherever the product has any fractional part at all, which is most
pixels, so the same HSV triple converts differently depending on where it sits.
Take `hsv = [3, 187, 75]` repeated 200 times in one row: positions 0 to 191
come back `[75, 25, 19]`, positions 192 to 199 come back `[75, 26, 20]`.

What I missed is which of the two paths carries the image. **`cvtColor` calls
the functor once per row**, and the vector body consumes pixels in blocks of
four vectors -- 32 floats with AVX2, 16 with SSE2 -- so the scalar remainder
sees the last `width % 32` pixels of each row and nothing else. Truncating is
therefore right for every pixel of a row whose width is a multiple of that
block, and `width % 32` pixels per row otherwise. Measured, on a 7-row frame:

| width | pixels differing from cv2 | expected tail |
| ---: | ---: | ---: |
| 32, 64, 96, 128, 256 | **0** | 0 |
| 640 | 0 | 0 |
| 33 | 7 | 7 |
| 97 | 6 | 7 |
| 200 | 36 | 56 |
| 31 | 161 | 217 |

About three quarters of the tail pixels differ, since the rest land on products
whose truncation and rounding agree.

So `hsv_to_rgb` is written as OpenCV's vector body: hue scaled to sixths, the
other two channels to 0..1, the six sector formula in **float**, and back to
bytes by truncation. That is **exact on all 11796480 legal 8-bit triples**.
Rounding instead leaves 8718386 of them wrong, which is 73.9 percent, and is
what the conversion did before.

Truncating alone left 1758 triples a count out, and the last of those was a
**fused multiply-add**. `1 - s * h` is written in OpenCV as two universal
intrinsics, `v_sub( v_one, v_mul( v_s, v_h ) )`, but GCC contracts that pair
into a single `fnmadd` on any host with FMA, and the rounding skipped in the
middle is visible in the byte. Writing it as `std::fma( -s, h, 1.0f )` takes
the residue from 1758 to zero. `1 - s` next to it is **not** fused, because
there is no product inside it; and the three scalings that feed the formula
must not be fused into their readers either, since OpenCV computes them once
into a register and reads them four times. So the rule is not "use FMA" or
"avoid FMA" but "fuse exactly where the vector code's expression tree fuses",
and on a compiler whose default is `-ffp-contract=fast` that means writing
both halves explicitly -- `std::fma` where it fuses, a volatile-laundered
local where it must not.

The earlier version of this finding reached the opposite conclusion from the
same evidence for one reason: it measured the truncating model on a
**one-pixel-wide** frame. Every row of such a frame is pure remainder, so
truncation looks catastrophically wrong there and rounding looks nearly right,
which is the reverse of what a real image does. A sweep over an 8-bit
conversion has to be run on a frame whose width is a multiple of 32 as well as
on a narrow one, and the two numbers mean different things.

What holds up from the first version:

* **It is only this one conversion that truncates.** `v_round` is what
  `HLS2RGB_b` uses, two hundred lines further down the same file, and
  `from_hls` is exact on all 11796480 triples. `RGB2HSV`, `RGB2HLS`,
  `RGB2Lab`, `Lab2RGB` and `RGB2GRAY` are all pure functions of the pixel.
* A recording of an `HSV2RGB` result at a width that is not a multiple of the
  vector block does store a layout artifact in its last few columns, and would
  change if it were re-recorded at another width. Of the recordings that exist,
  the `ocv_enhancer` fixtures are 96 wide and two of the three enhancer
  pipelines are 480 -- both multiples -- and they replay exactly.
  **`filter_split_and_debayer.pipe` is 240**, so 16 pixels of each row are
  remainder, and it carries the one stated tolerance this work needed: max 1,
  mean 0.023, 3160 of 64800 pixels. Reproducing the remainder too would mean
  baking the host's vector width into the kernel.
* The vector block width is the machine's, not OpenCV's. A recording taken on
  an SSE2-only host has 16-pixel blocks and a different tail.

## 2.57 `cv::addWeighted` rounds half to even, in float, and fuses

Sharpening is `addWeighted( image, 1.5, blurred, -0.5, 0 )`, and those weights
are the worst possible case for a rounding rule: `1.5 * a - 0.5 * b` over bytes
lands on an exact half for half of all pairs. Our `add_weighted` rounded half
away from zero and so differed from cv2 on **10922 of the 65536 byte pairs**,
which is 24 percent of a sharpened image. It had been checked before against
weights of 1 and -1 and of 2 and -1, neither of which produces a single half,
which is why it looked exact.

Fitting the model over every byte pair gives three details, all of which matter:

1. it rounds **half to even** -- `cvRound` -- not half away from zero;
2. an integral image accumulates in **float**, not double. On weights of 0.3
   and 0.7, a double accumulation is wrong on 820 of the 65536 pairs;
3. the two products are **fused**, nested as the vector body nests them:
   `fma( first, alpha, fma( second, beta, gamma ) )`, one rounding each rather
   than one per operation. Unfused float is wrong on 153 pairs; fused is wrong
   on none.

With all three, `add_weighted` is exact over 45 weight triples times all 65536
pairs. The C++ recording for it carried `"tolerance": 2, "margin": 2` -- it had
never been exact and the margin said so in the file. **A recorded margin above
zero is a finding waiting to be read**, and this one sat there for weeks.

## 2.58 The 16-bit Gaussian has a fixed-point path too, and two kernel details

`gaussian_blur` was bit-exact on 8-bit for any sigma and a count out on **8
percent** of a 16-bit frame. Writing the separable pass in float32 in tap order
with OpenCV's own float kernel gave the same 8 percent, which ruled out
accumulation order and pointed at the kernel or the path.

The path. `smooth.dispatch.cpp` has a second fixed-point branch, 60 lines below
the 8-bit one, for **CV_16U**: `ufixedpoint32` rather than `ufixedpoint16`, so
Q16.16 taps, a uint32 row buffer and a Q32.32 uint64 column accumulator --
every width doubled and otherwise the same shape. Float is where a reasonable
reading expects a 16-bit image to land, and it does not.

The kernel, two details that a Q8.8 quantisation hides and a Q16.16 one does
not:

* `getGaussianKernelBitExact`'s table of hand-written small kernels runs to
  **size nine**, not seven. Size nine is `[4, 13, 30, 51, 60, 51, 30, 13, 4] /
  256`, which is not a sample of any Gaussian, and no sigma reproduces it --
  I searched 4000 doubles either side of 1.7 before going back to the source.
* the sigma derived from a size is a **fused** `size * 0.15 + 0.35`. OpenCV's
  own comment beside it still gives the old spelling,
  `((n - 1) * 0.5 - 1) * 0.3 + 0.8`, which is the same number in exact
  arithmetic and a different double at sizes 15, 19 and 51.

Also: the kernel is normalised once, by `2 * sum(half) + 1`, and the
fixed-point construction diffuses over the result as it stands. Normalising a
second time -- dividing by a sum that is 0.9999999999999999 rather than 1 --
moves a Q16.16 tap.

With all of it, `gaussian_blur` is exact on 825 configurations spanning 15
sizes, 11 sigmas and five images, uint8 and uint16, grey and colour.

## 2.59 Non-local means, and the colour form's linear L*a*b*

`fastNlMeansDenoising` is exactly reproducible and was worth the afternoon.
Three things carry it, none of them the patch loop:

* the distance between two template windows is **quantised** before it reaches
  the weight table -- `dist >> ceil(log2(area))` -- and the table is built over
  those quantised distances, so the weight is a step function and the steps
  have to land in the same places;
* a weight below a thousandth of the fixed-point scale is forced to **zero**
  rather than kept small, which changes which neighbours contribute at all;
* the border is `BORDER_DEFAULT`, reflect-101, and extends by
  `search/2 + template/2` rather than by either alone.

The coloured form is **not** the grey one applied three times, and the part
worth carrying is which colour space it uses. `fastNlMeansDenoisingColored`
calls `cvtColor` with **`COLOR_LBGR2Lab`**, not `COLOR_BGR2Lab`: the input is
taken as linear light and the sRGB transfer curve is skipped on the way in and
on the way out. Denoising in the sRGB-coded space instead is wrong everywhere
the curve is steep, which is the whole of the shadows. L is denoised at `h`,
the two chroma planes together at `hColor`, and the pair goes back the same
way.

`denoise` and `denoise_colour` are exact on 34 configurations, and the linear
L*a*b* pair -- `to_lab( ..., linear=True )` and its inverse -- is exact on all
16777216 triples in both directions.

One thing measured before implementing, and the reason this was attempted at
all after 2.56: NLM **is** a function of its input. It is repeatable across
calls, constant-preserving, and interior-invariant when the frame is widened.
Checking that first is cheap and would have saved the wrong conclusion in 2.56.

## 2.60 `cvtColor`'s float L*a*b* clamps its input, which is the whole answer

The enhancer's CLAHE path casts anything that is not `uint8` up to `float32`,
so a 16-bit colour image reaches `cvtColor( ..., COLOR_BGR2Lab )` holding
values up to 65535 where the conversion is defined on 0..1. OpenCV **clamps
each channel to [0, 1]** before the transfer, so the answer is a uniform
`L=100, a=0, b=0` -- white -- and the round trip comes back all ones. Garbage,
reproduced rather than corrected, and reproduced *exactly* by the clamp alone:
no gamma spline needed.

That matters because the forward float conversion is otherwise **not** exactly
reproducible. OpenCV interpolates the sRGB curve off a 1024-knot cubic spline
(`splineBuild` over `sRGBGammaTab`), and evaluating the curve instead leaves
0.325 of an L unit. The inverse direction agrees to 8e-05, because it does
evaluate the curve. So: exact for the input the enhancer actually produces,
0.3 of an L unit for a float image genuinely in 0..1, and no shipped config or
recording reaches the latter.


## 2.61 SIFT, and why it came out exact when SURF did not

`ocv_SIFT` is ported -- `library/image_processing/sift.{h,cxx}` -- and it
agrees with `cv2.SIFT_create` on **every keypoint of twelve configurations**:
the same count each time (39, 42, 6, 25, 25, 39, 1360, 1558, 991, 866, 736,
200), every one matched, positions within 3.0e-05 px, sizes within 1.9e-06,
angles within 4.6e-05 degrees, responses within 4.7e-05 relative, and
descriptor cosine similarity of 0.999998 at worst. SURF's port, by comparison,
was accepted at 0.9964 descriptor similarity.

The difference is not care, it is 2.44. SIFT's scale space is a stack of float
`GaussianBlur` calls, and while that blur was 4.6e-05 out there was no point
attempting this: a perturbation of 4.6e-05 on a DoG value moves a keypoint
whose contrast sits near the threshold, and the counts would have drifted. With
the blur exact the whole pyramid is exact and everything downstream follows.
**The order of work mattered more than the work.**

**`cv::SIFT` returns its keypoints sorted by x, not in the order it finds
them**, and that order is a contract. It is
`KeyPointsFilter::removeDuplicatedSorted`, which in OpenCV 5.0 sorts the
keypoints **in place** -- by x, then y, then size descending, angle, response
descending, octave descending -- before compacting adjacent duplicates. An
older OpenCV sorted an *index* and compacted in the original order, and this
port was written from that memory: it emitted the same keypoints in detection
order, and the C++ golden passed, because it matches keypoints up rather than
zipping them.

What caught it was everything downstream. `features:ocv_SIFT:defaults` compares
an 81 by 128 descriptor matrix row by row and 9223 of its 10368 values were
over tolerance; both `ocv_flann_based` cases fell to 6.5 and 3.7 percent of
their recorded pairs, and the homography built on them went with them. **A
matcher pairs row i with keypoint i**, so an ordering difference is not a
presentation detail, it is a different answer. The lesson is that a
well-designed order-insensitive test cannot see an ordering bug, and something
in the suite has to be order-sensitive on purpose.

Beside it, `KeyPointsFilter::retainBest` partitions on response **greater than
or equal** to the boundary, so the `n_features` result can be longer than
`n_features` when there is a tie. Strictly greater drops the boundary keypoints
themselves.

Three more things in the port are worth carrying:

* `cv::solve( H, dD, DECOMP_LU )` on the 3x3 Hessian is **not an LU solve**.
  `Matx::solve` has a fast path for three by three with a single right hand
  side, and it is **Cramer's rule in float**. Getting that wrong moves the
  sub-pixel offset, which decides both whether a keypoint survives the
  contrast test and where it lands.
* `getGaussianKernel`'s table matters here in a way it does not elsewhere. The
  pyramid's blurs use sigmas like 1.226 and 1.545, well off the table, but the
  **kernel width** is `cvRound( sigma * 4 * 2 + 1 ) | 1` and not the 3 a byte
  image gets -- four sigmas either side, because the depth is not `CV_8U`.
* the descriptor's normalisation is two passes with a **clip in between**:
  normalise, clip at a fifth of the norm, normalise again, scale by 512. The
  clip is what makes it robust to illumination and the second normalisation is
  what stops the clip changing the magnitude. Doing it in one pass is a
  different descriptor, not a rounding of the same one.

And one thing about the **test** rather than the port. The first run reported a
worst angle of 177 degrees and a descriptor similarity of 0.37, which read like
an orientation convention error. It was the matcher: SIFT emits **one keypoint
per dominant orientation**, so a corner with two strong gradients appears twice
at the same position and the same scale, and matching on position alone picks
whichever came first and then reports the other one's angle as the error.
Matching on angle as well took the same run to 4.6e-05 degrees and 1.0. A
comparison that matches records up by hand needs to key on everything that can
distinguish them, and "the numbers look like a sign error" is worth one look at
the harness before one look at the algorithm.

A second harness bug, in the recorder: a case **named** `contrast` collided
with its own `contrast` key, because `golden_json` finds a key by searching the
object's text. `contrast_threshold` came back 0 and the variant silently tested
the default with no threshold at all -- it found 1358 keypoints against 6 and
that is what exposed it. Do not name a case after one of its own keys.

## 2.62 Where the float bilinear resize stands

`resize` with bilinear interpolation on a float image is within **one float32
ULP** of cv2 -- 1.53e-05 on values to 255 -- and the association was not found.
Nine combinations were tried: fused and unfused in each pass, either operand
first, and the weights built as OpenCV builds them
(`fx = (dx + 0.5) * scale - 0.5`, narrowed to float, with the clamped ends
given a weight of exactly 1). The best of them reaches 6e-08 on 8 of 48 pixels,
so the remaining difference is inside `HResizeLinear`'s own structure rather
than in the model of it -- there is a four-destination-pixel vector path and an
`HResizeLinearVec_X4` that this has not chased.

Stopped there on purpose. The one caller that needs it is SIFT's doubling of
the base image, and SIFT comes out exact anyway (2.61) -- a 1.5e-05 perturbation
of the base is four orders below the 0.04 contrast threshold. `resize` nearest
is exact, which is the other half of SIFT's pyramid.

Worth knowing for the next float kernel: **`cv2.resize`'s python signature has
`dst` between `dsize` and `fx`.** `cv2.resize(img, (w, h), 0, 0, INTER_NEAREST)`
passes `dst=0, fx=0, fy=INTER_NEAREST`, leaves interpolation at its default, and
silently does bilinear. That cost a round of diagnosis chasing a nearest-neighbour
bug that did not exist.

## 2.63 The FLANN matcher is better off exact

`ocv_flann_based` is off cv2 and no longer uses an approximate index at all.
`cv::FlannBasedMatcher` builds randomised KD-trees and searches a bounded
number of leaves, so it is approximate *and* seeded from the clock: the same
descriptors matched twice in one process gave 45 or 46 pairs out of 81. That is
why `tests/golden/opencv` compares this matcher on agreement rather than on
bytes, and why everything downstream of it -- the homography-guided matcher, the
track sets -- inherited the same looseness.

Searching every candidate instead is a matrix multiply, and the replacement
reproduces the recordings **better than FLANN reproduces itself**: 100 percent,
98.8 percent and 100 percent of the recorded pairs, against a threshold of 90
that was set for FLANN's own variability. It is also the same answer every run.

Two details worth keeping:

* the squared distance is computed as `|a|^2 - 2ab + |b|^2` in **float64**.
  In float32 that subtraction can cancel into a small negative number for two
  nearly identical descriptors, and the order of the neighbours then depends on
  the rounding rather than on the distance.
* the cross-check rule is weaker than "mutual best" and was left that way: the
  C++ kept a forward candidate if **any** of the backward candidates pointed
  home, which with `cross_check_k` above one admits pairs a strict mutual-best
  test would not. Reproduced because it is the shipped behaviour, not because
  it is the better rule.

`ocv_feature_types.py` went with it -- the last thing importing it was this
matcher, and its `OCVFeatureSet` and keypoint conversions existed for the python
SIFT and SURF that are now C++.

**Where "port it in-house" leaves the feature cluster.** Of the seven files that
reached for cv2's features, four now have nothing to do with SIFT itself: what
is left across them is `BFMatcher`, `findHomography` with its four robust
estimators, `estimateAffine2D`, `estimateRigidTransform` and ORB. The matching
half of the cluster is smaller than the detector half was.

## 2.64 The registration cluster, and two functions that were not there

Four files came off cv2 together -- `registration_utils.py`,
`multimodal_registration.py`, `colmap/reconstruction.py` and, through them, the
whole matching half of the feature cluster -- and doing so needed four
primitives rather than four ports:

* **`viame.image_processing.features`**, a pybind module over the SIFT and SURF
  already in C++. The algorithm framework is the right interface for a pipeline
  and the wrong one for a script, and these files are scripts; they kept cv2 for
  a detector they could *call*. Keypoints come back as one (n, 6) array -- x, y,
  size, angle, response, packed octave -- which also makes "scale the locations
  back up" a slice rather than a loop over objects. Descriptors through the
  binding are **bit identical** to cv2's, and re-describing detected keypoints
  reproduces them exactly, which is what checks that the packed octave survives
  the round trip.
* **`matching.ratio_match`**, Lowe's ratio test over an exhaustive search. It
  returns the **identical pair set** to `cv2.BFMatcher.knnMatch( k=2 )` with the
  same ratio, which is the whole of what four of these call sites did. Note the
  distances have to be **rooted** before the ratio: the ratio of two squares is
  not the ratio of their roots, and every caller's 0.75 was written against
  `cv::DMatch::distance`, which is rooted.
* **`geometry.estimate_affine_2d`**, `cv2.estimateAffine2D` and, with
  `full=False`, `estimateAffinePartial2D`. Within 5e-06 of cv2 with the same
  inlier sets.
* **`geometry.find_homography_lmeds`**, `cv2.findHomography( ..., LMEDS )`.
  Within 4e-06 of cv2 with the same inlier set.

**Two of the calls being replaced did not exist.**
`multimodal_registration.py` called `cv2.estimateRigidTransform`, which OpenCV
**removed in 4.x** -- it is not in the 5.0.0 this branch installs, so the
`MOTION_AFFINE` and `MOTION_EUCLIDEAN` branches of `compute_transform` raised
`AttributeError` rather than computing anything. Both work now. And the `usac`
homography method already carried its own `except AttributeError` fallback to
plain RANSAC for cv2 builds without `USAC_MAGSAC`, so mapping `usac` to RANSAC
gives what that fallback gave rather than introducing a loss. MAGSAC++ is not
reproduced and is not pretended to be.

The lesson is narrower than "test your code": a cv2 call that a **shipped
config never reaches** can be broken for two major versions without anything
noticing, and porting it is when you find out. Two of the three branches of
`compute_transform` were in that state.

## 2.65 `MODE_SGBM_3WAY`, and the four rules that made it exact

**All three of `cv::StereoSGBM`'s aggregations are now bit identical to cv2** --
`MODE_SGBM`, `MODE_HH` and `MODE_SGBM_3WAY`, over 149 configurations spanning
eight images (including a colour pair and a seven-row one), block sizes 1 to 7,
disparity counts 16, 32 and 48, a negative minimum disparity, four uniqueness
ratios and the speckle filter. `stereo_sgbm` takes a `mode` in place of the old
`full_dp` boolean, because those are three algorithms and not three settings of
one.

Three-way is three directions -- left, the three above combined, and right --
over **four horizontal stripes** with an overlap, where the other two sweep the
whole image. The stripe count is fixed at four rather than taken from the thread
count, and OpenCV's comment says why: "to make the results fully reproducible".

It took **four rules** that neither of the other modes needs, and all four were
found by measurement rather than by reading:

1. **the vertical box clamps at each stripe's first row**, not the image's. Only
   the scratch rows differ -- the overlap always exceeds half a block, so a row
   that gets written has its whole box inside the stripe -- but the scratch rows
   are what the top-down recursion starts from. Worth 3297 differing pixels down
   to 251 on one configuration.
2. **the argmin is lane-wise.** `min_sum_cost_reg` carries a running minimum per
   lane across blocks of **eight** disparities and `min_sum_pos_reg` the base of
   the *last* block in which that lane matched it; `min_pos` then reduces to the
   lowest `base + lane` among the lanes at the overall minimum. So a tie inside
   one lane goes to the **later** disparity and a tie across lanes to the lower
   one. This is why fitting "lowest wins" or "highest wins" looked right on one
   image and wrong on another -- neither is the rule, and the apparent
   contradiction *was* the clue.
3. **the uniqueness test is a truncating threshold, not a ratio.** OpenCV
   computes `thresh = 100 * min / (100 - ratio)` in int and compares
   `total < (short)( thresh + 1 )`. That is `<=` against a floor where the ratio
   form is a strict `<`, so they part on every pixel where
   `total * (100 - ratio)` equals `100 * min` exactly -- **and the cast wraps**:
   past a minimum of about 29490 the threshold leaves a signed short, comes back
   negative, and nothing qualifies, so a pixel survives a test the ratio form
   would have failed it on. This was the last 251 pixels of a 512 by 512 frame.
4. **the four stripe buffers are assembled by an index that disagrees with where
   the rows were written.** A stripe writes row `y` at buffer row
   `(stripe == 0 ? overlap : 0) + (y - begin)`; the assembly reads
   `overlap + y % stripe_size`. Those agree only while
   `stripe * stripe_size >= overlap`, which holds for any frame taller than a few
   dozen rows and fails for a very short one -- and there the assembly reads
   buffer rows nothing ever wrote, which come back as "no disparity".
   Reproduced rather than corrected, because it is what a caller gets from cv2.

**Eight is the lane count, and it is not this host's.** `v_int16` is eight lanes
at the SSE2 baseline and sixteen under AVX2, and `stereosgbm.cpp` is **not** one
of OpenCV's dispatched files -- there is no `sgbm.simd.hpp`, so it compiles once
at whatever baseline the wheel chose and never at AVX2's width. That makes this
rule portable across x86-64 wheels, unlike 2.56's `HSV2RGB` tail, which *is* in
a dispatched file and therefore is a property of the machine.

### How it was found, which is the transferable part

Reading the source had already produced two wrong theories -- saturating int16
arithmetic (true of the vector body, but these costs never reach 32767) and a
simple tie-break direction (contradicted by two images). What settled it was
**modelling the whole algorithm in python and validating the model against our
own exact C++ before varying anything**:

* transcribe the cost volume and the five-direction aggregation, and check that
  the model reproduces our `MODE_HH` output **exactly**. That proves the cost
  volume is right, so every later disagreement is in the aggregation.
* transcribe the three-way aggregation and check it reproduces our C++ three-way
  output exactly, including on a case where both are *wrong*. That proves the
  model is faithful to the implementation being debugged.
* then vary one rule at a time against cv2, on the smallest failing cases.

The lane count fell out of a three-value sweep in about a minute. Guessing at it
from the source had already cost two rebuild-and-measure cycles, and a rebuild
is minutes where a python sweep is seconds. **Build the model before the third
theory, not after it.**

### What this does and does not unblock

`ocv_stereo_disparity.py` **still stays on cv2**, and the reason has changed:
SGBM is no longer the obstacle. Three shipped configs set
`use_wls_filter true`, which is `cv::ximgproc::createDisparityWLSFilter` and
`createRightMatcher` -- a confidence map from left-right consistency plus the
edge-aware "fast global smoother", which is a separable recursive solve and a
separate algorithm again. `StereoBM` is also still cv2's, though no config
selects it.


## 2.67 The WLS disparity filter, and a smoother that is not a function of its input

`image_kernels.smooth_globally` and `filter_disparity_wls` are
`cv2.ximgproc.fastGlobalSmootherFilter` and
`cv2.ximgproc.DisparityWLSFilter`. They exist because **three shipped stereo
configs set `use_wls_filter true`**, which was the only thing keeping the
disparity computer on cv2 once all three SGBM aggregations were exact (2.65).

The good part first: with SGBM exact, **both matchers the filter needs are
exact**. `createRightMatcher` is the same SGBM with `min_disparity` set to
`-(min + num) + 1`, uniqueness off, `disp12MaxDiff` at a million and speckles
off -- and `createDisparityWLSFilter` **mutates the left matcher** to match,
which a port has to do too or the two views disagree by construction. Both come
out bit identical.

Three rules of OpenCV's that the filter turns on:

* **the confidence map starts as the left discontinuity map**, and the
  left-right check then overwrites only the pixels whose partner in the right
  map is inside the band. A pixel whose partner falls off the edge -- most of
  the rightmost `num_disparities` columns -- keeps its discontinuity value and
  is *trusted*. OpenCV gets this by assigning the map before the pass and
  leaving the `if` without an `else`; it reads like a bug and it is load
  bearing, worth 1634 pixels of a 512 by 512 frame.
* the scale to 0..255 is applied to **the whole map afterwards**, not inside the
  check, which is what puts the untouched pixels on the same scale.
* `1 / (confidence + EPS)` is `cv::divide`, which yields **zero** where the
  divisor is exactly zero rather than an infinity, and `EPS` is 1e-43 -- a
  denormal, there to move an exact zero off zero and nothing else. Without both,
  a vanishing confidence gives an infinity that multiplies to a saturated
  +-32767, or a NaN where the numerator vanishes too.

### And then the part that cannot be fixed

**`fastGlobalSmootherFilter` is not a function of its input.** Its horizontal
pass runs a **four-row vector block** for groups of four rows and a **scalar
remainder** for the rest, and the two use different associations for the
tridiagonal denominator -- `1 - (cur + prev)` against `(1 - prev) - cur`. The
groups come from `ceil( rows / getNumThreads() )`, so which association a given
row gets depends on **how many threads cv2 has**. Measured directly:
`cv2.ximgproc.fastGlobalSmootherFilter` on a 512 by 512 image gives a different
answer at three threads than at one, two, four or eight, by up to **4.8e-04**.
Within a row the same split happens by column, four at a time with up to three
left over.

So this one is not reproducible even in principle, and the choice is which of
cv2's answers to give. `smooth_globally` uses the scalar association
throughout: it is exact wherever OpenCV's split happens to agree -- every image
small enough that a stripe holds fewer than four rows -- and within 1.1e-05
relative elsewhere. Neither the other association nor a fused multiply-add
improves it; both make the sweep worse, 12 configurations differing out of 24
becoming 22.

What that costs the filter is small but not nothing. cv2's **WLS output** is
stable across thread counts, because the numerator and the denominator are
smoothed the same way and the ratio washes the difference out. Ours agrees with
it exactly on one 512 by 512 fixture at every setting tried, and differs on 50
to 128 pixels of 262144 on the other -- and those are pixels where the smoothed
confidence has gone to nothing, so the ratio is ill-conditioned and the two
implementations saturate opposite ways. The caller turns a saturated disparity
into either zero or 2048 pixels, which is a visible artifact on one pixel in
two thousand of a depth map.

**So `ocv_stereo_disparity.py` still stays on cv2**, and this is the third
distinct reason it has had: first the three-way aggregation, then the WLS filter
not existing, now the WLS filter being as reproducible as it can be and that not
being enough for a measurement product. The kernels are committed because they
are correct, measured, and the remaining gap is documented -- not because the
caller is ready.

On pure-noise input the filter differs on about half its pixels, and that is
expected rather than alarming: with no texture the confidence map is near zero
everywhere and the division has nothing to divide. It is worth knowing that a
random-noise fixture is the **wrong** test for this filter, which is the reverse
of the usual advice.

**One deliberate divergence, added in review.** Following `cv::divide`'s
zero-divisor rule literally still leaves an infinity wherever the smoothed
confidence is a small *negative* rather than an exact zero, and that multiplies
to a saturated +-32767 or to a NaN. `filter_disparity_wls` leaves such a pixel at
the invalid sentinel instead. The same 12860 pixels of 1608576 disagree with cv2
either way, and this way disagrees less violently -- the worst difference falls
from 65535 to 33174 -- and since the caller maps a negative disparity to zero,
the sentinel reads as "no depth here" where cv2's saturated positive reads as a
spuriously near point.

**And one bug this file had, found by review rather than by me.** With
`strength == 0` the weight table was filled with 1.0 at every distance, which
makes non-local means a box average. cv2 arrives at weight 1 only at distance
zero, and by a route that is easy to miss: `exp( -dist / 0 )` is `exp( -inf )`
= 0 for any positive distance, and `exp( -0 / 0 )` is `exp( NaN )`, which its
`if( cvIsNaN( w ) ) w = 1.0` then turns into one. So `h = 0` is "keep the pixel",
not "average everything". My sweep had never passed `h = 0`, which is the kind of
boundary a caller reaches for to mean "off".

## 2.68 `INTER_LINEAR_EXACT` is a second resize, not a rounding of the first

`cv::resize` carries two bilinear paths and they are different computations.
`INTER_LINEAR` takes its coefficients from a single-precision product and
carries them at eleven bits through two shifts. `INTER_LINEAR_EXACT` takes
them from a **double reciprocal**, `1/(dst/src)` -- which is not `src/dst` in
the last bit for every pair of sizes -- holds them in unsigned Q8.8, and
rounds once at the end. The two disagree by a count on a few percent of
pixels.

The edge rule is the part that does not fall out of the arithmetic, and it is
where a first attempt goes wrong. An output whose centre lands outside the
source is not interpolated against a pinned neighbour, which is what the
eleven-bit path's `clamp_ends` does; it **copies** the edge sample and rounds
once, where the interpolating path would have rounded twice. So the axis
setup reports a first and last output index rather than clamping, and the
rows outside them take their own loop.

One redirect is worth knowing: an exact halving in both axes is sent to
`INTER_AREA` instead, because the two agree there and area is cheaper. Not
for two-channel images, whose area path is not itself exact -- which never
arises for a planar image.

ORB is why this matters. Its pyramid is built with `INTER_LINEAR_EXACT` and
then FAST is run over it, so a one-count difference moves the corner set, and
every keypoint and descriptor after it.

## 2.69 ORB, and a blur that changes because its input is a submatrix

The port came out exact -- keypoints and descriptors both, over 147
configurations -- and all of the difficulty was in one line of OpenCV that
does not look like it does anything:

```cpp
Mat workingMat = imagePyramid(layerInfo[level]);
GaussianBlur(workingMat, workingMat, Size(7, 7), 2, 2, BORDER_REFLECT_101);
```

`workingMat` is a **region of a larger buffer**, and `cv::GaussianBlur` guards
its bit-exact fixed-point path with

```cpp
sdepth == CV_8U && ((borderType & BORDER_ISOLATED) || !_src.isSubmatrix())
```

so this call fails the guard and falls through to `sepFilter2D` with the
**float** kernel. The two blurs differ by a count on about a fifth of an
8-bit frame: the fixed-point kernel is built by error diffusion with its
centre tap forced so the taps sum to exactly 256, while `sepFilter2D` rounds
each float tap on its own -- for size 7 at sigma 2 that is
`18, 34, 49, 55, 49, 34, 18`, which sums to 257.

rBRIEF compares single pixels, so a count is a bit of the descriptor. Using
`gaussian_blur` here left 140 bits of 126208 wrong, spread evenly over every
octave and every bit position: the signature of a comparison landing on a
tie rather than of a wrong pattern or a wrong angle. `gaussian_blur_float_taps`
is that second blur.

Reproducing `sepFilter2D` needs its shape and not just its precision.
`RowVec_8u32f` is a fused multiply-add chain from zero in kernel order;
`SymmColumnVec_32f8u` multiplies the centre tap and then folds each symmetric
pair with **one** fused multiply-add of their sum. Written the obvious way --
unfused, taps in order -- one pixel of one pyramid level came out a unit in
the last place high, landed on 134.50002 where cv2 landed on 134.5, and
rounded to 135 rather than 134. One bit of one descriptor of one
configuration, and it took the same work to find as the other hundred and
forty.

**A third function that is not a function of its input.** `sepFilter2D`'s
column pass rounds an exact half to even in its vector body, through
`v_round`, and away from zero in its scalar remainder, so its answer for the
last `width % lanes` columns moves with the vector width -- 32 with AVX2, 16
with SSE2. It joins `HSV2RGB` (2.56) and `fastGlobalSmootherFilter` (2.67).
It shows only for a dyadic kernel, which is what `sigma == 0` gives at size
nine or less: those make the whole float32 accumulation exact, so a half
lands on a half. At any other sigma the sum misses by some bits and the
rounding is never in question -- which is why ORB, at size 7 and sigma 2, is
exact anyway. `gaussian_blur_float_taps` takes the vector body, as
`hsv_to_rgb` and the float blur do.

**Two smaller traps.** `cv::ORB::create` takes `scaleFactor` as a **float**
though `ORB_Impl` stores a double, so a caller asking for 1.2 is asking for
1.2000000476837158; taking it as a true double put every level's scale about
a millionth out and moved keypoint positions in the fifth decimal. And
`KeyPointsFilter::retainBest` culls with `std::nth_element` followed by
`std::partition`, neither of which specifies its output order. What it
*selects* is well defined -- every keypoint whose response reaches the n-th
largest, ties included, which is what the `partition` is there to keep -- so
the set is reproducible and the order is not. The port returns detection
order and says so; a matcher pairs row i of the descriptors with keypoint i
and both are written the same way, so nothing downstream can tell.

## 2.70 StereoBM, a matcher that writes past the end of its rows

The port is exact -- 294 configurations, eleven image pairs against
twenty-one settings -- and the two things that took the work were both about
which of cv2's own answers to reproduce.

**There are two block matchers in `stereobm.cpp`, and they are different
functions.** `findStereoCorrespondenceBM` accumulates in `int`;
`findStereoCorrespondenceBM_SIMD` accumulates in `ushort` and is taken
whenever `preFilterCap <= 31 && SADWindowSize <= 21`, which the defaults
satisfy. They disagree at the ends of the disparity range: the scalar one
mirrors its cost array -- `sad[-1] = sad[1]`, `sad[ndisp] = sad[ndisp-2]` --
and interpolates a sub-pixel term there, while the vector one gives up and
returns the whole disparity. `stereo_bm` is the sixteen-bit one, and refuses a
`pre_filter_cap` or `block_size` outside the window rather than approximating
the other.

The argmin looks like it cannot be right and is. OpenCV's vector form keeps,
per lane, a running **maximum** of the block base at which that lane last
strictly improved, then takes a minimum over the lanes that tie. A lane's
last strict improvement is where its minimum is first attained, so the result
is the earliest disparity index at the minimum -- the same as the scalar
`if (currsad < minsad)` -- and it does not depend on the lane count. Same
shape as SGBM's eight-lane argmin (2.65), and worth recognising rather than
re-deriving.

**With a positive `min_disparity` the matcher writes past the end of each
row.** `lofs = ndisp - 1 + mindisp` and `width1 = width - rofs - ndisp + 1`,
so `lofs + width1` exceeds the width by exactly `mindisp`, and OpenCV walks a
pointer rather than an (x, y) pair: those columns land at the start of the
**next** row. It gets away with it because the rows below the valid rectangle
are filled with the sentinel *before* the matcher runs, not after, and
because the valid rectangle keeps a window's worth of slack at the bottom
edge so nothing leaves the buffer.

The wrapped values are visible in the output, and they differ from the
sentinel by a whole disparity step -- a caller reading a depth map there sees
a surface where the sentinel would say nothing. So the spill is reproduced,
as a write resolved through an absolute index rather than a column. Skipping
it instead left six pixels of a 120 by 160 frame wrong.

**A fourth function that is not a function of its input**, joining `HSV2RGB`
(2.56), `fastGlobalSmootherFilter` (2.67) and `sepFilter2D`'s exact halves
(2.69) -- and this one is a **race**, not a layout artifact. The stripes run
in parallel, so one stripe's spill into the next stripe's first row races that
stripe's own border fill. Six pixels of a 480 by 640 frame move between one
thread and four. `stereo_bm` reproduces the sequential answer, which is what
`cv2.setNumThreads(1)` gives; the verification runs cv2 that way and says so.

Two smaller things. The stripe count is `ceil(height / min(max(8e6 /
(width*ndisp), (wsz-1)*10), height))` -- from the image and the window, never
from the thread count -- and `cvRound(range.start * rows / nstripes)` is
handed an `int` already, so the division truncates before the round sees it.
And **`cv::StereoBM` does not scale its speckle range** where
`cv::StereoSGBM` does: SGBM passes `speckleRange * DISP_SCALE` to
`filterSpeckles` and BM passes `speckleRange` raw, so the same config number
means a sixteenth of a pixel in one and a whole pixel in the other.

Where the disparity range does not fit the image, cv2 returns its output
buffer **uninitialised** -- `FindStereoCorrespInvoker` sees an empty valid
rectangle and returns before writing anything -- so there is no answer to
compare against. `stereo_bm` fills the sentinel.

## 2.71 GrabCut, and an OpenCV function whose answer depends on process history

The port is exact -- 300 configurations, masks and fitted mixture models
both -- and the thing worth writing down is not in the algorithm at all.

**`cv::grabCut` is not a function of its input, and not by a rounding.** Its
two Gaussian mixtures are initialised by `cv::kmeans` with
`KMEANS_PP_CENTERS`, whose first centre and whose three candidate draws per
later centre come from `cv::theRNG()` -- a **global, mutable, thread-local**
generator. Anything else in the process that drew from it first moves the
seeding, and the seeding moves the segmentation: `setRNGSeed(1)` against a
fresh state moved **2986 of 10800** mask pixels on one 90 by 120 image, 28
percent. This is a different class from 2.56's and 2.69's vector-width
artifacts and 2.70's stripe race: those move a count on an edge, this moves a
quarter of the answer.

It also means `refine_detections:ocv_grabcut` had a property nobody would have
chosen: `cv::grabCut` advances the generator on every call, so **each
detection's mask depended on how many detections came before it in the same
process**. `grab_cut` starts each call from the state a fresh process has,
`0xffffffff`, so a detection's mask depends on that detection alone -- and the
four recorded `ocv_grabcut` golden cases, which compare masks by digest, pass
unchanged. The state is a parameter, defaulted, because reproducing cv2 at
more than one point is the only way to check the port at all: `cv2.setRNGSeed`
cannot reach `0xffffffff` from python, so a sweep has to move both sides
together.

Reproducing the seeding meant reproducing `cv::RNG`: multiply-with-carry with
`state = (uint32)state * 4164903690 + (state >> 32)`, where the conversion to
`unsigned` consumes one draw and the conversion to `double` consumes **two**.
That asymmetry is why the sequence cannot be recovered from the values alone,
and getting it wrong shifts every centre.

Three smaller things the port has to follow rather than improve:

* **The max-flow's traversal order is the answer.** A minimum cut is unique
  only up to ties, and which tie `GCGraph` lands on follows from the order the
  active list is drained, each vertex's edges being visited most-recently-added
  first, and the orphan list being a **stack**. So it is transcribed, down to
  the unused first edge pair that lets `edge ^ 1` mean the reverse edge and
  `edge == 0` mean none.
* **k-means does not re-assign labels on its last iteration**, so the labels
  it returns belong to the second-to-last centres; and an empty cluster is
  refilled by moving the single farthest point out of the largest cluster,
  with `<=` so the *last* farthest point wins a tie.
* `1.f / sqrt(det)` and `gamma / sqrt(2.0f)` are float literals over doubles,
  and `which_component` starts its search at component zero with a threshold
  of **zero**, so a colour every component gives probability zero lands in
  component zero rather than nowhere.

**The plane order does not matter, and that is provable rather than measured
into submission.** A permutation P of the colour axes sends each component's
mean to `P m` and its covariance to `P C P^T`, so the inverse becomes
`P C^-1 P^T`, the determinant is unchanged, and the Mahalanobis form
`(P d)^T (P C^-1 P^T) (P d)` is `d^T C^-1 d`. The edge costs are sums of three
squared byte differences, at most 195075, exactly representable in both float
and double. Checked over 54 configurations anyway, and RGB and BGR give the
same mask -- which is what let `ocv_segmenters.py` drop the BGR swap it had
been carrying for cv2.

Where cv2 asserts, so does this: a mask that leaves either side with no
pixels has nothing to fit a mixture to, and "probably background" counts as
background for that purpose.

## 2.72 The essential matrix, and why eight points is not five

`cv2.findEssentialMat` and `cv2.recoverPose` are the last cv2 calls in
`tools/calibrate.py` that are algorithms rather than a window. Two of the three
pieces ported cleanly. The third did not, and this is the measurement that
says so, so that nobody spends the week again.

**`recoverPose` and `decomposeEssentialMat` are exact.**
`geometry.decompose_essential` and `geometry.recover_pose` reproduce them on
noiseless data to 1.2e-06 of a degree of rotation and exactly zero of
translation direction, with every correspondence voting. Both are faithful
transcriptions, and two details in them are not decoration: the decomposition
negates `U` or `V` whose determinant is negative, because a decomposition is
free to hand back either and using one unchanged gives a **reflection** whose
"pose" triangulates a mirrored scene; and the chirality check bounds the depth
as well as its sign, because a point near infinity has a depth whose sign is
noise.

**`findEssentialMat` did not port, and the reason is structural.** OpenCV
samples five points and solves Nister's five-point problem: a 5 by 9 null
space, a 10 by 20 constraint matrix built from **200 machine-generated
polynomial expressions**, a tenth-degree polynomial through OpenCV's own
`solvePoly`, and up to ten candidate matrices per sample -- every one of them a
genuine essential matrix. The alternative, and what `geometry.find_essential`
does, is to sample eight, take the fundamental matrix and project it onto the
essential manifold by forcing its two non-zero singular values equal.

Against ground truth on synthetic scenes, that alternative is **better than
OpenCV in one regime and worse in another**:

| configuration | cv2 rotation | ours | cv2 translation | ours |
|---|---|---|---|---|
| noiseless, any baseline | exact | exact | exact | exact |
| 0.0002 noise, baseline 0.06 to 1.0 of depth | 0.19-0.37 deg | **0.03** | 0.08-2.5 deg | **0.01-0.22** |
| 0.001 noise, baseline 1.0 | 0.39 | 0.32 | 0.21 | 0.17 |
| 0.001 noise, baseline 0.06 | 0.36 | 0.54 | 2.5 | 3.4 |

and the mean hides the thing that matters. Over forty scenes at a twentieth of
the scene depth of baseline with 0.001 noise -- which is what a stereo rig
looking at something several baselines away actually presents -- the
translation-direction error has a **ninetieth percentile of 58 degrees against
OpenCV's 13**. The median is fine; the tail is not.

The cause is not the fit. An eight-point sample imposes the essential
constraint only *after* the solve, and at a short baseline the constraint
carries most of the information, so a sample can score well on Sampson error
and still be the wrong matrix. Two things were tried:

* **A non-linear refinement over `[t]_x R`**, five degrees of freedom, so no
  step can leave the manifold. OpenCV refines nothing at all, and this
  improves every configuration measured -- it halves the median translation
  error at the short baseline, 16.1 degrees to 9.7, and is why the low-noise
  rows above beat OpenCV. It does not touch the tail. **Kept.**
* **Re-collecting inliers from the refined model and refitting**, which is what
  LO-RANSAC does for exactly this shape of tail. It improved the median again,
  9.7 to 6.2 degrees, and introduced **180 degree rotation failures on two
  scenes of forty**: once the consensus set is allowed to move, the essential
  matrix's twisted-pair ambiguity gets a chance to resolve the wrong way.
  Strictly worse. **Reverted**, and the code says so where someone would
  otherwise add it back.

So `find_essential` ships as the better estimator where the baseline is a fair
fraction of the depth or the features are well localised, with the regime
stated in its docstring, and **`tools/calibrate.py` still calls
`cv2.findEssentialMat`** -- because it lives in the regime where it must.
Closing that means the five-point solver and nothing less: `five-point.cpp`'s
generated algebra, `solvePoly`, and `ptsetreg.cpp`'s RANSAC, which is
reproducible -- OpenCV's registrator seeds `RNG((uint64)-1)`, a fixed seed, so
`findEssentialMat` is seed independent, verified over five seeds with 35
percent gross outliers -- but is around a thousand lines, most of it
transcription.

**The judgement, since it is the kind that should be written down rather than
re-argued:** that work removes no dependency. `calibrate.py` keeps its cv2
import for highgui either way, and the `opencv-python-headless` declaration is
blocked on the vendored packages, not on this. It is worth doing when someone
wants five-point pose estimation for its own sake, and not to finish the
removal.

## 2.73 `_FULL` is a different road through `cvtColor`, not a rescaling

`mmcv.image.adjust_hue` is the one caller in the vendored packages that asks
for `cv2.COLOR_BGR2HSV_FULL` -- the same HSV conversion with the circle spread
over the whole byte, 0..255, rather than over 0..179. The obvious reading is
that `_FULL` is the ordinary conversion with one constant changed, so
`rgb_to_hsv` and `hsv_to_rgb` took a `full` flag and the constant was changed.

Three things came out of measuring that, and none of them is a rescaling.

**The two directions do not use the same range.** `COLOR_RGB2HSV_FULL` spreads
the circle over **256** and `COLOR_HSV2RGB_FULL` reads it back over **255**.
Both are in OpenCV's own `cvtColor` dispatch, a line apart. So the pair is not
an involution even in principle: hue 255 forward is unreachable and hue 255
back is red, the same as hue 0. Reproduced as it is, in both halves. The
forward table is exact over every one of the 16777216 triples; substituting 256
in the inverse is wrong on 34 percent of the pixels of a random block, which is
how the asymmetry was found rather than guessed.

**The inverse rounds where the half-degree one truncates.** Finding 2.56
recorded that `COLOR_HSV2RGB` truncates in its vectorised body and rounds in
the scalar tail, so its answer depends on the width of the row. `_FULL` does
not have that split: it rounds everywhere, on a 256-wide row as on a 1-wide
one. The cause is now nameable -- the SIMD body is written for a hue that fits
the fixed point 180 allows, `_FULL`'s does not fit it, and so `_FULL` takes the
scalar road every time. Over a 256 by 256 block of reachable triples,
truncating is exact for the half-degree code and wrong on 34 percent of the
plane values for `_FULL`; rounding is exactly the other way round. Each branch
therefore gets the store that is right for it, and the comment in `color.h`
says which and why.

**What is left is 88 of the 50331648 plane values** on an exhaustive sweep of
every legal `_FULL` triple, every one of them a count either side, and every
one of them a value landing within a millionth of a half. `42.50001907`
rounding to 43 here and 42 there is a last-bit disagreement in a float that
reaches a tie, not a difference in the algorithm. Fusing the `1 - s*h` product
(which is what the half-degree path needs, finding 2.56 again) moves it from 88
to 89, `v - v*s*h` does not move it, and neither does any other association
tried. Recorded rather than chased: the half-degree pair, which is what every
VIAME caller uses, stays exact over all 16777216 triples, and the one consumer
of `_FULL` is a training-time hue jitter.

## 2.74 Three bugs under `RETR_CCOMP`, and one difference that is OpenCV's

`mmdet.core.mask.bitmap_to_polygon` is the one caller in the vendored packages
that asks `findContours` for a hierarchy: it wants `RETR_CCOMP`, every border
of every component, and then reads one column of the hierarchy to decide
whether the mask has holes. `find_borders` has done `RETR_CCOMP` since the
contour work, so wiring it up looked like a wrapper. Comparing it against cv2
over two and a half thousand random masks and a handful of built ones said
otherwise, three times over.

**LNBD does not reset on background.** Suzuki and Abe carry `LNBD`, the last
border number seen on the current scan line, and use it to decide a new
border's parent. `find_borders` reset it to 1 at every background pixel. It is
cleared at the **start of a row** and nowhere else: a run of background in the
middle of a line leaves it alone, so a hole that begins after a gap still finds
the outer border that claimed a pixel earlier on that line. Resetting it
orphaned such a hole, and the symptom was a hole coming out before the
component it belongs to.

**A hole can begin on a pixel a border has already numbered**, and if that
pixel is the first foreground one on its line there is no "last" border to ask
-- the line opened with background, which carries no number. The pixel's own
label is the answer: the border that wrote it is the one the hole is inside.
Without that, cv2 found four holes in an 8 by 8 noise mask where this found
one.

**The flattening walked one level of children and dropped the rest.** This is
the one that mattered. `RETR_CCOMP` is a two-level tree *by definition* --
OpenCV's own documentation says a contour inside a hole of a component is put
back at the top level -- so an outer border is a root however deep the nesting
goes. `find_borders` filed every border under the parent Suzuki and Abe gave
it, which for an island inside a ring's hole is the hole border, and then
emitted only roots and their children. The island was traced and silently never
returned. A ring with a solid island in it gave two borders where cv2 gives
three; a ring inside a ring gave two where cv2 gives four.

With all three fixed, over 2500 random masks at four sizes plus the built
cases -- a ring, a ring in a ring, an island in a ring, a single pixel island,
and separated blobs -- **the borders, their points and their hole flags are
identical to cv2 on every mask**. Nothing differs in content or count.

**What is left is the order, and it is OpenCV's own doing.** The sequence
differs on 1041 of the 2500 when a component has more than one hole. The order
`find_borders` produces is OpenCV 4's, and OpenCV 4's source says why:
`cvInsertNodeIntoTree` prepends each new node to its parent's child list and
`cvTreeToNodeSeq` then walks the tree depth first, so roots come out in reverse
discovery order and each root's holes follow it, also reversed. OpenCV 5.0
reimplemented `findContours`, and its order is none of the three arrangements
tried: reversing both levels matches it on 1459 of 2500, reversing only the
roots on 425, and reversing nothing on 275. Reversing both is kept and the
difference recorded, because pinning our output to one OpenCV minor version is
the opposite of the point of the exercise.

`bitmap_to_polygon` reads the flag and draws the whole list, so the order does
not reach it; `blobs.py` and `mask_contours` iterate without caring.

## 2.75 The mean shift's pyramid, and four exact pieces that do not close it

`imgaug`'s `MeanShiftBlur` and `Cartoon` call `cv2.pyrMeanShiftFiltering`, the
last function standing between imgaug and no OpenCV. Four separable pieces of
it were reproduced **exactly** and the fifth was not, and the honest place to
stop is worth recording because the fifth is the only one left.

**The mean-shift core is exact.** Each pixel walks to the mean of the
neighbours within `sp` of its position and `sr` of its colour and repeats; the
integer window, the squared-distance test against `round(sr*sr)`, the rounded
centroid, OpenCV's two-part stopping rule -- either nothing moved, or the
spatial step plus the squared colour step is within epsilon -- and its
clamping of the iteration count to `[1, 100]`. Against `cv2` at
`maxLevel = 0`: **0 of 388800 values differ on a real 270 by 480 frame**, and
0 on four random blocks at four `sp`/`sr` pairs.

**`pyrDown` is exact**, the separable `1 4 6 4 1` at a gain of 256 with the
reflecting border and a half added before the shift, on every size measured
including odd ones.

**`pyrUp` is exact, once the grid is right.** The rule is not the obvious one:
the filter runs on the **full `2n` grid** and the result is then cropped to the
requested size, which may be `2n` or `2n - 1`. Reflecting inside an odd grid
instead -- which is what "filter at the output size" means -- disagrees with
cv2 on about four percent of the pixels by up to nine counts. Seven shapes,
even and odd on each axis, agree exactly under the cropping rule and three of
the seven disagree under the other.

**The combination does not come out.** OpenCV's default is `maxLevel = 1`: it
mean-shifts the half-size image, upsamples that result as an initial guess,
builds a mask of where the guess disagrees with itself, dilates it, and
re-shifts only the masked pixels. The top level reproduces exactly -- checked
directly against `cv2` at that size -- and `pyrDown` feeds it exactly, so the
missing piece is the combination rule alone. More than forty arrangements were
tried over the free choices: which image the window reads, which colour the
walk starts from, the mask threshold (`16`, `round(sr*sr)`, four times it),
its sense, a one-pixel offset in the mask's indexing that OpenCV's pointer
arithmetic suggests, and what an unmasked pixel keeps. **The best of them
still differs on 24 percent of the values**, and cv2's own `maxLevel` 0, 1 and
2 differ from each other by up to 143 on the same input, so there is no
arrangement that is nearly right.

So `mean_shift_blur` is `maxLevel = 0`, exactly, and refuses anything else
rather than approximating it. The two imgaug call sites are patched to ask for
`maxLevel = 0` explicitly, with a comment saying why. **The cost, measured on a
photograph rather than on noise**: cv2's level 0 and level 1 differ by 0.6 of a
grey level on average, with a 99.9th percentile of 15 and a worst case near
50. That is a real difference in an augmenter's output and not a rounding one,
which is why it is written down here and at both call sites rather than
quietly absorbed.

What would close it is OpenCV's `segmentation.cpp`, read rather than recalled.
Nothing else is missing.

## 2.76 A guard against a missing reference skipped tests of our own code

`surf_is_available()` asked whether the installed `cv2` could build a SURF
detector, and skipped when it could not. No wheel on PyPI is built with the
non-free modules, so it could not, anywhere. But `ocv_SURF` had been VIAME's
own C++ since the port that exists *because* no wheel ships it, and the
tests behind the guard called that and nothing else. Four unit tests and the
`ocv_SURF` golden cases had never run on any machine.

Two more of the same kind fell out the same day: a highgui probe in front of
a viewer that is Tk and Pillow, and an `importorskip( 'cv2' )` at the top of
a test for a package that does not import it.

**A skip has to be conditioned on what the test uses.** When an
implementation moves from a library into the tree, every skip that named the
library is now wrong in the direction nobody looks: it still says "skipped",
which reads as "cannot be run here", and the suite is green.

Un-skipping found what the skip had been hiding, which was small: the SURF
descriptors differ from the recording by 1.9e-02 at worst, cosine similarity
0.99941, against the 0.9964 the port was accepted at. The keypoints are
exact to one float32 ULP. The tolerance is per member for that reason -- one
number for the case would have been the loosest of them.

## 2.77 A file that moves loses the compile definitions of where it was

`measure_objects_process.cxx` guarded a feature with `#ifndef
VIAME_ENABLE_OPENCV` and threw. On `main` that name is in
`AUX_COMPILE_DEFINITIONS` for `plugins/core`, so the throw fires in a build
without OpenCV. Phase 2 moved the file to `library/measurement`, where
nothing defines it, and the `#ifndef` became unconditionally true. Five
shipped configs ask for the feature. All five threw at configure time, from
the day of the move.

A CMake variable and a preprocessor macro of the same name are two things,
and only the directory's `CMakeLists.txt` connects them. `git mv` does not
carry it. **After a move, grep the moved file for `#if` and find each name's
definition in the new directory.** A name with no definition is not an
error to the compiler -- `#ifndef` of nothing is true.

## 2.78 `pipe-check` resolves; it does not configure

Already noted in 2.31 that "resolved" is weaker than it sounds. This is the
other half: a pipeline whose every name resolves can still be one that
cannot be built, because `_configure` has not run. 2.77 was invisible to
every baseline for that reason, and so was 2.79.

258 pipelines resolve and 16 are run end to end by the golden suite. The
other 242 are checked for spelling. P12-T01.

## 2.79 A package that declares is not scanned, so a merge can lose a process

On `main` a python process registers by being imported during the module
scan. Here a package that has a declaration list is not scanned at all --
that is where the startup time went -- so a process that is defined, has its
`__sprokit_register__`, and is not in the list, does not exist.

`compute_curved_measurements` arrived in a merge with its class, its hook
and two add-on pipelines that select it. `baseline:pipes` recorded the
pipeline as failing, because it was, and from then on the comparison agreed
with itself. **A baseline recorded after a regression protects the
regression.**

`baseline:declared_processes` reads the source and needs no install. It is
scoped to packages that declare something, because a package that declares
nothing -- `viame.processes` -- is still scanned, and its four processes
were the false positives that said so.

## 2.80 `registry.json` is `main`'s surface, and regenerating it erases the contract

`tests/baseline/README.md` said to regenerate it. A fresh dump has 229 fewer
names, every one of them covered by `removed.json` -- which holds a phase
and a reason for each of the 157 implementations this branch no longer
registers. The baseline is not what this build provides. It is what `main`
provided, and the contract is the difference between the two files,
explained. Regenerated, the reasons describe nothing.

Nobody had followed the instructions, which is the only reason the file was
intact.

Two things to carry. A deliberate default change has **no tolerance lane**:
`removed.json` takes whole names and `pending.json` takes what is coming
back, so a changed default means editing that one entry. And
`registry-dump` without `--introspect` records an error for every python
algorithm, which the comparison then skips -- finding 1.35, which the
README's commands reproduced.

## 2.81 Spelled as segments, a path survives the substitution that was meant for it

Moving `tests/golden` was a `git mv` and a substitution of the string. Six
test modules build the path as `os.path.join( HERE, "..", "..", "tests",
"golden" )`, which does not contain the string. They failed loudly, on a
missing file, and were the easy ones.

The one that did not fail loudly: `test_golden.py` loaded the removals list
from `HERE/../baseline/removed.json` and **treated a missing file as an
empty table**. One directory deeper, three cases that skip on purpose
started failing with "could not find factory", which reads like a broken
build.

After a move: grep for the directory's *name* as a quoted word, not only
for its path; and a loader that returns empty for a missing file is a
loader whose file can go missing. That one raises now.

## 2.82 CMake does not delete what it stopped producing, and python prefers the stale one

The fold made 56 extension modules into one and gave each a one-line `.py`
that re-exports its submodule. The 56 `.so` files stayed -- in the staging
tree, because CMake does not remove an output it no longer has a rule for,
and in the install, by 1.9. Python's finder tries an extension before a
source file. So `import viame.types.query_result` reached a library from
before the fold.

Nothing failed at import. What failed was the first binding changed after
the fold: the property was in `_types.so` and the caller was reading a file
three days older than everything around it.

`viame_fold_python_package` removes them at configure time, **only where
the shim is already in place**. One of the directories is the install
prefix, and deleting an extension whose replacement has not been installed
yet would leave a configured, unbuilt tree with neither.

## 2.83 With nothing named, pip installs both OpenCV distributions

Removing the declaration and its two exclusions does not leave the lock
without OpenCV. `ultralytics` requires `opencv-python`; `albucore`,
`albumentations` and `kwimage[headless]` require `opencv-python-headless`.
Both resolve, at the same version, and both write `cv2/`. Whichever pip
installs last is what `import cv2` gets.

The full build needs `libGL.so.1`. The runtime image installed `libsm6`,
`libice6` and `libxext6` -- what the headless build wants -- and no
`libgl1`, so an image where the full build landed last would have failed on
`import ultralytics`. The exclusions had been what prevented that, and
nothing said so.

## 2.84 A flag nothing declares is not a flag nothing reads

Three kinds, and the difference decided what happened to each:

* **Documented, never declared, never read**: `VIAME_ENABLE_VXL`,
  `VIAME_ENABLE_TENSORRT`. Setting them is silent. The second was named in
  runtime error messages.
* **Never declared, read**: `VIAME_BUILD_DIVE_FROM_SOURCE`. Read by
  `viame_dive.cmake`, and a cache variable passed with `-D` works whether or
  not an `option()` names it. A check that counted declarations called it
  dead.
* **Set by a build script, read by nothing**: eight, in the Windows
  scripts. Two name building torch from source, which was removed in P1 and
  is **wanted back** -- the index publishes `cu126` and `cu130`, and any
  other CUDA has no wheel.

The third is the one to carry. A removal recorded in the ledger as done
read as a decision, and it had been a deferral: the capability went with
the superbuild because the superbuild was going, not because nobody wanted
it. **What a removal says about intent is nothing.** Report the flag, say
what reads it, and leave it.

## 2.85 A generated binding spelled a typedef's linux underlying type

`int64_t` is `long` on LP64 linux and `long long` on Windows; `size_t` is
`unsigned long` and `unsigned long long`. Four generated binding files had
the linux spelling baked in where the header says `frame_id_t`,
`landmark_id_t` or `size_t`:

* `filter_features_trampoline_python.txx`, `std::vector<unsigned long>&`
  against the header's `std::vector<size_t>&`
* `match_descriptor_sets_trampoline_python.txx`, `std::vector<long>`
  against `std::vector<frame_id_t>`
* `resection_camera_python.cxx` and its trampoline,
  `std::unordered_set<long>*` against `std::unordered_set<landmark_id_t>*`

On linux these are the same type and the code is correct by coincidence. On
MSVC the trampoline's `override` overrides nothing (C3668), the `.def` cast
has no matching overload (C2440), and a pybind11 `type_caster` for a
half-formed trampoline then fails inside pybind11's own headers -- which is
where the error is reported, three files away from the cause.

**A cast or an override written in a binding names a type twice**: once in
the header and once here, and only one of them is maintained. Spell the
typedef, never what it resolves to on the machine in front of you.

## 2.86 `MSVC` is true for Ninja, and that split the output directories

`CMakeLists.txt` set `CMAKE_CONFIGURATION_TYPES` to "Release" under `if(
MSVC )`, meaning it for Visual Studio. `MSVC` is also true for Ninja with the
MSVC toolchain, where the variable has no generator to serve -- but
`viame_add_library`'s per-config `RUNTIME_OUTPUT_DIRECTORY_<CONFIG>` loop
iterates it. So the libraries went to `bin/Release` and the executables,
which have no such loop, stayed in `bin/`. Nothing could load `viame.dll`.

The predicate for "am I a multi-config generator" is the global property
`GENERATOR_IS_MULTI_CONFIG`, not the compiler. The comment above that loop
said "Not exercised on this machine; the Windows CI is the only thing that
reads these" -- it was exercised the first time anyone built with Ninja on
Windows, and it was wrong.

## 2.87 Test discovery runs the test, at build time, with no environment

`gtest_discover_tests` defaults to `POST_BUILD`: it executes each test
binary as part of the build to enumerate its cases. Every VIAME test
executable links libpython through libviame, and at build time nothing has
put the standalone interpreter's `python3X.dll` on PATH. All 39 of them
exited `0xC0000135` -- STATUS_DLL_NOT_FOUND -- and each failure was a build
failure, so nothing downstream of the tests built either, including the
install and the wheel.

`DISCOVERY_MODE PRE_TEST` moves enumeration to ctest time, when the setup
script has been sourced. The general rule: **discovery is a run, so it needs
whatever a run needs.** On linux the RUNPATH supplies it and the default is
fine, which is why this had never come up.

## 2.88 cmd.exe parses its own program name, and CMake writes it with slashes

A test defined as `COMMAND cmd /c script.bat` fails with "The syntax of the
command is incorrect" before the script is opened. CMake stores a test's
executable with forward slashes -- `C:/Windows/System32/cmd.exe` -- and
`file( TO_NATIVE_PATH )` does not survive `add_test`, which normalises it
back. cmd re-parses its whole command line including the program name and
reads the `/` in `/Windows` as the start of a switch.

Measured directly: the same argv with `C:\WINDOWS\system32\cmd.exe` runs the
script, and with `C:/WINDOWS/system32/cmd.exe` does not.

`COMMAND ${CMAKE_COMMAND} -E env cmd /c script.bat` works, because there
`cmd` is an argument rather than the test's executable and stays a bare
name. Two smaller things fell out on the way: the command has to be a
generated `.bat` rather than `cmd /c "call x.bat && y"`, since ctest quotes
arguments by the C runtime's rules and cmd does not read them that way; and
the POSIX branch had been running `call` under `bash`, which is where this
started -- "call: command not found", 192 tests.

## 2.89 A case-insensitive filesystem merged two site-packages into one

`viame_project.cmake` set the install path to `lib/python3.X/site-packages`
on every platform. Windows python has no version level: it is
`<prefix>/Lib/site-packages`, which is what the interpreter reports and what
`python_site_packages` already held -- the `kwiver` shim and `viame.egg-info`
were installed there correctly.

So the install had the package in `Lib/python3.12/site-packages`, by
`lib/` folding into the `Lib/` already there, and its own egg-info one
directory away in `Lib/site-packages`. Only the second is on an
interpreter's path; the first worked solely because the setup script put it
on `PYTHONPATH`, and the wheel's contents file -- which had guessed the
native layout, correctly -- matched nothing and packed no python at all.

**A wrong path on a case-insensitive filesystem does not fail, it merges.**

## 2.90 An embedded interpreter does not inherit the environment it was installed into

The wheel's `viame` and `kwiver` entry points set PATH, `VIAME_INSTALL` and
`KWIVER_PLUGIN_PATH` and then run the native tool. The tool embeds CPython,
and an embedded interpreter computes `sys.path` from the interpreter it
links -- the base python -- not from the environment pip installed the tool
into. `import viame` failed inside the tool.

What that costs, measured on a wheel installed into a clean venv: 7
algorithms, 22 processes, one scheduler and one python module absent from
`registry-dump --introspect`. **The tool still exited 0**, and the only sign
was two WARN lines about a module not being found.

The launchers put `sysconfig.get_path( "purelib" )` on `PYTHONPATH` now, on
both platforms, and `test_build_wheel.py` fails without it.

## 2.91 python-build-standalone ships what CPython ships, which is no setuptools

CPython stopped bundling setuptools at 3.12. `cmake/packaging`'s `setup.py
egg_info` needs it, and a system python usually has it from the
distribution, so this only appears once `VIAME_PYTHON_STANDALONE` provides
the interpreter -- on any platform, not just Windows. The build gets three
hundred files in before the target that needs it runs.

`viame_python_standalone.cmake` installs a pinned setuptools into the
interpreter it unpacked. `build_matrix.sh` had already met this from the
other direction and was doing it per-interpreter by hand.

## 2.92 A rename turned an alias into a self-reference, and only MSVC said so

`namespace algo = kwiver::vital::algo;` became `namespace algo =
viame::algo;` in P11. In the 15 files where it sits at global scope that is
still a useful alias. In the four where it sits inside `namespace viame` it
declares `viame::algo` to be an alias for `viame::algo`. GCC accepts it;
MSVC is right to reject it (C2386).

A mechanical rename cannot see scope. **After one, the lines worth re-reading
are the ones whose whole content was the old name.**

## 2.93 Escaping every backslash is not how Windows quotes an argument

Finding 1.25 said the Windows branches of `register.cxx` and
`python_script_applet.cxx` should be read rather than trusted before the
branch claims Windows support. The first one's buffer bug was already fixed.
The second had this, building the command line for `CreateProcessA`:

    for( char const c : arg )
    {
      if( c == '"' || c == '\\' ) { command_line.push_back( '\\' ); }
      command_line.push_back( c );
    }

A backslash is only an escape when its run reaches a `"`. The parser on the
other side collapses `2n` backslashes before a quote to `n`, and leaves every
other backslash exactly as it is -- so doubling all of them arrives doubled.
`C:\Users\Matt Dawkins\script.py` came out as
`C:\\Users\\Matt Dawkins\\script.py`.

The argument is only quoted when it contains a space, which is precisely when
it is most likely to be a path, so the bug was aimed at the case it would be
used for. Checked, rather than reasoned about, against
`CommandLineToArgvW` -- the parser that reads it back: six cases, the old code
wrong on three.

**Neither of these was going to be found by testing**, on a platform with no
CI, in code that compiles only there. Reading them was the whole of the
method, and it was worth doing twice.

## 2.94 A wheel's tools are not one level below the prefix, and the config search assumed they were

`pipeline_runner` builds its config search path from
`get_executable_path() + "/.."`, which in an install means `<prefix>` and
finds `<prefix>/configs`. A wheel puts the tools in `{data}/libexec` on POSIX
and `{data}/Library/bin` on Windows -- beside their libraries, which is what
the loader needs -- and the configs in `{data}/configs`. So that last search
location pointed at `<env>/Library` and missed them.

The symptom is specific and misleading: `viame runner /abs/path/to/x.pipe`
fails on the *first `include`* with "could not be found in search path",
naming a file that is sitting next to the one it just read. It works from
inside `configs/pipelines`, because the working directory is always searched
first -- so whether the wheel works depends on where the caller is standing.

The launchers set `KWIVER_CONFIG_PATH` now. **What made this invisible until
a pipeline was actually run**: `pipe-check` and the golden suite both run
with the tree's own layout, where the assumption holds.

## 2.95 A config key was dropped in the port, and it changes the answer

`detector_motion_three_frame_diff.pipe` sets
`detect_heat_map:closing_radius`. Both branches ship that pipeline, byte for
byte. `detect_heat_map` here declares ten parameters and that is not one of
them, so the process refuses the key -- "not required or desired:
closing_radius" -- and the pipeline cannot be configured at all. On `main`
the algorithm comes from the kwiver submodule, which does accept it.

It is not a spelling difference to be waved through. Measured on the desktop
build over a nine-frame sequence, the same pipeline gives **78 detections at
`closing_radius 0` and 109 at `4`** -- so a version that silently defaulted
the key would be worse than one that refuses it.

`morphology.h` already has the erode and dilate a closing is built from, so
what went missing is the parameter and its application, not the primitive.
Restoring it needs kwiver's element shape and default to match, which is not
in this tree -- recorded rather than guessed at.

**This is the shape finding 2.78 predicted**: resolution is not
configuration, and this is one of the 242 pipelines checked only for
spelling. It was found by running the pipeline, which is what P12-T01 is for.

## 2.96 What the ported algorithms actually agree on, measured against a release

`main`'s v0.23.3 Windows desktop build and this branch's wheel, same
pipeline file on each side, same inputs:

| pipeline | result |
|---|---|
| `detector_simple_hough` | identical, byte for byte, apart from the export timestamp |
| `detector_gmm_motion` | same detection, same bbox, same class; one polygon vertex of 21 differs by one pixel |
| `detector_calibration_target` | 240 corners, same count per frame; 95 bit-identical, 89.6% within 0.01 px, 99.2% within 0.5 px, median 0.001 px, two corners in one frame at 1.07 and 3.27 px |
| `detector_motion_three_frame_diff` | refuses to configure on this branch; see 2.95 |

Corner *detection* agrees exactly -- same corners, same count, same order.
What differs is sub-pixel refinement, at a scale consistent with the
tolerances the port was accepted at, plus two outliers worth a look before
anyone calls the calibration path finished.

A caution on method: comparing the two CSVs row by row put the worst
displacement at 111 px, which is not a disagreement about where a corner is
but about what order to list them in. Matched nearest-neighbour within a
frame, the worst is 3.27 px. **Row order is not part of the contract.**

## 2.97 The ported file_system was POSIX-only, and every splitter went through it

`library/algorithm_framework/util/file_system.cxx` declared
`constexpr char separator = '/'` and every path function looked for that and
nothing else. On Windows `filename_path( "C:\dir\x.jpg" )` found no
separator and answered that the path has no parent directory.

What that cost: `image_io::save` validates the containing directory before
writing, got the empty string back, and threw `path_not_exists` with nothing
after the colon -- so `filter_enhance` and `filter_debayer` wrote no images
at all, and the message named no file to go and look at. The writer had the
right name the whole time; the debug log says
`Writing image to file "fish_1_seq_01.jpg"` immediately before the throw.

kwiversys, which this replaced, worked in forward slashes throughout and
converted on the way in. `normalised()` does that now, which is a two-line
change in the one function everything already funnels through. Windows APIs
and `std::filesystem` both accept forward slashes, so no caller had to know.

**Two hundred call sites were ported against a separator constant, and the
constant was wrong on a platform nobody had compiled.** The unit tests did
not catch it because they were written on Linux with POSIX paths, where the
constant is right.

## 2.98 The chessboard finder finds two boards in six, and calibration says nothing

`utility_calibrate_single_camera` exits 0 on this branch and writes only
`tracks.csv` -- no `calibration.json`, no `intrinsics.yml`. The desktop
release writes all three from the same six images.

The chain: `ocv_calibration_targets.detect_chessboard` is tried first, and
`detect_dots` is the fallback. Called directly on the six
`checkerboard_8_5` images, the chessboard finder returns true for **two of
them** and false for four; OpenCV's `findChessboardCorners` finds all six.
Where it fails the dot detector picks up 39 or 41 blobs, which look like
corners and are emitted as detections -- but `world` is only computed on the
chessboard path, so those frames carry no `stereo3d_x/y/z` notes. The
calibrator needs the 3D correspondences, finds one frame's worth, and logs
"No valid calibration points found in tracks" at a level nothing treats as
failure.

Counted: 40 corners with world coordinates on this branch, all from the last
frame; 240 on the desktop, 40 from each of six.

**The fallback is what makes this quiet.** Without it the pipeline would
have failed on the first frame and said why. With it, every stage downstream
gets plausible input and the only sign is a message in the log and two files
that were never written.

`detector_calibration_target` is not affected and agrees exactly -- 39, 41,
41, 41, 39, 39 corners per frame on both sides -- because that pipeline is
configured for dots, so both take the same path.

**It is not only the quiet one.** On the stereo boards the same failure
takes a pipeline down outright: `stereo_detect_calibration_target` emits 301
corners of which 162 carry world coordinates, against 432 of 432 on the
desktop, and `stereo_calibrate_cameras_default` and `_fast` then die in the
`cameras_calibration` process with `LinAlgError: SVD did not converge`.
Degenerate correspondences, from the same fallback. Three pipelines, one
cause.

## 2.99 What the second sweep agreed on, and what a pixel difference is worth

Nineteen more pipelines through both sides. No wheel-only failure survived
the separator fix; the ones that still fail, fail on both, and do so because
the input does not suit them (`filter_default`, `filter_extract_chips`,
`common_image_stabilizer`, `transcode_default`, and the three utilities that
want detections they were not given).

Images, compared as pixels rather than bytes -- the encoders differ, so a
digest comparison says only that:

| pipeline | max abs | mean abs | pixels differing |
|---|---|---|---|
| `filter_split_left_side` | 3 | 0.034 | 2.7% |
| `filter_debayer` | 3 | 0.037 | 2.8% |
| `filter_enhance` | 40 | 1.14 | 66% |
| `filter_normalize_16bit` | 84 | 0.84 | 50% |

The first row is the floor: splitting an image is a crop, so what it
measures is the JPEG decoder, and ±3 is what two decoders disagree by. The
other rows are that floor amplified -- CLAHE turning a rounding difference
into a visible one is finding 2.35, already known. **A pixel difference in a
filter chain is a statement about the decoder until proven otherwise**, and
the way to prove otherwise is to run the cheapest operation in the chain
first.

`filter_normalize_16bit` at 84 is the one worth a second look, since it is
amplifying more than the others.

## 2.100 "Fails on both sides" was mostly the harness, and saying so cost a sweep

Seven pipelines failed on the wheel and on the desktop release alike, and
were set aside as "the input does not suit them". Six of them ran on both
sides once given what they ask for:

* `filter_default`, `filter_extract_chips`, `transcode_default` are
  templates -- `:file_name [INSERT_ME]` on a `read_object_track` or
  `detected_object_input`. They want a VIAME CSV, and `-s
  track_reader:file_name=...` is all that was missing.
* `utility_link_detections_default`, `utility_add_segmentations_watershed`
  and `utility_max_points_per_poly` read `detections.csv` from the working
  directory by default. Putting one there was enough.

The seventh, `common_image_stabilizer`, is a fragment: one `stabilize_image`
process, no input and no output. It is an `include`, and running it alone is
not a thing that can work.

**Symmetric failure is weak evidence.** It rules out a difference between
the two builds and nothing else -- and here it was concealing a real defect
on one side, because once the six were driven properly
`utility_link_detections_default` turned out to fail on the *desktop* and
pass on this branch: v0.23.3 ships that pipeline including
`common_seamap_tracker_v2.5.pipe`, which is not in the release. This branch
includes `common_default_tracker.pipe`, which is.

## 2.101 Where the two builds stand, over 33 pipelines

Everything runnable from the shipped set that needs no model, driven with
the inputs it asks for, both sides using their own copy of the pipeline.

**Wheel-only failures, all one cause:** `detector_motion_three_frame_diff`
(2.95, the dropped `closing_radius`) and
`stereo_calibrate_cameras_{default,fast}` (2.98, the chessboard finder).
`utility_calibrate_single_camera` is a fourth, and the worst of them,
because it exits 0.

**Exact agreement:** `detector_simple_hough`, byte for byte.
`detector_calibration_target`, the same corner counts per frame.
`utility_empty_frame_lbls_auto` and `_fixed_interval`, identical CSVs.

**Agreement within a documented tolerance:** calibration corners at a
median 0.001 px; the GMM contour at one vertex of 21 out by a pixel; the
watershed mask at 0.53% of its area, with the contour simplified to 38
vertices against 34.

**Image outputs** agree to a ±3 JPEG-decode floor, amplified by CLAHE to 40
and by 16-bit normalisation to 84. Video and JPEG outputs differ as bytes
in every case and that means nothing: the encoders are not the same code.
Comparing them as pixels is the only comparison worth making, and a lossless
format -- `filter_split_left_side` writes PNG -- is what tells you where the
floor is.

## 2.102 A threshold that was right on drawn boards and wrong on photographed ones

`detect_chessboard` found two of six standard `checkerboard_8_5`
photographs where OpenCV finds all six (2.98). The cause was one constant:
`MEETING_TOLERANCE`, how close two squares' corners have to be before they
are taken to meet, at 0.3 of a square's size.

The diagnosis is worth the method. Counting quads, links, placements and
corners per image separates four candidate failures into one: on the boards
that failed, *all 27 squares of the polarity were found* and only the links
between them were short -- 37 of 40 on one, 33 on another. Measuring the
gap of every rejected pair as a multiple of the tolerance then said which
way to move it: every miss was at 1.01 to 1.6 times, and **none was
ambiguous** -- not one pair had two candidate corners inside the tolerance
at any setting tried. A too-tight threshold, not a wrong rule.

At 0.6 the boards go 2 of 6 to 6 of 6. The value is not tuned to the edge:
the mono set is flat at 6 of 6 from 0.6 to 1.0, and the stereo set -- which
did not choose it -- is flat from 0.3 to 0.8 and falls off above 1.0. 0.6
sits inside both plateaus.

**Why the synthetic suite never caught it.** `test_chessboard.py` renders
boards through a known homography and finds 30 of 30, matching cv2. A drawn
board's corners land where the arithmetic puts them; a photographed one's
are moved by blur, noise and JPEG, which is exactly the error this
tolerance absorbs. The suite is unchanged at 19 of 19 at the new value --
it could not have failed at either. **A generated fixture tests the
algorithm and not the constant that makes it work on real data.**

What it fixed, beyond the detection count:
* `utility_calibrate_single_camera` writes `calibration.json` and
  `intrinsics.yml` again instead of exiting 0 with neither.
* the corner agreement with the release improved from 89.6% within 0.01 px
  with outliers at 1.07 and 3.27 px, to 98.8% within 0.01 px and a worst
  case of 0.69 px -- the outliers *were* the fallback, not sub-pixel noise.

## 2.103 What is still different, and why each one is left

**The stereo boards, 3 of 8.** Not the same cause: there the quad detection
itself is noisy -- 78 to 94 quads where 35 are expected, and the lattice
recovers 45 to 53 corners of 54. The tolerance does nothing for it, in
either direction. Fixing it means improving `_quadrilaterals` against
low-contrast photographs, and the honest way is to extend the synthetic
generator in `test_chessboard.py` with noise and blur until it reproduces
the failure, then work against that. Tuning the filter against eight
photographs would fit those eight. `stereo_calibrate_cameras_{default,fast}`
stay down until then, with `LinAlgError: SVD did not converge`.

**Single-camera intrinsics, about 3%.** fx 245.2 here against 253.4 on the
release. It is not noise: this implementation's fx equals its fy exactly and
its principal point is the image centre to two decimal places, so the
progressive fit has fixed the aspect ratio and the principal point, and the
release's has not. That progression -- full model, then aspect if within one
per cent, then principal point if within five -- is deliberately reproduced
from `calibrate_stereo_cameras.cxx`, and whether the single-camera path in
the release runs it is not answerable from this tree. Left alone rather than
changed to match an output whose derivation is not visible.

**Image pixels.** The ±3 floor is two JPEG decoders, measured on a crop,
which is the cheapest operation in the chain. CLAHE at 40 and 16-bit
normalisation at 84 are that floor amplified. There is nothing to fix short
of shipping OpenCV's decoder, which is the thing the branch exists to
remove.

**Contour polygonisation.** The GMM contour at one vertex of 21 out by a
pixel, and the watershed mask at 0.53% of its area with 38 vertices against
34. Same family: the masks agree, the simplification differs. Within the
tolerance the port was accepted at.

