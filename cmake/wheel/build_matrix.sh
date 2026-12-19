#!/usr/bin/env bash
#
# Build a VIAME wheel for each python version, on Linux.
#
#   cmake/wheel/build_matrix.sh --source ~/Dev/viame-lite/src --build ~/wheels
#
# One wheel per interpreter, because a wheel with compiled extensions is
# specific to the version that built it: the modules use the full CPython API
# and link `libpython3.X.so`, so there is no `abi3` wheel to build instead.
# See docs/wheels.md.
#
# The expensive part is VIAME's own C++, and only the quarter of it that
# touches the python API is recompiled per version -- nothing third party is
# rebuilt, torch included, which comes from pip at install time.
#
# Where the interpreters come from. By default each version is a pinned
# python-build-standalone CPython that the configure downloads and unpacks
# into that tree's install prefix, so the matrix needs no python but the
# one running CMake, and every machine builds against the same five. Pass
# `--system-python` to build against `python3.X` on PATH instead, which is
# what a distribution-python build wants.
#
# A version that fails does not stop the others. Each one's log is kept and
# the summary at the end says which wheels exist.
#
# **By default this builds the release.** `--initial-cache` is
# cmake/wheel/release-linux.cmake, which holds every option the published
# manylinux wheels are configured with, and the toolchain is named here: the
# CUDA 13.0 toolkit (`--cuda-root`) and cuDNN 9 for it (`--cudnn-root`, the
# `nvidia/cudnn` directory of the nvidia-cudnn-cu13 pip package will do).
# Either one missing is an error rather than a different wheel.
# `--initial-cache ''` drops all of it for a plain configure.

set -u -o pipefail

VERSIONS_DEFAULT="3.10 3.11 3.12 3.13 3.14"

usage()
{
  sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
  cat <<USAGE
Options:
  --source DIR      VIAME source tree            (default: this script's repo)
  --build DIR       where the per-version trees and wheels go  (required)
  --versions "..."  space separated              (default: $VERSIONS_DEFAULT)
  --jobs N          make -j                      (default: nproc/2, min 1)
  --cmake-arg ARG   passed to every configure; repeatable
  --initial-cache F cmake -C file   (default: cmake/wheel/release-linux.cmake;
                    '' for a plain configure, which also drops the toolchain)
  --cuda-root DIR   CUDA toolkit    (default: /usr/local/cuda-13.0)
  --cudnn-root DIR  cuDNN for it    (required with the release cache unless the
                    toolkit has cudnn.h itself)
  --system-python   build against python3.X on PATH, not a downloaded CPython
  --keep-going      no effect; failures never stop the matrix (kept for clarity)
  --help
USAGE
}

SOURCE_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../.." && pwd )"
BUILD_ROOT=""
VERSIONS="$VERSIONS_DEFAULT"
JOBS=""
CMAKE_ARGS=()
STANDALONE=1
INITIAL_CACHE="release"
CUDA_ROOT="/usr/local/cuda-13.0"
CUDNN_ROOT=""

while [ $# -gt 0 ]; do
  case "$1" in
    --source)     SOURCE_DIR="$2"; shift 2 ;;
    --build)      BUILD_ROOT="$2"; shift 2 ;;
    --versions)   VERSIONS="$2";   shift 2 ;;
    --jobs)       JOBS="$2";       shift 2 ;;
    --cmake-arg)  CMAKE_ARGS+=("$2"); shift 2 ;;
    --system-python) STANDALONE=0; shift ;;
    --initial-cache) INITIAL_CACHE="$2"; shift 2 ;;
    --cuda-root)  CUDA_ROOT="$2";  shift 2 ;;
    --cudnn-root) CUDNN_ROOT="$2"; shift 2 ;;
    --keep-going) shift ;;
    --help|-h)    usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$BUILD_ROOT" ]; then
  echo "--build is required" >&2; usage >&2; exit 2
fi
if [ ! -f "$SOURCE_DIR/CMakeLists.txt" ]; then
  echo "not a VIAME source tree: $SOURCE_DIR" >&2; exit 2
fi

if [ "$INITIAL_CACHE" = "release" ]; then
  INITIAL_CACHE="$SOURCE_DIR/cmake/wheel/release-linux.cmake"
fi

CACHE_ARGS=()
TOOLCHAIN_ARGS=()

# The research forks the wheel vendors have their VIAME patches applied with
# `git apply` at configure time, and an empty submodule is skipped with only a
# warning -- a wheel without that fork. Check both once, before any version.
command -v git > /dev/null || { echo "git is not on PATH; the configure applies the forks' patches with it" >&2; exit 2; }
for fork in sam3 sleap-nn deimv2 mit-yolo litdet dino3 foundation-stereo imgaug; do
  if [ -z "$(ls -A "$SOURCE_DIR/packages/pytorch-libs/$fork" 2>/dev/null)" ]; then
    echo "packages/pytorch-libs/$fork is not checked out, and the wheel vendors it:" \
         "git submodule update --init packages/pytorch-libs/$fork" >&2; exit 2
  fi
done

if [ -n "$INITIAL_CACHE" ]; then
  if [ ! -f "$INITIAL_CACHE" ]; then
    echo "no initial cache at $INITIAL_CACHE" >&2; exit 2
  fi
  CACHE_ARGS=( -C "$INITIAL_CACHE" )

  # The release cache says CUDA 13. Whichever toolkit CMake finds on its own
  # -- /usr/local/cuda is often another version -- would build a wheel that
  # claims cu13 and is not, so the toolkit is named and its absence is fatal.
  if [ ! -x "$CUDA_ROOT/bin/nvcc" ]; then
    echo "no nvcc under --cuda-root '$CUDA_ROOT'" >&2; exit 2
  fi
  TOOLCHAIN_ARGS+=( -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_ROOT"
                    -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" )
  export PATH="$CUDA_ROOT/bin:$PATH"

  if [ -n "$CUDNN_ROOT" ]; then
    if [ ! -f "$CUDNN_ROOT/include/cudnn.h" ]; then
      echo "no include/cudnn.h under --cudnn-root '$CUDNN_ROOT'" >&2; exit 2
    fi
    TOOLCHAIN_ARGS+=( -DCUDNN_ROOT_DIR="$CUDNN_ROOT" )
  elif ! ls "$CUDA_ROOT"/include/cudnn.h "$CUDA_ROOT"/targets/*/include/cudnn.h \
          >/dev/null 2>&1; then
    echo "the release cache needs cuDNN 9 for CUDA 13: name it with --cudnn-root" >&2
    echo "  (pip install --target DIR nvidia-cudnn-cu13; then DIR/nvidia/cudnn)" >&2
    exit 2
  fi
fi

# Half the cores by default. These machines are shared, and a wheel build that
# takes the whole box is a wheel build someone kills.
if [ -z "$JOBS" ]; then
  JOBS=$(( $(nproc 2>/dev/null || echo 2) / 2 ))
  [ "$JOBS" -lt 1 ] && JOBS=1
fi

mkdir -p "$BUILD_ROOT"
WHEELHOUSE="$BUILD_ROOT/wheelhouse"
mkdir -p "$WHEELHOUSE"

echo "source     : $SOURCE_DIR"
echo "build root : $BUILD_ROOT"
echo "versions   : $VERSIONS"
echo "jobs       : $JOBS"
echo "cache      : ${INITIAL_CACHE:-(none)}"
echo "cuda       : $( [ -n "$INITIAL_CACHE" ] && echo "$CUDA_ROOT" || echo '(cmake decides)' )"
echo "cudnn      : ${CUDNN_ROOT:-(found by cmake)}"
echo

declare -a RESULTS=()

for version in $VERSIONS; do
  python_exe=""

  if [ "$STANDALONE" -eq 0 ]; then
    python_exe="$(command -v "python${version}" 2>/dev/null || true)"

    if [ -z "$python_exe" ]; then
      echo "== python${version}: not installed, skipping"
      RESULTS+=("${version}|skipped|no python${version} on PATH")
      continue
    fi
  fi

  tree="$BUILD_ROOT/build-py${version}"
  log="$BUILD_ROOT/build-py${version}.log"
  prefix="$tree/install"

  echo "== python${version} (${python_exe:-python-build-standalone})"
  echo "   tree $tree"
  echo "   log  $log"

  PYTHON_ARGS=()

  if [ "$STANDALONE" -eq 1 ]; then
    # The configure downloads the pinned CPython for this series into the
    # tree's install prefix and points FindPython at it. That module also
    # puts setuptools in it, which is what the branch below does by hand.
    PYTHON_ARGS=( -DVIAME_PYTHON_STANDALONE=ON
                  -DVIAME_PYTHON_STANDALONE_VERSION="$version"
                  -DVIAME_BUILD_PYTHON_FROM_SOURCE=OFF )
  else
    # VIAME calls `find_package( Python )`, whose default FIND_STRATEGY is
    # VERSION: it takes the *highest* interpreter it can see, not the one asked
    # for. With 3.10 to 3.14 all on PATH that silently builds every tree against
    # the newest -- it picked 3.14 for the 3.10 tree, and surfaced three hundred
    # files later as setuptools missing, since `install_egg_info` runs
    # `${Python_EXECUTABLE}`. `Python_EXECUTABLE` is the variable that matters,
    # not `PYTHON_EXECUTABLE`; LOCATION and a root pin it.
    python_root="$( "$python_exe" -c 'import sys, os; print(os.path.dirname(os.path.dirname(sys.executable)))' )"

    # Build prerequisites, in the interpreter being built against:
    # `install_egg_info` runs `setup.py` with it and a fresh standalone
    # interpreter has no setuptools. `--break-system-packages` because a
    # uv-managed interpreter is marked externally managed under PEP 668 and
    # refuses otherwise; these are throwaway build interpreters.
    #
    # Checked rather than warned about. Without setuptools the build runs for
    # several minutes and three hundred files before `install_egg_info` fails,
    # and a warning at the top has long scrolled away by then.
    "$python_exe" -m pip install --quiet --break-system-packages \
        --upgrade setuptools wheel >/dev/null 2>&1 || true

    if ! "$python_exe" -c "import setuptools" >/dev/null 2>&1; then
      echo "   no setuptools for python${version} and it could not be installed"
      RESULTS+=("${version}|failed|setuptools missing; install_egg_info would fail")
      continue
    fi

    PYTHON_ARGS=( -DPython_EXECUTABLE="$python_exe"
                  -DPython_ROOT_DIR="$python_root"
                  -DPython_FIND_STRATEGY=LOCATION
                  -DPython3_EXECUTABLE="$python_exe"
                  -DPYTHON_EXECUTABLE="$python_exe" )
  fi

  mkdir -p "$tree"
  start=$(date +%s)

  {
    echo "### configure"
    cmake "${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"}" \
          -S "$SOURCE_DIR" -B "$tree" \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_INSTALL_PREFIX="$prefix" \
          "${PYTHON_ARGS[@]}" \
          -DVIAME_ENABLE_PYTHON=ON \
          "${TOOLCHAIN_ARGS[@]+"${TOOLCHAIN_ARGS[@]}"}" \
          "${CMAKE_ARGS[@]+"${CMAKE_ARGS[@]}"}" &&
    echo "### build" &&
    cmake --build "$tree" --parallel "$JOBS" &&
    echo "### install" &&
    cmake --install "$tree" 2>/dev/null || cmake --build "$tree" --target install &&
    echo "### wheel" &&
    cmake --build "$tree" --target wheel
  } > "$log" 2>&1

  status=$?
  elapsed=$(( $(date +%s) - start ))

  if [ $status -ne 0 ]; then
    echo "   FAILED after ${elapsed}s -- see $log"
    RESULTS+=("${version}|failed|${elapsed}s, $(grep -m1 -iE 'error:' "$log" | cut -c1-70)")
    continue
  fi

  # `make wheel` prints the path; take it from the tree rather than parsing.
  wheel="$(ls -t "$tree"/wheel/*.whl 2>/dev/null | head -1)"

  if [ -z "$wheel" ]; then
    echo "   built, but produced no wheel -- see $log"
    RESULTS+=("${version}|failed|built but no .whl")
    continue
  fi

  cp "$wheel" "$WHEELHOUSE/"
  echo "   ok in ${elapsed}s -> $(basename "$wheel")"
  RESULTS+=("${version}|ok|$(basename "$wheel")")
done

echo
echo "================================ summary ================================"
printf "  %-6s %-8s %s\n" "python" "result" "wheel"
ok=0
for row in "${RESULTS[@]+"${RESULTS[@]}"}"; do
  IFS='|' read -r v r d <<< "$row"
  printf "  %-6s %-8s %s\n" "$v" "$r" "$d"
  [ "$r" = "ok" ] && ok=$(( ok + 1 ))
done
echo
echo "  $ok wheel(s) in $WHEELHOUSE"

# Non-zero when nothing was produced, so CI notices; a partial matrix is a
# pass, since a version failing is usually that version not being supported
# yet rather than the tree being broken.
[ "$ok" -gt 0 ]
