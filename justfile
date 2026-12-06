#!/usr/bin/env just

set positional-arguments

_default:
    @just --list --unsorted

# just sync --host <user@host> [-- <rsync args>...] copies to the remote. Use -- --dry-run to preview deletions
[arg("host", long, pattern=".+")]
sync host *args:
    #!/usr/bin/env bash
    set -euo pipefail
    host="$1"
    shift
    rsync --archive --verbose --compress --delete \
      --exclude target --exclude .git --exclude .rust-skills \
      --exclude .venv --exclude .venv-jetson --exclude __pycache__ --exclude .pytest_cache \
      --exclude .ruff_cache --exclude .basedpyright --exclude .env \
      "$@" -- ./ "$host:~/gstzcgpu/"

# just build [--features <cuda|nvmm>] [-- <cargo build args>...] build core with the selected backend(s)
[arg("features", long, pattern="(?:cuda|nvmm)?")]
build features="" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    features="$1"
    shift
    if [ -n "$features" ]; then
      cargo build --release --features "$features" "$@"
    else
      cargo build "$@"
    fi

# just install --features <cuda|nvmm> [--dir <plugin directory>]
[arg("features", long, pattern="cuda|nvmm")]
[arg("dir", long, pattern=".*")]
install features dir="":
    #!/usr/bin/env bash
    set -euo pipefail
    features="$1"
    destination="$2"
    if [ -z "$destination" ]; then
      if ! command -v pkg-config >/dev/null; then
        echo "error: pkg-config not found; pass --dir <plugin directory>" >&2
        exit 1
      fi
      if ! destination="$(pkg-config --variable=pluginsdir gstreamer-1.0)"; then
        echo "error: cannot query GStreamer plugin directory; pass --dir <plugin directory>" >&2
        exit 1
      fi
      if [ -z "$destination" ]; then
        echo "error: GStreamer plugin directory unavailable; pass --dir <plugin directory>" >&2
        exit 1
      fi
    fi

    cargo build --release --features "$features"
    case "$(uname -s)" in
      Darwin) plugin="target/release/libgstzcgpu.dylib" ;;
      Linux) plugin="target/release/libgstzcgpu.so" ;;
      *) echo "error: unsupported platform for plugin installation" >&2; exit 1 ;;
    esac
    if [ ! -f "$plugin" ]; then
      echo "error: built plugin not found: $plugin" >&2
      exit 1
    fi
    if ! mkdir -p "$destination"; then
      echo "error: cannot create plugin directory: $destination" >&2
      exit 1
    fi
    if [ ! -w "$destination" ]; then
      echo "error: plugin directory is not writable: $destination" >&2
      echo "       use --dir \"\$HOME/.local/lib/gstreamer-1.0\" and set GST_PLUGIN_PATH at runtime" >&2
      exit 1
    fi
    if ! install -m 755 "$plugin" "$destination/"; then
      echo "error: cannot install plugin to $destination" >&2
      exit 1
    fi
    echo "Installed $plugin to $destination"

# just test [<cargo test args>...] — run core tests. Use `just test -- --nocapture` to show test output
test *args:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo test "$@"

# just py-install — install host Python dependencies and prepare the Python environment
py-install:
    #!/usr/bin/env bash
    set -euo pipefail
    cd python
    if ! command -v uv >/dev/null; then
      echo "error: uv not found - install uv first (https://docs.astral.sh/uv/)" >&2; exit 1
    fi

    if [ -f /etc/nv_tegra_release ]; then
      if ! python3 -c 'import gi; gi.require_version("Gst", "1.0"); from gi.repository import Gst' \
        >/dev/null 2>&1; then
        sudo apt-get install -y python3-gi python3-gst-1.0
      fi
      if ! python3 -c 'import numpy, PIL' >/dev/null 2>&1; then
        sudo apt-get install -y python3-numpy python3-pil
      fi
      if ! python3 -c 'import gi, numpy, PIL, torch, torchvision; gi.require_version("Gst", "1.0"); from gi.repository import Gst' \
        >/dev/null 2>&1; then
        echo "error: JetPack Python must provide PyGObject/GStreamer, numpy, Pillow, torch and torchvision" >&2
        echo "       install NVIDIA-compatible torch/torchvision for this JetPack release" >&2
        exit 1
      fi
      uv venv --python "$(command -v python3)" --system-site-packages .venv-jetson
      uv pip install --python .venv-jetson/bin/python 'pytest>=9' 'ruff>=0.17' 'basedpyright>=1.40'
    elif [ "$(uname -s)" = "Darwin" ]; then
      if ! command -v brew >/dev/null; then
        echo "error: Homebrew is required to install GLib and GStreamer build dependencies" >&2
        exit 1
      fi
      if ! command -v cc >/dev/null; then
        echo "error: install the Xcode Command Line Tools to build PyGObject" >&2
        exit 1
      fi
      if ! command -v pkg-config >/dev/null || \
        ! pkg-config --exists girepository-2.0 || \
        ! pkg-config --exists gstreamer-1.0; then
        brew install pkgconf glib gobject-introspection gstreamer
      fi
      if ! pkg-config --exists girepository-2.0 || ! pkg-config --exists gstreamer-1.0; then
        echo "error: Homebrew GLib/GStreamer pkg-config files are unavailable" >&2
        exit 1
      fi
      uv sync --python 3.13 --quiet --group dev
    elif [ -f /etc/debian_version ]; then
      if ! command -v cc >/dev/null || \
        ! command -v pkg-config >/dev/null || \
        ! pkg-config --exists girepository-2.0 || \
        ! pkg-config --exists gstreamer-1.0; then
        sudo apt-get install -y \
          build-essential pkg-config libglib2.0-dev libgirepository-2.0-dev \
          python3-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
          gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0
      fi
      if ! pkg-config --exists girepository-2.0 || ! pkg-config --exists gstreamer-1.0; then
        echo "error: GLib/GStreamer development files are still unavailable after installing packages" >&2
        exit 1
      fi
      uv sync --python 3.13 --quiet --group dev
    else
      echo "error: unsupported host; use macOS, Debian/Ubuntu, or Jetson" >&2
      exit 1
    fi

# just py [<tool> <tool args>...] — install/sync the host environment and run pytest by default
py *args:
    #!/usr/bin/env bash
    set -euo pipefail
    just py-install
    cd python
    if [ "$#" -eq 0 ]; then set -- pytest; fi
    venv=".venv"
    if [ -f /etc/nv_tegra_release ]; then venv=".venv-jetson"; fi
    exec "$venv/bin/$1" "${@:2}"

# just rust-clippy [--features <cuda|nvmm>] [-- <lint args>...] - run Clippy with warnings denied. Example: just rust-clippy --features cuda -- --deny clippy::unwrap_used
[arg("features", long, pattern="(?:cuda|nvmm)?")]
rust-clippy features="" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    features="$1"
    shift
    cargo_args=()
    if [ -n "$features" ]; then cargo_args=(--features "$features"); fi
    cargo clippy "${cargo_args[@]}" -- --deny warnings "$@"

# just rust-fmt [<cargo fmt args>...] - format sources. Use `just rust-fmt --check` to check formatting
rust-fmt *args:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo fmt "$@"

# just test-e2e --target <cuda|nvmm> [-- <e2e.py args>...]
[arg("target", long, pattern="cuda|nvmm")]
test-e2e target *args:
    #!/usr/bin/env bash
    exec just _gpu-test "$1" e2e.py "${@:2}"

# just test-ipc --target <cuda|nvmm> [-- <e2e.py args>...] (runs producer)
[arg("target", long, pattern="cuda|nvmm")]
test-ipc target *args:
    #!/usr/bin/env bash
    exec just _gpu-test "$1" ipc_producer.py --spawn-consumer "${@:2}"

# just test-bench --target <cuda|nvmm> [-- <bench.py args>...]
[arg("target", long, pattern="cuda|nvmm")]
test-bench target *args:
    #!/usr/bin/env bash
    exec just _gpu-test "$1" bench.py "${@:2}"

_gpu-test target script *args: (build target) (py-install)
    #!/usr/bin/env bash
    set -euo pipefail
    target="$1"
    script="$2"
    shift 2
    export GST_PLUGIN_PATH="$PWD/target/release${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}"
    export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
    python_bin=python/.venv/bin/python
    if [ -f /etc/nv_tegra_release ]; then python_bin=python/.venv-jetson/bin/python; fi
    exec "$python_bin" "python/examples/$script" --target "$target" "$@"

# remove cargo build artifacts on this machine
clean:
    cargo clean
