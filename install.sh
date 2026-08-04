#!/bin/bash
#
# Idempotent setup script for TUSQ.
#
# Detects what's already present on the machine and only installs what's
# missing. Never reinstalls a working NVIDIA driver/CUDA toolkit, and never
# touches sudo unless an apt step is actually needed and sudo is usable
# non-interactively.
#
# At the end it prints the CUQUANTUM_DIR / CUNIT_DIR exports you need to add
# to your shell rc file (~/.bashrc, ~/.zshrc, ...) before building — see the
# README "Building" section.

set -uo pipefail

CUQUANTUM_TARBALL_URL="https://developer.download.nvidia.com/compute/cuquantum/redist/cuquantum/linux-x86_64/cuquantum-linux-x86_64-25.03.0.11_cuda12-archive.tar.xz"
CUNIT_TARBALL_URL="https://downloads.sourceforge.net/project/cunit/CUnit/2.1-3/CUnit-2.1-3.tar.bz2"

INSTALL_ROOT="${INSTALL_ROOT:-$HOME}"

info()  { echo "[install] $*"; }
skip()  { echo "[install] SKIP: $*"; }
warn()  { echo "[install] WARNING: $*" >&2; }

have_sudo() {
    command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null
}

apt_install() {
    # $@ = package names
    if ! have_sudo; then
        warn "sudo is not usable non-interactively; skipping 'apt install $*'."
        warn "Run this manually: sudo apt install -y $*"
        return 1
    fi
    sudo apt-get install -y "$@"
}

# ---------------------------------------------------------------------------
# 1. NVIDIA driver
# ---------------------------------------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    skip "NVIDIA driver already installed and working ($(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1))."
else
    info "No working NVIDIA driver detected. Installing one requires manual review"
    info "(it can require a reboot and picking a driver version for your GPU)."
    info "See: https://ubuntu.com/server/docs/nvidia-drivers-installation"
    warn "install.sh will NOT auto-install a GPU driver. Install one, then re-run this script."
fi

# ---------------------------------------------------------------------------
# 2. Build tooling: build-essential, cmake
# ---------------------------------------------------------------------------
if command -v gcc >/dev/null 2>&1 && command -v make >/dev/null 2>&1; then
    skip "build-essential already present ($(gcc --version | head -1))."
else
    info "Installing build-essential..."
    apt_install build-essential
fi

if command -v cmake >/dev/null 2>&1; then
    skip "cmake already present ($(cmake --version | head -1))."
else
    info "Installing cmake..."
    apt_install cmake
fi

if command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
    info "Installing python-is-python3..."
    apt_install python-is-python3
elif command -v python >/dev/null 2>&1; then
    skip "'python' already resolves to $(command -v python)."
fi

# ---------------------------------------------------------------------------
# 3. CUDA toolkit (nvcc)
# ---------------------------------------------------------------------------
if command -v nvcc >/dev/null 2>&1; then
    skip "nvcc already present ($(nvcc --version | tail -1))."
else
    info "Installing CUDA toolkit via apt..."
    if have_sudo; then
        if [ ! -f /usr/share/keyrings/cuda-archive-keyring.gpg ] && ! dpkg -s cuda-keyring >/dev/null 2>&1; then
            wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring_1.1-1_all.deb
            sudo dpkg --install /tmp/cuda-keyring_1.1-1_all.deb
            rm -f /tmp/cuda-keyring_1.1-1_all.deb
            sudo apt-get update
        fi
        apt_install cuda-toolkit
    else
        warn "sudo not usable non-interactively; skipping CUDA toolkit install."
        warn "Install nvcc manually, then re-run this script."
    fi
fi

# ---------------------------------------------------------------------------
# 4. cuQuantum (custatevec + cutensornet)
# ---------------------------------------------------------------------------
find_cuquantum_dir() {
    for candidate in "${CUQUANTUM_DIR:-}" "$INSTALL_ROOT/cuquantum" "${SCRATCH:-}/cuquantum"; do
        if [ -n "$candidate" ] && [ -d "$candidate/include" ] && [ -d "$candidate/lib" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

RESOLVED_CUQUANTUM_DIR="$(find_cuquantum_dir)"
if [ -n "$RESOLVED_CUQUANTUM_DIR" ]; then
    skip "cuQuantum already installed at $RESOLVED_CUQUANTUM_DIR."
else
    info "Installing cuQuantum (tarball, no sudo needed) into $INSTALL_ROOT/cuquantum..."
    tmp_tar="$(mktemp -d)/cuquantum.tar.xz"
    if wget -q "$CUQUANTUM_TARBALL_URL" -O "$tmp_tar"; then
        extract_dir="$(mktemp -d)"
        tar -xJf "$tmp_tar" -C "$extract_dir"
        inner_dir="$(find "$extract_dir" -maxdepth 1 -mindepth 1 -type d | head -1)"
        mv "$inner_dir" "$INSTALL_ROOT/cuquantum"
        rm -rf "$tmp_tar" "$extract_dir"
        RESOLVED_CUQUANTUM_DIR="$INSTALL_ROOT/cuquantum"
        info "cuQuantum installed at $RESOLVED_CUQUANTUM_DIR."
    else
        warn "Failed to download cuQuantum tarball. Install it manually (see README)."
    fi
fi

# ---------------------------------------------------------------------------
# 5. CUnit
# ---------------------------------------------------------------------------
find_cunit_dir() {
    for candidate in "${CUNIT_DIR:-}" "$INSTALL_ROOT/cunit" "${SCRATCH:-}/cunit"; do
        if [ -n "$candidate" ] && [ -d "$candidate/include" ] && [ -d "$candidate/lib" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

RESOLVED_CUNIT_DIR="$(find_cunit_dir)"
if [ -n "$RESOLVED_CUNIT_DIR" ]; then
    skip "CUnit already installed at $RESOLVED_CUNIT_DIR."
else
    info "Installing CUnit (tarball + autotools, no sudo needed) into $INSTALL_ROOT/cunit..."
    if ! command -v autoreconf >/dev/null 2>&1; then
        info "autoreconf not found, installing autotools..."
        apt_install autoconf automake libtool
    fi
    tmp_tar="$(mktemp -d)/cunit.tar.bz2"
    if wget -q "$CUNIT_TARBALL_URL" -O "$tmp_tar"; then
        extract_dir="$(mktemp -d)"
        tar -xjf "$tmp_tar" -C "$extract_dir"
        src_dir="$(find "$extract_dir" -maxdepth 1 -mindepth 1 -type d | head -1)"
        (
            cd "$src_dir" &&
            autoreconf -i &&
            ./configure --prefix="$INSTALL_ROOT/cunit" &&
            make -j"$(nproc)" &&
            make install
        )
        if [ -d "$INSTALL_ROOT/cunit/lib" ]; then
            RESOLVED_CUNIT_DIR="$INSTALL_ROOT/cunit"
            info "CUnit installed at $RESOLVED_CUNIT_DIR."
        else
            warn "CUnit build did not produce $INSTALL_ROOT/cunit/lib. Check the build log above."
        fi
        rm -rf "$tmp_tar" "$extract_dir"
    else
        warn "Failed to download CUnit tarball. Install it manually (see README)."
    fi
fi

# ---------------------------------------------------------------------------
# 6. Python dependencies for benchmarks/benchmark.py
# ---------------------------------------------------------------------------
PYTHON_BIN="$(command -v python3 || command -v python)"
missing_py_pkgs=()
for pkg in numpy pandas matplotlib; do
    if ! "$PYTHON_BIN" -m pip show "$pkg" >/dev/null 2>&1; then
        missing_py_pkgs+=("$pkg")
    fi
done

if [ "${#missing_py_pkgs[@]}" -eq 0 ]; then
    skip "numpy, pandas, matplotlib already installed."
else
    info "Installing missing Python packages: ${missing_py_pkgs[*]}"
    "$PYTHON_BIN" -m pip install --user "${missing_py_pkgs[@]}"
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo
echo "============================================================"
echo " Setup finished. Add these to your shell rc file"
echo " (~/.bashrc, ~/.zshrc, ...) before building, then open a new"
echo " shell or 'source' it:"
echo
[ -n "$RESOLVED_CUQUANTUM_DIR" ] && echo "   export CUQUANTUM_DIR=$RESOLVED_CUQUANTUM_DIR" || warn "cuQuantum was not found or installed; CUQUANTUM_DIR is unset."
[ -n "$RESOLVED_CUNIT_DIR" ] && echo "   export CUNIT_DIR=$RESOLVED_CUNIT_DIR" || warn "CUnit was not found or installed; CUNIT_DIR is unset."
[ -n "$RESOLVED_CUQUANTUM_DIR" ] && echo "   export LD_LIBRARY_PATH=$RESOLVED_CUQUANTUM_DIR/lib:\${LD_LIBRARY_PATH:-}"
echo
echo " Then build with:"
echo "   cmake -B build && cmake --build build"
echo
echo " And check everything runs with:"
echo "   python3 benchmarks/benchmark.py"
echo "============================================================"
