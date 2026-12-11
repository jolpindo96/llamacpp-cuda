# syntax=docker/dockerfile:1
#
# Pinned llama.cpp CUDA build for A100 / H100 / B200 / B300 / RTX PRO 6000, baked into an image.
#
# Purpose: quantization-quality measurement -- KL-divergence, perplexity, imatrix
# -- on rented NVIDIA GPUs. The entire value of this image is that the numbers it
# produces are trustworthy, which is why the fast-math gate below is a hard build
# failure rather than a warning.
#
# Default base: nvidia/cuda:13.4.2-{devel,runtime}-ubuntu24.04
#   Build and runtime share the SAME CUDA patch version on purpose: identical
#   cuBLAS under the measurement. Unlike the ROCm sibling repo (llamacpp-hip),
#   CUDA publishes a slim runtime tag at the same version, so taking the slim
#   base costs no version parity here -- this is not the "downgrade to get slim"
#   tradeoff that repo documents under "Fat vs slim".
#
# CUDA 13 is deliberate (matches the local RTX 5090 stack). It narrows the
# RunPod Community Cloud host pool to newer drivers, so pin the template's
# allowedCudaVersions to 13.x rather than discovering it as a boot failure.
#
# 13.4 rather than 13.0 (tags up to llama-3057bb66c were built on 13.0.3):
# ggml-cuda's TOP_K uses cub::DeviceTopK only when the bundled CCCL is >= 3.2
# (top-k.cu), and CUDA 13.0 ships CCCL 3.0. Below that it falls back to a full
# segmented argsort of every row longer than 1024 columns -- the kernel that
# sparse-attention indexers (Qwen3.8-Flash-Next's QSA, DeepSeek DSA) hit in
# every full-attention layer for every token, and the one that was also being
# called with aliased CUB key buffers until upstream b23701f77. Dense models
# and MoE routing (n_expert <= 512 -> bitonic path) never reach it, which is
# why the 13.0 tags remain valid for everything measured on them. Upstream's
# own release builds moved to 13.4.1 in #29202. The 13.4.x base images'
# NVIDIA_REQUIRE_CUDA accepts driver branches 580/590/595/610 (= CUDA 13.0 to
# 13.3 hosts) through minor-version compatibility, so it starts on the same
# RunPod hosts the 13.0 image did; the >= 13.0 host check is unchanged.
#
# 13.4.2, not 13.4.1: 13.4.1 bundles CCCL 3.4.2, and DeviceTopK below 3.4.3 has
# a race (NVIDIA/cccl#10627: thread 0 can mark a CTA's merged histogram done
# while other threads are still adding their counts), so top-k selections can
# be silently wrong and nondeterministic. The llama-26394b4e6(-r2) tags were
# built on 13.4.1 at a pin that gated DeviceTopK at CCCL >= 3.2, so they ship
# the racy kernel (their CUB namespace reads _V_300402_). Upstream now gates it
# at >= 3.4.3 (767767850, #29792) and falls back to the sort below that; 13.4.2
# bundles 3.4.3, so this base gets the fast kernel without the race. The build
# stage records the CCCL version and refuses DeviceTopK with anything older.

ARG CUDA_VERSION=13.4.2
ARG UBUNTU=24.04
ARG BUILD_BASE=nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU}
ARG RUNTIME_BASE=nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU}

# ---------------------------------------------------------------- build stage
FROM ${BUILD_BASE} AS build

ARG LLAMA_REF
# A100 = sm_80, H100 = sm_90, B200 = sm_100, B300 (Blackwell Ultra) = sm_103,
# RTX PRO 6000 Blackwell = sm_120. CI build runs on GitHub's dime, so carrying
# all five means renting whichever card is available on a given day never
# requires a new image.
#
# sm_120 is spelled "120a-real" on purpose, matching upstream's own CMake. The
# "a" suffix is what enables the family-specific tensor-core instructions;
# plain "120" compiles but leaves blackwell_mma_available() and the native-FP4
# path unused, which would defeat the point of adding it. "-real" only: upstream
# notes there is no benefit to shipping PTX for Blackwell until Rubin.
#
# CAVEAT on the datacenter-Blackwell entries, which is a property of llama.cpp
# and not of this image: ggml-cuda defines GGML_CUDA_CC_BLACKWELL as 1200 (the
# consumer / RTX PRO family) and states in common.cuh that it integrates only
# that family's tensor-core instructions. CC 10.0 and 10.3 therefore fall in
# the Hopper tier (>= 900, < 1200): blackwell_mma_available() is false, and the
# Blackwell branches in fattn.cu / mmvq.cu are not taken. B200/B300 run
# Hopper-era kernels -- no tcgen05, no native FP4. They work; they are not
# tuned. A llama.cpp B300-vs-MI355X number measures engine coverage, not
# silicon, because gfx950 does have CDNA4-specific paths (incl. MXFP4).
# No "a" suffix on 100/103 because llama.cpp has no sm_100a code to unlock.
#
# Net: of the three Blackwells here, sm_120 is the ONLY one llama.cpp actually
# optimizes for.
ARG CUDA_ARCHS="80;90;100;103;120a-real"

# Flash-attention KV-cache type combinations to compile. Upstream replaced
# GGML_CUDA_FA_ALL_QUANTS with this in #28079; an uncompiled combination now
# falls back at runtime with a warning rather than being unavailable, which is
# easy to miss in a log and silently changes what you are measuring.
#
# The upstream default is "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16", plus
# "f8_e4m3-f8_e4m3" since b12359 (#28413). Passing this REPLACES that default, so
# every entry we still need must be repeated here -- in particular f16-f16, which
# is the default KV cache type and therefore what every standard perplexity/KLD
# run uses. Dropping it would break the baseline.
#
# Beyond the defaults we add the combinations James actually serves with, so the
# rig can measure a model at its real serving config rather than only at f16:
#   q5_1-q4_1        Qwen3.8-27B CUDA server config (-ctk q5_1 -ctv q4_1)
#   bf16-q8_0        Gemma-4-31B no-image config
#   q5_1-q5_1        Qwen3.8 Vulkan config
# and the FP8 KV cache (-ctk/-ctv f8_e4m3, #28392), to compare with vLLM's fp8 KV
# at the same cache precision:
#   f8_e4m3-f8_e4m3  pins before b12359 reject this type at configure time
#                    (FATAL_ERROR "unknown type"), so the build step below drops
#                    the f8_e4m3 pairs for them and says so in the log. Those pins
#                    have no FP8 KV cache at all, so nothing they measure changes.
# The list actually compiled is written to /opt/llama/FA_QUANTS.txt.
ARG CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q5_1-q4_1;bf16-q8_0;q5_1-q5_1;f8_e4m3-f8_e4m3"

# libssl-dev, not libcurl: LLAMA_CURL is deprecated and ignored upstream; HTTPS
# for the tools' downloader comes from cpp-httplib + OpenSSL (LLAMA_OPENSSL).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ccache libssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN test -n "${LLAMA_REF}" || { echo "LLAMA_REF build-arg is required"; exit 1; } \
 && git clone https://github.com/ggml-org/llama.cpp . \
 && git checkout -q "${LLAMA_REF}" \
 && git rev-parse HEAD | tee /REVISION

# --- Numerics gate: CUDA builds must NOT use fast-math. ----------------------
# Upstream ggml-cuda/CMakeLists.txt ships `set(CUDA_FLAGS -use_fast_math -extended-lambda)`.
# -use_fast_math implies -ftz=true, -prec-div=false, -prec-sqrt=false and lets nvcc
# contract/reassociate FP ops. For a KLD/perplexity rig that is disqualifying: this
# image exists to MEASURE precision loss, so the build must not silently introduce
# its own.
#
# This is the inverse of the HIP sibling repo's gate. There, upstream had already
# removed the offending flag and the check merely VERIFIES its absence. Here the
# flag is present on master, so we strip it and then PROVE the strip landed.
#
# Why prove it: a bare `sed` silently no-ops if upstream reorders or renames the
# flag, yielding a fast-math binary that reports plausible-but-wrong divergence.
# The grep turns that silent failure into a red build.
RUN set -eu; \
    echo "--- CUDA_FASTMATH_STRIP ---"; \
    cp ggml/src/ggml-cuda/CMakeLists.txt /tmp/cuda-cmake.orig; \
    sed -i 's/[[:space:]]*-use_fast_math//g' ggml/src/ggml-cuda/CMakeLists.txt; \
    if grep -rEn 'use_fast_math|ffast-math|funsafe-math|fassociative-math' \
            ggml/src/ggml-cuda/CMakeLists.txt ggml/CMakeLists.txt; then \
        echo "FAIL: fast-math flag survived the strip"; \
        exit 1; \
    fi; \
    { echo "# fast-math strip applied at build time"; \
      echo "# pin: ${LLAMA_REF}"; \
      diff -u /tmp/cuda-cmake.orig ggml/src/ggml-cuda/CMakeLists.txt || true; \
    } > /NUMERICS.txt; \
    cat /NUMERICS.txt; \
    echo "PASS: CUDA build is clean of fast-math"

# --allow-shlib-undefined is required, not cosmetic: libggml-cuda.so references
# CUDA *driver* API symbols (cuGetErrorString, the VMM entry points) that live in
# libcuda.so.1. That library is not in the devel image -- it is injected by
# nvidia-container-toolkit at `docker run --gpus`, and only a non-functional stub
# exists at build time. Without this flag the link fails with
# "undefined reference to `cuGetErrorString'". Upstream's own .devops/cuda.Dockerfile
# carries the identical flag for the identical reason.
#
# CPU backend: portable, never -march=native. GGML_NATIVE defaults ON, which
# compiles ggml-cpu for whatever CPU the GitHub runner happens to have -- the
# llama-26394b4e6 build log shows "Adding CPU backend variant ggml-cpu:
# -march=native". An image built on an AVX-512 runner then dies with SIGILL on a
# host without it, and two tags' CPU code differs only because they landed on
# different runners. The CPU backend is on the path even in a fully offloaded
# run: the token-embedding lookup stays on the host. Same flags as upstream's own
# .devops/cuda.Dockerfile:
#   GGML_NATIVE=OFF        no host-specific codegen
#   GGML_BACKEND_DL=ON     backends become dlopen'd modules (the next flag needs it)
#   GGML_CPU_ALL_VARIANTS  one libggml-cpu-<level>.so per x86 feature level, x64
#                          baseline through haswell, skylakex, zen4, sapphirerapids;
#                          at startup ggml scores each against CPUID and loads the
#                          best (verify-backends.py reports which one)
#   GGML_BACKEND_DIR       compiled-in search dir for the modules; without it ggml
#                          only looks next to the executable and in the cwd
# ggml's CMake makes the ggml target depend on every backend module, so the
# --target list below still builds all of them.
#
# FA pairs: a pin whose FA_TYPES list (ggml/cmake/common.cmake) has no f8_e4m3
# predates FP8 flash attention and would stop at configure time on that pair, so
# it is dropped there, with a NOTE in the log. Every other pair goes through
# untouched, and FA_QUANTS.txt records what was compiled.
RUN set -eu; \
    FA_QUANTS="${CUDA_FA_QUANTS}"; \
    if ! grep -Eqs 'set\(FA_TYPES[^)]*f8_e4m3' ggml/cmake/common.cmake; then \
        FA_QUANTS="$(printf '%s\n' "${CUDA_FA_QUANTS}" | tr ';,' '\n\n' | grep -v 'f8_e4m3' | paste -sd ';' -)"; \
        echo "NOTE: this pin predates FP8 flash attention; dropped the f8_e4m3 pairs"; \
    fi; \
    mkdir -p /opt/llama; \
    printf '%s\n' "${FA_QUANTS}" | tr ';,' '\n\n' > /opt/llama/FA_QUANTS.txt; \
    echo "GGML_CUDA_FA_QUANTS=${FA_QUANTS}"; \
    cmake -S . -B build \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=ON \
        -DGGML_CPU_ALL_VARIANTS=ON \
        -DGGML_BACKEND_DIR=/opt/llama/lib \
        -DLLAMA_OPENSSL=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA_FA_QUANTS="${FA_QUANTS}" \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
 && cmake --build build --config Release -j"$(nproc)" \
        --target llama-perplexity llama-quantize llama-imatrix llama-bench llama-server

# Collect binaries, the shared libs they were built against, and the pieces the
# HF->GGUF conversion path needs (convert_hf_to_gguf.py imports from gguf-py).
RUN set -eu; \
    mkdir -p /opt/llama/bin /opt/llama/lib; \
    cp build/bin/llama-perplexity build/bin/llama-quantize build/bin/llama-imatrix \
       build/bin/llama-bench build/bin/llama-server /opt/llama/bin/; \
    find build -name '*.so*' -exec cp -P {} /opt/llama/lib/ \; ; \
    cp convert_hf_to_gguf.py /opt/llama/; \
    cp -r gguf-py /opt/llama/gguf-py; \
    cp -r conversion /opt/llama/conversion; \
    cp /REVISION /opt/llama/REVISION; \
    cp /NUMERICS.txt /opt/llama/NUMERICS.txt

# Record real linkage so the runtime package list is derived, never guessed.
#
# libcuda.so.1 is EXPECTED to be unresolved here and is the only such exemption.
# It is the driver library, injected by nvidia-container-toolkit at
# `docker run --gpus`. Note the stubs directory cannot stand in for it: the stub
# is named libcuda.so while the soname required is libcuda.so.1, and the loader
# matches on exact filename -- so putting stubs on LD_LIBRARY_PATH resolves
# nothing. It is left out rather than left in looking useful.
#
# Everything else unresolved means we failed to ship a library, which must fail
# the build.
#
# The backends are dlopen'd modules (see the configure step), so they no longer
# show up in the executable's ldd output: each module is checked on its own, or
# libggml-cuda.so's cuBLAS dependencies would go unverified. The CUDA module and
# the x64 baseline CPU variant must exist -- x64 is what guarantees a loadable CPU
# backend on any x86-64 host. The variant list is kept in CPU_VARIANTS.txt.
RUN set -eu; \
    test -f /opt/llama/lib/libggml-cuda.so || { echo "FAIL: libggml-cuda.so module missing"; exit 1; }; \
    test -f /opt/llama/lib/libggml-cpu-x64.so || { echo "FAIL: baseline libggml-cpu-x64.so missing"; exit 1; }; \
    ls -1 /opt/llama/lib/libggml-cpu-*.so | sed 's|.*/libggml-cpu-||; s|\.so$||' > /opt/llama/CPU_VARIANTS.txt; \
    echo "CPU variants ($(wc -l < /opt/llama/CPU_VARIANTS.txt)): $(tr '\n' ' ' < /opt/llama/CPU_VARIANTS.txt)"; \
    : > /opt/llama/DEPS.txt; \
    for f in /opt/llama/bin/llama-perplexity /opt/llama/lib/libggml-cuda.so /opt/llama/lib/libggml-cpu-*.so; do \
        echo "== $f" >> /opt/llama/DEPS.txt; \
        LD_LIBRARY_PATH=/opt/llama/lib ldd "$f" | sort >> /opt/llama/DEPS.txt; \
    done; \
    cat /opt/llama/DEPS.txt; \
    MISSING="$(grep 'not found' /opt/llama/DEPS.txt | grep -v 'libcuda\.so\.1' || true)"; \
    if [ -n "$MISSING" ]; then \
        echo "FAIL: unresolved shared libraries:"; \
        echo "$MISSING"; exit 1; \
    fi; \
    echo "PASS: only the driver library is unresolved (supplied at runtime)"

# CCCL gate: record the CCCL version the CUDA module was compiled against, and
# refuse a DeviceTopK kernel built with anything older than 3.4.3 (the race in
# NVIDIA/cccl#10627, see the base-image note at the top). The version comes from
# the toolkit's own header; DeviceTopK is detected in the shipped module itself,
# so a future pin that changes the source-side gate cannot slip the racy kernel
# past this. An unreadable version with DeviceTopK present fails too: safety
# that cannot be shown is not assumed.
RUN set -eu; \
    CCCL_H="$(find /usr/local/cuda/ -path '*__cccl/version.h' 2>/dev/null | head -1)"; \
    CCCL="$(sed -n 's/^#[[:space:]]*define[[:space:]]\{1,\}CCCL_VERSION[[:space:]]\{1,\}\([0-9]\{1,\}\).*/\1/p' "${CCCL_H:-/dev/null}" | head -1)"; \
    echo "CCCL_VERSION=${CCCL:-unknown} (${CCCL_H:-header not found})" | tee /opt/llama/CCCL_VERSION.txt; \
    if grep -q DeviceTopK /opt/llama/lib/libggml-cuda.so; then \
        echo "libggml-cuda.so contains CUB DeviceTopK"; \
        { [ -n "$CCCL" ] && [ "$CCCL" -ge 3004003 ]; } \
            || { echo "FAIL: DeviceTopK built against CCCL ${CCCL:-unknown} < 3.4.3 (race, NVIDIA/cccl#10627)"; exit 1; }; \
    fi; \
    echo "PASS: CCCL gate"

# -------------------------------------------------------------- runtime stage
FROM ${RUNTIME_BASE} AS runtime

ARG LLAMA_REF
ARG CUDA_VERSION
ARG UBUNTU
LABEL org.opencontainers.image.revision="${LLAMA_REF}" \
       org.opencontainers.image.source="https://github.com/ggml-org/llama.cpp" \
       org.opencontainers.image.title="llamacpp-cuda" \
       org.opencontainers.image.description="Pinned llama.cpp CUDA (sm_80/90/100/103/120a) KLD+perplexity image for RunPod A100/H100/B200/B300/RTX PRO 6000" \
       com.jolpindo.cuda="${CUDA_VERSION}" \
       com.jolpindo.ubuntu="${UBUNTU}"

# libgomp1 is the price of the slim runtime base: ggml links the GNU OpenMP
# runtime, which arrives implicitly with the toolchain in -devel but is absent
# from -runtime. The build-stage DEPS gate enumerated every unresolved library
# and this was the only one, so the list below is derived, not guessed.
#
# The rest: curl (corpus fetch), python3-venv (hf CLI + conversion),
# openssh-server (RunPod exec), ca-certificates (HTTPS to HF/GHCR),
# git (volume-build escape hatch).
#
# apt's openssh-server postinst generates SSH host keys at BUILD time. Baked into
# a public image that means every pod boots with the same host keypair, whose
# private half anyone can pull from the registry. They are deleted here; the boot
# script runs `ssh-keygen -A` to generate fresh per-pod keys.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl ca-certificates python3-venv python3-dev git openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /etc/ssh/ssh_host_*

# Conversion toolchain: CPU-only torch on purpose. convert_hf_to_gguf.py is
# I/O-bound repacking, never touches the GPU, and the CPU wheel is ~1GB against
# ~3GB for the CUDA build. Baked so a fresh pod converts BF16 safetensors
# immediately instead of pip-installing on the meter.
#
# Match llama.cpp's converter requirements for each Python version. Ubuntu
# 24.04 uses Python 3.12 with NumPy 2.2.6; Ubuntu 26.04 uses Python 3.14
# with NumPy 2.5.4. Keep the version bounds for the BF16 KLD reference.
#
# huggingface_hub is capped below 2 and transformers has a floor because pip
# backtracks instead of failing. huggingface_hub 2.0.0 shipped 2026-09-24; pip
# took it, found that transformers 5.x requires <2.0, and walked transformers
# back to 4.10 (2021, no upper bound on the hub), whose tokenizers<0.11 has no
# Python 3.12 wheel and needs Rust -- the llama-26394b4e6-r2 build died there
# after an hour of compiling. Had that old tokenizers shipped a wheel, the image
# would have built with a 2021 transformers and nothing would have looked
# wrong. <2 is transformers' own requirement; the floor is upstream's pinned
# version (requirements-convert_legacy_llama.txt), so a conflict now fails
# loudly instead of time-travelling.
#
# No extras on huggingface_hub: 1.x dropped both `hf_transfer` (downloads go
# through hf-xet, a default dependency on x86_64) and `cli` (the `hf` command is
# built in); pip only warned that they no longer exist.
#
# This layer sits BEFORE `COPY --from=build` on purpose: it depends only on the
# runtime base, so BuildKit runs it in parallel with the CUDA compile and a PyPI
# problem fails the build in minutes instead of an hour in. gguf-py, which does
# come from the build stage, is installed after the copy.
RUN python3 -m venv /opt/llama/venv \
 && /opt/llama/venv/bin/pip install -q -U pip \
 && /opt/llama/venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch \
 && /opt/llama/venv/bin/pip install -q -U \
        "huggingface_hub<2" "transformers>=4.57.6" safetensors \
         sentencepiece protobuf \
         "numpy~=2.2.6; python_version < '3.14'" \
         "numpy~=2.5.4; python_version >= '3.14'"

COPY --from=build /opt/llama /opt/llama

# CUDA runtime debs do register with the dynamic linker, but /opt/llama/lib
# (the ggml/llama shared objects) does not exist as far as ld.so is concerned.
RUN printf '/opt/llama/lib\n' > /etc/ld.so.conf.d/llamacpp.conf \
 && ldconfig

# The pinned commit's own gguf-py, not PyPI's. PYDEPS.txt records every Python
# package version the toolchain ended up with: the unpinned ones resolve on
# build day, so the image has to say what it got.
RUN /opt/llama/venv/bin/pip install -q /opt/llama/gguf-py \
 && /opt/llama/venv/bin/pip freeze > /opt/llama/PYDEPS.txt

COPY kld-bootstrap.sh /usr/local/bin/kld-bootstrap.sh
COPY verify-backends.py /opt/llama/verify-backends.py
RUN chmod +x /usr/local/bin/kld-bootstrap.sh /opt/llama/verify-backends.py

# HF_XET_HIGH_PERFORMANCE replaces HF_HUB_ENABLE_HF_TRANSFER, which huggingface_hub
# 1.x deprecates with a FutureWarning on every import ("'hf_transfer' is not used
# anymore. Please use HF_XET_HIGH_PERFORMANCE") -- including inside transformers
# during a conversion.
ENV PATH=/opt/llama/bin:/opt/llama/venv/bin:${PATH}
ENV HF_HOME=/workspace/hf-cache
ENV HF_XET_HIGH_PERFORMANCE=1

# ENV above only reaches the container's own entrypoint. An `ssh pod "command"`
# session is spawned by sshd, not by that process, and a non-interactive bash
# skips /etc/profile and returns early from ~/.bashrc -- so `llama-perplexity`
# is "command not found" over SSH despite being on the image's PATH. Since SSH
# is how this pod is actually driven, that made the baked binaries reachable
# only by absolute path.
#
# /etc/environment is read by pam_env for SSH logins including non-interactive
# ones, so it is the one place that fixes all of them. It performs no variable
# expansion, hence the literal list. profile.d covers interactive shells too.
RUN printf 'PATH="/opt/llama/bin:/opt/llama/venv/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"\nHF_HOME="/workspace/hf-cache"\nHF_XET_HIGH_PERFORMANCE="1"\n' \
        > /etc/environment \
 && printf '#!/bin/sh\nexport PATH=/opt/llama/bin:/opt/llama/venv/bin:$PATH\nexport HF_HOME=/workspace/hf-cache\nexport HF_XET_HIGH_PERFORMANCE=1\n' \
        > /etc/profile.d/llama.sh \
 && chmod +x /etc/profile.d/llama.sh

# Verify the baked artifacts actually work in the runtime image rather than
# trusting COPY (exit codes lie). --version does not initialise CUDA, so it runs
# without a GPU present; libcuda.so.1 is the one lib allowed to be missing here
# (driver-injected at `docker run --gpus`, see DEPS.txt note in the build stage).
#
# The convert_hf_to_gguf.py --help line is not redundant with the import check
# above it. That script also imports its sibling `conversion` package (upstream
# split the per-architecture converters out of the monolithic script), and an
# earlier build shipped the script without that package. Importing
# torch/transformers/gguf succeeded, so the image looked fine and the
# ModuleNotFoundError only surfaced when a conversion was first attempted -- on
# the pod, on the meter. --help exercises the real import chain here instead.
#
# The loader check asks ggml's registry directly (verify-backends.py: ctypes on
# libggml.so, ggml_backend_load_all, registered backends + the CPU variant read
# from /proc/self/maps). It does NOT grep the tools' "load_backend: loaded ..."
# lines: llama.cpp's logger is asynchronous and `--list-devices` exits before it
# drains, so those lines are dropped even when the load succeeds -- the first
# version of this gate failed a working image for exactly that reason. The build
# runner has no GPU and no libcuda.so.1, so only CPU is required here; the CUDA
# module's load is checked on the pod by kld-bootstrap.sh, where the driver is.
#
# Comments stay outside the RUN: a `#` line between backslash continuations
# depends on the parser stripping it, which is not a thing to rely on in a gate.
RUN set -eu; \
    MISSING="$(for f in /opt/llama/bin/llama-perplexity /opt/llama/lib/libggml-cuda.so /opt/llama/lib/libggml-cpu-*.so; do ldd "$f" 2>/dev/null; done \
                 | grep 'not found' | grep -v 'libcuda\.so\.1' || true)"; \
    if [ -n "$MISSING" ]; then \
        echo "FAIL: missing non-driver library:"; echo "$MISSING"; exit 1; \
    fi; \
    python3 /opt/llama/verify-backends.py --require CPU; \
    test -s /opt/llama/CPU_VARIANTS.txt; \
    test -s /opt/llama/CCCL_VERSION.txt; \
    test -s /opt/llama/PYDEPS.txt; \
    grep -iE '^(torch|transformers|huggingface.hub|tokenizers|numpy|gguf)[=@ ]' /opt/llama/PYDEPS.txt || true; \
    test -x /opt/llama/bin/llama-perplexity; \
    test -x /opt/llama/bin/llama-quantize; \
    test -s /opt/llama/REVISION; \
    test -s /opt/llama/NUMERICS.txt; \
    /opt/llama/venv/bin/python -c 'import torch, transformers, gguf; print("conv deps OK", torch.__version__)'; \
    cd /opt/llama && /opt/llama/venv/bin/python convert_hf_to_gguf.py --help >/dev/null; \
    echo "PASS: runtime image verified at $(cat /opt/llama/REVISION)"

CMD ["/usr/local/bin/kld-bootstrap.sh"]
