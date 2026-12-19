FROM ubuntu:24.04 AS tools
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl
ARG TARGETARCH
COPY checksums.* ./
RUN set -eu; \
    arch=$(uname -m); \
    fetch() { curl -fsSL --retry 3 --speed-limit 1024 --speed-time 20 "$2" -o "$1.tar.gz"; }; \
    fetch duckdb "https://github.com/duckdb/duckdb/releases/download/v2.0.1/duckdb-cli-linux-${TARGETARCH}.tar.gz"; \
    fetch uv "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-${arch}-unknown-linux-gnu.tar.gz"; \
    fetch sccache "https://github.com/mozilla/sccache/releases/download/v0.21.0/sccache-v0.21.0-${arch}-unknown-linux-musl.tar.gz"; \
    fetch cargo-deny "https://github.com/EmbarkStudios/cargo-deny/releases/download/0.22.3/cargo-deny-0.22.3-${arch}-unknown-linux-musl.tar.gz"; \
    sha256sum -c "checksums.$TARGETARCH"; \
    mkdir /out; \
    tar -xzf duckdb.tar.gz -C /out; \
    for tool in uv sccache cargo-deny; do \
        tar -xzf "$tool.tar.gz" --strip-components=1 -C /out --wildcards "*/$tool"; \
    done; \
    tar -xzf uv.tar.gz --strip-components=1 -C /out --wildcards '*/uvx'; \
    /out/duckdb --version

FROM ubuntu:24.04 AS rust
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSL --retry 3 https://sh.rustup.rs -o rustup.sh \
    && sh rustup.sh -y --profile minimal --default-toolchain 1.95 --component rustfmt,clippy

FROM nvidia/cuda:13.5.0-devel-ubuntu24.04
ADD --chmod=644 --checksum=sha256:8b2a587ffd672c4687e7581dad4b2f6c1bb2ad6b480cd9771ba2ff48e0b8c75d \
    https://apt.llvm.org/llvm-snapshot.gpg.key /etc/apt/keyrings/llvm.asc
RUN echo 'deb [signed-by=/etc/apt/keyrings/llvm.asc] https://apt.llvm.org/noble/ llvm-toolchain-noble-22 main' > /etc/apt/sources.list.d/llvm.list \
    && apt-get update -o APT::Update::Error-Mode=any \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential clang-22 g++-14 cmake mold ninja-build pkg-config libssl-dev protobuf-compiler \
        ca-certificates curl git jq linux-tools-generic python3 ripgrep \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/lib/linux-tools/*/perf /usr/local/bin/perf \
    && perf --version

COPY --from=rust /root/.cargo /root/.cargo
COPY --from=rust /root/.rustup /root/.rustup
COPY --from=tools /out/ /usr/local/bin/
ENV PATH="/root/.cargo/bin:/usr/lib/llvm-22/bin:${PATH}" \
    CC=clang CXX=clang++ CUDAHOSTCXX=clang++ NVCC_CCBIN=clang++ \
    CXXFLAGS=-std=c++23 CUDAFLAGS=-std=c++23 \
    CMAKE_C_COMPILER_LAUNCHER=sccache CMAKE_CXX_COMPILER_LAUNCHER=sccache \
    CMAKE_CUDA_COMPILER_LAUNCHER=sccache \
    RUSTC_WRAPPER=sccache CARGO_INCREMENTAL=0 SCCACHE_DIR=/cache/sccache
RUN cd /usr/lib/llvm-22/bin \
    && ln -s clang cc && ln -s clang++ c++ \
    && echo '-fuse-ld=mold' > clang.cfg \
    && ln -s clang.cfg clang++.cfg
COPY <<'EOF_CARGO' /root/.cargo/config.toml
[build]
rustflags = ["-C", "link-arg=-fuse-ld=mold"]
EOF_CARGO
WORKDIR /workspace
