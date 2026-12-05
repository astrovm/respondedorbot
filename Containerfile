# Same Debian release as the runtime image: botd links against its glibc and OpenSSL.
FROM mirror.gcr.io/library/rust:1.100.0-slim-trixie AS chef
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && cargo install cargo-chef --version 0.1.78 --locked

FROM chef AS planner
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
RUN cargo chef prepare --recipe-path recipe.json

FROM chef AS rust-builder
COPY --from=planner /app/recipe.json recipe.json
RUN cargo chef cook --locked --release --package botd --recipe-path recipe.json

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
RUN cargo build --locked --release -p botd

FROM mirror.gcr.io/library/debian:trixie-slim AS runtime
WORKDIR /app

# chromium: web_fetch renders pages built by JavaScript in headless Chromium,
# and page_screenshot takes pictures of pages with it.
# fonts-liberation, fonts-noto-color-emoji: screenshots show common web fonts
# and emoji instead of empty boxes.
# tini: runs as PID 1 and reaps the helper processes Chromium leaves behind,
# which botd would otherwise collect as zombies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libopus0 \
    libssl3t64 \
    libzstd1 \
    zlib1g \
    ffmpeg \
    chromium \
    fonts-liberation \
    fonts-noto-color-emoji \
    tini \
    && rm -rf /var/lib/apt/lists/*

COPY --from=rust-builder /app/target/release/botd /usr/local/bin/botd
COPY crates/bot-adapters/fonts/LICENSE.txt /usr/share/doc/botd/DejaVu-LICENSE.txt

RUN useradd -m -u 1000 botuser && chown -R botuser:botuser /app
USER botuser

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/usr/local/bin/botd"]
