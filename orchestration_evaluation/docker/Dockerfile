# orchestration_evaluation/docker/Dockerfile
#
# Builds one image, reused by all three party containers (party0/1/2 in
# docker-compose.yml differ only by the PLAYER_ID env var at `docker
# compose run` time, not by image). Mirrors the build the team already
# did on the host machine (README Phase 4 notes: needed libgmp-dev,
# then `make -j$(nproc) mascot-party.x`).
#
# We build mascot-party.x ONLY (not the whole MP-SPDZ suite) to keep
# the image and build time down -- that's the only binary this project
# uses.
#
# MP_SPDZ_REF pins a commit/tag so all three containers (built from the
# same image, so this only matters if you rebuild later) get an
# identical binary -- avoids a protocol mismatch between parties, which
# MP-SPDZ will refuse to run anyway (it checks a program hash), but
# better to never hit that.
ARG MP_SPDZ_REF=v0.3.9

FROM ubuntu:24.04 AS builder

ARG MP_SPDZ_REF
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        automake build-essential clang cmake git \
        libboost-dev libboost-thread-dev libboost-filesystem-dev \
        libboost-iostreams-dev \
        libgmp-dev libntl-dev libsodium-dev libssl-dev libtool \
        python3 texinfo yasm ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /root
RUN git clone --branch ${MP_SPDZ_REF} --depth 1 \
        https://github.com/data61/MP-SPDZ.git MP-SPDZ

WORKDIR /root/MP-SPDZ
# MOD = -DRING_SIZE etc. left at defaults -- match whatever the host build
# used. If your host CONFIG.mine has custom flags, copy it in here too.
RUN make -j"$(nproc)" mascot-party.x

# --- runtime image: don't ship the compiler toolchain ---
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        libboost-thread-dev libboost-filesystem-dev libboost-iostreams-dev \
        libgmp10 libgmpxx4ldbl libntl-dev libsodium23 libssl3 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /mp-spdz
COPY --from=builder /root/MP-SPDZ/mascot-party.x ./mascot-party.x
COPY --from=builder /root/MP-SPDZ/libSPDZ.so ./libSPDZ.so
# mascot-party.x dynamically links against libSPDZ.so (built alongside
# it, not statically linked in) -- without this copy + LD_LIBRARY_PATH,
# the binary is present but fails at exec time with "error while
# loading shared libraries: libSPDZ.so: cannot open shared object file".
#
# Same problem, same fix, for libgmpxx.so.4: the runtime stage's
# `libgmpxx4ldbl` apt package does NOT reliably provide the unversioned
# `libgmpxx.so.4` soname on ubuntu:24.04 (that symlink comes from
# libgmp-dev's postinst, which only the builder stage has installed) --
# confirmed via `ldd mascot-party.x` inside the built runtime image
# showing "libgmpxx.so.4 => not found" even though libgmpxx4ldbl was
# installed. Copying the exact .so the binary was actually linked
# against, straight from the builder, sidesteps trusting the runtime
# package's symlink at all -- same reasoning as libSPDZ.so above.
COPY --from=builder /usr/lib/x86_64-linux-gnu/libgmpxx.so.4* ./
ENV LD_LIBRARY_PATH=/mp-spdz
# Compiled bytecode for the patched 3-party program (Programs/Bytecode,
# Programs/Schedules -- whatever `compile.py` produced on the host) gets
# bind-mounted in at run time (see docker-compose.yml `compiled-program`
# volume) rather than baked into the image, so recompiling the .mpc
# source doesn't require a full image rebuild. Same for SSL certs
# (Player-Data/*.pem, *.key) -- generated once on the host via
# Scripts/setup-ssl.sh 3, then split per-party by docker_mpc_adapter.py
# (see its prepare_party_dir()) so each container only ever receives
# its own private key.

COPY orchestration_evaluation/docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
