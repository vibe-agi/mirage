# The Mirage GLM image (roadmap #6): the native GLM service (glm_service.sh) without sglang -- rank 0's glm_front.py
# (FastAPI / uvicorn, the model's tokenizer and chat template through transformers, glm_media.py's Pillow + numpy,
# glm_parsers.py) and glm_engine on every rank. Built OFFLINE by image_build.sh (`docker build --network none` on a
# context it fetched and checked against image-inputs.tsv); never edit it without regenerating the tag (image_build.sh
# tag) and glm_service.sh's IMAGE default.
#
#   base     nvidia/cuda:13.0.1-base-ubuntu24.04 (arm64 config sha256:bd59924159b3..., the base of Mirage's DeepSeek
#            image), by a local tag image_build.sh puts on that verified ID: Ubuntu 24.04 (glibc 2.39, libstdc++ with
#            GLIBCXX_3.4.33 >= the engine's 3.4.32 and NCCL's 3.4.30), cudart 13.0.88 and the NVIDIA runtime variables.
#            glm_engine needs no CUDA library from the image (its NEEDED: libc, libm, libgcc_s, libstdc++, libibverbs,
#            libnccl; cudart is static, libcuda / libnvidia-ml come from the driver, libnccl.so.2 from the ring build
#            mounted at /opt/tp4-nccl/lib)
#   verbs    Ubuntu rdma-core 50.0-2ubuntu0.2 (libibverbs1, ibverbs-providers: mlx5, ibverbs-utils), the hosts'
#            version, with libnl 3.7.0-0.3build1.1 and adduser (libibverbs1's dependencies)
#   python   CPython 3.12.16, python-build-standalone 20261110 install_only_stripped, at /opt/python3.12 (the sglang
#            image runs uv's 3.12.16)
#   packages requirements.glm.txt: the 40 wheels of the front, each the sglang image's version, hashed
ARG BASE=mirage-glm-base:cuda13.0.1-base-ubuntu24.04
FROM ${BASE}
ARG PBS=cpython-3.12.16+20261110-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 DEBIAN_FRONTEND=noninteractive
COPY debs/ /tmp/debs/
RUN apt-get install --yes --no-install-recommends -o Dir::Etc::sourcelist=/dev/null -o Dir::Etc::sourceparts=- \
        /tmp/debs/*.deb \
    && rm -rf /tmp/debs /var/lib/apt/lists/* /var/cache/apt/archives/*.deb \
    && dpkg-query -W -f '${Package}=${Version}\n' libibverbs1 ibverbs-providers ibverbs-utils libnl-3-200 \
        libnl-route-3-200 > /etc/mirage-glm-debs.txt
COPY python/ /tmp/python/
RUN tar -C /opt -xzf /tmp/python/${PBS} && mv /opt/python /opt/python3.12 && rm -rf /tmp/python \
    && { /opt/python3.12/bin/python3 -m pip --version > /dev/null 2>&1 \
         || /opt/python3.12/bin/python3 -m ensurepip --default-pip > /dev/null; } \
    && /opt/python3.12/bin/python3 -m compileall -q -j 0 /opt/python3.12/lib/python3.12 > /dev/null
ENV PATH=/opt/python3.12/bin:${PATH}
COPY wheels/ /tmp/wheels/
COPY requirements.glm.txt /tmp/requirements.glm.txt
RUN python3 -m pip install --no-index --find-links /tmp/wheels --require-hashes --no-deps --no-cache-dir \
        --disable-pip-version-check -r /tmp/requirements.glm.txt \
    && python3 -m pip check \
    && python3 -m pip freeze > /etc/mirage-glm-pip-freeze.txt \
    && rm -rf /tmp/wheels /tmp/requirements.glm.txt \
    && chmod -R a+rX /opt/python3.12
LABEL org.opencontainers.image.title="mirage-glm" \
      org.opencontainers.image.description="Mirage native GLM service (glm_engine + glm_front.py), no sglang"
ENTRYPOINT []
CMD ["bash"]
