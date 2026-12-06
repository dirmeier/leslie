# Run the Linux CI build and tests on a Mac (leslie builds on Linux only).
#
# The image is Ubuntu 26.10 with g++ 16 from apt (Ubuntu's default g++ is
# 15). CI and the release build in this same image, so a Mac, CI and the
# release use one set of tools.
#
# Without the dev container, run `make docker-test`. It does this:
#   docker build -t leslie-dev -f .devcontainer/Dockerfile .devcontainer
#   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
#     -v "$PWD":/work -w /work leslie-dev make test
FROM ubuntu:26.10

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      g++-16 clang-tidy meson ninja-build pkg-config git ca-certificates make \
    && rm -rf /var/lib/apt/lists/*

# Meson reads CXX when it sets up a build folder.
ENV CXX=g++-16

# The tests must not run as root, so this image does not either.
RUN useradd -m dev
USER dev
WORKDIR /work

CMD ["bash"]
