.PHONY: build test static tidy format docker-image docker-test docker-static \
  docker-tidy
.DEFAULT_GOAL := static

build:
	test -f build/build.ninja || meson setup build -Db_sanitize=address,undefined
	meson compile -C build

test: build
	ASAN_OPTIONS=detect_leaks=0 meson test -C build --print-errorlogs

static:
	test -f build-static/build.ninja || \
	  meson setup build-static -Dstatic=true --buildtype=release
	meson compile -C build-static

# clang-tidy reads the compile commands of build/ (the sanitizer build). It
# checks src/ only, and it reports warnings without failing.
tidy: build
	run-clang-tidy -quiet -p build 'src/.*\.cpp$$'

format:
	pre-commit run --all-files

# For a Mac and for CI: leslie builds on Linux only, so build and test in the
# dev container. It runs as the caller's user, so build/ belongs to the caller.
DOCKER_RUN = docker run --rm --user "$$(id -u):$$(id -g)" -e HOME=/tmp \
  -v "$(CURDIR)":/work -w /work leslie-dev

docker-image:
	docker build -t leslie-dev -f .devcontainer/Dockerfile .devcontainer

docker-test: docker-image
	$(DOCKER_RUN) make test

docker-static: docker-image
	$(DOCKER_RUN) sh -c 'make static && meson test -C build-static --print-errorlogs'

docker-tidy: docker-image
	$(DOCKER_RUN) make tidy
