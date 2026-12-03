.PHONY: build test static tidy format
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
