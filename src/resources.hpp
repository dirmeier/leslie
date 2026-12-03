#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace leslie {

// One GPU of a node.
struct GpuInfo {
  // The index that `nvidia-smi` gives the GPU.
  int index;
  // The UUID of the GPU, for example `GPU-abc`.
  std::string uuid;
};

// Tells whether a text can be a GPU UUID.
// Returns true for a non-empty text with no white space and no comma.
[[nodiscard]] bool is_valid_gpu_uuid(std::string_view uuid);

// Reads the output of `nvidia-smi --query-gpu=index,uuid
// --format=csv,noheader`.
//
// The lines look like `0, GPU-abc`. A malformed line is skipped.
//
// Returns the GPUs, in the order of the input.
std::vector<GpuInfo> parse_nvidia_smi(std::string_view csv);

// How long discover_gpus waits for `nvidia-smi` by default. A hung driver would
// block `up` and the auto-start of `submit`, which run it before they detach.
inline constexpr int nvidia_smi_timeout_seconds = 30;

// Finds the GPUs of this host.
//
// It runs `nvidia-smi` and kills it after `timeout_seconds`. A time-out also
// writes one warning line to stderr.
//
// Returns the GPUs, or an empty list if `nvidia-smi` is missing, fails or does
// not answer in time.
std::vector<GpuInfo> discover_gpus(
    int timeout_seconds = nvidia_smi_timeout_seconds);

// Finds the logical cores that this process may run on, as `sched_getaffinity`
// reports them.
// Returns the core numbers, in ascending order.
std::vector<int> discover_cores();

// Applies `CUDA_VISIBLE_DEVICES` to a list of GPUs.
//
// A value, even an empty one, is a comma-separated list of indices (digits) and
// UUIDs. Unknown tokens are ignored, so an empty value selects nothing.
//
// `cuda_visible` is the value of the variable, or nothing if it is not set.
// Nothing keeps all GPUs.
//
// Returns the selected GPUs, in the order of `all`.
std::vector<GpuInfo> filter_gpus(
    std::vector<GpuInfo> all, const std::optional<std::string>& cuda_visible);

// The GPUs and cores that a node has free.
struct Free {
  // UUIDs of the free GPUs.
  std::vector<std::string> gpus;
  // The free logical cores.
  std::vector<int> cores;
};

// What a waiting job asks for.
struct Request {
  // The job ID.
  int64_t id;
  // The number of GPUs.
  int gpus;
  // The number of CPU cores.
  int cpus;
};

// The GPUs and cores that a job gets.
struct Assignment {
  // The job ID.
  int64_t id;
  // UUIDs of the GPUs.
  std::vector<std::string> gpus;
  // The logical cores, in ascending order.
  std::vector<int> cores;
};

// Chooses which waiting jobs start now, and on which GPUs and cores.
//
// It walks `pending` once, in the order given. A job that fits gets the first
// free GPUs and the lowest free cores, and those are taken out of the free
// lists. A job that does not fit is skipped and reserves nothing, so a smaller
// job behind it can start first. A request with `gpus < 0` or `cpus < 1` is
// never placed.
//
// `free` holds the GPUs and cores that are free. The function works on its own
// copy. `pending` holds the waiting jobs, in ID order.
//
// Returns one assignment for each job that fits, in the order of `pending`.
std::vector<Assignment> place(Free free, const std::vector<Request>& pending);

}  // namespace leslie
