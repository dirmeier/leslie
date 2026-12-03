#include "resources.hpp"

#include <sched.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <optional>
#include <ranges>
#include <string>
#include <system_error>
#include <vector>

#include "process.hpp"
#include "util.hpp"

namespace leslie {
namespace {

// Reads a GPU index.
// Returns the index, or nothing if `s` is not digits only or is too large for
// an int.
std::optional<int> parse_index(std::string_view s) {
  if (s.empty() ||
      !std::ranges::all_of(s, [](char c) { return c >= '0' && c <= '9'; })) {
    return std::nullopt;
  }
  return parse_whole<int>(s);
}

// Tells whether a token of `CUDA_VISIBLE_DEVICES` names a GPU. A token of
// digits names the GPU with that index. Any other token must equal the UUID.
// Returns true if the token names the GPU.
bool selects(std::string_view token, const GpuInfo& gpu) {
  const std::optional<int> index = parse_index(token);
  return index ? *index == gpu.index : token == gpu.uuid;
}

}  // namespace

bool is_valid_gpu_uuid(std::string_view uuid) {
  return !uuid.empty() && std::ranges::none_of(uuid, [](char c) {
    return c == ',' || std::isspace(static_cast<unsigned char>(c));
  });
}

std::vector<GpuInfo> parse_nvidia_smi(std::string_view csv) {
  std::vector<GpuInfo> gpus;
  while (!csv.empty()) {
    std::string_view line = csv.substr(0, csv.find('\n'));
    csv.remove_prefix(std::min(line.size() + 1, csv.size()));
    const size_t comma = line.find(',');
    if (comma == std::string_view::npos) continue;
    const std::optional<int> index = parse_index(trim(line.substr(0, comma)));
    const std::string_view uuid = trim(line.substr(comma + 1));
    if (index && is_valid_gpu_uuid(uuid)) {
      gpus.push_back({*index, std::string(uuid)});
    }
  }
  return gpus;
}

std::vector<GpuInfo> discover_gpus(int timeout_seconds) {
  const std::optional<Captured> smi = run_and_capture(
      {"nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"},
      std::chrono::seconds(timeout_seconds));
  // A node without GPUs has no `nvidia-smi`, so this is not an error.
  if (!smi) return {};
  if (smi->timed_out) {
    print_error("nvidia-smi did not answer within {} s; no GPUs are used",
                timeout_seconds);
    return {};
  }
  if (smi->status != 0) {
    print_error("nvidia-smi failed with status {}; no GPUs are used",
                smi->status);
    return {};
  }
  return parse_nvidia_smi(smi->output);
}

std::vector<int> discover_cores() {
  cpu_set_t set;
  CPU_ZERO(&set);
  std::vector<int> cores;
  // shortcut: CPU_SETSIZE is 1024 cores; use CPU_ALLOC for bigger machines.
  if (sched_getaffinity(0, sizeof set, &set) != 0) return cores;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &set)) cores.push_back(cpu);
  }
  return cores;
}

std::vector<GpuInfo> filter_gpus(
    std::vector<GpuInfo> all, const std::optional<std::string>& cuda_visible) {
  if (!cuda_visible) return all;
  const std::vector<std::string_view> tokens = split_list(*cuda_visible, ',');
  std::erase_if(all, [&](const GpuInfo& gpu) {
    return std::ranges::none_of(
        tokens, [&](std::string_view t) { return selects(t, gpu); });
  });
  return all;
}

std::vector<Assignment> place(Free free, const std::vector<Request>& pending) {
  // Sorted once; taking from the front keeps the rest sorted.
  std::ranges::sort(free.cores);
  std::vector<Assignment> placed;
  for (const Request& r : pending) {
    if (r.gpus < 0 || r.cpus < 1) continue;
    const auto gpus = static_cast<std::ptrdiff_t>(r.gpus);
    const auto cpus = static_cast<std::ptrdiff_t>(r.cpus);
    if (std::ssize(free.gpus) < gpus || std::ssize(free.cores) < cpus) continue;
    placed.push_back({r.id,
                      {free.gpus.begin(), free.gpus.begin() + gpus},
                      {free.cores.begin(), free.cores.begin() + cpus}});
    free.gpus.erase(free.gpus.begin(), free.gpus.begin() + gpus);
    free.cores.erase(free.cores.begin(), free.cores.begin() + cpus);
  }
  return placed;
}

}  // namespace leslie
