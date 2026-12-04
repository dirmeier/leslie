#include "node.hpp"

#include <signal.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "fsops.hpp"
#include "hostlock.hpp"
#include "job_process.hpp"
#include "util.hpp"

namespace leslie {
namespace {

using Value = const std::string&;

// A repeated key is refused, so a field that is still empty has not been read.
bool read_host(NodeInfo& node, Value value) {
  if (!node.host.empty()) return false;
  node.host = value;
  return !value.empty();
}

bool read_pid(NodeInfo& node, Value value) {
  return node.pid == 0 && parse_whole(value, node.pid) && node.pid >= 1;
}

// A repeated line is refused, and so is a negative number.
bool read_pid_start(NodeInfo& node, Value value) {
  int64_t ticks = 0;
  if (node.pid_start || !parse_whole(value, ticks) || ticks < 0) return false;
  node.pid_start = ticks;
  return true;
}

// Reads `<index> <uuid>`.
bool read_gpu(NodeInfo& node, Value value) {
  const std::size_t space = value.find(' ');
  if (space == std::string::npos) return false;
  GpuInfo gpu;
  const std::string uuid = value.substr(space + 1);
  if (!parse_whole(std::string_view(value).substr(0, space), gpu.index) ||
      gpu.index < 0 || !is_valid_gpu_uuid(uuid)) {
    return false;
  }
  gpu.uuid = uuid;
  node.gpus.push_back(std::move(gpu));
  return true;
}

bool read_core(NodeInfo& node, Value value) {
  return parse_whole(value, node.cores.emplace_back()) &&
         node.cores.back() >= 0;
}

const auto node_fields = std::to_array<Field<NodeInfo>>({
    {"host", read_host},
    {"pid", read_pid},
    {"pid_start", read_pid_start},
    {"gpu", read_gpu},
    {"core", read_core},
});

// Whether the worker of a node of this host still runs. A pid alone is not
// enough when the node file has the start time: the kernel may have given the
// pid to a new process.
bool worker_runs(const NodeInfo& info) {
  if (info.pid_start) return process_start_time(info.pid) == info.pid_start;
  return kill(info.pid, 0) == 0 || errno != ESRCH;
}

}  // namespace

std::string serialize_node(const NodeInfo& node) {
  std::string out;
  put_line(out, "host", node.host);
  put_line(out, "pid", node.pid);
  if (node.pid_start) put_line(out, "pid_start", *node.pid_start);
  for (const GpuInfo& gpu : node.gpus) {
    put_line(out, "gpu", std::format("{} {}", gpu.index, gpu.uuid));
  }
  for (const int core : node.cores) put_line(out, "core", core);
  return out;
}

std::optional<NodeInfo> parse_node(std::string_view text) {
  NodeInfo node{};
  if (!read_fields(text, node, node_fields) || node.host.empty() ||
      node.pid == 0) {
    return std::nullopt;
  }
  return node;
}

std::vector<NodeStatus> read_nodes(const Paths& paths, FsClock& clock) {
  std::vector<NodeStatus> nodes;
  const std::vector<std::string> names = list_names(paths.nodes());
  if (names.empty()) return nodes;
  const int64_t now = clock.now();
  const std::string this_host = local_host_name();
  for (const std::string& name : names) {
    const fs::path file = paths.nodes() / name;
    // Open before reading anything, so a network client does not use a cache.
    const std::optional<int64_t> mtime = mtime_after_open(file);
    if (!mtime) continue;
    const std::optional<std::string> text = read_file(file);
    if (!text) continue;
    std::optional<NodeInfo> info = parse_node(*text);
    if (!info) continue;
    const bool fresh = now - *mtime <= dead_after_seconds;
    const bool runs = info->host != this_host || worker_runs(*info);
    nodes.push_back({std::move(*info), fresh && runs, *mtime});
  }
  std::ranges::sort(nodes, {}, [](const NodeStatus& n) -> const std::string& {
    return n.info.host;
  });
  return nodes;
}

std::vector<NodeStatus> read_nodes(const Paths& paths) {
  FsClock clock(paths.tmp());
  return read_nodes(paths, clock);
}

const NodeStatus* find_node(std::span<const NodeStatus> nodes,
                            std::string_view host) {
  const auto it = std::ranges::find(nodes, host, [](const NodeStatus& node) {
    return std::string_view(node.info.host);
  });
  return it == nodes.end() ? nullptr : &*it;
}

bool is_alive(std::span<const NodeStatus> nodes, std::string_view host) {
  const NodeStatus* node = find_node(nodes, host);
  return node != nullptr && node->alive;
}

}  // namespace leslie
