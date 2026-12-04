#pragma once

#include <sys/types.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "fsops.hpp"
#include "queue.hpp"
#include "resources.hpp"

namespace leslie {

// What a worker tells about its node: the node file `nodes/<host>`.
struct NodeInfo {
  // The host name.
  std::string host;
  // The process ID of the worker.
  pid_t pid;
  // The start time of the worker process: field 22 of `/proc/<pid>/stat`, in
  // clock ticks since boot. It tells the worker from a process that got the
  // same pid later. A node file of an older worker has none.
  std::optional<int64_t> pid_start;
  // All GPUs the worker may use.
  std::vector<GpuInfo> gpus;
  // All logical cores the worker may use.
  std::vector<int> cores;
};

// Writes a node file as text.
//
// The file uses the line format of the job file (see put_line): `host` and
// `pid` once, `pid_start` once if it is set, then one `gpu <index> <uuid>` line
// for each GPU and one `core <number>` line for each core:
//
//   host n01
//   pid 1234
//   pid_start 987654
//   gpu 0 GPU-aaa
//   gpu 1 GPU-bbb
//   core 0
//   core 1
//
// Returns the text of the node file.
std::string serialize_node(const NodeInfo& node);

// Reads a node file. It is the strict inverse of serialize_node().
//
// It refuses a missing or repeated `host` or `pid`, an unknown key, a blank
// line, a bad number, an empty host, `pid < 1`, a negative GPU index or core,
// and a bad UUID (see is_valid_gpu_uuid). `pid_start` is optional and at most
// once, and it must not be negative.
//
// Returns the node, or nothing for anything serialize_node() does not write.
[[nodiscard]] std::optional<NodeInfo> parse_node(std::string_view text);

// After this many seconds without a write, a node file counts as dead.
inline constexpr int dead_after_seconds = 180;

// A node file together with the state of its worker.
struct NodeStatus {
  // What the node file says.
  NodeInfo info;
  // False if the node file is older than dead_after_seconds, or if the
  // worker of this host is gone.
  bool alive;
  // The modification time of the node file.
  int64_t last_seen;
};

// Reads the node files of all nodes.
//
// It reads every parsable file in `nodes/` and skips the others. A node is
// alive if `clock.now() - last_seen <= dead_after_seconds`, both in filesystem
// time. The node of this host must also have a running worker: a crash leaves
// its file fresh for up to dead_after_seconds, and only this host can look up
// the pid. With `pid_start`, the process must also have that start time, so a
// new process with the same pid does not count. Without it (an older worker),
// the pid only has to exist (EPERM counts as running). A missing or empty
// `nodes/` gives an empty list, and then `clock` is not asked. It never throws.
//
// `clock` is the filesystem clock of the command. A command that polls passes
// the same one every time, so it writes one probe file, not one for each poll.
//
// Returns the nodes, sorted by host.
std::vector<NodeStatus> read_nodes(const Paths& paths, FsClock& clock);

// The same, for a command that reads the nodes once: it makes its own clock.
std::vector<NodeStatus> read_nodes(const Paths& paths);

// Finds the node of a host. It compares host names as text, so a host name
// never becomes a path.
//
// `nodes` are the nodes, from read_nodes().
//
// Returns the node, or nullptr if `nodes` has none for `host`.
[[nodiscard]] const NodeStatus* find_node(std::span<const NodeStatus> nodes,
                                          std::string_view host);

// Tells whether the worker of a host answers.
//
// Returns true if `nodes` has an alive node for `host`.
[[nodiscard]] bool is_alive(std::span<const NodeStatus> nodes,
                            std::string_view host);

}  // namespace leslie
