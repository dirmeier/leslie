#include "node.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>

#include <ctime>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fsops.hpp"
#include "hostlock.hpp"
#include "job_process.hpp"
#include "queue.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

NodeInfo sample(std::string host = "n01") {
  return NodeInfo{.host = std::move(host),
                  .pid = 1234,
                  .pid_start = 5678,
                  .gpus = {{0, "GPU-aaa"}, {1, "GPU-bbb"}},
                  .cores = {0, 1, 2, 3}};
}

void expect_same(const NodeInfo& a, const NodeInfo& b) {
  EXPECT_EQ(a.host, b.host);
  EXPECT_EQ(a.pid, b.pid);
  EXPECT_EQ(a.pid_start, b.pid_start);
  ASSERT_EQ(a.gpus.size(), b.gpus.size());
  for (size_t i = 0; i < a.gpus.size(); ++i) {
    EXPECT_EQ(a.gpus[i].index, b.gpus[i].index);
    EXPECT_EQ(a.gpus[i].uuid, b.gpus[i].uuid);
  }
  EXPECT_EQ(a.cores, b.cores);
}

class Node : public testing::Test {
protected:
  Node() {
    paths_.home = dir_.path() / "home";
    init_dirs(paths_);
  }

  void write(const NodeInfo& node) {
    ASSERT_TRUE(replace_file(paths_.tmp(), paths_.node_file(node.host),
                             serialize_node(node)));
  }

  void set_age(const std::string& host, int seconds) {
    const timespec when = {.tv_sec = std::time(nullptr) - seconds,
                           .tv_nsec = 0};
    const timespec times[2] = {when, when};
    ASSERT_EQ(utimensat(AT_FDCWD, paths_.node_file(host).c_str(), times, 0), 0);
  }

  // The sample text with its first `from` replaced by `to`; checks that the
  // sample itself parses, so a rejection is the edit's fault.
  std::optional<NodeInfo> parse_edited(std::string_view from,
                                       std::string_view to) {
    std::string text = serialize_node(sample());
    EXPECT_TRUE(parse_node(text).has_value());
    const size_t at = text.find(from);
    EXPECT_NE(at, std::string::npos) << from;
    if (at == std::string::npos) return std::nullopt;
    text.replace(at, from.size(), to);
    return parse_node(text);
  }

  TempDir dir_;
  Paths paths_;
};

TEST_F(Node, NodeRoundTrip) {
  const NodeInfo node = sample();
  const auto back = parse_node(serialize_node(node));
  ASSERT_TRUE(back.has_value());
  expect_same(*back, node);
}

TEST_F(Node, EmptyListsRoundTrip) {
  NodeInfo node = sample();
  node.gpus.clear();
  const auto back = parse_node(serialize_node(node));
  ASSERT_TRUE(back.has_value());
  expect_same(*back, node);
  node.cores.clear();
  const auto none = parse_node(serialize_node(node));
  ASSERT_TRUE(none.has_value());
  expect_same(*none, node);
}

TEST_F(Node, SerializeUsesTheDocumentedFormat) {
  EXPECT_EQ(serialize_node(sample()),
            "host n01\npid 1234\npid_start 5678\ngpu 0 GPU-aaa\n"
            "gpu 1 GPU-bbb\n"
            "core 0\ncore 1\ncore 2\ncore 3\n");
}

TEST_F(Node, ParseNodeRejectsAMissingKey) {
  EXPECT_FALSE(parse_edited("host n01\n", ""));
  EXPECT_FALSE(parse_edited("pid 1234\n", ""));
  EXPECT_FALSE(parse_node(""));
}

TEST_F(Node, ParseNodeRejectsARepeatedKey) {
  EXPECT_FALSE(parse_edited("pid 1234\n", "pid 1234\npid 1234\n"));
  EXPECT_FALSE(parse_edited("host n01\n", "host n01\nhost n01\n"));
}

TEST_F(Node, ParseNodeAcceptsAFileWithoutPidStart) {
  const auto node = parse_edited("pid_start 5678\n", "");
  ASSERT_TRUE(node.has_value());
  EXPECT_FALSE(node->pid_start.has_value());
}

TEST_F(Node, ParseNodeRejectsARepeatedOrBadPidStart) {
  EXPECT_FALSE(
      parse_edited("pid_start 5678\n", "pid_start 5678\npid_start 5678\n"));
  EXPECT_FALSE(parse_edited("pid_start 5678", "pid_start x"));
  EXPECT_FALSE(parse_edited("pid_start 5678", "pid_start -1"));
}

TEST_F(Node, ParseNodeRejectsAnUnknownKey) {
  EXPECT_FALSE(parse_edited("core 3\n", "core 3\nextra 1\n"));
  EXPECT_FALSE(parse_edited("core 3\n", "core 3\nfree_gpu 0\n"));
  EXPECT_FALSE(parse_edited("core 3\n", "core 3\nno value\n"));
  EXPECT_FALSE(parse_edited("pid 1234", "pid=1234"));  // The old format.
}

TEST_F(Node, ParseNodeRejectsABadNumber) {
  EXPECT_FALSE(parse_edited("pid 1234", "pid 12x4"));
  EXPECT_FALSE(parse_edited("pid 1234", "pid "));
  EXPECT_FALSE(parse_edited("pid 1234", "pid 99999999999"));
  EXPECT_FALSE(parse_edited("core 3", "core one"));
  EXPECT_FALSE(parse_edited("core 3", "core "));
  EXPECT_FALSE(parse_edited("0 GPU-aaa", "a GPU-aaa"));
  EXPECT_FALSE(parse_edited("0 GPU-aaa", "GPU-aaa"));
}

TEST_F(Node, ParseNodeRejectsAnEmptyHost) {
  EXPECT_FALSE(parse_edited("host n01", "host "));
}

TEST_F(Node, ParseNodeRejectsABlankLine) {
  EXPECT_FALSE(parse_edited("pid 1234\n", "\npid 1234\n"));
  EXPECT_FALSE(parse_edited("pid 1234\n", "pid 1234\n\n"));
  EXPECT_FALSE(parse_edited("core 3\n", "core 3\n\n"));
}

TEST_F(Node, ParseNodeRejectsAPidBelowOne) {
  EXPECT_FALSE(parse_edited("pid 1234", "pid 0"));
  EXPECT_FALSE(parse_edited("pid 1234", "pid -5"));
}

TEST_F(Node, ParseNodeRejectsANegativeGpuIndex) {
  EXPECT_FALSE(parse_edited("0 GPU-aaa", "-1 GPU-aaa"));
}

TEST_F(Node, ParseNodeRejectsANegativeCore) {
  EXPECT_FALSE(parse_edited("core 3", "core -1"));
}

TEST_F(Node, ParseNodeRejectsABadUuid) {
  EXPECT_FALSE(parse_edited("0 GPU-aaa", "0 "));
  EXPECT_FALSE(parse_edited("0 GPU-aaa", "0 GPU aaa"));
  EXPECT_FALSE(parse_edited("0 GPU-aaa", "0 GPU\taaa"));
  EXPECT_FALSE(parse_edited("0 GPU-aaa", "0 GPU,aaa"));
}

TEST_F(Node, ReadNodesMarksOldFileDead) {
  write(sample("old"));
  write(sample("fresh"));
  write(sample("recent"));
  set_age("old", dead_after_seconds + 1);
  set_age("recent", dead_after_seconds - 10);

  const auto nodes = read_nodes(paths_);
  ASSERT_EQ(nodes.size(), 3u);
  EXPECT_EQ(nodes[0].info.host, "fresh");
  EXPECT_TRUE(nodes[0].alive);
  EXPECT_EQ(nodes[1].info.host, "old");
  EXPECT_FALSE(nodes[1].alive);
  EXPECT_EQ(nodes[2].info.host, "recent");
  EXPECT_TRUE(nodes[2].alive);
  EXPECT_GT(nodes[0].last_seen, nodes[1].last_seen + dead_after_seconds);
}

TEST_F(Node, ReadNodesSortsByHostAndKeepsTheContent) {
  write(sample("n02"));
  write(sample("n01"));
  const auto nodes = read_nodes(paths_);
  ASSERT_EQ(nodes.size(), 2u);
  EXPECT_EQ(nodes[0].info.host, "n01");
  EXPECT_EQ(nodes[1].info.host, "n02");
  expect_same(nodes[0].info, sample("n01"));
}

TEST_F(Node, ReadNodesSkipsAnUnparsableFile) {
  write(sample("good"));
  std::ofstream(paths_.node_file("bad")) << "this is not a node file\n";
  std::ofstream(paths_.node_file("empty")) << "";
  const auto nodes = read_nodes(paths_);
  ASSERT_EQ(nodes.size(), 1u);
  EXPECT_EQ(nodes[0].info.host, "good");
}

TEST_F(Node, ReadNodesMarksAGoneWorkerOfThisHostDead) {
  NodeInfo gone = sample(local_host_name());
  gone.pid = dead_pid();  // A crash leaves the file fresh.
  write(gone);
  NodeInfo running = sample("n01");
  running.pid = getpid();
  write(running);
  NodeInfo other = sample("n02");  // Only its own host can look the pid up.
  other.pid = dead_pid();
  write(other);

  const auto nodes = read_nodes(paths_);
  EXPECT_FALSE(is_alive(nodes, local_host_name()));
  EXPECT_TRUE(is_alive(nodes, "n01"));
  EXPECT_TRUE(is_alive(nodes, "n02"));
}

TEST_F(Node, ReadNodesMarksAReusedPidOfThisHostDead) {
  NodeInfo reused = sample(local_host_name());
  reused.pid = getpid();  // A process with this pid runs, but not the worker.
  const auto start = process_start_time(getpid());
  ASSERT_TRUE(start.has_value());
  reused.pid_start = *start + 1;
  write(reused);
  EXPECT_FALSE(is_alive(read_nodes(paths_), local_host_name()));
}

TEST_F(Node, ReadNodesKeepsARunningWorkerOfThisHost) {
  NodeInfo mine = sample(local_host_name());
  mine.pid = getpid();
  mine.pid_start = process_start_time(getpid());
  ASSERT_TRUE(mine.pid_start.has_value());  // So the check of the start runs.
  write(mine);
  EXPECT_TRUE(is_alive(read_nodes(paths_), local_host_name()));
}

TEST_F(Node, ReadNodesChecksOnlyThePidOfAFileWithoutPidStart) {
  NodeInfo mine = sample(local_host_name());
  mine.pid = getpid();
  mine.pid_start.reset();
  write(mine);
  EXPECT_TRUE(is_alive(read_nodes(paths_), local_host_name()));
  mine.pid = dead_pid();
  write(mine);
  EXPECT_FALSE(is_alive(read_nodes(paths_), local_host_name()));
}

TEST_F(Node, FindNodeAndIsAliveLookUpByHostName) {
  write(sample("n01"));
  write(sample("old"));
  set_age("old", dead_after_seconds + 1);
  const auto nodes = read_nodes(paths_);

  ASSERT_NE(find_node(nodes, "old"), nullptr);
  EXPECT_EQ(find_node(nodes, "old")->info.host, "old");
  EXPECT_EQ(find_node(nodes, "n02"), nullptr);
  EXPECT_EQ(find_node(nodes, "../n01"), nullptr);
  EXPECT_TRUE(is_alive(nodes, "n01"));
  EXPECT_FALSE(is_alive(nodes, "old"));
  EXPECT_FALSE(is_alive(nodes, "n02"));
}

TEST_F(Node, ReadNodesWithoutFolderIsEmpty) {
  Paths missing;
  missing.home = dir_.path() / "nowhere";
  EXPECT_TRUE(read_nodes(missing).empty());
}

}  // namespace
}  // namespace leslie
