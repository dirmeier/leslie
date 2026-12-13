#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <expected>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "fsops.hpp"
#include "job.hpp"
#include "lifecycle.hpp"
#include "node.hpp"
#include "queue.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

class Submit : public testing::Test {
protected:
  Submit() {
    paths_.home = dir_.path() / "home";
    init_dirs(paths_);
  }

  // Writes nodes/<host>; `age` seconds old (a node file's age is its mtime).
  void write_node(const std::string& host, int gpus, int cores, int age = 0) {
    NodeInfo node{};
    node.host = host;
    node.pid = 1234;
    for (int i = 0; i < gpus; ++i) {
      node.gpus.push_back({i, "GPU-" + std::to_string(i)});
    }
    for (int i = 0; i < cores; ++i) node.cores.push_back(i);
    ASSERT_TRUE(replace_file(paths_.tmp(), paths_.node_file(host),
                             serialize_node(node)));
    const timespec when = {.tv_sec = std::time(nullptr) - age, .tv_nsec = 0};
    const timespec times[2] = {when, when};
    ASSERT_EQ(utimensat(AT_FDCWD, paths_.node_file(host).c_str(), times, 0), 0);
  }

  SubmitRequest request(int gpus = 0, int cpus = 1) {
    return SubmitRequest{gpus, cpus, {"python", "train.py"}};
  }

  // submit_job() with a filesystem clock of its own, as a command has one.
  std::expected<int64_t, std::string> submit(const SubmitRequest& request) {
    FsClock clock(paths_.tmp());
    return submit_job(paths_, request, clock);
  }

  TempDir dir_;
  Paths paths_;
};

TEST_F(Submit, SubmitWritesPendingFile) {
  const time_t before = std::time(nullptr);
  const auto id =
      submit({2, 4, {"/usr/bin/python3", "train.py", "--lr", "0.1"}});
  const time_t after = std::time(nullptr);
  ASSERT_TRUE(id.has_value()) << id.error();
  EXPECT_EQ(*id, 1);

  std::ifstream in(paths_.pending_file(1));
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  const auto job = parse_job(text);
  ASSERT_TRUE(job.has_value());
  EXPECT_EQ(job->id, 1);
  EXPECT_EQ(job->cwd, fs::current_path().string());
  EXPECT_EQ(job->gpus, 2);
  EXPECT_EQ(job->cpus, 4);
  EXPECT_GE(job->submitted_at, before);
  EXPECT_LE(job->submitted_at, after);
  const std::vector<std::string> command = {"/usr/bin/python3", "train.py",
                                            "--lr", "0.1"};
  EXPECT_EQ(job->args, command);
  EXPECT_FALSE(job->record.has_value());
  EXPECT_FALSE(job->result.has_value());

  // The job's environment is ours, entry by entry and in order.
  std::vector<std::string> env;
  for (char** e = environ; *e != nullptr; ++e) env.emplace_back(*e);
  EXPECT_EQ(job->env, env);
  EXPECT_TRUE(std::ranges::any_of(job->env, [](const std::string& entry) {
    return entry.starts_with("PATH=");
  }));

  struct stat st{};
  ASSERT_EQ(stat(paths_.pending_file(1).c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0600u);

  const auto second = submit(request());
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(*second, 2);
}

TEST_F(Submit, SubmitRefusesBadInput) {
  const auto negative = submit(request(-1, 1));
  ASSERT_FALSE(negative.has_value());
  EXPECT_EQ(negative.error(), "--gpus must not be negative");

  const auto no_cpus = submit(request(0, 0));
  ASSERT_FALSE(no_cpus.has_value());
  EXPECT_EQ(no_cpus.error(), "--cpus must be at least 1");

  const auto empty = submit({0, 1, {}});
  ASSERT_FALSE(empty.has_value());
  EXPECT_EQ(empty.error(), "no command given");

  // The first bad value is the one reported, and nothing was queued.
  EXPECT_EQ(submit({-1, 0, {}}).error(), "--gpus must not be negative");
  EXPECT_EQ(submit({0, 0, {}}).error(), "--cpus must be at least 1");
  EXPECT_TRUE(list_pending_ids(paths_).empty());
  EXPECT_EQ(allocate_id(paths_), 1);
}

TEST_F(Submit, SubmitAfterNeedsParentsThatExist) {
  SubmitRequest child = request();
  child.after = {1};
  EXPECT_EQ(submit(child).error(), "--after: no job 1");
  EXPECT_TRUE(list_pending_ids(paths_).empty());

  // A parent counts in each folder a job passes through.
  ASSERT_EQ(*submit(request()), 1);
  const auto pending_parent = submit(child);
  ASSERT_TRUE(pending_parent) << pending_parent.error();
  EXPECT_EQ(read_pending_job(paths_, *pending_parent)->after,
            (std::vector<int64_t>{1}));
  ASSERT_EQ(claim_job(paths_, 1, "n1"), ClaimResult::won);
  EXPECT_TRUE(submit(child));
  Job parent = *read_job(paths_.running_file(1, "n1"));
  ASSERT_TRUE(finish_job(paths_, "n1", parent, 0));
  EXPECT_TRUE(submit(child));

  child.after = {1, 99};
  EXPECT_EQ(submit(child).error(), "--after: no job 99");
}

// A parent that succeeded left no file, but its ID was handed out.
TEST_F(Submit, SubmitAfterAcceptsAParentThatLeftNoFile) {
  ASSERT_EQ(allocate_id(paths_), 1);
  SubmitRequest child = request();
  child.after = {1};
  EXPECT_TRUE(submit(child));
  child.after = {9};
  EXPECT_EQ(submit(child).error(), "--after: no job 9");
}

TEST_F(Submit, SubmitRefusesDuringDrain) {
  ASSERT_TRUE(create_exclusive(paths_.tmp(), paths_.drain(), ""));
  const auto id = submit(request());
  ASSERT_FALSE(id.has_value());
  EXPECT_NE(id.error().find("run `leslie up`"), std::string::npos)
      << id.error();
  EXPECT_TRUE(list_pending_ids(paths_).empty());
}

TEST_F(Submit, SubmitRefusesJobNoNodeCouldRun) {
  write_node("n01", 4, 8);

  const auto gpus = submit(request(8, 1));
  ASSERT_FALSE(gpus.has_value());
  EXPECT_EQ(gpus.error(), "no node has 8 GPUs (largest: 4)");

  const auto cpus = submit(request(1, 9));
  ASSERT_FALSE(cpus.has_value());
  EXPECT_EQ(cpus.error(), "no node has 9 CPUs (largest: 8)");

  // GPUs are checked first.
  EXPECT_EQ(submit(request(5, 9)).error(), "no node has 5 GPUs (largest: 4)");

  EXPECT_TRUE(submit(request(4, 8)).has_value());
  EXPECT_EQ(list_pending_ids(paths_).size(), 1u);
}

TEST_F(Submit, SubmitFitCheckUsesTheLargestNodeEvenIfItIsDead) {
  write_node("small", 1, 2);
  write_node("big", 4, 16, dead_after_seconds + 20);
  EXPECT_TRUE(submit(request(4, 16)).has_value());
  EXPECT_EQ(submit(request(5, 1)).error(), "no node has 5 GPUs (largest: 4)");
}

TEST_F(Submit, SubmitRefusesJobNoSingleNodeCouldRun) {
  // Each value fits some node, but no node has both.
  write_node("many-gpus", 4, 8);
  write_node("many-cores", 1, 64, dead_after_seconds + 20);

  const auto both = submit(request(4, 64));
  ASSERT_FALSE(both.has_value());
  EXPECT_EQ(both.error(),
            "no node has 4 GPUs and 64 CPUs (largest with 4 GPUs: 8 CPUs)");
  // The cores of a node with too few GPUs do not count.
  EXPECT_EQ(submit(request(2, 9)).error(),
            "no node has 2 GPUs and 9 CPUs (largest with 2 GPUs: 8 CPUs)");
  EXPECT_TRUE(list_pending_ids(paths_).empty());

  // One node fits each of these.
  EXPECT_TRUE(submit(request(4, 8)).has_value());
  EXPECT_TRUE(submit(request(1, 64)).has_value());
  EXPECT_TRUE(submit(request(0, 64)).has_value());
  // The single-value messages stay as they were.
  EXPECT_EQ(submit(request(5, 64)).error(), "no node has 5 GPUs (largest: 4)");
  EXPECT_EQ(submit(request(4, 65)).error(),
            "no node has 65 CPUs (largest: 64)");
}

TEST_F(Submit, SubmitAcceptsWithoutNodeFiles) {
  const auto id = submit(request(8, 64));
  ASSERT_TRUE(id.has_value()) << id.error();
  EXPECT_EQ(*id, 1);
}

}  // namespace
}  // namespace leslie
