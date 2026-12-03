#include "resources.hpp"

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "testing.hpp"

namespace leslie {
namespace {

std::vector<int> indices(const std::vector<GpuInfo>& gpus) {
  std::vector<int> out;
  for (const GpuInfo& g : gpus) out.push_back(g.index);
  return out;
}

const std::vector<GpuInfo> two_gpus = {{0, "GPU-aaa"}, {1, "GPU-bbb"}};

std::vector<int> filter(const std::string& value) {
  return indices(filter_gpus(two_gpus, value));
}

TEST(Resources, ParseNvidiaSmiReadsIndexAndUuid) {
  const auto gpus = parse_nvidia_smi("0, GPU-aaa\n1, GPU-bbb\n");
  ASSERT_EQ(gpus.size(), 2u);
  EXPECT_EQ(gpus[0].index, 0);
  EXPECT_EQ(gpus[0].uuid, "GPU-aaa");
  EXPECT_EQ(gpus[1].index, 1);
  EXPECT_EQ(gpus[1].uuid, "GPU-bbb");

  EXPECT_TRUE(parse_nvidia_smi("").empty());

  const auto skipped = parse_nvidia_smi("0, GPU-aaa\nnonsense\n1, GPU-bbb\n");
  EXPECT_EQ(indices(skipped), (std::vector<int>{0, 1}));
}

TEST(Resources, ParseNvidiaSmiSkipsEachKindOfMalformedLine) {
  for (const char* line :
       {"", "garbage", "x, GPU-a", "-1, GPU-a", "+1, GPU-a", "1x, GPU-a",
        "99999999999, GPU-a", ", GPU-a", "2,", "2, ", "3, GPU a",
        "4, GPU-a, extra", "5 6, GPU-a"}) {
    EXPECT_TRUE(parse_nvidia_smi(std::string(line) + "\n").empty()) << line;
  }
}

TEST(Resources, ParseNvidiaSmiTrimsAndKeepsInputOrder) {
  const auto gpus = parse_nvidia_smi("  2 ,\tGPU-b \r\n0,GPU-a\r\n1, GPU-c");
  ASSERT_EQ(gpus.size(), 3u);
  EXPECT_EQ(gpus[0].index, 2);
  EXPECT_EQ(gpus[0].uuid, "GPU-b");
  EXPECT_EQ(gpus[1].index, 0);
  EXPECT_EQ(gpus[1].uuid, "GPU-a");
  EXPECT_EQ(gpus[2].index, 1);
  EXPECT_EQ(gpus[2].uuid, "GPU-c");
}

TEST(Resources, FilterGpusAcceptsIndicesAndUuids) {
  EXPECT_EQ(filter("1"), (std::vector<int>{1}));
  EXPECT_EQ(filter("GPU-aaa"), (std::vector<int>{0}));
  EXPECT_EQ(filter("1,GPU-aaa"), (std::vector<int>{0, 1}));
  EXPECT_EQ(indices(filter_gpus(two_gpus, std::nullopt)),
            (std::vector<int>{0, 1}));
}

TEST(Resources, FilterGpusIgnoresUnknownTokens) {
  EXPECT_EQ(filter("7"), std::vector<int>{});
  EXPECT_EQ(filter("7,GPU-zzz,1"), (std::vector<int>{1}));
  EXPECT_EQ(filter("gpu-aaa"), std::vector<int>{});  // UUIDs match exactly.
}

TEST(Resources, FilterGpusTrimsTokens) {
  EXPECT_EQ(filter(" 1 , GPU-aaa "), (std::vector<int>{0, 1}));
}

TEST(Resources, FilterGpusKeepsOrderOfAllWithoutDuplicates) {
  EXPECT_EQ(filter("GPU-bbb,0,0,GPU-bbb,1"), (std::vector<int>{0, 1}));
}

TEST(Resources, FilterGpusEmptyStringSelectsNothing) {
  EXPECT_EQ(filter(""), std::vector<int>{});
  EXPECT_EQ(filter(" , "), std::vector<int>{});
}

TEST(Resources, DiscoverCoresIsNotEmpty) {
  const std::vector<int> cores = discover_cores();
  ASSERT_FALSE(cores.empty());
  EXPECT_TRUE(std::ranges::is_sorted(cores));
  EXPECT_GE(cores.front(), 0);
}

// Puts a fake nvidia-smi, a shell script with `body`, first on PATH.
class FakeNvidiaSmi {
public:
  explicit FakeNvidiaSmi(const std::string& body) {
    const fs::path script = dir_.path() / "nvidia-smi";
    std::ofstream(script) << "#!/bin/sh\n" << body << "\n";
    chmod(script.c_str(), 0755);
    // The old PATH stays: the fake script needs `sh` and `sleep`.
    const std::string path = dir_.path().string() + ":" + std::getenv("PATH");
    setenv("PATH", path.c_str(), 1);
  }

private:
  TempDir dir_;
  ScopedEnv path_{"PATH"};
};

TEST(Resources, DiscoverGpusReadsNvidiaSmiOutput) {
  FakeNvidiaSmi smi("echo '0, GPU-aaa'; echo '1, GPU-bbb'");
  EXPECT_EQ(indices(discover_gpus()), (std::vector<int>{0, 1}));
}

TEST(Resources, DiscoverGpusIsEmptyAndWarnsWhenNvidiaSmiFails) {
  FakeNvidiaSmi smi("echo '0, GPU-aaa'; exit 9");
  testing::internal::CaptureStderr();
  EXPECT_TRUE(discover_gpus().empty());
  EXPECT_EQ(testing::internal::GetCapturedStderr(),
            "leslie: nvidia-smi failed with status 9; no GPUs are used\n");
}

TEST(Resources, DiscoverGpusGivesUpOnAHungNvidiaSmiAndWarns) {
  FakeNvidiaSmi smi("exec sleep 5");
  testing::internal::CaptureStderr();
  const auto start = std::chrono::steady_clock::now();
  const std::vector<GpuInfo> gpus = discover_gpus(1);
  const auto took = std::chrono::steady_clock::now() - start;
  const std::string err = testing::internal::GetCapturedStderr();
  EXPECT_TRUE(gpus.empty());
  EXPECT_LT(took, std::chrono::seconds(4));
  EXPECT_EQ(err,
            "leslie: nvidia-smi did not answer within 1 s; no GPUs are "
            "used\n");
}

TEST(Resources, DiscoverGpusWithoutNvidiaSmiIsEmpty) {
  TempDir empty_bin;
  ScopedEnv path("PATH");
  setenv("PATH", empty_bin.path().c_str(), 1);
  testing::internal::CaptureStderr();
  EXPECT_TRUE(discover_gpus().empty());
  // A CPU-only node is normal: no warning.
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
}

using Gpus = std::vector<std::string>;
using Cores = std::vector<int>;

TEST(Placement, ExactFit) {
  const auto out = place({{"g0", "g1"}, {0, 1, 2, 3}}, {{1, 2, 4}});
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 1);
  EXPECT_EQ(out[0].gpus, (Gpus{"g0", "g1"}));
  EXPECT_EQ(out[0].cores, (Cores{0, 1, 2, 3}));
}

TEST(Placement, SkipsAheadOfBigJob) {
  const auto out = place({{"g0"}, {0, 1}}, {{1, 2, 1}, {2, 1, 1}});
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 2);
  EXPECT_EQ(out[0].gpus, (Gpus{"g0"}));
}

TEST(Placement, NothingFits) {
  EXPECT_TRUE(place({{"g0"}, {0, 1}}, {{1, 2, 1}, {2, 1, 3}}).empty());
  EXPECT_TRUE(place({}, {{1, 0, 1}}).empty());
  EXPECT_TRUE(place({{"g0"}, {0}}, {}).empty());
}

TEST(Placement, JobsGetDisjointResources) {
  const auto out =
      place({{"g0", "g1"}, {0, 1, 2, 3}}, {{1, 1, 1}, {2, 1, 1}, {3, 1, 1}});
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].id, 1);
  EXPECT_EQ(out[1].id, 2);
  EXPECT_EQ(out[0].gpus, (Gpus{"g0"}));
  EXPECT_EQ(out[1].gpus, (Gpus{"g1"}));
  EXPECT_EQ(out[0].cores, (Cores{0}));
  EXPECT_EQ(out[1].cores, (Cores{1}));
}

TEST(Placement, CpuOnlyJobTakesNoGpu) {
  const auto out = place({{"g0"}, {0, 1}}, {{1, 0, 1}, {2, 1, 1}});
  ASSERT_EQ(out.size(), 2u);
  EXPECT_TRUE(out[0].gpus.empty());
  EXPECT_EQ(out[0].cores, (Cores{0}));
  EXPECT_EQ(out[1].gpus, (Gpus{"g0"}));
  EXPECT_EQ(out[1].cores, (Cores{1}));
}

// Lowest cores are taken whatever order `free.cores` arrives in.
TEST(Placement, TakesLowestCoresAscending) {
  const auto out = place({{}, {7, 2, 5, 0}}, {{1, 0, 2}, {2, 0, 1}});
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].cores, (Cores{0, 2}));
  EXPECT_EQ(out[1].cores, (Cores{5}));
}

// A request like this can come from a damaged job file.
TEST(Placement, InvalidRequestsAreNeverPlaced) {
  EXPECT_TRUE(
      place({{"g0"}, {0, 1}}, {{1, -1, 1}, {2, 0, 0}, {3, 0, -2}}).empty());
  const auto out = place({{"g0"}, {0}}, {{1, -1, 1}, {2, 1, 0}, {3, 1, 1}});
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 3);
}

}  // namespace
}  // namespace leslie
