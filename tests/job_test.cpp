#include "job.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

namespace leslie {
namespace {

Job make_job() {
  Job j;
  j.id = 7;
  j.cwd = "/home/me/proj dir";
  j.gpus = 2;
  j.cpus = 4;
  j.submitted_at = 1700000000;
  j.args = {"sh", "-c", "echo 'a b'\n\"x\"=\\"};
  j.env = {"A=1", "B=x y\nz", "C="};
  return j;
}

TEST(Job, RoundTripKeepsEverything) {
  Job j = make_job();
  Record r;
  r.gpus = {"GPU-aaaa", "GPU-bbbb"};
  r.cores = {0, 1, 5};
  r.pgid = 4242;
  r.started_at = 1700000100;
  r.leader_start = 12345;
  r.boot_id = "boot-1234";
  j.record = r;
  j.result = Result{Result::Kind::exited, 3, 1700000200};

  std::optional<Job> p = parse_job(serialize_job(j));

  ASSERT_TRUE(p.has_value());
  EXPECT_EQ(p->id, j.id);
  EXPECT_EQ(p->cwd, j.cwd);
  EXPECT_EQ(p->gpus, j.gpus);
  EXPECT_EQ(p->cpus, j.cpus);
  EXPECT_EQ(p->submitted_at, j.submitted_at);
  EXPECT_EQ(p->args, j.args);
  EXPECT_EQ(p->env, j.env);
  ASSERT_TRUE(p->record.has_value());
  EXPECT_EQ(p->record->gpus, r.gpus);
  EXPECT_EQ(p->record->cores, r.cores);
  EXPECT_EQ(p->record->pgid, r.pgid);
  EXPECT_EQ(p->record->started_at, r.started_at);
  EXPECT_EQ(p->record->leader_start, 12345);
  EXPECT_EQ(p->record->boot_id, r.boot_id);
  ASSERT_TRUE(p->result.has_value());
  EXPECT_EQ(p->result->kind, Result::Kind::exited);
  EXPECT_EQ(p->result->exit_code, 3);
  EXPECT_EQ(p->result->finished_at, 1700000200);
}

TEST(Job, AfterRoundTripsAndIsEmptyInAnOldFile) {
  Job j = make_job();
  EXPECT_TRUE(parse_job(serialize_job(j))->after.empty());
  j.after = {3, 5};
  const std::string text = serialize_job(j);
  EXPECT_NE(text.find("after 3\nafter 5\n"), std::string::npos);
  EXPECT_EQ(parse_job(text)->after, (std::vector<int64_t>{3, 5}));
}

TEST(Job, RejectsABadAfter) {
  EXPECT_FALSE(parse_job("id 1\narg x\nafter 0\n"));
  EXPECT_FALSE(parse_job("id 1\narg x\nafter x\n"));
}

// Pins the exact bytes of a job file: the order of the keys, the escapes, and
// the form of the result line.
TEST(Job, SerializeUsesTheDocumentedFormat) {
  Job job;
  job.id = 7;
  job.cwd = "/home/me/proj dir";
  job.gpus = 2;
  job.cpus = 4;
  job.submitted_at = 1700000000;
  job.args = {"sh", "a\\b\nc"};
  job.env = {"A=1"};
  job.record = Record{.gpus = {"GPU-aaaa", "GPU-bbbb"},
                      .cores = {0, 1},
                      .pgid = 4242,
                      .started_at = 1700000100,
                      .leader_start = 12345,
                      .boot_id = "boot-1234"};
  job.result = Result{Result::Kind::exited, 3, 1700000200};

  EXPECT_EQ(serialize_job(job),
            "id 7\n"
            "cwd /home/me/proj dir\n"
            "gpus 2\n"
            "cpus 4\n"
            "submitted 1700000000\n"
            "arg sh\n"
            "arg a\\\\b\\nc\n"  // The backslash and the newline are escaped.
            "env A=1\n"
            "rec_gpu GPU-aaaa\n"
            "rec_gpu GPU-bbbb\n"
            "rec_core 0\n"
            "rec_core 1\n"
            "rec_pgid 4242\n"
            "rec_started 1700000100\n"
            "rec_leader 12345\n"
            "rec_boot boot-1234\n"
            "result exited 3 1700000200\n");
}

TEST(Job, NoRecordMeansNullopt) {
  Job j = make_job();

  std::optional<Job> p = parse_job(serialize_job(j));

  ASSERT_TRUE(p.has_value());
  EXPECT_FALSE(p->record.has_value());
  EXPECT_FALSE(p->result.has_value());
}

TEST(Job, CancelledAndLostRoundTrip) {
  Job j = make_job();
  j.result = Result{Result::Kind::cancelled, 0, 11};
  std::optional<Job> c = parse_job(serialize_job(j));
  j.result = Result{Result::Kind::lost, 0, 22};
  std::optional<Job> l = parse_job(serialize_job(j));

  ASSERT_TRUE(c.has_value() && c->result.has_value());
  EXPECT_EQ(c->result->kind, Result::Kind::cancelled);
  EXPECT_EQ(c->result->finished_at, 11);
  ASSERT_TRUE(l.has_value() && l->result.has_value());
  EXPECT_EQ(l->result->kind, Result::Kind::lost);
  EXPECT_EQ(l->result->finished_at, 22);
}

TEST(Job, MalformedReturnsNullopt) {
  EXPECT_FALSE(parse_job("gpus abc\n").has_value());
  EXPECT_FALSE(parse_job("").has_value());
}

TEST(Job, RejectsMissingIdAndEmptyArgs) {
  EXPECT_FALSE(parse_job("arg x\n").has_value());
  EXPECT_FALSE(parse_job("id 1\n").has_value());
  EXPECT_TRUE(parse_job("id 1\narg x\n").has_value());
}

TEST(Job, RejectsBadEscapeAndIncompleteRecord) {
  EXPECT_FALSE(parse_job("id 1\narg a\\qb\n").has_value());
  EXPECT_FALSE(parse_job("id 1\narg a\\\n").has_value());
  EXPECT_FALSE(parse_job("id 1\narg x\nrec_boot b\n").has_value());
  EXPECT_FALSE(parse_job("id 1\narg x\nrec_pgid 5\n").has_value());
  EXPECT_FALSE(parse_job("id 1\narg x\nresult exited 3\n").has_value());
}

// The writer never makes a file that has the lists of a record but not its
// other keys, so the reader refuses it: a line of the record starts a record.
TEST(Job, RejectsARepeatedId) {
  EXPECT_FALSE(parse_job("id 1\nid 2\narg x\n").has_value());
}

TEST(Job, RejectsARecordThatHasOnlyAList) {
  EXPECT_FALSE(parse_job("id 1\narg x\nrec_gpu GPU-aaaa\n").has_value());
  EXPECT_FALSE(parse_job("id 1\narg x\nrec_core 0\n").has_value());
}

TEST(Job, RejectsARecordKeyThatRepeats) {
  Job j = make_job();
  j.record = Record{.gpus = {"GPU-aaaa"},
                    .cores = {0},
                    .pgid = 4242,
                    .started_at = 1700000100,
                    .leader_start = 12345,
                    .boot_id = "boot-1234"};
  const std::string text = serialize_job(j);
  ASSERT_TRUE(parse_job(text).has_value());

  EXPECT_FALSE(parse_job(text + "rec_boot boot-5678\n").has_value());
}

TEST(Job, RejectsARepeatedRecordKeyInPlaceOfAMissingOne) {
  Job j = make_job();
  Record r;
  r.gpus = {"GPU-aaaa"};
  r.cores = {0};
  r.pgid = 4242;
  r.started_at = 1700000100;
  r.leader_start = 12345;
  r.boot_id = "boot-1234";
  j.record = r;
  std::string text = serialize_job(j);
  const size_t leader = text.find("rec_leader ");
  ASSERT_NE(leader, std::string::npos);
  text.replace(leader, text.find('\n', leader) - leader, "rec_pgid 4242");

  EXPECT_FALSE(parse_job(text).has_value());
}

TEST(Job, RejectsUnsafeRecordPgid) {
  const std::string rest = "rec_started 1\nrec_leader 2\nrec_boot b\n";
  for (const char* pgid : {"0", "1", "-3"}) {
    EXPECT_FALSE(
        parse_job("id 1\narg x\nrec_pgid " + std::string(pgid) + "\n" + rest)
            .has_value())
        << "rec_pgid " << pgid;
  }
  EXPECT_TRUE(parse_job("id 1\narg x\nrec_pgid 2\n" + rest).has_value());
}

}  // namespace
}  // namespace leslie
