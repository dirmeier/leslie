#include "job.hpp"

#include <array>
#include <format>
#include <string>
#include <system_error>
#include <utility>

#include "util.hpp"

namespace leslie {
namespace {

// Cuts the text up to the next space off `s`.
// `s` is the text. It loses the token and the space after it.
//
// Returns the token. It is all of `s` if `s` has no space.
std::string_view next_token(std::string_view& s) {
  size_t sp = s.find(' ');
  std::string_view token = s.substr(0, sp);
  s = sp == std::string_view::npos ? std::string_view() : s.substr(sp + 1);
  return token;
}

// Reads the value of the `result` line: `exited <code> <finished_at>`,
// `cancelled <finished_at>` or `lost <finished_at>`.
// Returns the result, or nothing for any other form.
std::optional<Result> parse_result(std::string_view v) {
  Result r;
  std::string_view kind = next_token(v);
  if (kind == "exited") {
    r.kind = Result::Kind::exited;
    if (!parse_whole(next_token(v), r.exit_code)) return std::nullopt;
  } else if (kind == "cancelled") {
    r.kind = Result::Kind::cancelled;
  } else if (kind == "lost") {
    r.kind = Result::Kind::lost;
  } else {
    return std::nullopt;
  }
  if (!parse_whole(v, r.finished_at)) return std::nullopt;
  return r;
}

// What parse_job() has read so far.
struct JobParse {
  Job job;
  Record record{};
  bool has_id = false;
  bool has_boot = false;
  bool has_pgid = false;
  bool has_started = false;
  bool has_leader = false;
};

using Value = const std::string&;

// The keys of a job file, and what each one stores.
const auto job_fields = std::to_array<Field<JobParse>>({
    {"id",
     [](JobParse& p, Value v) {
       return !std::exchange(p.has_id, true) && parse_whole(v, p.job.id);
     }},
    {"cwd",
     [](JobParse& p, Value v) {
       p.job.cwd = v;
       return true;
     }},
    {"gpus", [](JobParse& p, Value v) { return parse_whole(v, p.job.gpus); }},
    {"cpus", [](JobParse& p, Value v) { return parse_whole(v, p.job.cpus); }},
    {"submitted",
     [](JobParse& p, Value v) { return parse_whole(v, p.job.submitted_at); }},
    {"arg",
     [](JobParse& p, Value v) {
       p.job.args.push_back(v);
       return true;
     }},
    {"env",
     [](JobParse& p, Value v) {
       p.job.env.push_back(v);
       return true;
     }},
    {"after",
     [](JobParse& p, Value v) {
       return parse_whole(v, p.job.after.emplace_back()) &&
              p.job.after.back() > 0;
     }},
    {"rec_gpu",
     [](JobParse& p, Value v) {
       p.record.gpus.push_back(v);
       return true;
     }},
    {"rec_core",
     [](JobParse& p, Value v) {
       return parse_whole(v, p.record.cores.emplace_back());
     }},
    {"rec_pgid",
     [](JobParse& p, Value v) {
       if (std::exchange(p.has_pgid, true)) return false;
       // pgid <= 1 would make kill(-pgid) signal our own group or everyone.
       return parse_whole(v, p.record.pgid) && p.record.pgid > 1;
     }},
    {"rec_started",
     [](JobParse& p, Value v) {
       return !std::exchange(p.has_started, true) &&
              parse_whole(v, p.record.started_at);
     }},
    {"rec_leader",
     [](JobParse& p, Value v) {
       return !std::exchange(p.has_leader, true) &&
              parse_whole(v, p.record.leader_start);
     }},
    {"rec_boot",
     [](JobParse& p, Value v) {
       if (std::exchange(p.has_boot, true)) return false;
       p.record.boot_id = v;
       return true;
     }},
    {"result",
     [](JobParse& p, Value v) {
       p.job.result = parse_result(v);
       return p.job.result.has_value();
     }},
});

}  // namespace

std::string serialize_job(const Job& job) {
  std::string out;
  put_line(out, "id", job.id);
  put_line(out, "cwd", job.cwd);
  put_line(out, "gpus", job.gpus);
  put_line(out, "cpus", job.cpus);
  put_line(out, "submitted", job.submitted_at);
  for (const std::string& a : job.args) put_line(out, "arg", a);
  for (const std::string& e : job.env) put_line(out, "env", e);
  for (const int64_t a : job.after) put_line(out, "after", a);
  if (job.record) {
    const Record& r = *job.record;
    for (const std::string& g : r.gpus) put_line(out, "rec_gpu", g);
    for (int c : r.cores) put_line(out, "rec_core", c);
    put_line(out, "rec_pgid", r.pgid);
    put_line(out, "rec_started", r.started_at);
    put_line(out, "rec_leader", r.leader_start);
    put_line(out, "rec_boot", r.boot_id);  // Last: its presence marks a record.
  }
  if (job.result) {
    const Result& r = *job.result;
    switch (r.kind) {
      case Result::Kind::exited:
        put_line(out, "result",
                 std::format("exited {} {}", r.exit_code, r.finished_at));
        break;
      case Result::Kind::cancelled:
        put_line(out, "result", std::format("cancelled {}", r.finished_at));
        break;
      case Result::Kind::lost:
        put_line(out, "result", std::format("lost {}", r.finished_at));
        break;
    }
  }
  return out;
}

std::optional<Job> parse_job(std::string_view text) {
  JobParse parse;
  if (!read_fields(text, parse, job_fields) || !parse.has_id ||
      parse.job.args.empty()) {
    return std::nullopt;
  }
  // A record exists iff rec_boot does, and then each scalar must be there once.
  // Record lines without rec_boot are refused: the writer never makes them.
  const bool any = parse.has_pgid || parse.has_started || parse.has_leader ||
                   !parse.record.gpus.empty() || !parse.record.cores.empty();
  const bool all = parse.has_pgid && parse.has_started && parse.has_leader;
  if (parse.has_boot ? !all : any) return std::nullopt;
  if (parse.has_boot) parse.job.record = std::move(parse.record);
  return std::move(parse.job);
}

}  // namespace leslie
