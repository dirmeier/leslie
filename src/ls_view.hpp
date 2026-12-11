#pragma once

#include <cstdint>
#include <string>

#include "queue.hpp"

namespace leslie {

// Which jobs `leslie ls` shows. The jobs of `pending/` and `running/` are in
// every scope.
enum class LsScope {
  recent,  // Also the jobs of `done/` that ended last.
  all,     // Also every job of `done/`.
  active   // Only the jobs that wait, run or are lost, in `done/` too.
};

// Builds everything that `leslie ls` prints.
//
// It reads the nodes once, lists the jobs of `pending/`, `running/` and
// `done/`, and writes the table of their ids, states and commands. One line
// follows for each node with lost jobs, and one more for the lost jobs of
// `done/`, which have no host. The columns are ID, STATE, GPUS, CPUS, NODE, AGE
// and COMMAND. Control characters in the host and the command show as spaces,
// so a job always takes one line.
//
// `paths` is the queue.
// `scope` says which jobs of `done/` are kept. With `recent`, only the last
// jobs that ended (see `finished_shown` in `ls_view.cpp`). With `all`, every
// one. With `active`, only the lost ones, found among all of them. `now` is the
// time of this host in seconds, for the ages.
//
// Returns the text, with every line ending in `\n`.
std::string render_ls(const Paths& paths, LsScope scope, int64_t now);

// Writes an age in the largest unit that fits, rounded down: `45s`, `12m`, `2h`
// or `3d`.
// `seconds` is the age. A negative age (the clocks of two hosts differ) counts
// as 0.
//
// Returns the text.
std::string format_age(int64_t seconds);

}  // namespace leslie
