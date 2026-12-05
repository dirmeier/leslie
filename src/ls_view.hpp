#pragma once

#include <cstdint>
#include <string>

#include "queue.hpp"

namespace leslie {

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
// `all` keeps every job of `done/`. Otherwise only the last jobs that ended
// are kept (see `finished_shown` in `ls_view.cpp`). The jobs of `pending/` and
// `running/` are always kept. `now` is the time of this host in seconds, for
// the ages.
//
// Returns the text, with every line ending in `\n`.
std::string render_ls(const Paths& paths, bool all, int64_t now);

// Writes an age in the largest unit that fits, rounded down: `45s`, `12m`, `2h`
// or `3d`.
// `seconds` is the age. A negative age (the clocks of two hosts differ) counts
// as 0.
//
// Returns the text.
std::string format_age(int64_t seconds);

}  // namespace leslie
