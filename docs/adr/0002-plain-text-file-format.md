# 0002. Plain text file format

Status: accepted (2026-12-05)

## Context

A job file holds the command as separate arguments and the full environment of
the submitting shell. Both must survive byte for byte, and nothing may
re-parse them through a shell. People also read and repair these files by hand
on clusters where they cannot install tools.

## Decision

Job files and node files are plain text: one `<key> <value>` line for each
field, with only `\` and newline escaped. There is no JSON and no other
library. The format must stay readable with `cat` and stable across versions.
The keys are annotations on the members of `Job`, `Record` and `NodeInfo`, so
the list of keys exists once.

## Consequences

- You can read a job file with `cat` and fix it with an editor.
- No parser dependency (see 0003).
- A new field is one annotated member. The generic writer and reader in
  `src/util.hpp` do the rest.
- The reader is strict. It refuses an unknown key, a repeated single key, a bad
  number and a record with a missing key. An older binary therefore refuses a
  file with a new key, so every node must run the same version. One binary on
  the shared filesystem does that.
- A key that new code adds, but that old files lack, is optional. Then a new
  binary still reads the old files. `pid_start` of the node file is an
  example.
- The text of a job file is pinned by a golden test
  (`Job.SerializeUsesTheDocumentedFormat`). A change of that text is a format
  change, and it must be on purpose.

Do not suggest again unless: a field needs nested data that flat `key value`
lines cannot hold, or the user accepts a third-party parser (see 0003).
