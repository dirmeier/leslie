gtest_dep = dependency('gtest_main', static: get_option('static'))

# Meson has no globs: every new test file is added here by hand.
leslie_tests = executable(
  'leslie_tests',
  files(
    'cli_test.cpp',
    'commands_test.cpp',
    'file_descriptor_test.cpp',
    'fsops_test.cpp',
    'hostlock_test.cpp',
    'job_test.cpp',
    'job_process_test.cpp',
    'launch_test.cpp',
    'lifecycle_test.cpp',
    'ls_view_test.cpp',
    'node_test.cpp',
    'process_test.cpp',
    'queue_test.cpp',
    'resources_test.cpp',
    'submit_test.cpp',
    'util_test.cpp',
    'worker_test.cpp',
  ),
  dependencies: [leslie_dep, gtest_dep],
)

# Some tests start the real binary (`LESLIE_BIN`): the test binary cannot stand
# in for it, because it would run the whole suite.
test(
  'leslie_tests',
  leslie_tests,
  timeout: 120,
  env: {'LESLIE_BIN': leslie_exe.full_path()},
  depends: leslie_exe,
)
test(
  'e2e',
  find_program('sh'),
  args: [files('e2e.sh'), leslie_exe],
  timeout: 120,
)
