gtest_dep = dependency('gtest_main', static: get_option('static'))

# Meson has no globs: every new test file is added here by hand.
leslie_tests = executable(
  'leslie_tests',
  files(
    'file_descriptor_test.cpp',
    'fsops_test.cpp',
    'hostlock_test.cpp',
    'job_process_test.cpp',
    'job_test.cpp',
    'launch_test.cpp',
    'lifecycle_test.cpp',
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

test('leslie_tests', leslie_tests, timeout: 120)
