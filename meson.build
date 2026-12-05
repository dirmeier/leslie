project(
  'leslie',
  'cpp',
  version: '0.1.0',
  meson_version: '>=1.3',
  default_options: ['cpp_std=c++26', 'warning_level=3', 'werror=true'],
)

# The one place that holds the version: `leslie --version` prints it.
add_project_arguments(
  '-DLESLIE_VERSION="@0@"'.format(meson.project_version()),
  language: 'cpp',
)

if get_option('static')
  add_project_link_arguments('-static', language: 'cpp')
endif

# Meson has no globs: every new source file is added here by hand.
leslie_lib = static_library(
  'leslie_lib',
  files(
    'src/cli.cpp',
    'src/commands.cpp',
    'src/fsops.cpp',
    'src/hostlock.cpp',
    'src/job.cpp',
    'src/job_process.cpp',
    'src/launch.cpp',
    'src/lifecycle.cpp',
    'src/ls_view.cpp',
    'src/node.cpp',
    'src/process.cpp',
    'src/queue.cpp',
    'src/resources.cpp',
    'src/worker.cpp',
  ),
)

leslie_dep = declare_dependency(
  link_with: leslie_lib,
  include_directories: include_directories('src'),
)

leslie_exe = executable(
  'leslie',
  files('src/main.cpp'),
  dependencies: leslie_dep,
)

subdir('tests')
