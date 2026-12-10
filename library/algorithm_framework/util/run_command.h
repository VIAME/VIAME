/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/// \file
/// \brief Run a child process and wait for it.

#ifndef VIAME_ALGORITHM_FRAMEWORK_UTIL_RUN_COMMAND_H
#define VIAME_ALGORITHM_FRAMEWORK_UTIL_RUN_COMMAND_H

#include <viame/algorithm_framework/util/viame_util_export.h>

#include <string>
#include <vector>

namespace viame {

/// Run \p args (program first, searched on PATH), sharing this process's
/// standard streams, and return its exit code; EXIT_FAILURE if it could not
/// be started or did not exit normally.
VIAME_UTIL_EXPORT int run_command( std::vector< std::string > const& args );

} // namespace viame

#endif // VIAME_ALGORITHM_FRAMEWORK_UTIL_RUN_COMMAND_H
