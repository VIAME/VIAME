/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#ifndef VIAME_CORE_APPLET_ATTRIBUTES_H
#define VIAME_CORE_APPLET_ATTRIBUTES_H

namespace viame {

/// Set on applets that need no plugins loaded on their behalf, letting the
/// tool runner skip the global plugin load. That load pulls in the python
/// module loader, and with it every module named by SPROKIT_PYTHON_MODULES,
/// which costs many seconds.
constexpr char const* SKIP_PLUGIN_PRELOAD = "viame-skip-plugin-preload";

/// Set on applets that parse their own arguments, so that
/// "viame help <applet>" runs the applet with --help instead of printing an
/// empty option list.
constexpr char const* FORWARDS_HELP = "viame-forwards-help";

/// Set on applets whose purpose is to leave a process running after they
/// return, such as a background monitor or a database server. On Windows the
/// tool runner otherwise ends every process an applet started when it exits.
constexpr char const* OUTLIVES_RUNNER = "viame-outlives-runner";

} // namespace viame

#endif // VIAME_CORE_APPLET_ATTRIBUTES_H
