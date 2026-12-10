/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include "python_script_applet.h"

#include <viame/algorithm_framework/util/file_system.h>

#include <viame/algorithm_framework/logger/logger.h>
#include <viame/algorithm_framework/util/get_paths.h>
#include <viame/algorithm_framework/util/run_command.h>

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace kv = viame;

namespace viame {

namespace {

// ----------------------------------------------------------------------------
std::string
join_path( const std::string& dir, const std::string& file )
{
  return dir + "/" + file;
}

// ----------------------------------------------------------------------------
/// Locate an installed tool script, returning an empty string if absent.
std::string
find_script( const std::string& name )
{
  std::vector< std::string > dirs;

  if( const char* install = std::getenv( "VIAME_INSTALL" ) )
  {
    dirs.push_back( join_path( install, "configs" ) );
  }

  dirs.push_back( join_path( kv::get_executable_path(), "../configs" ) );

  for( const auto& dir : dirs )
  {
    const std::string path = join_path( dir, name );

    if( viame::file_is_regular( path ) )
    {
      return path;
    }
  }

  return {};
}

} // namespace

// ----------------------------------------------------------------------------
std::string
find_tool_script( const std::string& name )
{
  return find_script( name );
}

// ----------------------------------------------------------------------------
int
run_tool_script( const std::string& script,
                 const std::vector< std::string >& args )
{
  std::vector< std::string > command;

#ifdef _WIN32
  command.push_back( "python.exe" );
#else
  command.push_back( "python" );
#endif

  command.push_back( script );
  command.insert( command.end(), args.begin(), args.end() );

  return run_command( command );
}

// ----------------------------------------------------------------------------
int
python_script_applet
::run()
{
  kv::logger_handle_t logger = kv::get_logger( "viame.python_script_applet" );

  const std::string script = find_script( script_name() );

  if( script.empty() )
  {
    LOG_ERROR( logger, "Unable to locate " << script_name() << ". Set "
      "VIAME_INSTALL, or run from an installed VIAME tree." );
    return EXIT_FAILURE;
  }

  // Element zero is this program's name, the rest belong to the script
  const auto& forwarded = applet_args();

  return run_tool_script( script,
    std::vector< std::string >( forwarded.begin() + 1, forwarded.end() ) );
}

} // namespace viame
