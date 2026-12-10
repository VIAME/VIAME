/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include "run_command.h"

#include <cstddef>
#include <cstdlib>

#if defined( _WIN32 ) || defined( _WIN64 )
#include <windows.h>
#else
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>

extern char** environ;
#endif

namespace viame {

// ----------------------------------------------------------------------------
/// Run a command, sharing this process's streams, and return its exit code.
///
/// Sharing is the default on both platforms -- a spawned process inherits
/// the parent's standard streams unless told otherwise -- which is what lets
/// the script print straight through and stay interactive. kwiversys had to
/// ask for it explicitly because its own default was to capture.
int
run_command( std::vector< std::string > const& args )
{
  if( args.empty() )
  {
    return EXIT_FAILURE;
  }

#if defined( _WIN32 ) || defined( _WIN64 )
  // Windows takes one command line rather than a vector, and quoting is the
  // caller's problem: an argument containing a space has to arrive as one.
  std::string command_line;

  for( auto const& arg : args )
  {
    if( !command_line.empty() )
    {
      command_line.push_back( ' ' );
    }

    if( arg.find_first_of( " \t\"" ) == std::string::npos )
    {
      command_line += arg;
      continue;
    }

    // Only a backslash run that reaches the closing quote is an escape. The
    // parser on the other side collapses such a run and leaves every other
    // backslash alone, so escaping all of them turns `C:\Users\A B\x.py`
    // into a path with doubled separators -- and quoting only happens for
    // an argument with a space in it, which is exactly when a path is most
    // likely to be the argument.
    command_line.push_back( '"' );

    for( std::size_t i = 0; i < arg.size(); )
    {
      std::size_t slashes = 0;

      while( i < arg.size() && arg[ i ] == '\\' )
      {
        ++slashes;
        ++i;
      }

      if( i == arg.size() )
      {
        // They meet the quote this adds.
        command_line.append( slashes * 2, '\\' );
      }
      else if( arg[ i ] == '"' )
      {
        command_line.append( slashes * 2 + 1, '\\' );
        command_line.push_back( arg[ i++ ] );
      }
      else
      {
        command_line.append( slashes, '\\' );
        command_line.push_back( arg[ i++ ] );
      }
    }

    command_line.push_back( '"' );
  }

  STARTUPINFOA startup{};
  startup.cb = sizeof( startup );

  PROCESS_INFORMATION process{};

  if( !CreateProcessA(
        nullptr, command_line.data(), nullptr, nullptr, TRUE, 0, nullptr,
        nullptr, &startup, &process ) )
  {
    return EXIT_FAILURE;
  }

  WaitForSingleObject( process.hProcess, INFINITE );

  DWORD code = static_cast< DWORD >( EXIT_FAILURE );
  GetExitCodeProcess( process.hProcess, &code );

  CloseHandle( process.hProcess );
  CloseHandle( process.hThread );

  return static_cast< int >( code );
#else
  std::vector< char* > argv;
  argv.reserve( args.size() + 1 );

  for( auto const& arg : args )
  {
    // `posix_spawnp` takes `char* const*` and does not write through it.
    argv.push_back( const_cast< char* >( arg.c_str() ) );
  }

  argv.push_back( nullptr );

  pid_t child = 0;

  if( ::posix_spawnp(
        &child, argv[ 0 ], nullptr, nullptr, argv.data(), environ ) != 0 )
  {
    return EXIT_FAILURE;
  }

  int status = 0;

  while( ::waitpid( child, &status, 0 ) < 0 )
  {
    if( errno != EINTR )
    {
      return EXIT_FAILURE;
    }
  }

  // A script killed by a signal did not exit with a code; report failure
  // rather than inventing one.
  return WIFEXITED( status ) ? WEXITSTATUS( status ) : EXIT_FAILURE;
#endif
}

} // namespace viame
