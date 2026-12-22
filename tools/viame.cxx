// This file is part of VIAME, and is distributed under the
// OSI-approved BSD 3-Clause License. See top-level LICENSE file or
// https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.

/**
 * \file viame.cxx
 *
 * \brief VIAME tool runner - main entry point for VIAME command line tools.
 *
 * This tool functions identically to the kwiver tool runner, allowing you
 * to run pipeline files and other applets via subcommands:
 *
 *   viame runner my_pipeline.pipe
 *   viame help
 *   viame explore-config my_config.conf
 *
 * As a convenience, if the first argument is a .pipe file, the run
 * applet is automatically invoked:
 *
 *   viame my_pipeline.pipe          # equivalent to: viame run my_pipeline.pipe
 *
 * The run applet itself decides between executing that one pipeline and
 * batch processing; see tools/run.cxx.
 *
 * Similarly, if the first argument is a .conf file, the train applet
 * is automatically invoked:
 *
 *   viame my_config.conf            # equivalent to: viame train -c my_config.conf
 *
 * It loads all VIAME and KWIVER plugins and dispatches to the appropriate
 * applet based on the subcommand name.
 */

#include <applet_attributes.h>

#include <vital/applets/kwiver_applet.h>
#include <vital/applets/applet_context.h>
#include <vital/config/config_block.h>

#include <vital/applets/applet_registrar.h>
#include <vital/exceptions/base.h>
#include <vital/plugin_management/plugin_factory.h>
#include <vital/plugin_management/plugin_filter_category.h>
#include <vital/plugin_management/plugin_filter_default.h>
#include <vital/plugin_management/plugin_manager_internal.h>
#include <vital/util/get_paths.h>
#include <vital/vital_types.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <cstdio>
#if defined( _WIN32 )
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#include <memory>
#include <utility>

using applet_factory = kwiver::vital::implementation_factory_by_name< kwiver::tools::kwiver_applet >;
using applet_context_t = std::shared_ptr< kwiver::tools::applet_context >;

// ============================================================================
/**
 * Check if a string ends with a given suffix.
 */
static bool ends_with( const std::string& str, const std::string& suffix )
{
  if ( suffix.size() > str.size() )
  {
    return false;
  }
  return str.compare( str.size() - suffix.size(), suffix.size(), suffix ) == 0;
}

// ============================================================================
/**
 * Check whether a search path entry already points at an applets directory.
 */
static bool applet_dir( const std::string& path )
{
  const size_t end = path.find_last_not_of( "/\\" );

  if( end == std::string::npos )
  {
    return false;
  }

  const size_t sep = path.find_last_of( "/\\", end );

  const std::string leaf = ( sep == std::string::npos )
    ? path.substr( 0, end + 1 )
    : path.substr( sep + 1, end - sep );

  return leaf == "applets";
}

// ============================================================================
/**
 * Build the list of directories holding applet plugins.
 *
 * The plugin search path may name either the directory containing the
 * per-category plugin directories or, as the VIAME setup scripts do, the
 * category directories themselves.
 */
static kwiver::vital::path_list_t
applet_search_paths( kwiver::vital::plugin_manager_internal& vpm )
{
  kwiver::vital::path_list_t dirs;

  for( auto const& path : vpm.search_path() )
  {
    dirs.push_back( applet_dir( path ) ? path : path + "/applets" );
  }

  return dirs;
}

// ============================================================================
/**
 * This class processes the incoming list of command line options.
 * They are separated into options for the tool runner and options
 * for the applet.
 *
 * Special case: if the first non-flag argument looks like a pipeline file
 * (ends with .pipe), automatically use the "run" applet and treat
 * the argument as the pipeline file path.
 *
 * Special case: if the first non-flag argument looks like a config file
 * (ends with .conf), automatically use the "train" applet with the
 * -c/--config option.
 */
class command_line_parser
{
public:
  command_line_parser( int p_argc, char *** p_argv )
  {
    int state(0);

    // Parse the command line
    // Command line format:
    // arg0 [runner-flags] <applet> [applet-args]
    // OR
    // arg0 [runner-flags] <pipeline.pipe> [applet-args]  (implicit runner)

    // The first applet args is the program name.
    m_applet_args.push_back( "viame" );

    // Separate args into groups
    for (int i = 1; i < p_argc; ++i )
    {
      if (state == 0)
      {
        // look for an option flag
        if ( (*p_argv)[i][0] == '-' )
        {
          m_runner_args.push_back( (*p_argv)[i] );
        }
        else
        {
          // found applet name (or pipeline file)
          std::string arg = std::string( (*p_argv)[i] );

          // Check if this looks like a pipeline file
          if ( ends_with( arg, ".pipe" ) )
          {
            // Implicit run mode: treat as "run <pipeline.pipe>"
            m_applet_name = "run";
            m_applet_args.push_back( arg );
          }
          // Check if this looks like a config file
          else if ( ends_with( arg, ".conf" ) )
          {
            // Implicit train mode: treat as "train -c <config.conf>"
            m_applet_name = "train";
            m_applet_args.push_back( "-c" );
            m_applet_args.push_back( arg );
          }
          else
          {
            // Normal applet name
            m_applet_name = arg;
          }
          state = 1; // advance state
        }
      }
      else if (state == 1)
      {
        // Collecting applet parameters
        m_applet_args.push_back( (*p_argv)[i] );
      }
    } // end for
  }

  // --------------------------------------------------------------------------
  /// Send "runner" to the run applet when its pipe file is split into stages.
  ///
  /// The pipeline runner executes one pipeline, so a file of "pipeline stage
  /// N:" sections needs the run applet. DIVE and the batch driver both call
  /// "viame runner -p <file>", and this keeps such files working from them.
  void route_staged_pipeline()
  {
    if( m_applet_name != "runner" )
    {
      return;
    }

    const std::string long_flag = "--pipe-file";
    std::vector< std::string > args;
    std::string pipe_file;

    for( size_t i = 0; i < m_applet_args.size(); ++i )
    {
      const std::string& arg = m_applet_args[i];

      if( ( arg == "-p" || arg == long_flag ) && i + 1 < m_applet_args.size() )
      {
        pipe_file = m_applet_args[++i];
        args.push_back( pipe_file );
      }
      else if( arg.compare( 0, long_flag.size() + 1, long_flag + "=" ) == 0 )
      {
        pipe_file = arg.substr( long_flag.size() + 1 );
        args.push_back( pipe_file );
      }
      else
      {
        if( i > 0 && pipe_file.empty() && ends_with( arg, ".pipe" ) &&
            m_applet_args[i - 1] != "-s" && m_applet_args[i - 1] != "-c" &&
            m_applet_args[i - 1] != "-I" )
        {
          pipe_file = arg;
        }
        args.push_back( arg );
      }
    }

    std::ifstream stream( pipe_file );
    std::string line;

    while( !pipe_file.empty() && std::getline( stream, line ) )
    {
      const size_t start = line.find_first_not_of( " \t" );

      if( start != std::string::npos &&
          line.compare( start, 15, "pipeline stage " ) == 0 )
      {
        m_applet_name = "run";
        m_applet_args = args;
        return;
      }
    }
  }

  // ----------------------
  // tool runner arguments.
  std::string m_output_file; // empty if no file specified

  std::vector<std::string> m_runner_args;
  std::vector<std::string> m_applet_args;
  std::string m_applet_name;
};

// ----------------------------------------------------------------------------
/**
 * Generate list of all applets that have been discovered.
 */
void tool_runner_usage( [[maybe_unused]] applet_context_t ctxt,
                        kwiver::vital::plugin_manager& vpm )
{
  // display help message
  std::cout << "VIAME - Video and Image Analytics for Marine Environments" << std::endl
            << std::endl
            << "Usage: viame <applet> [args]" << std::endl
            << std::endl
            << "<applet> can be one of the following:" << std::endl
            << "  help - prints this message" << std::endl
            << std::endl
            << "Available applets are listed below:" << std::endl
            << std::endl;

  // Get list of factories for implementations of the applet
  const auto fact_list = vpm.get_factories< kwiver::tools::kwiver_applet >();

  // Loop over all factories in the list and display name and description
  using help_pair = std::pair< std::string, std::string >;
  std::vector< help_pair > help_text;
  size_t tab_stop(0);

  for( auto fact : fact_list )
  {
    std::string buf = "-- Not Set --";
    fact->get_attribute( kwiver::vital::plugin_factory::PLUGIN_NAME, buf );

    std::string descr = "-- Not Set --";
    fact->get_attribute( kwiver::vital::plugin_factory::PLUGIN_DESCRIPTION, descr );

    // All we want is the first line of the description.
    size_t pos = descr.find_first_of('\n');
    if ( pos != 0 )
    {
      // Take all but the ending newline
      descr = descr.substr( 0, pos );
    }

    help_text.push_back( help_pair({ buf, descr }) );
    tab_stop = std::max( tab_stop, buf.size() );
  } // end for

  // add some space after the longest applet name
  tab_stop += 2;

  // sort the applet names
  sort( help_text.begin(), help_text.end() );

  for ( auto const& elem : help_text )
  {
    const size_t filler = tab_stop - elem.first.size();
    std::cout << "  " << elem.first << std::string( filler, ' ') << elem.second << std::endl;
  }

  std::cout << std::endl
            << "Common examples:" << std::endl
            << "  viame my_pipeline.pipe              # Run a pipeline file (shorthand)" << std::endl
            << "  viame runner my_pipeline.pipe       # Run a pipeline file (explicit)" << std::endl
            << "  viame my_config.conf                # Train with a config file (shorthand)" << std::endl
            << "  viame train -c my_config.conf       # Train with a config file (explicit)" << std::endl
            << "  viame run my_pipeline.pipe          # Run one pipeline (same as runner)" << std::endl
            << "  viame run detector.pipe video.mp4   # Process one video, image or list" << std::endl
            << "  viame run detector.pipe videos/     # Process a folder in batch" << std::endl
            << "  viame train data/ detector.conf     # Train a model on a data folder" << std::endl
            << "  viame score detections.csv groundtruth.csv" << std::endl
            << "  viame csv detections.csv --print-types" << std::endl
            << "  viame json tracks.json --print-types" << std::endl
            << "  viame help runner                   # Get help on the runner applet" << std::endl
            << "  viame explore-config my.conf        # Explore configuration file" << std::endl
            << std::endl
            << "Note: If the first argument ends with .pipe, the run applet is" << std::endl
            << "automatically invoked. So 'viame x.pipe' is equivalent to 'viame run x.pipe'." << std::endl
            << "Similarly, if the first argument ends with .conf, the train applet is" << std::endl
            << "automatically invoked. So 'viame x.conf' is equivalent to 'viame train -c x.conf'." << std::endl
            << std::endl;
}

// ----------------------------------------------------------------------------
/**
 * This function handles the "help" operation. If there is an arg
 * after the help, then that arg is taken to be the applet name and
 * help is displayed for it.
 *
 * If the only arg is "help", then call the function to generate short
 * help for all known applets.
 */
int help_applet( const command_line_parser& options,
                 applet_context_t tool_context,
                 kwiver::vital::plugin_manager& vpm )
{
  if ( options.m_applet_args.size() < 2 )
  {
    tool_runner_usage( tool_context, vpm );
    return EXIT_SUCCESS;
  }

  // Create applet based on the name provided
  applet_factory app_fact;
  auto fact = app_fact.find_factory( options.m_applet_args[1] );

  kwiver::tools::kwiver_applet_sptr applet( app_fact.create( options.m_applet_args[1], kwiver::vital::config_block::empty_config() ) );
  tool_context->m_applet_name = options.m_applet_args[1];
  applet->initialize( tool_context.get() );
  applet->add_command_options();

  std::string forwards_help = "false";
  fact->get_attribute( viame::FORWARDS_HELP, forwards_help );

  if( forwards_help == "true" )
  {
    tool_context->m_argv = { "viame", "--help" };
    return applet->run();
  }

  // display help text
  std::cout << applet->m_cmd_options->help();

  return EXIT_SUCCESS;
}

// ----------------------------------------------------------------------------
// Leaving a process that embedded Python.
//
// Python extension modules -- numpy, torch, the CUDA bindings, 113 of them in
// a full VIAME build -- register atexit handlers and static destructors that
// libc runs after main returns. kwiver embeds an interpreter to host the
// python plugins and, by design, never calls Py_Finalize, so that teardown
// runs against a live interpreter whose GIL was handed back by
// PyEval_SaveThread(). It corrupts the heap: glibc aborts inside
// __run_exit_handlers with "double free or corruption (!prev)", raising
// SIGABRT long after every output file has been written and flushed.
//
// The damage is entirely in the exit status. A training run that produced a
// model reports 134, so slurm records it as FAILED and any wrapper testing $?
// treats a completed run as a failure -- and, worse, a genuinely failed run
// becomes indistinguishable from a successful one.
//
// This needs no work to reproduce: "kwiver runner --help" aborts the same way
// after doing nothing but loading plugins. Holding the GIL across the handler
// chain does not help; the heap is already corrupt by the time exit() runs.
//
// There is nothing left for teardown to do here. The interpreter is never
// finalized, and the applet has already written and closed its output. So
// flush what this process owns and leave without running the handler chain.
namespace {

int
leave( int status )
{
  std::cout.flush();
  std::cerr.flush();
  std::fflush( nullptr );

#if !defined( _WIN32 )
  // Resolved at runtime rather than linked: this driver does not link against
  // libpython, and the symbol exists only once kwiver's python plugin module
  // has been dlopen'd with RTLD_GLOBAL. A build with no python plugins, or a
  // run that never loaded them, keeps ordinary teardown.
  using py_is_initialized_t = int ( * )();
  auto* const py_is_initialized =
    reinterpret_cast< py_is_initialized_t >(
      dlsym( RTLD_DEFAULT, "Py_IsInitialized" ) );

  if( py_is_initialized && py_is_initialized() )
  {
    _exit( status );
  }
#endif

  return status;
}

// ----------------------------------------------------------------------------
// Windows has no process groups: killing this process, or the shell that
// started it, leaves the processes it launched (python trainers, data loader
// workers) running and holding the GPU. So this process joins a job object
// that the kernel tears down when the process ends for any reason, taking
// every descendant with it.
//
// Applets tagged OUTLIVES_RUNNER are left out, and a single process can opt
// out by being created with CREATE_BREAKAWAY_FROM_JOB (the database server
// does). VIAME_KILL_CHILDREN_ON_EXIT overrides the applet's default either
// way: "0" disables this, any other value enables it.
void
kill_children_on_exit( bool applet_default )
{
#if defined( _WIN32 )
  const char* const requested = std::getenv( "VIAME_KILL_CHILDREN_ON_EXIT" );
  const bool enabled = ( requested && *requested )
                       ? std::strcmp( requested, "0" ) != 0
                       : applet_default;

  if( !enabled )
  {
    return;
  }

  // Never closed: the job must die with this process, and not before.
  const HANDLE job = CreateJobObjectW( nullptr, nullptr );
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
  limits.BasicLimitInformation.LimitFlags =
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;

  if( !job ||
      !SetInformationJobObject( job, JobObjectExtendedLimitInformation,
                                &limits, sizeof( limits ) ) ||
      !AssignProcessToJobObject( job, GetCurrentProcess() ) )
  {
    // Not fatal: the run itself is unaffected, only its cleanup.
    std::cerr << "viame: Could not take ownership of child processes "
              << "(Windows error " << GetLastError() << "); any that outlive "
              << "this run must be stopped by hand." << std::endl;
  }
#else
  (void) applet_default;
#endif
}

} // namespace

// ============================================================================
int main(int argc, char *argv[])
{
  //
  // Global shared context
  // Allocated on the stack so it will automatically clean up
  //
  applet_context_t tool_context = std::make_shared< kwiver::tools::applet_context >();

  kwiver::vital::plugin_manager_internal& vpm = kwiver::vital::plugin_manager_internal::instance();

  // Add VIAME and KWIVER plugin search paths, relative to the executable.
  // Each entry holds the per-category plugin directories.
  const std::string exec_path = kwiver::vital::get_executable_path();

  for( const char* lib_dir : { "/../lib/", "/../lib64/" } )
  {
    vpm.add_search_path( exec_path + lib_dir + "viame" );
    vpm.add_search_path( exec_path + lib_dir + "kwiver/plugins" );
  }

  // Only the applet plugins are needed to look up and dispatch an applet.
  // Applets that need more load it themselves, or have it loaded for them
  // below.
  vpm.load_plugins( applet_search_paths( vpm ) );

  // initialize the global context
  tool_context->m_wtb.set_indent_string( "      " );

  command_line_parser options( argc, &argv );
  options.route_staged_pipeline();

  try
  {
    if( options.m_applet_name == "help" || argc == 1 ||
        (options.m_applet_name.empty() && argc == 2 &&
         (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) )
    {
      return leave( help_applet( options, tool_context, vpm ) );
    }

    // Create applet based on the name provided
    applet_factory app_fact;
    auto fact = app_fact.find_factory( options.m_applet_name );

    std::string outlives_runner = "false";
    fact->get_attribute( viame::OUTLIVES_RUNNER, outlives_runner );
    kill_children_on_exit( outlives_runner != "true" );

    std::string skip_preload = "false";
    fact->get_attribute( viame::SKIP_PLUGIN_PRELOAD, skip_preload );

    if( skip_preload != "true" )
    {
      vpm.load_all_plugins();
    }

    kwiver::tools::kwiver_applet_sptr applet( app_fact.create( options.m_applet_name, kwiver::vital::config_block::empty_config() ) );

    tool_context->m_applet_name = options.m_applet_name;
    tool_context->m_argv = options.m_applet_args; // save a copy of the args

    // Pass the context to the applet. This is done as a separate call
    // because the default factory for applets does not take any
    // parameters.
    applet->initialize( tool_context.get() );

    // Call the applet so it can add the commands that it is looking
    // for.
    applet->add_command_options();

    int local_argc = 0;
    char** local_argv = 0;
    std::vector<char *> argv_vect;

    // There are some cases where the applet wants to do its own
    // command line parsing (e.g. QT apps). If this flag is not set,
    // then we will parse our standard arg set
    if ( ! tool_context->m_skip_command_args_parsing )
    {
      // Convert args list back to argv style. :-(
      // This is needed for the command options support package.
      argv_vect.resize( options.m_applet_args.size() +1, nullptr );
      for (std::size_t i = 0; i != options.m_applet_args.size(); ++i)
      {
        argv_vect[i] = &options.m_applet_args[i][0];
      }
    }
    else
    {
      argv_vect.resize( 2, nullptr );
      argv_vect[0] = &options.m_applet_args[0][0];
    }

    local_argc = argv_vect.size()-1;
    local_argv = &argv_vect[0];

    // The parse result has to be created locally due to class design.
    // No default CTOR, copy CTOR or operation.
    cxxopts::ParseResult local_result = applet->m_cmd_options->parse( local_argc, local_argv );

    // Make results available in the context,
    tool_context->m_result = &local_result; // in this case the address of a stack variable is o.k.

    // Run the specified tool
    return leave( applet->run() );
  }
  catch ( cxxopts::OptionException& e)
  {
    std::cerr << "viame: Command argument error: " << e.what() << std::endl;
    return leave( -1 );
  }
  catch ( kwiver::vital::plugin_factory_not_found& )
  {
    std::cerr << "viame: Applet \"" << argv[1] << "\" not found." << std::endl
              << "Type \"viame help\" to list available applets." << std::endl;

    return leave( -1 );
  }
  catch ( kwiver::vital::vital_exception& e )
  {
    std::cerr << "viame: Caught unhandled kwiver::vital::vital_exception: " << e.what() << std::endl;
    return leave( -1 );
  }
  catch ( std::exception& e )
  {
    std::cerr << "viame: Caught unhandled std::exception: " << e.what() << std::endl;
    return leave( -1 );
  }
  catch ( ... )
  {
    std::cerr << "viame: Caught unhandled exception" << std::endl;
    return leave( -1 );
  }

  return leave( 0 );
}
