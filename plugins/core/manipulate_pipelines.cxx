/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include "manipulate_pipelines.h"
#include "utilities_file.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <vector>

namespace viame {

// =============================================================================
std::string detect_marker_indent(
    const std::string& template_content,
    const std::string& marker )
{
  std::size_t pos = template_content.find( marker );

  if( pos == std::string::npos )
  {
    return "";
  }

  // Scan backwards to the preceding newline or string start
  std::size_t line_start = 0;

  if( pos > 0 )
  {
    std::size_t nl = template_content.rfind( '\n', pos - 1 );

    if( nl != std::string::npos )
    {
      line_start = nl + 1;
    }
  }

  // Extract whitespace characters between line start and marker position
  std::string indent;

  for( std::size_t i = line_start; i < pos; ++i )
  {
    char c = template_content[ i ];

    if( c == ' ' || c == '\t' )
    {
      indent += c;
    }
    else
    {
      break;
    }
  }

  return indent;
}

// =============================================================================
// Internal helper: a single config entry with its prefix and parameter name
namespace {

struct pipe_entry
{
  std::string prefix;
  std::string param_name;
  std::string value;
  bool is_file;
};

} // anonymous namespace

// =============================================================================
std::string format_output_as_pipe_blocks(
    const std::map< std::string, std::string >& config_entries,
    const std::set< std::string >& copied_filenames,
    const std::string& base_indent,
    const std::string& root )
{
  if( config_entries.empty() )
  {
    return "";
  }

  // 1. Prefix each config key with the root and split at last ':'
  std::vector< pipe_entry > entries;

  for( const auto& pair : config_entries )
  {
    pipe_entry e;
    std::string full_key = root + ":" + pair.first;

    // Split at the last ':'
    std::size_t last_colon = full_key.rfind( ':' );

    if( last_colon != std::string::npos && last_colon > 0 )
    {
      e.prefix = full_key.substr( 0, last_colon );
      e.param_name = full_key.substr( last_colon + 1 );
    }
    else
    {
      e.prefix = "";
      e.param_name = full_key;
    }

    e.value = pair.second;
    e.is_file = copied_filenames.count( pair.second ) > 0;
    entries.push_back( e );
  }

  // 2. Group entries by prefix
  std::map< std::string, std::vector< pipe_entry > > groups;

  for( const auto& e : entries )
  {
    groups[ e.prefix ].push_back( e );
  }

  // 3. Build output
  std::ostringstream out;
  bool first_group = true;
  const std::size_t align_col = 47;

  for( const auto& group : groups )
  {
    const std::string& prefix = group.first;
    const std::vector< pipe_entry >& group_entries = group.second;

    // Check if any entry in this group needs relativepath
    bool any_file = false;
    for( const auto& e : group_entries )
    {
      if( e.is_file )
      {
        any_file = true;
        break;
      }
    }

    bool use_block = ( group_entries.size() > 1 ) || any_file;

    // Blank line between groups (except before first)
    if( !first_group )
    {
      out << "\n" << base_indent << "\n";
    }

    if( !use_block )
    {
      // Single inline entry: :<prefix>:<param>  <padded_value>
      const pipe_entry& e = group_entries[0];
      std::string line_content = ":" + prefix + ":" + e.param_name;

      // Calculate padding based on full line width (including indent)
      std::string full_line = base_indent + line_content;
      std::size_t pad = ( full_line.size() < align_col )
          ? ( align_col - full_line.size() ) : 1;

      // First line has no leading indent (template provides it)
      if( first_group )
      {
        out << line_content << std::string( pad, ' ' ) << e.value;
      }
      else
      {
        out << base_indent << line_content << std::string( pad, ' ' ) << e.value;
      }
    }
    else
    {
      // Block format
      std::string block_indent = base_indent + "  ";

      if( first_group )
      {
        out << "block " << prefix;
      }
      else
      {
        out << base_indent << "block " << prefix;
      }

      for( const auto& e : group_entries )
      {
        std::string line_content;

        if( e.is_file )
        {
          line_content = "relativepath " + e.param_name + " =";
        }
        else
        {
          line_content = ":" + e.param_name;
        }

        std::string full_line = block_indent + line_content;
        // Keep paths free of alignment padding for downstream model readers.
        std::size_t pad = ( !e.is_file && full_line.size() < align_col )
            ? ( align_col - full_line.size() ) : 1;

        out << "\n" << block_indent << line_content
            << std::string( pad, ' ' ) << e.value;
      }

      out << "\n" << base_indent << "endblock";
    }

    first_group = false;
  }

  return out.str();
}

// =============================================================================
namespace {

std::string generate_impl_replacement(
    const std::map< std::string, std::string >& output_map,
    const std::string& pipeline_template,
    const std::string& marker,
    const std::string& root )
{
  if( pipeline_template.empty() || !does_file_exist( pipeline_template )
      || !file_contains_string( pipeline_template, marker ) )
  {
    return "";
  }

  // Separate config entries from file copies
  std::map< std::string, std::string > config_entries;
  std::set< std::string > copied_filenames;

  for( const auto& pair : output_map )
  {
    // Consumed by the training tool, not algorithm config
    if( pair.first == "eval_folder" || pair.first == "tracker_pipeline_template" )
    {
      continue;
    }

    if( !pair.second.empty() && does_file_exist( pair.second ) )
    {
      copied_filenames.insert( pair.first );
    }
    else
    {
      config_entries[ pair.first ] = pair.second;
    }
  }

  // Read template and detect indent
  std::ifstream tfile( pipeline_template );
  std::string tcontent( ( std::istreambuf_iterator< char >( tfile ) ),
                          std::istreambuf_iterator< char >() );
  tfile.close();

  std::string indent = detect_marker_indent( tcontent, marker );

  return format_output_as_pipe_blocks(
    config_entries, copied_filenames, indent, root );
}

} // anonymous namespace

// =============================================================================
std::string generate_detector_impl_replacement(
    const std::map< std::string, std::string >& output_map,
    const std::string& pipeline_template )
{
  return generate_impl_replacement(
    output_map, pipeline_template, "[-DETECTOR-IMPL-]", "detector" );
}

// =============================================================================
std::string generate_tracker_impl_replacement(
    const std::map< std::string, std::string >& output_map,
    const std::string& pipeline_template )
{
  return generate_impl_replacement(
    output_map, pipeline_template, "[-TRACKER-IMPL-]", "track_objects" );
}

// =============================================================================
namespace {

namespace fs = std::filesystem;

const std::string install_token = "$ENV{VIAME_INSTALL}";

struct bundler
{
  fs::path out_dir;
  fs::path install_dir;
  fs::path pipelines_dir;
  std::vector< std::string >& warnings;

  // A path's place in the bundle: below configs/pipelines when it is there,
  // else below the install, else just its name.
  fs::path bundle_location( const fs::path& source ) const
  {
    for( const auto& root : { pipelines_dir, install_dir } )
    {
      const fs::path rel = source.lexically_relative( root );

      if( !rel.empty() && *rel.begin() != ".." )
      {
        return rel;
      }
    }
    return source.filename();
  }

  // Copy a file into the bundle, returning its relative location there, or
  // an empty path when it cannot be copied.
  fs::path bundle( const fs::path& source )
  {
    std::error_code ec;
    const fs::path rel = bundle_location( source.lexically_normal() );
    const fs::path dest = out_dir / rel;

    if( fs::exists( dest, ec ) )
    {
      return rel;
    }

    fs::create_directories( dest.parent_path(), ec );
    fs::copy_file( source, dest, ec );

    if( ec )
    {
      warnings.push_back( "could not copy " + source.string() + " into the "
        "trained model: " + ec.message() );
      return fs::path();
    }
    return rel;
  }

  static std::string expand( const std::string& value, const fs::path& install )
  {
    std::string result = value;
    std::size_t pos;

    while( ( pos = result.find( install_token ) ) != std::string::npos )
    {
      result.replace( pos, install_token.size(), install.string() );
    }
    return result;
  }

  fs::path resolve( const std::string& value, const fs::path& base ) const
  {
    fs::path path( expand( value, install_dir ) );
    return path.is_absolute() ? path : base / path;
  }

  // The lines of one pipe file with its includes and install references
  // folded in. top is the pipeline being bundled, whose own relativepath
  // values are relative to the bundle already.
  void process( const fs::path& file, bool top, int depth, std::ostream& out )
  {
    static const std::regex include_re( R"(^\s*include\s+(\S+)\s*$)" );
    static const std::regex colon_re( R"(^(\s*):(\S+)\s+(\S+)\s*$)" );
    static const std::regex equals_re(
      R"(^(\s*)(relativepath\s+)?(\S+?)\s*=\s*(\S+)\s*$)" );

    std::ifstream in( file );
    const fs::path base = file.parent_path();
    std::string line;

    while( std::getline( in, line ) )
    {
      if( !line.empty() && line.back() == '\r' )
      {
        line.pop_back();
      }

      const std::size_t first = line.find_first_not_of( " \t" );

      if( first == std::string::npos || line[first] == '#' )
      {
        out << line << "\n";
        continue;
      }

      std::smatch m;

      if( std::regex_match( line, m, include_re ) )
      {
        const fs::path target = resolve( m[1], base );

        if( depth < 32 && fs::is_regular_file( target ) )
        {
          out << "# --- bundled from " << m[1].str() << " ---\n";
          process( target, false, depth + 1, out );
          out << "# --- end of " << m[1].str() << " ---\n";
        }
        else
        {
          warnings.push_back( "include not found, left as is: " + m[1].str() );
          out << line << "\n";
        }
        continue;
      }

      // key and value, in either the ":key value" or "key = value" form
      std::string indent, key, value;
      bool relative = false;

      if( std::regex_match( line, m, colon_re ) )
      {
        indent = m[1]; key = m[2]; value = m[3];
      }
      else if( std::regex_match( line, m, equals_re ) )
      {
        indent = m[1]; relative = m[2].matched; key = m[3]; value = m[4];
      }

      const bool from_install = value.find( install_token ) != std::string::npos;

      if( key.empty() || ( !from_install && ( top || !relative ) ) )
      {
        if( line.find( install_token ) != std::string::npos )
        {
          warnings.push_back( "install path in an unrecognised line, left "
            "as is: " + line.substr( first ) );
        }
        else if( !top && key.empty() &&
                 line.compare( first, 12, "relativepath" ) == 0 )
        {
          warnings.push_back( "relativepath in an unrecognised line of " +
            file.string() + ", left as is: " + line.substr( first ) );
        }
        out << line << "\n";
        continue;
      }

      // Either an install path, or a relativepath of an included file
      const fs::path source = resolve( value, base );
      std::error_code ec;

      if( !fs::exists( source, ec ) )
      {
        if( from_install )
        {
          warnings.push_back( "not found, left pointing at the install: " +
            source.string() );
        }
        out << line << "\n";
        continue;
      }

      // A folder (a working directory, say) is not copied; it is pinned to
      // its absolute path, so an included file's relative one still resolves.
      if( fs::is_directory( source, ec ) )
      {
        warnings.push_back( "folder left in the install: " + source.string() );
        out << indent << "relativepath " << key << " = "
            << source.lexically_normal().generic_string() << "\n";
        continue;
      }

      const fs::path rel = bundle( source );

      if( rel.empty() )
      {
        out << line << "\n";
        continue;
      }
      out << indent << "relativepath " << key << " = "
          << rel.generic_string() << "\n";
    }
  }
};

} // end anonymous namespace

// =============================================================================
bool bundle_pipeline_dependencies(
    const std::string& pipeline_file,
    const std::string& install_dir,
    std::vector< std::string >& warnings )
{
  namespace fs = std::filesystem;

  const fs::path file( pipeline_file );

  if( !fs::is_regular_file( file ) )
  {
    return false;
  }

  const fs::path install = fs::absolute( fs::path( install_dir ) ).lexically_normal();

  bundler b{ fs::absolute( file ).parent_path(), install,
             install / "configs" / "pipelines", warnings };

  std::ostringstream out;
  b.process( fs::absolute( file ), true, 0, out );

  std::ofstream rewritten( file, std::ios::binary | std::ios::trunc );

  if( !rewritten )
  {
    return false;
  }
  rewritten << out.str();
  return static_cast< bool >( rewritten );
}

} // end namespace viame
