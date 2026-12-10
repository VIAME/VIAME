/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief Attach descriptors to object track states from file
 */

#include "object_track_descriptors_process.h"
#include "utilities_iqr.h"

#include <viame/algorithm_framework/algo/algorithm.txx>
#include <viame/algorithm_framework/algo/read_track_descriptor_set.h>
#include <viame/core_types/viame_core_types.h>
#include <viame/core_types/descriptor.h>
#include <viame/core_types/object_track_set.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <map>
#include <vector>

namespace viame
{

namespace core
{

create_config_trait( descriptor_file, std::string, "track_descriptors.csv",
  "Path to the CSV file containing descriptors indexed by track_id and frame_id" );
create_config_trait( indexed_descriptor_file, std::string, "",
  "Track descriptor CSV written by viame index, including track IDs and frame history" );
create_config_trait( uid_descriptor_file, std::string, "",
  "Optional path to UID-indexed descriptor file (format: uid,val1,val2,...). "
  "If provided, also requires uid_mapping_file." );
create_config_trait( uid_mapping_file, std::string, "",
  "Optional path to UID mapping file (format: track_id,frame_id,uid). "
  "Used with uid_descriptor_file for UID-based lookup." );

//--------------------------------------------------------------------------------
// Private implementation class
class object_track_descriptors_process::priv
{
public:
  priv()
    : m_descriptor_file( "track_descriptors.csv" )
    , m_uid_descriptor_file( "" )
    , m_uid_mapping_file( "" )
    , m_index_loaded( false ) {}

  ~priv() {}

  std::string m_descriptor_file;
  std::string m_indexed_descriptor_file;
  std::string m_uid_descriptor_file;
  std::string m_uid_mapping_file;
  bool m_index_loaded;

  // Map from (track_id, frame_id) to descriptor vector
  using key_type = std::pair< viame::track_id_t, viame::frame_id_t >;
  std::map< key_type, std::vector< double > > m_descriptor_index;
};

// ===============================================================================

object_track_descriptors_process
::object_track_descriptors_process( config_block_sptr const& config )
  : process( config ),
    d( new object_track_descriptors_process::priv() )
{
  make_ports();
  make_config();
}


object_track_descriptors_process
::~object_track_descriptors_process()
{
}


// -------------------------------------------------------------------------------
void
object_track_descriptors_process
::_configure()
{
  d->m_descriptor_file = config_value_using_trait( descriptor_file );
  d->m_indexed_descriptor_file = config_value_using_trait( indexed_descriptor_file );
  d->m_uid_descriptor_file = config_value_using_trait( uid_descriptor_file );
  d->m_uid_mapping_file = config_value_using_trait( uid_mapping_file );

  load_descriptor_index();
}


// -------------------------------------------------------------------------------
void
object_track_descriptors_process
::load_descriptor_index()
{
  d->m_descriptor_index.clear();
  if( !d->m_indexed_descriptor_file.empty() )
  {
    auto reader = viame::create_algorithm< viame::algo::read_track_descriptor_set >( "csv" );
    auto config = reader->get_configuration();
    config->set_value( "batch_load", true );
    config->set_value( "read_raw_descriptor", true );
    reader->set_configuration( config );
    reader->open( d->m_indexed_descriptor_file );
    viame::track_descriptor_set_sptr descriptors;
    // Index builds normally move vectors out of the CSV into a NumPy matrix.
    std::vector< double > matrix;
    std::vector< size_t > shape;
    std::unordered_map< std::string, size_t > rows;
    std::string const suffix = "_descriptors.csv";
    if( iqr::numpy_array_reader::ends_with( d->m_indexed_descriptor_file, suffix ) )
    {
      auto const base = d->m_indexed_descriptor_file.substr(
        0, d->m_indexed_descriptor_file.size() - suffix.size() );
      std::string const array_file = base + "_descriptors.npy";
      if( std::filesystem::exists( array_file ) )
      {
        std::vector< std::string > uids;
        if( !iqr::numpy_array_reader::read_float64_array( array_file, matrix, shape ) ||
            shape.size() != 2 ||
            !iqr::numpy_array_reader::read_uid_list( base + "_uids.txt", uids ) ||
            uids.size() != shape[0] )
        {
          throw std::runtime_error( "Invalid indexed descriptor bundle: " + base );
        }
        for( size_t i = 0; i < uids.size(); ++i ) { rows.emplace( uids[i], i ); }
      }
    }
    if( reader->read_set( descriptors ) && descriptors )
    {
      for( auto const& descriptor : *descriptors )
      {
        std::vector< double > values;
        if( descriptor->has_descriptor() && descriptor->get_descriptor()->size() )
        {
          auto const& data = *descriptor->get_descriptor();
          values.assign( data.raw_data(), data.raw_data() + data.size() );
        }
        else
        {
          auto row = rows.find( descriptor->get_uid().value() );
          if( row == rows.end() )
          {
            throw std::runtime_error( "No indexed vector for descriptor " + descriptor->get_uid().value() );
          }
          auto start = matrix.begin() + row->second * shape[1];
          values.assign( start, start + shape[1] );
        }
        for( auto id : descriptor->get_track_ids() )
        {
          for( auto const& entry : descriptor->get_history() )
          {
            d->m_descriptor_index[{ id, entry.get_timestamp().get_frame() }] = values;
          }
        }
      }
    }
    reader->close();
    d->m_index_loaded = true;
    return;
  }

  // Check if we should use UID-based lookup
  if( !d->m_uid_descriptor_file.empty() && !d->m_uid_mapping_file.empty() )
  {
    // Load UID to descriptor mapping
    std::unordered_map< std::string, std::vector< double > > uid_to_desc;

    std::ifstream desc_file( d->m_uid_descriptor_file );
    if( !desc_file.is_open() )
    {
      throw std::runtime_error( "Failed to open UID descriptor file: " +
        d->m_uid_descriptor_file );
    }

    std::string line;
    while( std::getline( desc_file, line ) )
    {
      if( line.empty() ) continue;

      std::istringstream ss( line );
      std::string uid;

      if( !std::getline( ss, uid, ',' ) ) continue;

      std::vector< double > values;
      std::string value_str;
      while( std::getline( ss, value_str, ',' ) )
      {
        try { values.push_back( std::stod( value_str ) ); }
        catch( const std::exception& ) {}
      }

      if( !values.empty() )
      {
        uid_to_desc[uid] = std::move( values );
      }
    }

    // Load UID mapping and build index
    std::ifstream map_file( d->m_uid_mapping_file );
    if( !map_file.is_open() )
    {
      throw std::runtime_error( "Failed to open UID mapping file: " +
        d->m_uid_mapping_file );
    }

    while( std::getline( map_file, line ) )
    {
      if( line.empty() ) continue;

      std::istringstream ss( line );
      std::string track_id_str, frame_id_str, uid;

      if( !std::getline( ss, track_id_str, ',' ) ) continue;
      if( !std::getline( ss, frame_id_str, ',' ) ) continue;
      if( !std::getline( ss, uid, ',' ) ) continue;

      try
      {
        viame::track_id_t track_id = std::stoll( track_id_str );
        viame::frame_id_t frame_id = std::stoll( frame_id_str );

        auto it = uid_to_desc.find( uid );
        if( it != uid_to_desc.end() )
        {
          d->m_descriptor_index[{ track_id, frame_id }] = it->second;
        }
      }
      catch( const std::exception& ) {}
    }
  }
  else
  {
    // Direct track_id,frame_id,values format
    std::ifstream file( d->m_descriptor_file );

    if( !file.is_open() )
    {
      throw std::runtime_error( "Failed to open descriptor file: " +
        d->m_descriptor_file );
    }

    std::string line;
    while( std::getline( file, line ) )
    {
      if( line.empty() ) continue;

      std::istringstream ss( line );
      std::string track_id_str, frame_id_str;

      if( !std::getline( ss, track_id_str, ',' ) ) continue;
      if( !std::getline( ss, frame_id_str, ',' ) ) continue;

      std::vector< double > values;
      std::string value_str;
      while( std::getline( ss, value_str, ',' ) )
      {
        try { values.push_back( std::stod( value_str ) ); }
        catch( const std::exception& ) {}
      }

      if( !values.empty() )
      {
        try
        {
          viame::track_id_t track_id = std::stoll( track_id_str );
          viame::frame_id_t frame_id = std::stoll( frame_id_str );
          d->m_descriptor_index[{ track_id, frame_id }] = std::move( values );
        }
        catch( const std::exception& ) {}
      }
    }
  }

  d->m_index_loaded = true;
}


// -------------------------------------------------------------------------------
void
object_track_descriptors_process
::_step()
{
  // Grab input object tracks
  viame::object_track_set_sptr object_tracks =
    grab_from_port_using_trait( object_track_set );

  // Iterate through all tracks and states
  for( auto track : object_tracks->tracks() )
  {
    for( auto state : *track | viame::as_object_track )
    {
      if( !state )
      {
        continue;
      }

      viame::track_id_t track_id = track->id();
      viame::frame_id_t frame_id = state->frame();

      auto it = d->m_descriptor_index.find( { track_id, frame_id } );

      if( it != d->m_descriptor_index.end() )
      {
        const std::vector< double >& values = it->second;

        // Create descriptor and attach to detection
        auto desc = std::make_shared<
          viame::descriptor_dynamic< double > >( values.size() );

        double* raw = desc->raw_data();
        for( size_t i = 0; i < values.size(); ++i )
        {
          raw[i] = values[i];
        }

        viame::detected_object_sptr detection = state->detection();
        if( detection )
        {
          detection->set_descriptor( desc );
        }
      }
    }
  }

  // Pass through the modified track set
  push_to_port_using_trait( object_track_set, object_tracks );
}


// -------------------------------------------------------------------------------
void
object_track_descriptors_process
::make_ports()
{
  viame::pipeline::process::port_flags_t optional;

  viame::pipeline::process::port_flags_t required;
  required.insert( flag_required );

  // -- inputs --
  declare_input_port_using_trait( object_track_set, required );

  // -- outputs --
  declare_output_port_using_trait( object_track_set, optional );
}


// -------------------------------------------------------------------------------
void
object_track_descriptors_process
::make_config()
{
  declare_config_using_trait( descriptor_file );
  declare_config_using_trait( indexed_descriptor_file );
  declare_config_using_trait( uid_descriptor_file );
  declare_config_using_trait( uid_mapping_file );
}

} // end namespace core

} // end namespace viame
