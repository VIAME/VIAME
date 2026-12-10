// This file is part of KWIVER, and is distributed under the
// OSI-approved BSD 3-Clause License. See top-level LICENSE file or
// https://github.com/Kitware/kwiver/blob/master/LICENSE for details.

/// \file
/// \brief Implementation of read_track_descriptor_set_csv

#include "read_track_descriptor_set_csv.h"

#include <viame/algorithm_framework/util/data_stream_reader.h>
#include <viame/algorithm_framework/util/tokenize.h>

#include <string>

namespace viame {

namespace core {

// ----------------------------------------------------------------------------
class read_track_descriptor_set_csv::priv
{
public:
  priv( read_track_descriptor_set_csv& parent )
    : parent( parent ),
      m_first( true ),
      m_delim( "," ),
      m_sub_delim( " " ),
      m_current_idx( 0 ),
      m_last_idx( -1 )
  {}

  read_track_descriptor_set_csv& parent;

  // Configuration values
  bool c_batch_load() { return parent.c_batch_load; }
  bool c_read_raw_descriptor() { return parent.c_read_raw_descriptor; }

  ~priv() {}

  bool m_first;

  std::string m_delim;
  std::string m_sub_delim;

  viame::frame_id_t m_current_idx;
  viame::frame_id_t m_last_idx;

  void read_all();

  // Map of track descriptors indexed by frame number. Each set contains all
  // descs
  // referenced (active) on that individual frame.
  std::map< viame::frame_id_t,
    std::vector< viame::track_descriptor_sptr > > m_descs_by_frame_id;

  // Compilation of all loaded descriptors, track id -> track sptr mapping
  std::vector< viame::track_descriptor_sptr > m_all_descs;
};

// ----------------------------------------------------------------------------
void
read_track_descriptor_set_csv
::initialize()
{
  KWIVER_INITIALIZE_UNIQUE_PTR( priv, d );
  attach_logger( "arrows.core.read_track_descriptor_set_csv" );
}

void
read_track_descriptor_set_csv
::new_stream()
{
  d->m_first = true;
  d->m_current_idx = 0;
  d->m_last_idx = -1;
}

read_track_descriptor_set_csv
::~read_track_descriptor_set_csv()
{}

// ----------------------------------------------------------------------------
bool
read_track_descriptor_set_csv
::check_configuration( [[maybe_unused]] viame::config_block_sptr config ) const
{
  return true;
}

// ----------------------------------------------------------------------------
bool
read_track_descriptor_set_csv
::read_set( viame::track_descriptor_set_sptr& set )
{
  if( !d->m_first && ( d->c_batch_load() || d->m_current_idx > d->m_last_idx ) )
  {
    set.reset();
    return false;
  }
  if( d->m_first )
  {
    // Read in all descriptors
    d->read_all();
    d->m_first = false;
  }

  if( d->c_batch_load() )
  {
    set = std::make_shared< viame::track_descriptor_set >( d->m_all_descs );
    return true;
  }

  if( d->m_current_idx > d->m_last_idx )
  {
    set.reset();
    return false;
  }

  // Return descriptor set at current index if there is one
  if( d->m_descs_by_frame_id.count( d->m_current_idx ) == 0 )
  {
    // Return empty set
    set = std::make_shared< viame::track_descriptor_set >();
  }
  else
  {
    // Return descs for this frame
    viame::track_descriptor_set_sptr new_set(
      new viame::track_descriptor_set(
        d->m_descs_by_frame_id[ d->m_current_idx ] ) );

    set = new_set;
  }

  ++d->m_current_idx;

  // Return if we are done parsing
  return true;
}

// ----------------------------------------------------------------------------
void
read_track_descriptor_set_csv::priv
::read_all()
{
  std::string line;
  viame::data_stream_reader stream_reader( parent.stream() );

  m_descs_by_frame_id.clear();
  m_all_descs.clear();

  while( stream_reader.getline( line ) )
  {
    if( line.empty() || line[ 0 ] == '#' )
    {
      continue;
    }

    std::vector< std::string > tokens;
    viame::tokenize( line, tokens, m_delim, false );

    if( tokens.empty() ) { continue; }
    if( tokens.size() != 8 )
    {
      std::stringstream str;

      str << "This is not a correct descriptor csv; found "
          << tokens.size() << " columns in\n\"" << line << "\"";

      VITAL_THROW( viame::invalid_data, str.str() );
    }

    viame::track_descriptor_sptr desc =
      viame::track_descriptor::create( tokens[ 1 ] );

    desc->set_uid( viame::uid( tokens[ 0 ] ) );

    std::vector< std::string > tid_tokens, raw_tokens, hist_tokens;

    viame::tokenize( tokens[ 3 ], tid_tokens, m_sub_delim, true );
    viame::tokenize( tokens[ 7 ], hist_tokens, m_sub_delim, true );

    if( c_read_raw_descriptor() )
    {
      viame::tokenize( tokens[ 5 ], raw_tokens, m_sub_delim, true );
    }

    size_t tid_size = std::stoi( tokens[ 2 ] );
    size_t desc_size = std::stoi( tokens[ 4 ] );
    size_t hist_size = std::stoi( tokens[ 6 ] );

    bool contains_world_info = ( hist_size == hist_tokens.size() / 10 && hist_tokens.size() % 10 == 0 );

    if( tid_size != tid_tokens.size() ||
        ( c_read_raw_descriptor() && desc_size != raw_tokens.size() ) ||
        ( !contains_world_info && ( hist_size != hist_tokens.size() / 6 || hist_tokens.size() % 6 != 0 ) ) )
    {
      VITAL_THROW(
        viame::invalid_data,
        "Track descriptor reading size checksum failed" );
    }

    for( auto id : tid_tokens )
    {
      desc->add_track_id( std::stoll( id ) );
    }

    if( c_read_raw_descriptor() )
    {
      desc->resize_descriptor( desc_size );

      for( size_t i = 0; i < desc_size; ++i )
      {
        desc->at( i ) = std::stod( raw_tokens[ i ] );
      }
    }

    for( size_t i = 0; i < hist_size; ++i )
    {
      size_t start_ind = i * ( contains_world_info ? 10 : 6 );

      viame::timestamp ts(
        std::stoll( hist_tokens[ start_ind + 1 ] ),
        std::stoll( hist_tokens[ start_ind + 0 ] ) );

      viame::bounding_box_d bbox(
        std::stod( hist_tokens[ start_ind + 2 ] ),
        std::stod( hist_tokens[ start_ind + 3 ] ),
        std::stod( hist_tokens[ start_ind + 4 ] ),
        std::stod( hist_tokens[ start_ind + 5 ] ) );

      if( contains_world_info )
      {
        viame::bounding_box_d wrld_bbox(
          std::stod( hist_tokens[ start_ind + 6 ] ),
          std::stod( hist_tokens[ start_ind + 7 ] ),
          std::stod( hist_tokens[ start_ind + 8 ] ),
          std::stod( hist_tokens[ start_ind + 9 ] ) );

        desc->add_history_entry(
          viame::track_descriptor::history_entry(
            ts, bbox, wrld_bbox ) );
      }
      else
      {
        desc->add_history_entry(
          viame::track_descriptor::history_entry(
            ts, bbox ) );
      }
    }

    // Add track to indexes
    if( !c_batch_load() && !desc->get_history().empty() )
    {
      auto frame_index = desc->get_history().back().get_timestamp().get_frame();
      m_descs_by_frame_id[ frame_index ].push_back( desc );
      m_last_idx = std::max( m_last_idx, frame_index );
    }

    m_all_descs.push_back( desc );
  }
}

} // namespace core

}     // end namespace
