/* This file is part of VIAME, and is distributed under an OSI-approved
 * BSD 3-Clause License. See the root LICENSE file for details. */
#ifndef VIAME_DESCRIPTORS_READ_DATABASE_VECTORS_H
#define VIAME_DESCRIPTORS_READ_DATABASE_VECTORS_H

#include <viame/algorithm_framework/algo/algorithm.txx>
#include <viame/algorithm_framework/algo/read_track_descriptor_set.h>
#include <unordered_map>

namespace viame::iqr {

inline void read_database_vectors(
  std::string const& connection,
  std::unordered_map< std::string, std::vector< double > >& index )
{
  if( !has_algorithm_impl_name< algo::read_track_descriptor_set >( "db" ) )
  {
    throw std::runtime_error( "conn_str requires the VIAME_ENABLE_POSTGRESQL module" );
  }
  auto reader = create_algorithm< algo::read_track_descriptor_set >( "db" );
  reader->open( connection );
  track_descriptor_set_sptr batch;
  while( reader->read_set( batch ) )
  {
    for( auto const& descriptor : *batch )
    {
      auto const& vector = *descriptor->get_descriptor();
      index[descriptor->get_uid().value()].assign( vector.raw_data(), vector.raw_data() + vector.size() );
    }
  }
  reader->close();
}

} // namespace viame::iqr

#endif
