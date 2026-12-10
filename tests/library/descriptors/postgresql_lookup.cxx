// Exercise the db query factory and both sources of descriptor history.
#include <viame/algorithm_framework/algo/algorithm.txx>
#include <viame/algorithm_framework/algo/query_track_descriptor_set.h>
#include <viame/algorithm_framework/plugin/plugin_manager.h>
#include <iostream>

int main( int argc, char** argv )
{
  if( argc != 2 ) { return 1; }
  viame::plugin_manager::instance().load_all_plugins();
  auto query = viame::create_algorithm< viame::algo::query_track_descriptor_set >( "db" );
  auto config = query->get_configuration();
  config->set_value( "conn_str", argv[1] );
  query->set_configuration( config );
  viame::algo::query_track_descriptor_set::desc_tuple_t result;
  for( bool use_tracks : { false, true } )
  {
    query->use_tracks_for_history( use_tracks );
    for( auto const& uid : { "a", "b" } )
    {
      if( !query->get_track_descriptor( uid, result ) ) { return 2; }
      auto const& [video, descriptor, tracks] = result;
      auto const& history = descriptor->get_history();
      if( video != "fish" || descriptor->get_uid().value() != uid ||
          history.size() != 1 || tracks.size() != 1 ||
          tracks[0]->id() != ( uid[0] == 'a' ? 1 : 2 ) ||
          history[0].get_timestamp().get_time_usec() != ( use_tracks ? 1750000000000000LL : 1750000000000003LL ) )
      {
        std::cerr << "Unexpected descriptor, track or history for " << uid << '\n';
        return 3;
      }
    }
  }
  return query->get_track_descriptor( "unknown", result ) ? 4 : 0;
}
