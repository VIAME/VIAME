/* This file is part of VIAME, and is distributed under an OSI-approved
 * BSD 3-Clause License. See the root LICENSE file for details. */
#include <viame/algorithm_framework/algo/read_track_descriptor_set.h>
#include <viame/algorithm_framework/plugin/registry.h>
#include <cppdb/frontend.h>
#include <sstream>

namespace viame::postgresql {

class descriptor_vectors : public algo::read_track_descriptor_set
{
public:
  PLUGGABLE_IMPL( descriptor_vectors, "Read existing PostgreSQL DESCRIPTOR vectors by UID." )

  bool check_configuration( config_block_sptr ) const override { return true; }

  void open( std::string const& connection ) override
  {
    close();
    m_db.open( connection );
    m_rows = m_db.create_statement( "SELECT uid, vector_data FROM descriptor ORDER BY uid" ).query();
  }

  bool read_set( track_descriptor_set_sptr& descriptors ) override
  {
    descriptors = std::make_shared< track_descriptor_set >();
    while( descriptors->size() < 512 && m_rows.next() )
    {
      std::string uid, array;
      m_rows.fetch( 0, uid );
      m_rows.fetch( 1, array );
      if( array.size() < 2 || array.front() != '{' || array.back() != '}' )
      {
        throw std::runtime_error( "Invalid PostgreSQL descriptor array for " + uid );
      }
      std::istringstream input( array.substr( 1, array.size() - 2 ) );
      std::vector< double > values;
      for( std::string word; std::getline( input, word, ',' ); )
      {
        values.push_back( std::stod( word ) );
      }
      if( !values.empty() )
      {
        auto descriptor = track_descriptor::create( "" );
        descriptor->set_uid( uid );
        descriptor->resize_descriptor( values.size() );
        std::copy( values.begin(), values.end(), descriptor->get_descriptor()->raw_data() );
        descriptors->push_back( descriptor );
      }
    }
    return !descriptors->empty();
  }

  void close() override
  {
    m_rows = cppdb::result();
    if( m_db.is_open() ) { m_db.close(); }
  }

private:
  cppdb::session m_db;
  cppdb::result m_rows;
};

void register_descriptor_vectors( registry& registry )
{
  registry.add_factory< algo::read_track_descriptor_set, descriptor_vectors >( "db" );
}

} // namespace viame::postgresql
