/* This file is part of VIAME, and is distributed under an OSI-approved
 * BSD 3-Clause License. See the root LICENSE file for details. */
#include "read_object_track_set_db.h"
#include "query_track_descriptor_set_db.h"
#include "object_track_descriptors_db_process.h"
#include "fetch_descriptors_db_process.h"
#include <viame/algorithm_framework/plugin/registry.h>
#include <viame/pipeline_framework/process_factory.h>

#include <cppdb/backend.h>
#include <cppdb/driver_manager.h>

extern "C" cppdb::backend::connection*
cppdb_postgresql_get_connection( cppdb::connection_info const& );

#ifdef _WIN32
#define VIAME_POSTGRESQL_EXPORT __declspec(dllexport)
#else
#define VIAME_POSTGRESQL_EXPORT __attribute__((visibility("default")))
#endif

namespace viame::postgresql { void register_descriptor_vectors( registry& ); }

template < typename Process >
static void add_process( viame::registry& registry, char const* name, char const* description )
{
  using namespace viame;
  auto* factory = new pipeline::cpp_process_factory(
    typeid( Process ).name(), pipeline::process::interface_name(),
    pipeline::create_new_process< Process > );
  factory->add_attribute( plugin_factory::PLUGIN_NAME, name )
    .add_attribute( plugin_factory::PLUGIN_MODULE_NAME, "viame_postgresql" )
    .add_attribute( plugin_factory::PLUGIN_DESCRIPTION, description );
  registry.add_factory( factory );
}

extern "C" VIAME_POSTGRESQL_EXPORT void
viame_register_plugin( viame::registry& registry )
{
  // Bind the configured driver directly instead of searching CppDB's install prefix.
  cppdb::driver_manager::instance().install_driver( "postgresql",
    new cppdb::backend::static_driver( cppdb_postgresql_get_connection ) );
  using namespace viame;
  postgresql::register_descriptor_vectors( registry );
  registry.add_factory< algo::read_object_track_set, read_object_track_set_db >( "db" );
  registry.add_factory< algo::query_track_descriptor_set, query_track_descriptor_set_db >( "db" );
  add_process< postgresql::object_track_descriptors_db_process >( registry, "object_track_descriptors_db",
    "Attach indexed PostgreSQL descriptors to track states." );
  add_process< postgresql::fetch_descriptors_db_process >( registry, "fetch_descriptors_db",
    "Read PostgreSQL descriptor vectors by UID." );
}
