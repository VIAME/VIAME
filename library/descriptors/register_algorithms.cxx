/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief Descriptor algorithm registration
 */

#include "viame_descriptors_plugin_export.h"

#include <viame/algorithm_framework/algo/handle_descriptor_request.h>
#include <viame/algorithm_framework/algo/compute_track_descriptors.h>
#include <viame/algorithm_framework/algo/query_track_descriptor_set.h>
#include <viame/algorithm_framework/plugin/register_algorithm.h>
#include <viame/algorithm_framework/plugin/registry.h>

#include "average_track_descriptors.h"
#include "handle_descriptor_request_core.h"
#include "query_track_descriptor_set_csv.h"
#include "read_track_descriptor_set_csv.h"
#include "write_track_descriptor_set_csv.h"


namespace viame {

namespace kv = viame;

extern "C"
VIAME_DESCRIPTORS_PLUGIN_EXPORT
void
register_factories( kv::registry& vpm )
{
  using kvpf = kv::plugin_factory;
  const std::string module_name = "viame.descriptors";

  if( vpm.is_module_loaded( module_name ) )
  {
    return;
  }

  // Imported from arrows/core in P5-T04, under the name it registered under
  // there.
#define VIAME_REGISTER_IMPORTED( interface, impl, plugin, blurb )        \
  {                                                                      \
    auto fact = vpm.add_factory< interface, impl >( plugin );            \
    fact->add_attribute( kvpf::PLUGIN_NAME, plugin )                     \
      .add_attribute( kvpf::PLUGIN_MODULE_NAME, module_name )            \
      .add_attribute( kvpf::PLUGIN_DESCRIPTION, blurb );                 \
  }

  VIAME_REGISTER_IMPORTED(
    kv::algo::handle_descriptor_request,
    viame::core::handle_descriptor_request_core,
    "core", "Handle a descriptor request by running a detector and "
            "a descriptor computer over the requested imagery" )

  VIAME_REGISTER_IMPORTED(
    kv::algo::read_track_descriptor_set, core::read_track_descriptor_set_csv,
    "csv", "Read VIAME track descriptors from CSV" )
  VIAME_REGISTER_IMPORTED(
    kv::algo::write_track_descriptor_set, core::write_track_descriptor_set_csv,
    "csv", "Write VIAME track descriptors to CSV" )

#undef VIAME_REGISTER_IMPORTED

  // From the `core` plugin in P2-T06.
  register_algorithm< kv::algo::compute_track_descriptors,
    average_track_descriptors >( vpm, module_name );
  register_algorithm< kv::algo::query_track_descriptor_set,
    query_track_descriptor_set_csv >( vpm, module_name );

  vpm.mark_module_as_loaded( module_name );
}

} // end namespace viame
