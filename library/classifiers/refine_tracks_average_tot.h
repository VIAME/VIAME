/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#ifndef VIAME_CLASSIFIERS_REFINE_TRACKS_AVERAGE_TOT_H
#define VIAME_CLASSIFIERS_REFINE_TRACKS_AVERAGE_TOT_H

#include "viame_classifiers_export.h"

#include <viame/algorithm_framework/algo/refine_tracks.h>
#include <viame/algorithm_framework/plugin/pluggable_macro_magic.h>

#include <map>

namespace viame {

// -----------------------------------------------------------------------------
/**
 * \class refine_tracks_average_tot
 *
 * \brief Replaces each track state's classification with a track-wide average
 *
 * Computed in finalize() and emitted as one trailing batch, which supersedes
 * the per-frame sets refine() passes through since writers keep the last
 * version of each track id.
 */
class VIAME_CLASSIFIERS_EXPORT refine_tracks_average_tot
  : public viame::algo::refine_tracks
{
public:
  PLUGGABLE_IMPL_NAMED(
    refine_tracks_average_tot, "average_tot",
    "Replaces the classification on every state of a track with an average "
    "computed over the whole track.\n\n"
    "Mirrors the tot_option parameter of the viame_csv track writer, applied "
    "before the writer so that all output formats agree.",
    PARAM_DEFAULT(
      tot_option, std::string,
      "Track object type option: detection, average, weighted_average, "
      "weighted_average_scaled_by_conf. 'detection' disables averaging.",
      "weighted_average" ),
    PARAM_DEFAULT(
      tot_ignore_class, std::string,
      "Class name to ignore when computing the track object type average",
      "" ),
    PARAM_DEFAULT(
      tot_score_power, double,
      "Class scores are raised to this power before they are summed over the "
      "track. Above 1 favours boxes the classifier is sure of.",
      1.0 )
  )

  virtual ~refine_tracks_average_tot() = default;

  virtual bool check_configuration(
    viame::config_block_sptr config ) const;

  /// Record the frame's tracks and pass them through unmodified
  virtual viame::object_track_set_sptr
  refine( viame::timestamp ts,
          viame::image_container_sptr image_data,
          viame::object_track_set_sptr tracks ) const;

  /// Emit every accumulated track with its averaged classification applied
  virtual viame::object_track_set_sptr
  finalize() const;

private:
  void set_configuration_internal(
    viame::config_block_sptr config ) override;

  /// Latest version of each track seen, keyed by track id
  mutable std::map< viame::track_id_t,
                    viame::track_sptr > m_tracks;
};

} // end namespace

#endif // VIAME_CLASSIFIERS_REFINE_TRACKS_AVERAGE_TOT_H
