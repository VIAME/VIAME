// This file is part of KWIVER, and is distributed under the
// OSI-approved BSD 3-Clause License. See top-level LICENSE file or
// https://github.com/Kitware/kwiver/blob/master/LICENSE for details.

/// \file
/// \brief Interface for write_track_descriptor_set_csv

#ifndef VIAME_WRITE_TRACK_DESCRIPTOR_SET_CSV_H
#define VIAME_WRITE_TRACK_DESCRIPTOR_SET_CSV_H

#include "viame_descriptors_export.h"

#include <viame/algorithm_framework/algo/write_track_descriptor_set.h>

#include <memory>

namespace viame {

namespace core {

class VIAME_DESCRIPTORS_EXPORT write_track_descriptor_set_csv
  : public viame::algo::write_track_descriptor_set
{
public:
  PLUGGABLE_IMPL(
    write_track_descriptor_set_csv,
    "Track descriptor set csv writer.",
    PARAM_DEFAULT( write_raw_descriptor, bool, "write_raw_descriptor", true ),
    PARAM_DEFAULT( write_world_loc, bool, "write_world_loc", false )
  )

  virtual ~write_track_descriptor_set_csv();

  virtual bool check_configuration( viame::config_block_sptr config ) const;

  virtual void write_set(
    const viame::track_descriptor_set_sptr set,
    const std::string& source_id ) override;

private:
  void initialize() override;

  class priv;
  KWIVER_UNIQUE_PTR( priv, d );
};

} // namespace core

}     // end namespace

#endif // VIAME_WRITE_TRACK_DESCRIPTOR_SET_CSV_H
