// This file is part of KWIVER, and is distributed under the
// OSI-approved BSD 3-Clause License. See top-level LICENSE file or
// https://github.com/Kitware/kwiver/blob/master/LICENSE for details.

/// \file
/// \brief Interface for read_track_descriptor_set_csv

#ifndef VIAME_READ_TRACK_DESCRIPTOR_SET_CSV_H
#define VIAME_READ_TRACK_DESCRIPTOR_SET_CSV_H

#include "viame_descriptors_export.h"

#include <viame/algorithm_framework/algo/algorithm.txx>
#include <viame/algorithm_framework/algo/read_track_descriptor_set.h>

namespace viame {

namespace core {

class VIAME_DESCRIPTORS_EXPORT read_track_descriptor_set_csv
  : public viame::algo::read_track_descriptor_set
{
public:
  PLUGGABLE_IMPL(
    read_track_descriptor_set_csv,
    "Track descriptor csv reader",
    PARAM_DEFAULT( batch_load, bool, "batch_load", true ),
    PARAM_DEFAULT( read_raw_descriptor, bool, "read_raw_descriptor", true ),
  )

  virtual ~read_track_descriptor_set_csv();

  virtual bool check_configuration( viame::config_block_sptr config ) const;

  virtual bool read_set( viame::track_descriptor_set_sptr& set );

private:
  void initialize() override;
  void new_stream() override;

  class priv;
  KWIVER_UNIQUE_PTR( priv, d );
};

} // namespace core

}     // end namespace

#endif // VIAME_READ_TRACK_DESCRIPTOR_SET_CSV_H
