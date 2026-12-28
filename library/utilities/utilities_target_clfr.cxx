/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief Shared classification averaging implementation
 */

#include "utilities_target_clfr.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace viame
{

namespace core
{

kv::detected_object_type_sptr
compute_average_classification(
  const std::vector< kv::detected_object_sptr >& detections,
  bool weighted,
  bool scale_by_conf,
  const std::string& ignore_class,
  double score_power )
{
  std::map< std::string, double > class_sum;
  double ignore_sum = 0.0;

  double weighted_mass = 0.0;
  double weighted_non_ignore_mass = 0.0;
  double weighted_ignore_mass = 0.0;

  double conf_sum = 0.0;
  unsigned conf_count = 0;

  for( const auto& det : detections )
  {
    if( !det || !det->type() )
      continue;

    const auto& dot = det->type();
    double weight = weighted ? det->confidence() : 1.0;

    if( scale_by_conf )
    {
      conf_sum += det->confidence();
      conf_count += 1;
    }

    bool is_ignore = ( !ignore_class.empty() &&
                       dot->class_names().size() == 1 &&
                       dot->class_names()[0] == ignore_class );

    if( is_ignore )
    {
      ignore_sum += dot->score( ignore_class ) * weight;
      weighted_ignore_mass += weight;
    }
    else
    {
      // Ignored class mass is excluded from mixed distributions as well
      for( const auto& name : dot->class_names() )
      {
        if( !ignore_class.empty() && name == ignore_class )
        {
          continue;
        }
        // A power above 1 lets confident boxes outvote many unsure ones
        const double score = dot->score( name );
        class_sum[name] += weight *
          ( score_power == 1.0 ? score : std::pow( score, score_power ) );
      }
      weighted_non_ignore_mass += weight;
    }

    weighted_mass += weight;
  }

  // Confidence scaling factor: 0.1 + 0.9 * avg_confidence
  double prob_scale_factor = 1.0;

  if( scale_by_conf && conf_count > 0 )
  {
    prob_scale_factor = 0.1 + 0.9 * ( conf_sum / conf_count );
  }

  // Normalization depends on which classes are present
  if( weighted_mass > 0.0 && weighted_ignore_mass == 0.0 )
  {
    // No ignored detections — normalize by total mass
    prob_scale_factor /= weighted_mass;
  }
  else if( weighted_ignore_mass > 0.0 && weighted_non_ignore_mass > 0.0 )
  {
    // Mix of both — normalize by non-ignore mass, exclude ignore class
    prob_scale_factor /= weighted_non_ignore_mass;
  }
  else if( weighted_ignore_mass > 0.0 )
  {
    // Only ignore class — include it in output
    class_sum[ignore_class] = ignore_sum;
    prob_scale_factor /= weighted_ignore_mass;
  }

  if( class_sum.empty() )
    return kv::detected_object_type_sptr();

  std::vector< std::string > names;
  std::vector< double > scores;
  names.reserve( class_sum.size() );
  scores.reserve( class_sum.size() );

  for( const auto& entry : class_sum )
  {
    names.push_back( entry.first );
    scores.push_back( prob_scale_factor * entry.second );
  }

  return std::make_shared< kv::detected_object_type >( names, scores );
}

std::vector< std::string >
ranked_class_names( const kv::detected_object_type_sptr& dot,
                    unsigned top_n )
{
  if( !dot )
  {
    return std::vector< std::string >();
  }

  // Class-map keys are interned string pointers. Sorting only by score makes
  // ties depend on allocations and module import order, including the last
  // class admitted by a top-N cutoff. Use names to break exact score ties.
  std::vector< std::pair< const std::string*, double > > ranked;
  for( auto const& entry : *dot )
  {
    // Retain class_names()' default threshold (strictly positive scores).
    if( entry.second >= kv::detected_object_type::INVALID_SCORE ||
        std::isnan( entry.second ) )
    {
      ranked.emplace_back( entry.first, entry.second );
    }
  }
  std::sort( ranked.begin(), ranked.end(),
    []( auto const& a, auto const& b )
    {
      const bool a_nan = std::isnan( a.second );
      const bool b_nan = std::isnan( b.second );
      if( a_nan != b_nan )
      {
        return !a_nan;
      }
      if( !a_nan && a.second != b.second )
      {
        return a.second > b.second;
      }
      return *a.first < *b.first;
    } );
  if( top_n && ranked.size() > top_n )
  {
    ranked.resize( top_n );
  }
  std::vector< std::string > names;
  names.reserve( ranked.size() );
  for( auto const& entry : ranked )
  {
    names.push_back( *entry.first );
  }
  return names;
}

} // end namespace core

} // end namespace viame
