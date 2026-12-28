/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include <gtest/gtest.h>

#include "iqr_session_adaboost.h"
#include "optimize_stereo_cameras.h"
#include "random_hue_shift.h"
#include "warp_image_ocv.h"

#include <arrows/ocv/image_container.h>

#include <vital/types/camera_map.h>
#include <vital/types/camera_perspective.h>
#include <vital/types/feature_track_set.h>
#include <vital/types/landmark_map.h>

#include <opencv2/calib3d.hpp>

#include <cmath>
#include <set>

namespace kv = kwiver::vital;
namespace ocv = kwiver::arrows::ocv;

namespace {

kv::image_container_sptr
wrap( cv::Mat const& mat )
{
  return std::make_shared< ocv::image_container >(
    mat, ocv::image_container::BGR_COLOR );
}

cv::Mat
unwrap( kv::image_container_sptr const& image )
{
  return ocv::image_container::vital_to_ocv(
    image->get_image(), ocv::image_container::BGR_COLOR );
}

} // namespace

// ----------------------------------------------------------------------------
// "1.0 - weights" only applied to the first channel
TEST( warp_image_ocv, alpha_blends_every_channel )
{
  viame::warp_image_ocv warper;
  auto const out = unwrap( warper.warp(
    wrap( cv::Mat( 8, 8, CV_8UC3, cv::Scalar::all( 200 ) ) ),
    wrap( cv::Mat( 8, 8, CV_8UC3, cv::Scalar::all( 100 ) ) ),
    std::make_shared< kv::homography_< double > >(),
    wrap( cv::Mat( 8, 8, CV_8UC1, cv::Scalar( 51 ) ) ) ) ); // 20 percent

  auto const pixel = out.at< cv::Vec3b >( 4, 4 );
  for( int c = 0; c < 3; ++c )
  {
    EXPECT_NEAR( pixel[c], 120, 1 ) << c;
  }
}

// ----------------------------------------------------------------------------
// This threw whenever the random trigger fired
TEST( random_hue_shift, leaves_greyscale_alone )
{
  viame::random_hue_shift shifter;
  auto config = shifter.get_configuration();
  config->set_value( "trigger_percent", 1.0 );
  shifter.set_configuration( config );

  cv::Mat const grey( 8, 8, CV_8UC1, cv::Scalar( 77 ) );
  EXPECT_EQ( cv::norm( unwrap( shifter.filter( wrap( grey ) ) ), grey ), 0.0 );
}

// ----------------------------------------------------------------------------
// The default 7 by 5 board has an odd number of corners, and was refused
TEST( optimize_stereo_cameras, calibrates_an_odd_corner_count )
{
  int const columns = 7, rows = 5;
  double const focal[2] = { 600.0, 610.0 };

  std::vector< cv::Point3d > board;
  for( int y = 0; y < rows; ++y )
    for( int x = 0; x < columns; ++x )
      board.emplace_back( x * 30.0, y * 30.0, 0.0 );

  std::vector< kv::track_sptr > tracks;
  kv::landmark_map::map_landmark_t landmarks;
  for( size_t i = 0; i < 2 * board.size(); ++i )
  {
    auto const& p = board[ i % board.size() ];
    tracks.push_back( kv::track::create() );
    tracks.back()->set_id( i );
    landmarks[i] =
      std::make_shared< kv::landmark_d >( kv::vector_3d( p.x, p.y, p.z ) );
  }

  for( int view = 0; view < 12; ++view )
  {
    cv::Vec3d const r1( 0.35 * std::sin( view * 1.1 ),
                        0.35 * std::cos( view * 0.9 ),
                        0.10 * std::sin( view * 0.5 ) );
    cv::Vec3d const t1( -90.0 + 18.0 * std::sin( view * 0.8 ),
                        -60.0 + 14.0 * std::cos( view * 0.7 ),
                        470.0 + 55.0 * std::sin( view * 0.6 ) );
    cv::Vec3d r2, t2;
    cv::composeRT( r1, t1, cv::Vec3d( 0.004, -0.02, 0.001 ),
                   cv::Vec3d( -40.0, 2.0, 5.0 ), r2, t2 );

    for( int camera = 0; camera < 2; ++camera )
    {
      cv::Matx33d const k( focal[camera], 0, 319.5,
                           0, focal[camera], 239.5, 0, 0, 1 );
      std::vector< cv::Point2d > points;
      cv::projectPoints( board, camera ? r2 : r1, camera ? t2 : t1, k,
                         cv::noArray(), points );
      for( size_t i = 0; i < points.size(); ++i )
      {
        tracks[ camera * board.size() + i ]->append(
          std::make_shared< kv::feature_track_state >(
            view, std::make_shared< kv::feature_d >(
              kv::vector_2d( points[i].x, points[i].y ) ), nullptr ) );
      }
    }
  }

  viame::optimize_stereo_cameras optimizer;
  auto config = optimizer.get_configuration();
  config->set_value( "image_width", 640 );
  config->set_value( "image_height", 480 );
  optimizer.set_configuration( config );

  kv::camera_map::map_camera_t cameras;
  cameras[0] = std::make_shared< kv::simple_camera_perspective >();
  cameras[1] = std::make_shared< kv::simple_camera_perspective >();
  kv::camera_map_sptr rig = std::make_shared< kv::simple_camera_map >( cameras );

  optimizer.optimize( rig, std::make_shared< kv::feature_track_set >( tracks ),
                      std::make_shared< kv::simple_landmark_map >( landmarks ) );

  auto const fitted = rig->cameras();
  for( int camera = 0; camera < 2; ++camera )
  {
    auto const perspective =
      std::dynamic_pointer_cast< kv::camera_perspective >( fitted.at( camera ) );
    ASSERT_TRUE( perspective );
    EXPECT_NEAR( perspective->intrinsics()->focal_length(),
                 focal[camera], 6.0 );
  }
}

// ----------------------------------------------------------------------------
namespace {

struct trainable_session : viame::iqr::iqr_session_adaboost
{
  trainable_session() : iqr_session_adaboost( 10 ) {}

  bool fit( cv::RNG& rng )
  {
    std::vector< viame::iqr::descriptor_element > negatives;
    for( int i = 0; i < 60; ++i )
    {
      viame::iqr::descriptor_element positive, negative;
      positive.uid = "p" + std::to_string( i );
      negative.uid = "n" + std::to_string( i );
      for( int d = 0; d < 8; ++d )
      {
        positive.vector.push_back( rng.gaussian( 1.0 ) + 0.5 );
        negative.vector.push_back( rng.gaussian( 1.0 ) - 0.5 );
      }
      m_positive_descriptors[ positive.uid ] = positive;
      negatives.push_back( negative );
    }
    return train_model( negatives );
  }
};

} // namespace

// Every descriptor used to get one of two scores, so nothing was ranked
TEST( iqr_session_adaboost, scores_rank_the_descriptors )
{
  cv::RNG rng( 5 );
  trainable_session session;
  ASSERT_TRUE( session.fit( rng ) );

  std::set< double > scores;
  for( int i = 0; i < 40; ++i )
  {
    std::vector< double > probe;
    for( int d = 0; d < 8; ++d )
    {
      probe.push_back( rng.gaussian( 1.0 ) );
    }
    scores.insert( session.predict_score( probe ) );
  }
  EXPECT_GT( scores.size(), 20u );
  EXPECT_GT( session.predict_score( std::vector< double >( 8, 1.5 ) ),
             session.predict_score( std::vector< double >( 8, -1.5 ) ) );
}
