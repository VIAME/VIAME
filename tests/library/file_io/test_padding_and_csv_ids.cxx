/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include <gtest/gtest.h>

#include <image_kernels/windowed_utils.h>
#include <viame/file_io/write_detected_object_set_viame_csv.h>

#include <viame/core_types/detected_object_set.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace kv = viame;

// ----------------------------------------------------------------------------
// The padding loop had its three strides rotated, so it scrambled the image
// and wrote past the end of the buffer.
TEST( windowed_utils, black_pad_keeps_the_pixels )
{
  kv::image_of< uint8_t > src( 8, 5, 3 );
  for( size_t c = 0; c < 3; ++c )
    for( size_t j = 0; j < 5; ++j )
      for( size_t i = 0; i < 8; ++i )
        src( i, j, c ) = static_cast< uint8_t >( 1 + i + 10 * j + 60 * c );

  double scale = 0.0;
  kv::image_of< uint8_t > out(
    viame::scale_image_maintaining_ar( src, 12, 9, true, scale ) );

  ASSERT_EQ( out.width(), 12u );
  ASSERT_EQ( out.height(), 9u );
  EXPECT_DOUBLE_EQ( scale, 1.0 );

  for( size_t c = 0; c < 3; ++c )
    for( size_t j = 0; j < 9; ++j )
      for( size_t i = 0; i < 12; ++i )
        ASSERT_EQ( out( i, j, c ),
                   ( i < 8 && j < 5 ) ? src( i, j, c ) : uint8_t( 0 ) )
          << i << " " << j << " " << c;
}

// ----------------------------------------------------------------------------
// Two writers shared one counter, so a stereo pipeline's ids depended on the
// order its threads ran in.
TEST( write_detected_object_set_viame_csv, ids_are_counted_per_writer )
{
  auto const set = std::make_shared< kv::detected_object_set >();
  set->add( std::make_shared< kv::detected_object >(
    kv::bounding_box_d( 1, 2, 3, 4 ), 0.5 ) );

  std::vector< std::string > paths;
  {
    viame::write_detected_object_set_viame_csv writers[2];
    for( int w = 0; w < 2; ++w )
    {
      paths.push_back( ( fs::temp_directory_path() /
        ( "viame_csv_ids_" + std::to_string( w ) + ".csv" ) ).string() );
      writers[w].open( paths.back() );
    }
    for( int frame = 0; frame < 3; ++frame )
      for( auto& writer : writers )
        writer.write_set( set, "a.png" );
  }

  for( auto const& path : paths )
  {
    std::ifstream file( path );
    std::string line, ids;
    while( std::getline( file, line ) )
    {
      if( !line.empty() && line[0] != '#' )
      {
        ids += line.substr( 0, line.find( ',' ) ) + " ";
      }
    }
    EXPECT_EQ( ids, "0 1 2 " ) << path;
    file.close();
    fs::remove( path );
  }
}
