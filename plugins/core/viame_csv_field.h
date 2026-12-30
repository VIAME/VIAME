/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#ifndef VIAME_CORE_VIAME_CSV_FIELD_H
#define VIAME_CORE_VIAME_CSV_FIELD_H

#include <iomanip>
#include <sstream>
#include <string>

namespace viame {

inline std::string
escape_viame_csv_field( const std::string& value,
                        const std::string& delimiter = "," )
{
  if( value.find_first_of( "\"\r\n" ) == std::string::npos &&
      value.find_first_of( delimiter ) == std::string::npos )
  {
    return value;
  }

  // CSV uses the quote itself as the escape character.
  std::ostringstream field;
  field << std::quoted( value, '"', '"' );
  return field.str();
}

} // namespace viame

#endif
