# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

import os
import sys
import unittest

PLUGIN_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "plugins", "vertex-ai")
)
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)

from process_handler import ProcessHandler


class TestOutputFormat(unittest.TestCase):

    def test_request_overrides_container_default(self):
        resolve = ProcessHandler._resolve_output_type
        self.assertEqual(resolve({"output_format": "viame_csv"}, "coco"), "viame_csv")

    def test_missing_or_empty_uses_container_default(self):
        resolve = ProcessHandler._resolve_output_type
        self.assertEqual(resolve({}, "viame_csv"), "viame_csv")
        self.assertEqual(resolve({"output_format": ""}, "kw18"), "kw18")

    def test_kwcoco_is_the_coco_writer(self):
        resolve = ProcessHandler._resolve_output_type
        self.assertEqual(resolve({"output_format": "kwcoco"}, "viame_csv"), "coco")
        self.assertEqual(resolve({}, "kwcoco"), "coco")


if __name__ == "__main__":
    unittest.main()
