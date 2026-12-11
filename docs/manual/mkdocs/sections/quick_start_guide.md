# Quick-Start Guide

VIAME (Video and Image Analytics for Multiple Environments) is a do-it-yourself AI system for analyzing imagery and video, primarily targeting marine species analytics but also useful as a general computer vision toolkit.

## Important Links

<div class="link-list" markdown>

- **Main website:** <https://www.viametoolkit.org/>
- **Public Web Instance:** <https://viame.kitware.com>
- **Manual:** [https://viame.github.io/VIAME/](https://viame.github.io/VIAME/)
- **GitHub:** <https://github.com/VIAME/VIAME>
- **Bug reporting:** <https://github.com/VIAME/VIAME/issues><br><https://github.com/Kitware/DIVE/issues>
- **Additional Discussion:** <https://discourse.kitware.com/c/viame-dive>
- **Tutorial videos:** <https://www.youtube.com/channel/UCpfxPoR5cNyQFLmqlrxyKJw>
- **Additional Help Contact:** <viame-web@kitware.com>

</div>

There are 5 types of documentation: this quick-start guide, tutorial videos, user forums, example readmes, and the full manual. Installers (pre-built binaries), docker images, and source code are hosted on GitHub. Pre-built binaries are for users, while the source code and build instructions are for developers.

## VIAME Flavors

VIAME comes in a few different interfaces with slightly different capabilities. Not listed in this document thoroughly are programming APIs for developers.

### DIVE -- Web and Desktop Annotator

<p align="center">
<img src="../_static/images/quickstart_dive_annotator.jpg" alt="Dive annotator" width="45%">
<img src="../_static/images/quickstart_dive_dataset_list.png" alt="Dive dataset list" width="45%">
</p>

Originally created as the VIAME-Web interface (with a public server hosted at <https://viame.kitware.com>), a desktop version of this web annotator and model trainer is also available in both Windows .msi installers and .zip release formats.

This tool is currently the most general purpose annotator, and supports polygons, lines, points, or boxes, and can train models over multiple videos or image sequences using standard models. See the [DIVE interface](https://viame.github.io/VIAME/sections/dive/index.html) pages for how to use it, and [user interfaces](https://viame.github.io/VIAME/sections/user_interfaces.html) for the ways of launching it.

### Project Files

Project files are a collection of scripts targeting either groups of images or videos. They are documented on the [project folders](https://viame.github.io/VIAME/sections/project_folders.html) page. Project files are also used to launch some of the annotation GUIs in the desktop version of the software, or to train models across multiple sequences headless (without a GUI) to prevent the GUI from using any system resources while training, e.g. VRAM, reserving more for the training process.

### Example Folders

In the "examples" folder of a VIAME install are a series of standalone .bat (Windows) or .sh (Linux) launchers broken down based on functionality covering all aspects of the system. See [scripts and example folders](https://viame.github.io/VIAME/sections/examples_overview.html) for what each folder contains.

### Command Line Interface

Everything VIAME does can be run from a terminal through the `viame` command, which suits batch processing, scripted workflows and machines without a display. See the [command line interface](https://viame.github.io/VIAME/sections/command_line_interface.html) page for its commands.

### Deprecated Interfaces

Three older desktop tools remain in the installers for a few specialized cases, but are no longer developed now that DIVE covers what they do:

- **VIEW:** the original C++ annotator for boxes and polygons, still quick on very high resolution imagery, see [VIEW interface](https://viame.github.io/VIAME/sections/view_interface.html)
- **SEARCH:** standalone image and video search, refined by feedback on the results, replaced by the Query page of DIVE, see [video and image search](https://viame.github.io/VIAME/sections/search_and_rapid_model_generation.html)
- **SEAL:** box annotation across 2 to 4 camera views side by side

## Capabilities Breakdown

<p class="cap-legend"><span class="y">Y</span> Supported <span class="p">P</span> Partial <span class="n">N</span> Not supported</p>

<table class="cap-table">
<thead><tr><th>Feature</th><th>Examples</th><th>Project Files</th><th>Command Line</th><th>DIVE Desktop</th><th>DIVE Web</th></tr></thead>
<tbody>
<tr class="group"><th colspan="6">Platform</th></tr>
<tr><th>Included in the desktop installers</th><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="n">N</td></tr>
<tr><th>Runs in a web browser from a remote server</th><td class="n">N</td><td class="n">N</td><td class="n">N</td><td class="n">N</td><td class="y">Y</td></tr>
<tr><th>Runs without a display, for batch scripts</th><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="n">N</td><td class="p">P¹</td></tr>
<tr><th>Docker images provided</th><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="n">N</td><td class="y">Y</td></tr>
<tr class="group"><th colspan="6">Annotation</th></tr>
<tr><th>Boxes, polygons, keypoints and lines</th><td class="p">P²</td><td class="p">P²</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Point-click segmentation</th><td class="n">N</td><td class="n">N</td><td class="n">N</td><td class="y">Y</td><td class="p">P³</td></tr>
<tr><th>Multi-camera and stereo annotation</th><td class="n">N</td><td class="n">N</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Tiled large images (GeoTIFF)</th><td class="n">N</td><td class="n">N</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Review grid across datasets</th><td class="n">N</td><td class="n">N</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr class="group"><th colspan="6">Processing</th></tr>
<tr><th>Detection and tracking pipelines</th><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Stereo measurement pipelines</th><td class="y">Y</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Interactive stereo measurement</th><td class="n">N</td><td class="n">N</td><td class="n">N</td><td class="y">Y</td><td class="p">P³</td></tr>
<tr><th>Image and video search with refinement</th><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="p">P⁴</td></tr>
<tr><th>Text query</th><td class="y">Y</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td><td class="p">P⁷</td></tr>
<tr><th>Image enhancement output</th><td class="y">Y</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Registration and mosaicing</th><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="p">P⁵</td><td class="p">P⁵</td></tr>
<tr><th>Scoring and evaluation</th><td class="y">Y</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Annotation format conversion</th><td class="y">Y</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr class="group"><th colspan="6">Training</th></tr>
<tr><th>Detector training over multiple sequences</th><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Frame classifier training</th><td class="y">Y</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Tracker training</th><td class="y">Y</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td><td class="y">Y</td></tr>
<tr><th>Add-on model pack downloads</th><td class="n">N</td><td class="n">N</td><td class="y">Y</td><td class="y">Y</td><td class="p">P⁶</td></tr>
</tbody>
</table>

<p class="cap-notes">¹ Through the REST API<br>² Launches DIVE<br>³ Smaller models, run in the browser<br>⁴ Image queries only, models cannot be saved<br>⁵ Registration only, no mosaic output<br>⁶ Server administrators only<br>⁷ As pipelines, when the server has the add-on or an Ollama server</p>

## GPU vs CPU Installations

VIAME is designed to run on 8 Gb+ VRAM NVIDIA Graphics cards (1 or more), but:

- Many algorithms can run with less and a generic 4 Gb patch is available on the install page
- Also depends on if talking about just inference (pre-trained model running, uses less) or training
- This is just for algorithms and processing pipelines; annotation GUIs can be run on CPU
- The GPU and CPU installers are both listed in [installing VIAME from binaries](https://viame.github.io/VIAME/sections/installing_from_binaries.html)

Additionally:

- Some algorithms are meant to run on CPU (motion tracker, baseline pixel classification)
- Some algorithms are meant to run on GPU, but can run on CPU (deep frame classification)
- Some are designed for GPU, and can run on but take forever on CPU (most deep CNN detectors, many deep learning training routines)

### How do I know if I have a GPU?

<p align="center">
<img src="../_static/images/quickstart_device_manager_gpu.png" alt="Device manager gpu" width="60%">
</p>

On Windows, look in Device Manager. Sometimes computers have more than one card (one embedded on the motherboard, then a 2nd in a plugin slot). Next, search for the card to know its specifications. On Linux, many terminal commands can tell you which GPU you have (e.g. `nvidia-smi`, `lspci | grep -i nvidia`).

## Types of Annotation and Detection Models

There are four main types of annotations and detection models:

<table>
<colgroup>
<col style="width: 50%" />
<col style="width: 50%" />
</colgroup>
<tbody>
<tr>
<td><p><img src="../_static/images/quickstart_annotation_box_level.jpg" alt="Annotation box level" width="100%"></p>
<p><strong>Box-Level:</strong> A bounding box around the object of interest.</p></td>
<td><p><img src="../_static/images/quickstart_annotation_frame_level.jpg" alt="Annotation frame level" width="100%"></p>
<p><strong>Frame-Level:</strong> The entire frame is classified (e.g. the whole image has a label).</p></td>
</tr>
<tr>
<td><p><img src="../_static/images/quickstart_annotation_pixel_level.jpg" alt="Annotation pixel level" width="100%"></p>
<p><strong>Pixel-Level:</strong> Pixel masks or polygons tracing the exact outline of objects.</p></td>
<td><p><img src="../_static/images/quickstart_annotation_keypoints.jpg" alt="Annotation keypoints" width="100%"></p>
<p><strong>Keypoints:</strong> Specific points of interest on objects (e.g. head, tail).</p></td>
</tr>
</tbody>
</table>

Each type has a page of its own, see [object detection](https://viame.github.io/VIAME/sections/object_detection.html), [frame level classification](https://viame.github.io/VIAME/sections/frame_level_classification.html) and [scene segmentation](https://viame.github.io/VIAME/sections/scene_segmentation.html), alongside [detector training](https://viame.github.io/VIAME/sections/object_detector_training.html) for training models of each.

### Detections vs Tracks

Detections and tracks are synonymous across examples and user interfaces. A track is a (temporal) sequence of single-frame detections, but a detection can also be viewed as a track with just a single state. See [object tracking](https://viame.github.io/VIAME/sections/object_tracking.html) for the tracking pipelines.

<table>
<colgroup>
<col style="width: 50%" />
<col style="width: 50%" />
</colgroup>
<tbody>
<tr>
<td><p><img src="../_static/images/quickstart_detection_example.jpg" alt="Detection example" width="100%"></p>
<p>Detection</p></td>
<td><p><img src="../_static/images/quickstart_track_example.jpg" alt="Track example" width="100%"></p>
<p>Track</p></td>
</tr>
</tbody>
</table>

## Annotation Formats

For details on annotation file formats, see the [Detection File Formats](https://viame.github.io/VIAME/sections/detection_file_formats.html) section.

**VIAME-CSV** is the primary input/output format supported by default, with a single line for either each detection, or each detection state in a track. It has 9 required fields comma separated, with optional additional columns for keypoints, attributes, polygons, and masks.

**COCO JSON** adaptation is also supported by some GUIs, with added track support.

### Annotation Best Practices

<p align="center">
<img src="../_static/images/quickstart_annotation_best_practices.jpg" alt="Annotation best practices" width="80%">
<img src="../_static/images/quickstart_annotation_gui_example.jpg" alt="Annotation gui example" width="80%">
</p>

When creating bounding box annotations:

- The goal is for the center of bounding box to remain over the center of the tracked object without clipping too many extremity pixels
- Attempt to avoid dramatic box size changes that aren't associated with an object's movement or overly large boxes
- Need to consider efficiency (time) vs quality tradeoffs when deciding to do boxes vs pixel masks, box quality, keypoints + boxes, etc.

The [DIVE annotation quickstart](https://viame.github.io/VIAME/sections/dive/Annotation-QuickStart.html) covers drawing each of these in the interface.

## Model Generation Workflows

There are several routes from raw imagery to a working model, from annotating everything by hand to searching by text or example. See [model generation workflows](https://viame.github.io/VIAME/sections/model_generation_workflows.html) for the steps of each and how they compare.
