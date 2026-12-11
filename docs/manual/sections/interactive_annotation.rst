======================
Interactive Annotation
======================

VIAME and DIVE have three tools that cut down on drawing annotations by hand. Each is
summarized briefly below. The first two have their own pages next in this manual, and
point-based segmentation is covered in full here.

.. list-table::
   :header-rows: 1

   * - Tool
     - Starts from
     - Gives
     - Needs
     - Details
   * - Search by image/video example
     - An example image, a frame of a video, or an existing annotation
     - The most similar objects across many datasets, and a quick model trained from
       your feedback
     - A search index, built on the Query page of DIVE or from the command line
     - `Video and image query-based search
       <https://viame.github.io/VIAME/sections/search_and_rapid_model_generation.html>`__
   * - Text queries
     - A description in words, such as "fish" or "sea turtle"
     - Boxes, masks and tracks for every matching object in a dataset
     - The SAM3 add-on, or a vision-language model served by Ollama
     - `Text query and VLM
       <https://viame.github.io/VIAME/sections/text_query_and_vlm.html>`__
   * - Point-based segmentation
     - A few clicks on one object
     - An outline (mask) of that object
     - Nothing extra; better models with the SAM2 or SAM3 add-on
     - `Point-Based Segmentation`_

They work well together. A text query or an image or video search gives a first set of annotations
quickly, point-based segmentation tidies up the outlines that need it, and the corrected
annotations can then train a detector. See `model generation workflows
<https://viame.github.io/VIAME/sections/model_generation_workflows.html>`__ for how
these fit into a project.

********************************
Search by Image or Video Example
********************************

.. image:: ../_static/images/DIVE-Query-Index.jpg
   :alt: The Index view of the DIVE Desktop Query page with two datasets ready to index
   :width: 70%
   :align: center

Search by example finds objects that look like one you show it. The datasets to search are first indexed, on the **Query** page of DIVE Desktop or from
the command line with ``viame index``. A query then starts from an
image, a frame of a video, or an annotation already in a dataset, and returns the most
similar objects as a grid. Marking results as correct or incorrect re-ranks them, and
the refined result can be saved as a model, which runs like any other detector, or as
annotations. DIVE Web searches and refines, but saving models and annotations needs DIVE
Desktop or the command line.

See `video and image query-based search
<https://viame.github.io/VIAME/sections/search_and_rapid_model_generation.html>`__ for
indexing, the kinds of query, and running search from the command line.

************
Text Queries
************

.. image:: ../_static/images/Text-Query-Result1.jpg
   :alt: Results of a SAM3 text query
   :width: 70%
   :align: center

A text query finds every object matching a description in words, with no index, examples
or annotations needed first. SAM3 takes short names, such as "fish, crab", and returns
outlines and tracks. A vision-language model takes longer descriptions and returns
boxes. In DIVE Desktop, a query is run from the Text Query button in the annotation
viewer, or across many datasets from the Text mode of the Query page. On DIVE Desktop
and DIVE Web alike, the text query pipelines are under **Run Pipeline** → **Utilities**,
such as ``text query sam3 tracking``.

See `text query and VLM
<https://viame.github.io/VIAME/sections/text_query_and_vlm.html>`__ for what each method
needs, how to word a query, and the command line.

************************
Point-Based Segmentation
************************

.. image:: ../_static/images/Point-Segmentation.jpg
   :alt: Point-based interactive segmentation
   :width: 70%
   :align: center

*The user clicks foreground (green) and background (red) points, and DIVE outlines the
object.*

Point-based segmentation outlines one object from a few clicks, in place of placing
every vertex of a polygon by hand. In DIVE, select or create an annotation, enter edit
mode, and click **Segment** in the editing bar or press S. A left click adds a point on
the object, a Shift+click or middle click adds a point to exclude, and a right click or
Enter keeps the outline. The `DIVE interactive annotation
<https://viame.github.io/VIAME/sections/dive/Interactive-Annotation.html>`__ page
describes the controls in full, including segmenting new boxes automatically.

**Which model does the segmenting.** DIVE Desktop runs the segmentation through VIAME
and picks the best model installed:

- **SAM2**, when the SAM2 add-on is installed. Meta's Segment Anything Model 2 gives
  much better outlines than watershed, especially around complex boundaries, and needs a
  GPU.
- **SAM3**, when the SAM3 add-on is installed and SAM2 is not. SAM3 also provides the
  text queries described above, and needs a GPU.
- **Watershed** otherwise. OpenCV's watershed algorithm needs no GPU or add-on, and
  works best on objects with clear colour boundaries.

Add-ons are installed from the **Add-Ons** tab of DIVE Desktop, or as described on the
`VIAME Add-Ons wiki <https://github.com/VIAME/VIAME/wiki/Installing-Add-Ons>`__. DIVE
Web needs no add-on: it runs SAM2.1 Tiny (the default) or SAM2.1 Small in the browser,
chosen under **Segmentation model** in the track settings.

Running the Segmentation Service from the Command Line
======================================================

DIVE Desktop starts the segmentation service itself. To start it outside DIVE, for
scripting or for use from other tools, give it one of the
``interactive_segmenter_*.conf`` files from ``configs/pipelines``:

.. code-block:: bash

   source /path/to/VIAME/install/setup_viame.sh
   python -m viame.core.interactive_segmentation \
     --config configs/pipelines/interactive_segmenter_watershed.conf

``interactive_segmenter_sam2.conf`` and ``interactive_segmenter_sam3.conf`` are added by
the SAM2 and SAM3 add-ons.
