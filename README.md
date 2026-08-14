# SAM 3 Image and Video Segmentation Interface

## Overview

This project implements a Python-based graphical interface for image and video
segmentation using SAM 3 (Segment Anything Model 3), developed by Meta AI.

The purpose of this project is to integrate the SAM 3 segmentation model into
a simple and accessible application that allows the user to select an image
or video and specify the object to be segmented using a natural-language
text prompt.

For example, the user can provide prompts such as:

- "person"
- "car"
- "hand"
- "needle"
- "surgical instrument"

The application then uses SAM 3 to identify the requested object and generate
a corresponding segmentation mask.
This project focuses on the integration and application of SAM 3 rather than
the development or modification of the underlying model architecture.

---

## Features

The application provides the following functionality:

- Image segmentation using text prompts.
- Video segmentation using text prompts.
- Interactive file selection through a graphical interface.
- Visualization of segmentation masks over the original image.
- Real-time visualization of processed video frames.
- Preservation of the original video resolution in the generated output.
- GPU acceleration through CUDA when available.
- Automatic selection of the computational device.
- Support for BF16 or FP16 computation depending on GPU capabilities.

---

## Methodology

The application follows a prompt-based segmentation workflow.

### 1. Model Initialization

The application first detects whether a CUDA-compatible GPU is available.
If CUDA is available, SAM 3 is loaded onto the GPU to accelerate inference.

The SAM 3 image model is initialized using the official model-building
interface provided by Meta:

```python
model = build_sam3_image_model(device=device)
processor = Sam3Processor(model) 
```

The processor is then used to prepare input images and apply text prompts.

### 2. Image Segmentation
For image segmentation, the user selects an image from the graphical
interface and provides a text description of the object of interest.

The image is loaded and converted to RGB format.

SAM 3 processes the image and receives the text prompt:


```python
state = processor.set_image(image)
output = processor.set_text_prompt(
    state=state,
    prompt=prompt)
```
The resulting segmentation masks are extracted from the model output.

When a valid mask is obtained, it is overlaid on the original image to
provide a visual representation of the segmented region.

The resulting visualization contains:

- The original image.
- The segmentation mask.
- The text prompt used for segmentation.


### 3. Video Segmentation

For video processing, the application reads the input video frame by frame
using OpenCV.

For each frame:

1. The frame is extracted from the video.
2. The frame is converted from BGR to RGB.
3. The frame is converted to a PIL image.
4. SAM 3 processes the image.
5. The text prompt is applied.
6. The first detected segmentation mask is extracted.
7. The mask is overlaid on the original frame.
8. The processed frame is written to the output video.

This allows the same text-based segmentation workflow to be applied to
individual frames of a video.

### 3. Visualization
For images, the segmentation mask is displayed using Matplotlib with
semi-transparent overlaying.

For videos, the segmented region is displayed using an OpenCV preview window.

The application also limits the preview width to 1280 pixels when necessary.
This only affects the visualization window; the processed video is saved
using its original resolution.