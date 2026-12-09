# PixelLab

**An offline Python toolkit for learning classical digital image processing from first principles.**

![Python](https://img.shields.io/badge/Python-3.12.10-blue)
![Platform](https://img.shields.io/badge/Platform-Windows%2011-lightgrey)
![Status](https://img.shields.io/badge/Status-Planned-orange)

## Overview

PixelLab is a learning-oriented image-processing project built with Python and NumPy. Its purpose is to understand how digital images, pixel transformations, filters, edge detection and morphological operations work mathematically, before moving into computer vision and artificial intelligence.

The project emphasizes independent implementation, modular software design and algorithm verification rather than relying on ready-made image-processing functions.

**Current status:** V1 requirements are defined. Implementation and testing are not yet verified. The features below describe the planned release.

## V1 Features

| Category | Planned functionality |
| --- | --- |
| Image I/O | Load, preview and save PNG and JPEG images; inspect dimensions, channels and data type |
| Pixel transformations | Grayscale, negative, brightness and contrast |
| Spatial filtering | Convolution, mean filter, Gaussian blur, median filter and sharpening |
| Image analysis | Binary thresholding and intensity histograms |
| Edge detection | Sobel and Laplacian operators |
| Morphology | Binary erosion and dilation |
| Application | Interactive CLI, parameter validation, reset, safe saving and error handling |

## Technology Stack

| Technology | Role |
| --- | --- |
| Python 3.12.10 (64-bit) | Primary programming language |
| NumPy | Arrays, numerical calculations and algorithm implementation |
| OpenCV | Image decoding, encoding, display and reference comparisons |
| Pillow | Image format handling |
| Matplotlib | Image and histogram visualization |
| pytest | Automated testing |
| Git | Version control |

## Getting Started

### Prerequisites

- Windows 11 (V1 target platform)
- Python 3.12.10 or Conda
- Git (optional, for repository version control)

### Environment setup

Open a terminal in the PixelLab project directory. Using Conda:

```powershell
conda create -n pixellab python=3.12.10
conda activate pixellab
python --version
python -m pip install numpy opencv-python matplotlib pillow pytest
```

Alternatively, with Python 3.12.10 already installed:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy opencv-python matplotlib pillow pytest
```

Use only one environment setup method. Once the tested dependencies are recorded in `requirements.txt`, install them with:

```powershell
python -m pip install -r requirements.txt
```

The dependency versions other than Python are not pinned yet; record the versions actually tested before release.

### Running PixelLab

The CLI entry point is not finalized. This section will be updated with the actual launch command after integration.

The intended workflow is:

1. Provide a local PNG or JPEG image path.
2. Inspect image properties and select an operation.
3. Enter the required parameters.
4. Preview the processed image and compare it with the original.
5. Save the result, apply another operation, reset or exit.

## System Design

```mermaid
flowchart TD
    A[Local image] --> B[Image I/O and validation]
    B --> C[CLI operation selection]
    C --> D[Image processing algorithms]
    D --> E[Preview and analysis]
    E --> F[Save result]
    E --> C
```

Logical components: image I/O, pixel transformations, spatial filtering, image analysis, morphology, visualization, CLI and automated tests. The physical folder structure and module names will be defined during implementation.

## Algorithm Implementation Policy

- Implement core algorithms independently using Python and NumPy.
- Do not use ready-made OpenCV or Pillow processing functions as substitutes for the core algorithms.
- Library equivalents may be used for reference testing, with matching rounding and border conventions.
- Use RGB internally for color images and two-dimensional arrays for grayscale images. Convert BGR at OpenCV boundaries.
- Use signed or floating-point intermediate calculations to prevent overflow; round and clip as specified before converting to `uint8`.
- Preserve original images by default and require confirmation before overwriting files.

### Mathematical foundations

| Operation | Principle |
| --- | --- |
| Grayscale | `0.299R + 0.587G + 0.114B` |
| Negative | `255 - pixel` |
| Brightness | `clip(pixel + offset, 0, 255)` |
| Contrast | `clip(a * (pixel - 128) + 128, 0, 255)` |
| Convolution | Flipped kernel, weighted neighborhood sum, edge-replication padding |
| Thresholding | Output 255 when pixel >= threshold; otherwise 0 |
| Sobel | Gradient magnitude from horizontal and vertical responses |
| Erosion / dilation | Neighborhood minimum / maximum on binary masks, with zero padding |

See the SRS for complete parameter ranges and numerical conventions.

## Development Roadmap

| Phase | Deliverables | V1 weight | Status |
| --- | --- | ---: | --- |
| 1 — Fundamentals | Environment, image I/O, metadata, pixel transformations | 25% | Not verified |
| 2 — Filtering | Convolution, padding, mean, Gaussian, median and sharpening | 25% | Not verified |
| 3 — Analysis | Thresholding, histograms, edges and morphology | 30% | Not verified |
| 4 — Integration | CLI, validation, regression tests and documentation | 20% | Not verified |

Weights are planning estimates, not measured completion.

## Testing

Once tests have been implemented, run:

```powershell
python -m pytest -v
```

Planned acceptance checks:

- PNG round-trip preserves pixel values; invalid paths produce clear errors.
- Pure red converts to grayscale intensity 76; negative of 0 is 255.
- Brightness adjustment of 250 by +20 clips to 255.
- Constant images remain constant under blur, median and sharpening filters.
- Thresholding `[0, 127, 128, 255]` at 128 produces `[0, 0, 255, 255]`.
- Histogram counts sum to the number of pixels per channel.
- Constant images produce zero edge response.
- A single foreground pixel dilates into a 3 × 3 block away from image borders.
- Invalid CLI input is recoverable, reset restores the original and exit works.

Proposed performance target: under 5 seconds per standard 3 × 3 operation on a 1024 × 768 image, excluding I/O and display. This is a target, not a measured benchmark.

## Project Documentation

- [Product Requirements Document (PRD)](PixelLab_PRD.docx)
- [Software Requirements Specification (SRS)](PixelLab_SRS.docx)

These links assume both documents are stored in the repository root alongside this README. Update the paths if you organize them differently.

## Future Enhancements

- Graphical user interface
- Shape detection and object counting
- Color tracking and advanced segmentation
- Webcam and real-time image processing
- Batch image processing

V1 intentionally excludes machine learning, neural networks, GPU requirements, cloud services, databases and authentication.

## License

No license has been selected yet.

---

PixelLab is an independent learning project focused on understanding image-processing algorithms, not just using them.
