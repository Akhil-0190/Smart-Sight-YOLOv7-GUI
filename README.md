# Smart Sight – YOLOv7 GUI for Object Detection

A desktop application that provides a graphical interface for running YOLOv7 object detection on images, videos, and live webcam feeds without requiring command-line interaction.

---

## Overview

Running object detection models typically requires command-line configuration and manual parameter tuning. Smart Sight simplifies this process through a Tkinter desktop GUI that lets users browse model weights and media files, configure inference settings, execute YOLOv7 detection, and open the resulting outputs directly.

---

## Key Features

- Graphical interface built with Tkinter
- Object detection powered by YOLOv7
- Image, video, and webcam inference
- Configurable confidence threshold, IoU threshold, and input image size
- Non-blocking background inference execution with live log output
- Quick buttons to open original and inferred media

---

## Technologies Used

- **Language:** Python
- **Computer Vision & Deep Learning:** YOLOv7, PyTorch, OpenCV
- **User Interface:** Tkinter

---

## Getting Started

`detect.py` depends on the `models/` and `utils/` packages from the upstream [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) repository.

```bash
# 1. Clone upstream YOLOv7 and install dependencies
git clone https://github.com/WongKinYiu/yolov7.git
cd yolov7
pip install -r requirements.txt

# 2. Download pretrained YOLOv7 weights (e.g., yolov7.pt or yolov7-e6e.pt) into the yolov7 directory

# 3. Copy gui.py and detect.py from Smart-Sight-YOLOv7-GUI into the yolov7 directory, then launch the GUI
python gui.py
```

### Direct CLI Examples

```bash
# Webcam inference
python detect.py --weights yolov7-e6e.pt --source 0

# Image or video file inference
python detect.py --weights yolov7-e6e.pt --source path/to/file
```

---

## GUI Preview

![Smart Sight GUI](gui.png)

---

## Sample Detection Results

### Indoor Object Detection

![Indoor Object Detection](sample%20image1.jpg)

### Street Scene Detection

![Street Scene Detection](streetDetected.jpg)

---

## Demo Video

[Sample Video](sample%20video1.mp4)

---

## Acknowledgements

Developed collaboratively as an academic computer vision project.

- [YOLOv7](https://github.com/WongKinYiu/yolov7) by WongKinYiu and contributors
- OpenCV & Tkinter

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
