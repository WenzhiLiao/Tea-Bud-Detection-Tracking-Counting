# Tea Bud Detection, Tracking & Counting using YOLO11 and RT-DETR

A comprehensive computer vision pipeline for automated tea bud detection, tracking, and counting using state-of-the-art object detection models (YOLO11 and RT-DETR). This repository provides end-to-end solutions for precision agriculture applications in tea plantation management.

---


## 🎯 Overview

This project implements a complete workflow for tea bud analysis from UAV and smartphone imagery, including:

- **Detection**: Train YOLO11 and RT-DETR models for tea bud detection
- **Tracking**: Multi-object tracking with BoT-SORT for individual bud trajectory analysis
- **Counting**: Comprehensive statistical analysis of tea bud populations over time

### Key Applications

- 🌱 Precision agriculture and yield estimation
- 📊 Growth stage monitoring
- 🧪 Plant phenotyping research
- 🤖 Automated harvesting robotics

---

## ✨ Features

- **Dual Model Support**: Train and deploy both YOLO11 and RT-DETR architectures
- **Multi-Object Tracking**: BoT-SORT tracker with persistent ID assignment
- **Comprehensive Metrics**: Precision, Recall, mAP, Parameters, GFLOPs
- **Statistical Analysis**: Per-frame counting, trajectory length analysis, population statistics
- **Visualization**: Annotated video output with real-time tracking visualization
- **CSV Export**: Structured output for downstream analysis

---

## 📁 Project Structure


Tea-Bud-Detection-Tracking-Counting/

├── datasets/ # Dataset directory

│ └── data_tea.yaml # Dataset configuration

├── src/ # Source code

│ ├── YOLOV11_detection.py # YOLO11 training and validation

│ ├── YOLOV11_track.py # YOLO11 tracking and counting

│ ├── RT_DETR_detection.py # RT-DETR training and validation

│ └── RT_DETR_track.py # RT-DETR tracking and counting

├── requirements.txt # Python dependencies

├── README.md # This file

└── LICENSE # MIT License




---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended for training)
- 16GB+ RAM recommended

### Step 1: Clone the Repository

```bash
git clone https://github.com/WenzhiLiao/Tea-Bud-Detection-Tracking-Counting.git
cd Tea-Bud-Detection-Tracking-Counting
```



### Step 2: Install Dependencies



pip install -r requirements.txt



## 📊 Dataset Preparation


Prepare your dataset in YOLO format with the following structure:


datasets/

├── images/

│   ├── train/

│   └── val/

├── labels/

│   ├── train/

│   └── val/

└── data_tea.yaml



Dataset Configuration (data_tea.yaml)：
path: /path/to/datasets

train: images/train

val: images/val



nc: 1  # number of classes

names: ['tea_bud']

## 🏋️ Model Training

### YOLO11 Training:



python src/YOLOV11_detection.py

### RT-DETR Training
python src/RT_DETR_detection.py


## 🔍 Inference & Tracking


### YOLO11 Tracking

python src/YOLOV11_track.py


### RT-DETR Tracking

python src/RT_DETR_track.py



## 📝 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@article{wang2026cross,
  title={A Cross-Domain Benchmark for Tea Bud Detection and Counting Using UAV and Smartphone Imagery},
  author={Wang, Zhaodong and You, Hao and Liao, Wenzhi and Hu, Kun and Xiong, Zhengyu},
  journal={Computers and Electronics in Agriculture},
  year={2026},
  note={Submitted}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.


## 📧 Contact

For questions or collaborations, please open an issue on GitHub or contact the maintainer.
wenzhi.liao@ugent.be or wenzi.liao@gmail.com




## Acknowledgments

This project builds upon the excellent work of the open-source community. We would like to express our sincere gratitude to:

- Ultralytics for providing the YOLO11 and RT-DETR implementations that serve as the backbone of this project. Their continuous contributions to the computer vision community are invaluable.

- BoT-SORT for the robust tracking algorithm that enables reliable multi-object tracking in agricultural scenarios.



