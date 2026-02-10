# 🎨 AI Handwritten Character Recognition System

A comprehensive deep learning system for recognizing handwritten English characters (A-Z, a-z) and digits (0-9) with multiple testing modes and OCR capabilities.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

## 🌟 Features

### 1. **Handwritten Character Recognition**
- **62 Classes**: Digits (0-9), Uppercase (A-Z), Lowercase (a-z)
- **Advanced CNN Architecture**: Optimized for small datasets
- **85-95% Accuracy**: After proper training

### 2. **Three Recognition Modes**

#### ✏️ Single Character Mode
- Draw individual characters with mouse
- Real-time predictions with confidence scores
- Top 10 alternative predictions

#### 📄 Full Text Recognition
- Import images containing multiple characters
- Automatic character segmentation
- Text reconstruction with adjustable spacing

#### 📝 Word Analysis Mode
- Draw or import complete words
- Character-by-character breakdown
- Position and confidence tracking

### 3. **OCR & Translation Tool**
- Extract text from images using Tesseract OCR
- Automatic language detection
- Translation to multiple languages
- Visual bounding boxes for detected text

## 📁 Project Structure

```
handwriting-recognition/
├── train_handwritten.py      # Training script
├── test_interface.py          # GUI testing interface
├── improved_ocr.py            # OCR & translation tool
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── dataset/                   # Training data (not included)
│   ├── Train/
│   │   ├── 0/
│   │   ├── 1/
│   │   ├── A/
│   │   └── ...
│   └── Test/
│       └── (same structure)
├── handwritten_model.pth      # Trained model (generated)
└── training_stats.json        # Training metrics (generated)
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Tesseract OCR (for OCR tool)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/handwriting-recognition.git
cd handwriting-recognition
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Install Tesseract OCR** (for OCR tool)

**macOS:**
```bash
brew install tesseract
```

**Ubuntu/Debian:**
```bash
sudo apt-get install tesseract-ocr
```

**Windows:**
Download installer from: https://github.com/UB-Mannheim/tesseract/wiki

### Dataset Setup

1. **Download Dataset**
   - [Kaggle: Handwritten English Characters and Digits](https://www.kaggle.com/datasets/sujaymann/handwritten-english-characters-and-digits)

2. **Extract to Project Directory**
```
dataset/
├── Train/
└── Test/
```

## 💻 Usage

### 1. Train the Model

```bash
python train_handwritten.py
```

**Expected Output:**
```
🚀 IMPROVED HANDWRITTEN CHARACTER RECOGNITION TRAINING
======================================================================
📊 DATASET:
   Training: 2455
   Validation: 273
   Test: 682

📍 Epoch 1/50
   Train Acc: 15.2% | Val Acc: 18.5%
   
📍 Epoch 20/50
   Train Acc: 82.3% | Val Acc: 78.6%
   
✅ TRAINING COMPLETED!
   Best Val Accuracy: 85.2%
```

**Training Time:** ~30-60 minutes on CPU

### 2. Test the Model

```bash
python test_interface.py
```

**Features:**
- Draw characters with your mouse
- Import images to test
- View predictions in real-time
- See training statistics

### 3. OCR & Translation Tool

```bash
python improved_ocr.py
```

**Features:**
- Extract text from images
- Translate to multiple languages
- Visual text detection
- Export results

## 🎯 Model Architecture

### ImprovedHandwrittenNet

```python
Conv2d(1, 64)    → BatchNorm → ReLU → MaxPool
Conv2d(64, 128)  → BatchNorm → ReLU → MaxPool → Dropout(0.2)
Conv2d(128, 256) → BatchNorm → ReLU → AdaptiveAvgPool
Flatten
Linear(2304, 512) → BatchNorm → ReLU → Dropout(0.5)
Linear(512, 62)
```

**Total Parameters:** ~1.6M

### Training Optimizations

- **Optimizer:** AdamW with weight decay (0.01)
- **Scheduler:** OneCycleLR with cosine annealing
- **Loss:** CrossEntropyLoss with label smoothing (0.1)
- **Batch Size:** 32 (optimized for small datasets)
- **Data Augmentation:**
  - Random rotation (±15°)
  - Random affine (translate, scale, shear)
  - Random perspective
  - Gaussian noise injection

## 📊 Results

### Training Performance

| Metric | Value |
|--------|-------|
| Training Accuracy | 85-95% |
| Validation Accuracy | 75-90% |
| Test Accuracy | 70-88% |
| Training Time | 30-60 min (CPU) |

### Confusion Matrix

Common confusions:
- `1` ↔ `l` (lowercase L)
- `0` ↔ `O` (uppercase O)
- `5` ↔ `S`
- `q` ↔ `g` ↔ `9`

## 🛠️ Configuration

### Hyperparameters

```python
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 50
IMAGE_SIZE = 28x28
NUM_CLASSES = 62
```

### Data Augmentation

```python
transforms.RandomRotation(15)
transforms.RandomAffine(
    degrees=0,
    translate=(0.15, 0.15),
    scale=(0.85, 1.15),
    shear=10
)
transforms.RandomPerspective(0.2, p=0.5)
```

## 🐛 Troubleshooting

### Issue: Low Accuracy (<50%)

**Solution:**
1. Check learning rate is cycling properly
2. Ensure data augmentation is active
3. Verify dataset is balanced
4. Increase training epochs to 50-75

### Issue: "No module named PyQt5"

**Solution:**
```bash
pip install PyQt5 PyQt5-sip
```

### Issue: "Tesseract not found"

**Solution:**
- Install Tesseract OCR for your OS
- Add to PATH if necessary

### Issue: Model size mismatch

**Solution:**
- Delete old model: `rm handwritten_model.pth`
- Retrain from scratch

## 📈 Performance Tips

### For Better Accuracy:
1. **Increase training data** via augmentation
2. **Use GPU** if available (10x faster)
3. **Train longer** (75-100 epochs)
4. **Ensemble models** for production

### For Faster Training:
1. **Reduce batch size** to 16
2. **Use mixed precision** training
3. **Enable CUDA** if GPU available
4. **Reduce image size** to 24x24

## 🔬 Advanced Usage

### Custom Dataset

```python
# Modify Config in train_handwritten.py
class Config:
    TRAIN_DIR = 'path/to/your/train'
    TEST_DIR = 'path/to/your/test'
    NUM_CLASSES = YOUR_NUM_CLASSES
```

### Fine-tuning

```python
# Load pretrained model
checkpoint = torch.load('handwritten_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# Freeze early layers
for param in model.conv1.parameters():
    param.requires_grad = False

# Train only final layers
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset:** [Kaggle - Handwritten English Characters and Digits](https://www.kaggle.com/datasets/sujaymann/handwritten-english-characters-and-digits)
- **Framework:** PyTorch
- **OCR Engine:** Tesseract
- **Translation:** Google Translate API

## 👨‍💻 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📧 Contact

Your Name - your.email@example.com

Project Link: [https://github.com/yourusername/handwriting-recognition](https://github.com/yourusername/handwriting-recognition)

## 🗺️ Roadmap

- [ ] Add support for more languages
- [ ] Implement real-time webcam recognition
- [ ] Create mobile app version
- [ ] Add LSTM for sequence recognition
- [ ] Implement attention mechanisms
- [ ] Web-based interface
- [ ] Docker containerization
- [ ] API endpoint for production use

## 📚 References

1. LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition
2. Goodfellow, I., et al. (2016). Deep Learning
3. Smith, L.N. (2017). Cyclical Learning Rates for Training Neural Networks

---

⭐ **Star this repository** if you found it helpful!

Made with ❤️ and PyTorch
