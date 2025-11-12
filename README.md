# Gesture Speech Project

A real-time American Sign Language (ASL) recognition system using TensorFlow and MediaPipe that converts sign language gestures to speech.

## Features

- **Real-time gesture recognition** using webcam feed
- **CNN-based model** trained on ASL MNIST dataset
- **Text-to-speech output** using Google Text-to-Speech (gTTS)
- **Frame stabilization** for reliable predictions
- **MediaPipe integration** for hand pose detection

## Project Structure

- `gesture_inference.py` - Main inference script for real-time sign language recognition
- `train_model.py` - Model training script using TensorFlow/Keras
- `camera_test.py` - Simple camera test utility
- `asl_model.h5` - Pre-trained CNN model (not in repo, download separately)
- `sign_mnist_train.csv` - Training dataset (not in repo)
- `sign_mnist_test.csv` - Test dataset (not in repo)

## Requirements

- Python 3.8+
- TensorFlow/Keras
- OpenCV (cv2)
- MediaPipe
- gTTS (Google Text-to-Speech)
- Pygame
- NumPy
- Pandas
- scikit-learn

## Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd GestureSpeechProject
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download the ASL MNIST dataset and model:
   - Place `sign_mnist_train.csv` and `sign_mnist_test.csv` in the project directory
   - Train or download a pre-trained `asl_model.h5`

## Usage

### Run Real-time Inference
```bash
python gesture_inference.py
```

### Train the Model
```bash
python train_model.py
```

### Test Camera
```bash
python camera_test.py
```

## Supported Gestures

The model recognizes 24 ASL letters (A-Y, excluding J and Z):
```
A B C D E F G H I K L M N O P Q R S T U V W X Y
```

## Notes

- Ensure good lighting for optimal gesture recognition
- Keep hands within the camera frame
- The model requires stable hand gestures for accurate predictions
- Audio output requires speaker/audio device

## License

This project is open source and available under the MIT License.
