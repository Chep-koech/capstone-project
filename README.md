# Autonomous Vehicle Assistant (AVA) - Seat Detection System

A comprehensive computer vision and voice interface system for detecting and managing seat occupancy in autonomous vehicles using YOLO object detection, voice commands, and real-time monitoring.

##  System Overview

This system provides real-time seat occupancy detection across 6 seats (A-F) arranged in 3 benches, with voice-guided navigation and comprehensive performance monitoring. The system uses dual GoPro cameras and advanced machine learning models to provide accurate seat state detection.

## Table of Contents

- [System Architecture](#system-architecture)
- [Data Preparation & Training](#data-preparation--training)
- [Core Detection System](#core-detection-system)
- [Voice Interface & NLP](#voice-interface--nlp)
- [Performance Monitoring](#performance-monitoring)
- [Installation & Setup](#installation--setup)
- [Usage Guide](#usage-guide)
- [Voice Commands](#voice-commands)
- [File Structure](#file-structure)

##  System Architecture

### Seat Layout
```
Bench 1: [A] [B]  (GoPro 8)
Bench 2: [C] [D]  (GoPro 8) 
Bench 3: [E] [F]  (GoPro 9)
```

### Detection Classes
- Individual Seats: A, B, C, D, E, F (occupied)
- Empty Seats: A_empty, B_empty, C_empty, D_empty, E_empty, F_empty
- Combined Classes: AB, CD, EF (both seats in bench occupied)
- Additional: person_entering, person_exiting, door states

---

## Data Preparation & Training

### `annotate_frames.py`
Purpose: Manual annotation tool for creating training datasets

Key Features:
- Interactive GUI for labeling seat states
- Support for multiple annotation categories
- Batch processing of video frames
- Export to YOLO format

Usage:
```bash
python annotate_frames.py
```

Workflow:
1. Load video frames from specified directory
2. Manually annotate each frame with seat states
3. Generate bounding boxes for detected objects
4. Export annotations in YOLO format for training

### `reannotate_yolo.py`
Purpose: Batch re-annotation and correction of existing YOLO datasets

Key Features:
- Bulk modification of existing annotations
- Class ID remapping
- Annotation validation and correction
- Dataset consistency checks

Usage:
```bash
python reannotate_yolo.py --input_dir /path/to/annotations --output_dir /path/to/corrected
```

Workflow:
1. Load existing YOLO annotation files
2. Apply systematic corrections or updates
3. Validate annotation consistency
4. Export corrected dataset

### `yolo_detection_train.py`
Purpose: Training pipeline for YOLO object detection models

Key Features:
- Two-stage detection system (YOLO + classifier)
- Custom dataset preparation
- Model training and validation
- Performance evaluation metrics

Classes Trained:
```python
class_names = [
    'A_empty', 'B_empty', 'C_empty', 'D_empty', 'E_empty', 'F_empty',  # 0-5
    'A', 'B', 'C', 'D', 'E', 'F',                                      # 6-11
    'AB', 'CD', 'EF',                                                  # 12-14
    'person_entering', 'person_exiting', 'person',                     # 15-17
    'door_entering', 'door_exiting', 'door_open'                       # 18-20
]
```

Training Process:
1. Data preprocessing and augmentation
2. YOLO model training for object detection
3. ResNet classifier training for seat state classification
4. Model validation and performance evaluation
5. Export trained models for deployment

---

## Core Detection System

### `final_detection.py`
Purpose: Main detection system orchestrating real-time seat monitoring

Key Components:

#### VideoWindow Class
- Function: GUI display for real-time video feed
- Features: Camera switching, detection visualization, status monitoring
- Controls: 'R' for camera switch, 'Q' to quit

#### DetectionStats Class
- Function: Central data management for seat states
- Features: 
  - Real-time state tracking for all 6 seats
  - Thread-safe data updates
  - Integration with voice interface
  - Debounce logic for stable detections

#### Detection Pipeline
1. Camera Initialization: Connect to GoPro cameras (USB)
2. Frame Processing: 10-second intervals for detection
3. Object Detection: YOLO model inference
4. State Classification: ResNet classifier for seat states
5. Data Update: Update seat states with confidence scores
6. Visualization: Real-time display with bounding boxes

Detection Logic:
```python
# Combined class handling (AB, CD, EF)
if is_combined_class_by_id or is_combined_class_by_name:
    for seat in class_name:
        if seat in 'ABCDEF':
            current_states[seat] = {
                'empty': 3,  # 3 means occupied
                'confidence': conf
            }
```

Usage:
```bash
python final_detection.py
```

### `detection_stats.py`
Purpose: Dedicated seat state management and data persistence

Key Features:
- Thread-safe seat state updates
- Historical data tracking (last 100 detections per seat)
- Empty detection handling
- Real-time state queries

State Values:
- `2`: Empty seat
- `3`: Occupied seat
- `None`: No detection data

**Data Structure**:
```python
seat_states = {
    'A': [{'timestamp': float, 'empty': int, 'confidence': float, 'box': list}],
    'B': [...],
    # ... for all seats A-F
}
```

---

##  Voice Interface & NLP

### `voice_interface.py`
Purpose: Voice command processing and audio feedback system

Key Features:

#### Speech Recognition
- Multiple microphone support with auto-detection
- Qoech headset prioritization
- Ambient noise adjustment
- Google Speech Recognition integration

#### Command Processing
- Real-time voice command interpretation
- Fuzzy matching for command variations
- Letter sound-alike mapping (e.g., "see" → "C")
- Context-aware responses

#### Audio Feedback
- Text-to-speech responses
- Status announcements
- Error handling and recovery
- Multi-threaded audio processing

**Voice Commands Supported**:

| Command Type | Example Phrases | Function |
|--------------|----------------|----------|
| Show Empty Spaces | "Show spaces", "Check spaces", "Available spaces" | Lists all empty and occupied seats |
| Count Spaces | "How many spaces", "Count spaces" | Provides count of available seats |
| Select Seat | "I want A", "Take me to B", "Guide me to C" | Provides directions to specific seat |
| Exit Directions | "Exit A", "How do I exit B" | Provides exit directions from seat |

#### Letter Mapping System
```python
letter_mappings = {
    'sea': 'C', 'see': 'C', 'tmc': 'C',
    'ta': 'A', 'be': 'B', 'dee': 'D',
    'e': 'E', 'f': 'F', 'half': 'F'
}
```

### `nlp_processor.py`
Purpose: Advanced natural language processing for voice commands

Key Features:
- Command intent classification
- Entity extraction (seat letters)
- Context management
- Response generation
- Conversation state tracking

Processing Pipeline:
1. Speech-to-text conversion
2. Command normalization
3. Intent classification
4. Entity extraction
5. Context validation
6. Response generation
7. Text-to-speech output

---
##  Performance Monitoring

### `performance.py`
Purpose: Comprehensive system performance analysis and reporting. It needs some adjustments on how it is recording response time.

Key Monitoring Areas:

#### YOLO Detection Metrics
- Detection accuracy per seat
- Confidence score distributions
- False positive/negative rates
- Processing time analysis

#### NLP Performance
- Command recognition accuracy
- Response time metrics
- Voice interface reliability
- User interaction patterns

#### System Health
- Camera connection status
- Memory usage monitoring
- Thread performance
- Error rate tracking

Generated Reports:
- Real-time performance dashboards
- Historical trend analysis
- F1 score calculations
- Confusion matrices
- Performance graphs and visualizations

Key Metrics Tracked:
```python
metrics = {
    'detection_accuracy': float,
    'processing_time': float,
    'confidence_scores': list,
    'command_recognition_rate': float,
    'system_uptime': float,
    'error_count': int
}
```

Usage:
```python
from performance import monitor_performance

# Initialize monitoring
performance_monitor = monitor_performance(detection_stats, voice_interface)

# Generate reports
performance_monitor.generate_reports()
```

---

##  Installation & Setup

### Prerequisites
```bash
# Python 3.8+
pip install opencv-python
pip install ultralytics
pip install torch torchvision
pip install speech-recognition
pip install pyttsx3
pip install matplotlib
pip install pandas
pip install numpy
pip install Pillow
pip install pyaudio  # For microphone support
```

### Hardware Requirements
- 2x GoPro cameras (GoPro 8 for seats A-D, GoPro 9 for seats E-F)
- USB connections for cameras
- Microphone (preferably Qoech headset)
- Speakers for audio feedback

### Model Setup
1. Train models using `yolo_detection_train.py`
2. Ensure model files are in the correct directory:
   - `yolov8x_custom.pt` (YOLO detection model)
   - `seat_classifier.pt` (classification model)

---

##  Usage Guide

### 1. Start the Detection System
```bash
python final_detection.py
```

### 2. Camera Controls
- 'R' Key: Switch between GoPro cameras
- 'Q' Key: Quit the application
- Enter Key: Activate voice listening mode

### 3. Voice Interaction
1. Press Enter to start listening
2. Speak your command clearly
3. Wait for system response
4. Repeat as needed

### 4. Monitor Performance
```bash
python performance.py  # For standalone monitoring
```

---

##  Voice Commands

### Command Reference Table

| Command Type | Example Phrases | Function | Response |
|--------------|----------------|----------|----------|
| "Show Empty Spaces | "Show spaces"<br>"Check spaces"<br>"Find spaces"<br>"Empty spaces"<br>"Available spaces" | Refreshes seat states and reports which spaces are empty, occupied, or have no detection data. | "Spaces A, B are available. Spaces C, D are occupied. No data for spaces: E, F." |
| "Count Available Spaces" | "How many spaces"<br>"Count spaces"<br>"Space count" | Refreshes seat states and provides a count of available spaces out of total detected seats. | "2 empty spaces out of 4 detected seats. 2 seats not monitored." |
| "Select Seat" | "I want A"<br>"I choose B"<br>"I select C"<br>"Take me to D"<br>"Guide me to E"<br>"Directions to F" | Checks if the requested seat is available and provides directions. If occupied, suggests alternative empty spaces. | If empty: "Space A is at 9 o'clock, about 4 feet from the door."<br>If occupied: "Space A is occupied. Let me find an available space. Space B is available." |
| "Exit Directions" | "Exit A"<br>"Exit directions B"<br>"How do I exit C"<br>"Way out D" | Provides directions from the specified seat to the exit. | "From space A, the exit door is at 3 o'clock, about 4 feet away." |

### Activation Process
1. Press "Enter" key to activate listening mode
2. Wait for "Listening now" prompt
3. Speak command clearly
4. System processes and responds
5. Detection resumes automatically

---

##  File Structure

```
seat-detection-system/
├── README.md                 # This file
├── final_detection.py        # Main detection system
├── yolo_detection_train.py   # Model training pipeline
├── voice_interface.py        # Voice command processing
├── detection_stats.py        # Seat state management
├── nlp_processor.py         # NLP processing
├── performance.py           # Performance monitoring
├── annotate_frames.py       # Manual annotation tool
├── reannotate_yolo.py       # Batch annotation correction
├── test_voice.py           # Voice system testing
├── models/                 # Trained model files
│   ├── yolov8x_custom.pt   # YOLO detection model
│   └── seat_classifier.pt  # ResNet classifier
├── data/                   # Training and test data
├── debug_output/           # Debug frames and logs
└── performance_reports/    # Generated performance reports
```

---

##  Configuration

### Camera Settings
```python
# Camera configuration in final_detection.py
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
```

### Detection Parameters
```python
# Detection interval and confidence thresholds
detection_interval = 10.0  # 10 seconds between detections
conf_threshold = 0.3       # Minimum confidence for detections
debounce_threshold = 3     # Consistent detections required for state change
```

### Voice Interface Settings
```python
# Speech recognition settings
recognizer.adjust_for_ambient_noise(source, duration=1)
audio_timeout = 5          # Seconds to wait for speech
phrase_time_limit = 10     # Maximum phrase duration
```

---

##  Troubleshooting

### Common Issues

#### Camera Connection Problems
- Ensure GoPro cameras are connected via USB
- Check camera indices in device manager
- Try different USB ports
- Restart cameras if connection fails

#### Voice Recognition Issues
- Check microphone permissions
- Verify microphone is working with `test_voice.py`
- Ensure internet connection for Google Speech Recognition
- Try different microphone devices

#### Detection Accuracy Problems
- Check lighting conditions
- Verify camera positioning
- Review confidence thresholds
- Retrain models if necessary

#### Performance Issues
- Monitor system resources
- Check detection interval settings
- Review thread performance
- Optimize model parameters

---

##  Performance Metrics

### Key Performance Indicators
- "Detection Accuracy": >95% for clear seat states
- "Response Time": <2 seconds for voice commands
- "System Uptime": 99%+ reliability
- "False Positive Rate": <5%
- "Command Recognition": >90% accuracy

### Monitoring Dashboard
The system provides real-time monitoring of:
- Seat occupancy states
- Detection confidence levels
- Voice command success rates
- System health metrics
- Error logs and diagnostics

---

##  Contributing

### Development Guidelines
1. Follow Python PEP 8 style guidelines
2. Add comprehensive docstrings
3. Include unit tests for new features
4. Update documentation for changes
5. Test with multiple camera configurations

### Testing
```bash
# Test voice interface
python test_voice.py

# Test detection system
python final_detection.py

# Generate performance reports
python performance.py
```


##  Support

For technical support or questions about the system:
1. Check the troubleshooting section
2. Review system logs in debug_output/
3. Run diagnostic tests with test_voice.py
4. Monitor performance metrics for system health

---

Last Updated: December 2024
Version: 2.0
Compatibility: Python 3.8+, OpenCV 4.5+, PyTorch 1.9+ 