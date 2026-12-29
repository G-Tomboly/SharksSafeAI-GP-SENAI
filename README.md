# SharksSafeAI — Hand State Recognition

Real-time computer vision prototype developed by the Sharks team to identify whether a hand is open, closed or between those states.

## How it works

```
Webcam → MediaPipe hand landmarks → Finger geometry → Temporal smoothing → Gesture state
```

The Python application uses MediaPipe Tasks to estimate hand landmarks and OpenCV to capture and display video. It evaluates the geometry of the fingers, estimates hand openness and smooths the result across frames.

| State | Overlay |
| --- | --- |
| Open (aberta) | Green |
| Closed (fechada) | Red |
| Intermediate (meio termo) | Yellow |

## Run locally

Requirements: Python, a functioning webcam, a desktop environment and a MediaPipe-compatible Python/platform combination.

```bash
git clone https://github.com/G-Tomboly/SharksSafeAI-GP-SENAI.git
cd SharksSafeAI-GP-SENAI
python -m pip install opencv-python mediapipe numpy
python main.py
```

The included `hand_landmarker.task` is used for landmark detection. If it is missing, the application attempts to fetch the model from the MediaPipe model repository. Press **Q** or **Esc** to exit.

## Repository structure

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Camera selection, model loading, landmark processing, classification, smoothing and visualization |
| `hand_landmarker.task` | MediaPipe hand landmark model |

## Evaluation and limitations

This is an engineering prototype, not a certified safety system. Performance depends on camera position, lighting, occlusion and hardware. Test recognition under representative conditions and do not use it as a substitute for physical machine guarding or certified safety controls.

**Technologies:** Python · OpenCV · MediaPipe · NumPy
