# OmniGuard: Intelligent Home Security System

An AI-powered edge-based surveillance solution that provides real-time threat detection and automated security monitoring for residential environments.

## Features

- **Real-time Object Detection** – Custom-trained YOLOv8 model (Person, Fire, Weapon)
- **Facial Recognition** – CNN-based authorized user verification
- **Intelligent Decision Engine** – ROI validation, confidence analysis, duplicate alert prevention
- **Visitor Mode** – Adaptive notification management
- **FastAPI Dashboard** – Live monitoring, user management, detection history
- **Notifications** – Email (SMTP) + SMS (Twilio)
- **Local Storage** – SQLite database + evidence images

## Project Structure

```
smart-surveillance/
├── src/
│   ├── camera/             # IP Webcam stream management
│   ├── detection/          # YOLOv8 object detection
│   ├── face_recognition/   # CNN-based facial recognition
│   ├── decision_engine/    # Intelligent threat assessment
│   ├── dashboard/          # FastAPI web interface
│   │   ├── templates/      # HTML templates
│   │   └── static/         # CSS, JS assets
│   ├── notifications/      # Email & SMS alerts
│   ├── storage/            # Database operations
│   └── utils/              # Helper functions
├── config/
│   └── settings.yaml       # System configuration
├── models/                 # YOLOv8 model weights
├── data/
│   └── faces/             # Authorized user face images
├── evidence/              # Captured threat evidence
├── tests/                 # Unit & integration tests
├── docs/                  # Documentation
├── logs/                  # Application logs
├── .env.example           # Environment variables template
├── requirements.txt       # Python dependencies
└── main.py               # Application entry point
```

## Setup

1. Create virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment:
   ```bash
   copy .env.example .env
   # Edit .env with your credentials
   ```

4. Configure settings in `config/settings.yaml`

5. Add authorized face images to `data/faces/`

6. Run the system:
   ```bash
   python main.py
   ```

## Camera Setup

OmniGuard supports two camera modes:

**Laptop / USB webcam (default):**
Set `source: 0` in `config/settings.yaml` (0 = first webcam).

**Android IP Webcam:**
1. Install the **IP Webcam** app on your Android phone
2. Start the server in the app
3. Set `source: "http://<phone-ip>:8080/video"` in `config/settings.yaml`

## Running

```bash
start.bat        # start OmniGuard
stop.bat         # graceful stop
stop.bat --force # force kill
python main.py status  # check if running
```
