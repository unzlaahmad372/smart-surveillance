# OmniGuard: Intelligent Home Security System

An AI-powered edge-based surveillance solution that provides real-time threat detection and automated security monitoring for residential environments.

## Features

- **Several cameras at once** – laptop webcam, Android phone (IP Webcam app) and Hikvision RTSP on one dashboard, one alert list
- **Real-time Object Detection** – YOLOv8 models (Person, Fire/Smoke, Weapon)
- **Facial Recognition** – CNN-based authorized user verification
- **Intelligent Decision Engine** – ROI validation, confidence analysis, duplicate alert prevention
- **Visitor Mode** – Adaptive notification management
- **FastAPI Dashboard** – Live monitoring, user management, detection history
- **Notifications** – Dashboard alerts + Email (SMTP) + WhatsApp text (free CallMeBot service). SMS is future work
- **Local Storage** – SQLite database + evidence images

## Project Structure

```
smart-surveillance/
├── src/
│   ├── camera/             # Webcam and Hikvision RTSP capture
│   ├── detection/          # YOLOv8 object detection
│   ├── face_recognition/   # CNN-based facial recognition
│   ├── decision_engine/    # Intelligent threat assessment
│   ├── dashboard/          # FastAPI web interface
│   │   ├── templates/      # HTML templates
│   │   └── static/         # CSS, JS assets
│   ├── notifications/      # Email alerts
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
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements-lock.txt
   ```

3. Configure environment:
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

4. Configure settings in `config/settings.yaml`

5. Add authorized face images to `data/faces/`

6. Run the system:
   ```bash
   python main.py
   ```

## Camera Setup

The `cameras` list in `config/settings.yaml` says which cameras run at the same time
(`enabled: true/false`). Every camera has a name; it is shown on the live page and in
every detection, alert and email. A person or fire seen by two cameras gives one alert.
If the list is empty, the single `camera` block is used.

Android phone as a camera: install the free **IP Webcam** app, press **Start server**,
put the IP the app shows in `PHONE_CAMERA_IP` in `.env` (phone and Mac on the same Wi-Fi),
then run `python test_phone_camera.py`.

`source` of a camera (or `camera.source` in the single-camera block):

- `phone`: Android phone with the IP Webcam app

- `auto` (default): Hikvision if `CAMERA_IP` is set in `.env`, otherwise the laptop webcam
- `hikvision`: always the Hikvision camera
- `0`: laptop webcam

For the Hikvision camera, fill the `CAMERA_` lines in `.env`, then test it before starting the system:

```bash
python test_rtsp.py
```

If the camera stops working, the system reconnects by itself and uses `fallback_source` (webcam) until it is back.

## Email Setup

Fill `SMTP_USERNAME`, `SMTP_PASSWORD` (Gmail App Password) and `EMAIL_RECIPIENT` in `.env`, then run `python test_email.py`.

## WhatsApp Setup

Free CallMeBot service (personal use, text only): follow https://www.callmebot.com/blog/free-api-whatsapp-messages/
to get an API key, fill `WHATSAPP_PHONE` and `WHATSAPP_APIKEY` in `.env`, then run `python test_whatsapp.py`.
Email and WhatsApp send at most one message per kind of alert in 5 minutes; the dashboard keeps every alert.

## Tests

```bash
python -m unittest tests.test_core tests.test_camera tests.test_recording_upload tests.test_identity tests.test_faces tests.test_multicam
```

## Running

```bash
python main.py           # start OmniGuard (same as: python main.py start)
python main.py stop      # graceful stop (from a second terminal)
python main.py stop --force
python main.py status    # check if running
```

On Windows: `start.bat`, `stop.bat`, `stop.bat --force`.
