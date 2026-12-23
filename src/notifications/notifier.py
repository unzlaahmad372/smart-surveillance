"""Notifications module for OmniGuard - Email and WhatsApp alerts (SMS is future work, off in config)."""

import os
import queue
import smtplib
import logging
import threading
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from pathlib import Path

logger = logging.getLogger(__name__)

SMTP_TIMEOUT = 20


class EmailNotifier:
    def __init__(self):
        self.smtp_server = os.getenv("SMTP_SERVER") or "smtp.gmail.com"
        self.smtp_port = int(os.getenv("SMTP_PORT") or 587)
        self.username = os.getenv("SMTP_USERNAME", "")
        # Google shows the app password with spaces: "abcd efgh ijkl mnop"
        self.password = os.getenv("SMTP_PASSWORD", "").replace(" ", "")
        self.recipient = os.getenv("EMAIL_RECIPIENT", "")

    def send(self, subject: str, body: str, evidence_path: str = None):
        """Send email alert with optional evidence image."""
        if not self.username or not self.password or not self.recipient:
            logger.warning("Email not configured. Skipping.")
            return False

        try:
            msg = MIMEMultipart()
            msg["From"] = self.username
            msg["To"] = self.recipient
            msg["Subject"] = f"[OmniGuard Alert] {subject}"

            msg.attach(MIMEText(body, "plain"))

            if evidence_path and Path(evidence_path).exists():
                with open(evidence_path, "rb") as f:
                    img = MIMEImage(f.read(), _subtype="jpeg")
                    img.add_header("Content-Disposition", "attachment", filename="evidence.jpg")
                    msg.attach(img)

            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=SMTP_TIMEOUT) as server:
                server.starttls()
                server.login(self.username, self.password)
                server.send_message(msg)

            logger.info("Email alert sent: %s", subject)
            return True

        except smtplib.SMTPAuthenticationError:
            logger.error("Failed to send email: login rejected. Use a Gmail App Password, not the normal password.")
            return False
        except Exception as e:
            logger.error("Failed to send email: %s", e)
            return False


class WhatsAppNotifier:
    """WhatsApp text message through the free CallMeBot service (personal use only).
    Setup: https://www.callmebot.com/blog/free-api-whatsapp-messages/
    It sends text only: the picture is in the email and on the dashboard."""

    URL = "https://api.callmebot.com/whatsapp.php"

    def __init__(self):
        self.phone = os.getenv("WHATSAPP_PHONE", "").replace(" ", "")
        self.apikey = os.getenv("WHATSAPP_APIKEY", "").strip()

    def configured(self):
        return bool(self.phone and self.apikey)

    def send(self, message: str):
        if not self.configured():
            logger.info("WhatsApp not configured. Skipping.")
            return False
        import requests
        try:
            r = requests.get(self.URL, params={"phone": self.phone, "text": message, "apikey": self.apikey},
                             timeout=SMTP_TIMEOUT)
            answer = r.text.lower()
            if r.status_code == 200 and "invalid" not in answer and "error" not in answer:
                logger.info("WhatsApp alert sent: %s", message.splitlines()[0])
                return True
            logger.error("WhatsApp not sent (answer %d). Check WHATSAPP_PHONE and WHATSAPP_APIKEY in .env.", r.status_code)
        except Exception as e:
            # the error text can contain the address with the key: never log it
            logger.error("WhatsApp not sent: %s", type(e).__name__)
        return False


class SMSNotifier:
    def __init__(self):
        self.account_sid = os.getenv("TWILIO_ACCOUNT_SID", "")
        self.auth_token = os.getenv("TWILIO_AUTH_TOKEN", "")
        self.from_number = os.getenv("TWILIO_PHONE_FROM", "")
        self.to_number = os.getenv("TWILIO_PHONE_TO", "")

    def send(self, message: str):
        """Send SMS alert via Twilio."""
        if not self.account_sid or not self.auth_token:
            logger.warning("Twilio not configured. Skipping SMS.")
            return False

        try:
            from twilio.rest import Client

            client = Client(self.account_sid, self.auth_token)
            client.messages.create(
                body=f"[OmniGuard] {message}",
                from_=self.from_number,
                to=self.to_number,
            )
            logger.info("SMS alert sent: %s", message)
            return True

        except Exception as e:
            logger.error("Failed to send SMS: %s", e)
            return False


class NotificationManager:
    """Unified notification handler. Channels are switched in config/settings.yaml."""

    def __init__(self, config=None):
        config = config or {}
        self.email_enabled = config.get("email", {}).get("enabled", True)
        self.sms_enabled = config.get("sms", {}).get("enabled", False)
        self.whatsapp_enabled = config.get("whatsapp", {}).get("enabled", False)
        # One email per kind of alert (smoke, fire, weapon, person) in this time.
        # Every alert is still stored in the dashboard.
        self.email_cooldown = 60 * float(config.get("email", {}).get("cooldown_minutes", 5))
        self._last_sent = {}  # {kind: time of the last email}
        self._skipped = {}    # {kind: alerts without an email since then}
        self._queue = queue.Queue(maxsize=50)
        self._worker = None

    def notify(self, subject: str, body: str, evidence_path: str = None):
        """Send alert via all enabled channels and return the ones that worked.
        Fresh instances are created each call so credential updates take effect immediately.
        """
        sent_via = []
        if self.email_enabled and EmailNotifier().send(subject, body, evidence_path):
            sent_via.append("email")
        if self.whatsapp_enabled and WhatsAppNotifier().send(
                f"OmniGuard: {subject}\n{time.strftime('%d %b %H:%M:%S')}\nPicture: see email or dashboard."):
            sent_via.append("whatsapp")
        if self.sms_enabled and SMSNotifier().send(f"{subject} | {body[:100]}"):
            sent_via.append("sms")
        return sent_via

    def notify_async(self, subject, body, evidence_path=None, on_sent=None, kind=None):
        """Send in the background so a slow mail server never stops detection.
        on_sent(channels) runs only if at least one channel worked.
        kind: alerts of the same kind are emailed only once per cooldown time.
        """
        if self._worker is None:
            self._worker = threading.Thread(target=self._run, daemon=True, name="notifier")
            self._worker.start()
        try:
            self._queue.put_nowait((subject, body, evidence_path, on_sent, kind))
        except queue.Full:
            logger.error("Too many alerts waiting to be sent. Email skipped: %s", subject)

    def _run(self):
        while True:
            subject, body, evidence_path, on_sent, kind = self._queue.get()
            try:
                last = self._last_sent.get(kind)
                if kind and last is not None and time.monotonic() - last < self.email_cooldown:
                    self._skipped[kind] = self._skipped.get(kind, 0) + 1
                    logger.info("Email skipped, a %s email was sent a short time ago: %s", kind, subject)
                    continue
                if self._skipped.get(kind):
                    body += f"\n\n{self._skipped[kind]} more alert(s) of this kind since the last email: see the dashboard."
                sent_via = self.notify(subject, body, evidence_path)
                if sent_via and kind:  # a failed email does not start the waiting time
                    self._last_sent[kind] = time.monotonic()
                    self._skipped[kind] = 0
                if sent_via and on_sent:
                    on_sent(sent_via)
            except Exception:
                logger.exception("Notification failed: %s", subject)
            finally:
                self._queue.task_done()
