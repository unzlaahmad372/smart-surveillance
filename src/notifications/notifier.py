"""Notifications module for OmniGuard - Email and SMS alerts."""

import os
import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from pathlib import Path

logger = logging.getLogger(__name__)


class EmailNotifier:
    def __init__(self):
        self.smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.username = os.getenv("SMTP_USERNAME", "")
        self.password = os.getenv("SMTP_PASSWORD", "")
        self.recipient = os.getenv("EMAIL_RECIPIENT", "")

    def send(self, subject: str, body: str, evidence_path: str = None):
        """Send email alert with optional evidence image."""
        if not self.username or not self.recipient:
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
                    img = MIMEImage(f.read())
                    img.add_header("Content-Disposition", "attachment", filename="evidence.jpg")
                    msg.attach(img)

            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.username, self.password)
                server.send_message(msg)

            logger.info("Email alert sent: %s", subject)
            return True

        except Exception as e:
            logger.error("Failed to send email: %s", e)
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
    """Unified notification handler."""

    def notify(self, subject: str, body: str, evidence_path: str = None):
        """Send alert via all configured channels.
        Fresh instances are created each call so credential updates take effect immediately.
        """
        sent_via = []
        if EmailNotifier().send(subject, body, evidence_path):
            sent_via.append("email")
        sms_msg = f"{subject} | {body[:100]}" if len(body) > 100 else f"{subject} | {body}"
        if SMSNotifier().send(sms_msg):
            sent_via.append("sms")
        return sent_via
