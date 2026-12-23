"""Standalone email test: python test_email.py  (uses the SMTP_* lines in .env, never prints the password)"""

import logging
import sys

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(message)s")

from src.notifications.notifier import EmailNotifier

n = EmailNotifier()
for name, value in (("SMTP_USERNAME", n.username), ("SMTP_PASSWORD", n.password), ("EMAIL_RECIPIENT", n.recipient)):
    if not value:
        sys.exit(f"FAIL: {name} is empty in .env. Open .env and fill that line.")
ok = n.send("Test", "This is a test email from OmniGuard.")
print("PASS: email sent. Check the inbox (and Spam)." if ok else "FAIL: email was not sent. See the message above.")
sys.exit(0 if ok else 1)
