"""Standalone WhatsApp test: python test_whatsapp.py  (uses WHATSAPP_PHONE / WHATSAPP_APIKEY in .env, never prints the key)"""

import logging
import sys

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(message)s")

from src.notifications.notifier import WhatsAppNotifier

n = WhatsAppNotifier()
for name, value in (("WHATSAPP_PHONE", n.phone), ("WHATSAPP_APIKEY", n.apikey)):
    if not value:
        sys.exit(f"FAIL: {name} is empty in .env. Open .env and fill that line.")
if not n.phone.isdigit():
    sys.exit("FAIL: WHATSAPP_PHONE must be only digits with country code, e.g. 923001234567 (no + and no spaces).")
ok = n.send("OmniGuard test: WhatsApp alerts work.")
print("PASS: message sent. It can take up to 2 minutes to arrive." if ok else "FAIL: message was not sent. See the message above.")
sys.exit(0 if ok else 1)
