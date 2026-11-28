"""Deliver password recovery codes using the configured SMTP relay."""
import smtplib
import ssl
from email.message import EmailMessage

from .config import Settings


def send_reset_code(settings: Settings, recipient: str, code: str) -> None:
    message = EmailMessage()
    message['From'] = settings.smtp_from
    message['To'] = recipient
    message['Subject'] = 'MoodMunch password reset'
    message.set_content(
        f'Your one-time MoodMunch password reset code is:\n\n{code}\n\n'
        'Enter it on the Reset password tab within 15 minutes. '
        'If you did not request this code, you can ignore this email.'
    )
    context = ssl.create_default_context()
    port = settings.smtp_port
    if port == 465:
        server = smtplib.SMTP_SSL(settings.smtp_host, port, timeout=10, context=context)
    else:
        server = smtplib.SMTP(settings.smtp_host, port, timeout=10)
    with server:
        if port != 465:
            server.starttls(context=context)
        if settings.smtp_username:
            server.login(settings.smtp_username, settings.smtp_password or '')
        server.send_message(message)
