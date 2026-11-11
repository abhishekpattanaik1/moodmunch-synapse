"""Terminal chat for quick testing:  python chat_cli.py"""
from moodmunch.service import MoodMunch

app = MoodMunch()
session = app.new_session("cli")
print(f"MoodMunch CLI | LLM: {app.llm.label} | graph: {app.engine} | Ctrl+C to quit")
while True:
    try:
        msg = input("\nyou> ").strip()
    except (KeyboardInterrupt, EOFError):
        break
    if msg:
        r = app.chat(session, msg)
        print("\n" + r.reply)
