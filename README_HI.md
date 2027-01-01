# Original Song AI MIDI Studio — Backend

यह पैकेज Blogger पेज के लिए Python AI backend का शुरुआती सेटअप है।

## फाइलें
- `blogger_ai_midi.html` — Blogger पेज का HTML
- `app.py` — FastAPI backend
- `requirements.txt` — Python dependencies
- `Dockerfile` — Docker deployment setup

## जरूरी बात
यह backend Demucs से audio stems अलग करता है और Basic Pitch से MIDI का अनुमान बनाता है। यह हर instrument की पहचान या original recording की हूबहू MIDI की गारंटी नहीं देता। अलग किए गए `other` stem में कई instruments एक साथ हो सकते हैं। Drum MIDI अलग से तैयार नहीं किया जाता।

## लोकल टेस्ट
Python 3.10 के साथ dependencies install करें:
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```
Health check: `/`

## Deploy
Dockerfile वाले deployment provider पर deploy करें। Deploy होने के बाद मिलने वाला public URL Blogger पेज के `AI Backend Server URL` में डालें।

## सावधानी
यह शुरुआती testing package है, production-secure service नहीं। Public deployment से पहले CORS को अपने Blogger domain तक सीमित करें, authentication, upload limits, rate limits और server resource limits जोड़ें। Free hosting पर Demucs/Basic Pitch को पर्याप्त RAM/CPU न मिलना संभव है।
