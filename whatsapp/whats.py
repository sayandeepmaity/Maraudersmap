import os
import sys
from fastapi import FastAPI, Form, Request
from fastapi.responses import PlainTextResponse
from twilio.twiml.messaging_response import MessagingResponse

# Add path to your bot code
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml-amar-sahayak-7"))
sys.path.append(ROOT_DIR)

from cn_m import ask_bot  # your bot query function

app = FastAPI()

# Use Form parameters directly to get Twilio POST data
@app.post("/whatsapp")
async def whatsapp_webhook(Body: str = Form(...), From: str = Form(...)):
    incoming_msg = Body
    from_number = From

    # Log incoming message
    print(f"\n[Incoming] From {from_number}: {incoming_msg}")

    # Get bot response
    answer = ask_bot(incoming_msg)

    # Log bot response
    print(f"[Bot Reply]: {answer}\n")

    # Respond via TwiML
    resp = MessagingResponse()
    resp.message(answer)
    return PlainTextResponse(str(resp), media_type="application/xml")


# Optional: run locally for testing
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("whats:app", host="0.0.0.0", port=8000, reload=True)
