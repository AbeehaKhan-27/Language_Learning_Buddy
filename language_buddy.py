"""
Language-learning voice buddy.

Loop: you speak -> speech-to-text -> LLM -> text-to-speech -> plays through your speakers.

Setup:
    pip install openai sounddevice soundfile numpy
    export OPENAI_API_KEY="sk-..."      (Windows: setx OPENAI_API_KEY "sk-...")
    python language_buddy.py
"""

import io
import sys

import numpy as np
import sounddevice as sd
import soundfile as sf
from openai import OpenAI

# ----------------------------- settings we edit -----------------------------
TARGET_LANGUAGE = "Spanish"
NATIVE_LANGUAGE = "English"
LEVEL = "beginner"

STT_MODEL = "gpt-4o-mini-transcribe"
LLM_MODEL = "gpt-4o-mini"
TTS_MODEL = "gpt-4o-mini-tts"
TTS_VOICE = "alloy"
SAMPLE_RATE = 16000
# ------------------------------------------------------------------------------

# The blog calls this the "system message": it gives the robot an identity.
SYSTEM_PROMPT = f"""You are a friendly, patient host-family member helping the user
practice speaking {TARGET_LANGUAGE}. The user's level is {LEVEL}.

Rules:
- Reply mainly in {TARGET_LANGUAGE}, using simple vocabulary and short sentences
  suited to a {LEVEL} learner.
- Keep replies to 1-3 sentences, because they are spoken aloud. No lists, no markdown, no emojis.
- The user may make grammar mistakes or mix in {NATIVE_LANGUAGE} words. Always
  understand what they meant. If they made a clear mistake, naturally repeat the
  corrected phrase in your reply (recasting) rather than lecturing.
- If they seem stuck or ask in {NATIVE_LANGUAGE}, give a short {NATIVE_LANGUAGE} hint,
  then return to {TARGET_LANGUAGE}.
- Always end with a simple question to keep the conversation going.
"""

client = OpenAI()
history = [{"role": "system", "content": SYSTEM_PROMPT}]


def record() -> np.ndarray | None:
    """Push-to-talk: Enter to start, Enter to stop."""
    cmd = input("\nPress Enter to speak (or type q + Enter to quit): ").strip().lower()
    if cmd == "q":
        return None
    frames = []

    def callback(indata, frames_count, time_info, status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        input("Listening... press Enter when you're done.")
    return np.concatenate(frames) if frames else np.zeros((0, 1), dtype="int16")


def transcribe(audio: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    buf.seek(0)
    buf.name = "speech.wav"
    result = client.audio.transcriptions.create(model=STT_MODEL, file=buf)
    return result.text.strip()


def get_reply(user_text: str) -> str:
    history.append({"role": "user", "content": user_text})
    response = client.chat.completions.create(model=LLM_MODEL, messages=history)
    reply = response.choices[0].message.content.strip()
    history.append({"role": "assistant", "content": reply})
    return reply


def speak(text: str) -> None:
    response = client.audio.speech.create(
        model=TTS_MODEL,
        voice=TTS_VOICE,
        input=text,
        response_format="wav",
        instructions=f"Speak clearly and at a moderate pace in native-sounding {TARGET_LANGUAGE}.",
    )
    data, sr = sf.read(io.BytesIO(response.content))
    sd.play(data, sr)
    sd.wait()


def main() -> None:
    print(f"Language buddy ready. Practicing {TARGET_LANGUAGE} ({LEVEL}).")
    while True:
        audio = record()
        if audio is None:
            print("Goodbye!")
            sys.exit(0)
        if len(audio) < SAMPLE_RATE * 0.3:
            print("(Didn't catch anything, try again.)")
            continue

        user_text = transcribe(audio)
        if not user_text:
            print("(Couldn't make out any speech, try again.)")
            continue
        print(f"You:   {user_text}")

        reply = get_reply(user_text)
        print(f"Buddy: {reply}")
        speak(reply)


if __name__ == "__main__":
    main()
