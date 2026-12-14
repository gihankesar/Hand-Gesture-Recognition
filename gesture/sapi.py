"""Windows child process entry point, one local pyttsx3 engine per phrase."""

import sys


def choose(voices, language):
    requested = language.lower().replace("_", "-")
    for voice in voices:
        for code in voice.languages:
            if isinstance(code, bytes):
                code = code.decode("utf8", errors="ignore")
            tag = code.lstrip("".join(map(chr, range(33)))).lower().replace("_", "-")
            if tag == requested or tag.startswith(requested + "-"):
                return voice.id
    raise ValueError("Requested offline voice unavailable")


def speak(volume, language=""):
    import pyttsx3

    engine = pyttsx3.init()
    engine.setProperty("volume", max(0, min(100, int(volume))) / 100)
    if language:
        engine.setProperty("voice", choose(engine.getProperty("voices"), language))
    engine.say(sys.stdin.buffer.read().decode("utf-8"))
    engine.runAndWait()


if __name__ == "__main__":
    speak(*sys.argv[1:])
