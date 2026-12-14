"""Windows child process entry point, one local pyttsx3 engine per phrase."""

import sys


def speak(volume):
    import pyttsx3

    engine = pyttsx3.init()
    engine.setProperty("volume", max(0, min(100, int(volume))) / 100)
    engine.say(sys.stdin.buffer.read().decode("utf-8"))
    engine.runAndWait()


if __name__ == "__main__":
    speak(sys.argv[1])
