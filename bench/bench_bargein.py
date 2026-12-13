"""Does talking over the reply interrupt it, and does the reply interrupt itself? On the real speakers and mic.

Runs the conversation loop of `bash run.sh` (the echo-cancelled stream, the turn-taking, the ASR) with the reply read
from a file instead of made by the LLM and the voice: samples/reply.wav is played once alone, then with a second
voice (samples/question.wav) starting 3 s in. That voice comes out of the same speakers but is kept from the
canceller, so to the canceller it is somebody talking in the room.

Usage (from the folder root; each run plays about 12 s of speech out loud, at the system volume):
    .venv/bin/python bench/bench_bargein.py [TALKER_DB ...]
TALKER_DB (default: 6 0 -6): how much louder than the reply the talker is at the mic, one run each. A person half a
metre from a laptop is usually louder than its speakers; 0 and below is a quiet talker or loud speakers.
S2S_ISOLATE=0 leaves the voice isolator out, as it does for run.sh.
"""
import os, queue, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s2s
from s2s import AEC_BARGE_S, MIC_SR, OUT_SR, Player, S2S, converse, duplex_blocks, silero

LEVELS = [float(a) for a in sys.argv[1:]] or [6.0, 0.0, -6.0]
START = 3.0  # the talker starts this long into the reply
K = OUT_SR // MIC_SR
rms = lambda x: float(np.sqrt(np.mean(np.square(x)) + 1e-20))
db = lambda x: 20 * np.log10(x + 1e-10)


def load(name):
    wav, sr = sf.read(f"samples/{name}", dtype="float32")
    return resample_poly(wav, OUT_SR, sr).astype(np.float32)


class Canned(S2S):
    """S2S with its ears only: the reply to the typed line "go" is a recording, and nothing else is answered."""
    sample_rate = OUT_SR

    def __init__(self):
        import torch
        from kittenml.kittenasr import KittenASR
        device = "mps" if torch.backends.mps.is_available() else None
        self.asr = KittenASR(s2s.ASR, device=device, dtype=torch.float16 if device == "mps" else None)
        self.isolate = None if os.environ.get("S2S_ISOLATE") == "0" else s2s.isolator()
        self.history, self.heard = [{"role": "system", "content": ""}], []
        self.hear(np.zeros(MIC_SR, np.float32))  # warm-up, as S2S does

    def hear(self, audio, sr=MIC_SR):
        text = super().hear(audio, sr)
        self.heard.append((len(audio) / sr, text))
        return text

    def reply(self, x, stop=lambda: False):
        if x == "go":
            yield "the reply", self.wav

    def compact(self, stop=lambda: False):
        return False


class Room(Player):
    """A Player with somebody talking in the room: `talker` is added to what is played from START s into the reply,
    and remembered per callback so that it can be taken out again of what the canceller is told."""

    def fill(self, out):
        super().fill(out)
        now, add = time.monotonic(), np.zeros(len(out), np.float32)
        if self.t_first and now - self.t_first >= START:
            self.t_talk = self.t_talk or now
            add[:len(self.talker)], self.talker = self.talker[:len(out)], self.talker[len(out):]
        if self.ducked and self.t_talk:
            self.t_duck = self.t_duck or now
        out += add
        self.extra.append(add)

    def flush(self):
        if self.t_talk:
            self.t_cut = self.t_cut or time.monotonic()
        super().flush()


def run(bot, reply, talker):
    """One playback: the reply, with `talker` over it. Returns the levels at the mic and what became of the talker."""
    player, taps, clean = Room(OUT_SR), [], []
    player.talker, player.extra, player.t_talk, player.t_duck, player.t_cut = talker, [], None, None, None
    bot.wav, bot.heard, inner, typed = reply, [], s2s.cancelled, queue.Queue()

    def tapped(pairs, *args):  # the canceller is told of the reply only; the raw mic is kept for the level figures
        def reference():
            for near, far in pairs:
                far = far - player.extra.pop(0)
                taps.append((near, far))
                yield near, far
        return inner(reference(), *args)

    def frames(prob=silero()):
        t0 = time.monotonic()
        for x in duplex_blocks(player):
            t = time.monotonic() - t0
            if t > 1.0 and not player.committed:  # a second of the room first: its noise floor
                typed.put("go")
            if t > 5.0 + len(reply) / OUT_SR:
                return
            clean.append(x)
            yield x, prob(x)

    s2s.cancelled = tapped
    try:
        converse(bot, frames(), player, barge=AEC_BARGE_S, typed=typed)
    finally:
        s2s.cancelled = inner
    near, far = (resample_poly(np.concatenate(x), 1, K) for x in zip(*taps))
    clean = np.concatenate(clean)
    n = min(len(near), len(far), len(clean))
    playing = np.abs(far[:n]) > 1e-4  # where the reply was sounding
    since = lambda t: None if t is None else t - player.t_talk
    return dict(room=db(rms(near[:int(0.8 * MIC_SR)])), raw=db(rms(near[:n][playing])),
                clean=db(rms(clean[:n][playing])), duck=since(player.t_duck), cut=since(player.t_cut),
                heard=bot.heard, played=playing.sum() / MIC_SR)


import sounddevice as sd
print(f"output: {sd.query_devices(kind='output')['name']}; input: {sd.query_devices(kind='input')['name']}")
bot = Canned()
reply, voice = load("reply.wav"), load("question.wav")
voiced = np.flatnonzero(np.abs(voice) > 0.02 * np.abs(voice).max())
voice = voice[voiced[0]:voiced[-1] + 1]
print(f"the talker's words, straight from the file: {S2S.hear(bot, resample_poly(voice, 1, K).astype(np.float32))!r}\n")

got = run(bot, reply, np.zeros(0, np.float32))
print(f"the reply alone ({len(reply) / OUT_SR:.1f} s):")
print(f"  room before it {got['room']:.1f} dBFS; mic while it plays {got['raw']:.1f} dBFS; after cancelling "
      f"{got['clean']:.1f} dBFS ({got['raw'] - got['clean']:.1f} dB less)")
whole = got["played"] > 0.9 * len(reply) / OUT_SR
print(f"  played to its end: {'yes' if whole else 'NO'} ({got['played']:.1f} s of it)"
      + ("" if whole and not got["heard"] else f"; turns heard: {got['heard']}. Its own echo, or a sound in the room: "
         "the figures below only count in a quiet room.") + "\n")

for level in LEVELS:
    g = 10 ** (-max(level, 0) / 20)  # make room for a louder talker by turning the reply down
    talker = voice * (g * rms(reply) / rms(voice) * 10 ** (level / 20))
    k = min(1.0, 0.98 / max(np.abs(talker).max(), g * np.abs(reply).max()))
    got = run(bot, k * g * reply, k * talker)
    f = lambda t: "never" if t is None else f"{t:.2f} s"
    print(f"somebody talks over it from {START:.0f} s in, {level:+.0f} dB against the reply at the mic:")
    if got["played"] < START:  # cut before the talker said a word: not by the talker
        print(f"  the reply was cut {got['played']:.1f} s in, before the talker began: another sound in the room?")
    else:
        print(f"  turned down after {f(got['duck'])}, stopped after {f(got['cut'])} of their talking "
              f"({got['played']:.1f} of {len(reply) / OUT_SR:.1f} s of the reply played)")
    for seconds, text in got["heard"]:
        print(f"  heard, {seconds:.1f} s: {text!r}")
    print()
