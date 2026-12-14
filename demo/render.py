"""Render a demo conversation for demo/index.html: scripted lines for the user, voiced by KittenTTS 2, against the
real pipeline in real time, in a simulated room. Qwen4-35B-A3B writes the replies and the expressive voice speaks them,
so the assistant's side is whatever the pipeline does: run it again for another take.

Writes demo/session.wav (what someone in the room hears: both voices, the phase sounds, the street behind the noisy
turn) and demo/session.jsonl (the run's S2S_EVENTS, t in seconds of the clip), which the page replays.

Usage, from the folder root (about three minutes; nothing is played out loud): bash run.sh demo/render.py
"""
import json, queue, sys, threading, time
from pathlib import Path

import numpy as np, soundfile as sf
from scipy.signal import fftconvolve, lfilter, resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import s2s
from s2s import AEC_BARGE_S, OUT_SR, Player, S2S, converse, cues, silero, smart_turn

USER = "Bruno"  # the user's voice, as in the samples
# The user's lines: (mood for the voice, words, what the line shows). "interrupt" talks over the reply to the line
# before it; "pause" holds PAUSE_S mid-sentence, where Smart Turn must wait; "noise" puts a street with a siren, louder
# than the voice, behind it, which the isolator removes.
SCRIPT = [
    ("excited", "Okay, I'm so hyped for GTA 6! What's the first thing you would do in Vice City?", ""),
    ("excited", "Sorry to cut you off but should I start with Lucia or Jason?", "interrupt"),
    ("mundane", ("And what if I just want to cruise around the city, but", "without the cops chasing me?"), "pause"),
    ("joyful", "Sorry, my brother is playing it right next to me. Do you like heists or street races more?", "noise"),
    ("sad", "I'm kind of bummed though. I can only play on weekends, I have exams all week.", ""),
]
PAUSE_S = 1.2
BLOCK = OUT_SR * 3 // 100  # 30 ms, as the live stream
rng = np.random.default_rng(6)


def take(x, n):
    return np.pad(x[:n], (0, max(0, n - len(x)))), x[n:]


def room_ir():
    """The speakers as the mic hears them: 40 ms later, at 0.3, with a short decaying tail (as in test_s2s.py)."""
    d, tail = int(0.04 * OUT_SR), int(0.06 * OUT_SR)
    ir = np.zeros(d + tail, np.float32)
    ir[d] = 0.3
    ir[d + 1:] = rng.normal(0, 0.045, tail - 1) * np.exp(-np.arange(tail - 1) / (0.012 * OUT_SR))
    return ir


def street(seconds):
    """Traffic rumble, an engine and a wailing siren, faded in and out."""
    n = int(seconds * OUT_SR)
    t = np.arange(n) / OUT_SR
    rumble = lfilter([1], [1, -0.995], rng.normal(0, 1, n))
    siren = np.sin(2 * np.pi * np.cumsum(900 + 300 * np.sin(2 * np.pi * 0.45 * t)) / OUT_SR)
    hum = np.cumsum(60 + 12 * np.sin(2 * np.pi * 0.8 * t)) / OUT_SR
    engine = sum(np.sin(2 * np.pi * k * hum) / k for k in range(1, 6))
    x = rumble / np.abs(rumble).max() + 0.6 * siren + 0.3 * engine
    return (x * np.minimum(1, np.minimum(t, t[::-1]) / 0.3)).astype(np.float32)


rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
bot, prob, complete = S2S(), silero(), smart_turn()
LEVEL = rms(bot.speak("[mundane] Hello there, it is nice to meet you."))  # the assistant's speaking level


def gap(wav):
    """The longest quiet stretch inside a line, in seconds (20 ms frames under a tenth of its level)."""
    f = OUT_SR // 50
    quiet = np.sqrt(np.mean(wav[:len(wav) // f * f].reshape(-1, f) ** 2, axis=1)) < 0.1 * rms(wav)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, quiet, 0])))[::2] if quiet.any() else [0]
    return max(runs) / 50


def say(mood, text, whole=False):
    """A line in the user's voice at OUT_SR and the assistant's level, the silence cut off both ends. `whole`: said
    without a pause, which an interruption needs: over the reply, words cut off by 0.2 s of quiet count as an "mm-hm"."""
    for _ in range(4):
        wav = bot.tts.generate(f"[{mood}] {text}", voice=USER, max_new_tokens=max(200, 6 * len(text)),
                               use_reference_prompt=s2s.REFERENCE)
        wav = resample_poly(wav, OUT_SR, bot.sample_rate).astype(np.float32)
        voiced = np.flatnonzero(np.abs(wav) > 0.02 * np.abs(wav).max())
        wav = wav[voiced[0]:voiced[-1] + 1]
        if not whole or gap(wav) < 0.16:
            break
        print(f"  re-voicing: a {gap(wav):.2f} s pause in {text!r}")
    return wav * (LEVEL / rms(wav))


lines = []
for mood, text, kind in SCRIPT:
    if kind == "pause":
        a, b = (say(mood, t) for t in text)
        voice, noise = np.concatenate([a, np.zeros(int(PAUSE_S * OUT_SR), np.float32), b]), np.zeros(0, np.float32)
        print(f"Smart Turn on the first half alone: {'finished' if complete(resample_poly(a, 1, 3)) else 'unfinished'}")
    else:
        voice, noise = say(mood, text, whole=kind == "interrupt"), np.zeros(0, np.float32)
    if kind == "noise":
        lead, trail = int(0.7 * OUT_SR), int(0.9 * OUT_SR)
        noise = street((lead + len(voice) + trail) / OUT_SR)
        noise *= 1.25 * LEVEL / rms(noise)  # louder than the voice
        voice = np.concatenate([np.zeros(lead, np.float32), voice])
    lines.append((voice, noise, kind))
    alone = voice + np.pad(noise, (0, max(0, len(voice) - len(noise))))[:len(voice)]
    print(f"line {len(lines)}: {len(voice) / OUT_SR:.1f} s, heard alone as "
          f"{bot.hear(resample_poly(alone, 1, 3).astype(np.float32))!r} {bot.timing()}", flush=True)

events, T0 = [], None
s2s.emit = lambda e, **fields: events.append({"t": round(max(0.0, time.monotonic() - (T0 or time.monotonic())), 3), "e": e, **fields})
player, pairs, mix = Player(OUT_SR, cues(OUT_SR)), queue.Queue(), []


class Director:
    """Says the user's lines into the room: each once the reply to the one before is over, an interruption over it."""

    def __init__(self):
        self.i, self.voice, self.noise, self.mark, self.quiet, self.end = -1, np.zeros(0), np.zeros(0), 0, None, None
        self.ended = 0.0  # when the last line was out

    def due(self, now):
        if self.i + 1 >= len(lines) or len(self.voice) or len(self.noise):
            return False
        if self.i < 0:
            return now >= 1.5  # after the ready sound
        said = [e["t"] for e in events[self.mark:] if e["e"] == "say"]
        if lines[self.i + 1][2] == "interrupt":  # as the reply's second sentence gets going, or well into its first
            return bool(said) and (len(said) > 1 and now - said[1] > 0.5 or now - said[0] > 2.6)
        busy = player.speaking(cues=True) or player.pending
        self.quiet = None if busy else self.quiet or now
        return bool(said) and self.quiet is not None and now - self.quiet > 0.9 or now - self.ended > 40

    def next(self, now):
        if self.due(now):
            self.i += 1
            self.voice, self.noise, _ = lines[self.i]
            print(f"{now:6.2f}s  user line {self.i + 1}", flush=True)
        talking = len(self.voice) or len(self.noise)  # the street of the noisy line outlasts the voice
        voice, self.voice = take(self.voice, BLOCK)
        noise, self.noise = take(self.noise, BLOCK)
        if talking and not len(self.voice) and not len(self.noise):  # the line is out
            self.mark, self.ended = len(events), now
        if self.i == len(lines) - 1 and not talking and self.end is None and self.due_last(now):
            self.end = now + 2.0
        return voice, noise, self.end is not None and now > self.end

    def due_last(self, now):
        said = any(e["e"] == "say" for e in events[self.mark:])
        return said and not (player.speaking(cues=True) or player.pending) and now - self.ended > 3


director = Director()


def card():
    """The sound card and the room: plays the player, and hands the canceller the mic and what was played."""
    global T0
    ir, tail, out, n = room_ir(), None, np.empty(BLOCK, np.float32), 0
    tail = np.zeros(len(ir) - 1)
    T0 = time.monotonic()
    player.cue("ready")
    while True:
        now = n * BLOCK / OUT_SR
        player.fill(out)
        far = out.copy()
        voice, noise, over = director.next(now)
        echo = fftconvolve(far, ir)
        echo[:len(tail)] += tail
        echo, tail = echo[:BLOCK], echo[BLOCK:]
        near = 0.75 * (voice + noise) + echo + rng.normal(0, 0.0005, BLOCK)
        pairs.put((near.astype(np.float32), far))
        mix.append(far + voice + noise)
        if over:
            pairs.put(None)
            return
        n += 1
        time.sleep(max(0.0, T0 + n * BLOCK / OUT_SR - time.monotonic()))


threading.Thread(target=card, daemon=True).start()
frames = ((x, prob(x)) for x in s2s.cancelled(iter(pairs.get, None), 0, OUT_SR))
converse(bot, frames, player, complete, barge=AEC_BARGE_S)

clip = resample_poly(np.concatenate(mix), 1, 2)
clip *= min(1.0, 0.98 / np.abs(clip).max())
sf.write(ROOT / "demo/session.wav", clip.astype(np.float32), OUT_SR // 2, subtype="PCM_16")
with open(ROOT / "demo/session.jsonl", "w") as f:
    for e in events:
        f.write(json.dumps(e) + "\n")
print(f"\n-> demo/session.wav ({len(clip) / (OUT_SR // 2):.1f} s), demo/session.jsonl ({len(events)} events)")
for e in events:
    if e["e"] not in ("mic", "out", "soft", "cancel", "duck", "unduck"):
        print(f"{e['t']:6.2f}s  {e['e']:7s} {e.get('text', e.get('s', ''))}")
