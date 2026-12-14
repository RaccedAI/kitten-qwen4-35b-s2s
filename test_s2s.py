"""Checks turn-taking, playback, markup and history without a mic or the big models: .venv/bin/python test_s2s.py

Only the small Silero VAD and the echo canceller are loaded; the isolator, ASR, LLM and TTS are stubbed.
Takes about 30 s: the conversation checks run a scripted mic stream at four times real time.
"""
import json, queue, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np, soundfile as sf
from scipy.signal import resample_poly

import s2s, tts_server
from s2s import BLOCK, MIC_SR, Player, RemoteTTS, S2S, cancelled, clean, converse, sentences, silero, turns

BLK = BLOCK / MIC_SR  # seconds per block
QUIET, SPEECH = 0.02, 0.9  # speech probabilities


def stream(*parts):
    """(block, speech_prob, bot_speaking) frames from (seconds, speech_prob, bot_speaking) parts."""
    for seconds, p, speaking in parts:
        for _ in range(round(seconds / BLK)):
            yield np.full(BLOCK, p, np.float32), p, speaking


def events(*parts, **policy):
    """[(event, seconds into the stream, seconds of audio handed over)] that turns() makes of a scripted stream."""
    out, t = [], 0.0

    def timed():
        nonlocal t
        for frame in stream(*parts):
            t += BLK
            yield frame
    for event, audio in turns(timed(), **policy):
        out.append((event, t, None if audio is None else len(audio) / MIC_SR))
    return out


def check(got, *want):
    """Event names must match exactly, times to within two blocks."""
    assert [e for e, *_ in got] == [e for e, _ in want], got
    for (_, t, _), (_, t_want) in zip(got, want):
        assert abs(t - t_want) < 2 * BLK + 1e-9, (got, want)


# --- turns(): the pure turn-taking logic -------------------------------------------------------------------------
N, Y = False, True  # is the bot speaking?
check(events((3, QUIET, N)))                                                   # room noise: nothing
check(events((1, QUIET, N), (0.1, SPEECH, N), (2, QUIET, N)))                   # a click: nothing
check(events((1, QUIET, N), (1.5, SPEECH, N), (2, QUIET, N)), ("soft", 2.7), ("commit", 3.3))
check(events((1, QUIET, N), (1.5, SPEECH, N), (3, QUIET, N), complete=lambda a: False), ("soft", 2.7), ("commit", 4.5))
check(events((1, QUIET, N), (1.5, SPEECH, N), (2, QUIET, N), soft=0.7, done=0, more=0),
      ("soft", 3.2), ("commit", 3.2))                                          # the old fixed 0.7 s endpoint
got = events((1, QUIET, N), (1, SPEECH, N), (0.4, QUIET, N), (1, SPEECH, N), (2, QUIET, N))
check(got, ("soft", 2.2), ("cancel", 2.4), ("soft", 3.6), ("commit", 4.2))     # a pause mid-thought: one turn
assert got[2][2] > 2.4 > got[0][2], got                                        # ...and the second try has all of it
check(events((1, QUIET, Y), (1, SPEECH, Y), (2, QUIET, Y)))                     # bot talking, no barge-in: deaf
check(events((1, QUIET, Y), (0.3, SPEECH, Y), (2, QUIET, Y), barge=s2s.BARGE_S),
      ("duck", 1.1), ("unduck", 1.5))                                          # "mm-hm" over the bot: down, back up
check(events((1, QUIET, Y), (0.6, SPEECH, Y), (0.6, SPEECH, N), (2, QUIET, N), barge=s2s.BARGE_S),
      ("duck", 1.1), ("barge", 1.5), ("soft", 2.4), ("commit", 3.0))           # talking over it: down, stop, answer
check(events((1, QUIET, Y), (0.3, SPEECH, Y), (0.5, SPEECH, N), (2, QUIET, N), barge=s2s.BARGE_S),
      ("duck", 1.1), ("unduck", 1.3), ("soft", 2.0), ("commit", 2.6))          # the bot ended first: a turn like any
check(events((0.1, QUIET, Y), (0.2, SPEECH, Y), (2, QUIET, Y), barge=s2s.BARGE_S))     # ...but not in its first moments

# --- the same logic on real audio, through Silero VAD ------------------------------------------------------------
speech, sr = sf.read(Path(__file__).parent / "samples/question.wav", dtype="float32")
speech = resample_poly(speech, MIC_SR, sr).astype(np.float32)
rng = np.random.default_rng(0)
room = lambda s: rng.normal(0, 0.001, int(s * MIC_SR)).astype(np.float32)
click = np.full(160, 0.5, np.float32)  # a 10 ms bump
mic = np.concatenate([room(1), click, room(1), speech, room(2)])
prob = silero()
got = list(turns((mic[i:i + BLOCK], prob(mic[i:i + BLOCK]), False) for i in range(0, len(mic) - BLOCK + 1, BLOCK)))
assert [e for e, _ in got] == ["soft", "commit"], [e for e, _ in got]
voiced = np.flatnonzero(np.abs(speech) > 0.02 * np.abs(speech).max())  # the clip has silence at both ends
want = (voiced[-1] - voiced[0]) / MIC_SR + s2s.PRE_S + s2s.SOFT_S
assert abs(len(got[0][1]) / MIC_SR - want) < 0.15, (want, len(got[0][1]) / MIC_SR)  # the question, not the click

# --- sentences(): the first chunk may end at a comma ---------------------------------------------------------------
assert list(sentences(["Paris is the capital of France, and ", "it is big. Yes! ", "Ok"])) == \
    ["Paris is the capital of France,", "and it is big.", "Yes!", "Ok"]
assert list(sentences(["Sure, it is. Right, then."])) == ["Sure, it is.", "Right, then."]
assert list(sentences(["Sure. The weather today is lovely and warm, so we could ", "go for a walk."])) == \
    ["Sure.", "The weather today is lovely and warm,", "so we could go for a walk."]  # a long one: cut at its comma
assert list(sentences(["Yes. If you like, we can go."])) == ["Yes.", "If you like, we can go."]  # a short clause: not

# --- clean(): the voice is given only markup it understands; everything else would be read aloud ----------------------
from kittenml.kittentts2.text import EXPRESSION_TAGS, VOCAL_EVENT_TAGS
assert s2s.MOODS == EXPRESSION_TAGS and s2s.EVENTS == VOCAL_EVENT_TAGS
for s, big, nano in [
        ("[happy] Sure", "Sure", "Sure"),                                         # not a voice mood: "Happy, Sure"
        ("Wait [Pause_long] what?", "Wait what?", "Wait what?"),                  # "Pause underscore long"
        ("[calm]Hi there.[/calm]", "Hi there.", "Hi there."),                     # "Calm, ... slash calm."
        ("<chuckle> Ha.", "Ha.", "Ha."),                                          # not a voice event: "Chuckle,"
        ("<Laugh> ha </laugh>", "<laugh> ha", "ha"),                              # capitals would pass: lowered
        ("We ((actually)) won the (((whole thing))).", "We (((actually))) won the (((whole thing))).",
         "We actually won the whole thing."),                                     # "(, actually,)"
        ("*Wow*, **bold** `code` # head", "Wow, bold code head", "Wow, bold code head"),  # "Asterisk Wow..."
        ("(((really", "really", "really"), ("great))) news, <foo> ok", "great news, ok", "great news, ok"),  # cut
        ("Hello [laugh] .", "Hello.", "Hello."), ("Oh, <sigh> fine.", "Oh, <sigh> fine.", "Oh, fine."),
        ("<gasp>Congratulations!", "<gasp> Congratulations!", "Congratulations!"),  # glued: "Sagangongra Grazian"
        ("Great<laugh>, see you.", "Great <laugh>, see you.", "Great, see you.")]:      # "Great, slap."
    assert clean(s, True) == big and clean(s, False) == nano, (s, clean(s, True), clean(s, False))

# --- Player: held until commit, cut by flush, stale audio dropped ----------------------------------------------------
p, out = Player(24000), np.empty(400, np.float32)
p.gen = 1
p.push(1, "one two three four", np.ones(1000, np.float32))
p.fill(out)
assert not out.any() and not p.speaking()         # not committed: held
p.commit(1)
p.fill(out)
assert out.all() and p.speaking()
p.flush()
p.fill(out)
fade = p.sr // 100
assert out[0] == 1 and (np.diff(out[:fade]) < 0).all() and not out[fade - 1:].any()  # cut off: 10 ms fade, no step
assert p.said(1) == "one two —", p.said(1)        # 400 of 1000 samples were played
p.gen = 3
p.push(2, "old", np.ones(1000, np.float32))
p.push(3, "new", np.full(1000, 0.5, np.float32))
p.commit(3)
p.fill(out)
assert (out == 0.5).all()                         # the overtaken attempt never plays
p.fill(np.empty(2000, np.float32))
p.fill(out)
assert not out.any() and p.said(3) == "new"       # ran dry: silence

# --- cues(): the five phase sounds of sounds/, at the rate of the stream that plays them -----------------------------
import os
for rate in (24000, s2s.OUT_SR):
    got = s2s.cues(rate)
    assert set(got) == {"ready", "heard", "over", "stop", "error"}, sorted(got)
    assert all(w.dtype == np.float32 and w.ndim == 1 and 0.1 < len(w) / rate <= 1.0 and 0.05 < np.abs(w).max() < 0.7
               for w in got.values()), {k: (len(w) / rate, float(np.abs(w).max())) for k, w in got.items()}  # short,
os.environ["S2S_CUES"] = "0"                      # and well under the voice's level
assert s2s.cues(24000) == {}
del os.environ["S2S_CUES"]

# --- Player: phase sounds go through the same stream, each in its place ----------------------------------------------
HEARD, OVER, STOP, ERROR = (np.full(300, v, np.float32) for v in (0.25, 0.5, 0.75, 0.625))  # a level each
CUES = {"heard": HEARD, "over": OVER, "stop": STOP, "error": ERROR}
p = Player(24000, CUES)
p.gen = 1
p.pending.add(1)
p.commit(1)                                       # committed with nothing to say yet: the wait is marked
p.fill(out)
assert (out[:300] == 0.25).all() and not out[300:].any() and p.t_first is None and p.speaking()
p.push(1, "one two", np.ones(500, np.float32))
p.cue("over", 1)
p.pending.discard(1)
p.fill(out)
assert (out == 1).all() and p.t_first             # the reply (its first sample is "first audio", not the cue's)...
p.fill(out)
assert (out[:100] == 1).all() and (out[100:] == 0.5).all()  # ...and "over" right behind it
p.t_last -= s2s.TAIL_S                            # the room has stopped ringing with the reply
assert not p.speaking() and p.speaking(cues=True)  # "over" is your turn already; a mic that hears it stays deaf
assert p.said(1) == "one two"                     # a cue says nothing
p.gen = 2
p.push(2, "three four", np.ones(1000, np.float32))
p.commit(2)                                       # the reply was ready: it starts at once, no "heard"
p.fill(out)
assert (out == 1).all()
p.cue("over", 2)
p.flush()                                         # interrupted: the fade-out, then "stop", and "over" never comes
p.cue("stop")
long = np.empty(1000, np.float32)
p.fill(long)
assert (np.diff(long[:fade]) < 0).all() and (long[fade:fade + 300] == 0.75).all() and not long[fade + 300:].any()
p.cue("nonesuch")                                 # S2S_CUES=0, or a file that is not there: nothing, no error
p.fill(out)
assert not out.any()
p.gen = 3
p.push(3, "five six seven eight", np.ones(2000, np.float32))
p.commit(3)
p.ducked = True                                   # somebody may be talking over it: down, without a step...
p.fill(out)
assert out[0] == 1 and np.isclose(out[-1], s2s.DUCK) and (np.diff(out) < 0).all()
p.fill(out)
assert np.allclose(out, s2s.DUCK)                 # ...and it stays down...
p.ducked = False
p.fill(out)
assert np.isclose(out[0], s2s.DUCK) and out[-1] == 1 and (np.diff(out) > 0).all()  # ...until it is back up
p.ducked = True
p.flush()
assert not p.ducked                               # nothing plays after a cut: nothing is turned down


# --- converse(): history bookkeeping, with stub models, at 4x real time ----------------------------------------------
class Bot:
    """S2S without the models: hears "heard N.Ns", says every sentence in two seconds (the nano voice, unless big)."""
    sample_rate, voice, big, took, isolate = 24000, None, False, (0.0, 0.0), None
    slow = 0.0  # seconds the voice takes over a sentence
    reply, tail, compact, timing = S2S.reply, S2S.tail, S2S.compact, S2S.timing

    def __init__(self):
        self.history, self.spoken = [{"role": "system", "content": "test"}], []

    def speak(self, text, stop=lambda: False):
        self.spoken.append(text)
        time.sleep(self.slow)
        return np.ones(48000, np.float32)

    def hear(self, audio, sr=MIC_SR):
        return f"heard {len(audio) / sr:.1f}s"


def drive(*parts, speed=4, cues=None, slow=0.0, **kw):
    """converse() over a scripted mic stream at `speed` times real time; the Player is drained like a sound card would.

    drive.heard is everything that card played, drive.bot the stub.
    """
    bot, player, done = Bot(), Player(Bot.sample_rate, cues), threading.Event()
    bot.slow, drive.heard = slow, []

    def card():
        out = np.empty(int(player.sr * 0.01 * speed), np.float32)
        while not done.is_set():
            player.fill(out)
            drive.heard.append(out.copy())
            time.sleep(0.01)

    def paced():
        for x, prob, _ in stream(*parts):
            time.sleep(BLK / speed)
            yield x, prob
    threading.Thread(target=card, daemon=True).start()
    converse(bot, paced(), player, **kw)
    done.set()
    drive.bot = bot
    return [m["content"] for m in bot.history[1:]]


llm_tokens = s2s.llm_tokens  # the real client, for the check that it hangs up
s2s.llm_tokens = lambda messages, max_tokens=200: iter(["One two three four. ", "Five six seven eight."])
s2s.TAIL_S = 0.3 / 4
FULL = "One two three four. Five six seven eight."

said = drive((0.3, QUIET, N), (1, SPEECH, N), (4, QUIET, N))
assert said[0].startswith("heard 1.") and said[1:] == [FULL], said                                   # a plain turn

said = drive((0.3, QUIET, N), (1, SPEECH, N), (0.4, QUIET, N), (1, SPEECH, N), (4, QUIET, N))
assert len(said) == 2 and said[1] == FULL and float(said[0][6:-1]) > 2.4, said  # the abandoned attempt left no trace

said = drive((0.3, QUIET, N), (1, SPEECH, N), (1.6, QUIET, N), (1, SPEECH, N), (4, QUIET, N), barge=s2s.BARGE_S)
assert len(said) == 4 and said[3] == FULL, said                             # interrupted mid-way through sentence one...
assert said[1].startswith("One") and said[1].endswith("—") and "Five" not in said[1], said  # ...remembers only that

said = drive((0.3, QUIET, N), (1, SPEECH, N), (1.6, QUIET, N), (1, SPEECH, N), (4, QUIET, N))
assert said[0].startswith("heard 1.") and said[1:] == [FULL], said                                   # no barge-in: talking over it is ignored

typed = queue.Queue()
typed.put("hello there")
said = drive((3, QUIET, N), typed=typed)
assert said == ["hello there", FULL], said                                  # a typed line is answered without the ASR


# --- converse(): the phase sounds of a conversation, in the order they were played -----------------------------------
def phases():
    """What the last drive() played, in order: 1 is the voice at full level, the rest are CUES."""
    x = np.concatenate(drive.heard)
    edges = np.flatnonzero(np.diff(x)) + 1
    runs = [(float(x[a]), b - a) for a, b in zip(np.r_[0, edges], np.r_[edges, len(x)])]
    # A stretch at one level: not silence, not a ramp (a fade-out, the voice turned down), not the voice held down.
    seq = [v for v, k in runs if k >= 100 and v in (0.25, 0.5, 0.625, 0.75, 1)]
    return [v for i, v in enumerate(seq) if i == 0 or v != seq[i - 1]]


CUES = {name: np.full(3000, wav[0], np.float32) for name, wav in CUES.items()}  # longer than one block of the card
TURN = (0.3, QUIET, N), (1, SPEECH, N), (8, QUIET, N)  # quiet for as long as a slow reply takes
drive(*TURN, cues=CUES, slow=0.3)
assert phases() == [0.25, 1, 0.5], phases()          # a slow voice: heard, the reply, over
drive(*TURN, cues=CUES)
assert phases() == [1, 0.5], phases()                # the reply was ready when you finished: no "heard"
drive(*TURN[:2], (1.6, QUIET, N), (1, SPEECH, N), (7, QUIET, N), cues=CUES, barge=s2s.BARGE_S)
assert phases() == [1, 0.75, 1, 0.5], phases()       # talked over: the reply is cut, stop; then the next one, over
said = drive(*TURN[:2], (1.6, QUIET, N), (1, SPEECH, N), (7, QUIET, N), cues=CUES)
assert phases() == [1, 0.5] and len(said) == 2, phases()  # it cannot be interrupted: nothing changes
typed.put("hello there")
drive((8, QUIET, N), typed=typed, cues=CUES, slow=0.3)
assert phases() == [0.25, 1, 0.5], phases()          # a typed line is a turn like any other
said = drive(*TURN[:2], (1.2, QUIET, N), (1, SPEECH, N), (8, QUIET, N), cues=CUES, slow=0.5, barge=s2s.BARGE_S)
assert phases() == [0.25, 0.75, 0.25, 1, 0.5], phases()  # cut in while it was still thinking: stop, and start over
assert len(said) == 3 and said[1].startswith("heard") and said[2] == FULL, said  # both things said, one reply


def broken(messages, max_tokens=200):
    raise RuntimeError("the LLM server went away")
    yield


s2s.llm_tokens = broken
said = drive(*TURN, cues=CUES)
assert phases() == [0.625] and len(said) == 1, (phases(), said)  # a failed turn is heard to fail
s2s.llm_tokens = lambda messages, max_tokens=200: iter(["One two three four. ", "Five six seven eight."])

# --- emit(): what a live display (S2S_EVENTS) is told, in order --------------------------------------------------------
got, emit = [], s2s.emit
s2s.emit = lambda e, **fields: got.append((e, fields))
try:
    drive(*TURN[:2], (1.6, QUIET, N), (1, SPEECH, N), (7, QUIET, N), barge=s2s.BARGE_S)  # talked over, then answered
finally:
    s2s.emit = emit
json.dumps(got)                                       # plain JSON: no numpy numbers
order = [(e, f.get("text", "")[:5]) for e, f in got if e in ("ready", "commit", "you", "say", "barge")]
assert order == [("ready", ""), ("commit", ""), ("you", "heard"), ("say", "One t"), ("barge", ""), ("commit", ""),
                 ("you", "heard"), ("say", "One t"), ("say", "Five ")], order  # "you" only once its turn is committed
assert [e for e, _ in got].count("first") == 2 and all(f["s"] == 2.15 for e, f in got if e == "say"), got  # 2 s + pause
assert all(f["took"] == [0.0, 0.0] for e, f in got if e == "you"), got  # isolation (0: skipped) and ASR seconds
assert any(e == "mic" and f["p"] >= 0.5 for e, f in got) and any(e == "out" and f["v"] > 0 for e, f in got)
log = Path(tempfile.mkdtemp()) / "events.jsonl"
log.write_text("the last session\n")
s2s.EVENT_LOG, writer = str(log), threading.Thread(target=s2s._write_events)
writer.start()
s2s.emit("ready")
s2s.emit("you", text="hello")
s2s._events.put(None)
writer.join(2)
s2s.EVENT_LOG = None
assert [json.loads(line) | {"t": 0} for line in log.read_text().splitlines()] == \
    [{"t": 0, "e": "ready"}, {"t": 0, "e": "you", "text": "hello"}], log.read_text()  # a new file, line by line

# --- reply(): a reply that is stopped hangs up on the LLM server, which then stops writing ----------------------------
class Slow(BaseHTTPRequestHandler):
    """A chat-completions server that streams a word every 20 ms and notes when the client goes away."""
    gone = threading.Event()

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for i in range(500):
                self.wfile.write(b'data: {"choices": [{"delta": {"content": "word%d. "}}]}\n\n' % i)
                self.wfile.flush()
                time.sleep(0.02)
        except OSError:
            Slow.gone.set()

    def log_message(self, *args):
        pass


llm_server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
threading.Thread(target=llm_server.serve_forever, daemon=True).start()
s2s.llm_tokens, s2s.LLM = llm_tokens, f"http://127.0.0.1:{llm_server.server_port}"
b, got = Bot(), []
for x, _ in b.reply("hi", stop=lambda: len(got) >= 3):   # stopped after three sentences of the five hundred
    got.append(x)
assert got == ["word0.", "word1.", "word2."] and Slow.gone.wait(2), got  # the server saw the client go, at once
llm_server.shutdown()
s2s.llm_tokens = lambda messages, max_tokens=200: iter(["One two three four. ", "Five six seven eight."])

# --- reply(): a voice that gives up mid-sentence (Stopped) ends the reply there ---------------------------------------
b, calls = Bot(), []


def cut(text, stop=lambda: False):
    calls.append(text)
    if len(calls) == 2:
        raise s2s.Stopped
    return np.ones(100, np.float32)


b.speak = cut
assert [x for x, _ in b.reply("hi")] == ["One two three four."] and len(calls) == 2
assert b.history[-1]["content"] == "One two three four.", b.history  # what was synthesized, not what was written
voice, polled, flag = S2S.__new__(S2S), [], lambda: True
voice.big, voice.voice = True, "Claire"
voice.tts = SimpleNamespace(generate=lambda text, **kw: polled.append(voice.stop) or np.zeros(1, np.float32))
S2S.speak(voice, "Hi.", flag)
assert polled == [flag] and voice.stop() is False     # polled during the call; a later call meets no stale stop


# --- reply(): the mood leads every sentence the big voice says; the history keeps the raw reply -------------------
JOY = ["[joyful]", " Oh,", " that is wonderful", " news! <laugh>", " I am so happy", " for you."]
s2s.llm_tokens = lambda messages, max_tokens=200: iter(JOY)
for big, want in [(True, ["[joyful] Oh, that is wonderful news!", "[joyful] <laugh> I am so happy for you."]),
                  (False, ["Oh, that is wonderful news!", "I am so happy for you."])]:
    b = Bot()
    b.big = big
    got = [s for s, _ in b.reply("Guess what, I got the job!")]
    assert b.spoken == want, b.spoken
    assert got == ["[joyful] Oh, that is wonderful news!", "<laugh> I am so happy for you."], got  # console, Player
    assert b.history[-1]["content"] == "".join(JOY).strip(), b.history  # token for token: the server's cache holds
b, b.big = Bot(), True
s2s.llm_tokens = lambda messages, max_tokens=200: iter(["[happy] Sure thing. ", "<chuckle>. ", "Bye now."])
assert [s for s, _ in b.reply("hi")] == ["[happy] Sure thing.", "<chuckle>.", "Bye now."]  # "<chuckle>." is not lost...
assert b.spoken == ["Sure thing.", "Bye now."], b.spoken  # ...just not voiced; an unknown mood is dropped, sets none
assert b.history[-1]["content"] == "[happy] Sure thing. <chuckle>. Bye now.", b.history


# --- compact(): a rolling summary in the system message, the newest messages kept word for word ----------------------
asked = []


def llm(messages, max_tokens=200):
    asked.append(messages)
    return iter(["[mundane] The user ", "likes tea."] if messages[-1]["content"] == s2s.SUMMARIZE else
                ["One two three four. ", "Five six seven eight."])


s2s.llm_tokens = llm
b = Bot()
b.history += [{"role": r, "content": f"{r} {i} " + "x" * 30} for i in range(5) for r in ("user", "assistant")]
old = list(b.history)
assert not b.compact() and b.history == old and not asked                    # short enough: nothing happens
s2s.CTX_TOKENS = 10
b.history = [old[0], *old[-2:]]
assert not b.compact() and not asked                                          # fewer than KEEP messages: no-op
b.history, n = list(old), 0


def tired():
    global n
    n += 1
    return n > 1


assert not b.compact(stop=tired) and b.history == old                         # stopped mid-summary: untouched
assert asked[-1] == old + [{"role": "user", "content": s2s.SUMMARIZE}]        # it only extended the cached prompt
assert b.compact()
assert b.history[0] == {"role": "system", "content": s2s.SYSTEM + "\n\nSummary of the conversation so far: The user "
                        "likes tea."}, b.history[0]                             # the tags came off
assert b.history[1:] == old[-4:] and b.history[1]["role"] == "user", b.history
b.history += old[1:4]                                                         # ends with a user message: the kept part
assert b.compact() and b.history[1:] == old[1:4], b.history                   # [a, u, a, u] kept from u on
assert asked[-3][0]["content"].count("Summary") == 1 == b.history[0]["content"].count("Summary")  # rolled, not stacked
s2s.llm_tokens = lambda messages, max_tokens=200: iter(["Understood. ", "Pausing now."])
b.history = list(old)
assert not b.compact() and b.history == old                                   # a chat reply is not notes: untouched
s2s.llm_tokens = llm
b.history, s2s.CTX_MAX = list(old), 10
list(b.reply("hello"))                                                        # too long and never compacted: one cut
assert b.history[:-2] == [old[0]] + old[-4:] and b.history[-2]["content"] == "hello", b.history
s2s.CTX_TOKENS, s2s.CTX_MAX = 2000, 5000
s2s.llm_tokens = lambda messages, max_tokens=200: iter(["One two three four. ", "Five six seven eight."])

# Idle compaction: two turns, a third cut short by a barge-in, a fourth, then quiet. The cut reply is summarized as
# what was played, never as what was generated: the history is settled before compact() reads it.
s2s.llm_tokens, s2s.CTX_TOKENS, asked[:] = llm, 1, []
said = drive((0.3, QUIET, N), (1, SPEECH, N), (6, QUIET, N), (1, SPEECH, N), (6, QUIET, N), (1, SPEECH, N),
             (1.6, QUIET, N), (1, SPEECH, N), (10, QUIET, N), barge=s2s.BARGE_S)
summaries = [m for m in asked if m[-1]["content"] == s2s.SUMMARIZE]
replies = [m["content"] for m in summaries[-1] if m["role"] == "assistant"]
assert drive.bot.history[0]["content"].endswith("so far: The user likes tea."), drive.bot.history[0]
assert drive.bot.history[1]["role"] == "user" and said[-1] == FULL, said
assert FULL in replies and any(r.endswith("—") and "Five" not in r for r in replies), replies
assert all(m["content"] in (FULL, *replies) for x in summaries for m in x if m["role"] == "assistant"), summaries
s2s.CTX_TOKENS = 2000


# --- echo cancellation (--aec), offline: the "mic" hears the reply through a synthetic room --------------------------
# This proves the plumbing and the thresholds on a linear echo. It cannot stand in for real speakers in a real room.
def at_16k(name):
    wav, sr = sf.read(Path(__file__).parent / "samples" / name, dtype="float32")
    return resample_poly(wav, MIC_SR, sr).astype(np.float32)


def through_room(x, delay=0.04, gain=0.3, reverb=0.2):
    """What a mic picks up of `x` from the speakers: later, quieter, with a decaying tail."""
    d = int(delay * MIC_SR)
    ir = np.zeros(d + int(reverb * MIC_SR), np.float32)
    ir[d] = gain
    k = np.arange(len(ir) - d - 1)
    ir[d + 1:] = rng.normal(0, 1, len(k)) * np.exp(-k / (reverb / 5 * MIC_SR)) * gain * 0.15
    return np.convolve(x, ir)[:len(x)].astype(np.float32)


def barge_ins(blocks):
    """Seconds into the stream at which turns() would interrupt a speaking bot."""
    prob, out, t = silero(), [], 0.0

    def frames():
        nonlocal t
        for x in blocks:
            t += BLK
            yield x, prob(x), True
    for event, _ in turns(frames(), barge=s2s.AEC_BARGE_S):
        out += [t] * (event == "barge")
    return out


far = at_16k("reply.wav")
far = far[:len(far) // 480 * 480]                    # the bot's reply, as played
echo = through_room(far) + room(len(far) / MIC_SR)   # ...and as the mic hears it
user, START = 2.5 * speech[voiced[0]:voiced[-1] + 1], 3.0  # someone nearby, louder than the echo, 3 s into the reply
both = echo.copy()
both[int(START * MIC_SR):][:len(user)] += user[:len(both) - int(START * MIC_SR)]
raw = lambda near: (near[i:i + BLOCK] for i in range(0, len(near) - BLOCK + 1, BLOCK))
clean = lambda near: cancelled((near[i:i + 480], far[i:i + 480]) for i in range(0, len(far), 480))
assert barge_ins(raw(echo)), "the echo should be loud enough to fool the VAD"  # no canceller: it interrupts itself
assert not barge_ins(clean(echo)), barge_ins(clean(echo))                     # with it: its own voice is no barge-in
got = barge_ins(clean(both))
assert got and START < got[0] < START + 1.6, got                              # ...and a person talking over it still is
# The same at the rate the live stream runs at: cancelled at 48 kHz, handed on at 16 kHz.
far48, up = resample_poly(far, 3, 1).astype(np.float32), lambda x: resample_poly(x, 3, 1).astype(np.float32)
clean = lambda near: cancelled(((near[i:i + 1440], far48[i:i + 1440]) for i in range(0, len(far48), 1440)),
                               sr=s2s.OUT_SR)
assert sum(len(x) for x in clean(up(echo))) // BLOCK == len(far) // BLOCK       # a third of the samples come out
assert not barge_ins(clean(up(echo))), barge_ins(clean(up(echo)))
got = barge_ins(clean(up(both)))
assert got and START < got[0] < START + 1.6, got
check = s2s.mic_check()
for _ in range(60):
    check(room(BLK))                                                          # a quiet room is not a blocked mic
try:
    for _ in range(40):
        check(np.zeros(BLOCK, np.float32))
    raise AssertionError("a second of exact zeros must stop the run")
except SystemExit as e:
    assert "Microphone" in str(e)

# --- the voice in another process (S2S_TTS_URL): tts_server.py and its client, over real HTTP, with a stub model -----
asked, ramp = [], np.linspace(-1, 1, 2400, dtype=np.float32)


def generate(text, **kw):
    asked.append((text, kw))
    if not text:
        raise RuntimeError("the model produced no audio tokens")
    return ramp


voice_server = tts_server.server(SimpleNamespace(sample_rate=24000, generate=generate), 0)
threading.Thread(target=voice_server.serve_forever, daemon=True).start()
far = RemoteTTS(f"http://127.0.0.1:{voice_server.server_port}")
assert far.sample_rate == 24000
got = far.generate("[joyful] Hi.", voice="Claire", max_new_tokens=200, use_reference_prompt=True)
assert got.dtype == np.float32 and (got == ramp).all()                        # the samples arrive bit for bit...
assert asked == [("[joyful] Hi.", dict(voice="Claire", max_new_tokens=200, use_reference_prompt=True))], asked
try:
    far.generate("")
    raise AssertionError("a failed sentence must raise in the client")
except s2s.httpx.HTTPStatusError as e:
    assert "no audio tokens" in e.response.text                               # ...a failure reaches the caller...
assert (far.generate("Still there.") == ramp).all()                           # ...and the server lives on
voice_server.shutdown()

# --- S2S.hear() through an ASR server (S2S_ASR_URL), with the server stubbed -----------------------------------------
posted, content = {}, "[Calm]Hello ((there)).[/Calm] [Pause_long] Hi. [Accent='american-english']"
answer = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": content}}]})
s2s.ASR_URL, s2s.httpx.post = "http://asr", lambda url, json, timeout: posted.update(json) or answer
ear = SimpleNamespace(isolate=None)
assert S2S.hear(ear, speech) == "[Calm]Hello ((there)).[/Calm] [Pause_long] Hi."  # the marks stay, the accent goes...
system, user, prefill = posted["messages"]                                    # ...and the trained prompt went out
assert system == {"role": "system", "content": "Reference Transcript: \nEnriched Transcript:"}, system
assert user["content"][0]["input_audio"]["format"] == "wav" and prefill["content"] == "language English<asr_text>"
content = "[breath] [Accent='american-english']"
assert S2S.hear(ear, speech) == ""                                            # markup but no words: not a turn
assert S2S.timing(ear).startswith("[ASR ")                                    # S2S_ISOLATE=0
content, isolated = "Hi. [Accent='american-english']", []
ear.isolate = lambda audio, sr: isolated.append(1) or audio * 0.5             # half the level: a voice was there
assert S2S.hear(ear, speech) == "Hi." and not isolated and ear.took[0] == 0   # a clean turn: not isolated
assert S2S.timing(ear).startswith("[isolation skipped, ASR ")
noisy = speech + rng.normal(0, 0.01, len(speech)).astype(np.float32)          # the same turn over a fan
assert S2S.hear(ear, noisy) == "Hi." and isolated and ear.took[0] > 0         # ...is
assert S2S.timing(ear).startswith("[isolation 0.")
posted.clear()
ear.isolate = lambda audio, sr: audio * (s2s.QUIET / 2)                       # it kept almost nothing: only background
assert S2S.hear(ear, noisy) == "" and not posted                              # ...so the ASR is never asked
isolated[:] = []
ear.isolate = lambda audio, sr: isolated.append(1) or audio
assert S2S.hear(ear, np.zeros(MIC_SR, np.float32)) == "Hi." and isolated and posted  # warm-up zeros: both run


def oom(audio, sr):
    raise RuntimeError("CUDA out of memory. Tried to allocate 1.67 GiB")


ear.isolate = oom
assert S2S.hear(ear, noisy) == "Hi." and ear.isolate is None                  # no room for it: the turn goes on without
assert S2S.timing(ear).startswith("[ASR ")                                    # ...and so does the session
ear.isolate = lambda audio, sr: (_ for _ in ()).throw(RuntimeError("shape mismatch"))
try:
    S2S.hear(ear, noisy)
    raise AssertionError("any other isolator error must propagate")
except RuntimeError as e:
    assert str(e) == "shape mismatch", e

print("ok: turn events, real-audio endpointing, comma splits, voice markup, playback gating, the sound files, phase sounds in the "
      "player and in a conversation, turning the reply down, history after cancel, barge-in and typed input, cutting "
      "in while it thinks, the event log for a live display, hanging up on the LLM, a voice stopped mid-sentence, "
      "mood carry-over and raw history, compaction and the hard cut, idle summary after a barge-in, echo "
      "cancellation on a synthetic room at 16 and 48 kHz, the blocked-mic check, the voice server round trip, the "
      "ASR server request, marks kept, when to isolate, the silence gate, isolator out of memory")
