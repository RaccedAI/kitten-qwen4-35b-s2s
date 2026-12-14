---

license: other
license_name: mixed-apache-2.0-and-stellon-labs-community
license_link: https://huggingface.co/RaccedAI/kitten-qwen4-35b-s2s/blob/main/NOTICE
language:

- en
pipeline_tag: audio-to-audio
tags:
- speech-to-speech
- voice-assistant
- cascaded
- automatic-speech-recognition
- text-to-speech
- emotion
- voice-isolation
- barge-in
- echo-cancellation
- llama.cpp
- on-device

---

![kitten-qwen, voice-to-voice LLM](https://huggingface.co/RaccedAI/kitten-qwen4-35b-s2s/resolve/main/logo.webp)

# Kitten + Qwen4-35B-A3B speech-to-speech

A local voice assistant: you talk (or type), it answers out loud, and you can talk over it to stop it. It hears how you said something as well as what you said, answers in a voice that can sound happy, tender or stern, cleans up a noisy microphone first, marks the phases of the conversation with short sounds, and summarizes old turns instead of forgetting them. It is sized for an Apple Silicon Mac with 32 GB of memory that runs nothing else, and it also runs on Linux with an NVIDIA GPU of 24 GB or more.

**This is a pipeline of existing models, not one end-to-end speech model.** [Kitten ASR Small Enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) turns your speech into text and marks how it was said, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (a Q3_K_M GGUF by [bartowski](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF), served by llama.cpp) writes the reply, and [KittenTTS 2](https://huggingface.co/KittenML/kitten-tts-2) (1.7B, with its audio decoder from [Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo)) speaks it with emotion. A smaller voice, [KittenTTS 2 nano](https://huggingface.co/KittenML/kitten-tts-2-nano), is included as a fast fallback. [Inworld Voice Isolator](https://huggingface.co/inworld/voice-isolator) removes background sound from your microphone audio, [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) and Silero VAD decide when you have finished talking, and WebRTC's echo canceller keeps the assistant from hearing itself. All the weights are in this repository (about 33.7 GB), with the code that chains them.

It is the successor of [kitten-qwen3.8-27b-s2s](https://huggingface.co/RaccedAI/kitten-qwen3.8-27b-s2s). What is new: the language model, interruption by voice on plain speakers as the default, the phase sounds, and a smaller memory footprint for the speech models.

**Powered by KittenML.**

*Unofficial community project. Not affiliated with or endorsed by KittenML, Stellon Labs, Alibaba/Qwen, bartowski, Inworld, Resemble AI, Daily or Suno.*

## Listen

All clips are synthetic. The question is KittenTTS 2's voice Bruno with an `[excited]` tag. The reply is the pipeline's own answer, spoken in the default voice, Claire. The third clip is the question again with synthetic chords, noise and a second synthetic voice added, louder than the voice (see Voice isolation). The fourth is a whole exchange with an interruption and the phase sounds (see Talking over it).

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen4-35b-s2s/resolve/main/samples/question.wav" type="audio/wav"></audio>

> I just got the job I wanted. How should I celebrate tonight?

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen4-35b-s2s/resolve/main/samples/reply.wav" type="audio/wav"></audio>

> That's absolutely wonderful news, congratulations! You should treat yourself to somewhere you love eating. Maybe call your closest friends and share the big news tonight.

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen4-35b-s2s/resolve/main/samples/question_noisy.wav" type="audio/wav"></audio>

> The same question under background that is louder than the voice.

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen4-35b-s2s/resolve/main/samples/interruption.wav" type="audio/wav"></audio>

> `ready`. "I just got the job I wanted. How should I celebrate tonight?" `heard`. "That's incredible news, congratulations!", and as the next sentence starts: "Wait, sorry. What is an easy dessert I could make at home instead?" The reply drops, then stops: `stop`. `heard`. "How about chocolate chip cookies? They're simple and crowd-pleasing." `over`.

That fourth clip was rendered by the pack itself in real time, with the waits it really has on an M1 Pro. Only the room is simulated: the user is the voice Bruno again, and the path from the speakers to the microphone is an impulse response measured on that Mac, with the user 8 dB louder at the mic than the reply. The turn-taking, the echo canceller, the recognizer, the LLM, the voice and the phase sounds are the code in this repository. Its console:

```
you: [excitement]I just got the job I wanted. How should I celebrate tonight?[/excitement]  [isolation skipped, ASR 0.96s]
bot: [excited]That's incredible news, congratulations!
     [first audio 4.98s after you stopped]
bot: <laugh> You should treat yourself to somewhere you love.
     [interrupted]
you: Wait, sorry. [Pause_medium] What is an (easy) dessert I could make at home instead?  [isolation skipped, ASR 0.92s]
bot: [mundane]How about chocolate chip cookies?
     [first audio 4.57s after you stopped]
bot: They're simple and crowd-pleasing.
```

Afterwards the conversation holds `[excited]That's incredible news, congratulations!` as the first reply: the sentence that was cut after its laugh is not in it.

## Quick start

Needs [uv](https://docs.astral.sh/uv/), llama.cpp 1.1.1 or newer (the first release that reads Qwen4), an Apple Silicon Mac with 32 GB of memory and nothing else heavy running, and about 36 GB of disk. See Memory below. On Linux with an NVIDIA GPU the setup differs: see Linux with an NVIDIA GPU.

```sh
brew install llama.cpp                               # or: brew upgrade llama.cpp
hf download RaccedAI/kitten-qwen4-35b-s2s --local-dir kitten-qwen4-35b-s2s
cd kitten-qwen4-35b-s2s
bash run.sh                                          # talk, or type a line; talk over it to stop it; Ctrl-C quits
bash run.sh --headphones                             # the same on headphones, without echo cancellation
bash run.sh --no-interrupt                           # it does not listen while it speaks
bash run.sh samples/question.wav reply.wav           # one turn from a recording, no mic needed
bash run.sh "What should I cook tonight?" reply.wav  # one turn from typed text
S2S_TTS=models/kitten-tts-2-nano bash run.sh         # the fast voice
```

The first run creates `.venv` and installs the pinned packages; after that nothing is downloaded (`run.sh` sets `HF_HUB_OFFLINE=1`). The first live run asks for microphone access for your terminal app.

From Python, in the same folder (the LLM server must be running; `run.sh` starts one, or set `S2S_LLM`):

```python
import numpy as np, soundfile as sf
from s2s import S2S

bot = S2S()
audio, sr = sf.read("samples/question.wav", dtype="float32")
chunks = [wav for sentence, wav in bot.reply((audio, sr))]  # or bot.reply("typed text")
sf.write("reply.wav", np.concatenate(chunks), bot.sample_rate)
bot.compact()  # between turns: summarize the old part of a long conversation
```

`bash pull_models.sh` fetches `models/` from this repository. `bash pull_models.sh --upstream` instead rebuilds `models/` from the seven original repositories at the pinned revisions and checks the SHA-256 of the five large weight files.

## What is inside

| Job | Model | Where | Size | License |
|---|---|---|---|---|
| Hears | [Kitten ASR Small Enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) (780M parameters) | `models/kitten-asr-small-enhanced/` | 1.58 GB | Apache-2.0 |
| Thinks | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Q3_K_M GGUF by [bartowski](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF), text only | `models/Qwen4-35B-A3B-Q3_K_M.gguf` | 29.72 GB | Apache-2.0 |
| Speaks, with emotion (default) | [KittenTTS 2](https://huggingface.co/KittenML/kitten-tts-2) (1.7B), 115 voices, default Claire | `models/kitten-tts-2/` | 1.03 GB | Stellon Labs Community License |
| Its audio decoder | S3Gen from [Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | `models/chatterbox-turbo/` | 1.06 GB | MIT |
| Speaks, fast fallback | [KittenTTS 2 nano](https://huggingface.co/KittenML/kitten-tts-2-nano), English, no emotion in the voice | `models/kitten-tts-2-nano/` | 29 MB | Apache-2.0 |
| Cleans the microphone audio | [Inworld Voice Isolator v1](https://huggingface.co/inworld/voice-isolator) (offline checkpoint) | `models/voice-isolator/` | 256 MB | Apache-2.0 |
| Knows when you are done | [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) | `models/smart-turn-v3.2-cpu.onnx` | 8.7 MB | BSD-2-Clause |
| Marks the phases | five short sounds, made for this pack with [Suno](https://suno.com) | `sounds/` | 248 KB | Apache-2.0 |

Silero VAD and WebRTC's audio processing come with their pip packages (MIT and Apache-2.0). `config.json` records the source repository and revision of every bundled file. `models/kitten-tts-2/voices/voices.json` lists the 115 voices. The nano voices are Eleanor, Martha, Serena (its default here), Iris, Grace, Edith, Otis, Vincent, Max and Danny.

**About the size of the language model.** Qwen4-35B-A3B is a mixture of experts: 35B parameters, of which about 3B work on any one token, so it writes much faster than a dense model of its size. Next to those it has a 20B n-gram embedding table and 2B draft (MTP) layers. The 29.72 GB file holds all three; the table is 11.5 GB of it, and llama.cpp reads its rows from disk as they are needed instead of keeping it in memory. The vision projector is not included, so the model is text only.

The "Use this model" buttons the Hub shows for llama.cpp, Ollama or LM Studio run only the text model in this repo, not the voice pipeline.

## Talking over it

You can interrupt the assistant by speaking, on plain speakers, without a flag.

- **It does not hear itself.** Mic and speakers run as one 48 kHz stream, and WebRTC's echo canceller (the one browsers use for calls) is told exactly what was played, phase sounds included. What is left of the reply in the mic is too little for the speech detector.
- **It turns down, then stops.** After 0.1 s of your speech over the reply (`DUCK_S`) the reply drops by 18 dB (`DUCK`). An echo canceller hears a voice badly when the echo is as loud as the voice, and well when the voice is clearly louder, so turning the reply down is what lets it hear you. If you go on for 0.8 s in all (`AEC_BARGE_S`), the reply stops, with a 10 ms fade and the "stop" sound. If it was only an "mm-hm" or a cough, the reply comes back up.
- **Everything stops, not only the sound.** The LLM request is closed, and llama-server cancels the reply it was writing (within 40 ms of the hang-up in a check with a long reply). On a Mac the voice stops synthesizing within a token, 0.01 to 0.2 s after being told in two tries; this matters before the reply too, because an attempt at answering that you overtook by talking on gives the GPU back at once.
- **It remembers what you heard.** The conversation keeps only the part of the reply that was played: the sentences you heard out, and of the one that was cut as many words as its audio got through, ending in "—". Your interruption is transcribed from its first word, the part you said over the reply included.
- **You can cut in while it thinks.** Speech after your turn was taken but before the reply starts cancels that reply; both things you said are in the conversation when it answers.

`--headphones` skips the echo canceller: there is no echo to cancel, the voice plays at its own 24 kHz stream, and 0.5 s of speech (`BARGE_S`) stops it. `--no-interrupt` is the behaviour of the earlier pack's default: the assistant does not listen while it speaks. Use it where other voices or a television would keep interrupting it.

Measured with `bench/bench_bargein.py` on an M1 Pro's own speakers and microphone, in a quiet room (-53 to -64 dBFS at the mic). The bench runs the conversation loop with the 15.5 s sample reply as the reply, and from 3 s in a second voice, the sample question, talks over it. That voice comes out of the same speakers but is kept from the canceller, so to the canceller it is a person in the room. One run per cell:

| Output volume | 38% | 60% |
|---|---|---|
| The reply at the mic, before and after cancelling | -37.9 and -53.4 dBFS | -29.2 and -50.5 dBFS |
| The reply alone | played to its end | played to its end |
| Talker 6 dB louder than the reply at the mic: turned down, stopped | after 0.56 s, 1.25 s | after 0.39 s, 1.08 s |
| Talker as loud as the reply | 0.52 s, 1.21 s | 0.33 s, 1.02 s |
| Talker 6 dB quieter than the reply | 0.59 s, 1.28 s | 0.49 s, 1.15 s |

In all six runs with a talker, the talker's two sentences were transcribed whole, the words spoken over the reply included. Turning the reply down first is what makes the quiet talker work: in runs of the same test before that was added, a talker as loud as the reply stopped it after 2.2 and 3.8 s, and one 6 dB quieter after 4.4 s, in a pause of the reply, with the first sentence lost.

A typed question to the running app on the same speakers played `ready`, `heard`, three spoken sentences and `over` in that order, and the reply did not interrupt itself.

Limits: see the limitations at the end. In short, it cannot tell your voice from another one in the room, and at high speaker volume your voice has to compete with the reply.

## Phase sounds

A cascaded assistant on a laptop is silent for seconds at a time, and silence does not say whether it heard you, is still working, or is waiting for you. Five short sounds mark where one phase ends and the next begins:

| Sound | When | Meaning |
|---|---|---|
| `ready` | once, when the models are loaded | go ahead |
| `heard` | your turn is taken and there is nothing to say yet | it heard you and is working on the reply; when the reply is ready the moment you finish, it just starts |
| `over` | behind the last sentence of a reply | your turn; also after a turn in which it heard no words |
| `stop` | you talked over the reply and it stopped | it is listening |
| `error` | a turn failed | say it again; the console has the reason |

They are files in `sounds/`, played through the same stream as the voice, so the echo canceller removes them from the mic like the voice. Replace a file to change a sound, set `CUE_GAIN` in `s2s.py` to make them all louder or softer, and `S2S_CUES=0` to have none. One-turn runs (`run.sh IN.wav OUT.wav`) never contain them.

The sounds were generated with [Suno](https://suno.com)'s Sounds from text descriptions ("a single very soft high glass-bell ping", "two quick woodblock hits"), eighteen takes in all, and five were cut to their first event, faded and levelled to sit 4 to 8 dB under the voice. The chimes mark the ordinary flow (`ready` rises over a second, `heard` is low and mellow, `over` is an octave higher and bright), and wood and a low thump mark the exceptions (`stop` is one knock of 0.2 s; `error` is a low thud played three times faster, twice, so that a laptop's speakers can reproduce it). The lengths are 1.0, 0.46, 0.41, 0.2 and 0.51 s.

## Emotion and prosody

**Emotion in.** The recognizer does not only write down your words, it marks how you said them. This pipeline passes those marks to the LLM instead of throwing them away. A real console line:

```
you: [excitement]I just got the job I wanted. How should I celebrate tonight?[/excitement]
```

A span such as `[Happy]...[/Happy]` or `[Whispering]...[/Whispering]` gives the emotion or the delivery of the words inside it, `((word))` marks emphasis, and `[Pause_long]`, `[Chuckle]` and `[Sigh]` are pauses and sounds. The system prompt tells the LLM what they mean and not to repeat them.

**Emotion out.** The LLM opens each reply with one mood tag that the expressive voice understands: `[mundane] [joyful] [excited] [tender] [sad] [contemplative] [surprised] [nervous] [stern] [angry]`. Where a person would, it may add `<laugh> <sigh> <gasp> <giggle> <um>` and `(((emphasis)))`. A reply on the console:

```
bot: [excited]That's absolutely wonderful news,
bot: congratulations!
bot: You should treat yourself to somewhere you love eating.
bot: Maybe call your closest friends and share the big news tonight.
```

To `[Sad]My dog died yesterday.[/Sad]` it wrote `[sad] Oh, I'm so sorry for your loss. <sigh> Losing a dog is like losing family.`

The code keeps only markup the voice knows, because anything else in brackets would be read aloud. The voice takes one mood per call, so the mood is repeated for every sentence. A sound tag gets a space on both sides: this LLM sometimes glues one to a word, and `<gasp>Congratulations!` came out of the voice as gibberish in 5 of 5 tries, `<gasp> Congratulations!` as itself in 5 of 5. With the nano voice all markup is removed before speaking.

As a round trip, the spoken sample reply was fed back into the recognizer, which heard: `[Happy]That's ((absolutely wonderful)) news. [Pause_long] Congratulations. [Pause_long] You should treat yourself to somewhere you ((love)) eating. [Pause_long] Maybe call your closest friends and share the ((big)) news tonight.[/Happy]`.

Be realistic about it. KittenML calls these tags beta: they steer delivery rather than guarantee it. Laughs, sighs and emphasis are clear. The difference between two moods on a neutral sentence is mostly pacing. And the recognizer's emotion marks follow the meaning of the words as much as the sound of the voice.

## Voice isolation

Each utterance can be cleaned before recognition, so the words and the emotion marks come from the voice alone. Because isolation costs time, it runs only when the turn has audible background: when the last 0.15 s of the turn is louder than 6% of its overall level (the constant `NOISY`). `S2S_ISOLATE=0` turns it off. If what is left after isolation is under 10% of the turn's level (`QUIET`), the turn is treated as background only and ignored.

With `samples/question_noisy.wav`, the sample question under synthetic background that is louder than the voice, the pipeline hears `I just got the job I wanted. [Pause_medium] How should I celebrate tonight?` with the isolator, and `[Sad][Whispering]I just got the job I want. [Pause_long] How could I ((fail)) them tonight?[/Whispering][/Sad]` with `S2S_ISOLATE=0`.

The isolator works through a turn in chunks of 4 s (`ISOLATE_S`). Its working memory grows with the chunk: on the M1 Pro 2.1 GB at 4 s, against 3.2 GB for a 6 s turn and 4.5 GB for longer ones at its own default, for about a third more time (2.7 s instead of 2.0 s for the 5.9 s sample). Next to a 30 GB model the memory is worth more than the time.

Limits:

- With milder background (10 dB below the voice) the recognizer produced the same transcript with and without the isolator, in the earlier pack's measurements.
- The isolator keeps the loudest voice, so a second talker at a similar level is not removed.

## Context compression

Instead of forgetting old turns, the assistant summarizes them. Once the conversation passes about 2,000 tokens (`CTX_TOKENS`, estimated as characters divided by 3), the LLM is asked, while nobody is talking and the last reply has finished playing, to write notes of under 80 words. The notes have to begin with "The user": a reply that does not is not a summary (this LLM sometimes answers "Understood. Pausing now." instead), so it is dropped and the next quiet moment tries again. The conversation then continues as the system prompt, the summary and the last 4 messages (`KEEP`), and the next summary folds the previous one in. If a new turn arrives meanwhile, the attempt is abandoned at no cost, unless the context is above about 5,000 tokens (`CTX_MAX`, of the server's 8,192), in which case that one turn waits.

From Python, call `bot.compact()` between turns. If it is never called, `reply()` cuts the history to the last 4 messages once it passes `CTX_MAX`.

It is built this way so the LLM server can reuse its cache: the request that asks for the summary is the unchanged conversation plus one question.

`bench/bench_context.py` checks that nothing important is lost. It lowers the threshold to 600 so compression triggers quickly, then runs 14 turns, of which the first three state a name, a city, a dog's name and an allergy, followed by two recall questions. On the M1 Pro it passed four times out of four: 10 to 13 compressions, the context at 523 to 621 estimated tokens after each, and both recall questions answered correctly every time (for example "Your dog's name is Biscuit, and you live in beautiful Lisbon!" and "Your name is Marguerite, and you're allergic to peanuts!"). One summary took 4.3 to 7.3 s. A normal turn made the server read only its 16 to 27 new tokens, the summary request 126, and a compression was followed by one re-read of 450 to 514 tokens, which took 2 s.

Four conversations say little, so the summary request was counted over many on the NVIDIA hosts (see Linux with an NVIDIA GPU), and that changed it. An earlier, shorter wording had passed its one conversation on the Mac and then kept all four facts in only 10 of 20 there. In the others the LLM answered "Understood. Pausing now." in place of the notes, left the earlier summary out of the new one, or wrote "Marguerite lives in Lisbon" and later did not take Marguerite for the person it was talking to. The current wording asks for notes that begin with "The user", tells the LLM to start from the earlier summary, and puts what you told it about yourself first; the code drops a reply that does not begin that way. With it all four facts were kept in 27 of 27 conversations on an A40, and about one reply in a hundred was dropped. The request is 126 tokens instead of 75, and a summary takes 1.5 to 2.1 s on that A40.

## How it stays responsive

- **It starts answering before it is sure you are done.** After 0.2 s of silence the speech is transcribed and the reply is prepared in the background. If you keep talking, that attempt is dropped, and on a Mac it lets go of the GPU within a token of the voice; if you stay quiet, the reply is ready to play.
- **It judges whether you sound finished.** Smart Turn listens to how the turn ended: 0.8 s of silence ends a turn that sounds complete, 2 s one that does not, so a pause mid-thought is less likely to be cut off.
- **Speech starts with the first clause.** The first chunk sent to the voice may end at a comma, and later sentences are spoken as the LLM writes them, through one continuous audio stream. Later clauses of at least 6 words may also be spoken at a comma (`CLAUSE_WORDS`).
- **The language model only works with a tenth of itself.** About 3B of Qwen4-35B-A3B's 35B parameters are active per token. On the M1 Pro it writes 22 to 25 tokens a second; the dense 27B of the earlier pack wrote 8.
- **A sound fills the wait.** See Phase sounds.

## Measured

One machine, December 2026: an Apple M1 Pro with 32 GB, macOS 27.2, llama.cpp 1.1.1 (build 12977, Homebrew). The machine was not running alone: other apps were open, and about 3 GB of their memory was in swap during the runs.

Seconds from the end of your speech to the first reply audio, with the sample question replayed as if it came from the mic. Five runs per cell, median (min-max), from `bash run.sh bench/bench_latency.py 5`; the last column is the earlier pack with Qwen3.8-27B on the same machine, from its card:

| Voice and policy | Qwen4-35B-A3B | Qwen3.8-27B |
|---|---|---|
| Expressive, default (head start, first chunk may end at a comma) | 4.24 (4.08-4.60) | 8.22 (6.37-8.56) |
| Expressive, head start, whole first sentence | 4.74 (4.60-6.58) | 7.76 (6.55-7.97) |
| Expressive, fixed 0.7 s endpoint | 5.21 (4.90-6.30) | 8.40 (6.14-9.72) |
| Nano, default | 1.85 (1.84-1.92) | 2.84 (2.81-2.87) |
| Nano, head start, whole first sentence | 1.91 (1.85-2.27) | 2.83 (2.80-3.50) |
| Nano, fixed 0.7 s endpoint | 2.35 (2.30-2.73) | 3.29 (2.98-3.94) |

An earlier run of the expressive rows on the same day gave 4.59, 5.52 and 5.06 s. With a 1.2 s pause in the middle of a question, the fixed endpoint answered only the first half. The current logic waited and answered the whole question, with first audio 4.23 s (expressive) and 2.03 s (nano) after it ended.

Stage by stage:

| Stage | M1 Pro |
|---|---|
| LLM alone, tokens per second | 22 to 25 |
| LLM while the expressive voice shares the GPU | 13 to 20, median 16 |
| LLM with its draft layers, three draft tokens (llama.cpp's default) | 15 to 24 |
| LLM with its draft layers, two draft tokens | 22 to 32 |
| Reading a new turn's 16 to 27 tokens | 0.25 to 0.4 s |
| Recognizer, 4.9 s clip | 0.85 to 1.1 s |
| Isolator, 5.9 s turn (two chunks) | 2.6 s |
| Expressive voice alone, opening clause of 3.1 to 4.0 s | 2.1 to 2.3 s |
| Expressive voice alone, synthesis time / audio time | 0.46 to 0.67 |
| Nano voice, 3 s clause | 0.17 s |
| One context summary | 4.3 to 7.3 s |
| Loading: the LLM server, then the speech models | about 20 s each |

What the tables show. The language model is no longer what you wait for: at 22 to 25 tokens a second the opening clause of a reply is written in about half a second. With the expressive voice the wait is the voice, which shares the one GPU with the LLM and needs about two seconds for its first clause; with the nano voice, which runs on the CPU, it is the recognizer and the 0.8 s it takes to be sure you have finished. The model's draft layers do not pay here: with llama.cpp's default of three draft tokens it wrote slower than without them, with two a little faster in some replies, for 0.6 GB more memory, so `run.sh` leaves them off. (The bundled file was made before Qwen's update of those layers on 7 December 2026.)

### Memory

- **The LLM server holds 16.8 GB.** Of the 29.7 GB file, 16.2 GB is mapped into memory once the model has run (the n-gram table stays on disk), and the server adds 0.6 GB of its own. Because the GPU works on it, this memory is wired: macOS cannot page it out.
- **The speech models hold 6 GB,** 8.1 GB for a moment on a noisy turn (the isolator), with the expressive voice. With the nano voice it is 3 GB and 5.1 GB.
- **Together about 23 GB, 25 GB at the peak,** of 32 GB. That leaves room for macOS and little else, which is why the pack is described as running alone: with other apps open the machine put 3 GB of them into swap.
- **Where the speech side saves memory.** Before two changes the same code held 8.8 GB and peaked at 11 GB on the same turns (the earlier pack's card says 9.0 GB). The Apple-GPU caches of torch and MLX are now emptied or capped between the stages of a turn instead of left to grow, which frees about 2.5 GB and cost no time in the measurements, and the isolator works in 4 s chunks (see Voice isolation).

## Linux with an NVIDIA GPU

The pack also runs on Linux with an NVIDIA GPU. llama.cpp's CUDA build serves the LLM, and on a GPU of compute capability 7.5 or newer (RTX 20 series and later, not a V100) the expressive voice runs on kittenml's vLLM backend, from its own venv and process (`tts_server.py`, `.venv-vllm`).

- **With 45 GB of GPU memory everything fits.** With the expressive voice, first audio comes 2.55 s after you stop talking (4.24 s on the M1 Pro).
- **With 24 GB it runs with the nano voice,** 1.62 s to first audio. The LLM takes 16.7 GB of the card, and the expressive voice and the recognizer need about 8 GB more. `run.sh` sees that and switches voices, with a line that says so.

### Setup

```sh
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz
tar -xzf llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz
export LLAMA_SERVER=$PWD/llama-b12977/llama-server
cd kitten-qwen4-35b-s2s
bash run.sh samples/question.wav reply.wav
```

- **llama.cpp:** an `ubuntu-cuda` build from its [releases](https://github.com/ggml-org/llama.cpp/releases), b12969 or newer. The tested file is the one above: build 12977, the same build as Homebrew's 1.1.1 on the Mac. It finds its own libraries next to the binary, and needs the CUDA 12.8 runtime libraries (the hosts ran the `nvidia/cuda:12.8.1-devel-ubuntu24.04` image) and `libgomp1`.
- **A driver that supports CUDA 13,** for the Python packages (torch 2.15). The hosts had 595.99 and 610.57.
- **`gcc`,** for the voice on vLLM. Its first start compiles kernels and took 2.5 minutes on the A40 host; later starts took 80 s.
- **About 60 GB of disk:** 33.7 for the models, 6.1 and 8.5 for the two venvs, and 14 for uv's cache, which `uv cache clean` gives back.
- **PortAudio, for the live mode:** `apt install libportaudio2`. Without it `sounddevice` does not import. On a host with no sound devices `bash run.sh` then ends with "Could not open one 48000 Hz stream for mic and speakers together", as it should; the forms with a recording or typed text do not need it.

`run.sh` builds both venvs on uv's own Python (`--managed-python`). On these hosts Ubuntu's `python3.12` came without its headers, and a venv built on it could not compile the voice's kernels (`fatal error: Python.h: No such file or directory`): the pack then fell back to kittenml's PyTorch voice, which is about four times slower and on the A40 host answered 2.3 s later.

### Measured

Host A is an NVIDIA A40 (45 GB) with an AMD EPYC 7662, a slow single thread. Host B is an RTX 3090 (24 GB) with an AMD EPYC 7443. Both were rented on Vast.ai and installed from nothing: uv, the release build of llama.cpp, `pull_models.sh --upstream` (all five SHA-256 checks passed), `run.sh`. `test_s2s.py` passed on both, including its echo cancellation on a synthetic room. On the A40 the recognizer was also given the replies both voices had spoken, and heard them word for word. The hosts' CPUs differ a lot, so compare within a host.

Seconds from the end of your speech to the first reply audio, with the sample question replayed as if it came from the mic. Five runs per cell, median (min-max), from `bash run.sh bench/bench_latency.py 5`:

| Voice and policy | A40 | RTX 3090 |
|---|---|---|
| Expressive on vLLM, default (head start, first chunk may end at a comma) | 2.55 (2.47-2.59) | does not fit |
| Expressive on vLLM, head start, whole first sentence | 2.57 (2.57-3.58) | does not fit |
| Expressive on vLLM, fixed 0.7 s endpoint | 2.95 (2.91-3.23) | does not fit |
| Expressive, kittenml's PyTorch voice, default | 4.82 (4.74-4.89) | 3.85 (3.04-3.99), without the isolator |
| Nano, default | 2.49 (2.38-2.53) | 1.62 (1.55-1.79) |
| Nano, head start, whole first sentence | 2.55 (2.50-2.61) | 1.86 (1.65-2.05) |
| Nano, fixed 0.7 s endpoint | 2.93 (2.86-3.12) | 1.97 (1.94-2.04) |

With a 1.2 s pause in the middle of a question, the fixed endpoint answered only the first half on both hosts. The current logic waited and answered the whole question, with first audio 2.37 s (expressive) and 2.25 s (nano) after it ended on the A40, and 2.03 s (nano) on the 3090.

Stage by stage:

| Stage | A40 host | RTX 3090 host |
|---|---|---|
| LLM alone, tokens per second, median (min-max) of ten spoken replies | 91.6 (90.5-92.1) | 94.5 (91.8-95.5) |
| LLM with its draft layers, two draft tokens | 106.0 (92.9-124.5) | 115.2 (99.6-135.7) |
| LLM with its draft layers, three draft tokens (llama.cpp's default) | 95.5 (86.9-103.9) | 98.4 (88.5-128.7) |
| LLM while the expressive voice shares the GPU | 52 to 92, median 67 (vLLM); 69 to 92, median 75 (PyTorch) | 63 to 75, median 66 (PyTorch) |
| Reading a new turn's 16 to 27 tokens | 0.16 to 0.21 s | 0.11 to 0.16 s |
| Recognizer, the 4.5 s question | 1.0 to 1.2 s, median 1.15 | 0.7 to 1.2 s, median 0.84 |
| Isolator, 5.9 s turn (two chunks) | 1.3 s | 1.1 s |
| Expressive voice on vLLM, opening clause of 3.1 to 4.0 s | 0.8 to 0.9 s | does not fit |
| Expressive voice on vLLM, synthesis time / audio time | 0.18 to 0.25 | does not fit |
| PyTorch voice, the same clause and ratio | 2.9 to 3.6 s, 0.87 to 0.92 | not timed alone |
| Nano voice, 3 s clause | 0.71 s | 0.34 s |
| One context summary | 1.5 to 2.1 s | 1.2 to 1.8 s, with the earlier, shorter request |

What the tables show. On a GPU the LLM writes about four times as fast as on the M1 Pro, and the opening clause of a reply takes it a tenth of a second. What you wait for is the 0.8 s it takes to be sure you have finished, the recognizer, and the voice's first clause. The A40 host shows how much of that is the CPU: its recognizer and its nano voice are slower than host B's, which is why the nano voice is no quicker than the expressive one there. The draft layers do not pay here either. With two draft tokens the LLM wrote 16 to 22% more tokens a second, with three 4%, for 0.7 GB more GPU memory, and the A40's first audio with them was 2.57 s (2.50-2.61) against 2.55 s without, so `run.sh` leaves them off.

Context compression was counted on these hosts over many conversations, which changed the summary request: see Context compression. With the current request, `bench/bench_context.py` passed three times out of three on the A40, with 9 to 12 compressions in its 16 turns.

### GPU memory

As `nvidia-smi` reports it, with 1 GB as 1,024 MiB, the unit the cards are named in.

- **The LLM server takes 16.7 GB,** 17.4 GB with the draft layers. Of the host's memory it held 0.6 to 1.7 GB while running, after a spike of up to 14 GB while it loaded.
- **The speech models take 7.9 GB with the expressive voice on vLLM:** 5.7 GB for the voice server (vLLM's fixed share of 3.9 GB and the audio decoder) and 2.2 GB for the recognizer. With the LLM that is 24.6 GB, and the latency benchmark peaked at 24.9 GB. On a noisy turn the isolator needs 3.5 GB more for a moment: 27.8 GB.
- **With the nano voice they take 2.2 GB,** 18.9 GB in all, and 22.4 GB on a noisy turn (measured on the 3090).
- **On the 24 GB card the expressive voice does not fit.** Left to itself, the run ended in CUDA's out-of-memory error while loading the recognizer, with the LLM at 16.7 GB and the voice on vLLM at 5.2 GB. So `run.sh` uses the nano voice when less than 9,000 MiB is free next to the LLM (`VOICE_MIB`; the 3090 had 7,020), and prints that it did.
- **`S2S_TTS=models/kitten-tts-2` insists on the expressive voice** on such a card. That is kittenml's PyTorch voice in the same process. It fitted with nothing to spare: 23.4 GB of 24 at the peak, first audio after 3.85 s, and the isolator switched itself off for lack of memory, with the line the pack prints for that.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `S2S_VOICE` | `Claire` (expressive voice), `Serena` (nano) | a voice of the model in use; for the nano: Eleanor, Martha, Serena, Iris, Grace, Edith, Otis, Vincent, Max, Danny |
| `S2S_TTS` | `models/kitten-tts-2` | `models/kitten-tts-2-nano` for the fast voice; another KittenTTS folder or Hugging Face repo id also works. Set to `models/kitten-tts-2`, it keeps the expressive voice where `run.sh` would switch to the nano one (see `VOICE_MIB`) |
| `S2S_CUES` | unset: the phase sounds in `sounds/` are played | `0` = no phase sounds |
| `S2S_EVENTS` | unset: nothing is logged | a file that gets one JSON line per moment of a live conversation (what was heard, each sentence as it starts playing, interruptions, errors, the levels of both voices), for a live display. `demo/index.html` is one: the animated logo and the transcript. Published as a claude.ai artifact with `logo.webp`, `demo/session.wav` and `demo/session.jsonl` beside it, it follows this file once installed as a desktop app from the Claude desktop app, and elsewhere replays that session: a conversation about GTA 6 that `bash run.sh demo/render.py` had the pipeline hold in real time, with the user's lines scripted and synthetic |
| `S2S_ISOLATE` | unset: isolate noisy turns | `0` = never isolate |
| `S2S_LLM` | `http://127.0.0.1:8096/v1/chat/completions` | any OpenAI-compatible chat endpoint |
| `S2S_MODEL` | `qwen4:35b-a3b` | model name sent to that endpoint (llama-server ignores it) |
| `S2S_ASR` | `models/kitten-asr-small-enhanced` | another model folder or Hugging Face repo id |
| `S2S_ASR_URL` | unset: the ASR runs in torch | chat-completions URL of a llama-server holding the ASR as GGUF, which then transcribes instead (`run.sh` sets this when given the two files below) |
| `MODEL` (for `run.sh`) | the bundled GGUF | another GGUF for llama-server |
| `LLAMA_SERVER` (for `run.sh`) | `llama-server` on `PATH` | path to the `llama-server` binary |
| `LLAMA_ARGS` (for `run.sh`) | unset | extra flags for the LLM server, for example `--spec-type draft-mtp --spec-draft-n-max 2` to draft with the model's own draft layers (see Measured, and Linux with an NVIDIA GPU) |
| `HF_HUB_OFFLINE` (for `run.sh`) | `1` | `0` allows a Hub repo id in `S2S_ASR` or `S2S_TTS` |
| `ASR_MODEL`, `ASR_MMPROJ` (for `run.sh`) | unset | optional: the ASR as two GGUF files, language model and audio projector (not included; the top of `run.sh` says how to convert them). `run.sh` then serves the ASR from llama.cpp as well |
| `TTS_VLLM` (for `run.sh`) | unset: on Linux with an NVIDIA GPU the expressive voice runs on vLLM where the GPU allows | `0` = kittenml's PyTorch voice |
| `S2S_VLLM` (for `run.sh`) | unset: 4-bit weights and 4 GiB of the GPU | kittenml's `vllm_options` as JSON, laid over those defaults, for example `{"gpu_memory_utilization": 0.3}` for a larger share (a fraction of the card) |
| `VOICE_MIB` (for `run.sh`) | `9000` | Linux with an NVIDIA GPU: with less GPU memory than this free next to the LLM, `run.sh` uses the nano voice. `0` = never switch |
| `S2S_TTS_URL` | unset: the voice runs in this process (`run.sh` sets it when it starts the vLLM voice) | URL of a `tts_server.py` that speaks instead |

The knobs are constants at the top of `s2s.py`. For turn-taking, raise `SOFT_S` or `DONE_S` if it answers too eagerly, lower `MORE_S` if it waits too long after you finish, and raise `VAD_ON` in a noisy room. For interruption, raise `AEC_BARGE_S` if it stops too easily and lower it if it stops too late; `DUCK = 1.0` keeps the reply at full level until it stops. Set `FIRST_WORDS = 0` if the comma break at the start of a reply sounds choppy, and `CLAUSE_WORDS = 0` to speak later chunks only at sentence ends. `CTX_TOKENS`, `CTX_MAX` and `KEEP` control context compression. `NOISY`, `QUIET` and `ISOLATE_S` control when the isolator runs, when a turn counts as background only, and how much memory it takes. `REFERENCE = False` makes the expressive voice about 20% faster, at some cost to how closely it keeps the voice. `MLX_CACHE_MB` bounds what the voice keeps allocated on the Apple GPU.

The LLM stage should work with Ollama (`S2S_LLM=http://localhost:11434/v1/chat/completions`) or LM Studio, since the request is a plain chat completion. That has not been tested; only llama-server has.

## Limitations

- **English only.** The ASR is told to expect English and the replies are written in English.
- **Any voice can interrupt it.** It cannot tell you from another person or a television in the room: speech of 0.8 s that reaches the mic stops the reply, and speech while it is quiet is taken for a turn. `--no-interrupt` removes the first, nothing here removes the second.
- **Emotion is steered, not guaranteed.** See Emotion and prosody. The recognizer's marks also become unreliable when the background is louder than the voice.
- **A model at Q3 gets facts wrong sometimes,** and its replies are capped at 1,000 tokens.
- **The isolator has limits.** It does not remove a second talker at a similar level.
- **Context compression is lossy.** Notes of under 80 words replace the old turns: what you told it about yourself is kept first, small talk goes. See Context compression for how often the benchmark's facts survived.
- **Memory is the budget.** 32 GB with nothing else heavy running; see Memory.
- **On Linux with an NVIDIA GPU the live conversation is untested, and a 24 GB card gets the nano voice.** Everything that needs no sound card ran there on an A40 and an RTX 3090. The microphone and speaker stream, and so talking over the reply, did not:
- **Smart Turn can misjudge.** When it thinks you have not finished, the reply comes 2s after you stop.
- **Pinned packages.** `transformers` must stay below 5 (Kitten-ASR in kittenml 0.9.9 crashes on 5.x), and `mlx` is pinned to 0.32.5.
- The Hub's "Use this model" buttons run only the text model.

## Checks

```sh
.venv/bin/python test_s2s.py           # stubbed models, no mic, under a minute
.venv/bin/python bench/bench_bargein.py  # interruption on your speakers and mic: plays speech out loud
bash run.sh bench/bench_latency.py     # the latency table above
bash run.sh bench/bench_context.py     # context compression with the real LLM
.venv/bin/python bench/bench_isolate.py
.venv/bin/python bench/bench_tts.py [models/kitten-tts-2-nano]
bash run.sh bench/bench_tts.py         # on NVIDIA: the same texts through the voice on vLLM
.venv/bin/python bench/bench_asr.py models/kitten-asr-small-enhanced mps
```

`test_s2s.py` covers turn events, real-audio endpointing, comma splits, voice markup, playback gating, the phase sounds in the player and in a conversation, turning the reply down and back up, history after a cancel, barge-in and typed input, the event log for a live display, a voice stopped mid-sentence, mood carry-over and raw history, compaction and the hard cut, the idle summary after a barge-in, echo cancellation on a synthetic room at 16 and 48 kHz, the blocked-mic check, the voice server round trip, the ASR server request, marks kept, when to isolate, the silence gate, and the isolator running out of memory.

## Licenses and credits

The code, this card, the samples and the phase sounds are Apache-2.0. The bundled models are redistributed unmodified under their own licenses, listed above and in `NOTICE`.

**KittenTTS 2 (1.7B) is under the Stellon Labs Community License, which is not an open-source license.** It is free for research and non-commercial use, and for commercial use by people or organizations below US $1,000,000 in annual revenue and in total funding, who must register with Stellon Labs. It also forbids using the model or its output to train or distil other models. A copy is in `models/kitten-tts-2/LICENSE.md`; read it before relying on this summary. If you cannot accept it, delete `models/kitten-tts-2/` and `models/chatterbox-turbo/` and run with `S2S_TTS=models/kitten-tts-2-nano`, which leaves only Apache-2.0, MIT and BSD-2-Clause parts.

- [KittenML/kitten-asr-small-enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced), [KittenML/kitten-tts-2](https://huggingface.co/KittenML/kitten-tts-2) and [KittenML/kitten-tts-2-nano](https://huggingface.co/KittenML/kitten-tts-2-nano) by KittenML (Stellon Labs); Apache-2.0, except KittenTTS 2 as above
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, in [bartowski's GGUF quantization](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF), Apache-2.0
- [inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator) by Inworld AI, Apache-2.0
- [ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) by Resemble AI (the S3Gen decoder only), MIT
- [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) by Daily, BSD-2-Clause
- The phase sounds were generated with [Suno](https://suno.com) and trimmed for this pack

The turn-taking ideas come from [huggingface/speech-to-speech](https://github.com/huggingface/speech-to-speech), LiveKit Agents, Pipecat and Kyutai's Unmute. Turning the reply down before stopping it is what telephony calls ducking.
