#!/usr/bin/env bash
# Set up (first run only), start the LLM server, then hand the arguments to s2s.py:
#   bash run.sh                                   talk through the system mic; talking over the reply interrupts
#                                                 it (its own sound is cancelled out of the mic); Ctrl-C quits
#   bash run.sh --headphones                      the same without echo cancellation: it cannot hear itself
#   bash run.sh --no-interrupt                    it does not listen while it speaks
#   bash run.sh samples/question.wav reply.wav    one turn from a recording
#   bash run.sh "What is two plus two?" reply.wav one turn from typed text
#   bash run.sh bench/bench_latency.py            run a script against the started server
# MODEL=/path/to.gguf serves another GGUF. Needs uv and llama-server 1.1.1 (build 12969) or newer, the first with
# Qwen4 (brew install llama.cpp), found on PATH or via LLAMA_SERVER=/path/to/llama-server. HF_HUB_OFFLINE=0 allows a
# Hub repo id in S2S_ASR / S2S_TTS.
# LLAMA_ARGS holds extra flags for the LLM server, none by default. "--spec-type draft-mtp --spec-draft-n-max 2" drafts
# with the model's own draft layers: 16 to 22% more tokens a second on an A40 and an RTX 3090 and little on an M1 Pro,
# for 0.7 GB more memory, and the reply's first audio comes no sooner (measured on the A40), so it is off.
# ASR_MODEL=asr.gguf ASR_MMPROJ=mmproj.gguf serves the ASR from llama.cpp as well, instead of torch (about half the
# ASR time on an M1 Pro). Both files come from llama.cpp's convert_hf_to_gguf.py, the second with --mmproj, run on a
# copy of models/kitten-asr-small-enhanced with "architectures": ["Qwen3ASRForConditionalGeneration"] in its
# config.json.
# On Linux with an NVIDIA GPU of compute capability 7.5 or newer (RTX 20 series and later, not a V100), the
# expressive voice runs on vLLM, which is several times faster than kittenml's PyTorch backend: tts_server.py, from
# its own venv (.venv-vllm, made on the first run: vLLM needs other versions of torch and transformers than the ASR).
# It needs gcc, and its first start compiles kernels for a few minutes. If it cannot start, the PyTorch voice is
# used. TTS_VLLM=0 skips it; S2S_VLLM='{"gpu_memory_utilization": 0.3}' lays vllm_options (JSON) over the defaults.
# A GPU with too little memory left next to the LLM (a 24 GB card) gets the nano voice instead: VOICE_MIB below.
set -euo pipefail
cd "$(dirname "$0")"
# Not 8093-8095: a server left running by the Qwen3.8 pack must never be mistaken for this one.
PORT=8096
ASR_PORT=8097
TTS_PORT=8098
LLAMA=${LLAMA_SERVER:-llama-server}
MIN_BUILD=12969  # the llama.cpp build the bundled GGUF was made with; Qwen4 support came just before it

if [ ! -x .venv/bin/python ]; then
  # uv's own Python, not the system's: torch and vLLM compile GPU kernels against Python.h, which a system Python
  # can lack (Ubuntu's without python3.12-dev: "fatal error: Python.h: No such file or directory", and no vLLM voice).
  uv venv -p 3.12 --managed-python .venv
  uv pip install -p .venv/bin/python -r requirements.txt
fi
# Every model is in models/, so nothing is fetched at run time (set it to 0 to use a Hub repo id in S2S_ASR/S2S_TTS).
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

PIDS=
# Wait for the servers to be gone: the next run must not find one that is still shutting down and reuse it.
# "|| true": a server that already died (the voice on vLLM can) must not stop the others from being waited for, and
# the status of the kill is not the status of the run.
trap '[ -z "$PIDS" ] || { kill $PIDS 2>/dev/null || true; wait $PIDS 2>/dev/null || true; }' EXIT
up() { curl -sf "localhost:$1/health" >/dev/null; }
wait_up() {  # wait_up PORT PID LOG: wait until the server answers; if it died instead, show the end of its log and fail
  until up "$1"; do
    kill -0 "$2" 2>/dev/null || { tail -20 "$3"; return 1; }
    sleep 0.5
  done
}
serve() {  # serve PORT LOG ARGS...: start a llama-server in the background and wait until it answers
  local port=$1 log=$2
  shift 2
  command -v "$LLAMA" >/dev/null || { echo "llama-server not found: macOS: brew install llama.cpp; Linux: the ubuntu-cuda build from https://github.com/ggml-org/llama.cpp/releases; or set LLAMA_SERVER=/path/to/llama-server"; exit 1; }
  # An older build fails on the GGUF with "unknown pre-tokenizer type: 'qwen4'", which says little.
  local build
  build=$("$LLAMA" --version 2>&1 | sed -n 's/.*build \([0-9][0-9]*\).*/\1/p' | head -1)
  [ "${build:-$MIN_BUILD}" -ge "$MIN_BUILD" ] || { echo "llama-server build $build is too old for Qwen4: it needs llama.cpp 1.1.1 (build $MIN_BUILD) or newer. macOS: brew upgrade llama.cpp"; exit 1; }
  "$LLAMA" "$@" --port "$port" -ngl 99 --jinja >"$log" 2>&1 &
  PIDS="$PIDS $!"
  wait_up "$port" $! "$log" || exit 1
}
vllm_gpu() {  # Linux, and the first NVIDIA GPU is one vLLM's standard build runs on
  [ "$(uname -s)" = Linux ] && nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
    awk -F. 'NR == 1 { ok = $1 > 7 || $1 == 7 && $2 >= 5 } END { exit !ok }'
}
voice() {  # set up (first run only) and start the expressive voice on vLLM; fails if either does not work
  if [ ! -x .venv-vllm/bin/python ]; then
    # The same kittenml as requirements.txt, with its vLLM extra, and the spaCy model its text front end needs.
    { uv venv -p 3.12 --managed-python .venv-vllm && uv pip install -p .venv-vllm/bin/python "kittenml[vllm]==0.9.9" \
      "$(grep '^en_core_web_sm' requirements.txt)"; } || { rm -rf .venv-vllm; return 1; }
  fi
  echo "starting the voice on vLLM (about a minute; the very first start compiles kernels for a few more)..."
  .venv-vllm/bin/python tts_server.py $TTS_PORT >tts.log 2>&1 &
  PIDS="$PIDS $!"
  wait_up $TTS_PORT $! tts.log
}

if ! up $PORT; then
  MODEL=${MODEL:-$(.venv/bin/python -c 'import json; print(json.load(open("config.json"))["llm"]["path"])')}
  [ -f "$MODEL" ] || { echo "GGUF not found: $MODEL (bash pull_models.sh fetches it)"; exit 1; }
  # One slot, no host-RAM prompt cache (it would copy the whole slot at each context compression), thinking off.
  # shellcheck disable=SC2086  # LLAMA_ARGS is a list of extra flags, split on purpose
  serve $PORT llama.log -m "$MODEL" -c 8192 -np 1 --cache-ram 0 --reasoning off ${LLAMA_ARGS:-}
fi
if [ -n "${ASR_MODEL:-}" ]; then
  # One slot and no prompt cache: every turn is new audio, so nothing is reused (the cache would grow 20 MB a turn).
  up $ASR_PORT || serve $ASR_PORT llama-asr.log -m "$ASR_MODEL" -c 4096 -np 1 --cache-ram 0 \
    --mmproj "${ASR_MMPROJ:?is needed too: the audio projector GGUF}"
  export S2S_ASR_URL=http://127.0.0.1:$ASR_PORT/v1/chat/completions
fi
# Next to the LLM, the expressive voice on vLLM and the recognizer take 8,400 MiB of GPU memory (measured on an A40).
# A 24 GB card has 7,000 left, and loading them there ends in CUDA's out-of-memory error. So with less than VOICE_MIB
# free on the first GPU the nano voice is used, which runs on the CPU. VOICE_MIB=0 never switches, and
# S2S_TTS=models/kitten-tts-2 insists on the expressive voice (then kittenml's PyTorch one, in this process, which
# fitted a 24 GB card with nothing to spare and without the isolator).
VOICE_MIB=${VOICE_MIB:-9000}
if [ -z "${S2S_TTS:-}" ] && ! up $TTS_PORT &&
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1) &&
    [ "${free:-$VOICE_MIB}" -lt $VOICE_MIB ] 2>/dev/null; then
  echo "[$free MiB of GPU memory is free next to the LLM, and the expressive voice needs about $VOICE_MIB: using the nano voice. S2S_TTS=models/kitten-tts-2 insists on the expressive one]"
  export S2S_TTS=models/kitten-tts-2-nano
fi
# Last, so vLLM sees the GPU memory the llama-servers left. Only for the bundled expressive voice (S2S_TTS unset).
if [ "${TTS_VLLM:-1}" != 0 ] && [ -z "${S2S_TTS:-}" ] && vllm_gpu; then
  if up $TTS_PORT || voice; then
    export S2S_TTS_URL=http://127.0.0.1:$TTS_PORT
  else
    echo "[the voice did not start on vLLM (see above, and tts.log): using the PyTorch voice. TTS_VLLM=0 skips the attempt]"
  fi
fi

case "${1:-}" in
  *.py) .venv/bin/python "$@" ;;
  *) .venv/bin/python s2s.py "$@" ;;
esac
