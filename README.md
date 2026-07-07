# J.A.R.V.I.S. — Just A Rather Very Intelligent System

A modular AI butler in the spirit of Iron Man's JARVIS. One module per
capability, open-source models and keyless open APIs only, verified by
debug agents and driven to green by self-test and performance loops.

## Quick start

```bash
git clone https://github.com/ShaunakSoni28/JARVIS.git
cd JARVIS
./setup.sh                          # venv + deps + open-source models
.venv/bin/python jarvis.py          # interactive session
.venv/bin/python jarvis.py --demo   # scripted capability tour
.venv/bin/python jarvis.py --listen # hands-free: speak, he answers
```

The loops that keep him honest:

```bash
.venv/bin/python loops/self_test.py  # runs the suite until all green
.venv/bin/python loops/benchmark.py  # perf targets: boot, routing, dispatch
```

Runs on bare Python 3.10+ with zero required dependencies; extra
capabilities switch on automatically when their libraries are present.

## Architecture

```
jarvis.py                 entry point + main REPL loop
core/
  orchestrator.py         intent classification → module dispatch
  memory.py               facts store: remember/search/forget/summarize
  store.py                shared atomic-JSON persistence
  persona.py              the butler's voice
modules/
  nlp.py        [NLP]     Ollama → LM Studio → cloud → offline reflexes
  vision.py     [CV]      Pillow stats + YuNet faces + webcam + llava describe
  speech.py     [TTS]     macOS `say`, voice "Daniel"
  ears.py       [STT]     Vosk offline speech recognition + sounddevice
  system.py     [SYS]     vitals, clock, app launcher
  knowledge.py  [WEB]     Wikipedia, DuckDuckGo, Open-Meteo (no API keys)
  tasks.py      [TODO]    tasks & reminders with natural date/time parsing
  notes.py      [NOTE]    quick notes with search and LLM summaries
  files.py      [FILE]    safe read-only file reader + code explainer
loops/
  self_test.py            correctness loop — iterate until all tests pass
  benchmark.py            performance loop — iterate until targets met
tests/
  test_jarvis.py          full suite, including regressions from agent audits
```

Efficiency notes: heavy libraries (OpenCV, Pillow, Vosk) import lazily
on first use so boot stays fast; the YuNet face detector is built once
and resized per frame; stable API lookups are LRU-cached.

## The open-source stack

| Capability      | Source                              | Key needed |
|-----------------|-------------------------------------|------------|
| LLM chat        | Ollama (any local model)            | no         |
| LLM chat (alt)  | LM Studio / llama.cpp server        | no         |
| LLM chat (cloud)| OpenRouter / Groq free tiers        | free key   |
| Face detection  | OpenCV YuNet DNN (opencv_zoo)       | no         |
| Image analysis  | Pillow                              | no         |
| Encyclopedia    | Wikipedia REST API                  | no         |
| Quick answers   | DuckDuckGo Instant Answer API       | no         |
| Weather         | Open-Meteo                          | no         |
| Text-to-speech  | macOS `say`                         | no         |
| Speech-to-text  | Vosk small English model (offline)  | no         |

## Giving him a real brain

**Local (private, ~2 GB disk):**
```bash
brew install ollama && ollama pull llama3.2
```
He detects the model at boot — no configuration.

**Cloud (no disk, free tier):** create a key at openrouter.ai or
console.groq.com, then:
```bash
export JARVIS_CLOUD_KEY="your-key"   # add to ~/.zshrc to persist
```
The brain cascade prefers local → cloud → offline reflexes; only chat
text ever leaves the machine — camera, microphone, and files stay local.

## Try saying

```
listen                    ← then speak your command out loud
look at me                ← webcam snapshot + face detection
describe image ~/x.png    ← natural language (needs `ollama pull llava`)
weather in Tokyo
who is Nikola Tesla
analyze image ~/Pictures/photo.png
calculate (3^4 + 19) / 4
remember that the arc reactor is in the garage
search memory reactor     · forget memory reactor · summarize my memories
add task polish the suit  · list tasks · complete task 1
remind me to call Pepper at 5pm     · what do I need to do today
take note the reactor hums at 3kHz  · search notes reactor
read file ~/notes.md      · explain code jarvis.py · find in file x.py TODO
system vitals
voice on
status report             ← modules, brains, data health, last test runs
```

Voice input is fully offline (Vosk) — no audio leaves the machine. The
first `listen` / `look at me` will trigger macOS permission prompts for
your terminal (Microphone / Camera).
