# J.A.R.V.I.S. — Modular AI Assistant

A local-first personal assistant built from nine independent modules: chat, computer vision, speech in and out, web lookups, tasks, notes, files, and system info. An orchestrator classifies each command and sends it to the right module. It uses open-source models and keyless public APIs, and it keeps working, with reduced ability, when models or the network are unavailable.

**Live demo:** https://YOUR-SERVICE.onrender.com <!-- TODO: replace with your Render URL after the first deploy -->

## Problem

Most assistant demos are one LLM call wrapped in a chat box. They break when the API is down, send everything to the cloud, and use a large model for jobs like "add a task" that need no model at all. JARVIS treats the LLM as one component: commands are routed to the module that handles them, simple commands run without a model, and the chat brain falls back through several backends before falling back to offline replies.

## Architecture

```
               user command (typed, or spoken via ears.py)
                              │
                              ▼
                 core/orchestrator.py
           intent classification → module dispatch
                              │
   ┌────────┬────────┬────────┼────────┬────────┬────────┬────────┐
   ▼        ▼        ▼        ▼        ▼        ▼        ▼        ▼
  nlp    vision  knowledge  tasks    notes    files   system   speech
                              │
                 core/memory.py · core/store.py (atomic JSON)
                              │
                 core/persona.py → reply (text, optional TTS)
```

| Path | Role |
|---|---|
| `jarvis.py` | Entry point and main loop |
| `core/orchestrator.py` | Intent classification → module dispatch |
| `core/memory.py` | Facts store: remember, search, forget, summarize |
| `core/store.py` | Shared atomic-JSON persistence |
| `core/persona.py` | Response voice |
| `modules/nlp.py` | Chat brain: Ollama → LM Studio → cloud → offline reflexes |
| `modules/vision.py` | Pillow image stats, YuNet face detection, webcam, LLaVA descriptions |
| `modules/speech.py` | Text-to-speech via macOS `say` |
| `modules/ears.py` | Offline speech recognition (Vosk + sounddevice) |
| `modules/system.py` | Vitals, clock, app launcher |
| `modules/knowledge.py` | Wikipedia, DuckDuckGo Instant Answers, Open-Meteo weather |
| `modules/tasks.py` | Tasks and reminders with natural date/time parsing |
| `modules/notes.py` | Notes with search and LLM summaries |
| `modules/files.py` | Read-only file reader and code explainer |
| `loops/self_test.py` | Reruns the test suite until it passes |
| `loops/benchmark.py` | Measures boot, routing, and dispatch time against targets |
| `tests/test_jarvis.py` | Test suite |
| `web/server.py` | Web server: browser UI and JSON API (standard library) |
| `web/web_jarvis.py` | Runs the orchestrator per request with browser-held state; blocks server-side device and file access |
| `web/static/index.html` | Browser UI: module lights, voice in and out, image upload, camera |
| `tests/test_web.py` | Web adapter and server tests |

### Brain fallback

The chat module tries backends in order and uses the first one that responds:

1. **Ollama** (local, e.g. `llama3.2`), detected at boot
2. **LM Studio / llama.cpp server** (local)
3. **OpenRouter or Groq** free tier, if `JARVIS_CLOUD_KEY` is set
4. **Offline reflexes**: built-in replies with no model

Only chat text can leave the machine, and only at step 3. Camera, microphone, and file contents stay local.

### Performance

- OpenCV, Pillow, and Vosk import lazily on first use, so startup doesn't pay for features you don't use.
- The YuNet face detector is built once and resized per frame.
- Stable API lookups are LRU-cached.

## Setup

Python 3.10+. The core runs with no third-party dependencies; each capability switches on when its library is installed.

```bash
git clone https://github.com/ShaunakSoni28/JARVIS.git
cd JARVIS
./setup.sh            # creates .venv, installs requirements, downloads open-source models
```

Optional local LLM (~2 GB):

```bash
brew install ollama && ollama pull llama3.2
ollama pull llava     # for "describe image"
```

Optional cloud LLM (free tier from openrouter.ai or console.groq.com):

```bash
export JARVIS_CLOUD_KEY="your-key"
```

## Run

```bash
.venv/bin/python jarvis.py           # interactive session
.venv/bin/python jarvis.py --demo    # scripted capability tour
.venv/bin/python jarvis.py --listen  # hands-free voice mode
```

## Web version

`web/` runs the same orchestrator behind a browser UI. The server is standard-library Python with no framework. Each visitor's memory, tasks and notes are stored in their own browser and sent with every request, so the server keeps nothing between requests and visitors never see each other's data.

| Works on the web | Desktop only |
|---|---|
| chat (cloud LLM or offline reflexes), weather, Wikipedia, calculator, memory, tasks, reminders, notes, status report, image analysis (upload or browser camera), voice in and out through the browser, reading and explaining JARVIS's own source | launching apps, reading your own files, local models (Ollama, LM Studio, LLaVA), offline speech recognition (Vosk) |

Run it locally:

```bash
python3 web/server.py      # http://localhost:8000
```

Deploy free on Render (New → Web Service → connect this repo):

| Setting | Value |
|---|---|
| Build command | `bash web/build.sh` |
| Start command | `python web/server.py` |
| Instance type | Free |
| `JARVIS_CLOUD_KEY` | Groq API key (optional; without it, chat uses the offline reflexes) |
| `JARVIS_CLOUD_URL` | `https://api.groq.com/openai/v1` |
| `JARVIS_CLOUD_MODEL` | `openai/gpt-oss-120b` |

Free instances sleep after 15 minutes without traffic, so the first request after a quiet spell takes about a minute.

## Example commands

```
weather in Tokyo
who is Nikola Tesla
calculate (3^4 + 19) / 4
remember that the arc reactor is in the garage
search memory reactor
add task polish the suit          list tasks          complete task 1
remind me to call Pepper at 5pm   what do I need to do today
take note the reactor hums at 3kHz
read file ~/notes.md              explain code jarvis.py
analyze image ~/Pictures/photo.png
describe image ~/x.png            (needs llava)
look at me                        (webcam + face detection)
listen                            (speak a command)
system vitals
status report                     (modules, brains, data health, last test runs)
```

The first `listen` or `look at me` triggers macOS microphone/camera permission prompts.

## What works without network or models

| Needs nothing extra | Needs a model | Needs network |
|---|---|---|
| tasks, reminders, notes, memory, calculate, read file, system vitals, status report | free-form chat (otherwise offline reflexes), note summaries, code explanation, describe image | weather, Wikipedia, DuckDuckGo, cloud LLM |

<!-- TODO: confirm this table by running `jarvis.py --demo` with Ollama stopped and wifi off. -->

## Test

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python loops/self_test.py
.venv/bin/python loops/benchmark.py
```

## Limitations

- Text-to-speech uses macOS `say`, so voice output is macOS-only.
- Webcam and microphone setup assumes macOS permission prompts.
- Without a model, chat is limited to the offline reflexes.
- In the web version, voice input depends on the visitor's browser (Chrome, Edge and Safari support it).

## Stack

| Capability | Source | Key needed |
|---|---|---|
| LLM chat | Ollama (any local model) | no |
| LLM chat (alt) | LM Studio / llama.cpp server | no |
| LLM chat (cloud) | OpenRouter / Groq free tiers | free key |
| Face detection | OpenCV YuNet DNN | no |
| Image analysis | Pillow | no |
| Image description | LLaVA via Ollama | no |
| Encyclopedia | Wikipedia REST API | no |
| Quick answers | DuckDuckGo Instant Answer API | no |
| Weather | Open-Meteo | no |
| Text-to-speech | macOS `say` | no |
| Speech-to-text | Vosk (offline) | no |
| Web server | Python standard library (`http.server`) | no |
