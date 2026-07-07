# What JARVIS Can Do

*Capability reference for JARVIS v2.0 — last updated July 2026.*

JARVIS is a modular AI butler that runs on your Mac. Six modules, each
owning one capability. Everything below works **today**, on this
machine, with what's already installed. Type `help` inside any session
for the short version of this document.

---

## 1. Conversation — a real brain, running locally

Anything that isn't a recognized command goes to the language brain.
Your machine currently runs **Llama 3.2 via Ollama** — a genuine LLM,
100% local, no internet required, nothing sent anywhere.

```
you › what should I name my new coding project?
you › explain quantum entanglement like I'm five
you › write me a haiku about debugging
```

He remembers the conversation context (last 6 turns), so follow-up
questions work.

**The brain cascade** — he always answers with the best brain available:

| Priority | Backend | When it's used |
|----------|---------|----------------|
| 1 | Ollama (local) | ✅ active now — `llama3.2:latest` |
| 2 | LM Studio (local) | if you run one on port 1234 |
| 3 | Cloud (OpenRouter/Groq) | if `JARVIS_CLOUD_KEY` is set — free-tier Llama 3.3 70B |
| 4 | Reflex core (offline) | last resort; canned wit, always works |

---

## 2. Voice — he hears you and talks back

**Hearing** (Vosk, fully offline — audio never leaves the machine):

```
you › listen              ← speak one command instead of typing
python3 jarvis.py --listen   ← hands-free mode: speak, he answers, repeat
```

- He announces which microphone he's using (watch for AirPods stealing
  the input — switch in System Settings → Sound → Input).
- Staying silent is fine; he just listens again.
- Say **"power down"** or **"stop listening"** to end hands-free mode.

**Speaking** (macOS `say`, British voice "Daniel"):

```
you › voice on            ← every reply is spoken aloud
you › voice off           ← silent running
```

Hands-free mode enables the voice automatically, and he politely waits
for his own mouth to finish before opening his ears.

---

## 3. Vision — he sees files and the room

**Analyze any image file** (png/jpg/gif/bmp/webp):

```
you › analyze image ~/Pictures/photo.png
you › describe photo ~/Downloads/team.jpg
```

Reports: dimensions & format, brightness, composition (edge density),
dominant color palette, and **how many human faces** are present
(YuNet deep-learning detector).

**Look through the webcam:**

```
you › look at me
you › take a picture
you › can you see me?
you › look at me with camera 1     ← force a specific camera
```

He scans all attached cameras (0–2) and **picks whichever one actually
sees a face** — so a Continuity-Camera iPhone pointed at the ceiling
doesn't fool him. Snapshots are saved to `data/snapshots/`.

---

## 4. Knowledge — the outside world, no API keys

```
you › weather in Tokyo             ← live conditions, temp, sky, wind
you › weather                      ← defaults to Boston
you › who is Nikola Tesla          ← Wikipedia summary
you › tell me about black holes
you › look up the Riemann hypothesis
```

Sources: Open-Meteo (weather + geocoding), Wikipedia REST API,
DuckDuckGo Instant Answers — all free, all keyless. Repeated lookups
are cached, live weather never is.

---

## 5. System — house management

```
you › system vitals        ← CPU load, memory, disk space, battery
you › what time is it      ← clock and date
you › open Safari          ← launches any Mac application
you › open Spotify
```

---

## 6. Memory — he doesn't forget

```
you › remember that the arc reactor prototype is in the garage
you › remember that my exam is on July 15
you › what do you remember         ← recalls everything
```

Facts persist to disk (`data/memory.json`) and survive restarts.
He's smart about it: *"do you remember my birthday?"* is a question,
not a storage request — he won't pollute his memory with it.

---

## 7. Calculator — safe arithmetic

```
you › calculate (3^4 + 19) / 4
you › what is 2 ^ 10
you › compute 365 * 24 * 60
```

Runs through an AST evaluator — it is **not** `eval()`. Code injection,
number bombs like `9**9**9`, and expressions designed to hang him are
all rejected with a polite refusal.

---

## 8. Self-awareness — health and proof

```
you › status report        ← live health of all six modules
```

And from the shell, the two loops that keep him honest:

```bash
.venv/bin/python loops/self_test.py   # 48 tests — loops until all green
.venv/bin/python loops/benchmark.py   # perf targets — boot 0.08s, routing 2µs
```

---

## Ways to launch

| Command | What you get |
|---------|--------------|
| `.venv/bin/python jarvis.py` | interactive session (type commands) |
| `.venv/bin/python jarvis.py --listen` | hands-free voice conversation |
| `.venv/bin/python jarvis.py --demo` | scripted tour of every capability |

---

## Privacy model

- **Local by default**: LLM (Ollama), speech-to-text (Vosk), face
  detection (YuNet), and text-to-speech all run on-device.
- **Network is used only for**: weather, Wikipedia/DuckDuckGo lookups,
  and cloud chat *if* you opt in with a key.
- Camera and microphone are touched only when you ask (`listen`,
  `look at me`) and macOS enforces its permission prompts.

## Honest limits (what he can't do yet)

- No email, calendar, or messaging integration.
- Vision describes images statistically (brightness/palette/faces) —
  he doesn't narrate *what's happening* in a photo. Pairing the webcam
  with a vision-capable local model (e.g. `ollama pull llava`) is the
  natural next upgrade.
- English-only speech recognition (small Vosk model).
- App launching is macOS-only, as are his voice and vitals.

---

*Repo: https://github.com/ShaunakSoni28/JARVIS — `./setup.sh` rebuilds
everything on a fresh machine.*
