# About `get-over-it-with-a-thirdwheeler`

# Creator
- Keith Ashly M. Domingo (Design, Code, and Testing)

**Date: December 2026**

# Description

## Summary
**`Get Over It with a Thirdwheeler`** is a real-time Python and OpenCV tool that watches a gamer through a webcam, plus keyboard and mouse activity, and estimates a stress score against the player's own calm baseline. When the score stays high, it freezes the game and covers the screen with a calming message, inspired by *Getting Over It with Bennett Foddy*. The side window that watches the player is called the **thirdwheeler**, and the screen that interrupts the game says **GET OVER IT**.

## Rationale
**`Get Over It with a Thirdwheeler`** is a final project for CMSC 174 - Computer Vision at the University of the Philippines Visayas. It is built around *tilt*: the cycle where a failure causes frustration, frustration clouds judgment, and worse play causes more failure. Gamers say their most common way of dealing with tilt is to take a break, so the program tries to take that break for the player. It was tested on *Jump King*. The paper written for this project describes the method and the test sessions.

## The Twist: A Baseline of Your Own
Faces differ from person to person, and facial movements do not map one to one onto emotions. So the program never labels an emotion. For the first minute of play it records how *you* look and act when calm, then measures how far you move away from that. A high score means "different from your calm baseline," not "angry."

# Features

**`Get Over It with a Thirdwheeler`** offers:

- **Webcam Face Tracking** with MediaPipe: 25 facial blendshape scores, head pitch/yaw/roll, and face size
- **Hand Tracking** that detects when a hand is on the face
- **Keyboard and Mouse Rates** (key rate, click rate, mouse speed) over a 5-second window; the key pressed is never stored
- **Personal Baseline** made of a 10-second warm-up and a 60-second calm calibration, saved with every session
- **Stress Score (0-100)** that combines face and input values and is smoothed over time
- **Behavioral Events** with time stamps, such as furrowed brow, pressed lips, key mashing, head shaking, and hands on face
- **Pause Intervention** that freezes the game process and shows a darkened GET OVER IT screen with a short calming prompt
- **Voice Lines** (text on screen, plus a sound clip if you add one) that respond to events, with a cooldown between lines
- **Study Mode** that turns the pause and voice lines off and only logs when a pause *would* have happened
- **Session Logs** with every frame, every event, the baseline, and post-session ratings
- **Analysis Scripts** for session-level correlations, score-vs-self-report agreement, and a timeline figure

# How It Works

## Core Loop
Start the program, answer the mood question, and start your game. The program waits 10 seconds (warm-up), records 60 seconds of calm play (baseline), and then starts scoring every frame. If the score stays at or above the threshold long enough, the game is frozen until you calm down or press **R**. Press **Esc** when finished, then answer the rating questions.

| Condition | Result |
|---|---|
| Score at 30 or higher for 4 seconds | Game freezes, GET OVER IT screen appears |
| Score at 20 or lower for 5 seconds | Game unfreezes automatically |
| **R** pressed during a pause | Game unfreezes immediately, score restarts at 0 |
| Face leaves the camera | Score is held; a "face lost" event is logged after 3 seconds |
| Player leans far toward or away from the camera | Score is held where it was |

## Stress Score
Each measurement is turned into its change from your baseline, cut to the range 0 to 3, and scaled to 0 to 1. Related measurements are grouped (lowered brow, raised brow, squint, wide eyes, open jaw, pressed lips, input). The face value and the input value are each the average of their two highest groups:

```
raw   = 100 * (0.6 * face + 0.4 * input)
score = 0.1 * raw + 0.9 * previous_score
```

The weights and thresholds were set by hand and are all in `config.py` and `scoring.py`.

## Files

| File | Job |
|---|---|
| `main.py` | Main loop, windows, ratings after the session |
| `face.py` / `hands.py` | MediaPipe face and hand tracking |
| `inputs.py` | Keyboard and mouse listener (also F8/F9 markers) |
| `baseline.py` | Records and applies the calm baseline |
| `scoring.py` | Stress score |
| `triggers.py` | Behavioral events |
| `intervention.py` | Freezes the game and draws the pause screen |
| `voicelines.py` + `lines.json` | Lines that respond to events |
| `logger.py` | Writes session files |
| `config.py` | All settings |
| `analysis.py`, `eval.py`, `tune.py` | Analysis of the logs |
| `unfreeze.py` | Emergency unfreeze (see Known Issues) |

## Output Files (in `logs/`)

| File | Contents |
|---|---|
| `session_*.csv` | Every scored frame: time, score, paused, all measurements, face and input values, fps, tracking time |
| `session_*_events.csv` | Every event with its time (including `PAUSE`, `RESUME`, `SELF_STRESS`, `FALL`) |
| `session_*_baseline.json` | The baseline, so a session can be replayed |
| `ratings.csv` | Mood, Rage in Gaming answers, tilt answers, condition, one row per session |
| `event_counts.csv` | Event totals per session |

# Controls Documentation

## Desktop

| Input | Action |
|---|---|
| **F8** (works in any window) | Report that you feel frustrated |
| **F9** (works in any window) | Mark a large fall |
| **R** (while the camera window is focused) | End a pause early |
| **D** (while the camera window is focused) | Show or hide the debug view |
| **Esc** (while the camera window is focused) | End the session |

## Settings (`config.py`)

| Setting | Meaning |
|---|---|
| `WARMUP_SECONDS` | Seconds ignored at the start (10) |
| `CALIB_SECONDS` | Calm baseline length (60) |
| `SCORE_THRESHOLD` / `SCORE_HOLD` | Score and seconds needed to pause (30, 4) |
| `RESUME_SCORE` / `CALM_HOLD` | Score and seconds needed to unfreeze (20, 5) |
| `INPUT_WINDOW` | Seconds used for key and mouse rates (5) |
| `VOICE_COOLDOWN` | Minimum seconds between lines (8) |
| `GAME_PROCESS` | Name of the game's process, exactly as `psutil` reports it |
| `INTERVENE` | `True` = pause and lines on; `False` = log only |
| `SHOW_SCORE` | `True` = show the score on the camera window |

# Limitations and Issues

## Known Issues

**1. Input from the Whole Computer**
The keyboard and mouse listener records all input on the computer, not only the game's. In test sessions, mouse movement (for example while ending a pause) was counted in a keyboard-only game and raised the score. Input is 40% of the score, so this affects the results.

**2. Silent Baseline Problem**
If a measurement does not move at all during the baseline (for example, no key is pressed), any later movement counts as the largest possible change.

**3. A Frozen Game If the Program Crashes**
The game is unfrozen when the program exits normally. If it is killed abruptly, run this to unfreeze it:
```
python unfreeze.py <game process name>
```

**4. Camera Window Must Be Focused for R, D, and Esc**
Only F8 and F9 work from any window.

**5. Speed**
At 1280 by 720, tracking took a median of 28.9 ms per frame in the test sessions, so the program ran at about 26 frames per second on the test laptop.

**6. Tested Only on One Laptop and One Player**
All testing was done by the author on one Windows laptop. Sound clips use `winsound` and only play on Windows.

## Not a Medical Device
The score describes behavior. It is not a measure of emotion and not a medical or diagnostic tool.

## Unimplemented Features

- **Learned weights** — weights and thresholds are set by hand
- **Heart rate** from the webcam
- **Team games** — only single-player play was tested
- **Longer sessions with frustration reports** — no F8 reports were made in the test sessions, so the score has not yet been compared with moments of frustration

# Graphics and Tools
- Language: [Python 3](https://www.python.org/)
- Computer vision: [OpenCV](https://opencv.org/) and [MediaPipe](https://ai.google.dev/edge/mediapipe) Face Landmarker and Hand Landmarker (float16, version 1)
- Input and system: `pynput` (keyboard and mouse), `psutil` (freeze the game), `mss` (screen capture)
- Analysis: `numpy`, `pandas`, `scipy`, `matplotlib`

# Credits

- **Game concept:** inspired by *Getting Over It with Bennett Foddy*, which also inspired the name and the GET OVER IT screen
- **Test game:** *Jump King*
- **Face and hand models:** Google MediaPipe
- **Research basis:** studies of tilt and rage in gaming (Bonk and Tamminen; Cregan et al.; Moreau et al.; Michałkiewicz et al.; Palomäki et al.) and of facial cues in games (Bevilacqua et al.). The full list is in the paper.

This is an unofficial, non-commercial student project made for a class. It is not affiliated with or endorsed by the makers of *Getting Over It with Bennett Foddy* or *Jump King*. All games and characters belong to their respective owners.

# Getting Started: Players
To try **`Get Over It with a Thirdwheeler`**, you need a Windows computer with a webcam and a game to monitor.

1. Install [Python 3](https://www.python.org/downloads/) and the libraries:
   ```
   pip install opencv-python mediapipe numpy pynput psutil mss pandas scipy matplotlib
   ```
2. Download the project and keep this layout:
   ```
   cmsc-174-get-over-it-with-a-thirdwheeler/
     main.py  face.py  hands.py  inputs.py  baseline.py
     scoring.py  triggers.py  intervention.py  logger.py
     voicelines.py  lines.json  config.py
     analysis.py  eval.py  tune.py  unfreeze.py
     models/   face_landmarker.task, hand_landmarker.task
     voice/    (optional) event_tier_index.wav clips
     logs/     (created automatically)
   ```
3. Download the two models into `models/`:
   ```
   mkdir models
   curl.exe -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
   curl.exe -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
   ```
4. Open `config.py` and set `GAME_PROCESS` to your game's process name, as `psutil` reports it.
5. Open your game, then run the program (the second form sends MediaPipe's log messages to a file so they don't cover your prompts):
   ```
   python main.py
   python main.py 2> logs\stderr.txt
   ```
6. Answer the mood question, wait through the 10-second warm-up, **play calmly for the 60-second baseline**, and then play normally. Press **F8** when you feel frustrated and **F9** after a big fall.
7. Press **Esc** in the camera window when you are done, then answer the rating questions.

# Getting Started: Analysis
After a few sessions:
```
python analysis.py
python eval.py
python eval.py logs\session_<name>.csv
```
The last command also saves `fig_timeline.pdf`.

# License

- This project was created as a final project for CMSC 174 - Computer Vision.
- **All credits for games, models, and original inspiration go to their respective owners.**
- Code and anything not credited above is free for personal, non-commercial use.
