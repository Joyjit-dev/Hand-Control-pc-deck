# Hand Control Agent

Control your computer with your hand. The app reads your webcam, finds **21 hand
points** with MediaPipe, and turns hand poses into mouse moves, clicks, scrolling,
keyboard shortcuts and app launches. Everything runs on your computer. No cloud,
no account, no data leaves the machine.

---

## 1. What it does

| Hand pose | Fingers | Action |
|---|---|---|
| Point | index up | Move the mouse pointer |
| Pinch | thumb + index touch (index up) | Left click (one click per pinch) |
| Pinch-middle | thumb + middle touch, index up | Right click |
| Fist | all fingers closed | Hold left button (drag). Open the hand to drop |
| V sign | index + middle up | Scroll: move the hand up or down |
| 3 fingers | index, middle, ring up | Hold 1.2 s: open the browser |
| 4 fingers | index, middle, ring, pinky up | Hold 1.2 s: open the terminal |
| Open hand | all 5 fingers up | Hold 1.2 s: open the file manager |
| Pinky | pinky only | Hold 1.2 s: keyboard shortcut `Win+D` (show desktop) |
| Thumbs up | thumb only | Hold 1.2 s: pause / resume control (safety switch) |
| Two hands, both V signs | index + middle up on **both** hands | Hold 1.2 s: open Visual Studio Code |

Hold commands wait 1.2 seconds and then have a 2.5 second cooldown. This stops one
gesture from opening an app many times.

The mouse pointer follows a point on your index finger tip. The camera picture is
mirrored, so your hand moves the pointer the same way.

## 2. Install

You need Python 3.9 to 3.12 and a webcam.

The hand model is included: `models/hand_landmarker.task` (7.5 MB, from Google
MediaPipe). If the file is missing, the app downloads it once. Everything else
runs offline.

### Windows

1. Install Python from python.org and tick **Add python.exe to PATH**.
2. Double-click `run.bat`. It makes a virtual environment, installs the packages,
   and starts the app.

### macOS

```bash
./run.sh
```

Then give permissions: **System Settings -> Privacy & Security -> Accessibility**
and **Camera**, and add your terminal app (or Python). Without Accessibility the
mouse and keyboard do not move.

### Linux (X11)

```bash
./run.sh
```

For `pynput` you may need build tools: `sudo apt install python3-dev libgl1`.
Wayland does not allow global mouse control; log in with an X11 session.

### Manual install

```bash
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## 3. First run

```bash
python main.py            # normal control with camera preview
python main.py --dry-run  # gestures show on screen, nothing moves (safe test)
```

Window keys:

- `q` or `Esc` - quit
- `p` - pause / resume
- `d` - switch dry-run on or off

Keep your hand 40-70 cm from the camera, in good light, with the palm facing the
camera. If control is too shaky, lower `smoothing` in `config.json` (for example
`0.25`). If the pointer is too slow, raise it (`0.6`).

Useful options:

```bash
python main.py --camera 1          # second camera
python main.py --no-preview        # no camera window (faster)
python main.py --model models/gesture_model.npz   # trained model
```

## 4. Settings: `config.json`

```json
"control": {
  "smoothing": 0.45,            // 0.1 = very smooth, 1.0 = direct
  "active_region": {"x": [0.15, 0.85], "y": [0.15, 0.75]},
  "click_distance": 0.42,       // pinch sensitivity (smaller = must touch closer)
  "scroll_speed": 14.0,
  "hold_time": 1.2,             // seconds to hold an app gesture
  "gesture_cooldown": 2.5       // seconds before the same command repeats
}
```

`active_region` is the part of the camera picture that maps to the full screen.
A smaller region gives finer control.

Change what a gesture does in `actions`:

```json
"palm3": "open_app:browser",
"palm5": "open_app:editor",
"both_v_sign": "open_app:vscode",
"pinky": "hotkey:ctrl+shift+m",
"v_sign": "scroll"
```

Action values: `move`, `left_click`, `right_click`, `middle_click`, `drag`,
`scroll`, `toggle`, `hotkey:<keys>`, `open_app:<name>`, `none`.

Add your own apps under `apps` with one command per system:

```json
"spotify": {
  "windows": "start spotify",
  "darwin": "open -a Spotify",
  "linux": "spotify"
}
```

Then map a gesture to `open_app:spotify`.

## 5. Train your own model (optional)

The app works with hand-written rules and no training. Train a model when you
want the app to learn **your** hand: your camera, your hand size, your angles, or
your own pose names.

The model is a small k-nearest-neighbour classifier. Training takes seconds and
needs no GPU and no internet.

### Step 1 - collect samples

Run the collector once for each gesture you want to train. Use the same labels as
in the table (`point`, `pinch`, `pinch_middle`, `fist`, `v_sign`, `palm3`,
`palm4`, `palm5`, `pinky`, `thumbs_up`).

The two-hand gesture `both_v_sign` does not need training. The rules find it
before the single-hand model runs. Both hands must show a V sign at the same
time. One V sign alone still means scroll.

```bash
python -m hand_control.collect --label point --samples 150
```

- Hold the pose in the camera window.
- Press **SPACE** to save one sample. Small changes of angle and distance are good.
- Do 100-200 samples per gesture. Move your hand a little between saves.
- Press `q` to stop.

Samples append to `data/samples.csv`.

### Step 2 - train

```bash
python -m hand_control.train --data data/samples.csv --out models/gesture_model.npz
```

The script prints the number of samples per gesture and a hold-out accuracy.
Use at least 80%. If it is lower, collect more samples or more angles.

### Step 3 - use the model

```bash
python main.py --model models/gesture_model.npz
```

The model replaces the rule classifier. Mouse move, clicks, drag and scroll still
use the same landmark geometry, so the feel stays the same. To go back to the
rules, run without `--model`.

### Notes

- All 21 points are used: 63 numbers after the wrist is moved to the origin and
  the hand is scaled to one unit. Rotation and distance do not matter.
- To add a new gesture label, add it to `LABELS` in `hand_control/gestures.py`,
  collect samples for it, and add the same name to `actions` in `config.json`.
- Back up `data/samples.csv`; it is your training data.

## 6. Self-test (no camera needed)

```bash
python -m hand_control.selftest
```

It builds synthetic hands and checks the gesture rules, the mouse actions, the
pause switch and the model. All checks must print PASS.

## 7. Safety

- **Thumbs up** stops all control. Do this first when a gesture goes wrong.
- `Ctrl+C` in the terminal also stops the app.
- `--dry-run` tests detection without touching the mouse.
- The app never sends your camera picture anywhere.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `cannot open camera` | Close Zoom/Teams/browser camera tabs, or try `--camera 1` |
| Nothing moves on macOS | Add your terminal to Accessibility in Privacy & Security |
| Nothing moves on Linux | Use an X11 session; install `python3-dev libgl1` |
| Clicks happen by accident | Lower `click_distance` (for example `0.32`) |
| Pointer shakes | Lower `smoothing` (for example `0.25`) |
| Cursor too slow | Raise `smoothing` (for example `0.65`) |
| Hand not found | More light, plain background, hand fully in the picture |
| `libGLESv2.so.2` error on Linux | Install graphics libs: `sudo apt install libgles2 libegl1` (usually already installed on a desktop) |
| `pip install` fails on `evdev` | `sudo apt install python3-dev` then retry |

## 9. Project layout

```
hand-control-agent/
  main.py                  app entry point, camera window
  config.json              all settings, app commands
  models/
    hand_landmarker.task   MediaPipe hand model (21 points), included
  hand_control/
    landmarks.py           camera + MediaPipe 21 hand points
    features.py            landmark normalization for training
    gestures.py            rule classifier + k-NN model
    actions.py             mouse / keyboard / app launcher
    controller.py          gesture -> action state machine
    collect.py             sample collector
    train.py               model trainer
    selftest.py            checks with synthetic hands
  run.bat / run.sh         one-click start
  requirements.txt
```

Built with MediaPipe Hands, OpenCV, pynput and NumPy.
