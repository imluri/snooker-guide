# Snooker Guide

Draw a cue line, see where the next ball travels, and follow a combination shot through up to six object balls. Snooker Guide reads a top-down table from your screen or a saved image. It runs locally on Windows.

**[Windows x64 installer](https://github.com/imluri/snooker-guide/releases/download/v0.1.5/SnookerGuide-0.1.5-windows-x64.msi)** · [Portable ZIP](https://github.com/imluri/snooker-guide/releases/latest/download/SnookerGuide-windows-x64.zip) · [Release notes](https://github.com/imluri/snooker-guide/releases) · [Run from source](#run-from-source)

![The built-in practice table shows a three-ball combination into the top-right pocket.](assets/practice.png)

## Try a shot

Run the MSI to install for your Windows account. Use the desktop shortcut or search for **Snooker Guide** in Start. To uninstall, open **Settings → Apps → Installed apps**.

For portable use, extract the entire ZIP, keep the `_internal` folder beside `SnookerGuide.exe`, and run the executable. Both builds include the Python runtime and are unsigned. Close an older live overlay first so the new copy can register F8.

The practice table opens with a three-ball shot. Drag across the felt to change the aim. Use **Reset shot** to restore the example. To analyze a screenshot, drop a PNG, JPEG, WebP or BMP onto the window, or select **Open image**.

### Live screen guide

1. Put the table in a top-down, windowed or borderless view. Move Snooker Guide to the same monitor.
2. Select **Capture table**. The editor hides and takes a still of that monitor. Check the green lines. Drag a circular handle to adjust a corner, or drag elsewhere to redraw the entire box. On a flat view, line up the inside edges of the cushions. On a slightly tilted pool table, the suggested box may include a narrow strip of cushion to keep a ball at the rail in view.
3. Press **Enter** to start the click-through overlay. For a single still in the editor, press **Space**. **Esc** cancels.
4. Press **F8** to stop live capture and inspect the last frame. **Resume live** reuses the area and guide settings. Capture again if the table moves or changes size.

### Choose a live aim mode

Choose a mode under **Live aim** before selecting **Capture table**. To switch during play, press **F8**, choose a mode and select **Resume live**. The overlay never moves the pointer or takes a shot.

| Mode | How it aims |
| --- | --- |
| **Auto line** (default) | Reads the white line, destination or visible cue stick. If none is clear, the pointer can aim inside the table. Off the table, **Aim held** keeps the last detected aim for up to eight seconds. |
| **Game line** | Follows the game's white line. When no line is visible or held, the **Cue stick** switch lets the overlay aim from the stick. The pointer never sets the angle. |
| **Pointer** | Aims toward the pointer anywhere on the screen, including outside the table. |

**Cue stick** is on by default in **Game line**. It helps with close shots where the cue and its destination overlap. If the overlay can see a wood-colored shaft close behind the cue ball, it aims away from the stick and displays **Cue stick**. A visible white line takes priority immediately. Switch **Cue stick** off for white-line-only tracking. Dark, very short, obscured or pulled-back shafts may go undetected.

**Both lines** means the game also shows a short white line leaving the first object ball. The overlay extends this second line if it agrees with the predicted direct hit. Otherwise it calculates the outgoing angle from the ball centers. Banks and later hits are still estimates.

**Using a power bar** — Choose **Game line** and line up the shot. Wait for the drag cursor over the power control. On a top-to-bottom bar, drag down for more power and release to shoot. If the white line fades, **Line held** keeps the entire path for up to 12 seconds while the balls stay still, even if the stick shifts or the pointer crosses the felt. **Stick held** means a stick-based aim was retained after the shaft disappeared. A fresh white line updates the path immediately. Ball movement, a missing cue or a stalled capture clears the hold.

**If the guide starts at the white destination marker**, press **F8**, hold **Shift** and click the real cue ball, then select **Resume live**. The correction follows that white candidate until the cue leaves its spot. The detector checks for a stick behind the ball, compares the shading and color of the white circles, and uses the previous frame to break ties.

**Red marker** means the game appears to be warning about the target, for example when aiming at a solid while playing stripes. The guide rings that marker with a dashed outline and traces the physical ball behind it as the first hit. It reads the visible warning and does not infer your group. A very short or faint line can make the warning hard to distinguish from a red ball.

Live mode requires Windows 10 version 2004 or newer, including Windows 11. It uses [Windows display affinity](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity) to keep the overlay out of its own captures and [registers F8](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-registerhotkey) only while running. If another app has reserved F8, use a still frame or free the shortcut.

## Read and adjust the guide

The white path belongs to the cue ball. A hollow circle shows where its center will be at contact. The numbered colors follow the struck balls in order. A dot marks a cushion or pocket. Set **Chain depth** to zero for the cue line alone. **Rebounds** controls the total number of rail reflections across the shot.

**Rail response** adjusts the angle after a cushion hit. The editor starts at **76%**, an estimate checked against single-player shots on all four sides of one tilted virtual table. Set it to **100%** for equal angles. If the real ball travels closer to the rail than the guide shows, lower the value. Raise it if the ball travels farther away from the rail. Hold **+** or **−** to adjust quickly. Changes apply to the current session and carry over to **Resume live**.

| Editor control | Effect |
| --- | --- |
| Click or drag | Aim toward a point. If the cue is missing, click its center first. |
| Left / Right arrow | Rotate the aim by 0.05°. Hold Shift for 0.005°. |
| Shift + click | Set the cue ball and clear the aim. |
| Right-click | Add a missing object ball or remove a false detection. |
| Ball outlines | Check which objects were detected. |
| Radius | Adjust ball radius in the straightened table view. **Auto** tries three common ball scales. |
| Reset shot | Run detection again or restore the practice table. |

Manual object positions and aim apply to the still frame. Setting a new radius reruns detection and clears manual edits. Live mode keeps a corrected cue position while detecting the other balls afresh on each frame.

## Accuracy and privacy

- Automatic selection expects a horizontal green or blue table close to 2:1. For other cloth colors or a tight crop, draw the rectangle yourself. On an opened image use **Set corners**.
- For slight camera tilt, the guide fits four cushion lines and straightens the playing surface to a 2:1 rectangle before computing the shot. It projects the result back onto the live view. If a rail is obscured, check the four handles manually. A steep camera angle, lens distortion or the height of the balls can still affect accuracy.
- Give the detector a clear view of the cue and the other balls. During ball placement, the guide can recognize a dark hand badge if the cue rim, line and stick remain visible. Check **Ball outlines** and **Radius** when balls are tiny, partly obscured or very similar to the cloth. A dotted or short line may need manual aiming.
- For a very thin cut, a few pixels can change which ball appears to be hit. The first segment uses a visible destination beyond a near miss to rule out a grazing contact. A manual aim or object edit clears this evidence.
- The model casts a ray against balls expanded by one radius and follows the line between centers at impact. It assumes equal radii. At a cushion it reverses the perpendicular component of the direction and scales it by **Rail response**. It ignores power, spin, throw, rolling friction, pocket jaws and secondary motions. Lines show directions without estimating where balls stop. A tight rack shows one possible sequence. Small errors grow with each hit.
- Screen capture starts only on request. Calibration takes one monitor image. Live capture reads only the selected rectangle, including anything placed over it. The app keeps frames in memory, with no upload, recording, game-process access or input automation.
- Use the overlay for practice where external guides are allowed.

## Run from source

Use 64-bit Python 3.13 on Windows. Run these commands in PowerShell from the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m snooker_guide
```

You can also pass a local image path after `-m snooker_guide`.

### Test and package

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m snooker_guide --self-test
.\.venv\Scripts\python.exe scripts\build.py
```

The tests use synthetic scenes. The self-test runs a generated frame through the editor without reading the desktop. The build writes `dist/SnookerGuide-windows-x64.zip` and a runnable folder under `dist/`.

To also build the MSI, extract the [WiX 3.14.1 binaries](https://github.com/wixtoolset/wix3/releases/tag/wix3141rtm) to a separate folder. Point `--wix` at the directory containing `candle.exe` and `light.exe`. Run this after the portable build.

```powershell
.\.venv\Scripts\python.exe scripts\installer.py --wix C:\tools\wix314 --version 0.1.5
```

For contributions, keep example images synthetic or use material you have permission to share. Add a regression test for detection or geometry changes. The main modules are [table calibration](snooker_guide/table.py), [vision](snooker_guide/vision.py), [shot geometry](snooker_guide/physics.py) and [screen capture](snooker_guide/capture.py).

## License

[MIT](LICENSE) © 2026 imluri. The portable distribution also includes [third-party components](THIRD_PARTY.md) under their respective licenses.
