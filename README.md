# Snooker Guide

Draw a cue line, see where the next ball travels, and follow a combination shot through up to six object balls. Snooker Guide reads a top-down table from your screen or a saved image. It runs locally on Windows.

**[Download for Windows x64](https://github.com/imluri/snooker-guide/releases/latest/download/SnookerGuide-windows-x64.zip)** · [Release notes](https://github.com/imluri/snooker-guide/releases) · [Run from source](#run-from-source)

![The built-in practice table shows a three-ball combination into the top-right pocket.](assets/practice.png)

## Try a shot

Extract the entire ZIP, keep the `_internal` folder beside `SnookerGuide.exe`, and run the executable. No Python installation is needed for the portable build. The build is unsigned.

The practice table opens with a three-ball shot. Drag across the felt to change the aim. Use **Reset shot** to restore the example. To analyze a screenshot, drop a PNG, JPEG, WebP or BMP onto the window, or select **Open image**.

### Live screen guide

1. Put the table in a top-down, windowed or borderless view. Move Snooker Guide to the same monitor.
2. Select **Capture table**. The editor hides and takes a still of that monitor. Check the green box or drag from one inner cushion corner to the opposite corner. Leave the rails outside.
3. Press **Enter** to start the click-through overlay. For a single still in the editor, press **Space**. **Esc** cancels.
4. Press **F8** to stop live capture and inspect the last frame. **Resume live** reuses the area and guide settings. Capture again if the table moves or changes size.

**Auto line** follows a visible white aim line. If it can't find one, the guide aims from the cue ball toward the pointer. **Pointer** always uses that direction. The overlay does not move the pointer or take shots.

Live mode requires Windows 10 version 2004 or newer, including Windows 11. It uses [Windows display affinity](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity) to keep the overlay out of its own captures and [registers F8](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-registerhotkey) only while running. If another app has reserved F8, use a still frame or free the shortcut.

## Read and adjust the guide

The white path belongs to the cue ball. A hollow circle shows where its center will be at contact. The numbered colors follow the struck balls in order. A dot marks a cushion or pocket. Set **Chain depth** to zero for the cue line alone. **Rebounds** controls the total number of rail reflections across the shot.

| Editor control | Effect |
| --- | --- |
| Click or drag | Aim toward a point. If the cue is missing, click its center first. |
| Left / Right arrow | Rotate the aim by 0.05°. Hold Shift for 0.005°. |
| Shift + click | Set the cue ball and clear the aim. |
| Right-click | Add a missing object ball or remove a false detection. |
| Ball outlines | Check which objects were detected. |
| Radius | Adjust ball radius in source pixels. **Auto** tries three common ball scales. |
| Reset shot | Run detection again or restore the practice table. |

Changes to ball positions and aim apply to the still frame. Setting a new radius reruns detection and clears manual edits. Live mode detects balls afresh on each frame.

## Accuracy and privacy

- Automatic table selection expects a horizontal green or blue table close to 2:1. For other cloth colors or a tight crop, draw the rectangle yourself. On an opened image use **Set bounds**.
- Give the detector a clear view of the cue and the other balls. Check **Ball outlines** and **Radius** when balls are tiny, partly obscured or very similar to the cloth. A dotted or short line may need manual aiming.
- The model casts a ray against balls expanded by one radius and follows the line between centers at impact. It assumes equal radii and mirror reflections. It ignores power, spin, throw, friction, pocket jaws and secondary motions. A tight rack shows one possible sequence. Small errors grow with each hit.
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

For contributions, keep example images synthetic or use material you have permission to share. Add a regression test for detection or geometry changes. The main modules are [table calibration](snooker_guide/table.py), [vision](snooker_guide/vision.py), [shot geometry](snooker_guide/physics.py) and [screen capture](snooker_guide/capture.py).

## License

[MIT](LICENSE) © 2026 imluri. The portable distribution also includes [third-party components](THIRD_PARTY.md) under their respective licenses.
