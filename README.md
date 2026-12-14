# Smart Interactive Whiteboard

USTHB, Computer Vision project 2026-2027 (Python + NumPy).

A fixed camera films the whiteboard. A projector displays the interface on it.
The user points with a coloured marker on the index finger. The two buttons of
a presentation remote produce a **left click** (Next) and a **right click**
(Previous) at the pointer position.

## Installation

```
pip install -r requirements.txt          # numpy + opencv-python
python tools/make_assets.py              # (already done) regenerates lesson/gallery images
python tools/test_core.py                # checks our NumPy algorithms against OpenCV
```

## Running

| Command | Use |
|---|---|
| `python main.py` | real use: camera + projector, fullscreen |
| `python main.py --windowed` | same thing, in a normal window |
| `python main.py --fake-camera --windowed` | **no hardware needed**: synthetic camera, the mouse plays the hand |
| `python main.py --sim --windowed` | no camera, the pointer = the mouse |
| `python main.py --camera 1` | use another webcam |

The application always starts on its main menu. Everything (calibration,
colour learning, remote test, settings) can be done from the interface.

## Setting up for the demonstration

1. **Projector**: extend the desktop. In `config.json` set `display.width/height`
   to the projector resolution and `display.window_x` to the x offset of the
   projector screen (e.g. `1920` if it is on the right of a 1920-px laptop screen).
2. **Board size**: measure the projected area on the board in millimetres and set
   `board.width_mm` / `board.height_mm`.
3. **Remote**: run `python tools/key_sniffer.py`, press both buttons, note the codes.
   You can also use *Settings > Remote buttons test > Learn ...* and then *Save settings*.
4. **Marker colour**: in the *Operator - camera view* window (laptop screen),
   left-click on the marker: its colour is learned (median HSV ± tolerance).
   Then *Settings > Save settings*.
5. **Calibration**: *Settings > Camera calibration*. In the camera window, click the
   4 corners of the projected area in the order **top-left, top-right,
   bottom-right, bottom-left**. Check the re-projected grid, press NEXT (or Enter).
6. **Validation**: put the marker on each projected target and press NEXT.
   The mean and maximum error in mm are displayed and saved.

## Controls

| Input | Action |
|---|---|
| Remote NEXT | left click: select a button, pen down/up, zoom in at the pointer (image viewer with Write OFF) |
| Remote PREVIOUS | right click: back, lift pen / undo, zoom out |
| Laptop keys | `h` home, `c` calibration, `d` camera window, `m` mouse/camera pointer, `f` fullscreen, `l`/`r` left/right click, `q` quit, `Esc` back |
| Mouse buttons | same as the remote (backup) |

## Code structure

```
main.py                     entry point (argument parsing)
config.json                 all parameters (no code change during the demo)
whiteboard/
  config.py                 load / save configuration
  camera.py                 acquisition thread (cv2.VideoCapture) + FakeCamera
  imgproc.py                NumPy: downsampling, BGR->HSV/YCrCb, thresholds,
                            erosion/dilation/opening/closing, connected components
  detection.py              marker / skin detection, ROI tracking, confirmation, hold
  geometry.py               homography by normalised DLT (SVD)
  calibration.py            image -> board (mm) -> screen (px) mapping, save/load
  filters.py                One Euro filter, filtered pointer state
  remote.py                 key codes -> left/right click, learning, pynput option
  os_mouse.py               optional real OS mouse control
  gfx.py                    NumPy drawing: rectangles, circles, thick lines, bilinear zoom
  ui.py                     theme, buttons, ink layers (drawing / annotations)
  app.py                    main loop, interaction logic, rendering
  screens/                  menus, drawing, lesson, viewer, calibration, settings
assets/                     lesson.json, lesson illustrations, gallery images
tools/
  test_core.py              validation of our algorithms against OpenCV
  headless_demo.py          scripted run of the whole application, saves screenshots
  key_sniffer.py            displays the key codes of the remote
  make_assets.py            generates the lesson / gallery images
```

## Use of OpenCV (justified)

OpenCV is used only for: camera acquisition (`VideoCapture`), windows / keyboard /
mouse events (`imshow`, `waitKeyEx`, `setMouseCallback`), image file decoding and
saving (`imread`, `imwrite`) and font rendering (`putText`). All image processing
and geometry is implemented with NumPy: colour conversion, thresholding,
morphology, connected components, centroid, homography, bilinear zoom and drawing
primitives. `tools/test_core.py` checks each of them against the OpenCV equivalent.

## Writing on images and PDF files

Put your images in `assets/images` (png, jpg, bmp, webp, tif) and your PDF files in
`assets/documents`; they appear in *Image gallery* and *Documents (PDF)*.

To use a file that is not in these folders, press **Open from my PC...** (first button of
the gallery / documents menu): a file dialog opens on the laptop screen (needs `tkinter`,
included with Python on Windows/macOS; Linux: `sudo apt install python3-tk`).

In the viewer, press **Write: ON** (right panel):

| Input | Action |
|---|---|
| NEXT (left click) on the page | pen down / pen up (draw by moving your finger) |
| PREVIOUS (right click) | lift the pen, or undo the last stroke |
| Colour / size buttons, Eraser, Undo, Clear | pen settings |
| Zoom + / Zoom - / Rotate / Page > | work with the buttons while Write is ON |
| Save PNG | saves the image (or PDF page) with the notes in `drawings/` |

Notes are stored as vectors in image coordinates, **one list per image and per PDF
page**: they follow zoom and rotation and stay sharp. They are kept until
*Reset application*. With **Write: OFF**, left click zooms as before.

## Beige theme (hand detection)

The interface is light beige so the camera sees the hand / marker clearly. It is
tuned to stay away from the detector's ranges: no green in the interface (marker
colour) and a background with Cr ~ 131 (the skin range starts at Cr 135).
Colours are in `whiteboard/ui.py` (top block). `python tools/test_annotation.py` runs
a scripted test of the annotation feature.

## Writing is cut / the hand is lost sometimes

* **Cuts in the writing** (fixed): a missed detection no longer ends the stroke. A loss shorter
  than 0.7 s is bridged; a longer loss, leaving the page, or reappearing far away after a pause
  starts a new stroke (`StrokeGuard` in `whiteboard/filters.py`). `python tools/test_stroke_continuity.py`.
* **Detection tuning** (`config.json`): `lost_frames` 10 (position kept longer), `roi_margin` 120
  (follows faster moves), `filter.beta` 0.06 (less lag), camera `fps` 30.
* **If the marker / hand is still lost**:
  1. Re-learn the colour: in the *Operator - camera view* window, left-click on the marker while
     the interface is displayed (the light of the projection changes its colour), then *Save settings*.
  2. Avoid white-out: set `camera.exposure` in `config.json` (Windows: try -5 to -7, Linux: 80 to 150)
     so the bright beige does not overexpose the marker. `null` = camera auto.
  3. Light the marker evenly, no window / lamp behind the hand, a vivid marker (saturation > 100).
  4. Hand without marker: *Settings > Detection* = skin or MediaPipe.

## MediaPipe detection (Settings > Detection: mediapipe)

`pip install mediapipe`. The model `models/hand_landmarker.task` (8 MB) is downloaded the first
time (internet needed once, 15 s time-out). Loading runs in the background: the interface stays
responsive and a message tells when it is ready. If it fails (no internet, library missing), the
previous detection method is restored automatically and the reason is displayed. Offline: download
the file by hand (link in `models/README.txt`) and copy it into `models/`.
