# Middleware silent film

An animated figure for a Development Seed blog post about the geo assistant.
The figure shows how the Split and Inject middleware keep large tool results out of the model.

The figure uses one example question: "How many coffee shops near the Taj Mahal?"
It plays as a silent film in six scenes, with title cards between the scenes.

## Files

| File | Contents |
|---|---|
| `index.html` | The figure. This is one file with no build step. Open it in a browser. |
| `middleware-flow.svg` | The Excalidraw export that the figure uses. |
| `record/record.cjs` | A script that records `index.html` as an MP4 file, with the music. |

## Record a video

The repository does not keep the MP4 file. To make the video, do these steps:

1. Install `playwright-core`, a Chromium browser and `ffmpeg`.
2. Run `NODE_PATH=<folder that contains playwright-core> node record/record.cjs light`.
   Use `dark` in place of `light` for the dark theme.
3. The script writes `record/middleware-silent-film-light.mp4`.

The script uses a virtual clock, so each frame is correct, also when the screenshots are slow.

## How the figure works

- The diagram is the Excalidraw SVG export. The script does not change the drawing.
- The script finds each box from its text label. It finds each line from the two boxes at its ends.
- The `STEPS` list in `index.html` defines the scenes. Each scene gives:
  - `card`: the text on the title card.
  - `on`: the labels of the boxes to highlight.
  - `play`: the chips that move along the lines, in sequence.
- An orange pill is a reference, for example `@taj_mahal`. A box with braces is data. A polygon icon shows an area. A dot icon shows places.
- The music is an original ragtime loop. The browser makes the sound with the Web Audio API. There is no audio file.
- The page keeps two settings for each viewer in `localStorage`: title cards on or off, and music on or off.

## Change the drawing

1. Edit the diagram in Excalidraw.
2. Export it as SVG. Select "Embed scene" so that Excalidraw can open the file again.
3. Replace `middleware-flow.svg` with the new export.
4. In `index.html`, replace the `<svg>` element in `<div id="fig">` with the new export.
5. Keep the box labels the same, or change the labels in `STEPS` too.
6. Keep each line end near its box. The script uses the nearest box to find each line.
7. Open `index.html` and look at the browser console. A missing label or line shows a warning there.

## Limits

- The coordinates and the count of 12 coffee shops are sample data.
- The labels "Split" and "Inject" come from the sketch. The runtime uses `StateCaptureMiddleware` and `bind_injected`.
- The page loads Roboto from Google Fonts. Without a network connection, the page uses Arial.
- On a phone, the text in the figure is small because the drawing is wide.
