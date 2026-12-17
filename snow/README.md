# Canopy · It’s Snowing!

Open [Snow](../outputs/Snow.html) in Chrome. It plays offline. Select Hear the phrase, wait for the water to change pitch, then press Magic Pause. Give the sound about three seconds to settle. Release notes picks up wherever the music has reached.

The reference is the first 77 seconds of the December recording. The score is an interpretation in D. Its timing follows the performance at the default 108 BPM. The chord names describe the arrangement. Some guitar tones are hard to separate from the voice.

## Edit and rebuild

From the project folder run `uv run snow/build.py` with Node and FFmpeg installed. The original Canopy script provides the sound brushes. The original recording is only needed to revisit the transcription. The build writes Snow.wav and Snow.html into outputs. To rebuild after changing just the player or engine, run `uv run snow/build.py --pack` after the first build.

* In build.py edit phrases, notes, changes and voicings. Each phrase alternates seconds and pitch names and ends with its release time. Lowercase b is B2. Uppercase B is B3.
* In engine.js the grain method matches overlapping pieces of the opening and song as the tempo changes. The tune method steers five resonances in the forest. The first two follow the voice. The others follow the guitar. Motion narrows the bands. Holding their centers lets the bands widen again. Their sound comes entirely from the running field.
* In player.html the top image maps the score at its original tempo. The lower display measures the live output. The WAV is a continuous performance with no holds. The player decodes compressed sources for a smaller file.
