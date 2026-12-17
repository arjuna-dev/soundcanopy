# Fieldwork

Open [the offline player](../outputs/Fieldwork.html) or listen to [the full mix](../outputs/Fieldwork.wav). Choose a section to start there. Press Loop to keep working on it. Reset all restores the sound controls. Playback and loop settings are separate.

## Listening experiments

* **First call** uses the original Canopy opening at its original speed. The controls prepare the next section.
* **Flock chords** assigns a chord tone to each call. Turn Pitch lock up to reduce pitch bends, then down to hear each call retain its original shape. The whole call still moves to the chosen register. The background here is wind, surf and rain so a stray bird cannot accidentally add another note.
* **Birdsong** passes the lead line among the calls. The short calls leave gaps during sustained notes.
* **Wind choir** uses the same moving air for all voices. To isolate the chord, set Independent field, Bass and Melody to zero. Increase Focus for narrower pitches. The wind needs energy near the target frequency. Some notes recede as the gust changes.
* **Rain rhythm** uses excerpts of rain recorded on a roof, canvas and water. The pulse follows tempo. Independent rain does not.
* **Spectral relay** analyzes 55 bands of the live field. Each musical voice favors the stronger bands near its note. Reach sets the maximum shift in semitones. Set it to zero to hear the bands without translation. A handoff overlaps the old and new sources for 48 milliseconds. Band gain controls how much they stand out. The swap counter totals handoffs across all six voices.
* **Motion** uses the pitch movement of the vocal and chords to narrow resonances in rain, wind and sea. Raise Harmony and lower Melody to hear the inner voices.
* **Flock and rain** combines the two groups of birds with rain percussion.
* **Full forest** plays the full 32 bar arrangement with the moving bands, handoffs, calls and rain. Use the same mix controls to compare combinations.

The short studies share the opening eight bars for comparison. The score is a new interpretation of It’s Snowing! in D major. I regularized the rhythm and used F sharp for the uncertain late F notes. Humanize starts at zero. It varies musical onset times, while the internal detail of every recording stays free. The original tempo is 108 BPM.

Magic Pause keeps the playhead and recordings running. Resonances broaden around frozen centers and translated bands recede. Chirps and rain return to their own rhythms. The effect depends on the section. Existing calls finish and you may still hear pitches in the ambient sounds.

## Rebuild

Run `uv run lab/build.py` from the project folder with Node and FFmpeg installed. Then run `node lab/check.cjs` to verify the musical clock, chord assignments, live holds, band transfers and harmony controls.

The build reads the first 44 beats of outputs/Canopy.wav and the individual clips in assets. It measures each bird call in a spectrogram and saves a pitch contour for playback. The HTML embeds the prepared recordings and audio engine. The WAV uses the same engine at 24 kHz with the default controls. The browser interpolates to 48 kHz.

Edit the score, sections and playback in engine.js, the controls in index.html and the source excerpts in build.py. Rendered files are regenerated on every build.

See [individual credits](assets/credits.txt) and the [ESC 50 license file](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE). I selected clips listed individually as CC0 from Karol J. Piczak’s collection of Freesound excerpts. The collection as a whole has separate terms.
