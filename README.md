# Parakh

**Try a cheap junction fix. Measure it. Keep it only if it works.**
(परख, *parakh*: to test)

## Theme and problem

Theme 02: Protecting Two-Wheeler Riders and Pedestrians.

Two-wheeler riders (46.2%) and pedestrians (20.6%) were two in three of India's road deaths in 2024. Dangerous junctions are often fixed only after people die. Even then there is no quick way to tell if the fix worked, because deaths at one junction are too few to count. Of 16,542 black spots identified on National Highways, only 6,649 had permanent fixes ([Business Standard, October 2026](https://www.business-standard.com/amp/india-news/highway-black-spots-new-penalties-for-contractors-but-repairs-lag-126102300940_1.html)).

## Solution overview

1. **Measure.** A camera counts near-misses at a junction for a week. A similar junction that will not be changed is measured too.
2. **Try.** An engineer picks a cheap temporary fix, such as cones that tighten a corner, a painted refuge or a rubber hump. It goes in overnight.
3. **Decide.** Both junctions are measured again and Parakh says whether the evidence shows the fix worked.

Today it measures pedestrian near-misses and vehicle speeds, including two-wheelers. Near-misses are clips for a person to review, not proof on their own.

| Verdict | Meaning |
|---|---|
| **KEEP** | Near-misses fell by 20% or more, and chance is an unlikely explanation. Build it permanently. |
| **CHANGE** | It helps, but too little. Strengthen it and test again. |
| **REMOVE** | It made things worse, or a worthwhile benefit has been ruled out. |
| **NOT ENOUGH DATA** | It could still be chance. Parakh estimates how many more days to record. |
| **LOOKS BETTER, NOT PROVEN** | It improved, but no unchanged junction was measured. Parakh never says KEEP without one. |

A second week of measurement catches fixes that wear off once drivers get used to them. A daily safety check says when a fix is clearly making things worse, so it can come out early.

## How it works

```
junction video -> find people, bikes, vehicles -> follow each one -> can this camera see well enough?
               -> near-misses per minute walked, each day -> compare with the unchanged junction -> verdict
```

- **Finding and following** (`detect.py`, `track.py`): the YOLOX-s detector on an ordinary processor, then our own tracker based on the ByteTrack method.
- **Near-miss** (`conflicts.py`): a vehicle and a pedestrian use the same spot within 1.5 seconds of each other. This gap is called post-encroachment time. It needs no camera calibration.
- **Camera check** (`conflicts.py`): if vehicles hide people more than 10% of the time, Parakh refuses the camera and reports no near-misses.
- **View check** (`trial.py`): if the share of time people are hidden differs by more than 5 points between periods, there is no near-miss verdict. Fewer near-misses might only mean fewer people were seen.
- **Exposure** (`conflicts.py`): only time spent moving on foot counts, so people waiting longer on a refuge do not make a junction look safer.
- **Speed** (`speed.py`): times each vehicle between two lines a measured distance apart. Useful for short trials, where near-misses are too few to count.
- **Verdict** (`verdict.py`): the change at the trial junction divided by the change at the unchanged one, with a 95% range that widens when days vary a lot. This removes effects that hit both junctions, such as rain or holidays.
- **Privacy** (`analyse.py`): video stays on the computer. Saved clips blur the head area of people and the lower part of vehicles, where number plates are. Anyone the detector misses is not blurred, so a person must check every clip before it is shared.

## Setup and run

Windows, with Python 3.11 or newer. We tested on Python 3.14. No graphics card is needed.

| Command | What it does | Time |
|---|---|---|
| `run.bat` | Installs packages, runs the tests, simulation and real speed trials, opens the report | a few minutes |
| `run_app.bat` | Opens Parakh in your browser: add your videos, drag two lines onto the road, get the verdict. Nothing leaves your computer. | opens in seconds after the first setup |
| `run_full.bat` | Also downloads the model and videos and analyses them | about 30 minutes on a laptop |

On Linux or Mac, run the same `python -m parakh...` lines that are inside the two files.

Test your own trial (columns as in [data/example_trial.csv](data/example_trial.csv)):

```
python -m parakh.report my_trial.csv
```

Analyse your own video:

```
python -m parakh.analyse my_video.mp4 --name mysite
```

This writes `results/mysite/`: an annotated video, a picture of the first 12 near-misses for a person to check, and `blocks.csv`, the counts per time block.

Go from videos to a verdict, using the names you gave each video:

```
python -m parakh.trial --before site_wk1 --after site_wk2 --recheck site_wk3 --comparison-before other_wk1 --comparison-after other_wk2 --comparison-recheck other_wk3
```

### Small cone trial, judged on speed

1. In a private lane, mark two lines across it at least 10 m apart and measure the distance. Fix the camera so that both lines stay in view, well away from the edges of the picture, and the cones do not hide them. Do the same at a second spot that gets no cones.
2. Film both spots before and after the cones go in, with 30 to 40 passes each time (5 is the minimum). Keep the cameras in exactly the same place. Get permission, use soft cones, and ride slowly with helmets.
3. Repeat it all with no cones anywhere. Parakh should not say KEEP.
4. Analyse every video. `--gate` is the two lines in pixels (`x1,y1,x2,y2` for each). Check the white lines in `annotated.mp4`.

```
python -m parakh.analyse before.mp4 --name lane_before --gate 300,200,300,700,900,200,900,700 --gate-metres 10
python -m parakh.analyse after.mp4 --name lane_after --gate 300,200,300,700,900,200,900,700 --gate-metres 10
python -m parakh.trial --speed --before lane_before --after lane_after --comparison-before other_before --comparison-after other_after
```

For speed only, adding `--step 3 --tiles 1` is about four times faster. If the same few riders repeat, who know they are being filmed, it shows that the tool works, not that cones work on a real road.

## Data and components

| Item | Used for | Source and licence |
|---|---|---|
| YOLOX-s | Finding road users | [Megvii](https://github.com/Megvii-BaseDetection/YOLOX), Apache 2.0, trained on COCO |
| ByteTrack | Tracking method (we wrote our own code) | [Zhang et al., 2022](https://arxiv.org/abs/2110.06864) |
| Urban Tracker | Accuracy test: three junction videos with hand labels | [Jodoin, Bilodeau and Saunier, WACV 2014](https://www.jpjodoin.com/urbantracker/dataset.html). No licence is stated, so we do not redistribute the videos. |
| Link Road, Cuttack | Test on a crowded Indian junction | [Subhashish Panigrahi, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Moving_vehicles_in_Link_road,_Cuttack,_Odisha.webm), CC BY-SA 3.0. We added boxes and blur, and our version has the same licence. |
| Minneapolis trials | Verdicts on nine real trials | Published tables in [arXiv:2605.05402](https://arxiv.org/abs/2605.05402) |
| Libraries | | NumPy, SciPy, OpenCV, ONNX Runtime, imageio-ffmpeg, pytest |

The code, documents and demo video were made with Claude, an AI assistant. The voice in the video is computer-generated ([Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), Apache 2.0).

## Results

### Watching junctions: three hand-labelled clips, daytime, about 90 seconds in total

| Test | Result |
|---|---|
| Road users followed for at least half their time in view, in the clips we tuned on | 64 of 64 |
| True encounters found (gap under 5 seconds) | 15 of 18 |
| False alarms among reported encounters | 7 of 22 |
| True near-misses found (gap under 1.5 seconds) | 2 of 3, with 3 false alarms |
| Typical (median) error in the time gap | 0.10 seconds |
| Vehicles timed between two lines | 13 of 16 (two-wheelers 2 of 3), with 1 extra reading that matched no label |
| Typical (median) error in vehicle speed | 1.1%, worst 5.6%, compared with timing the same vehicles from the hand labels, not with a radar gun |
| Speed on a laptop processor | about 0.2 times real time |

We adjusted settings on these same clips, so expect lower accuracy elsewhere. Three near-misses are far too few to judge near-miss accuracy. A person must check each flagged clip for now.

The three vehicles not timed were not the fastest. Two were cars lost near the edge of the picture and one was a bicycle whose track broke.

**Processing time.** On a clear view, one hour of video takes about 3.6 hours. With `--step 3 --tiles 1` it takes about 50 minutes and still timed 14 of 16 vehicles, but found only 11 of 18 encounters, so use it for speed and not for near-misses. Two junctions filmed around the clock for two weeks before and two after would be 56 camera-days, which is too much for one laptop. Recording the same two hours each day gives 112 hours: about 4 days of processing for speed, or 17 for near-misses.

### Verdict: 2,000 simulated trials per row, where the true effect is known

| True situation | KEEP | NOT ENOUGH DATA | CHANGE | REMOVE |
|---|---|---|---|---|
| Fix does nothing | 2.5% | 77.2% | 0% | 20.3% |
| Near-misses fall 50%, 7 days each side | 89.2% | 10.8% | 0% | 0% |
| Near-misses fall 30%, 7 days each side | 40.4% | 58.9% | 0% | 0.7% |
| Near-misses fall 30%, 31 days each side | 90.3% | 5.0% | 4.7% | 0% |
| Near-misses rise 50% | 0% | 11.6% | 0% | 88.4% |
| Fix does nothing, rain cuts near-misses 30% | 2.4% | 80.3% | 0% | 17.3% |
| Same, judged **without** the unchanged junction | **60.8%*** | 39.0% | 0% | 0.2% |

\* Parakh now reports these as LOOKS BETTER, NOT PROVEN.

The last two rows show why the unchanged junction matters: without it, a useless fix is wrongly kept 61% of the time. These simulations assume about 23 near-misses a day at each junction and perfect counting. Quieter junctions need longer.

**How often a fix that works is kept:**

| True effect | 1 week each side | 2 weeks | 4 weeks |
|---|---|---|---|
| Near-misses fall 50% | 89% | 99.7% | 100% |
| Near-misses fall 30% | 40% | 70% | 90% |

**When something else changes at only one junction.** The comparison cannot cancel this:

| Useless fix, plus | Wrongly kept |
|---|---|
| Near-misses halve at the trial junction for one day | 3.4% |
| An unrelated 30% fall at the trial junction all week | 40.4% |
| An unrelated 30% rise at the unchanged junction all week | 25.3% |

So keep a diary of roadworks, markets and events at both junctions, and start again if one lasts all week. More than one unchanged junction would help; Parakh does not support that yet.

**Daily safety check**, asking for 99% confidence, over 7 days (same simulation): it stopped 0.9% of trials where the fix did nothing, 34% where near-misses rose by half and 84% where they doubled, typically on day 3 or 4. Smaller harm is left to the final verdict.

### Verdict: nine real trials in Minneapolis

Using published average speeds, eight junctions looked better, and Parakh calls none of them proven because the study had no unchanged junctions. It says REMOVE at the ninth. At junction 6, speed fell from 13.9 to 12.1 mph in week 1, then rose to 15.7 mph in week 2. After one week it looked like a success.

### Where it fails

- **Crowded junctions seen from a low angle.** At Link Road, Cuttack, vehicles hid people 19% of the time. The tool flagged 145 near-misses in 134 seconds. Many of the ones we looked at were false. This is why we added the camera check, which now refuses that view. The 10% limit rests on only four clips.
- **Night, rain and rural roads.** Not tested. Assume it does not work there yet.
- **Riders seen from above** can look like pedestrians. We reclassify anyone moving faster than 2 body heights a second. That limit was chosen on the test clips, where the gap between walkers and cyclists was small (1.96 against 2.22).
- **Two-wheeler against vehicle near-misses** are not counted yet. Only near-misses involving a pedestrian are.
- **No full trial has been run.** We have not yet placed cones on a road and measured before and after. That is the pilot.

## Demo and pitch

- Demo video: **[ADD LINK]**
- Pitch deck: [Parakh_Pitch.pdf](docs/Parakh_Pitch.pdf)
- Idea document: [Parakh_Idea.docx](docs/Parakh_Idea.docx)

## Team

M Charulatha and Asitha Srithar, Amrita Vishwa Vidyapeetham.

The team chose the problem and the idea. The code, documents and demo video were made with Claude, an AI assistant.
