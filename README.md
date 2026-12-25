# Parakh

**Try a cheap junction fix. Measure it. Keep it only if it works.**
(परख, *parakh*: to test)

## Theme and problem

Theme 02: Protecting Two-Wheeler Riders and Pedestrians.

Two-wheeler riders (46.2%) and pedestrians (20.6%) were two in three of India's road deaths in 2024. Dangerous junctions are often fixed only after people die. Even then there is no quick way to tell if the fix worked, because deaths at one junction are too few to count. Of 16,542 black spots identified on National Highways, only 6,649 had permanent fixes ([Business Standard, October 2026](https://www.business-standard.com/amp/india-news/highway-black-spots-new-penalties-for-contractors-but-repairs-lag-126102300940_1.html)).

## Solution overview

1. **Measure.** A camera counts near-misses at a junction for a week. A similar junction that will not be changed is measured too.
2. **Try.** An engineer picks a cheap temporary fix, such as cones that tighten a corner, a painted refuge or a rubber hump. It goes in overnight.
3. **Decide.** Both junctions are measured again and Parakh gives one of four verdicts.

| Verdict | Meaning |
|---|---|
| **KEEP** | Near-misses fell by 20% or more, and chance is an unlikely explanation. Build it permanently. |
| **CHANGE** | It helps, but too little. Strengthen it and test again. |
| **REMOVE** | It made things worse, or a worthwhile benefit has been ruled out. |
| **NOT ENOUGH DATA** | It could still be chance. Parakh estimates how many more days to record. |

A second week of measurement catches fixes that wear off once drivers get used to them.

## How it works

```
junction video -> find people, bikes, vehicles -> follow each one -> can this camera see well enough?
               -> near-misses per minute walked, each day -> compare with the unchanged junction -> verdict
```

- **Finding and following** (`detect.py`, `track.py`): the YOLOX-s detector on an ordinary processor, then our own tracker based on the ByteTrack method.
- **Near-miss** (`conflicts.py`): a vehicle and a pedestrian use the same spot within 1.5 seconds of each other. This gap is called post-encroachment time. It needs no camera calibration.
- **Camera check** (`conflicts.py`): if vehicles hide people more than 10% of the time, Parakh refuses the camera and reports no near-misses.
- **Verdict** (`verdict.py`): the change at the trial junction divided by the change at the unchanged one, with a 95% range that widens when days vary a lot. This removes effects that hit both junctions, such as rain or holidays.
- **Privacy** (`analyse.py`): video stays on the computer. Saved clips blur the head area of people and the lower part of vehicles, where number plates are.

## Setup and run

Windows, with Python 3.11 or newer. We tested on Python 3.14. No graphics card is needed.

| Command | What it does | Time |
|---|---|---|
| `run.bat` | Installs packages, runs the tests, simulation and real speed trials, opens the report | a few minutes |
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
| Road users followed for at least half their time in view | 64 of 64 |
| True encounters found (gap under 5 seconds) | 15 of 18 |
| False alarms among reported encounters | 7 of 22 |
| True near-misses found (gap under 1.5 seconds) | 2 of 3, with 3 false alarms |
| Typical (median) error in the time gap | 0.10 seconds |
| Speed on a laptop processor | about 0.2 times real time |

We adjusted settings on these same clips, so expect lower accuracy elsewhere. Three near-misses are far too few to judge near-miss accuracy. A person must check each flagged clip for now.

### Verdict: 2,000 simulated trials per row, where the true effect is known

| True situation | KEEP | NOT ENOUGH DATA | CHANGE | REMOVE |
|---|---|---|---|---|
| Fix does nothing | 2.5% | 77.2% | 0% | 20.3% |
| Near-misses fall 50%, 7 days each side | 89.2% | 10.8% | 0% | 0% |
| Near-misses fall 30%, 7 days each side | 40.4% | 58.9% | 0% | 0.7% |
| Near-misses fall 30%, 31 days each side | 90.3% | 5.0% | 4.7% | 0% |
| Near-misses rise 50% | 0% | 11.6% | 0% | 88.4% |
| Fix does nothing, rain cuts near-misses 30% | 2.4% | 80.3% | 0% | 17.3% |
| Same, **without** the unchanged junction | **60.8%** | 39.0% | 0% | 0.2% |

The last two rows show why the unchanged junction matters: without it, a useless fix is wrongly kept 61% of the time. These simulations assume about 23 near-misses a day at each junction and perfect counting. Quieter junctions need longer.

### Verdict: nine real trials in Minneapolis

Using published average speeds, Parakh says KEEP at eight junctions and REMOVE at one. At junction 6, speed fell from 13.9 to 12.1 mph in week 1, then rose to 15.7 mph in week 2. A one-week check would have kept it. The study had no unchanged junctions, so all nine verdicts are provisional.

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
