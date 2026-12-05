# Accessibility standards

Notes on the ISO standards that bear on AirTouch's accessibility work: gaze
pointing, blink and pinch gestures, spoken commands, and the setup and settings
that go with them. The work itself is listed in [TODO.md](TODO.md).

There is no single ISO standard for gaze, blink and voice input. The guidance
is spread across several, and none covers eye tracking specifically.

These notes were gathered on 5 December 2026 from the standards' published
scopes and catalogue listings. The standards themselves are paywalled (WCAG
excepted) and their full texts have not been read, so check a standard before
relying on a detail here.

## By aspect

| Aspect of AirTouch | Standard | What it covers |
| --- | --- | --- |
| Accessibility of the software overall | [ISO 9241-171:2025][171], *Software accessibility* | The main one. Second edition, published December 2025, replacing the 2008 *Guidance on software accessibility*. For those who specify, design, develop, evaluate and procure software. |
| Designing the gestures (long blink, pinch) | [ISO 9241-960:2017][960], *Framework and guidance for gesture interactions* | Choosing and defining gestures, organising gesture sets, feedback when a gesture starts and completes, gesture tolerance, and documenting gesture sets. Confirmed current in 2022. |
| Gesture consistency across devices | [ISO/IEC 30113][30113] series, *Gesture-based interfaces across devices and methods* | Part 1 (2015) is the framework and requires no particular recognition technology. Parts 11 and 12 standardise single-point and multi-point gestures for common system actions. |
| Spoken commands ("close mic", send) | [ISO/IEC 30122][30122] series, *Voice commands* | Four parts: framework and general guidance, constructing and testing, translation and localisation, and registration. It covers small sets of memorable commands, not free dictation. |
| Measuring pointing precision | [ISO/TS 9241-411:2012][411], *Evaluation methods for the design of physical input devices* | One-directional and multi-directional tapping tests, with throughput as the measure, plus a comfort and effort questionnaire. See the note below. |
| Success criteria to design against | [ISO/IEC 40500:2025][40500], which is WCAG 2.2 | Written for web content, but free to read and the usual yardstick. Most relevant here: adjustable timing, target size, pointer cancellation and motion actuation. [Approved as an ISO standard in October 2025][w3c]. |

## Notes

**Gaze pointing has no standard of its own.** ISO/TS 9241-411 excludes gesture
and voice input and does not list eye trackers among its devices. Researchers
measure gaze pointing by borrowing its tapping protocol all the same: [Zhang
and MacKenzie (2007)][zhang] applied the earlier ISO 9241-9 method to an eye
tracker and reported a throughput of 3.78 bits/s against 4.68 bits/s for a
mouse. This is the natural way to measure each calibration option in the
calibration research.

**Settings that can be reached by the people who need them.** [ISO/IEC
24786:2009][24786], *Accessible user interface for accessibility settings*, was
written for exactly what the setup tutorial and quick settings menu are for:
letting people with disabilities reach and change accessibility settings on
their own. ISO lists it as withdrawn while [BSI still shows it as
current][24786bsi], so treat it as a reference and not as something to conform
to.

**Feedback that does not depend on sight.** A long blink means the user's eyes
are closed, so anything that matters during one needs a signal other than the
screen. ISO 9241-960 covers feedback on gesture initiation and completion; the
beep when Claude is responding follows from the same concern.

## Also relevant, not re-checked

These apply too, but are listed from memory and were not looked up when these
notes were written. Confirm the edition before citing one.

- ISO 9241-110, *Interaction principles*: controllability, error robustness
  and the other principles a dialogue should meet.
- ISO 9241-129, *Guidance on software individualization*: bears on per-user
  configurations and defaults.
- ISO 9241-20: the approach to accessibility across the ISO 9241 series.
- ISO/IEC 29138-1, *User accessibility needs*.

## Where each applies in the to-do list

- **Calibration research**: the ISO/TS 9241-411 tapping test, to measure the
  precision each calibration duration achieves.
- **Customizable gestures and the long blink**: ISO 9241-960 for defining,
  tolerating and documenting gestures, and ISO/IEC 30113 for consistency.
- **Speaking a command to Claude**: ISO/IEC 30122 for the spoken commands.
- **Setup tutorial and quick settings menu**: ISO 9241-171 overall, with
  ISO/IEC 24786 as a reference.

[171]: https://www.iso.org/standard/86308.html
[960]: https://www.iso.org/standard/62535.html
[30113]: https://www.iso.org/standard/53233.html
[30122]: https://webstore.iec.ch/publication/25561
[411]: https://www.iso.org/standard/54106.html
[40500]: https://www.iso.org/standard/91029.html
[w3c]: https://www.w3.org/WAI/news/2025-10-21/wcag22-iso
[zhang]: https://www.yorku.ca/mack/hcii2007.html
[24786]: https://www.iso.org/standard/41556.html
[24786bsi]: https://knowledge.bsigroup.com/products/information-technology-user-interfaces-accessible-user-interface-for-accessibility-settings
