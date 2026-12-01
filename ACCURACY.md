# Accuracy and evaluation

Run the formal YOLO evaluation from the project root with:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

The machine-readable report is written to [`outputs/evaluation.json`](./outputs/evaluation.json). When the web app is running, the **Model accuracy** panel displays that report using D3 and provides a JSON download.

## Latest local run

The report was generated with the AR-Mahjong YOLOv8n ONNX checkpoint at a 40% confidence threshold, with multi-scale voting and close-up checks. The previous single-pass detector matched 5/6 development cases and 8/10 test cases at the same threshold.

| Split | Exact-hand accuracy | Result |
| --- | ---: | ---: |
| Development | 100.0% | 6 / 6 cases |
| Test | 90.0% | 9 / 10 cases |

Slice results:

- Development: clear 100.0% (4/4), illustration 100.0% (2/2).
- Test: clear 100.0% (4/4), multi-tile 100.0% (4/4), difficult 50.0% (1/2).
- Brightness robustness: 0% flip rate; all four paired cases remained exact matches after darkening.

The remaining test error was a South wind classified as West. These are exact-hand matches on the repository’s manually labeled development/test cases, not a general accuracy guarantee. The test labels are still marked as pending teammate review in [`evaluation/cases.json`](./evaluation/cases.json). Confidence scores are model scores, not calibrated probabilities. Add representative photos from your own tile sets before using these numbers as a deployment benchmark.
