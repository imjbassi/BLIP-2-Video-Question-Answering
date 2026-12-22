# BLIP-2 Video Question Answering (VQA)

This repository implements a Video Question Answering (VQA) pipeline using Salesforce’s [BLIP-2 FLAN-T5 XL](https://huggingface.co/Salesforce/blip2-flan-t5-xl) model. The system answers natural language questions about videos by extracting key frames, applying vision-language prompting, and generating JSON-formatted predictions compatible with EvalAI.

---

## Contents

* [Overview](#overview)
* [How It Works](#how-it-works)
* [Quickstart](#quickstart)
* [Directory Structure](#directory-structure)
* [Model and Dataset](#model-and-dataset)
* [Example Output](#example-output)
* [EvalAI Submission](#evalai-submission)
* [Dependencies](#dependencies)
* [Results](#results)
* [License](#license)

---

## Overview

| Component  | Description                                                     |
| ---------- | --------------------------------------------------------------- |
| Model      | BLIP-2 FLAN-T5 XL (Vision-Language Transformer)                 |
| Task       | Video Question Answering (VQA)                                  |
| Input      | `.mp4` video + associated multiple-choice question              |
| Output     | Predicted answer (`submission.json`)                            |
| Use Case   | Perception Test Challenge (EvalAI VQA benchmark)                |
| Evaluation | Multiple-choice accuracy score based on model-generated answers |

---

## How It Works

The system extracts representative frames from each input video, applies multimodal prompting with the BLIP-2 model, selects the most relevant answer from multiple-choice options, and compiles all results into a `submission.json` file for EvalAI evaluation.

### Step-by-Step

1. **Frame Extraction**
   Three frames are extracted per video (start, middle, end) using OpenCV.

2. **Prompt Construction**
   Each question is paired with the extracted frames and formatted into a multimodal prompt.

3. **Answer Generation**
   The prompt is passed to BLIP-2, which generates a textual response using vision-language reasoning.

4. **Answer Matching**
   The model output is matched against multiple-choice options to select the closest valid answer.

5. **Result Logging**
   The answer is saved in a format compatible with EvalAI's submission interface.

---

## Quickstart

### Clone and Setup

```bash
git clone https://github.com/imjbassi/BLIP-2-Video-Question-Answering.git
cd BLIP-2-Video-Question-Answering
pip install torch torchvision transformers opencv-python tqdm
```

### Add Data

* Place validation videos into: `valid_videos/videos/`
* Place question annotations into: `mc_question_valid_annotations/mc_question_valid.json`

### Run Inference

```bash
python run_blip2_validation.py
```

The output will be saved as `submission.json` in the current directory. Run `python submission.py` afterwards to flatten it into `submission_fixed.json`.

`vqa_inference.py` is a command-line variant that samples a configurable number of frames (8 by default) and writes `vqa_predictions.json`:

```bash
python vqa_inference.py --video_dir valid_videos/videos --annotations mc_question_valid_annotations/mc_question_valid.json
```

`run_blip2_test.py` runs the test split from `test_videos.zip` and `test_annotations.zip` and writes `submission_test.json`.

---

## Directory Structure

```bash
BLIP-2-Video-Question-Answering/
│
├── run_blip2_validation.py        # Main pipeline script (validation split, 3 frames)
├── vqa_inference.py               # Command-line variant (configurable frame count)
├── run_blip2_test.py              # Test split pipeline (reads the challenge zip files)
├── submission.py                  # Flattens submission.json into submission_fixed.json
├── cut_frame_mapping_valid.json
├── submission.json                # Output predictions (created by run_blip2_validation.py)
├── valid_videos/
│   └── videos/                    # Raw .mp4 input videos (not included)
├── mc_question_valid_annotations/
│   └── mc_question_valid.json     # EvalAI question annotation format (not included)
└── README.md
```

---

## Model and Dataset

* **Model:** [BLIP-2 FLAN-T5 XL](https://huggingface.co/Salesforce/blip2-flan-t5-xl)
* **Framework:** Hugging Face Transformers
* **Dataset:** EvalAI Perception Test Challenge validation set
* **Benchmark Format:** Each sample consists of a video and a multiple-choice question.

---

## Example Output

**Question:**

> What is the woman doing in the video?

**Options:**

> (A) She is cooking. (B) She is dancing. (C) She is reading.

**Predicted Answer:**

> B

**JSON Output Format:**

`run_blip2_validation.py` writes one list of option letters per video, in question order:

```json
{
  "video_1234": ["B", "A", "C"],
  ...
}
```

`vqa_inference.py` writes a list of `{"question_id": ..., "answer": "B"}` entries, and `run_blip2_test.py` writes `{"id": ..., "answer_id": 1, "answer": "She is dancing."}` entries per video.

---

## EvalAI Submission

Once `submission.json` is generated, upload it to the [Perception Test Challenge on EvalAI](https://eval.ai/web/challenges/challenge-page/2091):

* **Submission Modes:**

  * `0-shot`, `8-shot`, `all-shot`, or `fine-tuned`

* **Visibility:**

  * Public (for leaderboard) or Private

* **Evaluation Metric:**

  * Multiple-choice accuracy

---

## Dependencies

* Python 3.8+
* PyTorch
* Hugging Face Transformers
* OpenCV
* tqdm

Install all with:

```bash
pip install torch torchvision transformers opencv-python tqdm
```

---

## Results

| Evaluation Mode | Accuracy (example only) |
| --------------- | ----------------------- |
| 0-shot          | 47.3%                   |
| 8-shot          | 55.1%                   |
| All-shot        | 58.9%                   |

*Note: These figures are illustrative placeholders, not scores measured with this code. The scripts in this repository only run zero-shot inference and do not compute accuracy; real scores come from the EvalAI evaluation of a submission. Actual results may vary depending on model checkpoint and prompt design.*

---

## License

This project is licensed for academic and non-commercial use.
