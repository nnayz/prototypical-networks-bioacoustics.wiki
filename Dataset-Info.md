# Dataset

## Dataset Information

The main dataset is divided into two main sections:
- Development Set
- Evaluation Set

The Development Set is further pre-split into two main parts:
- Training Set
- Valdiation Set

### Training Set

Training Set contain five different sub-folders [ BV, HV, JD, MT, WMW ]. The Statistics for each folder is given below.

| Statistics | Values |
|------------|--------|
|Number of audio recordings| 174 |
|Total duration| 21 hours |
|Total classes(excl. UNK)| 47 |
|Total events(excl. UNK)| 14229 |


**Note: sub folder does not represent the class label in any way whatsoever**

BV: BirdVox-DCASE-10h
- Contains 5 audio files from four different autonomous recording units.

| Statistics | Values |
|------------|--------|
|Number of audio recordings| 5 |
|Total duration| 10 hours |
|Total classes(excl. UNK)| 11 |
|Total events(excl. UNK)| 9026 |
|Ratio event/duration| 0.04 |
|Sampling Rate| 24,000 Hz |

HV: Hyenas

| Statistics | Values |
|------------|--------|
|Number of audio recordings| 5 |
|Total duration| 5 hours |
|Total classes(excl. UNK)| 3 |
|Total events(excl. UNK)| 61 |
|Ratio event/duration| 0.05 |
|Sampling Rate| 6000 Hz |


JD: Jackdaws

| Statistics | Values |
|------------|--------|
|Number of audio recordings| 1 |
|Total duration| 10 minutes |
|Total classes(excl. UNK)| 1 |
|Total events(excl. UNK)| 357 |
|Ratio event/duration| 0.06 |
|Sampling Rate| 22,050 Hz |


MT: Meerkats

| Statistics | Values |
|------------|--------|
|Number of audio recordings| 2 |
|Total duration| 1 hour 10 minutes |
|Total classes(excl. UNK)| 4 |
|Total events(excl. UNK)| 1294 |
|Ratio event/duration| 0.04 |
|Sampling Rate| 8,000 Hz |


WMW: Western Mediterranean Wetlands Bird dataset

| Statistics | Values |
|------------|--------|
|Number of audio recordings| 161 |
|Total duration| 4 hours 40 minutes |
|Total classes(excl. UNK)| 28 |
|Total events(excl. UNK)| 2941 |
|Ratio event/duration| 0.24 |
|Sampling Rate| various |


#### Annotation format for Training

Annotation files have the same name as their corresponding audiofiles with extension `*.csv`. For the traning set multi-class annotations are provided, with positive (POS), negative (NEG) and unkown (UNK) values for each class. UNK indicates uncertainty about a class and we can choose to ignore it.

| Audiofilename | Starttime | Endtime | CLASS_1 | CLASS_2, ... , CLASS_N |
|---------------|-----------|---------|---------|------------------------|
| example.wav   | 0.5       | 2.5     | POS     | NEG, ..., UNK          |
| example.wav   | 3.0       | 4.0     | NEG     | POS, ..., NEG          |

Where:
- Audiofilename: Name of the audio file
- Starttime: Start time of the event in seconds
- Endtime: End time of the event in seconds
- CLASS_1 ... CLASS_N: Class labels with POS, NEG, UNK values

### Validation Set

**⚠️ IMPORTANT**: The validation set comprises of six sub-folders (HB, PB, ME, RD, PB24 and PW) in the full DCASE 2024 dataset. **Our implementation uses only a subset of 3 folders: ME, PB, and PB24.**

**There is no overlap between training set and validation set classes.**

| Statistics | Full DCASE 2024 | Our Implementation |
|------------|-----------------|-------------------|
|Number of audio recordings| 43 | 12 (ME: 2, PB: 6, PB24: 4) |
|Total duration| 49 hours 57 min | ~5 hours 20 min |
|Total classes (excl UNK)| 7 | 6 |
|Total events (excl UNK)| 3504 | ~715 |

**Why we use a subset**: Our project focuses on a manageable subset of the validation data for efficient experimentation while maintaining the few-shot learning challenge.

**Note: Sub folder does not represent the class name. Class names are to be derived from the `*.csv` files.**

ME: Unkown

| Statistics | Values |
|------------|--------|
|Number of audio reocrdings| 2 |
|Total duration| 20 minutes |
|Total classes (excl UNK)| 2 |
|Total events(excl UNK)| 73 |
|Sampling rate| 48000 Hz |


PB: Unkown

| Statistics | Values |
|------------|--------|
|Number of audio reocrdings| 6 |
|Total duration| 3 hours |
|Total classes (excl UNK)| 2 |
|Total events(excl UNK)| 292 |
|Sampling rate| 44,100 Hz |

PB24: Unkown

| Statistics | Values |
|------------|--------|
|Number of audio reocrdings| 4 |
|Total duration| 2 hours |
|Total classes (excl UNK)| 2 |
|Total events(excl UNK)| 350 |
|Sampling rate| 44,100 Hz |


#### Validation Annotation format

Annotation files have the same name as their corresponding audiofiles with extension `*.csv`. For the validation set single-class (class of interest) annotations are provided, with positive (POS), unkown (UNK) values. UNK indicates uncertainty about a class and we can choose to ignore it. Each audio file should be treated separately of the rest, as there is possible overlap between the classes of the evaluation set across different audio files.

**Must treat the task a five-shot setting and only use the first five POS annotations for the class of interest for each file, when truing to predict the rest.**

Example of the annotation file for `audio_val.wav`:

|Audiofilename|Starttime|Endtime|Q|
|-------------|---------|-------|-|
|audio_val.wav|1.1|2.2|POS|
|audio_val.wav|99.9|100.0|UNK|

### Evaluation Set

**⚠️ IMPORTANT**: The evaluation set in the full DCASE 2024 dataset contains 8 folders (CHE, CHE23, CT, CW, DC, MGE, MS, QU) totaling 66 audio files. **Our implementation uses only a subset of 3 folders: HB, PW, and RD.**

**There is no overlap between training/validation and evaluation set classes.**

| Statistics | Full DCASE 2024 | Our Implementation |
|------------|-----------------|-------------------|
|Number of audio recordings| 66 | 31 (HB: 10, PW: 15, RD: 6) |
|Total duration| ~45 hours | ~42 hours |
|Total classes (excl UNK)| 8 | 3 |
|Folders| 8 | 3 |

**Why we use a subset**: Similar to validation, we focus on a manageable subset of the evaluation data for efficient experimentation.

#### Evaluation Annotation format

Same as validation: single-class annotations with POS/UNK values. The first 5 POS annotations must be used as support examples for few-shot detection.

















