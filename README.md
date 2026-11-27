# CoLAGaze

This repository contains the code for preprocessing the CoLAGaze text, eye-tracking and behavioral data and conducting the data analysis described in the paper [CoLAGaze: A Corpus of Eye Movements for Linguistic Acceptability](https://dl.acm.org/doi/10.1145/3715669.3723120).


# Accessing the data via OSF
The data is stored on [OSF](https://osf.io/gj2uk/files/osfstorage). It includes the following components:

* Annotated stimuli: Text materials with grammaticality annotations, corresponding Areas of Interest (AOI) files, and associated textual features.

* Eye-tracking data: Provided in multiple formats, including raw .edf files, ASCII exports, gaze events (e.g., fixations and saccades) before and after vertical drift correction, and reading measures at both the word and sentence levels.

* Data quality reports: Documentation reporting calibration and validation scores, data loss ratios, blink rates, dwell time on stimuli.

* Plots: Trial-level visualizations including main sequence plots, trace plots, and gaze event plots.

* Behavioral data: Participants’ responses to comprehension questions and grammatical acceptability judgments.

* Participant metadata: Demographic and sociolinguistic background information provided via questionnaires.


# Accessing the data via pymovements
CoLAGaze is integrated into the [pymovements](https://pymovements.readthedocs.io/en/v0.9.0/index.html) package. And can be accessed with Python or R code. 

Python code:
```python
import pymovements as pm
# Specify the dataset name and the local data directory.
dataset = pm.Dataset(name ='CoLAGaze',path ='data/')
# Download the dataset
dataset.download ()
```

R code:
```R
pm <- import ("pymovements")
# Specify the dataset name and the local data directory
dataset = pm$Dataset ('CoLAGaze', path ='data/')
# Download the dataset
dataset$download ()
```


# Data processing

* Stimuli data processing
  - map character level AOIs to word-level AOIs: `word_index_mapping.py`
  - compute word-level surprisal: `compute_surprisal.py`
  - compute word_level textual features (length, lemma frequency) and sentence-level textual features: `compute_lemma_frequency.py`, `compute Berzak's_scanpathreg_feat.py`
* Behavioral data processing
  - check the accuracy of the comprehension questions responses: `CQ_responses_accuracy_check.py`
  - check the accuracy of the grammatical acceptability judgments responses `grammaticality_responses_accuracy_check.py`
* Gaze data processing
  - denoise the data and extract gaze events (fixations and saccades): `preprocessing.py`
  - correct vertical drift for some trials (manual correction): `vertical drift correction.py`
  - compute word-level reading measures and sentence level reading measures:`map_events_compute_features.py`
  - compute scanpath regularity based on [What is the scanpath signature of syntactic reanalysis?](https://pdf.sciencedirectassets.com/272580/1-s2.0-S0749596X11X00050/1-s2.0-S0749596X11000179/main.pdf?X-Amz-Security-Token=IQoJb3JpZ2luX2VjEKr%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJIMEYCIQDuHFQ3AAYTx8GJaXu4iupT5kqwEVIJhaOzGgZKUZkHKQIhALAhVlmfWxSgEHM1fHn2wpxZhKbmJPWc%2FheRFujJHdfLKrwFCJP%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEQBRoMMDU5MDAzNTQ2ODY1Igxp8Fn3deYqmkll8dMqkAXZ%2Fl0WhpplcGYsPTRYnYrd5HznFTlf%2Fq6TUkxt9YSso67miW4ywSBK%2FI%2BzxSVaONLDcKC7nKp0v9DOkcW8LF9fb2MVspXjwDKKfJUq5H%2B6CRw2SQrw1LHTKmheID8LWe97Bed29d78E2sQtz70VUq4qK%2Ft%2FdkmWeksBQr43nn9w2aMbxeGEk%2FonOtSKoFcKJGMXfPTXnIMVQYpxScKNQfo22WiVi99reTbcMpiria69GgqtK%2BehF2joS0gCX2TRKOVgpuPEhf7PeikaILbwXKoAqePbXuwDjEaO56b7UBz874X3E9mTiaWsxmCuNGHB%2BByqgqQlxy%2FJ14J5M4pvOrh7yvqlfHDC%2B74JpmMRL4Yh6LHyQCaHDZczbcz85VAyzOc2thtwW0C52dGt6ZmqyYObBAD99t8AK%2FNNCtsAlK6ztTFaauJICF371UznN1f5xpFJO49GgZi8tpvIsfi6b23AJr6VnBUI0WkIBuQ289kRPRDzKiyRZ2ehJxdL%2Fp%2BDwDrtYQbYsZGOSdMppEcJV7z6siAenr8WuoIDaRCP0Q2gsvF3dCIhcRylyEDiSaC3lRrEeCNkTMIvS33akiqvipYmKTI1fyxlJw%2BowP6GOXy6%2BDNZtiF6yhX0kKqgA3fKF%2FD7NUfaWQ%2FKB%2BMWXiQ1VwiKNHU%2FOftuxWQENLd9dYvsunrHMi23DSld1R6mGDnnAxgSgBHA9Ll631wOGUz5lzzAYmBXOxQ0zgqrpyatchTBUiK%2BHTvwJA%2FSVE5ZoDG76KCy7xdoCEroqyevk7vqeBmmusxaL6jjra%2BnGYajKgzmzUlhRZpIy9QRcDzH9GVnUh3hM1Jg6olNe3YmBtJY9A1Y0j4nPQXAd3Pae%2Fc8x6v5jCR9MvCBjqwAfTfuYNZwOylko8trRy0qwdNvXhFYFZKyJgh%2BcigmWU9RfAJctjxZjH9zDoTyqVAevmI%2FjOhGUoDQEBn3iuxdZvsmCBnQYKs%2Be%2FAKY3pFIbMSJWdaazA057g68HzNx%2BAir1pWy9tGl%2FBrTLMRbU7sgM%2FDiDU0F6tSIoOvJJWljuXo9PEH7ZxH84NBHwV7NCuf1qOOoQhSbw6LUnT4ymK4b0dmmm%2BEJIvocL31XXqEo1v&X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Date=20250618T175310Z&X-Amz-SignedHeaders=host&X-Amz-Expires=300&X-Amz-Credential=ASIAQ3PHCVTYQBHHE5CM%2F20250618%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Signature=7f6fc6d5ed1a3bed69d08f3aee080ea4df05f771593a06ab07ddd8f1a34fdc30&hash=d5bbe0ff6787c1743a6c0684d1668bf3fc631e75c5a015d7ca6a03fa78a7e5b0&host=68042c943591013ac2b2430a89b270f6af2c76d8dfd086a07176afe7c76c2c61&pii=S0749596X11000179&tid=spdf-e93a413d-b3ab-4b67-b05a-e03dac2905b2&sid=e53ddf3288ce3345aa08f9946ae5f5024dc5gxrqb&type=client&tsoh=d3d3LnNjaWVuY2VkaXJlY3QuY29t&rh=d3d3LnNjaWVuY2VkaXJlY3QuY29t&ua=190e5d5355030651520154&rr=951ca50a78f275ff&cc=ch): `compute Berzak's_scanpathreg_feat.py`
  - compute features from [Predicting Native Language from Gaze](https://aclanthology.org/P17-1050.pdf):`compute Berzak's_scanpathreg_feat.py` 

# Visualisation 
* create main sequence plots, trace plots, and gaze event plots: `create_plots.py`

# Analysis
* alalyse the difference between reading measures for grammatical and ungrammatical sentences, visualise: `CoLAGaze analysis.R`

# Data quality reports
* extract calibration and validation quality: `calibration_validation_report.py`
* compute dwell time on stimuli and skipping rate for content words and function words: `dwell_time_skip_rate_report.py`


# Citation

If you use CoLAGaze or the accompanying preprocessing and
analysis code in your research, please cite the following paper:

```bibtex
@inproceedings{bondar2025colagaze,
  author    = {Bondar, Anna and Reich, David Robert and J{\"a}ger, Lena Ann},
  title     = {CoLAGaze: A Corpus of Eye Movements for Linguistic Acceptability},
  year      = {2025},
  booktitle = {Proceedings of the 2025 Symposium on Eye Tracking Research and Applications},
  publisher = {Association for Computing Machinery},
  series    = {ETRA '25},
  articleno = {9},
  numpages  = {9},
  doi       = {10.1145/3715669.3723120},
  url       = {https://doi.org/10.1145/3715669.3723120}
}
```








