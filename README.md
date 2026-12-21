# Machine-Learning-final-project

## Myrzkassymov Azizkhan, Batyrbayeva Balzhan, Bakhtygereyeva Anel

### Instruction

To train model you need to use packages from requirements.txt 

#### For Mac
To use virtual environment 
```bash
cd Machine-Learning-II-final-project
python -m venv .venv
source .venv/bin/activate
```

#### For Windows
To use virtual environment 
```bash
cd Machine-Learning-II-final-project
python -m venv .venv
source .venv/scripts/activate
```

#### To install everything
```bash
pip install -r requirements.txt
```

Note that you should have latest version of pip installed

Also you will need pytorch for this, but you should install it from official pytorch site manually.

### Datasets
Datasets must be downloaded locally, I will text link later

### Reading file contents (OCR)
Some file names say nothing about the file (`lab3.pdf`, `IMG_0042.jpg`), so we open these files and read the text. Images and scans are read with OCR (Tesseract).

**1. Install Tesseract** (it is not installed with pip)
- Mac: `brew install tesseract tesseract-lang`
- Windows: use the Tesseract installer, select Russian and Kazakh, and add Tesseract to PATH

**2. Collect the text.** Run it on the same computer where the file names were collected, with the same `--mask-names`:
```bash
python scripts/collect_contents.py datasets/raw/filenames_<name>.csv --mask-names <Name> <Surname>
```
Add `--limit 20` to try it on 20 files first. The result is saved to `datasets/contents`. **Do not upload it**, it contains text from personal files.

**3. Compare search with and without the text**
```bash
python scripts/compare_contents.py datasets/contents/contents_<name>.csv
```

## Architecture

The proposed architecture is described in the report; here we will attempt to describe the clustering. The model will output embeddings of file names. These embeddings will be clustered, but names alone will not be enough, so additional data about the file is also needed - the date of creation, whether there are any numbers in the file, and so on.
Model most likely will be Sentence-Transformers from Hugging-Face library. We are going to fine-tune it according to our data.