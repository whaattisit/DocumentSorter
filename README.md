# Document Sorter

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
python scripts/compare_contents.py datasets/contents/contents_<name>.csv --merge-copies
```
`--merge-copies` is needed because some folders are copies (like `lab2` and `lab2 2`), so we count them as one folder. There are also `--weighted`, `--clean-text` and `--model` for experiments, they didn't really help but we left them.

### App
The app looks at files in a folder and suggests where to put each one. If the name is not clear it also reads the text inside the file. Files are moved only after you press the button.

The fine-tuned model from Balzhan is on Hugging Face: [balzhanbd/minilm-file2folder](https://huggingface.co/balzhanbd/minilm-file2folder). It downloads by itself on first run, nothing to copy.

Before running, make a folder with your files and the subfolders you want to sort into (for example `Math`, `Physics`, `Personal`). The app takes subfolders that are already there.

#### Easiest way (Mac)
Install Docker Desktop, then double-click `start.command` in the project folder. It asks which folder to sort, starts everything and opens the page. Press Enter in the terminal window to stop it.

#### Run with Docker
```bash
SORT_DIR=~/Desktop/sorter-test docker compose up --build
```
and open http://localhost:8000

First build is long (10-20 min) because it downloads pytorch and the model. After that it works without internet.

#### How to use
- in the table there is suggested folder for every file and top 3 folders from the model
- if model is not sure the file goes to `Needs review` (yellow rows)
- you can change the folder or choose "не трогать" to skip a file
- **Разложить** moves files, **Отменить последнюю раскладку** returns them back
- **Предложить новые папки** groups similar files from `Needs review`, you can create a folder for a group (or type a name of existing one) and the files are put there
- click on a file name to see the file and the text the model reads
- page can be switched to RU / KZ / EN (buttons on top right)

Nothing is deleted. If file with same name already exists it will be saved as `lab3 (1).pdf`.

#### Without Docker
You need tesseract (see above) and then:
```bash
pip install torch
pip install -r requirements-app.txt
SORT_DIR=~/Desktop/sorter-test uvicorn app.api:app --port 8000
```

Or from terminal:
```bash
python -m app.predictor <file> "Math" "Physics"
python -m app.sorter ~/Desktop/sorter-test
python -m app.sorter ~/Desktop/sorter-test --undo
```

#### Settings
By default the app uses two models together (base MiniLM + fine-tuned), score is the average of both. On our test folder it sorted 13 of 22 files without mistakes, base model alone 11.
- `MODEL_NAME` - other model, or several with comma
- `MIN_SCORE`, `MIN_MARGIN` - when file goes to `Needs review` (0.30 / 0.05 for two models, 0.35 / 0.10 for one)

## Architecture

The proposed architecture is described in the report; here we will attempt to describe the clustering. The model will output embeddings of file names. These embeddings will be clustered, but names alone will not be enough, so additional data about the file is also needed - the date of creation, whether there are any numbers in the file, and so on.
Model most likely will be Sentence-Transformers from Hugging-Face library. We are going to fine-tune it according to our data.

# Evaluation 
TEST: threshold=0.7 ARI=0.618 V=0.773 files=40 Read=40 Without group=5
Test files and labels are in
https://drive.google.com/file/d/1k289wVp24MeFsILfDuqZk712PcOah3HV/view?usp=sharing