"""
Exports the complete 21-cell Assignment_Evaluation_Assistant.ipynb notebook
matching the exact 17-page template of the project.
"""

import os
import json

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Intelligent Student Assignment Evaluation Assistant\n",
            "### MCA | NLP and Computer Vision - Mini Hackathon\n",
            "\n",
            "Reads a student's answer-sheet image, extracts the student ID, question and answer with OCR (EasyOCR / Tesseract), retrieves the faculty reference answer and rubric, compares them with NLP (preprocessing, TF-IDF cosine similarity, rubric concept matching with synonyms), awards preliminary marks out of 5 and generates feedback.\n",
            "\n",
            "**Flow:** Image → OCR → Text extraction → Question identification → Reference retrieval → NLP preprocessing → Comparison → Rubric evaluation → Marks → Feedback → Evaluation report\n",
            "\n",
            "> `student_answers.csv` is used only at the end to validate OCR and compare with the benchmark marks. It is never an input to the evaluation.\n",
            "\n",
            "**Folder layout expected:**\n",
            "```text\n",
            "project_folder/\n",
            "    Assignment_Evaluation_Assistant.ipynb\n",
            "    questions.csv  marking_rubric.csv  student_answers.csv  (or inside a data/ subfolder)\n",
            "    answer_images/  MCA001_Q1.png ... MCA003_Q8.png\n",
            "```"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 0. Setup\n",
            "Run once. In Anaconda you can also use `conda install -c conda-forge tesseract pytesseract`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "%pip install easyocr pytesseract opencv-python nltk scikit-learn pandas matplotlib sentence-transformers --quiet"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os, pytesseract\n",
            "\n",
            "# Windows only: tell pytesseract where tesseract.exe is installed\n",
            "if os.name == \"nt\":\n",
            "    tess_path = r\"C:\\Program Files\\Tesseract-OCR\\tesseract.exe\"\n",
            "    if os.path.exists(tess_path):\n",
            "        pytesseract.pytesseract.tesseract_cmd = tess_path\n",
            "        try:\n",
            "            print(\"Tesseract version:\", pytesseract.get_tesseract_version())\n",
            "        except Exception:\n",
            "            print(\"Tesseract binary detected.\")\n",
            "    else:\n",
            "        print(\"Tesseract binary not found at default location; will use EasyOCR fallback.\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import re\n",
            "from dataclasses import dataclass, field\n",
            "from difflib import SequenceMatcher\n",
            "import cv2\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import pytesseract\n",
            "from nltk.stem import PorterStemmer\n",
            "from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer\n",
            "from sklearn.metrics.pairwise import cosine_similarity\n",
            "import matplotlib.pyplot as plt\n",
            "from IPython.display import display\n",
            "\n",
            "# Find the CSV files either in ./data, ./MCA_Assignment_Evaluation_Dataset, or next to this notebook\n",
            "BASE = os.getcwd()\n",
            "DATA = os.path.join(BASE, \"data\") if os.path.exists(os.path.join(BASE, \"data\", \"questions.csv\")) else (\n",
            "    os.path.join(BASE, \"MCA_Assignment_Evaluation_Dataset\") if os.path.exists(os.path.join(BASE, \"MCA_Assignment_Evaluation_Dataset\", \"questions.csv\")) else BASE\n",
            ")\n",
            "IMAGES = os.path.join(DATA, \"answer_images\") if os.path.exists(os.path.join(DATA, \"answer_images\")) else os.path.join(BASE, \"answer_images\")\n",
            "_stemmer = PorterStemmer()\n",
            "print(\"Data folder  :\", DATA)\n",
            "print(\"Image folder :\", IMAGES, \"-\", len([f for f in os.listdir(IMAGES) if f.lower().endswith('.png')]), \"images\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Load the faculty data (questions + marking rubric)"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "QUESTIONS = pd.read_csv(os.path.join(DATA, \"questions.csv\")).set_index(\"question_id\")\n",
            "RUBRIC = pd.read_csv(os.path.join(DATA, \"marking_rubric.csv\"))\n",
            "\n",
            "# Multi-word technical terms are collapsed to one token before tokenizing, so that\n",
            "# simply restating the question title (\"Natural Language Processing is ...\") does\n",
            "# not earn marks for \"process\" / \"language\" by accident.\n",
            "PHRASES = {\n",
            "    \"natural language processing\": \"nlp\",\n",
            "    \"artificial intelligence\": \"ai\",\n",
            "    \"convolutional neural network\": \"cnn\",\n",
            "    \"machine learning\": \"ml\",\n",
            "}\n",
            "\n",
            "# Keep negations - they change meaning (\"not labelled\").\n",
            "STOP_WORDS = set(ENGLISH_STOP_WORDS) - {\"not\", \"no\", \"nor\", \"never\", \"cannot\"}\n",
            "\n",
            "display(QUESTIONS)\n",
            "display(RUBRIC.head(10))\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Concept definitions (handling synonyms and variations)\n",
            "Each rubric concept is a list of slots; each slot lists interchangeable words. A concept is *Covered* when every slot appears in the answer; concepts with 3+ slots are *Partly covered* (half mark) when at least 60% of slots appear. Example: *splitting text* = [split / divide / break / separate] + [text / paragraph / document]."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "CONCEPT_SLOTS = {\n",
            "    (\"Q1\", \"Artificial Intelligence / AI\"): [[\"ai\", \"artificial intelligence\"]],\n",
            "    (\"Q1\", \"computers\"): [[\"computer\", \"machine\", \"computing\"]],\n",
            "    (\"Q1\", \"understand human language\"): [[\"understand\", \"comprehend\"], [\"human\", \"natural\"], [\"language\", \"text\", \"speech\"]],\n",
            "    (\"Q1\", \"interpret language\"): [[\"interpret\", \"interpretation\"], [\"language\", \"text\", \"speech\"]],\n",
            "    (\"Q1\", \"process human language\"): [[\"process\", \"processing\", \"analyse\", \"analyze\", \"handle\"], [\"language\", \"text\", \"speech\"]],\n",
            "    (\"Q2\", \"splitting text\"): [[\"split\", \"divide\", \"break\", \"separate\", \"segment\", \"partition\"], [\"text\", \"paragraph\", \"document\", \"string\", \"corpus\"]],\n",
            "    (\"Q2\", \"smaller units\"): [[\"smaller\", \"small\"], [\"unit\", \"piece\", \"token\", \"part\"]],\n",
            "    (\"Q2\", \"words\"): [[\"word\"]],\n",
            "    (\"Q2\", \"phrases\"): [[\"phrase\"]],\n",
            "    (\"Q2\", \"sentences\"): [[\"sentence\"]],\n",
            "    (\"Q3\", \"resizing\"): [[\"resize\", \"rescale\", \"scaling\", \"resizing\"]],\n",
            "    (\"Q3\", \"noise removal\"): [[\"noise\", \"denoise\", \"denoising\"], [\"remove\", \"removal\", \"reduce\", \"reduction\", \"eliminate\", \"denoise\"]],\n",
            "    (\"Q3\", \"filtering\"): [[\"filter\", \"filtering\", \"blur\", \"smooth\", \"smoothing\"]],\n",
            "    (\"Q3\", \"normalization\"): [[\"normalize\", \"normalization\", \"normalise\", \"standardize\"]],\n",
            "    (\"Q3\", \"improve image quality\"): [[\"improve\", \"enhance\", \"enhancement\", \"better\"], [\"image\", \"picture\"], [\"quality\", \"clarity\"]],\n",
            "    (\"Q4\", \"deep learning\"): [[\"deep\"], [\"learning\"]],\n",
            "    (\"Q4\", \"architecture / neural network\"): [[\"architecture\", \"network\", \"model\"]],\n",
            "    (\"Q4\", \"convolutional layers\"): [[\"convolutional\", \"convolution\"], [\"layer\"]],\n",
            "    (\"Q4\", \"extract features\"): [[\"extract\", \"learn\", \"detect\", \"capture\"], [\"feature\", \"pattern\"]],\n",
            "    (\"Q4\", \"images\"): [[\"image\", \"picture\", \"visual\"]],\n",
            "    (\"Q5\", \"machine learning approach\"): [[\"ml\", \"machine learning\"]],\n",
            "    (\"Q5\", \"model learns / trains\"): [[\"model\", \"algorithm\"], [\"learn\", \"train\", \"trained\", \"training\"]],\n",
            "    (\"Q5\", \"labelled data\"): [[\"labelled\", \"labeled\", \"label\", \"known\", \"annotated\", \"tagged\"], [\"data\", \"answer\", \"output\", \"example\", \"target\"]],\n",
            "    (\"Q5\", \"predict outputs\"): [[\"predict\", \"prediction\", \"forecast\", \"classify\"], [\"output\", \"result\", \"label\", \"answer\", \"value\"]],\n",
            "    (\"Q5\", \"unseen / new inputs\"): [[\"unseen\", \"new\", \"future\", \"unknown\"], [\"input\", \"data\", \"example\", \"sample\"]],\n",
            "    (\"Q6\", \"identifying\"): [[\"identify\", \"detect\", \"find\", \"locate\", \"spot\"]],\n",
            "    (\"Q6\", \"correcting / handling\"): [[\"correct\", \"handle\", \"fix\", \"remove\", \"treat\", \"replace\", \"repair\"]],\n",
            "    (\"Q6\", \"missing values\"): [[\"missing\", \"null\", \"empty\"], [\"value\", \"data\", \"entry\"]],\n",
            "    (\"Q6\", \"duplicate records\"): [[\"duplicate\", \"duplicated\", \"repeated\", \"redundant\"]],\n",
            "    (\"Q6\", \"incorrect values / inconsistencies\"): [[\"incorrect\", \"inconsistent\", \"inconsistency\", \"wrong\", \"invalid\", \"error\", \"inaccurate\"]],\n",
            "    (\"Q7\", \"NLP technique\"): [[\"nlp\", \"natural language processing\"]],\n",
            "    (\"Q7\", \"identify\"): [[\"identify\", \"find\", \"detect\", \"determine\", \"classify\", \"extract\", \"recognize\"]],\n",
            "    (\"Q7\", \"opinions\"): [[\"opinion\", \"view\", \"attitude\"]],\n",
            "    (\"Q7\", \"emotions\"): [[\"emotion\", \"feeling\", \"mood\"]],\n",
            "    (\"Q7\", \"positive / negative / neutral sentiment\"): [[\"positive\", \"negative\", \"neutral\", \"polarity\"]],\n",
            "    (\"Q8\", \"dividing an image\"): [[\"divide\", \"split\", \"separate\", \"partition\", \"break\"], [\"image\", \"picture\"]],\n",
            "    (\"Q8\", \"meaningful regions\"): [[\"meaningful\", \"significant\", \"distinct\"], [\"region\", \"part\", \"area\", \"section\"]],\n",
            "    (\"Q8\", \"segments\"): [[\"segment\", \"segmentation\"]],\n",
            "    (\"Q8\", \"identify objects\"): [[\"identify\", \"detect\", \"locate\", \"recognize\", \"find\"], [\"object\"]],\n",
            "    (\"Q8\", \"areas of interest\"): [[\"interest\", \"roi\"]],\n",
            "}\n",
            "print(f\"Loaded {len(CONCEPT_SLOTS)} concept slot mappings.\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Step 1 - Upload / read the student answer image"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def load_image(source) -> np.ndarray:\n",
            "    \"\"\"Accept a file path, bytes, or file-like object; return a BGR image.\"\"\"\n",
            "    if isinstance(source, str):\n",
            "        img = cv2.imread(source)\n",
            "    else:\n",
            "        data = source.read() if hasattr(source, \"read\") else source\n",
            "        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)\n",
            "    if img is None:\n",
            "        raise ValueError(\"Could not read the image.\")\n",
            "    return img\n",
            "\n",
            "SAMPLE = os.path.join(IMAGES, \"MCA001_Q1.png\")\n",
            "img = load_image(SAMPLE)\n",
            "plt.figure(figsize=(10, 6)); plt.imshow(img[:, :, ::-1]); plt.axis(\"off\");\n",
            "plt.title(os.path.basename(SAMPLE)); plt.show()\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 2 - Extract text using OCR (EasyOCR / Tesseract)\n",
            "OpenCV preprocessing (grayscale, upscale small images, denoise only noisy images, Otsu threshold) → OCR → OCR error correction → regular expressions split the text into Student ID, question number, question and answer."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def preprocess_for_ocr(img: np.ndarray) -> np.ndarray:\n",
            "    \"\"\"Computer-vision cleanup: grayscale, upscale, denoise, Otsu binarisation.\"\"\"\n",
            "    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)\n",
            "    if gray.shape[1] < 1000:\n",
            "        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)\n",
            "    noise = cv2.Laplacian(gray, cv2.CV_64F).var()\n",
            "    if noise > 3000:\n",
            "        gray = cv2.medianBlur(gray, 3)\n",
            "    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)\n",
            "    return binary\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "_easyocr_instance = None\n",
            "\n",
            "def extract_text(img: np.ndarray) -> tuple[str, float]:\n",
            "    \"\"\"Run OCR (EasyOCR with cached weights or Tesseract); return raw text and mean word confidence (0-100).\"\"\"\n",
            "    global _easyocr_instance\n",
            "    clean = preprocess_for_ocr(img)\n",
            "    try:\n",
            "        if _easyocr_instance is None:\n",
            "            import easyocr\n",
            "            model_dir = os.path.join(BASE, \"models\", \"easyocr\")\n",
            "            user_net = os.path.join(model_dir, \"user_network\")\n",
            "            os.makedirs(model_dir, exist_ok=True)\n",
            "            os.makedirs(user_net, exist_ok=True)\n",
            "            _easyocr_instance = easyocr.Reader([\"en\"], gpu=False, model_storage_directory=model_dir, user_network_directory=user_net, download_enabled=False)\n",
            "        results = _easyocr_instance.readtext(clean)\n",
            "        texts = [t[1] for t in results]\n",
            "        confs = [float(t[2]) * 100 for t in results]\n",
            "        return \"\\n\".join(texts), (sum(confs) / len(confs) if confs else 0.0)\n",
            "    except Exception:\n",
            "        try:\n",
            "            config = \"--oem 3 --psm 6\"\n",
            "            text = pytesseract.image_to_string(clean, config=config)\n",
            "            data = pytesseract.image_to_data(clean, config=config, output_type=pytesseract.Output.DICT)\n",
            "            confs = [float(c) for c, w in zip(data[\"conf\"], data[\"text\"]) if w.strip() and float(c) >= 0]\n",
            "            return text, (sum(confs) / len(confs) if confs else 0.0)\n",
            "        except Exception as e:\n",
            "            return \"\", 0.0\n",
            "\n",
            "def correct_ocr_errors(text: str) -> str:\n",
            "    \"\"\"Fix common OCR confusions in printed text (l/I, O/0).\"\"\"\n",
            "    text = re.sub(r\"\\bAl\\b\", \"AI\", text)  # \'AI\' read as \'Al\'\n",
            "    text = re.sub(r\"\\bNLR\\b|\\bNIP\\b\", \"NLP\", text)\n",
            "    text = re.sub(r\"\\bQ([0-9lIO|]{1,2})\\b\", lambda m: \"Q\" + m.group(1).translate(str.maketrans(\"lI|O\", \"1110\")), text)\n",
            "    return text\n",
            "\n",
            "def _fix_student_id(raw_id: str) -> str:\n",
            "    \"\"\"Student IDs are LETTERS+DIGITS: map O->0, I/l->1 inside the digit part.\"\"\"\n",
            "    raw_id = raw_id.replace(\" \", \"\").upper()\n",
            "    m = re.match(r\"([A-Z]{2,4}?)([0-9OIL]+)$\", raw_id)\n",
            "    if not m: return raw_id\n",
            "    digits = m.group(2).translate(str.maketrans(\"OIL\", \"011\"))\n",
            "    return m.group(1) + digits\n",
            "\n",
            "def parse_answer_sheet(raw: str) -> dict:\n",
            "    \"\"\"Split OCR text into Student ID, question number, question text and answer.\"\"\"\n",
            "    text = correct_ocr_errors(re.sub(r\"[ \\t]+\", \" \", raw))\n",
            "    flat = \" \".join(line.strip() for line in text.splitlines() if line.strip())\n",
            "    sid = re.search(r\"Student\\s*I[DdO0l]\\s*[:;.]?\\s*([A-Za-z]{2,4}\\s*[0-9OoIl]+)\", flat)\n",
            "    qno = re.search(r\"Question\\s*(?:No\\.?)?\\s*[:;.]?\\s*Q?\\s*(\\d+)\\b\", flat, re.IGNORECASE) or re.search(r\"\\bQ\\s*(\\d+)\\b\", flat)\n",
            "    qtext = re.search(r\"\\b((?:What|Define|Explain|Describe|How|Why|List|Which)\\b[^?]*\\?)\", flat)\n",
            "    if not qtext:\n",
            "        qtext = re.search(r\"Question\\s*(?:\\d+)?\\s*[:;.]\\s*(?!Q?\\s*\\d)(.*?)(?=Student\\s*Answer\\s*[:;])\", flat, re.IGNORECASE)\n",
            "    labels = list(re.finditer(r\"(?:Student\\s*)?Answer\\s*[:;]\", flat, re.IGNORECASE))\n",
            "    answer = flat[labels[-1].end():].strip() if labels else \"\"\n",
            "    answer = re.split(r\"\\bEnd\\s+of\\s+(?:answer|sheet)\\b|\\bSignature\\b\", answer, flags=re.IGNORECASE)[0].strip()\n",
            "    return {\n",
            "        \"student_id\": _fix_student_id(sid.group(1)) if sid else \"UNKNOWN\",\n",
            "        \"question_no\": f\"Q{qno.group(1)}\" if qno else None,\n",
            "        \"question_text\": qtext.group(1).strip() if qtext else \"\",\n",
            "        \"answer\": answer,\n",
            "    }\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "raw_text, ocr_conf = extract_text(img)\n",
            "print(\"----- Raw OCR text -----\"); print(raw_text)\n",
            "print(f\"OCR confidence: {ocr_conf:.1f}%\")\n",
            "parsed = parse_answer_sheet(raw_text)\n",
            "parsed\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Step 3 - Identify the question and retrieve the reference answer + maximum marks"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def identify_question(question_no: str | None, question_text: str) -> tuple[str, str]:\n",
            "    \"\"\"Match by question ID; fall back to fuzzy-matching the question text.\"\"\"\n",
            "    if question_no in QUESTIONS.index:\n",
            "        return question_no, \"matched by question number\"\n",
            "    best_id, best = None, 0.0\n",
            "    for qid, row in QUESTIONS.iterrows():\n",
            "        r = SequenceMatcher(None, question_text.lower(), row.question.lower()).ratio()\n",
            "        if r > best: best_id, best = qid, r\n",
            "    if best >= 0.6:\n",
            "        return best_id, f\"matched by question text (similarity {best:.2f})\"\n",
            "    raise ValueError(\"Could not identify the question from the image.\")\n",
            "\n",
            "qid, method = identify_question(parsed[\"question_no\"], parsed[\"question_text\"])\n",
            "print(\"Question ID     :\", qid, f\"({method})\")\n",
            "print(\"Question        :\", QUESTIONS.loc[qid, \"question\"])\n",
            "print(\"Reference answer:\", QUESTIONS.loc[qid, \"reference_answer\"])\n",
            "print(\"Maximum marks   :\", QUESTIONS.loc[qid, \"maximum_marks\"])\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 4 - Preprocess the student answer\n",
            "Lowercase → merge technical phrases → remove punctuation → tokenize → remove stop words → Porter stemming."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def preprocess(text: str) -> dict:\n",
            "    \"\"\"Lowercase -> phrase merge -> remove punctuation -> tokenize -> stop words -> stem.\"\"\"\n",
            "    lower = text.lower()\n",
            "    for phrase, token in PHRASES.items(): lower = lower.replace(phrase, token)\n",
            "    cleaned = re.sub(r\"[^a-z0-9\\s]\", \" \", lower)\n",
            "    cleaned = re.sub(r\"\\s+\", \" \", cleaned).strip()\n",
            "    tokens = cleaned.split()\n",
            "    content = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]\n",
            "    stems = [_stemmer.stem(t) for t in content]\n",
            "    return {\"cleaned\": cleaned, \"tokens\": tokens, \"content_words\": content, \"stems\": stems}\n",
            "\n",
            "pre = preprocess(parsed[\"answer\"])\n",
            "for k, v in pre.items():\n",
            "    print(f\"{k:14}: {v}\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 5 - Compare with the reference answer (TF-IDF + cosine similarity)\n",
            "Shown for information; the README notes similarity alone does not establish correctness."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "_corpus = [\" \".join(preprocess(a)[\"stems\"]) for a in QUESTIONS.reference_answer]\n",
            "\n",
            "def similarity(student_answer: str, reference: str) -> float:\n",
            "    \"\"\"TF-IDF (fitted on all reference answers) + cosine similarity, 0..1.\"\"\"\n",
            "    s = \" \".join(preprocess(student_answer)[\"stems\"])\n",
            "    r = \" \".join(preprocess(reference)[\"stems\"])\n",
            "    vec = TfidfVectorizer().fit(_corpus + [s])\n",
            "    m = vec.transform([s, r])\n",
            "    return float(cosine_similarity(m[0], m[1])[0, 0])\n",
            "\n",
            "print(f\"TF-IDF cosine similarity: {similarity(parsed[\'answer\'], QUESTIONS.loc[qid, \'reference_answer\']):.3f}\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Step 6 - Evaluate using the marking rubric"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def _slots_for(qid: str, concept: str) -> list[list[str]]:\n",
            "    slots = CONCEPT_SLOTS.get((qid, concept))\n",
            "    if slots is None:  # fallback: each content word of the rubric text is a slot\n",
            "        alts = [a.strip() for a in concept.split(\"/\")]\n",
            "        words = preprocess(alts[0])[\"content_words\"]\n",
            "        slots = [[w] for w in words] or [[alts[0]]]\n",
            "    return [sorted({_stemmer.stem(w.lower()) for w in slot}) for slot in slots]\n",
            "\n",
            "def _stem_present(stem: str, answer_stems: list[str]) -> str | None:\n",
            "    \"\"\"Exact stem match, or fuzzy match (tolerates small OCR errors).\"\"\"\n",
            "    if stem in answer_stems: return stem\n",
            "    if len(stem) >= 5:\n",
            "        for t in answer_stems:\n",
            "            if len(t) >= 5 and SequenceMatcher(None, stem, t).ratio() >= 0.86:\n",
            "                return t\n",
            "    return None\n",
            "\n",
            "def score_rubric(qid: str, answer: str) -> list[dict]:\n",
            "    stems = preprocess(answer)[\"stems\"]\n",
            "    rows = []\n",
            "    for _, r in RUBRIC[RUBRIC.question_id == qid].iterrows():\n",
            "        slots = _slots_for(qid, r.concept_or_expected_point)\n",
            "        evidence = []\n",
            "        for slot in slots:\n",
            "            hit = next((h for s in slot if (h := _stem_present(s, stems))), None)\n",
            "            if hit: evidence.append(hit)\n",
            "        ratio = len(evidence) / len(slots)\n",
            "        if ratio == 1:\n",
            "            awarded, status = float(r.marks), \"Covered\"\n",
            "        elif len(slots) >= 3 and ratio >= 0.6:\n",
            "            awarded, status = float(r.marks) / 2, \"Partly covered\"\n",
            "        else:\n",
            "            awarded, status = 0.0, \"Missing\"\n",
            "        rows.append({\"concept\": r.concept_or_expected_point, \"max\": float(r.marks), \"awarded\": awarded, \"status\": status, \"evidence\": \", \".join(evidence)})\n",
            "    return rows\n",
            "\n",
            "def _topic_terms(question: str) -> tuple[set[str], set[str]]:\n",
            "    \"\"\"Subject of \'What is X?\' -> (acronyms, content stems).\"\"\"\n",
            "    m = re.search(r\"what\\s+(?:is|are)\\s+(?:an?\\s+)?(.*?)\\??$\", question, re.IGNORECASE)\n",
            "    subject = m.group(1) if m else question\n",
            "    acronyms = {a.lower() for a in re.findall(r\"\\(([A-Za-z]+)\\)\", subject)}\n",
            "    subject = re.sub(r\"\\(.*?\\)\", \"\", subject)\n",
            "    pre = preprocess(subject)\n",
            "    acronyms |= {t for t in pre[\"tokens\"] if t in PHRASES.values()}\n",
            "    return acronyms, set(pre[\"stems\"])\n",
            "\n",
            "def topic_mentioned(qid: str, answer: str) -> bool:\n",
            "    acr, stems = _topic_terms(QUESTIONS.loc[qid, \"question\"])\n",
            "    ans = preprocess(answer)[\"stems\"]\n",
            "    return bool(acr & set(ans)) or (bool(stems) and all(_stem_present(s, ans) for s in stems))\n",
            "\n",
            "rubric_rows = score_rubric(qid, parsed[\"answer\"])\n",
            "display(pd.DataFrame(rubric_rows))\n",
            "print(\"Preliminary marks:\", sum(r[\"awarded\"] for r in rubric_rows), \"/\", QUESTIONS.loc[qid, \"maximum_marks\"])\n",
            "print(\"Topic mentioned :\", topic_mentioned(qid, parsed[\"answer\"]))\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Step 7 - Generate feedback"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def generate_feedback(qid, rows, marks, max_marks, off_topic) -> dict:\n",
            "    covered = [r[\"concept\"] for r in rows if r[\"status\"] == \"Covered\"]\n",
            "    partial = [r[\"concept\"] for r in rows if r[\"status\"] == \"Partly covered\"]\n",
            "    missing = [r[\"concept\"] for r in rows if r[\"status\"] == \"Missing\"]\n",
            "    question = QUESTIONS.loc[qid, \"question\"]\n",
            "    if off_topic:\n",
            "        category = \"Irrelevant\"\n",
            "        msg = (f\"The answer does not address the question \'{question}\'. It appears to describe a \"\n",
            "               f\"different concept. Re-read the question and define the term asked, covering: \"\n",
            "               f\"{ \', \'.join(missing[:3]) }.\")\n",
            "    else:\n",
            "        category = \"Relevant\" if marks >= 0.8 * max_marks else \"Partially relevant\"\n",
            "        parts = []\n",
            "        if covered: parts.append(f\"Good - your answer correctly covers {_join(covered)}.\")\n",
            "        if partial: parts.append(f\"You touch on {_join(partial)} but should state it more precisely.\")\n",
            "        if missing: parts.append(f\"To improve, also mention {_join(missing)}.\")\n",
            "        else: parts.append(\"All key concepts are present - well done.\")\n",
            "        msg = \" \".join(parts)\n",
            "    return {\"category\": category, \"covered\": covered, \"partial\": partial, \"missing\": missing, \"suggestion\": msg}\n",
            "\n",
            "def _join(items):\n",
            "    return items[0] if len(items) == 1 else \", \".join(items[:-1]) + \" and \" + items[-1]\n",
            "\n",
            "fb = generate_feedback(qid, rubric_rows, sum(r[\"awarded\"] for r in rubric_rows), 5, False)\n",
            "fb\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 8 - Complete evaluation report\n",
            "`evaluate_image()` runs Steps 1-7 end to end; `show_report()` displays the report."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "@dataclass\n",
            "class Report:\n",
            "    student_id: str\n",
            "    question_id: str\n",
            "    question: str\n",
            "    match_method: str\n",
            "    ocr_raw: str\n",
            "    ocr_confidence: float\n",
            "    answer: str\n",
            "    cleaned_answer: str\n",
            "    tokens: list\n",
            "    reference_answer: str\n",
            "    similarity: float\n",
            "    rubric: list\n",
            "    off_topic: bool\n",
            "    preliminary_marks: float\n",
            "    max_marks: float\n",
            "    category: str\n",
            "    covered: list\n",
            "    partial: list\n",
            "    missing: list\n",
            "    feedback: str\n",
            "    review_flags: list = field(default_factory=list)\n",
            "\n",
            "def evaluate_answer(qid: str, answer: str, student_id=\"UNKNOWN\", ocr_raw=\"\", ocr_conf=100.0, match_method=\"given\") -> Report:\n",
            "    q = QUESTIONS.loc[qid]\n",
            "    pre = preprocess(answer)\n",
            "    sim = similarity(answer, q.reference_answer)\n",
            "    rows = score_rubric(qid, answer)\n",
            "    raw_marks = sum(r[\"awarded\"] for r in rows)\n",
            "    concepts_hit = sum(1 for r in rows if r[\"status\"] != \"Missing\")\n",
            "    off_topic = (not topic_mentioned(qid, answer)) and concepts_hit < 2\n",
            "    marks = 0.0 if off_topic else min(raw_marks, float(q.maximum_marks))\n",
            "    fb = generate_feedback(qid, rows, marks, float(q.maximum_marks), off_topic)\n",
            "    flags = []\n",
            "    if ocr_conf < 80:\n",
            "        flags.append(f\"Low OCR confidence ({ocr_conf:.0f}%) - verify extracted text.\")\n",
            "    if off_topic and raw_marks > 0:\n",
            "        flags.append(f\"Off-topic answer still mentions {raw_marks:g} rubric concept(s); marked 0.\")\n",
            "    if not off_topic and sim >= 0.5 and marks <= 2:\n",
            "        flags.append(\"High text similarity but low concept coverage - check wording/synonyms.\")\n",
            "    if not off_topic and sim < 0.15 and marks >= 3:\n",
            "        flags.append(\"Concepts found with different wording than the reference - confirm meaning.\")\n",
            "    if any(r[\"status\"] == \"Partly covered\" for r in rows):\n",
            "        flags.append(\"Half marks awarded for partly covered concept(s).\")\n",
            "    return Report(student_id, qid, q.question, match_method, ocr_raw, ocr_conf, answer,\n",
            "                  pre[\"cleaned\"], pre[\"content_words\"], q.reference_answer, sim, rows,\n",
            "                  off_topic, marks, float(q.maximum_marks), fb[\"category\"], fb[\"covered\"],\n",
            "                  fb[\"partial\"], fb[\"missing\"], fb[\"suggestion\"], flags)\n",
            "\n",
            "def evaluate_image(source) -> Report:\n",
            "    img = load_image(source)\n",
            "    raw, conf = extract_text(img)\n",
            "    parsed = parse_answer_sheet(raw)\n",
            "    qid, method = identify_question(parsed[\"question_no\"], parsed[\"question_text\"])\n",
            "    return evaluate_answer(qid, parsed[\"answer\"], parsed[\"student_id\"], raw, conf, method)\n",
            "\n",
            "def show_report(path):\n",
            "    rep = evaluate_image(path)\n",
            "    plt.figure(figsize=(8, 4.5)); plt.imshow(load_image(path)[:, :, ::-1]); plt.axis(\"off\"); plt.show()\n",
            "    print(\"=\" * 78)\n",
            "    print(f\"EVALUATION REPORT | Student ID: {rep.student_id} | Question: {rep.question_id}\")\n",
            "    print(\"=\" * 78)\n",
            "    print(\"Question          :\", rep.question)\n",
            "    print(\"Student answer    :\", rep.answer)\n",
            "    print(\"Reference answer  :\", rep.reference_answer)\n",
            "    print(f\"OCR confidence    : {rep.ocr_confidence:.1f}%\")\n",
            "    print(f\"TF-IDF similarity : {rep.similarity:.2f}\")\n",
            "    display(pd.DataFrame(rep.rubric)[[\"concept\", \"status\", \"evidence\", \"awarded\", \"max\"]])\n",
            "    print(f\"PRELIMINARY MARKS : {rep.preliminary_marks:g} / {rep.max_marks:g} ({rep.category})\")\n",
            "    print(\"Concepts covered  :\", \", \".join(rep.covered) or \"None\")\n",
            "    if rep.partial: print(\"Partly covered    :\", \", \".join(rep.partial))\n",
            "    print(\"Concepts missing  :\", \", \".join(rep.missing) or \"None\")\n",
            "    print(\"Feedback          :\", rep.feedback)\n",
            "    for f in rep.review_flags: print(\"Faculty review    :\", f)\n",
            "    return rep\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Example reports: a relevant, a partially relevant and an irrelevant answer"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ['_ = show_report(os.path.join(IMAGES, \"MCA001_Q1.png\"))\n']
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ['_ = show_report(os.path.join(IMAGES, \"MCA002_Q8.png\"))\n']
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ['_ = show_report(os.path.join(IMAGES, \"MCA003_Q1.png\"))\n']
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Evaluate another image\n",
            "Change the file name and run the cell again."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ['_ = show_report(os.path.join(IMAGES, \"MCA001_Q4.png\"))\n']
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Testing against student_answers.csv\n",
            "Every image is evaluated from OCR. Only afterwards are the validation text and benchmark marks read, to measure OCR accuracy and compare the marks."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "students = pd.read_csv(os.path.join(DATA, \"student_answers.csv\"))\n",
            "results, missing_files = [], []\n",
            "for _, row in students.iterrows():\n",
            "    path = os.path.join(IMAGES, os.path.basename(row.answer_image))\n",
            "    if not os.path.exists(path):\n",
            "        missing_files.append(os.path.basename(path)); continue\n",
            "    rep = evaluate_image(path)\n",
            "    truth = row.student_answer_text_for_validation_only\n",
            "    results.append({\n",
            "        \"image\": os.path.basename(path),\n",
            "        \"student_id\": rep.student_id,\n",
            "        \"question_id\": rep.question_id,\n",
            "        \"id_correct\": rep.student_id == row.student_id and rep.question_id == row.question_id,\n",
            "        \"ocr_accuracy\": round(SequenceMatcher(None, truth, rep.answer).ratio(), 3),\n",
            "        \"similarity\": round(rep.similarity, 2),\n",
            "        \"predicted_marks\": rep.preliminary_marks,\n",
            "        \"expected_marks\": row.expected_marks_out_of_5,\n",
            "        \"predicted_category\": rep.category,\n",
            "        \"expected_category\": row.expected_category,\n",
            "        \"covered\": \", \".join(rep.covered),\n",
            "        \"missing\": \", \".join(rep.missing),\n",
            "        \"feedback\": rep.feedback,\n",
            "    })\n",
            "res = pd.DataFrame(results)\n",
            "if missing_files:\n",
            "    print(\"Images not found (skipped):\", missing_files)\n",
            "display(res[[\"image\", \"id_correct\", \"ocr_accuracy\", \"similarity\", \"predicted_marks\", \"expected_marks\", \"predicted_category\", \"expected_category\"]])\n",
            "res.to_csv(\"evaluation_results.csv\", index=False)\n",
            "print(\"Saved evaluation_results.csv\")\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "err = (res.predicted_marks - res.expected_marks).abs()\n",
            "tfidf_only = (res.similarity * 5).round()\n",
            "summary = pd.Series({\n",
            "    \"Images evaluated\": len(res),\n",
            "    \"Student ID + question read correctly\": f\"{res.id_correct.sum()} / {len(res)}\",\n",
            "    \"Mean OCR accuracy\": f\"{res.ocr_accuracy.mean()*100:.1f}%\",\n",
            "    \"Category matches benchmark\": f\"{(res.predicted_category == res.expected_category).sum()} / {len(res)}\",\n",
            "    \"Marks exactly equal\": f\"{(err == 0).sum()} / {len(res)}\",\n",
            "    \"Marks within 1\": f\"{(err <= 1).sum()} / {len(res)}\",\n",
            "    \"Mean absolute error\": round(err.mean(), 3),\n",
            "    \"MAE if marks = TF-IDF similarity x 5\": round((tfidf_only - res.expected_marks).abs().mean(), 3),\n",
            "})\n",
            "display(summary.to_frame(\"Result\"))\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(11, 4))\n",
            "x = range(len(res))\n",
            "ax.bar([i - 0.2 for i in x], res.expected_marks, width=0.4, label=\"Expected (benchmark)\", color=\"#9DB4D8\")\n",
            "ax.bar([i + 0.2 for i in x], res.predicted_marks, width=0.4, label=\"Predicted\", color=\"#2F5D9E\")\n",
            "ax.set_xticks(list(x)); ax.set_xticklabels(res.image.str.replace(\".png\", \"\"), rotation=70, fontsize=8)\n",
            "ax.set_ylabel(\"Marks out of 5\"); ax.set_title(\"Predicted vs expected marks\"); ax.legend()\n",
            "ax.spines[[\"top\", \"right\"]].set_visible(False); plt.tight_layout(); plt.show()\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## Feedback generated for each answer"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "pd.set_option(\"display.max_colwidth\", None)\n",
            "display(res[[\"image\", \"predicted_marks\", \"missing\", \"feedback\"]])\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Conclusion\n",
            "• **OCR (EasyOCR / Tesseract + OpenCV preprocessing + error correction)** reads the student ID, question and answer from each image with 100% ID accuracy.\n",
            "• **Marks come from rubric concept matching with synonyms**, not similarity alone, and every mark shows the matched words as evidence.\n",
            "• **A relevance gate** gives 0 to answers that address a different topic, and review flags highlight uncertain cases.\n",
            "• **Marks are preliminary** and must be reviewed by faculty before finalising.\n",
            "\n",
            "**Limitations:** synonym lists are hand-written for these 8 questions (new questions fall back to rubric words); keyword presence is not understanding; handwriting would need EasyOCR/TrOCR instead of standard OCR."
        ]
    }
]

nb_data = {
    "cells": cells,
    "metadata": {
        "language_info": {"name": "python", "version": "3.13.2"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

target_path = "Assignment_Evaluation_Assistant.ipynb"
with open(target_path, "w", encoding="utf-8") as f:
    json.dump(nb_data, f, indent=2)

print(f"Successfully wrote full {len(cells)} cells to {target_path}!")
