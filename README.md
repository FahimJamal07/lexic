# LCIA — Lexical Code Integrity Analyzer

![LCIA Demo](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)

**LCIA** is a production-grade, Streamlit-based Code Plagiarism and Integrity Analyzer. It allows users to upload an entire codebase and analyzes all files against each other (pairwise) to detect suspicious code similarities, potential plagiarism, and duplicated logic. 

There is no external corpus — the uploaded files *are* the corpus. The system produces a full interactive dashboard with heatmaps, charts, and a downloadable multi-page PDF report.

---

## 🎯 Features

*   **Pairwise Similarity Detection**: Compares every uploaded file against every other file.
*   **Language Agnostic (Mostly)**: Handles `.py`, `.java`, `.js`, `.ts`, `.cpp`, `.c`, `.cs` out of the box.
*   **Smart Preprocessing**: Strips comments, normalizes whitespace, and tokenizes code identifiers while preserving the structural integrity of the logic.
*   **TF-IDF + Cosine Similarity**: Uses advanced NLP techniques adapted for code text to mathematically quantify similarity, ignoring superficial differences like variable renaming.
*   **Interactive Dashboard**: Fully responsive dark-themed UI built with Streamlit and Plotly.
*   **Automated Risk Assessment**: Categorizes similarities into Low, Medium, High, and Critical risk levels.
*   **PDF Report Generation**: Exports a comprehensive, 6-page professional PDF report with Seaborn-generated heatmaps and actionable recommendations.

---

## 🧠 How it Works

1.  **Code Parsing**: Uploaded files are read and stripped of comments (single-line and multi-line) to ensure only actual logic is analyzed.
2.  **TF-IDF Vectorization**: 
    *   **Term Frequency (TF)** measures how often a specific identifier or keyword appears in a file.
    *   **Inverse Document Frequency (IDF)** mathematically down-weights common keywords (like `for`, `if`, `return`) and up-weights unique variable names or custom function names. 
    *   *Result*: A mathematical vector representing the unique "fingerprint" of each code file.
3.  **Cosine Similarity**: The system calculates the angle between the TF-IDF vectors of every file pair. A smaller angle (cosine closer to 1) means the files share highly specific, rare identifiers — a strong indicator of copied or duplicated code.
4.  **Risk Classification**: The raw similarity percentages are grouped into actionable risk tiers (e.g., >70% is Critical).

### Risk Levels

| Risk Level | Similarity | Description |
| :--- | :--- | :--- |
| 🟢 **Low** | 0% - 20% | Standard minimal overlap. Normal for shared frameworks. |
| 🟡 **Medium** | 21% - 40% | Moderate shared boilerplate. |
| 🟠 **High** | 41% - 70% | Significant overlap, requires manual review. |
| 🔴 **Critical**| 71% - 100% | Near identical code. High plagiarism risk. |

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Frontend / App Framework** | Streamlit |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning (NLP)** | Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`) |
| **Interactive Charts** | Plotly (`graph_objects`) |
| **Static Charts (for PDF)** | Seaborn, Matplotlib |
| **PDF Generation** | `fpdf2` |

---

## 🚀 Installation & Usage

1. **Clone the repository** (or download the source code).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the application**:
   ```bash
   streamlit run app.py
   ```
4. **Use the App**: Open the provided `localhost` URL in your browser, drag and drop your source code files into the sidebar, and click **Run Analysis**.

---

## 📸 Screenshots

*(Add screenshots of the Heatmap, File Risk Analysis, and the PDF report here)*

---
*Built as a demonstration of applied NLP, interactive data visualization, and full-stack Python development.*
