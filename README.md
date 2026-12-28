# hf-model-anatomy 🧬

**hf-model-anatomy** is a powerful, interactive visualization tool for inspecting Hugging Face model architectures, estimating memory usage, and planning GPU deployment—**all without downloading the model weights.**

It is designed for ML Engineers, Researchers, and System Architects who need to:

* **Visualize** complex Transformer architectures (Llama, Mistral, Qwen, etc.).
* **Estimate** KV Cache memory requirements across different batch sizes and sequence lengths.
* **Plan** multi-GPU deployments with realistic VRAM budgeting.
* **Export** professional, interactive HTML/PDF reports for documentation.

---

## 🚀 Key Features

* **Weightless Inspection**: Analyzes`config.json` and`model.safetensors.index.json` to reconstruct the model anatomy without downloading massive checkpoint files.
* **Interactive Architecture Diagrams**: view the exact flow of embeddings, attention blocks, and MLPs.
* **KV Cache Calculator**: precise memory estimation with support for**MQA** (Multi-Query Attention) and**GQA** (Grouped-Query Attention).
* **GPU Topology Planner**: Visualize how layers and parameters fit onto different GPU clusters (e.g., 8x H100, 4x A10G).
* **Attention Intuition**: Interactive diagrams showing Head Sharing and Tensor shapes.
* **Interactive Reports**: Export full analysis reports as standalone HTML files (printable to PDF).

---

## 📊 Visualizations

The tool includes several specialized visualization panels:

1. **Architecture Flow**: A vertical block diagram showing the data path from Input to Logits.
2. **KV Memory Sweep**: Line charts plotting memory growth vs. Context Length.
3. **Head Sharing Map (Sankey)**: Visualizes how Query heads map to Key/Value heads (crucial for GQA/MQA models).
4. **Layer Memory Stack**: A breakdown of parameter distribution between Attention and MLP layers.
5. **Cluster Topology**: A visual grid layout of your target GPU setup.

---

## 🛠️ Installation

### Option A: Docker (Recommended)

The easiest way to run the application is via Docker.

1. **Build the image:**

   ```bash
   docker build -t hf-model-anatomy .
   ```
2. **Run the container:**

   ```bash
   docker run -p 8501:8501 hf-model-anatomy
   ```
3. Open your browser to `http://localhost:8501`.

### Option B: Local Setup (Python 3.12+)

We recommend using `uv` for fast dependency management, but standard `pip` works too.

**Prerequisites:** Python 3.12+

1. **Clone the repository:**

   ```bash
   git clone [https://github.com/your-username/hf-model-anatomy.git](https://github.com/your-username/hf-model-anatomy.git)
   cd hf-model-anatomy
   ```
2. **Create a virtual environment:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```
3. **Install dependencies:**

   ```bash
   # Using pip
   pip install -r requirements.txt

   # OR using uv (faster)
   pip install uv
   uv pip install -r requirements.txt
   ```
4. **Run the application:**

   ```bash
   ## If UV is installed 
   uv run streamlit run app/streamlit_app.py
   ```

   or

   ```sh
   ## If Installed with Pip 
   streamlit run app/streamlit_app.py

   ```

   Running with Docker :

   ```sh
   docker run -p 8501:8501 hf-model-anatomy
   ```

---

## 📖 Usage Guide

### 1. Loading a Model

Enter a Hugging Face repo ID (e.g., `meta-llama/Llama-3.1-8B-Instruct`) in the sidebar.

* **Token Access**: If accessing a gated model (like Llama 3), enter your HF Token in the sidebar or set it as an environment variable`HF_TOKEN`.

### 2. KV Cache Analysis

Go to the **KV Cache** tab to tweak:

* **Batch Size**: Number of concurrent requests.
* **Sequence Length**: Context window size (e.g., 128k).
* **Dtype**: Precision (BF16, FP16, FP32, INT8).
* **Interactive Plots**: Toggle "Compare Pure TF" to see how GQA saves memory compared to standard attention.

### 3. Exporting Reports

Click the **"📤 Export Report"** button in the sidebar.

* A dialog will appear showing previews of the generated graphs.
* Click**"Download Interactive Report"** to get a standalone`.html` file.
* **To save as PDF:** Open the HTML file in your browser and press`Ctrl+P` -> "Save as PDF".

---

## 📂 Project Structure

```text
.
├── anatomy/               # Core logic for calculating model stats (The "Brain")
│   ├── analyze/           # KV cache math & GPU budgeting
│   └── hf/                # Hugging Face API interaction
├── app/                   # Streamlit UI Components (The "Face")
│   ├── ui/                # Chart renderers & Panels
│   │   ├── charts.py
│   │   ├── export.py      # HTML Report generation
│   │   └── ...
│   ├── auth.py            # Simple authentication system
│   └── streamlit_app.py   # Main UI entry point
├── Dockerfile             # Production-ready Docker build
├── main.py                # Application launcher wrapper
├── requirements.txt       # Python dependencies
└── pyproject.toml         # Project configuration
```

### Graphs and Visualization

### Summary Page

---



![](assets/20260118_104108_image.png)


![](assets/20260118_104130_image.png)

### KV Cache Panel

---



![](assets/20260118_104157_image.png)


![](assets/20260118_104220_image.png)


![](assets/20260118_104256_image.png)


![](assets/20260118_104314_image.png)



## GPU Panel


![](assets/20260118_104336_image.png)


![](assets/20260118_104459_image.png)


### Shard Panel 

---



![](assets/20260118_104533_image.png)


![](assets/20260118_104611_image.png)


### Authentication and Security

First Run: On the very first launch, the app will ask you to create a local Admin account. This is stored in a local SQLite database (.hfma/hfma.db).

Resetting Password: If you lose your admin password, run the reset script:

```sh
python reset_admin_password.py
```

#### Set Cookies

```sh
mkdir .streamlit
touch .streamlit/secrets.toml 
```

Secret Format

```bash
cookie_secret = "REPLACE_WITH_A_UNIQUE_RANDOM_SECRET"
```

#### Roadmap and ToDo :

#### Contributing

Contributions are welcome! Please fork the repository and submit a Pull Request.

* Fork the repo.
* Create a feature branch (git checkout -b feature/amazing-feature).
* Commit your changes.
* Push to the branch.
* Open a Pull Request.

Generate your cookie secret locally with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Store it only in the ignored `.streamlit/secrets.toml` or your deployment secret store. See [.security/README.md](.security/README.md) to install the commit guard.
