<div align="center">
  <h1>🚀 Custom GPT Style Language Model</h1>
  <p><i>A from-scratch, resource-efficient PyTorch implementation of a GPT style language model</i></p>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Badge"/>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python Badge"/>
</div>

---

## 📖 Project Overview
This project is a custom implementation of a Generative Pre-Trained Transformer (GPT style) language model, built entirely from scratch using PyTorch. Designed with resource efficiency in mind, the model features a highly optimized training pipeline capable of running on consumer hardware (such as an 8GB GPU). 

It includes a custom data loader specifically tailored for the FineWeb-Edu dataset, utilizing `tiktoken` for efficient tokenization. To maximize batch sizes without running out of VRAM, the training loop implements gradient accumulation and leverages mixed-precision training for faster, memory-efficient performance.

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| 🧠 **Custom GPT Architecture** | A complete, from-scratch PyTorch implementation of the transformer architecture, including multi-head self-attention and feed-forward networks. |
| 📚 **FineWeb-Edu Data Loader** | A specialized data loading pipeline designed to efficiently stream and process the FineWeb-Edu dataset. |
| 🔠 **Advanced Tokenization** | Utilizes OpenAI's `tiktoken` library for fast and effective BPE (Byte-Pair Encoding) tokenization. |
| ⚡ **Memory Optimizations** | • **Gradient Accumulation**: Simulates large batch sizes for convergence stability on an 8GB GPU.<br>• **Mixed-Precision Training**: Uses PyTorch AMP to speed up training and reduce memory consumption. |
| 🗂️ **Data Sharding** | Implements data sharding techniques to handle large datasets seamlessly without loading everything into RAM. |
| ⚙️ **Custom Training Loop** | A highly configurable, explicit training loop offering full control over optimization, learning rate, and evaluation. |

---

## 🛠️ Prerequisites

Ensure you have the following Python libraries installed before running the project:

- `torch` (PyTorch)
- `tiktoken`
- `datasets` (Hugging Face)
- `numpy`

**Installation:**
```bash
pip install torch tiktoken datasets numpy
```

---

## 🚀 Usage / How to Run

### 1️⃣ Data Preparation
Before starting the training process, you need to prepare and tokenize the FineWeb-Edu dataset. Ensure you are in the project directory and run the data preparation cells in your notebook (or data preparation script) to download, shard, and tokenize the dataset into a format suitable for the custom data loader.

### 2️⃣ Start Training
To initiate the training loop, execute the main Python script or run the cells within the provided Jupyter Notebook (`main.ipynb`). 

**If using the Jupyter Notebook:**
1. Open `main.ipynb` in your Jupyter environment.
2. Run the cells sequentially to initialize the model architecture, setup the data loader, and configure the optimizer (e.g., AdamW).
3. Execute the training loop cell. The training will automatically utilize mixed-precision and gradient accumulation to fit within the GPU memory constraints.

> **💡 Note:** The model weights and checkpoints will be saved periodically (e.g., to the `models/` directory) as training progresses.
