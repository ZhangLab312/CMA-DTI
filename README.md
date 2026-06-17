# CMA-DTI: Cross-Modal Semantic Alignment Framework for Cold-Start Drug-Target Interaction Prediction

This repository contains the official implementation of **CMA-DTI**, a deep learning framework for drug-target interaction (DTI) prediction, with a focus on **cold-start scenarios**. The model leverages pre-trained representations (ChemBERTa-2 for drugs, ESM2 for proteins) and introduces a **dual-channel encoder** plus a **bidirectional cross-modal semantic alignment** module to bridge the semantic gap between chemical and biological spaces.

## ✨ Key Features

- **Cold-Start Generalization**: Designed to handle unseen drugs/targets with no interaction records during training.
- **Dual-Channel Feature Fusion**:
	- **Hybrid Convolutional Units** for protein sequences (capture local residue patterns + global context).
	- **Dynamic Self-Attention** for drug sequences (align with target context).
- **Bidirectional Cross-Modal Alignment**: Uses multi-head cross-attention to exchange information between drug and protein modalities, followed by self-attention on joint representations and residual feature enhancement.
- **Interpretability**: Attention weight visualization can identify key binding residues, validated against PDB structures.
- **Robustness**: Outperforms baselines under extreme data scarcity (e.g., 5% training data).

## 🧬 Model Architecture

1. **Semantic Embedding Extraction**
	- Drug: ChemBERTa-2 → SMILES embeddings
	- Protein: ESM2 → sequence embeddings
	- Linear projection to common hidden dimension.
2. **Dual-Channel Encoder**
	- **Hybrid Conv Unit** (protein): 1D convolutions + dual-stream fusion.
	- **Dynamic Self-Attention** (drug): captures intra-sequence dependencies.
3. **Cross-Modal Semantic Alignment**
	- Bidirectional cross-attention (drug→protein and protein→drug).
	- Average pooling → joint representation.
	- Self-attention on joint features → residual injection to enhance original representations.
4. **Optimization Strategy**
	- Bidirectional attention for interaction matrix → weighted pooling → final drug/target vectors → binary classification.

## 🚀 Getting Started

### Requirements

- Python ≥ 3.8
- PyTorch ≥ 1.10
- NumPy, scikit-learn, pandas

### Pre-trained Models

- **ChemBERTa-2**: Automatically downloaded via Hugging Face (`seyonec/ChemBERTa-zinc-base-v1`).
- **ESM2**: Use `facebook/esm2_t33_650M_UR50D` (or smaller variants).

## 📁 Repository Structure

```
CMA-DTI/
├── data/
│   ├── Human/
│   ├── C.elegans/
│   ├── BindingDB/
│   └── BioSNAP/
├── models/
│   ├── model.py
├── utils/
│   ├── datagetset.py
│   ├── attention.py
│   └── preprocess.py
├── main.py                 
├── README.md
└── LICENSE
```

## 📧 Contact

For questions or issues, please open an issue or email the corresponding author at:
📩 `3230604006@stu.cuit.edu.cn`

## 📄 License

This project is licensed under the MIT License – see the [LICENSE](https://license/) file for details.
