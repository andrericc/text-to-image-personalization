# Personalizing Text-to-Image Diffusion Models

**Teaching Stable Diffusion a specific subject from just 3–5 photos.** This project compares three personalization methods, full **DreamBooth** fine-tuning, **LoRA** and **Custom Diffusion**, on the same subjects and prompts. It measures the trade-off between image quality, prompt fidelity and computational cost.

<p align="center">
  <img src="docs/images/results_grid.jpg" alt="Generated images for the three methods" width="760"/>
</p>

> Course project · *Neural Networks*, MSc in Artificial Intelligence and Robotics, Sapienza University of Rome (A.Y. 2025/26) · [Slides](docs/presentation.pdf)

---

## Highlights

- **Three methods, one protocol.** All methods start from Stable Diffusion v1.5 and use the same subjects, prompts and number of training steps, so the comparison is direct.
- **Quantitative evaluation** with three standard metrics: CLIP-T (does the image follow the prompt?), CLIP-I and DINO (does the subject look like the real one?).
- **Efficiency matters.** LoRA uses about a third of the GPU memory of full fine-tuning and trains in a third of the time, while preserving the subject's identity better.
- **Multi-concept extension.** Custom Diffusion trained jointly on two subjects, to put both in the same image.
- **Real engineering constraints.** Training fit in free GPU tiers (Kaggle / Colab) with gradient checkpointing, fp16 mixed precision and 8-bit Adam. Custom Diffusion was ported to a single NVIDIA H200: PyTorch/CUDA stack upgrade for the `sm_90` architecture and a patch to the training pipeline, which assumed multiple GPUs.

## The task

Large text-to-image models can draw "a dog", but not *your* dog. Personalization binds a rare token (`sks`) to a specific subject using only a few reference photos. The model must then:

- **reproduce the subject faithfully** (identity fidelity);
- **place it in new contexts** that never appear in the training photos (editability), e.g. *"a sks teapot on a bench"*.

Three subjects were used: a puppy, a monster toy and a teapot.

<p align="center">
  <img src="docs/images/subjects.jpg" alt="The three training subjects" width="520"/>
</p>

## Methods

| Method | What is trained | Trainable parameters |
|---|---|:---:|
| **DreamBooth** (full fine-tuning) | The entire U-Net and the text encoder | ~860M |
| **Custom Diffusion** | Only the key and value projections of the cross-attention layers, where the text conditions the image | ~23M |
| **LoRA** (rank 32) | Two small low-rank matrices added to the frozen attention weights | ~3.5M |

All methods use **prior preservation**: during training the model also sees 200 generated images of the generic class (e.g. *"a photo of a monster toy"*), so it doesn't forget what a generic dog or teapot looks like.

| | Steps | Learning rate |
|---|:---:|:---:|
| DreamBooth | 800 | 1e-6 |
| LoRA | 800 | 1e-4 |
| Custom Diffusion | 800 | 2e-5 |

## Results

### Quality

Averaged over the three subjects (higher is better):

| Method | CLIP-T (prompt fidelity) | CLIP-I (identity) | DINO (structure) |
|---|:---:|:---:|:---:|
| DreamBooth | **0.285** | 0.746 | 0.599 |
| LoRA | 0.245 | **0.813** | **0.673** |
| Custom Diffusion | 0.235 | 0.810 | 0.582 |

<details>
<summary>Results per subject</summary>

| Subject | Method | CLIP-T | CLIP-I | DINO |
|---|---|:---:|:---:|:---:|
| Puppy | DreamBooth | **0.294** | 0.772 | 0.737 |
| | LoRA | 0.243 | **0.847** | 0.799 |
| | Custom Diffusion | 0.230 | 0.841 | **0.830** |
| Monster toy | DreamBooth | **0.244** | 0.656 | 0.491 |
| | LoRA | 0.226 | 0.712 | **0.581** |
| | Custom Diffusion | 0.226 | **0.733** | 0.497 |
| Teapot | DreamBooth | **0.317** | 0.811 | 0.569 |
| | LoRA | 0.265 | **0.882** | **0.637** |
| | Custom Diffusion | 0.248 | 0.855 | 0.419 |

</details>

### Cost

| Method | Trainable parameters | GPU memory | Training time |
|---|:---:|:---:|:---:|
| DreamBooth | ~860M | 11.39 GB | ~33 min |
| Custom Diffusion | ~23M | 7.64 GB | ~18 min |
| LoRA | ~3.5M | **4.36 GB** | **~11 min** |

### More examples

<p align="center">
  <img src="docs/images/results_grid_more.jpg" alt="More generated images" width="760"/>
</p>

### Takeaways

- **LoRA preserves identity best** (highest CLIP-I and DINO) while being the cheapest to train.
- **DreamBooth follows the prompt best** (highest CLIP-T): it is the better choice when the scene description matters more than a pixel-perfect subject.
- **Custom Diffusion is a middle ground**: close to LoRA on CLIP-I, but weaker on fine structure (DINO), especially for the teapot.
- Results vary by subject. The monster toy, with its irregular shape and texture, has the lowest identity score (CLIP-I) for every method.

## Multi-concept Custom Diffusion

Custom Diffusion was also trained jointly on two concepts, a puppy (`<new1>`) and a sofa (`<new2>`), to generate them together in one image. Each concept alone is reproduced well, and the two can be combined in the same scene. The composition is not always reliable: when two concepts are visually similar or the scene is complex, features of one subject can leak into the other.

<p align="center">
  <img src="docs/images/multi_concept.jpg" alt="Multi-concept generation with Custom Diffusion" width="760"/>
</p>

## Repository structure

```
notebooks/
└── personalizing_text_to_image.ipynb   training, generation and evaluation (Kaggle)
docs/
├── presentation.pdf                     project slides
└── images/                              figures used in this README
```

## Getting started

The notebook was developed on Kaggle with a single GPU and uses the official 🤗 [Diffusers](https://github.com/huggingface/diffusers) training scripts (`train_dreambooth.py`, `train_dreambooth_lora.py`) launched with `accelerate`. Open it on Kaggle or Colab with a GPU runtime and run the cells in order. The Custom Diffusion experiments were run separately on an NVIDIA H200 server with the authors' original code.

**Main dependencies:** PyTorch, Diffusers, Transformers, Accelerate, bitsandbytes, and CLIP / DINO models for the evaluation.

## Limitations

- **Small evaluation.** Three subjects and a handful of prompts per subject: the differences between methods are indicative, not statistically established.
- **Different hardware for Custom Diffusion.** It was run on an H200 instead of the Kaggle/Colab GPUs, so its training time is not directly comparable with the other two methods.
- **Generated regularization images.** The original Custom Diffusion recipe retrieves real class images from LAION through an API that has been discontinued. We used class images generated with Stable Diffusion instead.

## References

- N. Ruiz et al., *DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation*, CVPR 2023.
- E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- N. Kumari et al., *Multi-Concept Customization of Text-to-Image Diffusion*, CVPR 2023.

## Authors

Federica Musumeci, **Andrea Ricci** and Alessandro Crespi.
