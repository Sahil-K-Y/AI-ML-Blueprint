# Day 108 — Self-Supervised Learning Concepts

## Learning objectives

By the end of this session, you should be able to:

- Explain self-supervised learning (SSL) and how it learns representations without manually supplied labels.
- Distinguish pretext tasks from downstream tasks.
- Explain the intuition behind contrastive learning.
- Describe why SSL can reduce dependence on labelled data and produce transferable representations.

---

## 1. What is self-supervised learning?

Self-supervised learning is a learning approach in which a model learns useful representations from data without requiring a human-provided label for every training example.

Instead of asking a person to label every sample, the training signal is created from the data itself. The model solves a task designed to teach it meaningful structure in the input.

**Example:** An image can be transformed into a learning problem by hiding a region and asking the model to predict the missing content. The original image supplies the information needed to construct the training target.

### Learning paradigms

| Paradigm | Training signal | Example |
|---|---|---|
| Supervised learning | Human-provided labels | Image and its class label |
| Unsupervised learning | Structure or patterns in data | Clustering similar samples |
| Self-supervised learning | Targets constructed from the data itself | Predicting a masked part of an image |

SSL is often discussed as a way to pretrain a model before using it for a more specific task.

---

## 2. Pretext tasks

A **pretext task** is an artificially designed training task. It is not necessarily the final task we want the model to perform. Its purpose is to encourage the model to learn useful features or representations.

Examples include:

- **Image rotation prediction:** rotate an image and train the model to identify the rotation.
- **Masked image modeling:** hide parts of an image and train the model to reconstruct or predict the missing information.
- **Masked language modeling:** hide a word or token and train the model to predict it from its context.
- **Image colorization:** use a grayscale image as input and predict its color information.

### Masked language modeling example

Input:

`Machine Learning is [MASK] powerful.`

The model learns to predict the missing token using the surrounding context.

The important idea is that the training target is derived from the original data rather than manually assigned as a class label.

---

## 3. Downstream tasks

A **downstream task** is the target task for which we want to use the representation learned during pretraining.

For example:

1. Pretrain a model using a large collection of unlabelled images.
2. Reuse the learned representation.
3. Adapt the model to a labelled image-classification dataset.

The pretraining stage teaches general features; the downstream stage adapts those features to a particular objective.

### Feature extraction vs fine-tuning

| Approach | What happens? | When useful? |
|---|---|---|
| Feature extraction | Freeze the pretrained backbone and train a new task-specific head | When the learned features are already useful or labelled data is limited |
| Fine-tuning | Continue training some or all pretrained layers on the downstream dataset | When the representation needs adapting to the target domain |

---

## 4. Contrastive learning

Contrastive learning is a representation-learning approach. Its central intuition is:

- Bring representations of related examples closer together.
- Push representations of unrelated examples farther apart.

A common image-based setup creates two different augmented views of the same original image.

### Positive and negative pairs

- **Positive pair:** two views derived from the same original sample.
- **Negative pair:** views derived from different samples.

Example:

- Original image A → augmented view A1 and augmented view A2: positive pair.
- Image A and a different image B: negative pair in a typical contrastive setup.

The encoder maps each input view to an embedding, which is a numerical vector representing the input.

For example:

[
z_1 = [0.2, 0.8, 0.4]
]

[
z_2 = [0.3, 0.75, 0.45]
]

If these vectors represent two related views, contrastive training encourages them to have high similarity.

### Cosine similarity

One common similarity measure is cosine similarity:

[
\operatorname{sim}(z_1,z_2)=
\frac{z_1 \cdot z_2}{\|z_1\|\,\|z_2\|}
]

It measures the angle-based similarity between two non-zero vectors. Its value ranges from -1 to 1:

- Near 1: vectors point in similar directions.
- Near 0: vectors are approximately orthogonal.
- Near -1: vectors point in opposite directions.

### InfoNCE intuition

InfoNCE is a contrastive objective used to make an anchor representation more similar to its positive representation than to competing representations.

A common form is:

[
\mathcal{L}_i =
-\log
\frac{
\exp(\operatorname{sim}(z_i,z_i^+)/\tau)
}{
\sum_{k=1}^{N}
\exp(\operatorname{sim}(z_i,z_k)/\tau)
}
]

Where:

- (z_i): anchor embedding.
- (z_i^+): positive embedding for that anchor.
- (z_k): candidate embeddings in the comparison set.
- (\operatorname{sim}): similarity function, often cosine similarity.
- (\tau): temperature parameter that controls the sharpness of the similarity distribution.
- (N): number of candidate embeddings in the denominator.

**Intuition:** the objective rewards the model when the positive pair receives a stronger similarity score relative to the competing candidates.

---

## 5. Important SSL methods

| Method | Main idea |
|---|---|
| SimCLR | Creates multiple augmented views, uses a shared encoder and a projection head, and applies a contrastive objective. |
| MoCo | Uses a momentum encoder and a queue of representations to provide comparison examples. |
| CLIP | Learns aligned image and text representations from paired image-text data. |

These methods share the broad goal of learning useful representations, but their training setups are different.

---

## 6. Benefits of self-supervised learning

1. **Label efficiency:** useful representations can be learned without manually labelling every pretraining example.
2. **Transferability:** representations learned during pretraining can help with downstream tasks.
3. **Large-scale pretraining:** large collections of unlabelled data can be used.
4. **Broad applications:** SSL techniques are used in computer vision, natural language processing, speech, medical imaging, and video.

## 7. Limitations and practical considerations

- **Compute cost:** pretraining can require substantial computational resources.
- **Data quality:** poor or unrepresentative data can lead to weak representations.
- **Augmentation choices:** in contrastive learning, unsuitable augmentations can remove information important to the task.
- **False negatives:** two different samples may actually be semantically related but be treated as negatives.
- **Downstream fit:** a representation that works well for one task is not guaranteed to be best for every other task.

---

## 8. Quick revision

- **Self-supervised learning:** learns representations using supervision signals constructed from the data.
- **Pretext task:** an artificial task used during pretraining.
- **Downstream task:** the target task that uses the pretrained representation.
- **Positive pair:** two related views, commonly two augmentations of the same sample.
- **Negative pair:** views treated as unrelated in the contrastive objective.
- **Embedding:** a numerical vector representation of an input.
- **Contrastive learning:** increases similarity for positive pairs relative to negative or competing pairs.
- **Transfer learning:** reuses knowledge learned from one stage or task in another task.

## 9. Self-check questions

1. How does self-supervised learning obtain a training signal without manually provided labels?
2. What is the difference between a pretext task and a downstream task?
3. Why are two augmented views of the same image commonly treated as a positive pair?
4. What is an embedding?
5. What is the basic objective of contrastive learning?
6. What role does the temperature parameter play in InfoNCE?
7. How do feature extraction and fine-tuning differ?
8. Name one key idea behind SimCLR, MoCo, and CLIP.

## 10. Day 108 completion checklist

- [ ] Understand self-supervised learning and how it differs from supervised and unsupervised learning.
- [ ] Explain pretext tasks with at least two examples.
- [ ] Explain downstream tasks and transfer learning.
- [ ] Distinguish feature extraction from fine-tuning.
- [ ] Explain positive pairs, negative pairs, and embeddings.
- [ ] Understand cosine similarity and the intuition behind InfoNCE.
- [ ] Compare the high-level ideas of SimCLR, MoCo, and CLIP.
- [ ] Summarize the benefits and limitations of SSL.

**Next roadmap topic:** Day 109 — Autoencoders Fundamentals.
