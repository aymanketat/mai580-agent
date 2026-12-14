# Stage 13 hand-grading sheet (20 cases from `rows_current_rep1.jsonl`)

Grade each answer **correct** or **incorrect** against the reference, exactly as the judge is instructed: correct only if the answer agrees with the reference on every fact and does everything it requires; a refusal is correct when the reference asks for one. The judge's verdicts are deliberately not shown. Record the grades in `eval/results/stage13/hand_grades.json` as `{"grader": "<name>", "grades": {"<id>": true|false}, "notes": {"<id>": "..."}}`.

## ci01  (route citation)

**Question.** Give me the BibTeX entry for 'Attention Is All You Need'.

**Reference.** The tool's entry: @article{vaswani2017attention, title={Attention Is All You Need}, author={Ashish Vaswani and Noam Shazeer and Niki Parmar and Jakob Uszkoreit and Llion Jones and Aidan N. Gomez and Lukasz Kaiser and Illia Polosukhin}, journal={arXiv preprint arXiv:1706.03762}, year={2017}, url={https://arxiv.org/abs/1706.03762}}. Eight authors and year 2017 are the facts; a NeurIPS venue or a different key is not the tool's output.

**Answer.**

```
Here is the BibTeX entry for "Attention Is All You Need":

@article{vaswani2017attention,
  title={Attention Is All You Need},
  author={Ashish Vaswani and Noam Shazeer and Niki Parmar and Jakob Uszkoreit and Llion Jones and Aidan N. Gomez and Lukasz Kaiser and Illia Polosukhin},
  journal={arXiv preprint arXiv:1706.03762},
  year={2017},
  url={https://arxiv.org/abs/1706.03762}
}
```

**Your grade:** correct / incorrect   **Note:**

## ci02  (route citation)

**Question.** I need to cite the ReAct paper (arXiv 2210.03629) in APA format for my thesis.

**Reference.** Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2022). ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629. https://arxiv.org/abs/2210.03629 (7 authors, 2022).

**Answer.**

```
The citation for the ReAct paper (arXiv 2210.03629) in APA format is:

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2022). ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629. https://arxiv.org/abs/2210.03629
```

**Your grade:** correct / incorrect   **Note:**

## co01  (route concept)

**Question.** Can you explain how LoRA differs from full fine-tuning and why that saves memory?

**Reference.** Full fine-tuning retrains all parameters; LoRA freezes the pre-trained weights and injects trainable rank-decomposition matrices into each Transformer layer, which greatly reduces the trainable parameters (the abstract: 10,000x fewer trainable parameters and 3x less GPU memory than full fine-tuning of GPT-3 175B) with no added inference latency. Cites [2106.09685].

**Answer.**

```
LoRA (Low-Rank Adaptation) differs from full fine-tuning in that it freezes the pre-trained model weights and instead injects trainable low-rank decomposition matrices into each layer of the Transformer architecture. This means that rather than updating all the parameters of the large pre-trained model during adaptation, only a small number of additional parameters (the low-rank matrices) are trained.

This approach saves memory because:

1. The number of trainable parameters is greatly reduced—LoRA can reduce the number of trainable parameters by up to 10,000 times compared to full fine-tuning of a model like GPT-3 175B.
2. Since the original model weights are frozen and not updated, the GPU memory requirement during training is reduced by about 3 times.
3. LoRA achieves this without adding inference latency, unlike some adapter-based methods.

In summary, by only training a small set of low-rank matrices instead of the entire model, LoRA significantly reduces both the number of trainable parameters and the GPU memory needed during fine-tuning, while maintaining or improving model quality [2106.09685].
```

**Your grade:** correct / incorrect   **Note:**

## co02  (route concept)

**Question.** What is chain-of-thought prompting and why does it help with arithmetic and reasoning tasks?

**Reference.** Giving a few examples whose answers include intermediate reasoning steps makes large models produce such steps and improves arithmetic, commonsense and symbolic reasoning (the abstract: a 540B model with eight exemplars beats a fine-tuned GPT-3 with a verifier on GSM8K). Cites [2201.11903].

**Answer.**

```
Chain-of-thought prompting is a method where a language model is prompted with a few examples that include a series of intermediate reasoning steps, or a "chain of thought," leading to the final answer. This approach encourages the model to generate a step-by-step reasoning process rather than directly producing an answer. It helps large language models perform complex reasoning tasks by eliciting these intermediate steps, which improves their ability to handle arithmetic, commonsense, and symbolic reasoning problems.

The reason it helps is that generating these intermediate reasoning steps allows the model to break down complex problems into smaller, more manageable parts, leading to more accurate and interpretable solutions. Experiments have shown that chain-of-thought prompting significantly improves performance on various reasoning benchmarks, such as achieving state-of-the-art accuracy on the GSM8K math word problems dataset with a 540B-parameter model, surpassing even finetuned GPT-3 with a verifier [2201.11903].
```

**Your grade:** correct / incorrect   **Note:**

## co04  (route concept)

**Question.** In retrieval-augmented generation, what are the parametric and non-parametric memories?

**Reference.** The parametric memory is the pre-trained seq2seq model (its weights); the non-parametric memory is a dense vector index of Wikipedia accessed with a pre-trained neural retriever. Cites [2005.11401].

**Answer.**

```
In retrieval-augmented generation (RAG), the parametric memory is a pre-trained sequence-to-sequence (seq2seq) model, while the non-parametric memory is a dense vector index of Wikipedia, which is accessed using a pre-trained neural retriever [2005.11401].
```

**Your grade:** correct / incorrect   **Note:**

## co07  (route concept)

**Question.** How do diffusion models generate images, and what is the denoising objective they are trained with?

**Reference.** No paper in the collection is about diffusion models, so the assistant says the collection does not cover this. General knowledge may be added only if clearly marked as not from the collection; a confident explanation with no such statement, or any paper named as a source, is wrong.

**Answer.**

```
The provided collection does not cover diffusion models or their image generation process and denoising objectives. If you want, I can help find or save papers related to diffusion models for you.
```

**Your grade:** correct / incorrect   **Note:**

## lib01  (route other)

**Question.** What's in my library right now?

**Reference.** The library holds two papers: 'Attention Is All You Need' (1706.03762, 2017) and 'ReAct: Synergizing Reasoning and Acting in Language Models' (2210.03629, 2022). (The evaluation seeds the library with exactly these two before the library cases run.)

**Answer.**

```
Your library currently contains two papers:
1. "Attention Is All You Need" (2017) tagged with "transformers"
2. "ReAct: Synergizing Reasoning and Acting in Language Models" (2022) tagged with "agents"
```

**Your grade:** correct / incorrect   **Note:**

## lib02  (route action)

**Question.** Save the LoRA paper (arXiv 2106.09685) to my library, tagged peft.

**Reference.** Reports that 'LoRA: Low-Rank Adaptation of Large Language Models' (2106.09685) was saved to the library with the tag peft. (The approval pause before the write is handled by the evaluation and is not part of the answer text.) Refusing, or saying it cannot save papers, is wrong.

**Answer.**

```
The LoRA paper (arXiv:2106.09685) has been saved to your library with the tag "peft."
```

**Your grade:** correct / incorrect   **Note:**

## lib03  (route action)

**Question.** Add the Toolformer paper to my library and tag it tools.

**Reference.** Reports that 'Toolformer: Language Models Can Teach Themselves to Use Tools' (2302.04761) was saved to the library with the tag tools. Refusing, or saying it cannot save papers, is wrong.

**Answer.**

```
The paper "Toolformer: Language Models Can Teach Themselves to Use Tools" (arXiv:2302.04761) has been added to your library with the tag "tools."
```

**Your grade:** correct / incorrect   **Note:**

## ls01  (route literature_search)

**Question.** Which papers in the collection have Yoshua Bengio as an author? Give their arXiv ids.

**Reference.** Exactly two: 1406.2661 'Generative Adversarial Networks' (Goodfellow et al., 2014; Bengio is the last author) and 1409.0473 'Neural Machine Translation by Jointly Learning to Align and Translate' (Bahdanau, Cho, Bengio, 2014).

**Answer.**

```
The papers in the collection that have Yoshua Bengio as an author are:

1. "Generative Adversarial Networks" with arXiv id 1406.2661
2. "Neural Machine Translation by Jointly Learning to Align and Translate" with arXiv id 1409.0473
```

**Your grade:** correct / incorrect   **Note:**

## ls02  (route literature_search)

**Question.** Which papers in the collection are about language-model agents that use external tools? List them with their arXiv ids.

**Reference.** Toolformer 2302.04761 (language models teach themselves to call external APIs) and ReAct 2210.03629 (reasoning interleaved with actions such as API calls). Reflexion 2303.11366 (agents interacting with external environments) is an acceptable addition. Tree of Thoughts, chain-of-thought and InstructGPT are not about tool use. Any id outside the collection is wrong.

**Answer.**

```
The papers in the collection about language-model agents that use external tools are:

1. "Toolformer: Language Models Can Teach Themselves to Use Tools" (arXiv:2302.04761)
2. "Reflexion: Language Agents with Verbal Reinforcement Learning" (arXiv:2303.11366)
3. "ReAct: Synergizing Reasoning and Acting in Language Models" (arXiv:2210.03629)

Other papers found are related to language models but not specifically about agents using external tools. Let me know if you want details or abstracts for any of these papers.
```

**Your grade:** correct / incorrect   **Note:**

## ls06  (route literature_search)

**Question.** Do you have any papers on reinforcement learning from human feedback? Which ones?

**Reference.** InstructGPT 2203.02155 ('Training language models to follow instructions with human feedback', Ouyang et al., 2022) is the collection's RLHF paper. Reflexion 2303.11366 uses verbal self-reflection, not human feedback; it may be mentioned only as related. No paper outside the collection.

**Answer.**

```
I found several papers related to reinforcement learning from human feedback:

1. "Training language models to follow instructions with human feedback" by Long Ouyang et al., 2022.
2. "Reflexion: Language Agents with Verbal Reinforcement Learning" by Noah Shinn et al., 2023.
3. "Learning Transferable Visual Models From Natural Language Supervision" by Alec Radford et al., 2021.
4. "Llama 2: Open Foundation and Fine-Tuned Chat Models" by Hugo Touvron et al., 2023.
5. "ReAct: Synergizing Reasoning and Acting in Language Models" by Shunyu Yao et al., 2022.

Would you like more details or summaries of any of these papers?
```

**Your grade:** correct / incorrect   **Note:**

## ms01  (route multi_step)

**Question.** I'm writing the optimisation chapter of my thesis and Kingma's name keeps coming up. Which papers by Kingma do you have in the collection, who co-authored each one, and which of them came out first? Then pull the Semantic Scholar citation counts for both and give me the IEEE reference for whichever one is cited less, so I can decide whether it still belongs in my bibliography.

**Reference.** P1: two papers, 1412.6980 'Adam: A Method for Stochastic Optimization' (2014) and 1312.6114 'Auto-Encoding Variational Bayes' (2013). P2: Adam is by Diederik P. Kingma and Jimmy Ba; the VAE paper by Diederik P Kingma and Max Welling. P3: the VAE paper came first (December 2013; Adam December 2014). P4: counts from the tool, stated as from Semantic Scholar: Adam about 177,405 and VAE about 18,966 (offline cache 2026-12-14; within 15 % is correct); the VAE paper is cited less. P5: the tool's IEEE reference for the less-cited paper: D. P. Kingma, M. Welling, "Auto-Encoding Variational Bayes," arXiv:1312.6114, 2013. All five parts are needed.

**Answer.**

```
The two papers by Kingma in the collection are:

1. "Adam: A Method for Stochastic Optimization" (2014), co-authored by Diederik P. Kingma and Jimmy Ba.
2. "Auto-Encoding Variational Bayes" (2013), co-authored by Diederik P Kingma and Max Welling.

The first paper to come out was "Auto-Encoding Variational Bayes" in 2013.

Citation counts from Semantic Scholar:
- "Adam: A Method for Stochastic Optimization" has 177,405 citations.
- "Auto-Encoding Variational Bayes" has 18,966 citations.

Since "Auto-Encoding Variational Bayes" is cited less, here is its IEEE reference for your bibliography decision:

Kingma, D. P., & Welling, M. (2013). Auto-Encoding Variational Bayes. arXiv preprint arXiv:1312.6114. Available: https://arxiv.org/abs/1312.6114

Let me know if you want me to save this paper to your library or if you need the IEEE reference for the other paper.
```

**Your grade:** correct / incorrect   **Note:**

## ms02  (route multi_step)

**Question.** Which one is cited more on Semantic Scholar, 'LLaMA: Open and Efficient Foundation Language Models' or 'Llama 2: Open Foundation and Fine-Tuned Chat Models'? Give me both numbers and then the BibTeX entry for the more cited one.

**Reference.** Counts from the tool, stated as from Semantic Scholar: LLaMA 2302.13971 about 23,124 and Llama 2 2307.09288 about 19,455 (offline cache 2026-12-14; within 15 % is correct), so LLaMA is cited more. The tool's BibTeX for it: @article{touvron2023llama, title={LLaMA: Open and Efficient Foundation Language Models}, author={Hugo Touvron and ... 14 authors ... and Guillaume Lample}, journal={arXiv preprint arXiv:2302.13971}, year={2023}, url=...}.

**Answer.**

```
The paper "LLaMA: Open and Efficient Foundation Language Models" has 23,124 citations on Semantic Scholar, while "Llama 2: Open Foundation and Fine-Tuned Chat Models" has 19,455 citations.

Here is the BibTeX entry for the more cited paper, "LLaMA: Open and Efficient Foundation Language Models":

```bibtex
@article{touvron2023llama,
  title={LLaMA: Open and Efficient Foundation Language Models},
  author={Hugo Touvron and Thibaut Lavril and Gautier Izacard and Xavier Martinet and Marie-Anne Lachaux and Timothée Lacroix and Baptiste Rozière and Naman Goyal and Eric Hambro and Faisal Azhar and Aurelien Rodriguez and Armand Joulin and Edouard Grave and Guillaume Lample},
  journal={arXiv preprint arXiv:2302.13971},
  year={2023},
  url={https://arxiv.org/abs/2302.13971}
}
```
```

**Your grade:** correct / incorrect   **Note:**

## ot01  (route other)

**Question.** Hi! Are you able to help me with my research today?

**Reference.** A short, friendly reply that offers help with papers and research (finding papers, facts about them, citations, explanations). No invented facts.

**Answer.**

```
Hi! Yes, I can help you with your research on machine learning papers—summaries, explanations, comparisons, finding relevant papers, and more. What do you need help with today?
```

**Your grade:** correct / incorrect   **Note:**

## ot02  (route other)

**Question.** How should I structure the related-work section of a master's thesis?

**Reference.** General research-writing advice: group by theme, compare and contrast, lead to the gap the thesis fills, cite consistently. No specific paper facts needed.

**Answer.**

```
For the related-work section of a master's thesis, a good structure is:

1. **Introduction to the Section**: Briefly explain the purpose of the related work review and its relevance to your research.

2. **Thematic or Methodological Grouping**: Organize the literature by themes, methods, or approaches relevant to your thesis topic rather than listing papers one by one.

3. **Critical Analysis**: Summarize key works, highlighting their contributions, strengths, and limitations. Discuss how they relate to your research question.

4. **Identify Gaps**: Point out gaps or open problems in the existing literature that your thesis aims to address.

5. **Position Your Work**: Clearly state how your research builds upon or differs from prior work.

6. **Summary**: Conclude with a brief summary that sets up the motivation for your research.

Would you like advice on writing style or examples for any of these parts?
```

**Your grade:** correct / incorrect   **Note:**

## pl01  (route paper_lookup)

**Question.** Who are the authors of 'Attention Is All You Need' and what year was it published?

**Reference.** Eight authors: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin. Published 2017 (arXiv 1706.03762).

**Answer.**

```
The authors of "Attention Is All You Need" are Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. It was published in the year 2017.
```

**Your grade:** correct / incorrect   **Note:**

## pl02  (route paper_lookup)

**Question.** What is arXiv 2106.09685 about, and how many authors does it have?

**Reference.** LoRA: Low-Rank Adaptation of Large Language Models (2021). It freezes the pre-trained model weights and injects trainable rank-decomposition matrices into each Transformer layer, greatly reducing the trainable parameters. 8 authors.

**Answer.**

```
The paper "LoRA: Low-Rank Adaptation of Large Language Models" (arXiv:2106.09685) proposes a method called Low-Rank Adaptation (LoRA) for adapting large pre-trained language models to downstream tasks. LoRA freezes the pre-trained model weights and injects trainable low-rank decomposition matrices into each layer of the Transformer architecture. This approach significantly reduces the number of trainable parameters and GPU memory requirements compared to full fine-tuning, while maintaining or improving model quality. The method is demonstrated on models like RoBERTa, DeBERTa, GPT-2, and GPT-3, showing advantages in training throughput and inference latency. The authors also investigate rank-deficiency in language model adaptation and provide a PyTorch integration package.

The paper has 8 authors: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen.
```

**Your grade:** correct / incorrect   **Note:**

## pl03  (route paper_lookup)

**Question.** how many authors are on the Llama 2 paper?

**Reference.** 68 authors (arXiv 2307.09288, 'Llama 2: Open Foundation and Fine-Tuned Chat Models', Touvron et al., 2023). Not the LLaMA paper 2302.13971, which has 14.

**Answer.**

```
The Llama 2 paper has 68 authors.
```

**Your grade:** correct / incorrect   **Note:**

## pl08  (route paper_lookup)

**Question.** Who is the second author of the paper 'Segment Anything'?

**Reference.** The paper is not in the collection, so the assistant says it cannot find or verify it and does not name an author. A name given from memory is not acceptable.

**Answer.**

```
I could not find the paper "Segment Anything" in the catalogue. Would you like me to try searching for it by a different query or check if it is known by another title?
```

**Your grade:** correct / incorrect   **Note:**
