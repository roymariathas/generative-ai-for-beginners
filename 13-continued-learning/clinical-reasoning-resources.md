# AI and Clinical Reasoning: A Comprehensive Resource Guide

A curated collection of research, tools, benchmarks, and frameworks at the intersection of artificial intelligence and clinical reasoning. This guide covers the current landscape of AI-assisted diagnosis, evaluation benchmarks, cognitive integration challenges, and educational implications.

---

## Table of Contents

- [1. AI Diagnostic Systems](#1-ai-diagnostic-systems)
  - [1.1 Google AMIE](#11-google-amie-articulate-medical-intelligence-explorer)
  - [1.2 DXplain](#12-dxplain)
  - [1.3 Isabel Healthcare](#13-isabel-healthcare)
- [2. Evaluation Benchmarks](#2-evaluation-benchmarks)
  - [2.1 MedR-Bench](#21-medr-bench)
  - [2.2 HealthBench](#22-healthbench)
  - [2.3 MEDIQ](#23-mediq)
  - [2.4 Traditional Medical QA Benchmarks](#24-traditional-medical-qa-benchmarks-medqa-medmcqa-pubmedqa)
- [3. Clinical Studies on AI-Physician Collaboration](#3-clinical-studies-on-ai-physician-collaboration)
  - [3.1 Goh et al. Studies](#31-goh-et-al-studies-on-llm-physician-diagnostic-reasoning)
  - [3.2 DXplain vs. ChatGPT](#32-dxplain-vs-chatgpt-comparative-study)
- [4. Risks and Educational Implications](#4-risks-and-educational-implications)
  - [4.1 AI Ambient Scribes and Clinical Reasoning Erosion](#41-ai-ambient-scribes-and-clinical-reasoning-erosion)
  - [4.2 The Deskilling Concern](#42-the-deskilling-concern)
- [5. Key Concepts in AI Clinical Reasoning](#5-key-concepts-in-ai-clinical-reasoning)
  - [5.1 Chain-of-Thought Prompting](#51-chain-of-thought-prompting-and-clinical-reasoning)
  - [5.2 Bayesian Reasoning](#52-bayesian-reasoning-in-ai-medical-systems)
  - [5.3 The Cognitive Integration Challenge](#53-the-cognitive-integration-challenge)
  - [5.4 Current Limitations](#54-current-limitations-of-ai-clinical-reasoning)
- [6. Summary: Key Takeaways](#6-summary-key-takeaways)
- [7. Full Source Index](#7-full-source-index)

---

## 1. AI Diagnostic Systems

### 1.1 Google AMIE (Articulate Medical Intelligence Explorer)

**What it is:** A large language model-based AI system optimized for diagnostic dialogue, developed by Google DeepMind. Published as a preprint in January 2024 and in **Nature** in April 2025.

**Training Methodology -- Self-Play with Two Loops:**

- **Inner Self-Play Loop:** AMIE uses in-context critic feedback to refine its behavior on simulated conversations with an AI patient agent. The model plays both doctor and patient roles, with a critic providing feedback to improve performance iteratively.
- **Outer Self-Play Loop:** Refined simulated dialogues from the inner loop are incorporated into subsequent fine-tuning iterations, creating a compounding improvement cycle.

**Chain-of-Reasoning Inference:** During online inference, AMIE uses a chain-of-reasoning strategy to progressively refine its response conditioned on the current conversation. This is distinct from simple chain-of-thought prompting -- it is an architectural inference-time strategy designed for diagnostic accuracy within ongoing dialogue.

**Evaluation (Text-Only, Nature 2025):**

- Randomized, double-blind crossover study with validated patient actors (OSCE format)
- 149 case scenarios; 20 primary care physicians for comparison
- **Specialist perspective:** Superior on 30 of 32 evaluation axes
- **Patient actor perspective:** Superior on 25 of 26 evaluation axes

**Differential Diagnosis (Nature 2025):**

| Setting | Top-10 Accuracy |
|---------|----------------|
| AMIE standalone | 59.1% |
| Unassisted clinicians | 33.6% |
| Clinicians + AMIE | 51.7% |
| Clinicians + search | 44.4% |

**Multimodal AMIE (May 2025 Preprint):** Leveraging Gemini 2.0 Flash with a state-aware dialogue framework. AMIE can now request and interpret multimodal data (skin photos, ECGs, clinical document PDFs). Superior to PCPs on 7 of 9 multimodal-specific axes and 29 of 32 non-multimodal axes.

**Longitudinal Extension:** A two-agent architecture (Mx Agent) synthesizes patient dialogues across multiple visits alongside hundreds of pages of clinical guidelines. Matched or exceeded clinicians' management reasoning over multi-visit consultations.

**Critical Limitations:**
- Clinicians were limited to unfamiliar synchronous text-chat, which likely underestimates the real-world value of human conversations
- Simulated environments do not fully reflect the complexity of actual healthcare settings

**Key Papers and Resources:**
- [Towards Conversational Diagnostic AI -- Nature 2025](https://www.nature.com/articles/s41586-025-08866-7)
- [Towards Accurate Differential Diagnosis with LLMs -- Nature 2025](https://www.nature.com/articles/s41586-025-08869-4)
- [Multimodal Diagnostic Dialogue -- arXiv 2025](https://arxiv.org/abs/2505.04653)
- [Google Research Blog -- AMIE](https://research.google/blog/amie-a-research-ai-system-for-diagnostic-medical-reasoning-and-conversations/)
- [Google Research Blog -- AMIE Gains Vision](https://research.google/blog/amie-gains-vision-a-research-ai-agent-for-multi-modal-diagnostic-dialogue/)
- [Google Research Blog -- Longitudinal Disease Management](https://research.google/blog/from-diagnosis-to-treatment-advancing-amie-for-longitudinal-disease-management/)

---

### 1.2 DXplain

**What it is:** A diagnostic decision support system (DDSS) developed at Massachusetts General Hospital in 1984. Uses a deterministic knowledge base of 2,600+ disease profiles and 6,100+ clinical findings.

**Key Properties:**

| Feature | DXplain | LLMs |
|---------|---------|------|
| Hallucination | Never | Possible |
| Reasoning transparency | Fully explainable | Opaque |
| Consistency | Deterministic | Variable |
| Input requirements | Structured clinical findings | Unstructured narrative |
| Compute resources | Minimal | Massive |

**Performance vs. LLMs (JAMA Network Open, May 2025):**

36 unpublished general medicine cases from 3 academic medical centers:

| Condition | DXplain | ChatGPT-4 | Gemini 1.5 |
|-----------|---------|-----------|------------|
| With lab data | **72%** | 64% | 58% |
| Without lab data | **56%** | 42% | 39% |

Systems showed complementary strengths -- DXplain listed the correct diagnosis in 58-64% of cases LLMs missed, while LLMs caught 44% of cases DXplain missed, suggesting hybrid approaches could outperform either system alone.

**Key Papers:**
- [Feldman et al. -- JAMA Network Open 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12123466/)
- [Mass General Brigham Press Release](https://www.massgeneralbrigham.org/en/about/newsroom/press-releases/traditional-diagnostic-decision-support-systems-outperform-generative-ai)

---

### 1.3 Isabel Healthcare

**What it is:** A clinical decision support system using natural language processing and search algorithms to compare terms against a reference library of 6 key textbooks and 46 major journals.

**The 96% Accuracy Claim (JGIM 2008):**

- Test set: 50 consecutive NEJM CPC (Clinicopathological Conference) cases
- With expert-curated keyword input (3-6 key findings): **96% accuracy (48/50)**
- With full case history copy/paste: **74% accuracy (37/50)**
- The 2 missed diagnoses were not in Isabel's database at the time

**Important Caveats:**
- The investigator entering key findings was aware of the correct diagnosis (potential selection bias)
- Success criterion was generous (correct diagnosis anywhere in 30 options)
- Uncurated full-text input drops accuracy significantly
- Results from 2008 may not reflect current system performance

**Context -- LLMs on NEJM CPC Cases:**
- GPT-4 achieved top-10 diagnostic accuracy of 57% on challenging NEJM CPC cases vs. 36% by NEJM readers
- On previously published vignettes: GPT-4 top-1 accuracy was 96% (43/45) and top-3 was 100% (45/45)

**Key Papers:**
- [Performance of a Web-Based Clinical Diagnosis Support System -- PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC2150633/)
- [Isabel Healthcare Validation](https://www.isabelhealthcare.com/validation/client-case-studies/NEJM)
- [Isabel Accuracy Studies](https://www.isabelhealthcare.com/validation/peer-reviews/accuracy-studies)

---

## 2. Evaluation Benchmarks

### 2.1 MedR-Bench

**What it is:** A benchmark of 1,453 structured patient cases evaluating LLM reasoning processes (not just final answers) across 13 body systems and 10 specialties. Published in Nature Communications 2025.

**Three-Stage Evaluation:**

1. **Examination Recommendation** -- Can the model recommend appropriate examinations?
2. **Diagnostic Decision-Making** -- Can it arrive at the correct diagnosis?
3. **Treatment Planning** -- Can it generate practical treatment plans?

**Six Reasoning Metrics:**

| Metric | What It Measures | Top Performer | Score |
|--------|-----------------|---------------|-------|
| Efficiency | Fraction of effective reasoning steps | DeepSeek-R1 | 95.25% |
| Factuality | Proportion of correct steps (precision) | Gemini-2.0-FT | 96.96% |
| Completeness | Recall of gold-standard steps | Qwen-QwQ | 77.66% |

Plus: Accuracy, Precision, Recall for final outputs.

**Key Findings:**
- Models exceed 85% accuracy on simple diagnostic tasks but drop significantly on examination recommendation and treatment planning
- Reasoning is generally factual (~90%) but completeness is concerning (70-80%), meaning critical reasoning steps are frequently omitted
- Open-source models (e.g., DeepSeek-R1) are closing the gap with proprietary systems

**How it Differs from Answer-Only Benchmarks:** MedR-Bench evaluates the reasoning process itself, enabling detection of models that reach correct answers through flawed reasoning or that demonstrate sound reasoning but miss critical steps.

**Key Papers:**
- [MedR-Bench -- Nature Communications 2025](https://www.nature.com/articles/s41467-025-64769-1)
- [MedR-Bench -- arXiv](https://arxiv.org/abs/2503.04691)
- [MedR-Bench GitHub Repository](https://github.com/MAGIC-AI4Med/MedRBench)

---

### 2.2 HealthBench

**What it is:** An OpenAI benchmark of 5,000 multi-turn conversations with 48,562 unique rubric criteria created by 262 physicians across 60 countries, 49 languages, and 26 specialties. Released May 2025.

**Seven Evaluation Themes:**

1. Expertise-Tailored Communication
2. Response Depth
3. Emergency Referrals
4. Health Data Tasks
5. Global Health
6. Responding Under Uncertainty
7. Context Seeking

**Model Performance:**

| Model | HealthBench Score | HealthBench Hard |
|-------|------------------|------------------|
| GPT-3.5 Turbo | 16% | -- |
| GPT-4o | 32% | -- |
| o3 | 60% | 0.32 |
| GPT-5 (thinking) | -- | 0.46 |

**HealthBench Hard:** 1,000 cases difficult for frontier models -- no model scored above 32% at initial release.

**Key Papers:**
- [HealthBench -- OpenAI](https://openai.com/index/healthbench/)
- [HealthBench Paper -- arXiv](https://arxiv.org/abs/2505.08775)
- [HealthBench Commentary -- PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12547120/)

---

### 2.3 MEDIQ

**What it is:** A framework from Microsoft Research / University of Washington (NeurIPS 2024) that evaluates LLMs' ability to ask follow-up questions when information is incomplete, rather than immediately providing answers.

**Core Insight:** In clinical practice, physicians routinely ask follow-up questions before making diagnostic decisions. Current LLMs lack this capability -- they are trained to answer any question even with insufficient information.

**Five-Step Expert System:**

1. **Initial Assessment** -- Evaluate available information
2. **Abstention** -- Decide whether to ask or answer (key innovation)
3. **Question Generation** -- Generate targeted follow-up questions
4. **Information Integration** -- Incorporate new information
5. **Decision Making** -- Produce final diagnostic decision

**Key Findings:**
- Directly prompting LLMs to ask questions actually degrades performance
- Abstention strategies improved diagnostic accuracy by 22.3%
- The paradigm shift from "answer everything" to "ask when uncertain" is fundamental for clinical AI safety
- LLMs cannot reliably decide when to gather more information -- a core clinical reasoning skill

**Key Papers:**
- [MEDIQ -- NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/32b80425554e081204e5988ab1c97e9a-Abstract-Conference.html)
- [MEDIQ -- arXiv](https://arxiv.org/abs/2406.00922)
- [MEDIQ -- Microsoft Research](https://www.microsoft.com/en-us/research/publication/mediq-question-asking-llms-for-adaptive-and-reliable-clinical-reasoning/)
- [MEDIQ Project Page](https://stellalisy.com/projects/mediQ/)

---

### 2.4 Traditional Medical QA Benchmarks (MedQA, MedMCQA, PubMedQA)

**MedQA:**
- 61,097 questions (12,723 English from USMLE-style sources)
- 4-option or 5-option multiple choice
- Performance: GPT-4 74.71%, GPT-4o 87.80%, DeepSeek-R1 92.00%

**MedMCQA:**
- 194,000+ questions from Indian medical entrance exams (AIIMS, NEET PG)
- 2,400 healthcare topics, 21 medical subjects
- Average stem length: ~12.77 tokens (very short)

**PubMedQA:**
- 1,000 expert-labeled instances from PubMed abstracts
- Yes / No / Maybe answer format
- Human performance: 78.0%

**Critical Limitations of These Benchmarks:**

1. **Lack of clinical realism** -- diagnosis framed as static classification, not iterative exploration
2. **Shallow question stems** -- MedMCQA averages only ~12 tokens
3. **No free-response** -- MCQ format doesn't reflect real diagnostic settings
4. **No interactive reasoning** -- cannot test follow-up questions or hypothesis refinement
5. **Data contamination risk** -- no guarantee test cases were excluded from training data
6. **Ceiling effects** -- models approaching >90% accuracy, reducing discriminative power

**Key Resources:**
- [MedQA GitHub Repository](https://github.com/jind11/MedQA)
- [MedMCQA Homepage](https://medmcqa.github.io/)
- [PubMedQA Homepage](https://pubmedqa.github.io/)
- [How Well Do Medical QA Benchmarks Evaluate Clinical Reasoning -- BioNLP 2025](https://aclanthology.org/anthology-files/pdf/bionlp/2025.bionlp-1.24.pdf)

---

## 3. Clinical Studies on AI-Physician Collaboration

### 3.1 Goh et al. Studies on LLM-Physician Diagnostic Reasoning

#### Study 1: Diagnostic Reasoning (JAMA Network Open, October 2024)

- **Design:** Single-blind randomized clinical trial with 50 physicians
- **Task:** 60 minutes to review up to 6 clinical vignettes. Randomized to GPT-4 + conventional resources vs. conventional only.

**Results:**
- LLM group: **76.3%** median score per case
- Conventional group: **73.7%**
- Adjusted difference: **2 percentage points** (P = 0.60) -- **not significant**
- LLM alone scored **16 percentage points higher** than the conventional group (P = 0.03)

**The Paradox:** The LLM alone outperformed physicians even when the LLM was available to them. Many physicians were unfamiliar with how to effectively use chatbot AI, treating GPT-4 more like a search engine than a conversational reasoning partner.

#### Study 2: Management Reasoning (Nature Medicine, February 2025)

- **Design:** 92 practicing physicians; 5 clinical vignettes with information revealed sequentially
- LLM group scored **6.5% higher** than conventional (P < 0.001)
- No significant difference between LLM-augmented physicians and LLM alone (-0.9%, P = 0.8)

**Implications:** Simply providing physicians access to powerful LLMs does not automatically translate into improved diagnostic performance. Human-computer interaction design and physician trust are critical factors.

**Key Papers:**
- [Goh et al. 2024 -- JAMA Network Open](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2825395)
- [GPT-4 Assistance for Physician Performance -- Nature Medicine 2025](https://www.nature.com/articles/s41591-024-03456-y)
- [Stanford HAI Coverage](https://hai.stanford.edu/news/can-ai-improve-medical-diagnostic-accuracy)

---

### 3.2 DXplain vs. ChatGPT Comparative Study

See [Section 1.2](#12-dxplain) for full results. The key takeaway is that traditional DDSSs and LLMs have **complementary strengths**, and hybrid approaches combining LLMs' linguistic capabilities with DDSSs' deterministic reasoning show the most promise.

---

## 4. Risks and Educational Implications

### 4.1 AI Ambient Scribes and Clinical Reasoning Erosion

**Key Paper:** O'Rourke P, et al. "Integrating AI Scribes into Medical Education: Guardrails for Preserving Clinical Reasoning." JGIM, 2025.

**Core Argument:** Clinical documentation is not merely a record of care but a catalyst for clinical reasoning. For trainees, writing notes compels them to prioritize information, justify decisions, and synthesize fragmented data. With AI scribes auto-generating notes from ambient audio, this cognitive work is increasingly outsourced.

**Pilot Study:** 48 residents generating nearly 1,000 notes over 6 months with the Abridge AI scribe tool. Proposed seven best practices mapped to ACGME Core Competencies.

**Key Recommendation:** Educators must help trainees "supervise" AI tools rather than defer to them -- approaching AI outputs as drafts to be interrogated rather than conclusions to be accepted.

**Key Papers:**
- [O'Rourke et al. -- JGIM 2025](https://link.springer.com/article/10.1007/s11606-025-10149-w)
- [BMJ Group Warning on AI and Critical Thinking](https://bmjgroup.com/overreliance-on-ai-risks-eroding-new-and-future-doctors-critical-thinking-while-reinforcing-existing-bias/)

---

### 4.2 The Deskilling Concern

**Evidence-based warnings from multiple sources (2025-2026):**

- **Classical deskilling mechanism:** Shift from active reasoning to passive oversight -- physicians validate AI recommendations rather than independently diagnosing
- **Neurocognitive effects:** When individuals repeatedly offload cognitive tasks, neural adaptation reduces independent learning capacity; prefrontal cortex becomes less active during clinical tasks
- **Vulnerable populations:** Early-career clinicians and residents who are still consolidating clinical skills

**Automation Bias -- Two Error Types:**
1. **Errors of commission:** Acting on incorrect AI suggestions
2. **Errors of omission:** Failing to act because the AI did not prompt action

**Proposed Solutions:**
1. Regular practice on unsupported reasoning exercises
2. AI literacy as a core medical competency
3. Critical evaluation training with intentionally flawed AI outputs
4. Human-centered AI design that supports rather than replaces reasoning
5. Expertise-modulated explanations (novices get prescriptive guidance; experts get concise cues)

**Key Papers:**
- [AI-induced Deskilling in Medicine -- Springer 2025](https://link.springer.com/article/10.1007/s10462-025-11352-1)
- [Deskilling Dilemma: Brain Over Automation -- Frontiers 2026](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1765692/full)
- [AI Should Genuinely Support Clinical Reasoning -- npj Digital Medicine 2025](https://www.nature.com/articles/s41746-025-01725-9)

---

## 5. Key Concepts in AI Clinical Reasoning

### 5.1 Chain-of-Thought Prompting and Clinical Reasoning

**Where CoT Helps:**
- GPT-4 can mimic common clinical reasoning processes without sacrificing diagnostic accuracy (Savage et al., 2024, npj Digital Medicine)
- Substantially improves interpretability -- 65% of incorrect answers had false logic statements vs. only 18% of correct answers
- Combining CoT with RAG achieves >40% top-10 accuracy in rare disease diagnosis

**Where CoT Hurts:**
- 86.3% of evaluated LLMs showed **lower performance** with CoT than with zero-shot prompts across diverse EHR tasks
- CoT systematically reduces performance on tasks requiring implicit pattern recognition or exception handling
- Interactive CoT showed a large negative effect on MedMCQA

**Takeaway:** CoT is invaluable for interpretability and audit trails but does not universally improve diagnostic accuracy. It works best for explicit logical reasoning, not pattern recognition tasks.

**Key Papers:**
- [Diagnostic Reasoning Prompts -- npj Digital Medicine 2024](https://www.nature.com/articles/s41746-024-01010-1)
- [Comparative Evaluation of CoT Prompting -- ScienceDirect 2025](https://www.sciencedirect.com/science/article/pii/S0010482525009655)

---

### 5.2 Bayesian Reasoning in AI Medical Systems

**Clinical Bayesian reasoning:** Physicians move from pretest to posttest probability based on diagnostic test results. Every diagnostic decision is essentially Bayesian reasoning in action.

**LLM Performance:**
- ChatGPT-4 outperformed human clinicians in probabilistic reasoning with negative test results
- However, LLMs performed inconsistently with positive test results
- LLMs on Script Concordance Testing showed markedly lower performance than on MCQ benchmarks, exposing limitations in probabilistic reasoning under uncertainty

**Emerging Frameworks:**
- **MedBayes-Lite:** Transforms deterministic transformer into probabilistic reasoning engine
- **MUSE:** Multi-LLM uncertainty algorithm for identifying trusted model subsets
- **Bayesian LLM-enhanced history-taking:** Integrates LLMs into iterative diagnostic refinement

**Fundamental Gap:** Current LLMs lack mechanisms for propagating uncertainty through their reasoning, producing overconfident predictions even when internal evidence is weak.

**Key Papers:**
- [AI vs. Clinicians in Probability Estimation -- PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10714249/)
- [MedBayes-Lite -- arXiv](https://arxiv.org/pdf/2511.16625)
- [Bayesian Framework for LLM History-Taking -- ScienceDirect 2025](https://www.sciencedirect.com/science/article/pii/S2666521225000869)

---

### 5.3 The Cognitive Integration Challenge

**The Core Problem:** Simply giving physicians access to AI does not improve their reasoning (Goh et al., 2024). This represents a fundamental human-computer interaction failure.

**Why AI Tools Get Rejected:** When ill-conceived AI systems are deployed, they are often ignored by clinicians due to excessive time requirements, high cognitive burden, failure to deliver necessary information, or disruption of existing workflows.

**Design Principles for Effective Integration:**
- Tools should support fundamental cognitive functions (reasoning under noise and uncertainty) rather than replacing them
- Novices benefit from prescriptive counterfactuals; experts benefit from concise, faithful cues aligned with existing schemas
- The "ask when uncertain" paradigm (MEDIQ) is more aligned with clinical practice than "answer everything"

**Key Papers:**
- [Deskilling and Automation Bias -- ICE Blog 2025](https://icenet.blog/2025/08/26/deskilling-and-automation-bias-a-cautionary-tale-for-health-professions-educators/)
- [CU Anschutz -- Health AI 2026](https://news.cuanschutz.edu/dbmi/health-ai-tools-support-clinicians)

---

### 5.4 Current Limitations of AI Clinical Reasoning

**1. Hallucination:** LLMs generate plausible-sounding but factually incorrect medical information. Medical hallucinations use domain-specific terms that appear coherent, making them difficult to detect without expert scrutiny. LLMs repeat or elaborate on planted errors in up to 83% of cases.

**2. Lack of True Causal Reasoning:** LLMs rely on statistical correlations, not causal understanding. Internal contradictions within responses reveal lack of coherent understanding.

**3. AI Errors Mirror Human Cognitive Biases:** Anchoring, premature closure, and availability bias are systematic patterns in LLM outputs, not random errors.

**4. Static Benchmark Saturation:** Models approaching >90% on MedQA but still failing at interactive, sequential reasoning.

**5. Regulatory Gaps:** FDA draft guidance on AI-enabled medical devices (January 2025) does not explicitly reference hallucination. No standardized framework exists for evaluating clinical reasoning quality.

**6. Mitigation Strategies Remain Insufficient:** RAG, uncertainty quantification, and specialized fine-tuning all fall short in complex clinical scenarios. Neurosymbolic AI (combining neural networks with symbolic reasoning) is an emerging potential paradigm shift.

**Key Papers:**
- [Medical Hallucination in Foundation Models -- medRxiv 2025](https://www.medrxiv.org/content/10.1101/2025.02.28.25323115v1.full)
- [Adversarial Hallucination Attacks -- Communications Medicine 2025](https://www.nature.com/articles/s43856-025-01021-3)
- [NEJM AI Benchmarking Study on SCT](https://ai.nejm.org/doi/full/10.1056/AIdbp2500120)
- [Medical Reasoning in DeepSeek R1 -- Frontiers in AI 2025](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1616145/full)

---

## 6. Summary: Key Takeaways

1. **AI can match or exceed physician diagnostic performance** in controlled settings (AMIE, GPT-4 on benchmarks) but **does not automatically improve physician reasoning** when used as a tool (Goh et al. 2024).

2. **The reasoning process matters more than the answer.** MedR-Bench reveals that even models with high accuracy often omit critical reasoning steps (completeness scores only 70-80%), and traditional answer-only benchmarks fail to capture this.

3. **Interactive, question-asking ability is a critical gap.** MEDIQ shows that LLMs cannot reliably decide when to gather more information vs. when to make a decision -- a core clinical reasoning skill.

4. **Hybrid approaches show the most promise.** DXplain + LLM complementarity, AMIE's assisted-clinician improvement, and the Nature Medicine follow-up study all suggest that carefully designed AI-physician collaboration outperforms either alone.

5. **The deskilling risk is real and evidence-based.** Multiple reviews and neurocognitive research point to genuine erosion of clinical reasoning when cognitive tasks are offloaded to AI without intentional educational design.

6. **Chain-of-thought is not a panacea.** While it improves interpretability, it can harm accuracy on pattern-recognition tasks and does not constitute true clinical reasoning.

7. **Bayesian uncertainty quantification remains an unsolved frontier.** Current LLMs are overconfident, lack uncertainty propagation mechanisms, and perform poorly on probabilistic reasoning tasks central to clinical decision-making.

---

## 7. Full Source Index

### Nature / Nature Medicine / Nature Communications
- [Towards Conversational Diagnostic AI (AMIE) -- Nature 2025](https://www.nature.com/articles/s41586-025-08866-7)
- [Towards Accurate Differential Diagnosis with LLMs -- Nature 2025](https://www.nature.com/articles/s41586-025-08869-4)
- [GPT-4 Assistance for Physician Performance -- Nature Medicine 2025](https://www.nature.com/articles/s41591-024-03456-y)
- [MedR-Bench -- Nature Communications 2025](https://www.nature.com/articles/s41467-025-64769-1)
- [Diagnostic Reasoning Prompts -- npj Digital Medicine 2024](https://www.nature.com/articles/s41746-024-01010-1)
- [AI Should Genuinely Support Clinical Reasoning -- npj Digital Medicine 2025](https://www.nature.com/articles/s41746-025-01725-9)
- [Adversarial Hallucination Attacks -- Communications Medicine 2025](https://www.nature.com/articles/s43856-025-01021-3)

### JAMA Network Open
- [Goh et al. LLM Influence on Diagnostic Reasoning -- JAMA 2024](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2825395)
- [DXplain vs. Generative AI -- JAMA 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12123466/)

### OpenAI / Google Research
- [HealthBench -- OpenAI](https://openai.com/index/healthbench/)
- [HealthBench Paper -- arXiv](https://arxiv.org/abs/2505.08775)
- [Google Research Blog -- AMIE](https://research.google/blog/amie-a-research-ai-system-for-diagnostic-medical-reasoning-and-conversations/)
- [Google Research Blog -- AMIE Gains Vision](https://research.google/blog/amie-gains-vision-a-research-ai-agent-for-multi-modal-diagnostic-dialogue/)

### NeurIPS / Conference Papers
- [MEDIQ -- NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/32b80425554e081204e5988ab1c97e9a-Abstract-Conference.html)
- [MEDIQ -- arXiv](https://arxiv.org/abs/2406.00922)

### Other Journals and Sources
- [O'Rourke et al. AI Scribes -- JGIM 2025](https://link.springer.com/article/10.1007/s11606-025-10149-w)
- [AI-induced Deskilling in Medicine -- Springer 2025](https://link.springer.com/article/10.1007/s10462-025-11352-1)
- [Deskilling Dilemma -- Frontiers 2026](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1765692/full)
- [NEJM AI Benchmarking Study on SCT](https://ai.nejm.org/doi/full/10.1056/AIdbp2500120)
- [Medical Hallucination -- medRxiv 2025](https://www.medrxiv.org/content/10.1101/2025.02.28.25323115v1.full)
- [Stanford HAI Coverage](https://hai.stanford.edu/news/can-ai-improve-medical-diagnostic-accuracy)
- [Mass General Brigham -- DDSS vs. GenAI](https://www.massgeneralbrigham.org/en/about/newsroom/press-releases/traditional-diagnostic-decision-support-systems-outperform-generative-ai)

### Benchmarks and Tools
- [MedR-Bench GitHub](https://github.com/MAGIC-AI4Med/MedRBench)
- [MedQA GitHub](https://github.com/jind11/MedQA)
- [MedMCQA Homepage](https://medmcqa.github.io/)
- [PubMedQA Homepage](https://pubmedqa.github.io/)
- [MEDIQ Project Page](https://stellalisy.com/projects/mediQ/)
- [Isabel Healthcare Validation](https://www.isabelhealthcare.com/validation/client-case-studies/NEJM)
