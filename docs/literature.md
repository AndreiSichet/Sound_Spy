# Literature

What Sound Spy builds on, what was taken from each work, and the full citations. The numbers are the
ones used in [report_material.md](report_material.md). Authors, pages and DOIs were checked against
Crossref, the ISCA archive and the model cards on 18 December 2026.

## What was taken from where

| topic | work | used in Sound Spy |
|---|---|---|
| the idea: choosing what to hear | Semantic Hearing [1] | the product idea, the sound types mapped to AudioSet, mixtures rendered from sound libraries, experiment folders |
| extraction network | Waveformer [2] | the network (MIT), fine-tuned on the project's mixtures; streaming with state buffers |
| speech enhancement | DeepFilterNet [3, 4] | DeepFilterNet3 as it was published, for speech in both tabs |
| sound detection | EfficientAT [5], PANNs [6], MobileNetV3 [7] | EfficientAT mn10_as fine-tuned; PANNs as the reference point for tagging on AudioSet |
| data | AudioSet [8], FSD50K [9], ESC-50 [10], LibriSpeech [11] | ontology; clips for the mixtures; read speech for speech recognition |
| measuring extraction | SI-SDR [12] | the main figure of section 5.2 of the report material |
| classical reference | Wiener filter, see Loizou [13] | the *Baseline* method |
| speech recognition | Whisper [14] | `small.en`, run by faster-whisper |
| enhancement and recognition | Iwamoto et al. [15], Sato et al. [16] | explains the finding that stronger enhancement is recognised worse |
| confidence intervals of error rates | Bisani and Ney [17] | the paired bootstrap of the end-to-end experiment |
| answers supported by documents | Lewis et al. [18], BM25 [19] | search, read, quote: the web tool; the choice of passages |
| attacks through web pages | Greshake et al. [20] | the rule that no tool runs after a page was read |
| reading web pages | Trafilatura [21] | the text of a page without menus and advertisements |
| language model | Qwen3.5 [22] | Qwen3.5 4B, quantised to 4 bits, run by Ollama |
| voice | Kokoro-82M [23], StyleTTS 2 [24] | the spoken answers |

## Notes

**Semantic Hearing and Waveformer [1, 2].** Waveformer is the first network that extracts a *named*
sound in real time: a causal, dilated convolutional encoder, a causal transformer decoder, and a label
vector multiplied into the features. *Semantic Hearing* puts it into binaural headphones and
trains it with spatial simulation. Sound Spy uses one laptop microphone, so it took the network, the
label conditioning and the way of making mixtures, not the binaural part.

**DeepFilterNet [3, 4].** Two stages: a coarse envelope in 32 bands of the hearing scale, then short
complex filters for the periodic part of the voice. It runs on a processor in real time, knows only
"speech against everything else", and does that far better than a general extraction network. This is
why *Speech* has its own route (the Hybrid method).

**EfficientAT and PANNs [5, 6].** Small convolutional networks for tagging that were taught by large
transformers. Pre-trained on AudioSet, they need only a few hours of fine-tuning for seven classes.

**Why enhancement can hurt recognition [15, 16].** Iwamoto et al. split the errors of an enhancer into
remaining noise and *artefacts*, and show that the artefacts do most of the harm to a recogniser. Their remedy
is to add a part of the original signal back. Sound Spy's limit of 10 dB does the same: the output keeps
a third of the original amplitude. Sato et al. choose between the enhanced and the original signal; here
10 dB was never significantly worse than the original, so no switch was needed.

**Retrieval with sources [18 to 20].** A small language model knows little and does not know what
it does not know. Giving it passages to read, and asking it to name them, moves the facts from the model
into documents that the user can open. The price is that the documents are written by strangers: a
page can contain instructions for the model [20]. In Sound Spy a page can therefore change words, never actions.

## References

1. B. Veluri, M. Itani, J. Chan, T. Yoshioka, S. Gollakota. "Semantic Hearing: Programming Acoustic
   Scenes with Binaural Hearables". *Proc. 36th ACM Symposium on User Interface Software and
   Technology (UIST)*, 2023, pp. 1–15. doi:10.1145/3586183.3606779. Code (MIT):
   https://github.com/vb000/SemanticHearing
2. B. Veluri, J. Chan, M. Itani, T. Chen, T. Yoshioka, S. Gollakota. "Real-Time Target Sound
   Extraction". *Proc. IEEE ICASSP*, 2023, pp. 1–5. doi:10.1109/ICASSP49357.2023.10094573. Code (MIT):
   https://github.com/vb000/Waveformer
3. H. Schröter, A. N. Escalante-B., T. Rosenkranz, A. Maier. "DeepFilterNet: A Low Complexity Speech
   Enhancement Framework for Full-Band Audio Based on Deep Filtering". *Proc. IEEE ICASSP*, 2022,
   pp. 7407–7411. doi:10.1109/ICASSP43922.2022.9747055
4. H. Schröter, A. N. Escalante-B., T. Rosenkranz, A. Maier. "DeepFilterNet: Perceptually Motivated
   Real-Time Speech Enhancement". *Proc. Interspeech*, 2023, pp. 2008–2009. arXiv:2305.08227. Code (MIT
   or Apache-2.0): https://github.com/Rikorose/DeepFilterNet
5. F. Schmid, K. Koutini, G. Widmer. "Efficient Large-Scale Audio Tagging via Transformer-to-CNN
   Knowledge Distillation". *Proc. IEEE ICASSP*, 2023, pp. 1–5. doi:10.1109/ICASSP49357.2023.10096110.
   Code (MIT): https://github.com/fschmid56/EfficientAT
6. Q. Kong, Y. Cao, T. Iqbal, Y. Wang, W. Wang, M. D. Plumbley. "PANNs: Large-Scale Pretrained Audio
   Neural Networks for Audio Pattern Recognition". *IEEE/ACM Transactions on Audio, Speech, and Language
   Processing*, vol. 28, 2020, pp. 2880–2894. doi:10.1109/TASLP.2020.3030497
7. A. Howard et al. "Searching for MobileNetV3". *Proc. IEEE/CVF ICCV*, 2019, pp. 1314–1324.
8. J. F. Gemmeke, D. P. W. Ellis, D. Freedman, A. Jansen, W. Lawrence, R. C. Moore, M. Plakal,
   M. Ritter. "Audio Set: An Ontology and Human-Labeled Dataset for Audio Events". *Proc. IEEE ICASSP*,
   2017, pp. 776–780. doi:10.1109/ICASSP.2017.7952261
9. E. Fonseca, X. Favory, J. Pons, F. Font, X. Serra. "FSD50K: An Open Dataset of Human-Labeled Sound
   Events". *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 30, 2022,
   pp. 829–852. doi:10.1109/TASLP.2021.3133208
10. K. J. Piczak. "ESC: Dataset for Environmental Sound Classification". *Proc. 23rd ACM International
    Conference on Multimedia*, 2015, pp. 1015–1018. doi:10.1145/2733373.2806390
11. V. Panayotov, G. Chen, D. Povey, S. Khudanpur. "Librispeech: An ASR Corpus Based on Public Domain
    Audio Books". *Proc. IEEE ICASSP*, 2015, pp. 5206–5210. doi:10.1109/ICASSP.2015.7178964
12. J. Le Roux, S. Wisdom, H. Erdogan, J. R. Hershey. "SDR – Half-Baked or Well Done?". *Proc. IEEE
    ICASSP*, 2019, pp. 626–630. doi:10.1109/ICASSP.2019.8683855
13. P. C. Loizou. *Speech Enhancement: Theory and Practice*, 2nd ed. CRC Press, 2013.
14. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever. "Robust Speech Recognition via
    Large-Scale Weak Supervision". *Proc. ICML*, PMLR 202, 2023, pp. 28492–28518. arXiv:2212.04356
15. K. Iwamoto, T. Ochiai, M. Delcroix, R. Ikeshita, H. Sato, S. Araki, S. Katagiri. "How Bad Are
    Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR". *Proc. Interspeech*, 2022,
    pp. 5418–5422. doi:10.21437/Interspeech.2022-318
16. H. Sato, T. Ochiai, M. Delcroix, K. Kinoshita, T. Moriya, N. Kamo. "Should We Always Separate?:
    Switching Between Enhanced and Observed Signals for Overlapping Speech Recognition". *Proc.
    Interspeech*, 2021, pp. 1149–1153. doi:10.21437/Interspeech.2021-2253
17. M. Bisani, H. Ney. "Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation".
    *Proc. IEEE ICASSP*, 2004, vol. 1, pp. 409–412. doi:10.1109/ICASSP.2004.1326009
18. P. Lewis et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks". *Advances in
    Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020, pp. 9459–9474. arXiv:2005.11401
19. S. Robertson, H. Zaragoza. "The Probabilistic Relevance Framework: BM25 and Beyond". *Foundations and
    Trends in Information Retrieval*, vol. 3, no. 4, 2009, pp. 333–389. doi:10.1561/1500000019
20. K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, M. Fritz. "Not What You've Signed Up For:
    Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection". *Proc. 16th ACM
    Workshop on Artificial Intelligence and Security (AISec)*, 2023, pp. 79–90.
    doi:10.1145/3605764.3623985
21. A. Barbaresi. "Trafilatura: A Web Scraping Library and Command-Line Tool for Text Discovery and
    Extraction". *Proc. ACL-IJCNLP: System Demonstrations*, 2021, pp. 122–131.
    doi:10.18653/v1/2021.acl-demo.15
22. Qwen Team. "Qwen3.5: Towards Native Multimodal Agents". February 2026.
    https://qwen.ai/blog?id=qwen3.5. Model card: https://huggingface.co/Qwen/Qwen3.5-4B
23. hexgrad. "Kokoro-82M". Model card, 2025. https://huggingface.co/hexgrad/Kokoro-82M
24. Y. A. Li, C. Han, V. S. Raghavan, G. Mischler, N. Mesgarani. "StyleTTS 2: Towards Human-Level
    Text-to-Speech through Style Diffusion and Adversarial Training with Large Speech Language Models".
    *NeurIPS*, vol. 36, 2023. arXiv:2306.07691

Programs: faster-whisper (https://github.com/SYSTRAN/faster-whisper), CTranslate2
(https://github.com/OpenNMT/CTranslate2), Ollama (https://ollama.com), llama.cpp
(https://github.com/ggml-org/llama.cpp), ONNX Runtime (https://onnxruntime.ai), PyTorch
(https://pytorch.org). The licences of every package and model are in
[project_insights.md](../project_insights.md), chapter 33, and on the *About* panel of the app.
