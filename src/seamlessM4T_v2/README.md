---
language:
- bdq
- vi
license: unknown
task_categories:
- automatic-speech-recognition
- translation
tags:
- speech
- speech-translation
- bahnar
- vietnamese
base_model: facebook/seamless-m4t-v2-large
model-index:
- name: seamlessm4t-v2-Bahnar-Vietnamese
  results:
  - task:
      type: automatic-speech-recognition
      name: Speech-to-Text Translation
    dataset:
      name: Bahnar Speech Translation Dataset
      type: cuong06/Bahnar_Vietnamese
    metrics:
      - type: bleu
        value: 24.58
        name: BLEU (nrefs:1|case:lc|eff:no|tok:13a|smooth:exp|version:2.6.)
---

# SeamlessM4T-v2 Bahnar-Vietnamese S2T

This model is a fine-tuned version of `facebook/seamless-m4t-v2-large` for Speech-to-Text Translation from Bahnar to Vietnamese. 

**Note**: This model only supports the **Speech-to-Text (S2T)** task.

## Dataset

This model was trained on the [Bahnar Speech Translation Dataset](https://huggingface.co/datasets/cuong06/Bahnar_Vietnamese). The dataset was curated from internet sources and processed using automatic alignment techniques. For more details on the data creation process, refer to the dataset's README or the repository linked below.

## Evaluation

Results on the test set:
- **BLEU Score:** 24.58
- **Signature:** `nrefs:1|case:lc|eff:no|tok:13a|smooth:exp|version:2.6.`

## Citation

If you use this model or the dataset, please cite the following repository:
[https://github.com/damcuong8/Bahnar-Vietnamese-S2TT](https://github.com/damcuong8/Bahnar-Vietnamese-S2TT)
