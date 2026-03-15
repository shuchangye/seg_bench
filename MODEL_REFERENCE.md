# Benchmark Model Reference

All models benchmarked in the RadGenome-ChestCT segmentation pipeline.

---

## In-Benchmark Models (train + eval via `run.py`)

| # | Model | Year | Venue | Paper | arXiv | GitHub | Config |
|---|-------|------|-------|-------|-------|--------|--------|
| 1 | U-Net | 2015 | MICCAI | [Springer](https://link.springer.com/chapter/10.1007/978-3-319-24574-4_28) | [1505.04597](https://arxiv.org/abs/1505.04597) | [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) | `unet.yaml` |
| 2 | U-Net++ | 2018 | MICCAI / TMI 2020 | [Springer](https://link.springer.com/chapter/10.1007/978-3-030-00889-5_1) | [1807.10165](https://arxiv.org/abs/1807.10165) | [MrGiovanni/UNetPlusPlus](https://github.com/MrGiovanni/UNetPlusPlus) | `unetplusplus.yaml` |
| 3 | FPN | 2017 | CVPR | [CVF](https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html) | [1612.03144](https://arxiv.org/abs/1612.03144) | [jwyang/fpn.pytorch](https://github.com/jwyang/fpn.pytorch) | `fpn.yaml` |
| 4 | DeepLabV3+ | 2018 | ECCV | [Springer](https://link.springer.com/chapter/10.1007/978-3-030-01234-2_49) | [1802.02611](https://arxiv.org/abs/1802.02611) | [tensorflow/models](https://github.com/tensorflow/models/tree/master/research/deeplab) | `deeplabv3plus.yaml` |
| 5 | PSPNet | 2017 | CVPR | [CVF](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhao_Pyramid_Scene_Parsing_CVPR_2017_paper.html) | [1612.01105](https://arxiv.org/abs/1612.01105) | [hszhao/semseg](https://github.com/hszhao/semseg) | `pspnet.yaml` |
| 6 | MAnet | 2020 | Front. Neuroinfo. | [Frontiers](https://www.frontiersin.org/articles/10.3389/fnins.2020.00360) | — | [calculted/manet](https://github.com/calculted/manet) | `manet.yaml` |
| 7 | Linknet | 2017 | ZISC | [IEEE](https://ieeexplore.ieee.org/document/8305148) | [1707.03718](https://arxiv.org/abs/1707.03718) | [e-lab/LinkNet](https://github.com/e-lab/LinkNet) | `linknet.yaml` |
| 8 | PAN | 2018 | arXiv | — | [1805.10180](https://arxiv.org/abs/1805.10180) | [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch) | `pan.yaml` |
| 9 | SegFormer | 2021 | NeurIPS | [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/64f1f27bf1b4ec22924fd0acb550c235-Abstract.html) | [2105.15203](https://arxiv.org/abs/2105.15203) | [NVlabs/SegFormer](https://github.com/NVlabs/SegFormer) | `segformer_b0.yaml` |
| 10 | DPT | 2021 | ICCV | [CVF](https://openaccess.thecvf.com/content/ICCV2021/html/Ranftl_Vision_Transformers_for_Dense_Prediction_ICCV_2021_paper.html) | [2103.13413](https://arxiv.org/abs/2103.13413) | [isl-org/DPT](https://github.com/isl-org/DPT) | `dpt_hybrid.yaml` |
| 11 | UPerNet | 2018 | ECCV | [Springer](https://link.springer.com/chapter/10.1007/978-3-030-01234-2_41) | [1807.10221](https://arxiv.org/abs/1807.10221) | [CSAILVision/unifiedparsing](https://github.com/CSAILVision/unifiedparsing) | `upernet_convnext_tiny.yaml` |
| 12 | TransUNet | 2021 | arXiv | — | [2102.04306](https://arxiv.org/abs/2102.04306) | [Beckschen/TransUNet](https://github.com/Beckschen/TransUNet) | `transunet.yaml` |
| 13 | Swin-UNet | 2022 | ECCVW | [Springer](https://link.springer.com/chapter/10.1007/978-3-031-25066-8_9) | [2105.05537](https://arxiv.org/abs/2105.05537) | [HuCaoFighting/Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet) | `swinunet.yaml` |
| 14 | UNeXt | 2022 | MICCAI | [Springer](https://link.springer.com/chapter/10.1007/978-3-031-16443-9_3) | [2203.04967](https://arxiv.org/abs/2203.04967) | [jeya-maria-jose/UNeXt-pytorch](https://github.com/jeya-maria-jose/UNeXt-pytorch) | `unext.yaml` |
| 15 | UTNet | 2021 | MICCAI | [Springer](https://link.springer.com/chapter/10.1007/978-3-030-87199-4_6) | [2107.00781](https://arxiv.org/abs/2107.00781) | [yhygao/UTNet](https://github.com/yhygao/UTNet) | `utnet.yaml` |
| 16 | PIDNet | 2023 | CVPR | [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Xu_PIDNet_A_Real-Time_Semantic_Segmentation_Network_Inspired_by_PID_Controllers_CVPR_2023_paper.html) | [2206.02066](https://arxiv.org/abs/2206.02066) | [XuJiacong/PIDNet](https://github.com/XuJiacong/PIDNet) | `pidnet.yaml` |
| 17 | Mask2Former | 2022 | CVPR | [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.html) | [2112.01527](https://arxiv.org/abs/2112.01527) | [facebookresearch/Mask2Former](https://github.com/facebookresearch/Mask2Former) | `mask2former.yaml` |
| 18 | SAM | 2023 | ICCV | [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html) | [2304.02643](https://arxiv.org/abs/2304.02643) | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) | `sam.yaml` |

---

## External Models (placeholder; run from official repo)

| # | Model | Year | Venue | Paper | arXiv | GitHub |
|---|-------|------|-------|-------|-------|--------|
| 19 | SETR | 2021 | CVPR | [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Zheng_Rethinking_Semantic_Segmentation_From_a_Sequence-to-Sequence_Perspective_With_Transformers_CVPR_2021_paper.html) | [2012.15840](https://arxiv.org/abs/2012.15840) | [fudan-zvg/SETR](https://github.com/fudan-zvg/SETR) |
| 20 | Segmenter | 2021 | ICCV | [CVF](https://openaccess.thecvf.com/content/ICCV2021/html/Strudel_Segmenter_Transformer_for_Semantic_Segmentation_ICCV_2021_paper.html) | [2105.05633](https://arxiv.org/abs/2105.05633) | [rstrudel/segmenter](https://github.com/rstrudel/segmenter) |
| 21 | MaskFormer | 2021 | NeurIPS | [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/950a4152c2b4aa3ad78bdd6b366cc179-Abstract.html) | [2107.06278](https://arxiv.org/abs/2107.06278) | [facebookresearch/MaskFormer](https://github.com/facebookresearch/MaskFormer) |
| 22 | K-Net | 2021 | NeurIPS | [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/55a7cf9c71f1c9c495413f934dd1a158-Abstract.html) | [2106.14855](https://arxiv.org/abs/2106.14855) | [ZwwWayne/K-Net](https://github.com/ZwwWayne/K-Net) |
| 23 | nnUNet | 2021 | Nature Methods | [Nature](https://www.nature.com/articles/s41592-020-01008-z) | [1809.10486](https://arxiv.org/abs/1809.10486) | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) |
| 24 | OneFormer | 2023 | CVPR | [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Jain_OneFormer_One_Transformer_to_Rule_Universal_Image_Segmentation_CVPR_2023_paper.html) | [2211.06220](https://arxiv.org/abs/2211.06220) | [SHI-Labs/OneFormer](https://github.com/SHI-Labs/OneFormer) |
| 25 | SAM 2 | 2024 | arXiv | — | [2408.00714](https://arxiv.org/abs/2408.00714) | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) |
| 26 | MedNeXt | 2023 | MIDL | [PMLR](https://proceedings.mlr.press/v227/roy24a.html) | [2303.09975](https://arxiv.org/abs/2303.09975) | [MIC-DKFZ/MedNeXt](https://github.com/MIC-DKFZ/MedNeXt) |
| 27 | TopFormer | 2022 | CVPR | [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_TopFormer_Token_Pyramid_Transformer_for_Mobile_Semantic_Segmentation_CVPR_2022_paper.html) | [2204.05755](https://arxiv.org/abs/2204.05755) | [hustvl/TopFormer](https://github.com/hustvl/TopFormer) |
| 28 | SeaFormer | 2023 | ICLR | [OpenReview](https://openreview.net/forum?id=Q4X2bKpY0r) | [2301.13156](https://arxiv.org/abs/2301.13156) | [fudan-zvg/SeaFormer](https://github.com/fudan-zvg/SeaFormer) |
| 29 | Twins | 2021 | NeurIPS | [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/a939544f9371c38e5e785b1a4b27ee65-Abstract.html) | [2104.13840](https://arxiv.org/abs/2104.13840) | [Meituan-AutoML/Twins](https://github.com/Meituan-AutoML/Twins) |
| 30 | Lawin | 2022 | arXiv | — | [2201.01615](https://arxiv.org/abs/2201.01615) | [yan-hao-tian/Lawin](https://github.com/yan-hao-tian/Lawin) |
| 31 | HRNet+OCR | 2020 | ECCV | [Springer](https://link.springer.com/chapter/10.1007/978-3-030-58539-6_11) | [1909.11065](https://arxiv.org/abs/1909.11065) | [HRNet/HRNet-Semantic-Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation) |
| 32 | MedSAM | 2024 | Nature Commun. | [Nature](https://www.nature.com/articles/s41467-024-44824-z) | [2304.12306](https://arxiv.org/abs/2304.12306) | [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM) |
| 33 | MedSAM2 | 2024 | arXiv | — | [2408.15274](https://arxiv.org/abs/2408.15274) | [SuperMedIntel/Medical-SAM2](https://github.com/SuperMedIntel/Medical-SAM2) |
| 34 | BiSeNet | 2018 | ECCV | [Springer](https://link.springer.com/chapter/10.1007/978-3-030-01261-8_20) | [1808.00897](https://arxiv.org/abs/1808.00897) | [CoinCheung/BiSeNet](https://github.com/CoinCheung/BiSeNet) |
| 35 | PointRend | 2020 | CVPR | [CVF](https://openaccess.thecvf.com/content_CVPR_2020/html/Kirillov_PointRend_Image_Segmentation_as_Rendering_CVPR_2020_paper.html) | [1912.08193](https://arxiv.org/abs/1912.08193) | [facebookresearch/detectron2](https://github.com/facebookresearch/detectron2) |
| 36 | nnSAM | 2023 | arXiv | — | [2309.16111](https://arxiv.org/abs/2309.16111) | [Kent0n-Li/nnSAM_v0](https://github.com/Kent0n-Li/nnSAM_v0) |
| 37 | DANet | 2019 | CVPR | [CVF](https://openaccess.thecvf.com/content_CVPR_2019/html/Fu_Dual_Attention_Network_for_Scene_Segmentation_CVPR_2019_paper.html) | [1809.02983](https://arxiv.org/abs/1809.02983) | [junfu1115/DANet](https://github.com/junfu1115/DANet) |
| 38 | EMANet | 2019 | ICCV | [CVF](https://openaccess.thecvf.com/content_ICCV_2019/html/Li_Expectation-Maximization_Attention_Networks_for_Semantic_Segmentation_ICCV_2019_paper.html) | [1907.13426](https://arxiv.org/abs/1907.13426) | [XiaLiPKU/EMANet](https://github.com/XiaLiPKU/EMANet) |
| 39 | Gated-SCNN | 2019 | ICCV | [CVF](https://openaccess.thecvf.com/content_ICCV_2019/html/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.html) | [1907.05740](https://arxiv.org/abs/1907.05740) | [nv-tlabs/gscnn](https://github.com/nv-tlabs/gscnn) |

---

## 2024–2025 Models (integrated into benchmark)

These models are wired into `run.py` via configs. Clone deps with `scripts/clone_repos.py`.

| # | Model | Year | Venue | Paper | arXiv | GitHub | Config | Type |
|---|-------|------|-------|-------|-------|--------|--------|------|
| 40 | SAM-HQ | 2023 | NeurIPS | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023) | [2306.01567](https://arxiv.org/abs/2306.01567) | [SysCV/sam-hq](https://github.com/SysCV/sam-hq) | `sam_hq.yaml` | zero-shot |
| 41 | EfficientSAM | 2024 | CVPR | [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Xiong_EfficientSAM_Leveraged_Masked_Image_Pretraining_for_Efficient_Segment_Anything_CVPR_2024_paper.html) | [2312.00863](https://arxiv.org/abs/2312.00863) | [yformer/EfficientSAM](https://github.com/yformer/EfficientSAM) | `efficientSAM.yaml` | zero-shot |
| 42 | VM-UNet | 2024 | arXiv | — | [2402.02491](https://arxiv.org/abs/2402.02491) | [JCruan519/VM-UNet](https://github.com/JCruan519/VM-UNet) | `vmunet.yaml` | trainable |
| 43 | DAEFormer | 2024 | arXiv | — | [2212.13504](https://arxiv.org/abs/2212.13504) | [xmindflow/DAEFormer](https://github.com/xmindflow/DAEFormer) | `daeformer.yaml` | trainable |

### Setup

```bash
# Clone new repos (VM-UNet, DAEFormer, EfficientSAM)
python scripts/clone_repos.py

# VM-UNet also requires Mamba SSM (needs CUDA):
pip install mamba-ssm causal-conv1d

# SAM-HQ: pip install (no clone needed)
pip install segment-anything-hq
# Download SAM-HQ checkpoint:
wget https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth -P checkpoints/
```

---

## Notes

- **Paper** links point to the official conference/journal proceedings page.
- **arXiv** links are in the format `XXXX.XXXXX` and link to `https://arxiv.org/abs/XXXX.XXXXX`.
- Models with `—` in the Paper column were published directly on arXiv without a separate proceedings page.
- EMANet was published at ICCV (not CVPR) — corrected from the model list in README.
- 2024–2025 models are listed as candidate additions; they are not yet wired into `run.py` configs.
