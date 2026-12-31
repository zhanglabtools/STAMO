STAMO: Deciphering cross-omics complexity of tissues via diagonal integration of unpaired spatial multi-omics data
=====

.. toctree::
   :maxdepth: 1
   :caption: Diagonal Integration

   1. RNA and H3K27ac in mouse brain <tutorials/Tutorial1_RNA_H3K27ac>
   2. Five omics in mouse brain <tutorials/Tutorial2_RNA_five_omics>
   3. Mouse brain development <tutorials/Tutorial3_Mouse_embryo>
   4. DNA and RNA in liver metastases <tutorials/Tutorial4_RNA_DNA>
   5. RNA and protein in lymph nodes <tutorials/Tutorial5_RNA_Protein_Xenium>
   6. Cross-species cerebellar cortex <tutorials/Tutorial6_cross_species>
   7. Distinct gene panels <tutorials/Tutorial7_cross_gene_panels>

.. toctree::
   :maxdepth: 1
   :caption: Vertical Integration

   8. Paired RNA and H3K27ac <tutorials/Tutorial8_vertical_integration>

Overview
--------

STAMO is designed for diagonal integration of unpaired spatial multi-omics data.

a. STAMO adopts a two-stage training strategy. In stage 1, pretrain a graph attention network to produce coarse-aligned embeddings. In stage 2, identify anchors via Fused Gromov-Wasserstein optimal transport and perform anchor-guided alignment. b. STAMO outputs integrated spot representations and the trained model enables multi-omics data generation from profiled single-omics slices. The results can be used to identify consensus spatial domains across unpaired omics slices with distinct omics feature spaces (including DNA, CUT&Tag, ATAC, RNA, and Protein), slices from different developmental stages (I) and gene regulation network inference (II).

.. image:: overview.png
   :alt: STAMO training stages and applications to spatial multi-omics data
   :width: 100%

Installation
------------

Clone the `STAMO repository <https://github.com/zhanglabtools/STAMO>`_
and create a separate environment for the analysis.

## Installation
The STAMO package is developed based on the Python libraries [bedtools](https://anaconda.org/bioconda/bedtools), [Scanpy](https://scanpy.readthedocs.io/en/stable/), [PyTorch](https://pytorch.org/) and [PyG](https://github.com/pyg-team/pytorch_geometric) (*PyTorch Geometric*) framework, and can be run on GPU (recommend) or CPU.

It's recommended to create a separate conda environment for running STAMO:

```
#create an environment called env_STAMO
conda create -n env_STAMO python=3.8

#activate your environment
conda activate env_STAMO
```

Please ensure the required packages: [POT](https://pythonot.github.io/), [bedtools](https://anaconda.org/bioconda/bedtools), [Scanpy](https://scanpy.readthedocs.io/en/stable/), [PyTorch](https://pytorch.org/) and [PyG](https://github.com/pyg-team/pytorch_geometric) have been installed in advance.

- For bedtools, make sure the version is not lower than v2.29.2. You can install it as follows:

  ```
  conda install -c bioconda bedtools==2.30.0
  ```

- You need to choose the appropriate dependency PyTorch and PyG for your own CUDA environment, and we successfully run STAMO under the following pytorch==1.13.1+cu116 and torch-geometric==2.3.0 with CUDA Version: 11.6. You can install it as follows:

  ```
  pip install torch_geometric
  
  pip install "https://download.pytorch.org/whl/cu116/torch-1.13.1%2Bcu116-cp38-cp38-linux_x86_64.whl"
  ```

- Other packages can be found in requirement.txt:

  ```
  pip install -r requirement.txt
  ```



Finally, you can install STAMO as follows:

```
git clone https://github.com/zhanglabtools/STAMO.git
cd STAMO-main
python setup.py build
python setup.py install
```

## Data

The GTF file used for prior feature graph construction can be downloaded from GENCODE: ftp://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz or [here](https://drive.google.com/file/d/1sHA15AAuwieKfukjuXcTKe4UrKVunRn3/view?usp=sharing).


## Support

If you have any questions, please feel free to contact us [xzhou@amss.ac.cn](mailto:xzhou@amss.ac.cn) or zhouxiang2@gdiist.cn. 



## Acknowledgement
This model borrows code for model training from [scGLUE](https://github.com/gao-lab/GLUE) and [STAGATE](https://github.com/zhanglabtools/STAGATE). We thank the respective authors for making their code available to the community.


Citation
--------

Xiang Zhou, Kangning Dong, Jiankai Xiao, Luonan Chen and Shihua Zhang.
`Deciphering cross-omics complexity of tissues via diagonal integration of unpaired spatial multi-omics data <https://doi.org/10.64898/2026.06.09.730286>`_.
bioRxiv preprint (2026).

