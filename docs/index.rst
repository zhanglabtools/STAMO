STAMO: Deciphering cross-omics complexity of tissues via diagonal integration of unpaired spatial multi-omics data
==================================================================================================================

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

STAMO integrates unpaired spatial multi-omics data. It learns a shared
representation of spots across tissue sections measured with different
assays, including DNA, CUT&Tag, ATAC, RNA, and protein.

**a. Two-stage training**

1. A graph attention network learns an initial alignment of spot embeddings.
2. STAMO uses Fused Gromov–Wasserstein optimal transport to identify anchors
   between slices and refines the alignment using these anchors.

**b. Applications**

The integrated embeddings help identify shared spatial domains across
assays and developmental stages. The trained model can also predict an
unmeasured modality from a single profiled modality and support gene
regulatory network inference.

.. image:: overview.png
   :alt: STAMO training stages and applications to spatial multi-omics data
   :width: 100%

Installation
------------

STAMO runs on a CPU or a GPU. We recommend a GPU for training.

1. Clone the repository and create a Conda environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   git clone https://github.com/zhanglabtools/STAMO.git
   cd STAMO
   conda create -n env_STAMO python=3.8
   conda activate env_STAMO

2. Install the dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install `bedtools <https://anaconda.org/bioconda/bedtools>`_ version 2.29.2
or later. The following command installs version 2.30.0.

.. code-block:: bash

   conda install -c bioconda bedtools=2.30.0

Choose `PyTorch <https://pytorch.org/>`_ and
`PyTorch Geometric (PyG) <https://github.com/pyg-team/pytorch_geometric>`_
versions that match your system. The example below uses the tested setup
for 64-bit Linux (x86-64), Python 3.8, and CUDA 11.6. For a CPU-only setup
or a different CUDA version, use the corresponding packages instead.

.. code-block:: bash

   python -m pip install "https://download.pytorch.org/whl/cu116/torch-1.13.1%2Bcu116-cp38-cp38-linux_x86_64.whl"
   python -m pip install torch-geometric==2.3.0

Install the remaining dependencies, including `POT <https://pythonot.github.io/>`_
and `Scanpy <https://scanpy.readthedocs.io/en/stable/>`_, from
``requirement.txt`` in the repository root.

.. code-block:: bash

   python -m pip install -r requirement.txt

3. Install STAMO
~~~~~~~~~~~~~~~~

Run these commands from the repository root with ``env_STAMO`` active.

.. code-block:: bash

   python setup.py build
   python setup.py install

Data
----

Download the mouse GTF annotation used to construct the prior feature graph
from `GENCODE M25 <https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz>`_
or the `Google Drive mirror <https://drive.google.com/file/d/1sHA15AAuwieKfukjuXcTKe4UrKVunRn3/view?usp=sharing>`_.

Support
-------

For questions about STAMO, contact `xzhou@amss.ac.cn <mailto:xzhou@amss.ac.cn>`_
or `zhouxiang2@gdiist.cn <mailto:zhouxiang2@gdiist.cn>`_.

Acknowledgements
----------------

STAMO uses training code from `scGLUE <https://github.com/gao-lab/GLUE>`_
and `STAGATE <https://github.com/zhanglabtools/STAGATE>`_. We thank the
authors for sharing their code.

Citation
--------

Xiang Zhou, Kangning Dong, Jiankai Xiao, Luonan Chen and Shihua Zhang.
`Deciphering cross-omics complexity of tissues via diagonal integration of unpaired spatial multi-omics data <https://doi.org/10.64898/2026.06.09.730286>`_.
bioRxiv preprint (2026).
