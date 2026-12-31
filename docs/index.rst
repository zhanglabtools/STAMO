STAMO
=====

Choose **diagonal integration** for unpaired slices or datasets with
different feature sets. Use **vertical integration** when both assays
share the same spots. Tutorial 1 and Tutorial 8 demonstrate the difference
using RNA and H3K27ac measurements from the P22 mouse brain.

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

A graph attention network learns an initial alignment using spatial
neighborhoods. Fused Gromov–Wasserstein optimal transport then identifies
anchors between slices. STAMO uses these anchors to refine the alignment.

.. image:: overview.png
   :alt: STAMO training stages and applications to spatial multi-omics data
   :width: 100%

Installation
------------

Clone the `STAMO repository <https://github.com/zhanglabtools/STAMO>`_
and create a separate environment for the analysis.

.. code-block:: bash

   git clone https://github.com/zhanglabtools/STAMO.git
   cd STAMO
   conda create -n env_STAMO python=3.8
   conda activate env_STAMO
   conda install -c bioconda bedtools=2.30.0

Install PyTorch and PyTorch Geometric for your system. The authors tested
PyTorch 1.13.1 and PyTorch Geometric 2.3.0 with CUDA 11.6.
Then install the remaining dependencies and STAMO.

.. code-block:: bash

   python -m pip install -r requirement.txt
   python -m pip install .

Running Tutorial 1
------------------

The `P22 mouse brain notebook <https://github.com/zhanglabtools/STAMO/blob/main/Tutorials/Tutorial1_RNA_H3K27ac.ipynb>`_
pairs spatial RNA and H3K27ac measurements from separate sections.
Set ``datadir`` to your local directory with a trailing slash. Supply both
``P22_H3K27ac_RNA.h5ad`` and ``P22_H3K27ac_cuttag.h5ad`` there.
For the guidance graph, add the
`GENCODE M25 mouse annotation <https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz>`_
to the same directory.

Citation
--------

Xiang Zhou, Kangning Dong, Jiankai Xiao, Luonan Chen and Shihua Zhang.
`Deciphering cross-omics complexity of tissues via diagonal integration of unpaired spatial multi-omics data <https://doi.org/10.64898/2026.06.09.730286>`_.
bioRxiv preprint (2026).

