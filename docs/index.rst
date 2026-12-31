STAMO: Deciphering cross-omics complexity of tissues via diagonal integration of unpaired spatial multi-omics data
==================================================================================================================

.. toctree::
   :maxdepth: 1
   :caption: Diagonal Integration

   1. Two-omics integration on P22 mouse brain slices <tutorials/Tutorial1_RNA_H3K27ac>
   2. Five-omics integration on P22 mouse brain slices <tutorials/Tutorial2_RNA_five_omics>
   3. Integration of mouse embryo brain slices across different developmental stages <tutorials/Tutorial3_Mouse_embryo>
   4. Integration of slide-DNA-seq and slide-RNA-seq mouse liver metastasis slices <tutorials/Tutorial4_RNA_DNA>
   5. Integration of spatial transcriptomics and proteomics human lymph node slices <tutorials/Tutorial5_RNA_Protein_Xenium>
   6. Cross-species comparison of cerebellar cortex layers <tutorials/Tutorial6_cross_species>
   7. Integration of image-based spatial transcriptomics data with distinct gene panels <tutorials/Tutorial7_cross_gene_panels>

.. toctree::
   :maxdepth: 1
   :caption: Vertical Integration

   8. Vertical integration of paired two-omics slices (RNA and H3K27ac) <tutorials/Tutorial8_vertical_integration>

Overview
--------

.. highlight:: text

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Overview
   :end-before: ## Installation

.. image:: overview.png
   :alt: STAMO
   :width: 100%

Installation
------------

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Installation
   :end-before: ## Tutorials

Tutorials
---------

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Tutorials
   :end-before: ## Data

Data
----

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Data
   :end-before: ## Support

Support
-------

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Support
   :end-before: ## Acknowledgement

Acknowledgement
---------------

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Acknowledgement
   :end-before: ## Citation

Citation
--------

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Citation

.. raw:: html

   <style>
   .rst-content #installation div[class^="highlight-"] {
     position: relative;
     background: #f6f8fa;
     border: 0;
     border-radius: 6px;
   }
   .rst-content #installation .highlight {background: transparent}
   .rst-content #installation .highlight pre {
     background: transparent;
     color: #1f2328;
     font: 85%/1.45 ui-monospace, SFMono-Regular, Consolas, monospace;
     padding: 16px 48px 16px 16px;
     white-space: pre;
     overflow-x: auto;
   }
   #installation .copy-command {
     position: absolute;
     top: 6px;
     right: 6px;
     border: 0;
     border-radius: 5px;
     padding: 6px;
     background: #f6f8fa;
     color: #59636e;
     cursor: pointer;
   }
   #installation .copy-command:hover {background: #e6ebef}
   #data a[href^="ftp:"] {overflow-wrap: anywhere; color: inherit; text-decoration: none}
   </style>
   <script>
   document.querySelectorAll('#installation .highlight pre').forEach(pre => {
     const button = document.createElement('button');
     button.type = 'button';
     button.className = 'copy-command';
     button.title = 'Copy code';
     button.setAttribute('aria-label', button.title);
     const icon = '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="5.5" y="5.5" width="9.5" height="9.5" rx="2"/><path d="M3.5 10.5H3a2 2 0 0 1-2-2V3a2 2 0 0 1 2-2h5.5a2 2 0 0 1 2 2v.5"/></svg>';
     button.innerHTML = icon;
     button.onclick = async () => {
       try {
         await navigator.clipboard.writeText(pre.textContent.trimEnd());
         button.textContent = '✓';
       } catch {
         window.getSelection().selectAllChildren(pre);
       }
       setTimeout(() => { button.innerHTML = icon; }, 1500);
     };
     pre.parentElement.after(button);
   });
   </script>
