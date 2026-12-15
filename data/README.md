# Data

The HANCOCK files are not part of this repository. Download them from
<https://hancock.research.fau.eu/download> (CC BY 4.0 license) and place them here, so that the folder
looks like this:

```
data/
├── StructuredData/                  archive "Structured data"
│   ├── clinical_data.json
│   ├── pathological_data.json
│   └── blood_data.json
├── DataSplits_DataDictionaries/     archive "Data splits and data dictionaries"
│   └── dataset_split_in.json
├── WSI_UNI/
│   └── WSI_UNI_encodings/           archive "Pre-extracted UNI Encodings of the Primary Tumor
│       ├── WSI_LymphNode/           and Lymph Node Whole Slide Images" (1,078 files, 9 GB)
│       │   └── h5_files/LymphNode_HE_<patient>.h5
│       └── WSI_PrimaryTumor/
│           └── WSI_PrimaryTumor_<site>/h5_files/PrimaryTumor_HE_<patient>.h5
└── TMA/
    └── tma_cell_density.csv         only for the deep models (see below)
```

The UNI archive unpacks to `WSI_LymphNode/` and `WSI_PrimaryTumor/` without a parent folder, so
unzip it with `unzip <archive>.zip -d data/WSI_UNI/WSI_UNI_encodings`.

`TMA/tma_cell_density.csv` holds the CD3- and CD8-positive cell densities of each patient's
tissue microarrays, in the tumor center and at the invasion front. It is the file
`features/tma_cell_density.csv` of HANCOCK's code repository,
<https://github.com/ankilab/HANCOCK_MultimodalDataset>. Only the deep models of Supplementary
Notes S5 and S6 use it.

The scripts read the files from `data/` in this layout. To keep the data elsewhere, make
`data/` or its top-level folders symbolic links to them, for example
`ln -s /path/to/StructuredData data/StructuredData`. Do not link a folder below
`WSI_UNI_encodings/`. The script `S15_tiles` does not follow such links and would count fewer
embedding files without an error.

Reference: Dörrich M, Balk M, Heusinger T, et al. A multimodal dataset for precision oncology in
head and neck cancer. *Nature Communications* 16, 7163 (2025).
<https://doi.org/10.1038/s41467-025-62386-6>
