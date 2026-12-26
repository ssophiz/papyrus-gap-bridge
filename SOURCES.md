# Data and terms

This project uses EduceLab-Scrolls data for a non-commercial Vesuvius Challenge research study. The reference volume is PHerc. Paris. 4 (Scroll 1). The [official curated data page](https://scrollprize.org/data_datasets#volumetric-instance-labels-2024-10) lists the October 2024 volumetric instance annotations as an archived dataset. The study uses the harmonized instance IDs paired with their corresponding CT windows. Only numeric summaries, protocol, code and artificial examples are included in the public project.

Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset, EduceLab / University of Kentucky, via the Vesuvius Challenge. See Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084).

The [data terms and citation instructions](https://scrollprize.org/data#licenses) name [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless a particular asset states otherwise. Check those terms before downloading or using any data. The MIT license covers this project's software and synthetic example. It does not license external scans or labels. The source archive is not mirrored here. Its member identifiers in the loader specify the split so an independent researcher can reproduce it. Keep generated experimental files local.

The benchmark extracts 2D slices in the file's axis order. Some windows exchange the two in-plane axes. A reference center is the midpoint of the first and last pixel of a single contiguous run with the same nonzero instance label in each column. Predicted rows, derived curves, raw windows, annotations and generated comparison pages are not distributed with the software.

No claim of endorsement by the data authors, annotators, or challenge organizers is made.
