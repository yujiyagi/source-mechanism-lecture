# Source Mechanism

Lecture slides, lecture note and Jupyter practice prepared for the lecture "Source Mechanism" at the International Institute of Seismology and Earthquake Engineering (IISEE), Building Research Institute, Japan. Topics: focal mechanism, moment tensor inversion, centroid, and potency.

Author: Yuji Yagi (University of Tsukuba). The author is responsible for the content.

建築研究所 国際地震工学センター（IISEE）の講義用に作成したレクチャーノートと実習資料です。

The lecture has one question: *in textbooks the method works; with real data it often does not. Why?* In the practice the program always gives an answer. You decide the conditions, and you decide how far you can trust the answer.

## Contents

| Folder | Content |
|---|---|
| `slides/` | 91 slides (PDF and PowerPoint) |
| `note/` | lecture note: what the inversion program calculates (PDF) |
| `MTpractice/` | four Jupyter notebooks, programs (Python) and synthetic records. Start with [`MTpractice/README.md`](MTpractice/README.md) |

| Notebook | What you do |
|---|---|
| `1_conditions.ipynb` | Decide the frequency band, the structure, the sampling interval, velocity or displacement, and the errors of the data |
| `2_problems.ipynb` | Records with problems, and an earthquake that is too large for a point source |
| `3_real_earthquake.ipynb` | Download the records of a real earthquake, find the centroid, and write a report |
| `4_potency.ipynb` | From a CMT solution to the potency and the uplift of the seafloor |

## For researchers

I made this material for a training course, but I hope that it is also useful for researchers who do moment tensor inversion.

Behind Part 4 of the slides and Section 3 of the lecture note there is one question: **how should we think about the covariance matrix of the errors when we analyze waveforms recorded near the source?** These records need a band-pass filter, so the errors at neighboring times are not independent. The velocity structure is not exact, so the errors of the Green's functions are often larger than the noise. The lecture note describes my own attempt to answer this question. The covariance matrix is the sum of three parts, and all of them are made from the observed records:

- noise, measured before the earthquake
- time error: the Rayleigh wave and the Love wave are late or early, separately
- shape error: the size and the form of the wave are different

The time error uses the idea of Hallo and Gallovič ([2016](https://doi.org/10.1093/gji/ggw320)). The shape error is a new formulation made for this material. It keeps the essence of Yagi and Fukahata ([2011](https://doi.org/10.1111/j.1365-246X.2011.05043.x)) and Duputel et al. ([2012](https://doi.org/10.1111/j.1365-246X.2012.05554.x)). The sizes of the two errors are my choices. I tested them with synthetic records and a few real earthquakes only.

If this idea is developed further, potency density tensor inversion (PDTI; Shimizu et al., 2020; Yagi and Sato, 2026) with records near the source may become possible. This is not tested yet.

この資料は研修の講義用に作成しましたが、モーメントテンソルインバージョンを行う研究者にも役立つ内容になっていると思います。近地波形の解析で、誤差の共分散行列をどのように考えればよいのか、という問いについて、私なりに考えたことをまとめました（講義ノートの3章）。これを発展させれば、近地のデータを使ったポテンシー密度テンソルインバージョン（PDTI）が可能になるかもしれません。

## Start

```
git clone https://github.com/yujiyagi/source-mechanism-lecture.git
cd source-mechanism-lecture
pip install -r requirements.txt
cd MTpractice
jupyter lab
```

Without git: "Code" → "Download ZIP". Practice 3 needs the internet.

**For teachers:** the answers and the time plan (in Japanese) are not in this repository. Please ask the author.

## How to cite

Use "Cite this repository" on GitHub (file `CITATION.cff`). The DOI will be written here after the first release.

## License

- Slides, note, text of the notebooks, figures and synthetic records: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Programs (`MTpractice/lib/*.py` and the code cells of the notebooks): MIT License

See [`LICENSE`](LICENSE).

## Data of other people

The licenses above do not cover these data. If you use them, cite the source.

- Records in the slides and in Practice 3: data centers of the FDSN (EarthScope). Networks: EC (Instituto Geofísico, Escuela Politécnica Nacional, Ecuador), XF ([10.7914/SN/XF_2021](https://doi.org/10.7914/SN/XF_2021)), CM ([10.7914/SN/CM](https://doi.org/10.7914/SN/CM)), C1 ([10.7914/SN/C1](https://doi.org/10.7914/SN/C1)), GT ([10.7914/SN/GT](https://doi.org/10.7914/SN/GT)), IU ([10.7914/SN/IU](https://doi.org/10.7914/SN/IU)), II ([10.7914/SN/II](https://doi.org/10.7914/SN/II)). This repository has no real records; Practice 3 downloads them.
- Earthquake information and moment tensors: U.S. Geological Survey, Northern California Earthquake Data Center, Global CMT (Dziewonski et al., 1981; Ekström et al., 2012), W-phase catalog of Duputel et al. (2012)
- Plate boundaries: Bird (2003). Coastlines: Natural Earth

All references are at the end of the slides and of the note.
