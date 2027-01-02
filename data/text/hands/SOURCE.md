# Letters of ten papyrus scribes

Each file holds the letters of one Oxyrhynchus papyrus as pen paths, in the form of `data/text/letters.txt`.

- **Out of:** AL-PUB v2, cropped photographs of letters with the votes of the Ancient Lives volunteers, by Matthew Swindall and others (Middle Tennessee State University): <https://data.cs.mtsu.edu/al-pub/>, kaggle.com/datasets/miswindall/al-pub-v2. Apache License 2.0: <https://www.apache.org/licenses/LICENSE-2.0>.
- **Changed by us:** each photograph was cut into ink and ground, thinned to lines and traced, and every letter was set into the height it has between the lines; forms unlike the rest of the hand were left out. The program that did this is not kept in the working tree: it was Python (`tools/text/hands.py` up to commit 07b5dbf). No photograph is kept. These files stay under the Apache License 2.0.
- **Which hand writes for which scroll** in `data/text/hands.tsv` was drawn by lot. It says nothing about who wrote the scrolls.
