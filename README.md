# Spoon ml

**Two photos next to a bank card tell roughly how many millilitres a kitchen spoon holds.**

Recipes and labels say "one teaspoon" and mean 5 ml. When researchers [measured the teaspoons in 25 Greek homes](https://pubmed.ncbi.nlm.nih.gov/20653796/), they held 2.5 to 7.3 ml. Spoon ml gives a quick estimate from two photos, and a better one from water, a glass and a ruler.

![Outlines found in both photos](docs/screenshot.jpg)

**Not for medicine.** The same researchers advise against dosing with kitchen spoons at all. Use the syringe or cup that came with the medicine.

## Run it

A plain web page: no server program, no account, no install. Photos never leave the device; turn the card so that no number shows. Browsers only load the files over http, so start any small web server:

    python -m http.server 8000 --directory site

Open http://localhost:8000. Photo 1 from above. Photo 2 with the spoon on its edge, turned until the inside of the bowl is just hidden. Use strongly coloured paper: on white or grey paper a shadow and steel have the same colour.

## How it works

No trained model ([site/core.js](site/core.js)):

1. **The card is the ruler.** Its four corners give the scale and straighten the photo. If it is not found, press the corners.
2. **Shadow is not spoon.** A shadow is the colour of the paper, only darker. That part is ignored.
3. **Two outlines.** The first photo gives the width of the bowl along its length, the second the edge and the bottom.
4. **Pour in the water.** Real spoons are not flat on top; the edge often dips. The program looks for the straight water line that touches the edge without crossing it, and adds up width times depth below it.

## How accurate

Not very, and it says so. I had no spoons with known volume, so I took 3D models of 42 spoons made by many different people ([Objaverse](https://objaverse.allenai.org/)), calculated by flooding how much each really holds, gave them ordinary sizes, and drew the two photos a phone would take: tilt, shadow, shiny steel, blur, a hand that misses the right angle by some degrees. None of the 42 was used while building.

| 84 pairs of photos | off by, typical | nine of ten below |
|---|---|---|
| **Spoon ml**, 73 answered, 11 times no card found | **15%** | 58% |
| only spoons with an edge under 3 mm | 14% | 50% |
| assuming that every spoon holds 5 ml | 45% | 141% |

- Of 48 spoons more than 30% away from 5 ml, 96% were recognised as wrong. Of only 10 spoons that were close to 5 ml, 4 were called wrong too.
- The range shown on the page contained the truth for 78%.

**What I learned**, because the first numbers were much nicer:

- My first test, with spoon shapes I had made up from a formula, gave 6% error. Real shapes have edges that dip and bend. That is what the made-up ones did not have.
- One photo is not enough. With perfect outlines from above alone the typical error is 40%, with both outlines 7%. The rest of the 15% comes from the photos.
- On the first set of unseen spoons it failed (17% typical, but 96% for the worst tenth): it took some thick handles for the bowl. I fixed that, and then needed new unseen spoons, the 42 above.

## The good way

Ten level spoonfuls into a glass with straight walls, a ruler, and the page does the arithmetic. With a 6 cm glass, misreading both measures by a full millimetre changes the answer by about 10 percent. If you need a number you can rely on, do this.

## What is not tested yet

A real spoon, a real card and a real phone.

## Limits

- Thick wooden or ceramic spoons, and edges that dip strongly, are often overestimated.
- Level filling only. A heaped spoon of flour or sugar holds much more.

## Repeat the numbers

    pip install -r requirements.txt
    python -m pytest
    python eval/shapes.py folder_with_glb test shapes.npz
    python eval/photos.py shapes.npz all 77 2

The names of the 3D models are in `eval/shapes.py`. The tests need Node 18 or newer.

## Credits

3D models: [Objaverse 1.0](https://huggingface.co/datasets/allenai/objaverse), each under its own Creative Commons licence, not included here. The example photos show ["Spoon" by Dinara Gabdullina](https://sketchfab.com/3d-models/2671dc58bd2c4fcab8e5eab911a8a1fa), CC BY 4.0.
